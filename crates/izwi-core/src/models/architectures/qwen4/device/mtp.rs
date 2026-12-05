//! The MTP head on the device: the host head's maths (`../mtp.rs`) in the
//! trunk's dtype, its residual streams F32, its experts on the trunk's MoE
//! kernels (with the load's grouped-kernel verdict).

use candle_core::{DType, Device, Tensor};

use super::super::checkpoint::{mtp_layer_prefix, Qwen4Checkpoint, MTP_PREFIX};
use super::super::config::Qwen4Config;
use super::super::linear::KernelPhase;
use super::super::mtp::{validate_mtp_cache, MTP_SLOTS};
use super::super::rope::{PositionPlan, Qwen4Rope};
use super::linear::DeviceLinear;
use super::moe::DeviceMoe;
use super::qsa::{DeviceQsa, QsaSegment, RopeRows};
use super::residual::{gain, rms_norm_groups, DeviceResidual};
use super::DeviceTrunk;
use crate::error::{Error, Result};
use crate::models::shared::attention::physical::{PhysicalPagedKvCache, PreparedPhysicalPagedStep};

/// One sequence's rows of a head forward (consecutive rows of its inputs).
pub struct DeviceMtpSegment<'a> {
    pub rows: usize,
    /// The sequence's positions (row `i` of its cache is at `at(i)`).
    pub positions: &'a PositionPlan,
    /// The head's cache; the rows go at its end.
    pub cache: &'a mut PhysicalPagedKvCache,
}

/// What the head returns for every row, in segment order, on the device.
#[derive(Debug, Clone)]
pub struct DeviceMtpRows {
    /// The head's streams before its mixer, `[rows, streams * hidden]` F32.
    pub streams: Tensor,
    /// `[rows, hidden]` F32, for the trunk's LM head.
    pub hidden: Tensor,
}

pub struct DeviceMtpHead {
    /// `[hidden, hidden]` each.
    fc_embedding: DeviceLinear,
    fc_hidden: DeviceLinear,
    /// `[1, hidden]` and `[1, streams * hidden]` F32.
    enorm: Tensor,
    hnorm: Tensor,
    attn_residual: DeviceResidual,
    mlp_residual: DeviceResidual,
    attention: DeviceQsa,
    moe: DeviceMoe,
    mixer: DeviceResidual,
    config: Qwen4Config,
    device: Device,
    dtype: DType,
}

impl std::fmt::Debug for DeviceMtpHead {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeviceMtpHead")
            .field("bytes", &self.bytes())
            .finish()
    }
}

impl DeviceMtpHead {
    /// Loads `mtp.*` on `trunk`'s device in its forms.
    pub fn load(checkpoint: &Qwen4Checkpoint, trunk: &DeviceTrunk) -> Result<Self> {
        let config = trunk.config();
        if config.mtp_layers != 1 {
            return Err(Error::InvalidInput(format!(
                "Qwen4 MTP drafting needs one MTP layer; the checkpoint has {}",
                config.mtp_layers
            )));
        }
        let (device, dtype) = (trunk.device(), trunk.forms().dtype);
        let (h, width) = (config.hidden, config.stream_width());
        let l = mtp_layer_prefix(0);
        let fc = |name: &str| {
            DeviceLinear::stacked(
                checkpoint,
                &[(&format!("{MTP_PREFIX}.{name}.weight"), h)],
                h,
                device,
                dtype,
            )
        };
        let residual = |name: &str, inject: bool| {
            DeviceResidual::load(checkpoint, config, name, inject, device)
        };
        let mut moe = DeviceMoe::load(checkpoint, config, &l, device, dtype)?;
        moe.set_grouped_kernel(trunk.grouped_kernel());
        Ok(Self {
            fc_embedding: fc("fc_embedding")?,
            fc_hidden: fc("fc_hidden")?,
            enorm: gain(
                checkpoint,
                &format!("{MTP_PREFIX}.pre_fc_norm_embedding.weight"),
                h,
                h,
                device,
            )?,
            hnorm: gain(
                checkpoint,
                &format!("{MTP_PREFIX}.pre_fc_norm_hidden.weight"),
                width,
                width,
                device,
            )?,
            attn_residual: residual(&format!("{l}.attn_hyper_connection"), true)?,
            mlp_residual: residual(&format!("{l}.mlp_hyper_connection"), true)?,
            attention: DeviceQsa::load(checkpoint, config, &l, MTP_SLOTS, device, dtype)?,
            moe,
            mixer: residual(&format!("{MTP_PREFIX}.hyper_connection_mixer"), false)?,
            config: config.clone(),
            device: device.clone(),
            dtype,
        })
    }

    /// Device bytes of the weights.
    pub fn bytes(&self) -> usize {
        self.fc_embedding.bytes()
            + self.fc_hidden.bytes()
            + (self.enorm.elem_count() + self.hnorm.elem_count()) * 4
            + self.attn_residual.bytes()
            + self.mlp_residual.bytes()
            + self.attention.bytes()
            + self.moe.bytes()
            + self.mixer.bytes()
    }

    /// The head's input streams of `streams` (`[n, streams * hidden]` F32)
    /// and the next tokens' embeddings `embeds` (`[n, hidden]` F32).
    fn fuse(&self, streams: &Tensor, embeds: &Tensor, phase: KernelPhase) -> Result<Tensor> {
        let (h, s) = (self.config.hidden, self.config.residual.streams);
        let eps = self.config.rms_eps as f32;
        let n = embeds.dim(0)?;
        let e = self.fc_embedding.forward(
            &rms_norm_groups(embeds, &self.enorm, h, eps)?.to_dtype(self.dtype)?,
            phase,
            DType::F32,
        )?;
        let normed = rms_norm_groups(streams, &self.hnorm, s * h, eps)?
            .reshape((n * s, h))?
            .to_dtype(self.dtype)?;
        let r = self
            .fc_hidden
            .forward(&normed, phase, DType::F32)?
            .reshape((n, s, h))?
            .broadcast_add(&e.reshape((n, 1, h))?)?;
        Ok(r.reshape((n, s * h))?)
    }

    /// Runs the rows (`streams` `[rows, streams * hidden]` F32 on the
    /// device, `embeds` `[rows, hidden]` on the host) through the head and
    /// appends each segment's rows to its cache; a failed forward appends
    /// nothing.
    pub fn forward(
        &self,
        streams: &Tensor,
        embeds: &[f32],
        segments: &mut [DeviceMtpSegment<'_>],
        rope: &Qwen4Rope,
        phase: KernelPhase,
    ) -> Result<DeviceMtpRows> {
        let (h, width) = (self.config.hidden, self.config.stream_width());
        let rows = segments.iter().map(|s| s.rows).sum::<usize>();
        if rows == 0
            || segments.iter().any(|s| s.rows == 0)
            || streams.dims2()? != (rows, width)
            || embeds.len() != rows * h
        {
            return Err(Error::InvalidInput(format!(
                "a Qwen4 MTP forward of {rows} rows got streams {:?} and {} embedding values",
                streams.dims(),
                embeds.len()
            )));
        }
        for segment in segments.iter() {
            validate_mtp_cache(&self.config, segment.cache)?;
            let end = segment.cache.context_len() + segment.rows;
            if end > segment.cache.capacity_tokens() || end > self.config.max_position_embeddings {
                return Err(Error::InvalidInput(format!(
                    "Qwen4 MTP rows up to {end} exceed the head's cache of {}",
                    segment.cache.capacity_tokens()
                )));
            }
        }
        let mut prepared = Vec::with_capacity(segments.len());
        for segment in segments.iter() {
            match segment
                .cache
                .prepare_append(segment.cache.context_len(), segment.rows)
            {
                Ok(step) => prepared.push(step),
                Err(err) => {
                    for (segment, step) in segments.iter_mut().zip(prepared) {
                        let _ = segment.cache.abort_prepared(step);
                    }
                    return Err(err);
                }
            }
        }
        let result = self.forward_prepared(streams, embeds, segments, &mut prepared, rope, phase);
        match result {
            Ok(rows) => {
                for (segment, step) in segments.iter_mut().zip(prepared) {
                    segment.cache.commit_prepared(step)?;
                }
                Ok(rows)
            }
            Err(err) => {
                for (segment, step) in segments.iter_mut().zip(prepared) {
                    let _ = segment.cache.abort_prepared(step);
                }
                Err(err)
            }
        }
    }

    fn forward_prepared(
        &self,
        streams: &Tensor,
        embeds: &[f32],
        segments: &[DeviceMtpSegment<'_>],
        prepared: &mut [PreparedPhysicalPagedStep],
        rope: &Qwen4Rope,
        phase: KernelPhase,
    ) -> Result<DeviceMtpRows> {
        let rows = embeds.len() / self.config.hidden;
        let embeds = Tensor::from_vec(embeds.to_vec(), (rows, self.config.hidden), &self.device)?;
        let mut x = self.fuse(streams, &embeds, phase)?;
        let rope_rows = RopeRows::new(
            rope,
            segments.iter().flat_map(|s| {
                let start = s.cache.context_len();
                (0..s.rows).map(move |t| s.positions.at(start + t))
            }),
            &self.device,
        )?;
        let mixed = self.attn_residual.mix(&x, phase)?;
        let mut at = 0;
        let mut qsa_segments = segments
            .iter()
            .zip(prepared.iter_mut())
            .map(|(segment, prepared)| {
                let rows = at..at + segment.rows;
                at += segment.rows;
                QsaSegment {
                    rows,
                    start: segment.cache.context_len(),
                    plan: segment.positions,
                    cache: &*segment.cache,
                    prepared,
                }
            })
            .collect::<Vec<_>>();
        let out = self.attention.forward(
            &mixed.input.to_dtype(self.dtype)?,
            &mut qsa_segments,
            &rope_rows,
            rope,
            phase,
        )?;
        let inject = mixed
            .inject
            .ok_or_else(|| Error::InferenceError("the Qwen4 MTP mixer has no inject".into()))?;
        x = self.attn_residual.combine(&x, &out, &inject)?;
        let mixed = self.mlp_residual.mix(&x, phase)?;
        let out = self
            .moe
            .forward(&mixed.input.to_dtype(self.dtype)?, phase)?;
        let inject = mixed
            .inject
            .ok_or_else(|| Error::InferenceError("the Qwen4 MTP mixer has no inject".into()))?;
        x = self.mlp_residual.combine(&x, &out, &inject)?;
        let hidden = self.mixer.mix(&x, phase)?.input;
        Ok(DeviceMtpRows { streams: x, hidden })
    }
}
