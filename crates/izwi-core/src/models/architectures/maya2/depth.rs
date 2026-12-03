//! Maya2's depth decoder (`DepthV2`, ~555M): codebooks 1–31 of a frame from
//! the backbone's hidden state and the frame's codebook-0 code, as upstream's
//! fast path serves it (`serve/fast_depth.py`).
//!
//! Level `L` reads the prefix `[in_proj(h) + lvl₀, emb(cb₀, 0), …,
//! emb(cb_{L−1}, L−1)]` through weight group `GROUP_OF_LEVEL[L]`: 4 pre-LN
//! causal self-attention layers (LayerNorm with bias, 16 heads of 64, GELU
//! FFN), each followed by a cross-attention over the speaker memory, then a
//! final LayerNorm and `heads[L−1]`. Levels 1–8 own private groups; levels
//! 9–16, 17–24 and 25–31 share groups 8, 9 and 10, so within a band the K/V
//! of earlier positions are reused and each later level adds one position.
//!
//! The memory is a single token (the ECAPA projection or the learned null),
//! so softmax over it is exactly 1 and each cross-attention reduces to the
//! constant `o(v(memory))`: four vectors per request, computed once.
//!
//! Rows from any requests run in lockstep (every row is at the same level),
//! and every level is sampled on the device ([`super::sampling`]), so a frame
//! is read back once.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use candle_core::{DType, Device, Module, Tensor, D};
use candle_nn::{LayerNorm, VarBuilder};

use super::config::{CODEBOOKS, CODEBOOK_SIZE, DEPTH_LEVELS};
use super::sampling::sample_depth_level;
use crate::backends::BackendKind;
use crate::error::{Error, Result};
use crate::kernels::counter_noise;
use crate::kernels::cpu_rows_linear::DenseWeight;
use crate::kernels::cuda::shape_graphs::{ShapeGraphLimits, ShapeGraphs};
use crate::models::shared::attention::flash::try_fused_self_attention;

/// Kill switch for the depth decoder's CUDA frame graphs (a boolean; on
/// when unset). Load pricing and the decoder read it.
pub(crate) const MAYA2_DEPTH_GRAPHS_ENV: &str = "IZWI_MAYA2_DEPTH_GRAPHS";

fn depth_graphs_requested() -> bool {
    static ON: crate::env::ReadOnce<bool> =
        crate::env::ReadOnce::new(|| crate::env::flag_or(MAYA2_DEPTH_GRAPHS_ENV, true));
    ON.get()
}

/// The rows every graphed frame runs: the padded row group, so a graphed
/// frame's matmuls are the eager frame's shapes, and spare rows are zero
/// rows (key 0, code 0), so a row's codes never depend on the rows beside
/// it.
pub(crate) const DEPTH_GRAPH_ROWS: usize = DEPTH_ROW_GROUP;

const MIB: u64 = 1024 * 1024;

/// What the depth graphs may hold: one graph per input dtype (the sampling
/// is the fixed depth policy). A 32-row frame's working set is the frame's
/// Gumbel noise (`[32, 31, 2048]` F32, 8 MiB), 31 levels of `[32, 2048]`
/// logits and their sorts, and a band's dense K/V (at most 8 positions of
/// `[32, 16, 64]` per layer); the retained buffers are its inputs and its
/// `[32, 32]` codes.
const DEPTH_GRAPH_LIMITS: ShapeGraphLimits = ShapeGraphLimits {
    max_graphs: 2,
    retained_bytes: 16 * MIB,
    pool_bytes: 112 * MIB,
};

/// Device bytes a load on `backend` prices for the depth graphs, which the
/// load's self-check allocates: zero off CUDA or with the graphs switched
/// off.
pub(crate) fn maya2_depth_graph_device_bytes(backend: BackendKind) -> u64 {
    if backend == BackendKind::Cuda && depth_graphs_requested() {
        DEPTH_GRAPH_LIMITS.device_bytes()
    } else {
        0
    }
}

/// A frame graph's key: its hidden states' dtype and the depth policy
/// (temperature bits, top-k), which the graph bakes in.
type DepthGraphKey = (DType, u32, usize);

/// The depth decoder's frame graphs ([`Maya2Depth::resolve_graphs`]), or why
/// there are none, and how many frames ran through them.
struct DepthGraphs {
    graphs: std::result::Result<ShapeGraphs<DepthGraphKey>, String>,
    graphed_frames: AtomicU64,
    /// Frames of more rows than [`DEPTH_GRAPH_ROWS`], run eagerly.
    eager_frames: AtomicU64,
}

impl DepthGraphs {
    fn off(reason: &str) -> Self {
        Self {
            graphs: Err(reason.into()),
            graphed_frames: AtomicU64::new(0),
            eager_frames: AtomicU64::new(0),
        }
    }
}

const LAYERS: usize = 4;
const GROUPS: usize = 11;
const LAYER_NORM_EPS: f64 = 1e-5;

/// The depth decoder's sizes: [`DepthGeometry::RELEASE`] in production,
/// small ones in tests.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DepthGeometry {
    pub width: usize,
    pub heads: usize,
    pub ffn: usize,
    pub rank: usize,
    pub backbone_width: usize,
    pub ecapa_dim: usize,
    pub codebook_size: usize,
}

impl DepthGeometry {
    pub const RELEASE: Self = Self {
        width: 1_024,
        heads: 16,
        ffn: 3_072,
        rank: 128,
        backbone_width: 2_048,
        ecapa_dim: 192,
        codebook_size: CODEBOOK_SIZE,
    };

    fn head_dim(&self) -> usize {
        self.width / self.heads
    }
}

/// The weight group of each level (index 0, codebook 0, is the backbone's).
pub const GROUP_OF_LEVEL: [usize; CODEBOOKS] = [
    usize::MAX,
    0,
    1,
    2,
    3,
    4,
    5,
    6,
    7,
    8,
    8,
    8,
    8,
    8,
    8,
    8,
    8,
    9,
    9,
    9,
    9,
    9,
    9,
    9,
    9,
    10,
    10,
    10,
    10,
    10,
    10,
    10,
];

/// Kill switch for the depth decoder's Metal kernels.
pub(crate) const METAL_DEPTH_KERNELS_ENV: &str = "IZWI_MAYA2_METAL_DEPTH_KERNELS";

/// Kill switch for the depth decoder's CUDA kernels.
pub(crate) const CUDA_DEPTH_KERNELS_ENV: &str = "IZWI_MAYA2_CUDA_DEPTH_KERNELS";

/// Whether the depth decoder on `device` splits heads, attends causally
/// and samples through `kernels::depth_ops`: on Metal unless
/// `IZWI_MAYA2_METAL_DEPTH_KERNELS` is off, on CUDA unless
/// `IZWI_MAYA2_CUDA_DEPTH_KERNELS` is, never on the CPU.
pub(crate) fn depth_kernels(device: &Device) -> bool {
    static METAL: crate::env::ReadOnce<bool> =
        crate::env::ReadOnce::new(|| crate::env::flag_or(METAL_DEPTH_KERNELS_ENV, true));
    static CUDA: crate::env::ReadOnce<bool> =
        crate::env::ReadOnce::new(|| crate::env::flag_or(CUDA_DEPTH_KERNELS_ENV, true));
    (device.is_metal() && METAL.get()) || (device.is_cuda() && CUDA.get())
}

struct DepthLayer {
    n1: LayerNorm,
    qkv: DenseWeight,
    o: DenseWeight,
    n2: LayerNorm,
    f1: DenseWeight,
    f2: DenseWeight,
}

pub struct Maya2Depth {
    geometry: DepthGeometry,
    dtype: DType,
    device: Device,
    in_proj: DenseWeight,
    level0: Tensor,
    /// `code_up(code_lo[c + k·2048]) + level_emb[k + 1]`, `[31·2048, 1024]`.
    embed: Tensor,
    groups: Vec<Vec<DepthLayer>>,
    /// The value half of each cross layer's `kv` and its output projection.
    cross_v: Vec<Tensor>,
    cross_o: Vec<Tensor>,
    norm: LayerNorm,
    heads: Vec<DenseWeight>,
    spk_proj: Tensor,
    null_mem: Tensor,
    graphs: DepthGraphs,
}

/// `x` `[.., in]` · `weight`ᵀ, every request's rows rounded as they are
/// alone.
fn linear(x: &Tensor, weight: &DenseWeight) -> Result<Tensor> {
    match weight {
        DenseWeight::Tensor(weight) => linear_tensor(x, weight),
        DenseWeight::CpuRows(weight) => {
            // Dot products row by row: the same bits in any batch.
            let mut dims = x.dims().to_vec();
            let inner = dims.pop().unwrap_or(0);
            let rows = dims.iter().product::<usize>();
            let out = weight.forward_rows_apart(&x.reshape((rows, inner))?)?;
            dims.push(weight.out_features());
            Ok(out.reshape(dims)?)
        }
    }
}

fn linear_tensor(x: &Tensor, weight: &Tensor) -> Result<Tensor> {
    if x.device().is_cuda() {
        return padded_group_linear(x, weight);
    }
    // Each request's rows on their own: a matmul's kernel and tiles follow
    // its row count, so rows folded with another request's would round
    // differently from the same rows alone, and a request would sound
    // different under load.
    let batch = x.dim(0)?;
    if batch > 1 {
        let rows = (0..batch)
            .map(|row| linear_tensor(&x.narrow(0, row, 1)?, weight))
            .collect::<Result<Vec<_>>>()?;
        return Ok(Tensor::cat(&rows, 0)?);
    }
    // One 2-D matmul over the request's rows: `broadcast_matmul` would copy
    // the broadcast weight on each call, about 50× slower on Metal.
    let mut dims = x.dims().to_vec();
    let inner = dims.pop().unwrap_or(0);
    let rows = dims.iter().product::<usize>();
    let out = x.reshape((rows, inner))?.matmul(&weight.t()?)?;
    dims.push(weight.dim(0)?);
    Ok(out.reshape(dims)?)
}

/// Rows per padded matmul on CUDA (as Maya 2's backbone and Maya1 pad).
const DEPTH_ROW_GROUP: usize = super::backbone::MAX_DECODE_GROUP;

/// `x` `[.., in]` · `weight`ᵀ with every request's rows in fixed groups of
/// [`DEPTH_ROW_GROUP`], the last padded with zeros. Every call, a lone
/// request's included, runs the same `[DEPTH_ROW_GROUP, in]` matmul shape,
/// so each row rounds the same however many requests share the call, and N
/// requests cost one launch per group instead of one per request (the
/// per-request split ran 31 levels × 4 layers × N matmuls a frame).
fn padded_group_linear(x: &Tensor, weight: &Tensor) -> Result<Tensor> {
    let mut dims = x.dims().to_vec();
    let inner = dims.pop().unwrap_or(0);
    let rows = dims.iter().product::<usize>();
    let flat = x.reshape((rows, inner))?;
    let weight_t = weight.t()?;
    let mut groups = Vec::with_capacity(rows.div_ceil(DEPTH_ROW_GROUP).max(1));
    let mut start = 0;
    while start < rows {
        let count = (rows - start).min(DEPTH_ROW_GROUP);
        let group = flat.narrow(0, start, count)?;
        let group = if count < DEPTH_ROW_GROUP {
            group.pad_with_zeros(0, 0, DEPTH_ROW_GROUP - count)?
        } else {
            group.contiguous()?
        };
        groups.push(group.matmul(&weight_t)?.narrow(0, 0, count)?);
        start += count;
    }
    // One group needs no copy to join it.
    let out = if groups.len() == 1 {
        groups.pop().expect("one group")
    } else {
        Tensor::cat(&groups, 0)?
    };
    dims.push(weight.dim(0)?);
    Ok(out.reshape(dims)?)
}

impl Maya2Depth {
    /// Load from `vb` (the `depth` prefix) in `vb`'s dtype.
    pub fn load(vb: VarBuilder, geometry: DepthGeometry) -> Result<Self> {
        let DepthGeometry {
            width,
            ffn,
            rank,
            backbone_width,
            ecapa_dim,
            codebook_size,
            ..
        } = geometry;
        let dtype = vb.dtype();
        let device = vb.device().clone();
        let layer_norm = |vb: VarBuilder| -> Result<LayerNorm> {
            Ok(candle_nn::layer_norm(width, LAYER_NORM_EPS, vb)?)
        };
        let groups = (0..GROUPS)
            .map(|group| {
                (0..LAYERS)
                    .map(|layer| {
                        let vb = vb.pp(format!("groups.{group}.{layer}"));
                        Ok(DepthLayer {
                            n1: layer_norm(vb.pp("n1"))?,
                            qkv: DenseWeight::new(vb.get((3 * width, width), "qkv.weight")?)?,
                            o: DenseWeight::new(vb.get((width, width), "o.weight")?)?,
                            n2: layer_norm(vb.pp("n2"))?,
                            f1: DenseWeight::new(vb.get((ffn, width), "f1.weight")?)?,
                            f2: DenseWeight::new(vb.get((width, ffn), "f2.weight")?)?,
                        })
                    })
                    .collect::<Result<Vec<_>>>()
            })
            .collect::<Result<Vec<_>>>()?;
        let mut cross_v = Vec::with_capacity(LAYERS);
        let mut cross_o = Vec::with_capacity(LAYERS);
        for layer in 0..LAYERS {
            let cross = vb.pp(format!("cross.{layer}"));
            let kv = cross.get((2 * width, width), "kv.weight")?;
            cross_v.push(kv.narrow(0, width, width)?.to_dtype(DType::F32)?);
            cross_o.push(
                cross
                    .get((width, width), "o.weight")?
                    .to_dtype(DType::F32)?,
            );
        }
        let level_emb = vb.get((CODEBOOKS, width), "level_emb.weight")?;
        // The prefix table in F32, then the model dtype.
        let code_lo = vb.get((DEPTH_LEVELS * codebook_size, rank), "code_lo.weight")?;
        let code_up = vb.get((width, rank), "code_up.weight")?;
        let embed = code_lo
            .to_dtype(DType::F32)?
            .matmul(&code_up.to_dtype(DType::F32)?.t()?)?
            .reshape((DEPTH_LEVELS, codebook_size, width))?
            .broadcast_add(
                &level_emb
                    .narrow(0, 1, DEPTH_LEVELS)?
                    .to_dtype(DType::F32)?
                    .unsqueeze(1)?,
            )?
            .reshape((DEPTH_LEVELS * codebook_size, width))?
            .to_dtype(dtype)?;
        let heads = (0..DEPTH_LEVELS)
            .map(|level| {
                Ok(DenseWeight::new(vb.get(
                    (codebook_size, width),
                    &format!("heads.{level}.weight"),
                )?)?)
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            in_proj: DenseWeight::new(vb.get((width, backbone_width), "in_proj.weight")?)?,
            level0: level_emb.get(0)?,
            embed,
            groups,
            cross_v,
            cross_o,
            norm: layer_norm(vb.pp("norm"))?,
            heads,
            spk_proj: vb
                .get((width, ecapa_dim), "spk_proj_ecapa.weight")?
                .to_dtype(DType::F32)?,
            null_mem: vb
                .get((1, 1, width), "null_mem")?
                .reshape(width)?
                .to_dtype(DType::F32)?,
            geometry,
            dtype,
            device,
            graphs: DepthGraphs::off("not resolved"),
        })
    }

    pub fn geometry(&self) -> DepthGeometry {
        self.geometry
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// The four cross-attention constants `[LAYERS, 1024]` (model dtype) of a
    /// speaker: its L2-normalised ECAPA embedding `[192]`, or the learned
    /// null memory without one. Computed in F32.
    pub fn cross_constants(&self, ecapa: Option<&Tensor>) -> Result<Tensor> {
        let memory = match ecapa {
            Some(ecapa) => linear_tensor(
                &ecapa
                    .to_dtype(DType::F32)?
                    .to_device(&self.device)?
                    .reshape((1, self.geometry.ecapa_dim))?,
                &self.spk_proj,
            )?,
            None => self.null_mem.reshape((1, self.geometry.width))?,
        };
        let rows = self
            .cross_v
            .iter()
            .zip(&self.cross_o)
            .map(|(v, o)| linear_tensor(&linear_tensor(&memory, v)?, o))
            .collect::<Result<Vec<_>>>()?;
        Ok(Tensor::cat(&rows, 0)?.to_dtype(self.dtype)?)
    }

    /// The prefix embedding of code `codes` `[B]` at level index `k` (the
    /// position after it).
    fn prefix_embedding(&self, codes: &Tensor, k: usize) -> Result<Tensor> {
        let offset = Tensor::new((k * self.geometry.codebook_size) as u32, &self.device)?;
        Ok(self
            .embed
            .index_select(&codes.broadcast_add(&offset)?, 0)?
            .unsqueeze(1)?)
    }

    /// One frame for `B` rows: backbone hidden states `h` `[B, 2048]`, their
    /// codebook-0 codes `cb0` `[B]` (U32), cross constants `cross`
    /// `[B, 4, 1024]` and Gumbel noise `gumbel` `[B, 31, 2048]`. Returns the
    /// frame's 32 codes per row, `[B, 32]` U32, on the device.
    pub fn generate_frame(
        &self,
        h: &Tensor,
        cb0: &Tensor,
        cross: &Tensor,
        gumbel: &Tensor,
        temperature: f32,
        top_k: usize,
    ) -> Result<Tensor> {
        self.run_levels(h, cb0, cross, |level, logits| {
            let noise = gumbel.narrow(1, level - 1, 1)?.squeeze(1)?;
            sample_depth_level(logits, temperature, top_k, &noise)
        })
    }

    /// [`Self::generate_frame`] with each row's Gumbel noise generated on
    /// the device from its key ([`super::sampling::depth_noise_key`]), as
    /// `depth_counter_gumbel` generates it: through the frame graph when the
    /// graphs are on and the frame has at most [`DEPTH_GRAPH_ROWS`] rows
    /// (spare rows zero), else eagerly. The codes are the same bits either
    /// way: the graph runs the eager frame's matmul shapes, and every other
    /// op works row by row.
    pub fn generate_frame_keyed(
        &self,
        h: &Tensor,
        cb0: &Tensor,
        cross: &Tensor,
        keys: &[u64],
        temperature: f32,
        top_k: usize,
    ) -> Result<Tensor> {
        let rows = h.dim(0)?;
        if keys.len() != rows {
            return Err(Error::InvalidInput(
                "Maya2 depth rows and noise keys disagree".into(),
            ));
        }
        let graphs = match &self.graphs.graphs {
            Ok(graphs) if graphs.is_on() => Some(graphs),
            _ => None,
        };
        match graphs {
            Some(graphs) if rows <= DEPTH_GRAPH_ROWS => {
                let codes = self.run_padded(h, cb0, cross, keys, &|inputs: &[Tensor]| {
                    self.run_frame_graph(graphs, temperature, top_k, inputs)
                })?;
                self.graphs.graphed_frames.fetch_add(1, Relaxed);
                Ok(codes)
            }
            graphs => {
                if graphs.is_some() {
                    self.graphs.eager_frames.fetch_add(1, Relaxed);
                }
                let keys = Tensor::from_vec(
                    keys.iter().map(|&key| key as i64).collect::<Vec<_>>(),
                    rows,
                    &self.device,
                )?;
                self.keyed_frame(
                    &[h.clone(), cb0.clone(), cross.clone(), keys],
                    temperature,
                    top_k,
                )
            }
        }
    }

    /// `run` over a frame's inputs padded to [`DEPTH_GRAPH_ROWS`] rows (zero
    /// hiddens, codes, speakers and keys), its codes narrowed back to the
    /// frame's rows.
    fn run_padded(
        &self,
        h: &Tensor,
        cb0: &Tensor,
        cross: &Tensor,
        keys: &[u64],
        run: &dyn Fn(&[Tensor]) -> Result<Tensor>,
    ) -> Result<Tensor> {
        let rows = h.dim(0)?;
        let spare = DEPTH_GRAPH_ROWS - rows;
        let mut padded_keys = keys.iter().map(|&key| key as i64).collect::<Vec<_>>();
        padded_keys.resize(DEPTH_GRAPH_ROWS, 0);
        let inputs = [
            h.pad_with_zeros(0, 0, spare)?,
            cb0.pad_with_zeros(0, 0, spare)?,
            cross.pad_with_zeros(0, 0, spare)?,
            Tensor::from_vec(padded_keys, DEPTH_GRAPH_ROWS, &self.device)?,
        ];
        Ok(run(&inputs)?.narrow(0, 0, rows)?.contiguous()?)
    }

    /// One frame's codes `[B, 32]` from `inputs`: hidden states `[B, 2048]`,
    /// codebook-0 codes `[B]` (U32), cross constants `[B, 4, 1024]` and each
    /// row's noise key `[B]` (I64, the key's bits). The noise is generated
    /// on the device (`counter_noise::gumbel_rows`), so the frame is a pure
    /// function of its inputs and the weights and a CUDA graph can capture
    /// it.
    fn keyed_frame(&self, inputs: &[Tensor], temperature: f32, top_k: usize) -> Result<Tensor> {
        let [h, cb0, cross, keys] = inputs else {
            return Err(Error::InferenceError(format!(
                "Maya2 depth frame received {} inputs, expected 4",
                inputs.len()
            )));
        };
        let codes = self.geometry.codebook_size;
        let gumbel = counter_noise::gumbel_rows(keys, DEPTH_LEVELS * codes)?.reshape((
            keys.dim(0)?,
            DEPTH_LEVELS,
            codes,
        ))?;
        self.generate_frame(h, cb0, cross, &gumbel, temperature, top_k)
    }

    /// [`Self::keyed_frame`] over `inputs` through the graph of its key,
    /// pricing what the graph keeps: its stable copy of each input and its
    /// codes.
    fn run_frame_graph(
        &self,
        graphs: &ShapeGraphs<DepthGraphKey>,
        temperature: f32,
        top_k: usize,
        inputs: &[Tensor],
    ) -> Result<Tensor> {
        let bytes = |tensor: &Tensor| (tensor.elem_count() * tensor.dtype().size_in_bytes()) as u64;
        let codes = (DEPTH_GRAPH_ROWS * CODEBOOKS * DType::U32.size_in_bytes()) as u64;
        let retained = inputs.iter().map(bytes).sum::<u64>() + codes;
        let body = |inputs: &[Tensor]| -> Result<Vec<Tensor>> {
            Ok(vec![self.keyed_frame(inputs, temperature, top_k)?])
        };
        let key = (inputs[0].dtype(), temperature.to_bits(), top_k);
        graphs
            .run(key, retained, inputs, &body)?
            .pop()
            .ok_or_else(|| Error::InferenceError("Maya2 depth graph returned nothing".into()))
    }

    /// Turns the frame graphs on (CUDA only, unless
    /// [`MAYA2_DEPTH_GRAPHS_ENV`] is off) once a self-check passes: two
    /// frames of xorshift inputs at `input_dtype` (the backbone's hidden
    /// dtype) under the depth policy, the first captured, both replays
    /// compared with the eager frame bit for bit ([`ShapeGraphs::run`]). A
    /// mismatch or a CUDA error leaves every frame eager, with the reason in
    /// the diagnostics.
    pub(crate) fn resolve_graphs(&mut self, input_dtype: DType, temperature: f32, top_k: usize) {
        let resolved = if depth_graphs_requested() {
            ShapeGraphs::resolve("Maya2 depth decoder", &self.device, DEPTH_GRAPH_LIMITS)
        } else {
            Err(format!("{MAYA2_DEPTH_GRAPHS_ENV} is off"))
        };
        let resolved = resolved.and_then(|graphs| {
            match self.self_check_graphs(&graphs, input_dtype, temperature, top_k) {
                Ok(()) if graphs.is_on() => Ok(graphs),
                Ok(()) => Err(format!(
                    "self-check failed: {}",
                    graphs.diagnostics()["off"]
                )),
                Err(error) => Err(format!("self-check failed: {error}")),
            }
        });
        match &resolved {
            Ok(_) => tracing::info!(
                rows = DEPTH_GRAPH_ROWS,
                "Maya2 depth frames run as CUDA graphs"
            ),
            Err(reason) if self.device.is_cuda() => {
                tracing::warn!(%reason, "Maya2 depth frames run eagerly")
            }
            Err(_) => {}
        }
        self.graphs.graphs = resolved;
    }

    /// Two frames of xorshift inputs through `graphs` (see
    /// [`Self::resolve_graphs`]): the first captures the graph and checks a
    /// replay against the eager frame, the second checks a replay over new
    /// inputs, so a value baked into the graph shows.
    fn self_check_graphs(
        &self,
        graphs: &ShapeGraphs<DepthGraphKey>,
        input_dtype: DType,
        temperature: f32,
        top_k: usize,
    ) -> Result<()> {
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let rows = DEPTH_GRAPH_ROWS;
        let geometry = self.geometry;
        for _ in 0..2 {
            let mut uniform = |count: usize, scale: f32| {
                (0..count)
                    .map(|_| ((next() >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * scale)
                    .collect::<Vec<_>>()
            };
            let h = Tensor::from_vec(
                uniform(rows * geometry.backbone_width, 1.0),
                (rows, geometry.backbone_width),
                &self.device,
            )?
            .to_dtype(input_dtype)?;
            let cross = Tensor::from_vec(
                uniform(rows * LAYERS * geometry.width, 0.1),
                (rows, LAYERS, geometry.width),
                &self.device,
            )?
            .to_dtype(self.dtype)?;
            let cb0 = (0..rows)
                .map(|_| (next() % geometry.codebook_size as u64) as u32)
                .collect::<Vec<_>>();
            let keys = (0..rows).map(|_| next() as i64).collect::<Vec<_>>();
            let inputs = [
                h,
                Tensor::from_vec(cb0, rows, &self.device)?,
                cross,
                Tensor::from_vec(keys, rows, &self.device)?,
            ];
            self.run_frame_graph(graphs, temperature, top_k, &inputs)?;
        }
        Ok(())
    }

    /// The frame graphs' state and counters, for the model diagnostics.
    pub fn graphs_diagnostics(&self) -> serde_json::Value {
        let mut diagnostics = match &self.graphs.graphs {
            Ok(graphs) => graphs.diagnostics(),
            Err(reason) => serde_json::json!({ "off": reason }),
        };
        diagnostics["rows"] = DEPTH_GRAPH_ROWS.into();
        diagnostics["graphed_frames"] = self.graphs.graphed_frames.load(Relaxed).into();
        diagnostics["eager_frames"] = self.graphs.eager_frames.load(Relaxed).into();
        diagnostics
    }

    /// The levels of one frame, `pick` choosing each level's codes `[B]`
    /// from its logits `[B, 2048]` (F32).
    fn run_levels(
        &self,
        h: &Tensor,
        cb0: &Tensor,
        cross: &Tensor,
        mut pick: impl FnMut(usize, &Tensor) -> Result<Tensor>,
    ) -> Result<Tensor> {
        let batch = h.dim(0)?;
        let width = self.geometry.width;
        if cb0.dims() != [batch] || cross.dims() != [batch, LAYERS, width] {
            return Err(Error::InvalidInput(
                "Maya2 depth rows, codes and speakers disagree".into(),
            ));
        }
        let cross = (0..LAYERS)
            .map(|layer| Ok(cross.narrow(1, layer, 1)?))
            .collect::<Result<Vec<_>>>()?;
        let first = linear(&h.to_dtype(self.dtype)?, &self.in_proj)?
            .broadcast_add(&self.level0)?
            .unsqueeze(1)?;
        let mut prefix = vec![first, self.prefix_embedding(cb0, 0)?];
        let mut codes = vec![cb0.clone()];
        // Per layer, the K/V `[B, H, n, d]` of the current shared band.
        let mut band: Vec<Option<(Tensor, Tensor)>> = vec![None; LAYERS];
        let mut previous = usize::MAX;
        for level in 1..CODEBOOKS {
            let group = GROUP_OF_LEVEL[level];
            let positions = level + 1;
            let incremental = group == previous;
            let reused_later = level + 1 < CODEBOOKS && GROUP_OF_LEVEL[level + 1] == group;
            let mut x = if incremental {
                prefix[level].clone()
            } else {
                Tensor::cat(&prefix[..positions], 1)?
            };
            for (layer, block) in self.groups[group].iter().enumerate() {
                let tokens = x.dim(1)?;
                let (q, k, v) = self.project(block, &x)?;
                let attended = if incremental {
                    let (k, v) = match band[layer].take() {
                        Some((pk, pv)) => {
                            (Tensor::cat(&[&pk, &k], 2)?, Tensor::cat(&[&pv, &v], 2)?)
                        }
                        None => {
                            return Err(Error::InferenceError(
                                "Maya2 depth band lost its keys".into(),
                            ))
                        }
                    };
                    let out = attention(&q, &k, &v, false)?;
                    band[layer] = Some((k, v));
                    out
                } else {
                    if reused_later {
                        band[layer] = Some((k.clone(), v.clone()));
                    }
                    if layer == LAYERS - 1 {
                        // Only the final position is read after the last
                        // layer, and it sees every key.
                        x = x.narrow(1, tokens - 1, 1)?;
                        let last = q.narrow(2, tokens - 1, 1)?.contiguous()?;
                        attention(&last, &k, &v, false)?
                    } else {
                        attention(&q, &k, &v, true)?
                    }
                };
                x = self.finish_layer(block, &x, &attended, &cross[layer])?;
            }
            if !reused_later {
                band = vec![None; LAYERS];
            }
            let code = pick(level, &self.level_logits(&x, level)?)?;
            if positions < CODEBOOKS {
                prefix.push(self.prefix_embedding(&code, level)?);
            }
            codes.push(code);
            previous = group;
        }
        Ok(Tensor::stack(&codes, 1)?)
    }

    /// q, k and v `[B, H, T, d]` of `x` `[B, T, width]`.
    fn project(&self, block: &DepthLayer, x: &Tensor) -> Result<(Tensor, Tensor, Tensor)> {
        let (batch, tokens, _) = x.dims3()?;
        let qkv = linear(&block.n1.forward(x)?, &block.qkv)?.reshape((
            batch,
            tokens,
            3,
            self.geometry.heads,
            self.geometry.head_dim(),
        ))?;
        // On Metal one position splits without a copy and the kernel pays
        // from two up; CUDA's rows are strided at any length.
        if (tokens > 1 || self.device.is_cuda()) && depth_kernels(&self.device) {
            if let Some(parts) = crate::kernels::depth_ops::split_heads(&qkv)? {
                return Ok(parts);
            }
        }
        let heads = |index: usize| -> Result<Tensor> {
            Ok(qkv
                .narrow(2, index, 1)?
                .squeeze(2)?
                .transpose(1, 2)?
                .contiguous()?)
        };
        Ok((heads(0)?, heads(1)?, heads(2)?))
    }

    /// The rest of a layer after attention: output projection, FFN and the
    /// speaker's cross constant.
    fn finish_layer(
        &self,
        block: &DepthLayer,
        x: &Tensor,
        attended: &Tensor,
        cross: &Tensor,
    ) -> Result<Tensor> {
        let (batch, tokens, width) = x.dims3()?;
        // `[B, H, 1, d]` is already `[B, 1, width]` in memory: no copy.
        let attended = if tokens == 1 {
            attended.reshape((batch, tokens, width))?
        } else {
            attended.transpose(1, 2)?.reshape((batch, tokens, width))?
        };
        let x = (x + linear(&attended, &block.o)?)?;
        let ffn = linear(
            &linear(&block.n2.forward(&x)?, &block.f1)?.gelu_erf()?,
            &block.f2,
        )?;
        Ok((x + ffn)?.broadcast_add(cross)?)
    }

    /// `heads[level − 1]` of the final norm of `x`'s last position, F32.
    fn level_logits(&self, x: &Tensor, level: usize) -> Result<Tensor> {
        let tokens = x.dim(1)?;
        let last = self
            .norm
            .forward(&x.narrow(1, tokens - 1, 1)?.squeeze(1)?)?;
        Ok(linear(&last, &self.heads[level - 1])?.to_dtype(DType::F32)?)
    }
}

/// Scaled dot-product attention over `[B, H, T, d]`: the fused kernel on a
/// GPU, otherwise in F32; `causal` masks keys after each query (query and
/// key lengths equal).
fn attention(q: &Tensor, k: &Tensor, v: &Tensor, causal: bool) -> Result<Tensor> {
    if causal && depth_kernels(q.device()) {
        let scale = 1.0 / (q.dim(D::Minus1)? as f32).sqrt();
        if let Some(out) = crate::kernels::depth_ops::causal_attention(q, k, v, scale)? {
            return Ok(out);
        }
    }
    if let Some(out) = try_fused_self_attention(q, k, v, None, q.dim(D::Minus1)?, causal)? {
        return Ok(out);
    }
    let dtype = q.dtype();
    let scale = 1.0 / (q.dim(D::Minus1)? as f64).sqrt();
    let q = q.to_dtype(DType::F32)?;
    let k = k.to_dtype(DType::F32)?;
    let v = v.to_dtype(DType::F32)?;
    let mut scores = (q.matmul(&k.t()?)? * scale)?;
    if causal {
        let length = scores.dim(D::Minus1)?;
        let mask = (0..length)
            .flat_map(|query| {
                (0..length).map(move |key| if key > query { f32::NEG_INFINITY } else { 0.0 })
            })
            .collect::<Vec<_>>();
        let mask = Tensor::from_vec(mask, (length, length), q.device())?;
        scores = scores.broadcast_add(&mask)?;
    }
    let weights = candle_nn::ops::softmax_last_dim(&scores)?;
    Ok(weights.matmul(&v)?.to_dtype(dtype)?)
}

#[cfg(test)]
impl Maya2Depth {
    /// Every level's logits for given `codes` `[B, 32]` through upstream's
    /// per-level loop (`DepthV2._forward_loop`): the whole prefix through
    /// every layer for each level, no band reuse.
    fn reference_logits(&self, h: &Tensor, codes: &Tensor, cross: &Tensor) -> Result<Vec<Tensor>> {
        let cross = (0..LAYERS)
            .map(|layer| Ok(cross.narrow(1, layer, 1)?))
            .collect::<Result<Vec<_>>>()?;
        let mut prefix = vec![linear(&h.to_dtype(self.dtype)?, &self.in_proj)?
            .broadcast_add(&self.level0)?
            .unsqueeze(1)?];
        for k in 0..DEPTH_LEVELS {
            let column = codes.narrow(1, k, 1)?.squeeze(1)?.contiguous()?;
            prefix.push(self.prefix_embedding(&column, k)?);
        }
        (1..CODEBOOKS)
            .map(|level| {
                let mut x = Tensor::cat(&prefix[..level + 1], 1)?;
                for (layer, block) in self.groups[GROUP_OF_LEVEL[level]].iter().enumerate() {
                    let (q, k, v) = self.project(block, &x)?;
                    let attended = attention(&q, &k, &v, true)?;
                    x = self.finish_layer(block, &x, &attended, &cross[layer])?;
                }
                self.level_logits(&x, level)
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use candle_nn::VarMap;

    /// Each row of a grouped call equals the same row alone, inside the
    /// first group and past it, and the shape is kept.
    #[test]
    fn padded_group_rows_match_each_row_alone() {
        let device = candle_core::Device::Cpu;
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % 2001) as f32 / 1000.0 - 1.0
        };
        let (requests, positions, inner, outer) = (5, 9, 48, 40);
        let x_values: Vec<f32> = (0..requests * positions * inner).map(|_| next()).collect();
        let w_values: Vec<f32> = (0..outer * inner).map(|_| next()).collect();
        let x = Tensor::from_vec(x_values, (requests, positions, inner), &device).unwrap();
        let weight = Tensor::from_vec(w_values, (outer, inner), &device).unwrap();
        let batched = super::padded_group_linear(&x, &weight).unwrap();
        assert_eq!(batched.dims(), &[requests, positions, outer]);
        let batched = batched.to_vec3::<f32>().unwrap();
        for request in 0..requests {
            let alone = super::padded_group_linear(&x.narrow(0, request, 1).unwrap(), &weight)
                .unwrap()
                .to_vec3::<f32>()
                .unwrap();
            assert_eq!(batched[request], alone[0], "request {request}");
        }
    }

    use super::*;
    use crate::models::architectures::maya2::sampling::{depth_counter_gumbel, depth_gumbel};
    use crate::models::shared::noise::{mix, SplitMix64};

    const TINY: DepthGeometry = DepthGeometry {
        width: 16,
        heads: 2,
        ffn: 24,
        rank: 4,
        backbone_width: 12,
        ecapa_dim: 6,
        codebook_size: 32,
    };

    /// Random weights for every tensor a tiny depth decoder reads.
    fn tiny_depth() -> Maya2Depth {
        let varmap = VarMap::new();
        Maya2Depth::load(
            VarBuilder::from_varmap(&varmap, DType::F32, &Device::Cpu),
            TINY,
        )
        .unwrap();
        let mut seed = 11u64;
        for var in varmap.data().lock().unwrap().values() {
            let shape = var.shape().clone();
            let values = (0..shape.elem_count())
                .map(|_| {
                    seed = mix(seed.wrapping_add(1));
                    ((seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 0.8
                })
                .collect::<Vec<_>>();
            var.set(&Tensor::from_vec(values, shape, &Device::Cpu).unwrap())
                .unwrap();
        }
        Maya2Depth::load(
            VarBuilder::from_varmap(&varmap, DType::F32, &Device::Cpu),
            TINY,
        )
        .unwrap()
    }

    fn random(rows: usize, cols: usize, salt: u64) -> Tensor {
        let values = (0..rows * cols)
            .map(|i| ((mix(i as u64 ^ salt) >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 2.0)
            .collect::<Vec<_>>();
        Tensor::from_vec(values, (rows, cols), &Device::Cpu).unwrap()
    }

    #[test]
    fn band_reuse_matches_the_per_level_loop() {
        let depth = tiny_depth();
        let rows = 3;
        let h = random(rows, TINY.backbone_width, 1);
        let codes = (0..rows * CODEBOOKS)
            .map(|i| (mix(i as u64 + 99) % TINY.codebook_size as u64) as u32)
            .collect::<Vec<_>>();
        let codes = Tensor::from_vec(codes, (rows, CODEBOOKS), &Device::Cpu).unwrap();
        let ecapa = random(1, TINY.ecapa_dim, 2)
            .reshape(TINY.ecapa_dim)
            .unwrap();
        let speakers = [
            depth.cross_constants(Some(&ecapa)).unwrap(),
            depth.cross_constants(None).unwrap(),
            depth
                .cross_constants(Some(&(ecapa * -1.0).unwrap()))
                .unwrap(),
        ];
        let cross = Tensor::stack(&speakers, 0).unwrap();
        let mut fast = Vec::new();
        let cb0 = codes
            .narrow(1, 0, 1)
            .unwrap()
            .squeeze(1)
            .unwrap()
            .contiguous()
            .unwrap();
        let out = depth
            .run_levels(&h, &cb0, &cross, |level, logits| {
                fast.push(logits.clone());
                Ok(codes.narrow(1, level, 1)?.squeeze(1)?.contiguous()?)
            })
            .unwrap();
        assert_eq!(
            out.to_vec2::<u32>().unwrap(),
            codes.to_vec2::<u32>().unwrap()
        );
        let reference = depth.reference_logits(&h, &codes, &cross).unwrap();
        assert_eq!(fast.len(), DEPTH_LEVELS);
        for (level, (a, b)) in fast.iter().zip(&reference).enumerate() {
            let diff = (a - b)
                .unwrap()
                .abs()
                .unwrap()
                .flatten_all()
                .unwrap()
                .max(0)
                .unwrap()
                .to_scalar::<f32>()
                .unwrap();
            assert!(diff < 1e-4, "level {} differs by {diff}", level + 1);
        }
    }

    #[test]
    fn a_rows_frame_does_not_depend_on_its_batch() {
        let depth = tiny_depth();
        let h = random(2, TINY.backbone_width, 5);
        let cb0 = Tensor::new(&[3u32, 17], &Device::Cpu).unwrap();
        let cross = Tensor::stack(
            &[
                depth.cross_constants(None).unwrap(),
                depth.cross_constants(None).unwrap(),
            ],
            0,
        )
        .unwrap();
        let mut a = SplitMix64::new(21);
        let mut b = SplitMix64::new(22);
        let noise = depth_gumbel(
            &mut [&mut a, &mut b],
            DEPTH_LEVELS,
            TINY.codebook_size,
            &Device::Cpu,
        )
        .unwrap();
        let both = depth
            .generate_frame(&h, &cb0, &cross, &noise, 0.7, 4)
            .unwrap()
            .to_vec2::<u32>()
            .unwrap();
        let mut a = SplitMix64::new(21);
        let alone_noise = depth_gumbel(
            &mut [&mut a],
            DEPTH_LEVELS,
            TINY.codebook_size,
            &Device::Cpu,
        )
        .unwrap();
        let alone = depth
            .generate_frame(
                &h.narrow(0, 0, 1).unwrap(),
                &cb0.narrow(0, 0, 1).unwrap(),
                &cross.narrow(0, 0, 1).unwrap(),
                &alone_noise,
                0.7,
                4,
            )
            .unwrap()
            .to_vec2::<u32>()
            .unwrap();
        assert_eq!(alone[0], both[0]);
        assert!(both[0]
            .iter()
            .all(|&code| (code as usize) < TINY.codebook_size));
    }

    /// Every level's logits for row `row`, alone and beside two other rows.
    fn logits_alone_and_batched(
        depth: &Maya2Depth,
        device: &Device,
        row: usize,
    ) -> (Vec<f32>, Vec<f32>) {
        let width = depth.geometry.backbone_width;
        let h = random(3, width, 7)
            .to_device(device)
            .unwrap()
            .to_dtype(depth.dtype)
            .unwrap();
        let cb0 = Tensor::new(&[3u32, 17, 9], device).unwrap();
        let cross = Tensor::stack(&vec![depth.cross_constants(None).unwrap(); 3], 0).unwrap();
        let run = |start: usize, rows: usize, pick: usize| {
            let mut logits = Vec::new();
            depth
                .run_levels(
                    &h.narrow(0, start, rows).unwrap(),
                    &cb0.narrow(0, start, rows).unwrap(),
                    &cross.narrow(0, start, rows).unwrap(),
                    |_, row_logits| {
                        logits.extend(
                            row_logits
                                .narrow(0, pick, 1)?
                                .flatten_all()?
                                .to_vec1::<f32>()?,
                        );
                        Ok(row_logits.argmax(D::Minus1)?.to_dtype(DType::U32)?)
                    },
                )
                .unwrap();
            logits
        };
        (run(row, 1, 0), run(0, 3, row))
    }

    /// A row's logits are the same bits beside other rows as alone, so a
    /// request sounds the same under load: a matmul's kernel follows its
    /// row count, and rows folded together round differently.
    fn max_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max)
    }

    #[test]
    fn a_rows_logits_do_not_depend_on_its_batch() {
        let depth = tiny_depth();
        for row in 0..3 {
            let (alone, batched) = logits_alone_and_batched(&depth, &Device::Cpu, row);
            let diff = max_diff(&alone, &batched);
            assert_eq!(diff, 0.0, "row {row} moves by {diff} beside other rows");
        }
    }

    /// The same on Metal in F16 at the release width, where kernels switch
    /// with the row count.
    #[cfg(feature = "metal")]
    #[test]
    fn a_rows_logits_do_not_depend_on_its_batch_on_metal() {
        use crate::backends::{BackendPreference, DeviceSelector};
        let _lease = crate::backends::metal_test_device_or_skip(
            "a_rows_logits_do_not_depend_on_its_batch_on_metal",
        );
        let profile = DeviceSelector::detect_for_preference(BackendPreference::Metal).unwrap();
        if !matches!(profile.device, Device::Metal(_)) {
            return;
        }
        let geometry = DepthGeometry {
            codebook_size: 64,
            ..DepthGeometry::RELEASE
        };
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F16, &profile.device);
        let depth = Maya2Depth::load(vb, geometry).unwrap();
        for var in varmap.data().lock().unwrap().values() {
            let noise = Tensor::randn(0f32, 0.05, var.shape(), &profile.device)
                .unwrap()
                .to_dtype(DType::F16)
                .unwrap();
            var.set(&noise).unwrap();
        }
        for row in 0..3 {
            let (alone, batched) = logits_alone_and_batched(&depth, &profile.device, row);
            let diff = max_diff(&alone, &batched);
            let first_level = alone
                .chunks(geometry.codebook_size)
                .zip(batched.chunks(geometry.codebook_size))
                .position(|(a, b)| a != b)
                .map(|index| index + 1);
            assert_eq!(
                diff, 0.0,
                "row {row} moves by {diff} beside other rows, first at level {first_level:?}"
            );
        }
    }

    /// A frame run as the graph runs it (rows padded to 32 with zero rows,
    /// the noise generated from key tensors inside the frame) gives each
    /// row the eager frame's codes bit for bit, as does the keyed entry
    /// point without graphs.
    #[test]
    fn padded_keyed_frames_match_the_eager_frame() {
        let depth = tiny_depth();
        for rows in [1usize, 3, DEPTH_GRAPH_ROWS] {
            let h = random(rows, TINY.backbone_width, 40 + rows as u64);
            let cb0 = (0..rows)
                .map(|row| (mix(row as u64 + 7) % TINY.codebook_size as u64) as u32)
                .collect::<Vec<_>>();
            let cb0 = Tensor::from_vec(cb0, rows, &Device::Cpu).unwrap();
            let speakers = (0..rows)
                .map(|row| {
                    let ecapa = random(1, TINY.ecapa_dim, 90 + row as u64)
                        .reshape(TINY.ecapa_dim)
                        .unwrap();
                    depth.cross_constants(Some(&ecapa)).unwrap()
                })
                .collect::<Vec<_>>();
            let cross = Tensor::stack(&speakers, 0).unwrap();
            // The top bit set in some keys: they travel as I64 bits.
            let keys = (0..rows)
                .map(|row| mix(row as u64 + 1000) | ((row as u64 % 2) << 63))
                .collect::<Vec<_>>();
            let gumbel =
                depth_counter_gumbel(&keys, DEPTH_LEVELS, TINY.codebook_size, &Device::Cpu)
                    .unwrap();
            let eager = depth
                .generate_frame(&h, &cb0, &cross, &gumbel, 0.7, 4)
                .unwrap()
                .to_vec2::<u32>()
                .unwrap();
            let padded = depth
                .run_padded(&h, &cb0, &cross, &keys, &|inputs: &[Tensor]| {
                    assert_eq!(inputs[0].dim(0)?, DEPTH_GRAPH_ROWS);
                    depth.keyed_frame(inputs, 0.7, 4)
                })
                .unwrap()
                .to_vec2::<u32>()
                .unwrap();
            assert_eq!(padded, eager, "rows {rows}");
            let keyed = depth
                .generate_frame_keyed(&h, &cb0, &cross, &keys, 0.7, 4)
                .unwrap()
                .to_vec2::<u32>()
                .unwrap();
            assert_eq!(keyed, eager, "rows {rows}");
        }
    }

    /// Off CUDA the graphs never resolve and price nothing; the kill switch
    /// turns their pricing off on CUDA and names itself.
    #[test]
    fn depth_graphs_run_on_cuda_only_and_obey_the_kill_switch() {
        let _env = crate::env_test_lock()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let previous = std::env::var_os(MAYA2_DEPTH_GRAPHS_ENV);
        std::env::remove_var(MAYA2_DEPTH_GRAPHS_ENV);
        assert_eq!(maya2_depth_graph_device_bytes(BackendKind::Cpu), 0);
        assert_eq!(maya2_depth_graph_device_bytes(BackendKind::Metal), 0);
        assert_eq!(maya2_depth_graph_device_bytes(BackendKind::Cuda), 128 * MIB);
        let mut depth = tiny_depth();
        depth.resolve_graphs(DType::F32, 0.7, 4);
        assert_eq!(
            depth.graphs_diagnostics()["off"],
            "shape graphs run on CUDA only"
        );
        std::env::set_var(MAYA2_DEPTH_GRAPHS_ENV, "0");
        assert_eq!(maya2_depth_graph_device_bytes(BackendKind::Cuda), 0);
        depth.resolve_graphs(DType::F32, 0.7, 4);
        let off = depth.graphs_diagnostics()["off"]
            .as_str()
            .unwrap()
            .to_owned();
        match previous {
            Some(value) => std::env::set_var(MAYA2_DEPTH_GRAPHS_ENV, value),
            None => std::env::remove_var(MAYA2_DEPTH_GRAPHS_ENV),
        }
        assert!(off.contains(MAYA2_DEPTH_GRAPHS_ENV), "{off}");
    }

    #[test]
    fn bands_are_contiguous_runs() {
        assert_eq!(GROUP_OF_LEVEL[1..9], [0, 1, 2, 3, 4, 5, 6, 7]);
        assert!(GROUP_OF_LEVEL[9..17].iter().all(|&g| g == 8));
        assert!(GROUP_OF_LEVEL[17..25].iter().all(|&g| g == 9));
        assert!(GROUP_OF_LEVEL[25..32].iter().all(|&g| g == 10));
    }
}

/// Each op of a depth level timed on Metal at the release shapes, so a slow
/// kernel path shows in `--nocapture` output.
#[cfg(all(test, feature = "metal"))]
mod metal_timing {
    use std::time::Instant;

    use super::*;
    use crate::backends::{BackendPreference, DeviceSelector};

    fn time(label: &str, iterations: usize, device: &Device, mut op: impl FnMut() -> Tensor) {
        let warm = op();
        warm.to_dtype(DType::F32)
            .unwrap()
            .sum_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        let started = Instant::now();
        let mut last = None;
        for _ in 0..iterations {
            last = Some(op());
        }
        last.unwrap()
            .to_dtype(DType::F32)
            .unwrap()
            .sum_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        device.synchronize().unwrap();
        let per = started.elapsed().as_secs_f64() * 1e6 / iterations as f64;
        eprintln!("{label:<40} {per:>9.1} µs");
    }

    #[test]
    #[ignore = "timing on Metal"]
    fn depth_ops_on_metal_are_timed() {
        let _lease = crate::backends::metal_test_device_or_skip("depth_ops_on_metal_are_timed");
        let profile = DeviceSelector::detect_for_preference(BackendPreference::Metal).unwrap();
        if !matches!(profile.device, Device::Metal(_)) {
            return;
        }
        let device = profile.device;
        let f16 = |shape: &[usize]| {
            Tensor::randn(0f32, 0.02, shape, &device)
                .unwrap()
                .to_dtype(DType::F16)
                .unwrap()
        };
        let n = 200;
        let w_qkv = f16(&[3072, 1024]);
        let w_head = f16(&[2048, 1024]);
        for tokens in [1usize, 9] {
            let x = f16(&[1, tokens, 1024]);
            time(
                &format!("linear qkv x[1,{tokens},1024]"),
                n,
                &device,
                || linear_tensor(&x, &w_qkv).unwrap(),
            );
            let x2 = x.reshape((tokens, 1024)).unwrap();
            time(
                &format!("matmul 2-D x[{tokens},1024]·wᵀ"),
                n,
                &device,
                || x2.matmul(&w_qkv.t().unwrap()).unwrap(),
            );
        }
        let ln = candle_nn::LayerNorm::new(f16(&[1024]), f16(&[1024]), LAYER_NORM_EPS);
        let x = f16(&[1, 9, 1024]);
        time("layer_norm [1,9,1024]", n, &device, || {
            ln.forward(&x).unwrap()
        });
        let q = f16(&[1, 16, 9, 64]);
        time("attention causal [1,16,9,64]", n, &device, || {
            attention(&q, &q, &q, true).unwrap()
        });
        time("attention [1,16,1,64]x9", n, &device, || {
            attention(&q.narrow(2, 8, 1).unwrap(), &q, &q, false).unwrap()
        });
        let last = f16(&[1, 1024]);
        time(
            "head logits [1,1024]·[2048]ᵀ → F32",
            n,
            &device,
            || {
                linear_tensor(&last, &w_head)
                    .unwrap()
                    .to_dtype(DType::F32)
                    .unwrap()
            },
        );
        let logits = Tensor::randn(0f32, 1.0, (1, 2048), &device).unwrap();
        let gumbel = Tensor::randn(0f32, 1.0, (1, 2048), &device).unwrap();
        time("sample_depth_level [1,2048]", n, &device, || {
            sample_depth_level(&logits, 0.7, 64, &gumbel).unwrap()
        });
        time("sort_last_dim [2,1024]", n, &device, || {
            logits
                .reshape((2, 1024))
                .unwrap()
                .sort_last_dim(false)
                .unwrap()
                .0
        });
        let table = f16(&[CODEBOOKS * CODEBOOK_SIZE, 1024]);
        let code = Tensor::new(&[5u32], &device).unwrap();
        time("prefix embedding gather", n, &device, || {
            let offset = Tensor::new(2048u32, &device).unwrap();
            table
                .index_select(&code.broadcast_add(&offset).unwrap(), 0)
                .unwrap()
        });
        time("gelu_erf [1,9,3072]", n, &device, || {
            f16(&[1, 9, 3072]).gelu_erf().unwrap()
        });
        let a = f16(&[1, 9, 1024]);
        time("add [1,9,1024]", n, &device, || (&a + &a).unwrap());
        use crate::kernels::depth_ops as ops;
        for tokens in [1usize, 9, 24] {
            let q = f16(&[1, 16, tokens, 64]);
            time(&format!("kernel causal T={tokens}"), n, &device, || {
                ops::causal_attention(&q, &q, &q, 0.125).unwrap().unwrap()
            });
            time(&format!("sdpa causal T={tokens}"), n, &device, || {
                try_fused_self_attention(&q, &q, &q, None, 64, true)
                    .unwrap()
                    .unwrap()
            });
            let packed = f16(&[1, tokens, 3, 16, 64]);
            time(&format!("kernel split T={tokens}"), n, &device, || {
                ops::split_heads(&packed).unwrap().unwrap().2
            });
            time(&format!("eager split T={tokens}"), n, &device, || {
                let part = |i: usize| {
                    packed
                        .narrow(2, i, 1)
                        .unwrap()
                        .squeeze(2)
                        .unwrap()
                        .transpose(1, 2)
                        .unwrap()
                        .contiguous()
                        .unwrap()
                };
                part(0);
                part(1);
                part(2)
            });
        }
        time("kernel sampler [1,2048]", n, &device, || {
            ops::topk_gumbel_argmax(&logits, &gumbel, 1.0 / 0.7, 64)
                .unwrap()
                .unwrap()
        });
        time("qkv split contiguous", n, &device, || {
            f16(&[1, 9, 3, 16, 64])
                .narrow(2, 0, 1)
                .unwrap()
                .squeeze(2)
                .unwrap()
                .transpose(1, 2)
                .unwrap()
                .contiguous()
                .unwrap()
        });
    }
}
