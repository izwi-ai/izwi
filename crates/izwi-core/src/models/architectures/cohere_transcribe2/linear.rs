//! The family's linear layers in each backend's resident form.
//!
//! Every layer takes and returns F32 rows: `[rows, in]` to `[rows, out]`.

use candle_core::{DType, Device, Module, Shape, Tensor};
use candle_nn::VarBuilder;

use crate::error::{Error, Result};
use crate::kernels::cpu_rows_linear::{cpu_rows_linear_enabled, few_rows_product};
use crate::kernels::f16_weight_linear::F16WeightLinear;

use super::precision::WeightForm;

/// Where a load reads its tensors.
///
/// Tensors kept in F32 are read on the model's device. Dense projections
/// kept in F16 are read on the host instead, joined and rescaled there, and
/// uploaded once in F16: read on the device, their F32 forms would stay in
/// the device's buffer pool after the load.
#[derive(Clone)]
pub(crate) struct WeightSource<'a> {
    plain: VarBuilder<'a>,
    dense: VarBuilder<'a>,
}

impl<'a> WeightSource<'a> {
    /// `plain` is on the model's device; `dense` is where projection
    /// weights and biases are read.
    pub(crate) fn new(plain: VarBuilder<'a>, dense: VarBuilder<'a>) -> Self {
        Self { plain, dense }
    }

    pub(crate) fn pp<S: ToString>(&self, name: S) -> Self {
        let name = name.to_string();
        Self {
            plain: self.plain.pp(&name),
            dense: self.dense.pp(&name),
        }
    }

    /// The model's device.
    pub(crate) fn device(&self) -> &Device {
        self.plain.device()
    }

    /// A tensor kept in F32, on the model's device.
    pub(crate) fn get<S: Into<Shape>>(&self, shape: S, name: &str) -> candle_core::Result<Tensor> {
        self.plain.get(shape, name)
    }

    /// A projection's weight or bias, for [`Dense::new`].
    pub(crate) fn dense<S: Into<Shape>>(
        &self,
        shape: S,
        name: &str,
    ) -> candle_core::Result<Tensor> {
        self.dense.get(shape, name)
    }
}

/// `IZWI_COHERE_TRANSCRIBE2_FUSED_BIAS`: on CUDA a dense layer's bias is
/// added to its product in place in one launch
/// ([`crate::kernels::cuda::bias_rows`]) instead of Candle's broadcast add,
/// which reads the product and writes a new tensor: an encoder block has
/// eight of them. The bits are the same; `0` keeps the broadcast add. Other
/// backends always run Candle's.
pub(crate) const COHERE_TRANSCRIBE2_FUSED_BIAS_ENV: &str = "IZWI_COHERE_TRANSCRIBE2_FUSED_BIAS";

fn fuses_bias(product: &Tensor) -> bool {
    static ENABLED: crate::env::ReadOnce<bool> =
        crate::env::ReadOnce::new(|| crate::env::flag_or(COHERE_TRANSCRIBE2_FUSED_BIAS_ENV, true));
    product.device().is_cuda()
        && product.is_contiguous()
        && crate::kernels::cuda::bias_rows::serves(product.device(), product.dtype())
        && ENABLED.get()
}

/// `y = x W^T + b`.
#[derive(Debug, Clone)]
pub(crate) struct Dense {
    weight: DenseWeight,
    /// F32, `[out]`; `None` when the weight form carries it.
    bias: Option<Tensor>,
    in_features: usize,
    out_features: usize,
}

#[derive(Debug, Clone)]
enum DenseWeight {
    /// The transposed weight `[in, out]`, contiguous, in F32.
    F32(Tensor),
    /// The weight `[out, in]`, contiguous, in F32 on the CPU: a call of a
    /// few rows runs as threaded dot products over it.
    F32Rows(Tensor),
    /// The weight in F16 with its F32 bias.
    F16(F16WeightLinear),
    /// The weight `[out, in]`, contiguous, in F32 on CUDA: its products run
    /// in TF32 on tensor cores.
    Tf32(Tensor),
    /// The weight `[out, in]`, contiguous, in BF16 on CUDA: a product rounds
    /// its rows to BF16 and accumulates and writes F32.
    Bf16(Tensor),
}

impl Dense {
    /// A layer from a `[out, in]` weight and an `[out]` bias in any float
    /// dtype and on any device, kept on `device` in `form`.
    pub(crate) fn new(
        device: &Device,
        form: WeightForm,
        weight: &Tensor,
        bias: Option<&Tensor>,
    ) -> Result<Self> {
        let (out_features, in_features) = weight.dims2()?;
        if let Some(bias) = bias {
            if bias.dims() != [out_features] {
                return Err(Error::ModelLoadError(format!(
                    "linear bias {:?} does not match {out_features} outputs",
                    bias.dims()
                )));
            }
        }
        let f32_bias = || {
            bias.map(|bias| bias.to_device(device)?.to_dtype(DType::F32))
                .transpose()
        };
        let (weight, bias) = match form {
            WeightForm::Tf32 if crate::kernels::cuda::tf32_gemm::serves(device, DType::F32) => (
                DenseWeight::Tf32(
                    weight
                        .to_device(device)?
                        .to_dtype(DType::F32)?
                        .contiguous()?,
                ),
                f32_bias()?,
            ),
            // The checkpoint is BF16 and the loader only joins weights or
            // scales them by powers of two, so the cast back loses nothing.
            WeightForm::Bf16 if crate::kernels::cuda::bf16_gemm::serves(device) => (
                DenseWeight::Bf16(
                    weight
                        .to_device(device)?
                        .to_dtype(DType::BF16)?
                        .contiguous()?,
                ),
                f32_bias()?,
            ),
            WeightForm::F32 | WeightForm::Tf32 | WeightForm::Bf16 => (
                DenseWeight::F32(
                    weight
                        .to_device(device)?
                        .to_dtype(DType::F32)?
                        .t()?
                        .contiguous()?,
                ),
                bias.map(|bias| bias.to_device(device)?.to_dtype(DType::F32))
                    .transpose()?,
            ),
            WeightForm::F16 => (
                DenseWeight::F16(F16WeightLinear::new(weight, bias, device)?),
                None,
            ),
        };
        Ok(Self {
            weight,
            bias,
            in_features,
            out_features,
        })
    }

    /// This layer as a decode step calls it. Candle's CPU matmul gives a
    /// one-row product one thread and the platform's SGEMM its fixed costs:
    /// a decode step on an M1 Pro spent two thirds of its time there. On
    /// the CPU the F32 weight is kept `[out, in]` instead, and a call of up
    /// to [`DOT_ROWS`](crate::kernels::cpu_rows_linear::DOT_ROWS) rows runs
    /// as threaded dot products, each in one fixed order whatever the row
    /// count (`IZWI_CPU_ROWS_LINEAR=0` keeps the matmul). Other forms and
    /// devices are returned as they are.
    pub(crate) fn for_decode_steps(mut self) -> Result<Self> {
        if let DenseWeight::F32(transposed) = &self.weight {
            if transposed.device().is_cpu() && cpu_rows_linear_enabled() {
                self.weight = DenseWeight::F32Rows(transposed.t()?.contiguous()?);
            }
        }
        Ok(self)
    }

    pub(crate) fn in_features(&self) -> usize {
        self.in_features
    }

    pub(crate) fn out_features(&self) -> usize {
        self.out_features
    }

    /// Bytes this layer keeps resident.
    pub(crate) fn resident_bytes(&self) -> usize {
        let weight = match &self.weight {
            DenseWeight::F32(weight) | DenseWeight::F32Rows(weight) | DenseWeight::Tf32(weight) => {
                weight.elem_count() * 4
            }
            DenseWeight::F16(linear) => linear.resident_bytes(),
            DenseWeight::Bf16(weight) => weight.elem_count() * 2,
        };
        weight + self.bias.as_ref().map_or(0, |bias| bias.elem_count() * 4)
    }

    /// Whether [`Self::bf16_product`] serves: a BF16 weight.
    pub(crate) fn takes_bf16_rows(&self) -> bool {
        matches!(self.weight, DenseWeight::Bf16(_))
    }

    /// The product alone, F32 `[rows, out]`, of rows already in BF16. The
    /// caller adds [`Self::bias`].
    pub(crate) fn bf16_product(&self, rows: &Tensor) -> Result<Tensor> {
        let DenseWeight::Bf16(weight) = &self.weight else {
            return Err(Error::InferenceError(
                "a Cohere Transcribe 2 projection holds no BF16 weight".into(),
            ));
        };
        Ok(crate::kernels::cuda::bf16_gemm::matmul_t(rows, weight)?)
    }

    pub(crate) fn bias(&self) -> Option<&Tensor> {
        self.bias.as_ref()
    }

    pub(crate) fn forward(&self, rows: &Tensor) -> Result<Tensor> {
        let product = match &self.weight {
            DenseWeight::F32(weight) => rows.matmul(weight)?,
            DenseWeight::F32Rows(weight) => match few_rows_product(weight, rows)? {
                Some(product) => product,
                None => rows.matmul(&weight.t()?)?,
            },
            DenseWeight::F16(linear) => linear.forward(rows)?,
            DenseWeight::Tf32(weight) => {
                let mut shape = rows.dims().to_vec();
                let flat =
                    rows.reshape((rows.elem_count() / self.in_features, self.in_features))?;
                let product = crate::kernels::cuda::tf32_gemm::matmul_t(&flat, weight)?;
                if let Some(last) = shape.last_mut() {
                    *last = self.out_features;
                }
                product.reshape(shape)?
            }
            DenseWeight::Bf16(weight) => {
                let mut shape = rows.dims().to_vec();
                let flat = rows
                    .reshape((rows.elem_count() / self.in_features, self.in_features))?
                    .to_dtype(DType::BF16)?;
                let product = crate::kernels::cuda::bf16_gemm::matmul_t(&flat, weight)?;
                if let Some(last) = shape.last_mut() {
                    *last = self.out_features;
                }
                product.reshape(shape)?
            }
        };
        match &self.bias {
            // The product is this call's own tensor, so on CUDA the bias is
            // added to it in place in one launch, with the same bits.
            Some(bias) if fuses_bias(&product) => {
                crate::kernels::cuda::bias_rows::add_bias(&product, bias, false)?;
                Ok(product)
            }
            Some(bias) => Ok(product.broadcast_add(bias)?),
            None => Ok(product),
        }
    }
}
