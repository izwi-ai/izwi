//! The family's linear layers in each backend's resident form.
//!
//! Every layer takes and returns F32 rows: `[rows, in]` to `[rows, out]`.

use candle_core::{DType, Module, Tensor};

use crate::error::{Error, Result};
use crate::kernels::f16_weight_linear::F16WeightLinear;

use super::precision::WeightForm;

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
    /// The weight in F16 with its F32 bias.
    F16(F16WeightLinear),
}

impl Dense {
    /// A layer from a `[out, in]` weight and an `[out]` bias in any float
    /// dtype, kept on the weight's device in `form`.
    pub(crate) fn new(form: WeightForm, weight: &Tensor, bias: Option<&Tensor>) -> Result<Self> {
        let (out_features, in_features) = weight.dims2()?;
        if let Some(bias) = bias {
            if bias.dims() != [out_features] {
                return Err(Error::ModelLoadError(format!(
                    "linear bias {:?} does not match {out_features} outputs",
                    bias.dims()
                )));
            }
        }
        let (weight, bias) = match form {
            WeightForm::F32 => (
                DenseWeight::F32(weight.to_dtype(DType::F32)?.t()?.contiguous()?),
                bias.map(|bias| bias.to_dtype(DType::F32)).transpose()?,
            ),
            WeightForm::F16 => (
                DenseWeight::F16(F16WeightLinear::new(weight, bias, weight.device())?),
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

    pub(crate) fn in_features(&self) -> usize {
        self.in_features
    }

    pub(crate) fn out_features(&self) -> usize {
        self.out_features
    }

    /// Bytes this layer keeps resident.
    pub(crate) fn resident_bytes(&self) -> usize {
        let weight = match &self.weight {
            DenseWeight::F32(weight) => weight.elem_count() * 4,
            DenseWeight::F16(linear) => linear.resident_bytes(),
        };
        weight + self.bias.as_ref().map_or(0, |bias| bias.elem_count() * 4)
    }

    pub(crate) fn forward(&self, rows: &Tensor) -> Result<Tensor> {
        let product = match &self.weight {
            DenseWeight::F32(weight) => rows.matmul(weight)?,
            DenseWeight::F16(linear) => linear.forward(rows)?,
        };
        match &self.bias {
            Some(bias) => Ok(product.broadcast_add(bias)?),
            None => Ok(product),
        }
    }
}
