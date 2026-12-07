//! The family's linear layers in each backend's resident form.
//!
//! Every layer takes and returns F32 rows: `[rows, in]` to `[rows, out]`.

use candle_core::{DType, Tensor};

use crate::error::{Error, Result};

/// `y = x W^T + b`.
#[derive(Debug, Clone)]
pub(crate) struct Dense {
    weight: DenseWeight,
    /// F32, `[out]`.
    bias: Option<Tensor>,
    in_features: usize,
    out_features: usize,
}

#[derive(Debug, Clone)]
enum DenseWeight {
    /// The transposed weight `[in, out]`, contiguous, in F32.
    F32(Tensor),
}

impl Dense {
    /// A layer from a `[out, in]` weight and an `[out]` bias in any float
    /// dtype, kept on the weight's device.
    pub(crate) fn new(weight: &Tensor, bias: Option<&Tensor>) -> Result<Self> {
        let (out_features, in_features) = weight.dims2()?;
        if let Some(bias) = bias {
            if bias.dims() != [out_features] {
                return Err(Error::ModelLoadError(format!(
                    "linear bias {:?} does not match {out_features} outputs",
                    bias.dims()
                )));
            }
        }
        Ok(Self {
            weight: DenseWeight::F32(weight.to_dtype(DType::F32)?.t()?.contiguous()?),
            bias: bias.map(|bias| bias.to_dtype(DType::F32)).transpose()?,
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
        };
        weight + self.bias.as_ref().map_or(0, |bias| bias.elem_count() * 4)
    }

    pub(crate) fn forward(&self, rows: &Tensor) -> Result<Tensor> {
        let product = match &self.weight {
            DenseWeight::F32(weight) => rows.matmul(weight)?,
        };
        match &self.bias {
            Some(bias) => Ok(product.broadcast_add(bias)?),
            None => Ok(product),
        }
    }
}
