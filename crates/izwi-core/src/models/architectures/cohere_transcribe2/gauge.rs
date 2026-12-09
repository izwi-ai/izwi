//! The gauge of the residual stream.
//!
//! The checkpoint stores its residual stream 64 times smaller than a
//! unit-gain stream (`residual_stream_scale: 64` in the file's metadata, and
//! a stream RMSNorm epsilon of exactly `1e-6 / 64^2`). Every projection
//! that writes to the stream is correspondingly small: a few percent of
//! those weights are below F16's smallest normal value.
//!
//! Every reader of the stream is an RMSNorm, or a head that can be rescaled.
//! So multiplying the writers by `s`, the stream epsilons by `s^2`, and
//! dividing the raw-stream readers by `s` gives the same function; with `s`
//! a power of two no mantissa bit changes. A backend that keeps 16-bit
//! F16 weights loads with the declared scale as its gauge; the others load
//! the checkpoint as stored.

use crate::error::{Error, Result};

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct StreamGauge {
    scale: f64,
}

impl StreamGauge {
    /// The checkpoint as stored.
    pub(crate) fn stored() -> Self {
        Self { scale: 1.0 }
    }

    /// The stream multiplied by `scale`, which must be a power of two.
    pub(crate) fn scaled(scale: f64) -> Result<Self> {
        if !(scale.is_finite() && scale >= 1.0 && scale.log2().fract() == 0.0) {
            return Err(Error::ModelLoadError(format!(
                "Cohere Transcribe 2 residual stream scale {scale} is not a power of two"
            )));
        }
        Ok(Self { scale })
    }

    pub(crate) fn scale(self) -> f64 {
        self.scale
    }

    pub(crate) fn is_stored(self) -> bool {
        self.scale == 1.0
    }

    /// The factor for weights and biases that write to the stream.
    pub(crate) fn writer_scale(self) -> f64 {
        self.scale
    }

    /// The factor for weights that read the raw stream without a norm.
    pub(crate) fn reader_scale(self) -> f64 {
        1.0 / self.scale
    }

    /// The epsilon of an RMSNorm over the stream.
    pub(crate) fn stream_eps(self, stored: f64) -> f32 {
        (stored * self.scale * self.scale) as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_gauge_is_a_power_of_two() {
        assert!(StreamGauge::stored().is_stored());
        let gauge = StreamGauge::scaled(64.0).unwrap();
        assert_eq!(gauge.writer_scale(), 64.0);
        assert_eq!(gauge.reader_scale(), 1.0 / 64.0);
        // 1e-6 / 64^2 becomes 1e-6.
        assert_eq!(gauge.stream_eps(2.44140625e-10), 1e-6_f32);
        assert!(StreamGauge::scaled(48.0).is_err());
        assert!(StreamGauge::scaled(0.5).is_err());
    }
}
