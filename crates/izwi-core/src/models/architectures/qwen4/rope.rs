//! Partial interleaved M-RoPE of the attention and index heads.
//!
//! Each position is three coordinates (temporal, height, width); text tokens
//! carry the same value in all three. Of the `rotary_dim / 2` frequencies,
//! index `j` turns with the height coordinate when `j % 3 == 1` and
//! `j < 3 * section[1]`, with the width coordinate when `j % 3 == 2` and
//! `j < 3 * section[2]`, and with the temporal coordinate otherwise. The
//! first `rotary_dim` dims of a head rotate in halves (`rotate_half`, cos and
//! sin repeated over both halves); the rest pass through.
//!
//! Frequencies are computed as the reference computes them (F32
//! `1 / theta^(2i / dim)`); the angle `position * frequency` is taken in F64
//! and rounded once, so long positions keep their phase.

use super::config::Qwen4Config;

/// A token's (temporal, height, width) position.
pub type Position3 = [u32; 3];

/// The text position `p` in all three coordinates.
pub fn text_position(p: usize) -> Position3 {
    let p = p as u32;
    [p, p, p]
}

/// The positions of a sequence's tokens: explicit ones for a prompt that
/// holds images, then text positions shifted by `text_shift` (the
/// reference's `rope_deltas`, zero for a text-only prompt).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PositionPlan {
    explicit: Vec<Position3>,
    text_shift: i64,
}

impl PositionPlan {
    /// Every token at its own index.
    pub fn text() -> Self {
        Self::default()
    }

    /// `explicit` positions for the first tokens, then `index + text_shift`.
    pub fn with_explicit(explicit: Vec<Position3>, text_shift: i64) -> Self {
        Self {
            explicit,
            text_shift,
        }
    }

    /// The position of token `index`.
    pub fn at(&self, index: usize) -> Position3 {
        match self.explicit.get(index) {
            Some(position) => *position,
            None => text_position((index as i64 + self.text_shift).max(0) as usize),
        }
    }

    pub fn explicit_len(&self) -> usize {
        self.explicit.len()
    }

    pub fn text_shift(&self) -> i64 {
        self.text_shift
    }
}

#[derive(Debug, Clone)]
pub struct Qwen4Rope {
    inv_freq: Vec<f32>,
    /// Coordinate each frequency turns with (0 temporal, 1 height, 2 width).
    axis: Vec<usize>,
    rotary_dim: usize,
}

impl Qwen4Rope {
    pub fn new(config: &Qwen4Config) -> Self {
        let dim = config.rotary_dim;
        let base = config.rope_theta as f32;
        let inv_freq = (0..dim / 2)
            .map(|i| 1.0 / base.powf((2 * i) as f32 / dim as f32))
            .collect::<Vec<f32>>();
        let section = config.mrope_section;
        let axis = (0..dim / 2)
            .map(|j| match j % 3 {
                1 if j < 3 * section[1] => 1,
                2 if j < 3 * section[2] => 2,
                _ => 0,
            })
            .collect();
        Self {
            inv_freq,
            axis,
            rotary_dim: dim,
        }
    }

    pub fn rotary_dim(&self) -> usize {
        self.rotary_dim
    }

    /// `(cos, sin)` of each frequency at `position` (`rotary_dim / 2` each).
    pub fn cos_sin(&self, position: Position3) -> (Vec<f32>, Vec<f32>) {
        self.inv_freq
            .iter()
            .zip(&self.axis)
            .map(|(&freq, &axis)| {
                let angle = position[axis] as f64 * freq as f64;
                (angle.cos() as f32, angle.sin() as f32)
            })
            .unzip()
    }

    /// Rotates the leading `rotary_dim` dims of every head of `row`
    /// (`[heads, head_dim]`) in place.
    pub fn apply(&self, row: &mut [f32], head_dim: usize, cos: &[f32], sin: &[f32]) {
        let half = self.rotary_dim / 2;
        for head in row.chunks_exact_mut(head_dim) {
            for i in 0..half {
                let (x1, x2) = (head[i], head[i + half]);
                head[i] = x1 * cos[i] - x2 * sin[i];
                head[i + half] = x2 * cos[i] + x1 * sin[i];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn published_sections_interleave_height_and_width() {
        let config =
            Qwen4Config::load(&Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/qwen4"))
                .unwrap();
        let rope = Qwen4Rope::new(&config);
        assert_eq!(rope.rotary_dim(), 64);
        // sections [11, 11, 10]: H at 1, 4, ..., 31; W at 2, 5, ..., 29.
        assert_eq!(&rope.axis[..6], &[0, 1, 2, 0, 1, 2]);
        assert_eq!(rope.axis[31], 1);
        assert_eq!(rope.axis[29], 2);
        assert_eq!(rope.axis[30], 0);
        // A text position turns every frequency by the same coordinate.
        let (cos, sin) = rope.cos_sin(text_position(7));
        let (cos_t, sin_t) = rope.cos_sin([7, 0, 0]);
        assert_eq!(cos[0], cos_t[0]);
        assert_ne!(sin[1], sin_t[1]);
        // rotate_half: the pass-through dims are untouched.
        let mut row = (0..256).map(|i| i as f32 / 256.0).collect::<Vec<_>>();
        let original = row.clone();
        rope.apply(&mut row, 256, &cos, &sin);
        assert_eq!(row[64..], original[64..]);
        assert_eq!(row[0], original[0] * cos[0] - original[32] * sin[0]);
    }
}
