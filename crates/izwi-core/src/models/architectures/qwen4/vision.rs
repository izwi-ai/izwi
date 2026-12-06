//! The vision tower (`model.visual`) and image preprocessing.
//!
//! The tower is a ViT over 16x16 pixel patches of two (duplicated) frames:
//! a patch projection, a learned 48x48 position grid resampled bilinearly
//! (corners aligned) to each image's patch grid, 27 pre-norm blocks of full
//! attention within each frame (2-D axial rotary positions over the whole
//! head) and a GELU-tanh MLP, then a merger that folds each 2x2 block of
//! patches into one 2048-wide token (LayerNorm, then a GELU MLP). There are
//! no deepstack features. Patches run in merge-block order (block row, block
//! column, row in block, column in block), the order the merger folds.
//!
//! Preprocessing follows the published processor (`Qwen2VLImageProcessor`):
//! an image with alpha composited onto white (its RGB conversion), a resize
//! to multiples of 32 pixels within the pixel bounds, scaling to
//! [0, 1], normalising with mean and std 0.5, the frame duplicated to the
//! two temporal patch slots. Izwi caps the tokens per image
//! ([`MAX_IMAGE_TOKENS`]) by lowering the pixel bound, so an image above the
//! cap is scaled down, never cropped. The resize filter is the `image`
//! crate's Catmull-Rom (the processor's is bicubic), so pixels are close to,
//! not equal to, the processor's.
//!
//! Weights compute in the tower's dtype (F32 on the CPU, the device trunk's
//! 16-bit dtype on a GPU); the residual stream, norms, rotary positions and
//! attention softmax are F32.

use candle_core::{DType, Device, Tensor, D};
use image::DynamicImage;

use super::checkpoint::{Qwen4Checkpoint, VISION_PREFIX};
use super::config::Qwen4VisionConfig;
use super::rope::{text_position, Position3, PositionPlan};
use crate::error::{Error, Result};

/// Tokens one image may become (the processor allows 16,384): an image
/// above it is scaled down to fit.
pub const MAX_IMAGE_TOKENS: usize = 1_600;

/// The processor's pixel bounds.
const MIN_PIXELS: usize = 65_536;
const MAX_PIXELS: usize = 16_777_216;

/// Elements of one attention score block (heads x query rows x keys): the
/// query rows of a launch are chosen to stay under it.
const SCORE_ELEMENTS: usize = 1 << 25;

const LAYER_NORM_EPS: f64 = 1e-6;
const ROPE_THETA: f64 = 10_000.0;

/// One image's patches as the tower takes them.
#[derive(Debug, Clone, PartialEq)]
pub struct ImagePatches {
    /// `[t * h * w, patch_values]`, merge-block order.
    pub pixels: Vec<f32>,
    /// `(t, h, w)` in patches.
    pub grid: [usize; 3],
}

impl ImagePatches {
    pub fn patches(&self) -> usize {
        self.grid.iter().product()
    }
}

/// Tokens an image of `grid` patches becomes.
pub fn image_tokens(grid: [usize; 3], merge: usize) -> usize {
    grid[0] * grid[1] * grid[2] / (merge * merge)
}

/// The M-RoPE positions of an image's tokens starting at text position
/// `start`, and how far the text position advances past it
/// (`max(h, w) / merge`): the reference's `get_vision_position_ids`.
pub fn image_positions(start: usize, grid: [usize; 3], merge: usize) -> (Vec<Position3>, usize) {
    let (t, h, w) = (grid[0], grid[1] / merge, grid[2] / merge);
    let start = start as u32;
    let mut positions = Vec::with_capacity(t * h * w);
    for frame in 0..t as u32 {
        for row in 0..h as u32 {
            for col in 0..w as u32 {
                positions.push([start + frame, start + row, start + col]);
            }
        }
    }
    (positions, h.max(w))
}

/// The position plan of a prompt whose runs of `image` pad tokens hold, in
/// order, the tokens of the images of `grids`: text at its running position,
/// each image's tokens on its grid (advancing the running position by
/// `max(h, w) / merge`), and the text after the last image shifted to
/// continue from it (the reference's `get_rope_index`).
pub fn prompt_positions(
    tokens: &[u32],
    image: u32,
    grids: &[[usize; 3]],
    merge: usize,
) -> Result<PositionPlan> {
    if grids.is_empty() {
        if tokens.contains(&image) {
            return Err(Error::InvalidInput(
                "a Qwen4 prompt holds image tokens but no image".into(),
            ));
        }
        return Ok(PositionPlan::text());
    }
    let mut explicit = Vec::with_capacity(tokens.len());
    let mut grids = grids.iter();
    let (mut i, mut position, mut last) = (0, 0, (0, 0));
    while i < tokens.len() {
        if tokens[i] != image {
            explicit.push(text_position(position));
            position += 1;
            i += 1;
            continue;
        }
        let grid = *grids.next().ok_or_else(|| {
            Error::InvalidInput("a Qwen4 prompt holds more image tokens than its images".into())
        })?;
        let count = image_tokens(grid, merge);
        if tokens.len() < i + count || tokens[i..i + count].iter().any(|t| *t != image) {
            return Err(Error::InvalidInput(
                "a Qwen4 prompt's image tokens do not match its images".into(),
            ));
        }
        let (positions, advance) = image_positions(position, grid, merge);
        explicit.extend(positions);
        position += advance;
        i += count;
        last = (i, position);
    }
    if grids.next().is_some() {
        return Err(Error::InvalidInput(
            "a Qwen4 prompt holds fewer image tokens than its images".into(),
        ));
    }
    explicit.truncate(last.0);
    Ok(PositionPlan::with_explicit(
        explicit,
        last.1 as i64 - last.0 as i64,
    ))
}

/// The processor's `smart_resize`: `(height, width)` divisible by `factor`,
/// within `[min_pixels, max_pixels]`, the aspect ratio kept as closely as it
/// can be.
pub fn smart_resize(
    height: usize,
    width: usize,
    factor: usize,
    min_pixels: usize,
    max_pixels: usize,
) -> Result<(usize, usize)> {
    if height == 0 || width == 0 {
        return Err(Error::InvalidInput("an image has no pixels".into()));
    }
    if height.max(width) as f64 / height.min(width) as f64 > 200.0 {
        return Err(Error::InvalidInput(format!(
            "an image's aspect ratio must be under 200, got {width}x{height}"
        )));
    }
    let f = factor as f64;
    // Python's round (half to even), as the processor rounds.
    let round = |v: usize| (v as f64 / f).round_ties_even() as usize * factor;
    let (mut h, mut w) = (round(height), round(width));
    let (hf, wf) = (height as f64, width as f64);
    if h * w > max_pixels {
        let beta = (hf * wf / max_pixels as f64).sqrt();
        h = factor.max((hf / beta / f).floor() as usize * factor);
        w = factor.max((wf / beta / f).floor() as usize * factor);
    } else if h * w < min_pixels {
        let beta = (min_pixels as f64 / (hf * wf)).sqrt();
        h = (hf * beta / f).ceil() as usize * factor;
        w = (wf * beta / f).ceil() as usize * factor;
    }
    Ok((h, w))
}

/// The pixel size an image of `height` x `width` is resized to: the
/// processor's bounds, the pixel bound lowered to [`MAX_IMAGE_TOKENS`].
fn fitted_size(height: usize, width: usize, config: &Qwen4VisionConfig) -> Result<(usize, usize)> {
    let factor = config.patch * config.merge;
    let max_pixels = MAX_PIXELS.min(MAX_IMAGE_TOKENS * factor * factor);
    smart_resize(
        height,
        width,
        factor,
        MIN_PIXELS.min(max_pixels),
        max_pixels,
    )
}

/// The patch grid `(t, h, w)` of an image of `height` x `width` pixels, as
/// [`preprocess`] makes it (its tokens are [`image_tokens`] of it).
pub fn image_grid(height: usize, width: usize, config: &Qwen4VisionConfig) -> Result<[usize; 3]> {
    let (height, width) = fitted_size(height, width, config)?;
    Ok([1, height / config.patch, width / config.patch])
}

/// `image` in RGB, any alpha composited onto white as the processor's RGB
/// conversion does.
fn on_white(image: &DynamicImage) -> image::RgbImage {
    if !image.color().has_alpha() {
        return image.to_rgb8();
    }
    let rgba = image.to_rgba8();
    image::RgbImage::from_fn(rgba.width(), rgba.height(), |x, y| {
        let [r, g, b, a] = rgba.get_pixel(x, y).0;
        let a = u32::from(a);
        let over = |c: u8| ((u32::from(c) * a + 255 * (255 - a) + 127) / 255) as u8;
        image::Rgb([over(r), over(g), over(b)])
    })
}

/// `image` as the tower's patches: resized within the processor's bounds and
/// [`MAX_IMAGE_TOKENS`], normalised, the frame duplicated over the temporal
/// patch, patches in merge-block order.
pub fn preprocess(image: &DynamicImage, config: &Qwen4VisionConfig) -> Result<ImagePatches> {
    let (p, m, tp) = (config.patch, config.merge, config.temporal_patch);
    let (height, width) = fitted_size(image.height() as usize, image.width() as usize, config)?;
    let rgb = DynamicImage::ImageRgb8(on_white(image))
        .resize_exact(
            width as u32,
            height as u32,
            image::imageops::FilterType::CatmullRom,
        )
        .to_rgb8();
    let (gh, gw) = (height / p, width / p);
    let channels = config.in_channels;
    if channels != 3 {
        return Err(Error::InvalidInput(format!(
            "the vision tower takes {channels} channels; images are RGB"
        )));
    }
    let values = config.patch_values();
    let mut pixels = Vec::with_capacity(gh * gw * values);
    for block_row in 0..gh / m {
        for block_col in 0..gw / m {
            for in_row in 0..m {
                for in_col in 0..m {
                    let (y0, x0) = ((block_row * m + in_row) * p, (block_col * m + in_col) * p);
                    // [channel, temporal, row, column].
                    for c in 0..channels {
                        for _ in 0..tp {
                            for y in 0..p {
                                for x in 0..p {
                                    let v = rgb.get_pixel((x0 + x) as u32, (y0 + y) as u32)[c];
                                    pixels.push((f32::from(v) / 255.0 - 0.5) / 0.5);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(ImagePatches {
        pixels,
        grid: [1, gh, gw],
    })
}

/// A dense layer: `[out, in]` weight in the tower's dtype, F32 bias.
struct Dense {
    weight: Tensor,
    bias: Tensor,
}

impl Dense {
    /// The layer `name`, its weight stored as `stored` (`[rows, cols]`, or a
    /// convolution kernel of `rows` filters of `cols` values).
    fn load(
        checkpoint: &Qwen4Checkpoint,
        name: &str,
        stored: &[usize],
        device: &Device,
        dtype: DType,
    ) -> Result<Self> {
        let rows = stored[0];
        let cols = stored[1..].iter().product::<usize>();
        let weight = checkpoint
            .tensor(&format!("{name}.weight"), stored, device, dtype)?
            .reshape((rows, cols))?;
        let bias = Tensor::from_vec(
            checkpoint.host_f32(&format!("{name}.bias"), &[rows])?,
            rows,
            device,
        )?;
        Ok(Self { weight, bias })
    }

    fn bytes(&self) -> usize {
        self.weight.elem_count() * self.weight.dtype().size_in_bytes() + self.bias.elem_count() * 4
    }

    /// `x` `[n, in]` F32 → `[n, out]` F32.
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let y = x
            .to_dtype(self.weight.dtype())?
            .matmul(&self.weight.t()?)?
            .to_dtype(DType::F32)?;
        Ok(y.broadcast_add(&self.bias)?)
    }
}

struct Norm {
    weight: Tensor,
    bias: Tensor,
}

impl Norm {
    fn load(
        checkpoint: &Qwen4Checkpoint,
        name: &str,
        width: usize,
        device: &Device,
    ) -> Result<Self> {
        let vector = |suffix: &str| -> Result<Tensor> {
            Ok(Tensor::from_vec(
                checkpoint.host_f32(&format!("{name}.{suffix}"), &[width])?,
                width,
                device,
            )?)
        };
        Ok(Self {
            weight: vector("weight")?,
            bias: vector("bias")?,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        Ok(candle_nn::ops::layer_norm(
            &x.contiguous()?,
            &self.weight,
            &self.bias,
            LAYER_NORM_EPS as f32,
        )?)
    }
}

struct Block {
    norm1: Norm,
    qkv: Dense,
    proj: Dense,
    norm2: Norm,
    fc1: Dense,
    fc2: Dense,
}

pub struct Qwen4Vision {
    config: Qwen4VisionConfig,
    device: Device,
    dtype: DType,
    patch_embed: Dense,
    /// `[grid * grid, hidden]` F32 on the host.
    pos_embed: Vec<f32>,
    blocks: Vec<Block>,
    merger_norm: Norm,
    merger_fc1: Dense,
    merger_fc2: Dense,
    /// The axial rotary frequencies, `head_dim / 4` of them.
    inv_freq: Vec<f32>,
}

impl std::fmt::Debug for Qwen4Vision {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Qwen4Vision")
            .field("config", &self.config)
            .field("dtype", &self.dtype)
            .finish()
    }
}

impl Qwen4Vision {
    pub fn load(
        checkpoint: &Qwen4Checkpoint,
        config: &Qwen4VisionConfig,
        device: &Device,
        dtype: DType,
    ) -> Result<Self> {
        let v = config;
        let (w, b) = (v.hidden, VISION_PREFIX);
        if !v.head_dim().is_multiple_of(4) {
            return Err(Error::ModelLoadError(format!(
                "Qwen4 vision heads of {} cannot carry 2-D rotary positions",
                v.head_dim()
            )));
        }
        let dense = |name: &str, rows: usize, cols: usize| {
            Dense::load(
                checkpoint,
                &format!("{b}.{name}"),
                &[rows, cols],
                device,
                dtype,
            )
        };
        let norm = |name: &str, width: usize| {
            Norm::load(checkpoint, &format!("{b}.{name}"), width, device)
        };
        let blocks = (0..v.depth)
            .map(|block| {
                let l = format!("blocks.{block}");
                Ok(Block {
                    norm1: norm(&format!("{l}.norm1"), w)?,
                    qkv: dense(&format!("{l}.attn.qkv"), 3 * w, w)?,
                    proj: dense(&format!("{l}.attn.proj"), w, w)?,
                    norm2: norm(&format!("{l}.norm2"), w)?,
                    fc1: dense(&format!("{l}.mlp.linear_fc1"), v.intermediate, w)?,
                    fc2: dense(&format!("{l}.mlp.linear_fc2"), w, v.intermediate)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let merged = v.merge * v.merge * w;
        let spatial = v.head_dim() / 2;
        let inv_freq = (0..spatial)
            .step_by(2)
            .map(|i| (1.0 / ROPE_THETA.powf(i as f64 / spatial as f64)) as f32)
            .collect();
        Ok(Self {
            config: v.clone(),
            device: device.clone(),
            dtype,
            patch_embed: Dense::load(
                checkpoint,
                &format!("{b}.patch_embed.proj"),
                &[w, v.in_channels, v.temporal_patch, v.patch, v.patch],
                device,
                dtype,
            )?,
            pos_embed: checkpoint.host_f32(
                &format!("{b}.pos_embed.weight"),
                &[v.position_embeddings, w],
            )?,
            blocks,
            merger_norm: norm("merger.norm", w)?,
            merger_fc1: dense("merger.linear_fc1", merged, merged)?,
            merger_fc2: dense("merger.linear_fc2", v.out_hidden, merged)?,
            inv_freq,
        })
    }

    pub fn config(&self) -> &Qwen4VisionConfig {
        &self.config
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// Bytes of the weights (device and host).
    pub fn bytes(&self) -> usize {
        let blocks = self
            .blocks
            .iter()
            .map(|b| {
                b.qkv.bytes()
                    + b.proj.bytes()
                    + b.fc1.bytes()
                    + b.fc2.bytes()
                    + 4 * self.config.hidden * 4
            })
            .sum::<usize>();
        blocks
            + self.patch_embed.bytes()
            + self.pos_embed.len() * 4
            + 2 * self.config.hidden * 4
            + self.merger_fc1.bytes()
            + self.merger_fc2.bytes()
    }

    /// The tokens `[t * h * w / merge², out_hidden]` F32 (on the tower's
    /// device) of one image's `patches`.
    pub fn encode(&self, patches: &ImagePatches) -> Result<Tensor> {
        let v = &self.config;
        let [t, h, w] = patches.grid;
        let n = patches.patches();
        if h % v.merge != 0 || w % v.merge != 0 || n == 0 {
            return Err(Error::InvalidInput(format!(
                "an image grid of {h}x{w} patches does not merge in {0}x{0} blocks",
                v.merge
            )));
        }
        if patches.pixels.len() != n * v.patch_values() {
            return Err(Error::InvalidInput(
                "the image's pixels do not fill its patch grid".into(),
            ));
        }
        let pixels = Tensor::from_slice(&patches.pixels, (n, v.patch_values()), &self.device)?;
        let positions = Tensor::from_vec(
            self.interpolated_positions(patches.grid),
            (n, v.hidden),
            &self.device,
        )?;
        let mut x = (self.patch_embed.forward(&pixels)? + positions)?;
        let (cos, sin) = self.rotary(patches.grid)?;
        let frame = h * w;
        for block in &self.blocks {
            let normed = block.norm1.forward(&x)?;
            let qkv = block.qkv.forward(&normed)?;
            let mut frames = Vec::with_capacity(t);
            for f in 0..t {
                let rows = qkv.narrow(0, f * frame, frame)?;
                frames.push(self.attention(
                    &rows,
                    &cos.narrow(0, f * frame, frame)?,
                    &sin.narrow(0, f * frame, frame)?,
                )?);
            }
            let attended = if frames.len() == 1 {
                frames.remove(0)
            } else {
                Tensor::cat(&frames, 0)?
            };
            x = (x + block.proj.forward(&attended)?)?;
            let normed = block.norm2.forward(&x)?;
            x = (&x + block.fc2.forward(&block.fc1.forward(&normed)?.gelu()?)?)?;
        }
        let merged = self
            .merger_norm
            .forward(&x)?
            .reshape((n / (v.merge * v.merge), v.merge * v.merge * v.hidden))?;
        self.merger_fc2
            .forward(&self.merger_fc1.forward(&merged)?.gelu_erf()?)
    }

    /// Full attention over one frame's rows: `qkv` `[rows, 3 * hidden]` F32
    /// → `[rows, hidden]` F32.
    fn attention(&self, qkv: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
        let v = &self.config;
        let (rows, heads, hd) = (qkv.dim(0)?, v.heads, v.head_dim());
        let qkv = qkv.reshape((rows, 3, heads, hd))?;
        let head_major = |t: Tensor| -> Result<Tensor> { Ok(t.transpose(0, 1)?.contiguous()?) };
        let rope = |x: Tensor| -> Result<Tensor> {
            let half = hd / 2;
            let rotated = Tensor::cat(
                &[
                    &x.narrow(D::Minus1, half, half)?.neg()?,
                    &x.narrow(D::Minus1, 0, half)?,
                ],
                D::Minus1,
            )?;
            let (c, s) = (cos.unsqueeze(1)?, sin.unsqueeze(1)?);
            Ok((x.broadcast_mul(&c)? + rotated.broadcast_mul(&s)?)?)
        };
        let q = head_major(rope(qkv.narrow(1, 0, 1)?.squeeze(1)?)?)?;
        let k = head_major(rope(qkv.narrow(1, 1, 1)?.squeeze(1)?)?)?;
        let values = head_major(qkv.narrow(1, 2, 1)?.squeeze(1)?.contiguous()?)?;
        let keys_t = k.transpose(1, 2)?.contiguous()?;
        let scale = 1.0 / (hd as f64).sqrt();
        let chunk = (SCORE_ELEMENTS / (heads * rows)).clamp(1, rows);
        let mut outputs = Vec::with_capacity(rows.div_ceil(chunk));
        for first in (0..rows).step_by(chunk) {
            let r = chunk.min(rows - first);
            let scores = (q.narrow(1, first, r)?.matmul(&keys_t)? * scale)?;
            let probabilities = candle_nn::ops::softmax_last_dim(&scores)?;
            outputs.push(probabilities.matmul(&values)?);
        }
        let out = if outputs.len() == 1 {
            outputs.remove(0)
        } else {
            Tensor::cat(&outputs, 1)?
        };
        Ok(out
            .transpose(0, 1)?
            .contiguous()?
            .reshape((rows, heads * hd))?)
    }

    /// The learned position grid resampled to `grid` (bilinear, corners
    /// aligned), one row per patch in merge-block order: `[patches, hidden]`.
    fn interpolated_positions(&self, grid: [usize; 3]) -> Vec<f32> {
        let v = &self.config;
        let (side, m, width) = (v.position_grid(), v.merge, v.hidden);
        let [t, h, w] = grid;
        // Two taps per axis and their weights, as `F.interpolate` computes them.
        let taps = |index: usize, size: usize| -> [(usize, f32); 2] {
            let src = index as f32 * (side - 1) as f32 / (size.max(2) - 1) as f32;
            let floor = src.floor();
            [0, 1].map(|offset| {
                let raw = floor as i64 + offset;
                let weight = (1.0 - (src - floor - offset as f32).abs()).max(0.0);
                (raw.clamp(0, side as i64 - 1) as usize, weight)
            })
        };
        let mut out = Vec::with_capacity(t * h * w * width);
        let mut row_values = vec![0f32; width];
        for _ in 0..t {
            for block_row in 0..h / m {
                for block_col in 0..w / m {
                    for in_row in 0..m {
                        for in_col in 0..m {
                            let (row, col) = (block_row * m + in_row, block_col * m + in_col);
                            row_values.iter_mut().for_each(|x| *x = 0.0);
                            for (ht, hw) in taps(row, h) {
                                for (wt, ww) in taps(col, w) {
                                    let weight = hw * ww;
                                    let table =
                                        &self.pos_embed[(ht * side + wt) * width..][..width];
                                    for (acc, value) in row_values.iter_mut().zip(table) {
                                        *acc += weight * value;
                                    }
                                }
                            }
                            out.extend_from_slice(&row_values);
                        }
                    }
                }
            }
        }
        out
    }

    /// `(cos, sin)` `[patches, head_dim]` F32 of the patches' (row, column)
    /// positions in merge-block order: the row's angles then the column's,
    /// repeated over both halves of the head.
    fn rotary(&self, grid: [usize; 3]) -> Result<(Tensor, Tensor)> {
        let (m, hd) = (self.config.merge, self.config.head_dim());
        let [t, h, w] = grid;
        let n = t * h * w;
        let (mut cos, mut sin) = (Vec::with_capacity(n * hd), Vec::with_capacity(n * hd));
        let mut angles = Vec::with_capacity(hd / 2);
        for _ in 0..t {
            for block_row in 0..h / m {
                for block_col in 0..w / m {
                    for in_row in 0..m {
                        for in_col in 0..m {
                            let (row, col) = (block_row * m + in_row, block_col * m + in_col);
                            angles.clear();
                            for coordinate in [row, col] {
                                angles.extend(self.inv_freq.iter().map(|f| coordinate as f32 * f));
                            }
                            for _ in 0..2 {
                                cos.extend(angles.iter().map(|a| a.cos()));
                                sin.extend(angles.iter().map(|a| a.sin()));
                            }
                        }
                    }
                }
            }
        }
        Ok((
            Tensor::from_vec(cos, (n, hd), &self.device)?,
            Tensor::from_vec(sin, (n, hd), &self.device)?,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::super::checkpoint::Qwen4Checkpoint;
    use super::super::config::Qwen4Config;
    use super::super::linear::KernelPhase;
    use super::super::state::Qwen4SequenceState;
    use super::super::tests::{golden_dir, test_caches, tiny, Golden};
    use super::super::trunk::Segment;
    use super::*;

    fn relative_max(ours: &[f32], reference: &[f32]) -> f32 {
        assert_eq!(ours.len(), reference.len());
        let scale = reference.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
        ours.iter()
            .zip(reference)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max)
            / scale
    }

    fn golden_image(golden: &Golden) -> ImagePatches {
        let grid = golden.i64("image.grid_thw");
        ImagePatches {
            pixels: golden.f32("image.pixel_values"),
            grid: [grid[0] as usize, grid[1] as usize, grid[2] as usize],
        }
    }

    fn tower() -> (Qwen4Config, Qwen4Vision) {
        let dir = golden_dir();
        let config = Qwen4Config::load(&dir).unwrap();
        let checkpoint = Qwen4Checkpoint::open(&dir, &config).unwrap();
        let vision = config.vision.clone().unwrap();
        let tower = Qwen4Vision::load(&checkpoint, &vision, &Device::Cpu, DType::F32).unwrap();
        (config, tower)
    }

    #[test]
    fn the_tower_matches_the_reference_features() {
        let golden = Golden::load();
        let (_, tower) = tower();
        let features = tower.encode(&golden_image(&golden)).unwrap();
        let ours = features.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let error = relative_max(&ours, &golden.f32("image.features"));
        assert!(error < 1e-5, "features: {error}");
    }

    #[test]
    fn image_prompts_take_the_reference_positions_and_logits() {
        let golden = Golden::load();
        let (config, tower) = tower();
        let image = golden_image(&golden);
        let tokens = golden.tokens("image.input_ids");
        let pad = config.vision_tokens.unwrap().image;
        let merge = tower.config().merge;
        let plan = prompt_positions(&tokens, pad, &[image.grid], merge).unwrap();
        // position_ids is [3, tokens]: temporal, height, width.
        let expected = golden.i64("image.position_ids");
        let n = tokens.len();
        for (index, _) in tokens.iter().enumerate() {
            let want = [0, 1, 2].map(|axis| expected[axis * n + index] as u32);
            assert_eq!(plan.at(index), want, "token {index}");
        }

        let features = tower.encode(&image).unwrap();
        let features = features.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let (config, trunk) = tiny();
        let mut embeds = trunk.embed_rows(&tokens).unwrap();
        let h = config.hidden;
        let mut rows = features.chunks_exact(h);
        for (token, row) in tokens.iter().zip(embeds.chunks_exact_mut(h)) {
            if *token == pad {
                row.copy_from_slice(rows.next().unwrap());
            }
        }
        assert!(rows.next().is_none());
        let mut caches = test_caches(&config, 64, 1);
        let mut state = Qwen4SequenceState::new(&config, plan);
        let hidden = trunk
            .forward(
                &mut [Segment {
                    tokens: &tokens,
                    embeds: Some(&embeds),
                    state: &mut state,
                    cache: &mut caches[0],
                }],
                KernelPhase::Span,
                None,
            )
            .unwrap();
        let logits = trunk.logits(&hidden, n, KernelPhase::Span).unwrap();
        let error = relative_max(&logits, &golden.f32("image.logits"));
        assert!(error < 1e-4, "logits: {error}");
    }

    #[test]
    fn plans_refuse_image_tokens_that_do_not_match_their_images() {
        let grid = [1, 4, 4];
        assert!(prompt_positions(&[1, 9, 9, 9, 2], 9, &[grid], 2).is_err());
        assert!(prompt_positions(&[1, 9, 9, 9, 9, 2], 9, &[], 2).is_err());
        assert!(prompt_positions(&[1, 2], 9, &[grid], 2).is_err());
        let plan = prompt_positions(&[1, 9, 9, 9, 9, 2], 9, &[grid], 2).unwrap();
        // The image's 2x2 tokens advance the text by 2, not 4.
        assert_eq!(plan.at(5), [3, 3, 3]);
        assert_eq!(plan.at(6), [4, 4, 4]);
    }

    #[test]
    fn images_resize_within_the_cap_in_merge_blocks() {
        assert_eq!(
            smart_resize(64, 64, 32, 65_536, 16_777_216).unwrap(),
            (256, 256)
        );
        let (h, w) = smart_resize(3000, 4000, 32, 65_536, MAX_IMAGE_TOKENS * 1024).unwrap();
        assert!(h * w <= MAX_IMAGE_TOKENS * 1024 && h % 32 == 0 && w % 32 == 0);
        assert!(smart_resize(10, 3000, 32, 65_536, 16_777_216).is_err());
        let (_, tower) = tower();
        let image = DynamicImage::new_rgb8(100, 60);
        let patches = preprocess(&image, tower.config()).unwrap();
        let [t, h, w] = patches.grid;
        assert_eq!(t, 1);
        assert_eq!((h % 2, w % 2), (0, 0));
        assert_eq!(
            patches.pixels.len(),
            t * h * w * tower.config().patch_values()
        );
        assert_eq!(image_grid(60, 100, tower.config()).unwrap(), patches.grid);
        // Black pixels normalise to -1.
        assert!(patches.pixels.iter().all(|v| *v == -1.0));
        let tokens = tower.encode(&patches).unwrap();
        assert_eq!(tokens.dims(), [image_tokens(patches.grid, 2), 64]);
        // Transparent pixels are white, as the processor's RGB conversion
        // makes them.
        let clear = preprocess(&DynamicImage::new_rgba8(40, 40), tower.config()).unwrap();
        assert!(clear.pixels.iter().all(|v| *v == 1.0));
    }

    /// The tower on Metal: exact in F32, within F16 rounding in the device
    /// trunk's dtype.
    #[cfg(feature = "metal")]
    #[test]
    fn the_tower_tracks_the_reference_on_metal() {
        let Some((device, _lease)) =
            crate::backends::metal_test_device_or_skip("the_tower_tracks_the_reference_on_metal")
        else {
            return;
        };
        let golden = Golden::load();
        let dir = golden_dir();
        let config = Qwen4Config::load(&dir).unwrap();
        let checkpoint = Qwen4Checkpoint::open(&dir, &config).unwrap();
        let vision = config.vision.clone().unwrap();
        for (dtype, tolerance) in [(DType::F32, 1e-4), (DType::F16, 2e-2)] {
            let tower = Qwen4Vision::load(&checkpoint, &vision, &device, dtype).unwrap();
            let ours = tower
                .encode(&golden_image(&golden))
                .unwrap()
                .to_device(&Device::Cpu)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            let error = relative_max(&ours, &golden.f32("image.features"));
            assert!(error < tolerance, "{dtype:?} features: {error}");
        }
    }
}
