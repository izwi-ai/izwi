//! The load-time Q8_0 self-check of the CPU trunk.
//!
//! The CPU holds the large projections as Q8_0 (about 34 GiB for the
//! published model). Rounding keeps each 32-value block's error under 1/254
//! of its largest value, which holds an ordinary class near 1% (weights and
//! the step kernel's Q8_0 activations together). What that bound misses is
//! the block scale itself, stored as F16 (weights under about 1e-5 flush to
//! zero, over about 8e6 overflow), and a layout or kernel fault. So before a
//! class loads, rows sampled from its first instance run through the Q8_0
//! step kernel on xorshift input, and their relative L2 error against the
//! exact F32 weights (in F64) decides it: over [`Q8_0_TOLERANCE`] the class
//! stays F32 and the report counts it, so a degraded load shows in
//! diagnostics rather than in the replies.

use serde_json::json;

use super::checkpoint::{expert_module, layer_prefix, Qwen4Checkpoint, LM_HEAD};
use super::config::{Qwen4Config, Qwen4LayerKind};
use super::linear::{KernelPhase, Qwen4Linear, WeightForm, Q8_0_BLOCK};
use crate::error::{Error, Result};
use crate::kernels::numeric_check::{relative_l2, xorshift_values};

/// The largest relative L2 error a Q8_0 class may show on the self-check.
/// Ordinary weights measure 0.5-1%, a 40x outlier in every block about
/// 2.5%; an underflowing block scale or a layout fault measures 50-140%.
pub const Q8_0_TOLERANCE: f64 = 5e-2;
/// Rows sampled per checked tensor.
pub const SELF_CHECK_ROWS: usize = 64;
/// Input rows per check.
const SELF_CHECK_INPUTS: usize = 2;

/// The projections that share a CPU form.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ProjectionClass {
    /// The routed experts (FP8 with F32 block scales in the checkpoint).
    RoutedExperts,
    SharedExperts,
    /// DeltaNet input and output projections (`in_proj_qkv`, `in_proj_z`,
    /// `out_proj`; the small `a`/`b` projections are always F32).
    DeltaNet,
    /// QSA projections (`q`, `k`, `v`, `o` and the indexer's).
    Attention,
    LmHead,
}

impl ProjectionClass {
    pub const ALL: [Self; 5] = [
        Self::RoutedExperts,
        Self::SharedExperts,
        Self::DeltaNet,
        Self::Attention,
        Self::LmHead,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::RoutedExperts => "routed_experts",
            Self::SharedExperts => "shared_experts",
            Self::DeltaNet => "deltanet",
            Self::Attention => "attention",
            Self::LmHead => "lm_head",
        }
    }

    fn index(self) -> usize {
        self as usize
    }
}

/// The form each class loads in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ClassForms([WeightForm; 5]);

impl ClassForms {
    pub fn uniform(form: WeightForm) -> Self {
        Self([form; 5])
    }

    pub fn form(&self, class: ProjectionClass) -> WeightForm {
        self.0[class.index()]
    }

    pub fn set(&mut self, class: ProjectionClass, form: WeightForm) {
        self.0[class.index()] = form;
    }
}

/// One checked tensor.
#[derive(Debug, Clone, PartialEq)]
pub struct ProjectionCheck {
    pub class: ProjectionClass,
    pub tensor: String,
    pub relative_l2: f64,
}

/// What the self-check found and decided.
#[derive(Debug, Clone, PartialEq)]
pub struct PrecisionReport {
    pub tolerance: f64,
    pub checks: Vec<ProjectionCheck>,
    /// Classes kept F32 because their Q8_0 check failed (zero on a healthy load).
    pub q8_fallback_classes: u64,
    pub forms: ClassForms,
}

impl PrecisionReport {
    pub fn diagnostics(&self) -> serde_json::Value {
        json!({
            "q8_0_tolerance": self.tolerance,
            "q8_0_fallback_classes": self.q8_fallback_classes,
            "projection_checks": self.checks.iter().map(|check| json!({
                "class": check.class.name(),
                "tensor": check.tensor,
                "relative_l2": check.relative_l2,
            })).collect::<Vec<_>>(),
            "forms": ProjectionClass::ALL.iter().map(|class| json!({
                "class": class.name(),
                "form": format!("{:?}", self.forms.form(*class)),
            })).collect::<Vec<_>>(),
        })
    }
}

/// A tensor whose sampled rows stand for its class.
struct Probe {
    name: String,
    rows: usize,
    cols: usize,
    /// FP8 with block scales (a routed expert's module, no `.weight`).
    fp8: bool,
}

fn probes(config: &Qwen4Config, class: ProjectionClass) -> Result<Vec<Probe>> {
    let h = config.hidden;
    let first = |kind: Qwen4LayerKind| {
        config
            .layers
            .iter()
            .position(|k| *k == kind)
            .ok_or_else(|| Error::ModelLoadError(format!("Qwen4 config has no {kind:?} layer")))
    };
    let dense = |name: String, rows: usize, cols: usize| Probe {
        name,
        rows,
        cols,
        fp8: false,
    };
    Ok(match class {
        ProjectionClass::RoutedExperts => {
            let l = layer_prefix(0);
            let i = config.expert_width;
            vec![
                Probe {
                    name: expert_module(&l, 0, "gate_proj"),
                    rows: i,
                    cols: h,
                    fp8: true,
                },
                Probe {
                    name: expert_module(&l, 0, "down_proj"),
                    rows: h,
                    cols: i,
                    fp8: true,
                },
            ]
        }
        ProjectionClass::SharedExperts => {
            let m = format!("{}.mlp.shared_expert", layer_prefix(0));
            let si = config.shared_width;
            vec![
                dense(format!("{m}.gate_proj.weight"), si, h),
                dense(format!("{m}.down_proj.weight"), h, si),
            ]
        }
        ProjectionClass::DeltaNet => {
            let x = format!(
                "{}.linear_attn",
                layer_prefix(first(Qwen4LayerKind::DeltaNet)?)
            );
            let d = &config.deltanet;
            vec![
                dense(format!("{x}.in_proj_qkv.weight"), d.conv_channels(), h),
                dense(format!("{x}.out_proj.weight"), h, d.value_width()),
            ]
        }
        ProjectionClass::Attention => {
            let a = format!("{}.self_attn", layer_prefix(first(Qwen4LayerKind::Qsa)?));
            let q = &config.qsa;
            vec![
                dense(format!("{a}.q_proj.weight"), config.q_proj_rows(), h),
                dense(format!("{a}.o_proj.weight"), h, q.heads * q.head_dim),
                dense(
                    format!("{a}.indexer.index_qk_proj.weight"),
                    (q.index_heads + 1) * q.index_head_dim,
                    h,
                ),
            ]
        }
        ProjectionClass::LmHead => vec![dense(LM_HEAD.to_string(), config.vocab, h)],
    })
}

/// Up to [`SELF_CHECK_ROWS`] rows spread over `rows`, ascending.
fn sampled_rows(rows: usize) -> Vec<usize> {
    let count = rows.min(SELF_CHECK_ROWS);
    (0..count).map(|i| i * rows / count).collect()
}

fn probe_values(checkpoint: &Qwen4Checkpoint, probe: &Probe) -> Result<Vec<f32>> {
    let rows = sampled_rows(probe.rows);
    let mut out = vec![0f32; rows.len() * probe.cols];
    if probe.fp8 {
        let block = checkpoint.fp8_block(&probe.name, probe.rows, probe.cols)?;
        for (row, dst) in rows.iter().zip(out.chunks_exact_mut(probe.cols)) {
            block.row(*row, dst);
        }
    } else {
        let mapped = checkpoint.mapped_rows(&probe.name, probe.rows, probe.cols)?;
        for (row, dst) in rows.iter().zip(out.chunks_exact_mut(probe.cols)) {
            mapped.row(*row, dst)?;
        }
    }
    Ok(out)
}

/// The relative L2 error of the Q8_0 step kernel over `values` (`rows` of
/// `cols`, exact F32) against the same rows in F64.
pub fn q8_0_relative_error(values: &[f32], rows: usize, cols: usize) -> Result<f64> {
    let layer = Qwen4Linear::from_values(values.to_vec(), rows, cols, WeightForm::Q8_0)?;
    let x = xorshift_values(SELF_CHECK_INPUTS * cols, 0x0E4A, 1.0);
    let y = layer.forward(&x, SELF_CHECK_INPUTS, KernelPhase::Step)?;
    let mut expected = vec![0f32; SELF_CHECK_INPUTS * rows];
    for m in 0..SELF_CHECK_INPUTS {
        let input = &x[m * cols..(m + 1) * cols];
        for (row, weights) in values.chunks_exact(cols).enumerate() {
            expected[m * rows + row] = input
                .iter()
                .zip(weights)
                .map(|(a, b)| f64::from(*a) * f64::from(*b))
                .sum::<f64>() as f32;
        }
    }
    Ok(relative_l2(&y, &expected))
}

/// The form each class loads in for `precision`, and the report. An F32
/// load checks nothing; a Q8_0 load checks every class whose width Q8_0
/// can block (narrower classes load F32 regardless).
pub fn decide_cpu_forms(
    checkpoint: &Qwen4Checkpoint,
    config: &Qwen4Config,
    form: WeightForm,
    tolerance: f64,
) -> Result<PrecisionReport> {
    let mut report = PrecisionReport {
        tolerance,
        checks: Vec::new(),
        q8_fallback_classes: 0,
        forms: ClassForms::uniform(form),
    };
    if form != WeightForm::Q8_0 {
        return Ok(report);
    }
    for class in ProjectionClass::ALL {
        let mut worst = 0f64;
        for probe in probes(config, class)? {
            if probe.cols % Q8_0_BLOCK != 0 {
                continue;
            }
            let values = probe_values(checkpoint, &probe)?;
            let error = q8_0_relative_error(&values, values.len() / probe.cols, probe.cols)?;
            worst = worst.max(error);
            report.checks.push(ProjectionCheck {
                class,
                tensor: probe.name,
                relative_l2: error,
            });
        }
        // `relative_l2` saturates a non-finite error to infinity.
        if worst > tolerance {
            tracing::warn!(
                "Qwen4: Q8_0 {} projections deviate by {worst:.3e} (tolerance {tolerance:.1e}); \
                 keeping them F32",
                class.name()
            );
            report.forms.set(class, WeightForm::F32);
            report.q8_fallback_classes += 1;
        }
    }
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ordinary_weights_pass_and_f16_scale_underflow_fails_the_q8_0_check() {
        let (rows, cols) = (64, 256);
        let ordinary = xorshift_values(rows * cols, 11, 0.05);
        let error = q8_0_relative_error(&ordinary, rows, cols).unwrap();
        assert!(error < Q8_0_TOLERANCE / 2.0, "{error}");
        // A 40x outlier in every block flattens the rest of the block to a
        // few steps, and still stays inside the tolerance.
        let mut outliers = ordinary.clone();
        outliers.iter_mut().step_by(32).for_each(|v| *v = 2.0);
        let error = q8_0_relative_error(&outliers, rows, cols).unwrap();
        assert!(error < Q8_0_TOLERANCE, "{error}");
        // Block scales under F16's smallest subnormal store as zero.
        let tiny = ordinary.iter().map(|v| v * 1e-5).collect::<Vec<_>>();
        let error = q8_0_relative_error(&tiny, rows, cols).unwrap();
        assert!(error > 0.5, "{error}");
        assert_eq!(sampled_rows(1000).len(), SELF_CHECK_ROWS);
        assert_eq!(sampled_rows(10), (0..10).collect::<Vec<_>>());
    }

    #[test]
    fn the_tiny_checkpoint_checks_every_class_and_keeps_q8_0() {
        let dir = super::super::tests::golden_dir();
        let config = Qwen4Config::load(&dir).unwrap();
        let checkpoint = Qwen4Checkpoint::open(&dir, &config).unwrap();
        let report =
            decide_cpu_forms(&checkpoint, &config, WeightForm::Q8_0, Q8_0_TOLERANCE).unwrap();
        for class in ProjectionClass::ALL {
            assert!(
                report.checks.iter().any(|check| check.class == class),
                "{class:?} was not checked"
            );
            assert_eq!(report.forms.form(class), WeightForm::Q8_0, "{class:?}");
        }
        assert_eq!(report.q8_fallback_classes, 0);
        // A tolerance nothing meets keeps every class F32 and says so.
        let strict = decide_cpu_forms(&checkpoint, &config, WeightForm::Q8_0, 0.0).unwrap();
        assert_eq!(strict.forms, ClassForms::uniform(WeightForm::F32));
        assert_eq!(
            strict.q8_fallback_classes,
            ProjectionClass::ALL.len() as u64
        );
        // An F32 load checks nothing.
        let exact = decide_cpu_forms(&checkpoint, &config, WeightForm::F32, 0.0).unwrap();
        assert!(exact.checks.is_empty());
        assert_eq!(exact.forms, ClassForms::uniform(WeightForm::F32));
    }
}
