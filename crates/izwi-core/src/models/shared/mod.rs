//! Shared model infrastructure used by all architecture implementations.
//!
//! This module holds reusable components that should not depend on any
//! specific model family.

pub mod attention;
pub mod chat;
pub mod codecs;
pub mod config;
pub(crate) mod decoder_precision;
pub(crate) mod detokenize;
pub mod grammar;
pub mod media;
pub mod memory;
pub mod moe;
pub mod noise;
pub mod rope;
pub(crate) mod row_groups;
pub mod sampling;
pub mod speculative_sampling;
pub(crate) mod speech_duration;
pub(crate) mod state;
pub mod telemetry;
pub(crate) mod text_normalize;
pub(crate) mod tool_constraint;
#[cfg(test)]
pub(crate) mod tool_prompt_reference;
pub mod weights;
