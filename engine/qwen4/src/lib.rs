//! Qwen4-35B-A3B executor for the Telluda vLLM engine core.

pub mod gguf;
pub mod gpu;
pub mod model;
pub mod quant;
pub mod simd;
pub mod tables;

pub use gpu::Gpu;
pub use model::{BatchItem, GpuPlan, Model, SeqState, Timing};
