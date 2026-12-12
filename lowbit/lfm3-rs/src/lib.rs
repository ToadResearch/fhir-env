//! lfm3-rs: CPU decode runtime for LiquidAI LFM3 GGUF models.
pub mod attn;
pub mod gguf;
pub mod kernels;
pub mod model;
pub mod pool;
pub mod quant;
#[cfg(feature = "text")]
pub mod text;
/// OpenAI-compatible chat server (CPU)
#[cfg(all(feature = "text", not(target_arch = "wasm32")))]
pub mod server;
