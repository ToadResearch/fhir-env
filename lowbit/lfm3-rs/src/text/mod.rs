//! Text handling with no external files: tokenizer and chat template from the GGUF, tool-call parsing.
//! Builds for wasm32 (feature `text`: tokenizers with fancy-regex, minijinja).
pub mod template;
pub mod tokenizer;
pub mod toolcall;
#[cfg(not(target_arch = "wasm32"))]
pub mod check;

pub use template::{ChatTemplate, RenderOpts};
pub use tokenizer::{StreamDecoder, Tokenizer};
pub use toolcall::{parse_assistant, Delta, ParsedAssistant, StreamParser, ToolCall};

/// re-exported so callers (e.g. wasm bindings) use the same serde_json (preserve_order) build
pub use serde_json;
