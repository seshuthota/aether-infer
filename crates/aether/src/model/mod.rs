//! Models: hyperparameters, weights, the forward pass, and sampling.

pub mod codec12hz;
pub mod config;
pub mod dflash;
#[cfg(feature = "hexagon")]
pub mod dsp;
pub mod gguf;
#[cfg(feature = "vulkan")]
pub mod gpu;
pub mod hf;
pub mod kvcache;
pub mod lfm3_audio;
#[allow(dead_code)] // D5's API is the first caller outside the tests
pub mod lfm3_duplex;
pub mod lfm_stack;
pub mod llama2c;
pub mod moe;
pub mod moonshine;
pub mod qwen3tts;
#[cfg(test)]
pub(crate) mod reference;
pub mod sampler;
pub mod tensors;
pub mod transformer;
pub mod vision;
pub mod vision_lfm3;
pub mod whisper;

pub use config::{Config, RopeLayout};
pub use transformer::{Multimodal, NoTrace, Observer, Transformer};

/// Loads any supported model: a `.gguf` file, a Hugging Face checkpoint
/// directory, or a llama2.c `.bin` file. The KV cache is sized for at most
/// `max_seq` positions.
pub fn load_any(path: &std::path::Path, max_seq: usize) -> std::io::Result<(Config, transformer::Weights)> {
    if path.extension().is_some_and(|e| e == "gguf") {
        gguf::load(path, max_seq).map(|(c, w, _)| (c, w))
    } else if path.is_dir() {
        hf::load(path, max_seq)
    } else {
        llama2c::load(path).map(|(mut c, w)| {
            c.seq_len = c.seq_len.min(max_seq);
            (c, w)
        })
    }
}
