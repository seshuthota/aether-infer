//! A loaded model ready to generate text: the transformer plus the way its
//! family turns text into tokens and back. Shared by the `aether` CLI and
//! the C ABI (`ffi`) the Android app calls.

use crate::chat::ChatTemplate;
use crate::format::gguf::Value;
use crate::format::imatrix::Imatrix;
use crate::format::json::Json;
use crate::kernels::argmax;
use crate::model::sampler::Sampler;
use crate::model::{Transformer, gguf, hf, llama2c};
use crate::pool::ThreadPool;
use crate::tokenizer::{bytelevel, llama2c as l2c_tok, spm_bpe};
use crate::weight::Format;
use std::io;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// How a model family turns text into tokens and back, and which tokens
/// end a generation.
pub enum Text {
    /// llama2.c: BOS first; BOS again means "story over".
    Llama2c(l2c_tok::Tokenizer),
    /// Hugging Face byte-level BPE (SmolLM2, Qwen2, Qwen3.5, LFM3, Llama 3): no BOS
    /// added; stops at end-of-text or the chat end-of-turn token; `chat` is
    /// the template the model's own `chat_template` names. `decision` is set
    /// for a decision model (Intern-Decision), which answers typed requests.
    Hf { tok: Box<bytelevel::Tokenizer>, start: usize, stops: Vec<usize>, chat: ChatTemplate, decision: Option<Box<crate::decision::Profile>> },
    /// SentencePiece-style BPE (Gemma 3 and Gemma 4): BOS always first
    /// (llama.cpp forces it); stops at EOS or the family's end-of-turn
    /// token.
    Spm { tok: Box<spm_bpe::Tokenizer>, bos: usize, stops: Vec<usize>, family: SpmFamily },
}

/// Which SentencePiece-BPE family a model is: its turn markup and template.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpmFamily {
    /// `<start_of_turn>` … `<end_of_turn>` (Gemma 3).
    Gemma3,
    /// `<|turn>` … `<turn|>`, `<|channel>` reasoning (Gemma 4).
    Gemma4,
}

impl Text {
    /// The tokenizer and stop tokens a GGUF file's metadata describes.
    pub fn from_gguf(g: &crate::format::gguf::Gguf) -> io::Result<Text> {
        let id = |k: &str| g.get(k).and_then(Value::as_u64).map(|v| v as usize);
        if matches!(g.get("tokenizer.ggml.model").and_then(Value::as_str), Some("gemma4" | "llama" | "spm")) {
            let arch = g.get("general.architecture").and_then(Value::as_str).unwrap_or("?");
            // The turn token that ends a message, and the template it goes
            // with.
            let (family, turn) = match arch {
                "gemma3" => (SpmFamily::Gemma3, "<end_of_turn>"),
                "gemma4" => (SpmFamily::Gemma4, "<turn|>"),
                other => return Err(io::Error::new(io::ErrorKind::InvalidData, format!("a SentencePiece-style tokenizer of architecture {other:?}"))),
            };
            let tok = spm_bpe::Tokenizer::from_gguf(g)?;
            let mut stops: Vec<usize> = id("tokenizer.ggml.eos_token_id").into_iter().collect();
            stops.extend(tok.token_id(turn));
            // Gemma 4's generation config ends a reply at `<eos>` and
            // `<|tool_response>` too (eos_token_id [1, 106, 50]): after a
            // call the model waits for the result, or ends.
            if family == SpmFamily::Gemma4 {
                stops.extend(tok.token_id("<eos>"));
                stops.extend(tok.token_id("<|tool_response>"));
            }
            stops.dedup();
            let bos = id("tokenizer.ggml.bos_token_id").ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "no BOS token"))?;
            return Ok(Text::Spm { tok: Box::new(tok), bos, stops, family });
        }
        let tok = bytelevel::Tokenizer::from_gguf(g)?;
        let mut stops: Vec<usize> = id("tokenizer.ggml.eos_token_id").into_iter().collect();
        stops.extend(tok.token_id("<|im_end|>"));
        stops.extend(tok.token_id("<|eot_id|>"));
        // Llama 3's end of a message that called a tool (128008, in its
        // generation config's eos_token_id).
        stops.extend(tok.token_id("<|eom_id|>"));
        stops.extend(tok.token_id("<|endoftext|>"));
        stops.extend(tok.token_id("<|end_of_text|>"));
        let start = id("tokenizer.ggml.bos_token_id").or(stops.first().copied()).unwrap_or(0);
        let lfm3 = g.get("general.architecture").and_then(Value::as_str) == Some("lfm3");
        let chat = ChatTemplate::detect(g.get("tokenizer.chat_template").and_then(Value::as_str), lfm3);
        let decision = crate::decision::Profile::from_gguf(g, &tok).map(Box::new);
        Ok(Text::Hf { tok: Box::new(tok), start, stops, chat, decision })
    }

    /// The decision profile, if the model answers decision requests.
    pub fn decision(&self) -> Option<&crate::decision::Profile> {
        match self {
            Text::Hf { decision, .. } => decision.as_deref(),
            _ => None,
        }
    }

    pub fn encode(&self, prompt: &str) -> Vec<usize> {
        match self {
            Text::Llama2c(t) => t.encode(prompt, true, false),
            Text::Hf { tok, start, .. } => {
                let mut ids = tok.encode(prompt);
                if ids.is_empty() {
                    vec![*start]
                } else {
                    // A tokenizer whose post-processor prepends a BOS
                    // (Llama 3's) does so once: a rendered template that
                    // already starts with it keeps its own.
                    if let Some(bos) = tok.bos()
                        && ids[0] != bos
                    {
                        ids.insert(0, bos);
                    }
                    ids
                }
            }
            Text::Spm { tok, bos, .. } => std::iter::once(*bos).chain(tok.encode(prompt)).collect(),
        }
    }

    /// Bytes to print for `next` following `prev`. (Bytes, not text: one
    /// character can be split across tokens.)
    pub fn piece(&self, prev: usize, next: usize) -> Vec<u8> {
        match self {
            Text::Llama2c(t) => {
                let p = t.decode(prev, next);
                // Like llama2.c's safe_printf: skip lone non-printable bytes.
                if p.len() == 1 && !(p[0].is_ascii_graphic() || p[0].is_ascii_whitespace()) { Vec::new() } else { p }
            }
            Text::Hf { tok, .. } => tok.token_bytes(next),
            Text::Spm { tok, .. } => tok.token_bytes(next),
        }
    }

    /// Bytes for the first prompt token, which has no predecessor: nothing
    /// for llama2.c (it is BOS), the token itself otherwise.
    pub fn first_piece(&self, id: usize) -> Vec<u8> {
        match self {
            Text::Llama2c(_) => Vec::new(),
            Text::Hf { tok, .. } => tok.token_bytes(id),
            Text::Spm { tok, bos, .. } => {
                if id == *bos {
                    Vec::new()
                } else {
                    tok.token_bytes(id)
                }
            }
        }
    }

    /// The token llama.cpp puts at the start of each perplexity chunk, if
    /// the tokenizer adds one: BOS for llama2.c and Gemma 4, none for
    /// SmolLM2 / Qwen2.
    pub fn chunk_bos(&self) -> Option<usize> {
        match self {
            Text::Llama2c(_) => Some(l2c_tok::BOS),
            // The families whose tokenizers prepend one (Llama 3):
            // llama-perplexity puts a BOS at the start of every chunk.
            Text::Hf { tok, .. } => tok.bos(),
            Text::Spm { bos, .. } => Some(*bos),
        }
    }

    /// How many token ids the vocabulary has; a larger id is bad input.
    pub fn vocab_size(&self) -> usize {
        match self {
            Text::Llama2c(t) => t.vocab_size(),
            Text::Hf { tok, .. } => tok.vocab_size(),
            Text::Spm { tok, .. } => tok.vocab_size(),
        }
    }

    pub fn is_stop(&self, id: usize) -> bool {
        match self {
            Text::Llama2c(_) => id == l2c_tok::BOS,
            Text::Hf { stops, .. } | Text::Spm { stops, .. } => stops.contains(&id),
        }
    }

    /// The id of a special or plain token written exactly as `token`.
    pub fn token_id(&self, token: &str) -> Option<usize> {
        match self {
            Text::Llama2c(_) => None,
            Text::Hf { tok, .. } => tok.token_id(token),
            Text::Spm { tok, .. } => tok.token_id(token),
        }
    }

    pub fn is_lfm3(&self) -> bool {
        matches!(self, Text::Hf { chat: ChatTemplate::Lfm3, .. })
    }

    /// Whether this model's chat template reasons by default (LFM3 does;
    /// Gemma 4's and Qwen3.5's `enable_thinking` is off unless asked).
    pub fn thinks_by_default(&self) -> bool {
        match self {
            Text::Hf { chat, .. } => chat.thinks_by_default(),
            _ => false,
        }
    }

    /// The template a byte-level BPE model's chats are rendered in.
    pub fn chat_template(&self) -> Option<&ChatTemplate> {
        match self {
            Text::Hf { chat, .. } => Some(chat),
            _ => None,
        }
    }

    /// The tags around a reasoning span in a reply.
    pub fn think_tags(&self) -> (&'static [u8], &'static [u8]) {
        match self {
            Text::Spm { family: SpmFamily::Gemma4, .. } => (b"<|channel>", b"<channel|>"),
            _ => (b"<think>", b"</think>"),
        }
    }

    /// A conversation in this model's chat template, ready for the
    /// assistant's next message; `None` for llama2.c, which has none, and
    /// for a template the engine does not render. `tools` only where
    /// [`Text::has_tools`].
    pub fn render_chat(&self, messages: &[crate::chat::Message], tools: &[crate::chat::Tool], thinking: bool) -> Option<String> {
        match self {
            Text::Llama2c(_) => None,
            Text::Hf { chat, .. } => chat.render(messages, tools, thinking),
            Text::Spm { family: SpmFamily::Gemma3, .. } => Some(crate::chat::gemma3_messages(messages, thinking)),
            Text::Spm { family: SpmFamily::Gemma4, .. } => Some(crate::chat::gemma4_messages(messages, tools, thinking)),
        }
    }

    /// Whether the engine renders this model's tools, calls and results.
    pub fn has_tools(&self) -> bool {
        matches!(self, Text::Hf { chat, .. } if chat.has_tools()) || matches!(self, Text::Spm { family: SpmFamily::Gemma4, .. })
    }

    /// The texts a call starts with in a reply.
    pub(crate) fn tool_call_open(&self) -> &'static [&'static str] {
        match self {
            Text::Hf { chat, .. } => chat.call_open(),
            _ => &[crate::toolcall::GEMMA4_CALL_OPEN],
        }
    }

    /// What the model's template refuses to render with tools
    /// ([`crate::chat::ChatTemplate::check_tools`]).
    pub fn check_tools(&self, messages: &[crate::chat::Message], tools: &[crate::chat::Tool]) -> Result<(), String> {
        match self {
            Text::Hf { chat, .. } => chat.check_tools(messages, tools),
            _ => Ok(()),
        }
    }

    /// The calls in a reply's text from its first call on
    /// ([`crate::chat::ChatTemplate::parse_tool_calls`]; Gemma 4's own).
    pub(crate) fn parse_tool_calls(&self, text: &str, tools: &[crate::chat::Tool]) -> Option<Vec<crate::chat::ToolCall>> {
        match self {
            Text::Hf { chat, .. } => chat.parse_tool_calls(text, tools),
            Text::Spm { family: SpmFamily::Gemma4, .. } => crate::toolcall::parse_gemma4(text),
            _ => None,
        }
    }

    /// The tokens [`Text::is_stop`] accepts.
    pub fn stop_tokens(&self) -> Vec<usize> {
        match self {
            Text::Llama2c(_) => vec![l2c_tok::BOS],
            Text::Hf { stops, .. } | Text::Spm { stops, .. } => stops.clone(),
        }
    }

    /// The prompt for a one-turn chat, in this model's template (the user
    /// text as it is for llama2.c and a template the engine does not render).
    pub fn chat_prompt(&self, system: Option<&str>, user: &str, thinking: bool) -> String {
        let system = system.filter(|s| !s.is_empty()).map(crate::chat::Message::system);
        let messages: Vec<_> = system.into_iter().chain([crate::chat::Message::user(user)]).collect();
        self.render_chat(&messages, &[], thinking).unwrap_or_else(|| user.to_string())
    }
}

/// Timings of one generation.
#[derive(Debug, Clone, Copy, Default)]
pub struct Stats {
    /// Prompt tokens processed in the batched prefill.
    pub prefill_tokens: usize,
    pub prefill: Duration,
    /// Forward passes after the prefill (one per generated token after the
    /// first; the first comes from the prefill's logits).
    pub decode_tokens: usize,
    pub decode: Duration,
}

/// Counts from [`Session::generate_lookup`].
#[derive(Debug, Clone, Copy, Default)]
pub struct Lookup {
    /// Batched verification passes (each also yields one certain token).
    pub passes: usize,
    /// Draft tokens proposed, and how many of them the model agreed with.
    pub drafted: usize,
    pub accepted: usize,
}

/// The tokens that followed the most recent earlier occurrence of the last
/// `ngram` tokens of `hist`, at most `k` of them (prompt lookup decoding:
/// text often repeats what came before, and then the past is a free draft).
fn lookup_draft(hist: &[usize], ngram: usize, k: usize) -> &[usize] {
    if hist.len() <= ngram {
        return &[];
    }
    let tail = &hist[hist.len() - ngram..];
    // Latest match first; a match must leave at least one token after it.
    for i in (0..hist.len() - ngram).rev() {
        if &hist[i..i + ngram] == tail {
            let from = i + ngram;
            return &hist[from..(from + k).min(hist.len())];
        }
    }
    &[]
}

/// How many of a proposed draft to check, adapted to how the last passes
/// went. A pass whose drafts are all rejected costs more than a decode step
/// and yields the same one token: on prose a Q4_K_M model on the GPU
/// accepted 10 of 60 drafts and decoded at 64 against 72 tok/s plain
/// (results/phase-l3.md, step 14). So:
///
/// - any accepted: back to the `k` asked for;
/// - none accepted: one fewer, and once a 1-token draft fails, the next
///   1, 2, 4 or 8 drafts are skipped (plain decoding), the wait doubling
///   while probes keep failing and resetting when one is accepted.
///
/// The first version shrank after a partial acceptance (to one fewer than
/// checked, at least one past the accepted) and waited up to 64: on the
/// phone (results/phase-l3.md, step 24) that lost 5-14 % against the fixed
/// length on a reply that copies the prompt, and on a story it drafted 177
/// tokens where the fixed length drafted 315 and was 20 % faster.
#[derive(Debug, Clone, Copy)]
pub struct DraftLen {
    k: usize,
    max: usize,
    skip: usize,
    wait: usize,
}

impl DraftLen {
    pub fn new(max: usize) -> DraftLen {
        DraftLen { k: max, max, skip: 0, wait: 1 }
    }

    /// The draft length to check now; 0 means decode this token plainly.
    pub fn allow(&mut self) -> usize {
        if self.skip > 0 {
            self.skip -= 1;
            return 0;
        }
        self.k
    }

    /// After a pass that checked `drafted` tokens and accepted `accepted`.
    pub fn update(&mut self, drafted: usize, accepted: usize) {
        if accepted > 0 {
            self.wait = 1;
            self.k = self.max;
        } else if drafted <= 1 {
            self.skip = self.wait;
            self.wait = (2 * self.wait).min(8);
        } else {
            self.k = (drafted - 1).max(1);
        }
    }
}

pub struct Session {
    pub model: Transformer,
    pub text: Arc<Text>,
    /// Lookup and draft-model decoding check the `k` tokens asked for every
    /// time, instead of adapting the length ([`DraftLen`]).
    pub lookup_fixed: bool,
}

impl Session {
    /// Loads a `.gguf` file, a Hugging Face directory, or a llama2.c `.bin`
    /// (with its `tokenizer.bin` at `l2c_tokenizer`, default next to it),
    /// converts the matrices to `format`, and spreads work over `cores`.
    pub fn open(path: &Path, l2c_tokenizer: Option<&Path>, max_seq: usize, format: Format, cores: Option<&[usize]>) -> io::Result<Session> {
        Session::open_imatrix(path, l2c_tokenizer, max_seq, format, None, cores)
    }

    /// [`Session::open`], quantizing with an importance matrix (see
    /// [`Weights::convert`](crate::model::transformer::Weights::convert)).
    pub fn open_imatrix(
        path: &Path,
        l2c_tokenizer: Option<&Path>,
        max_seq: usize,
        format: Format,
        imatrix: Option<&Imatrix>,
        cores: Option<&[usize]>,
    ) -> io::Result<Session> {
        Session::open_loops(path, l2c_tokenizer, max_seq, format, imatrix, cores, None)
    }

    /// [`Session::open_imatrix`] with the loops per token of a looped model
    /// (see [`gguf::load_loops`]).
    pub fn open_loops(
        path: &Path,
        l2c_tokenizer: Option<&Path>,
        max_seq: usize,
        format: Format,
        imatrix: Option<&Imatrix>,
        cores: Option<&[usize]>,
        loops: Option<usize>,
    ) -> io::Result<Session> {
        let gguf_file = path.extension().is_some_and(|e| e == "gguf");
        if loops.is_some() && !gguf_file {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "a loop count is for looped models (a dory2 GGUF)"));
        }
        let (config, weights, text) = if gguf_file {
            let (config, weights, g) = gguf::load_loops(path, max_seq, loops)?;
            (config, weights, Text::from_gguf(&g)?)
        } else if path.is_dir() {
            let (config, weights) = hf::load(path, max_seq)?;
            let tok = bytelevel::Tokenizer::load(path.join("tokenizer.json"))?;
            let cfg = Json::parse(&std::fs::read_to_string(path.join("config.json"))?).unwrap_or(Json::Null);
            let id = |k: &str| cfg.get(k).and_then(Json::as_usize);
            let mut stops: Vec<usize> = id("eos_token_id").into_iter().collect();
            stops.extend(tok.token_id("<|im_end|>"));
            let start = id("bos_token_id").or(stops.first().copied()).unwrap_or(0);
            // The template: chat_template.jinja, or tokenizer_config.json's.
            let jinja = std::fs::read_to_string(path.join("chat_template.jinja")).ok().or_else(|| {
                let c = Json::parse(&std::fs::read_to_string(path.join("tokenizer_config.json")).ok()?).ok()?;
                c.get("chat_template").and_then(Json::as_str).map(str::to_string)
            });
            let chat = ChatTemplate::detect(jinja.as_deref(), false);
            (config, weights, Text::Hf { tok: Box::new(tok), start, stops, chat, decision: None })
        } else {
            let (mut config, weights) = llama2c::load(path)?;
            config.seq_len = config.seq_len.min(max_seq);
            let tok_path = l2c_tokenizer.map(Path::to_path_buf).unwrap_or_else(|| path.with_file_name("tokenizer.bin"));
            let tok = l2c_tok::Tokenizer::load(&tok_path, config.vocab_size)?;
            (config, weights, Text::Llama2c(tok))
        };
        let weights = weights.convert(&config, format, imatrix)?;
        let mut model = Transformer::new(config, weights);
        if let Some(cores) = cores {
            // One thread per core; the calling thread becomes the first.
            model.set_pool(ThreadPool::new(cores)?);
        }
        Ok(Session { model, text: Arc::new(text), lookup_fixed: false })
    }

    /// Generates from `prompt` for at most `steps` positions (prompt
    /// included) or until a stop token, passing each piece of text to
    /// `emit` as soon as it exists; `emit` returning `false` stops early.
    /// With `echo_prompt`, the prompt's own pieces are emitted first.
    pub fn generate(&mut self, prompt: &str, sampler: &mut Sampler, steps: usize, echo_prompt: bool, mut emit: impl FnMut(&[u8]) -> bool) -> Stats {
        let steps = steps.min(self.model.config.seq_len);
        let tokens = self.text.encode(prompt);
        let mut stats = Stats::default();
        if echo_prompt && !emit(&self.text.first_piece(tokens[0])) {
            return stats;
        }
        // Prefill: the whole prompt in one batched pass. Its logits are those
        // after the last prompt token, so they already give the first
        // generated token: time to first token is the prefill time.
        let np = tokens.len().min(steps);
        let t0 = Instant::now();
        let mut logits = self.model.forward_batch(&tokens[..np], 0).to_vec();
        stats.prefill = t0.elapsed();
        stats.prefill_tokens = np;
        if echo_prompt {
            for p in 0..np - 1 {
                if !emit(&self.text.piece(tokens[p], tokens[p + 1])) {
                    return stats;
                }
            }
        }
        // Decode: one forward pass per new token.
        let t1 = Instant::now();
        let mut pos = np;
        if np == tokens.len() {
            let mut token = tokens[np - 1];
            loop {
                let next = sampler.pick(&mut logits);
                if self.text.is_stop(next) || !emit(&self.text.piece(token, next)) {
                    break;
                }
                token = next;
                if pos >= steps {
                    break;
                }
                logits.copy_from_slice(self.model.forward(token, pos));
                pos += 1;
            }
        }
        stats.decode = t1.elapsed();
        stats.decode_tokens = pos - np;
        stats
    }
}

impl Session {
    /// Generation with prompt lookup decoding: after each certain token, up
    /// to `k` draft tokens are copied from the most recent earlier place
    /// where the last `ngram` tokens occurred ([`lookup_draft`]), and the
    /// certain token plus the drafts go through the model in one batched
    /// pass. Row r of its logits predicts the token after input r; each
    /// draft is checked against its row with [`Sampler::sample_draft`]
    /// (greedy: equal to the argmax; sampling: accepted with its
    /// probability, which keeps the sampler's distribution), and the first
    /// rejection's replacement is the next certain token. All weights are
    /// read once per pass, so every accepted draft is a token for (almost)
    /// free. Cache entries of rejected drafts are overwritten later.
    ///
    /// The batched pass computes the same logits by another summation
    /// order, and on quantized models that moves them by up to ~0.6
    /// (results/phase-6.md, "Prompt lookup decoding"), so a greedy run can
    /// fork from plain greedy decoding where two tokens are that close.
    pub fn generate_lookup(
        &mut self,
        prompt: &str,
        sampler: &mut Sampler,
        steps: usize,
        k: usize,
        ngram: usize,
        on_prompt: &mut dyn FnMut(usize, usize) -> bool,
        emit: impl FnMut(&[u8]) -> bool,
    ) -> (Stats, Lookup) {
        let k = k.min(crate::model::transformer::MAX_DRAFT - 1);
        self.generate_speculative(prompt, sampler, steps, k, |_, hist, max| lookup_draft(hist, ngram, k.min(max)).to_vec(), on_prompt, emit)
    }

    /// Speculative decoding with a small draft model of the same family
    /// (same vocabulary): after each certain token the draft model runs up
    /// to `k` greedy steps on its own cache, and the target checks them in
    /// one batched pass as in [`Session::generate_lookup`]. The draft's
    /// guesses only decide how much work is skipped; which tokens come out
    /// is decided by the target, so greedy text is the target's greedy text
    /// (under its batched numbers) and sampled text keeps its distribution.
    pub fn generate_draft(
        &mut self,
        draft: &mut Drafter,
        prompt: &str,
        sampler: &mut Sampler,
        steps: usize,
        k: usize,
        on_prompt: &mut dyn FnMut(usize, usize) -> bool,
        emit: impl FnMut(&[u8]) -> bool,
    ) -> (Stats, Lookup) {
        let k = k.min(crate::model::transformer::MAX_DRAFT - 1);
        assert_eq!(draft.model.config.vocab_size, self.model.config.vocab_size, "draft and target models need the same vocabulary");
        assert!(draft.model.config.seq_len >= steps.min(self.model.config.seq_len), "draft model's context is too short");
        // The draft reads the prompt up front, all but its last token (the
        // first proposal feeds that), and this counts as prefill time.
        let t0 = Instant::now();
        let tokens = self.text.encode(prompt);
        let np = tokens.len().min(steps);
        draft.fed.clear();
        if np > 1 {
            self.model.swap_pool(&mut draft.model);
            draft.model.forward_batch(&tokens[..np - 1], 0);
            self.model.swap_pool(&mut draft.model);
            draft.fed.extend_from_slice(&tokens[..np - 1]);
        }
        let ahead = t0.elapsed();
        let (mut stats, look) =
            self.generate_speculative(prompt, sampler, steps, k, |target, hist, max| draft.propose(target, hist, k.min(max)), on_prompt, emit);
        stats.prefill += ahead;
        (stats, look)
    }

    /// The loop shared by lookup and draft-model decoding. `propose(target,
    /// hist, max)` returns at most `max` draft tokens to follow `hist` (all
    /// certain tokens so far; `max` is at most `k`, less as [`DraftLen`]
    /// adapts it); the target model is passed so a draft model can borrow
    /// its thread pool.
    #[allow(clippy::too_many_arguments)]
    fn generate_speculative(
        &mut self,
        prompt: &str,
        sampler: &mut Sampler,
        steps: usize,
        k: usize,
        mut propose: impl FnMut(&mut Transformer, &[usize], usize) -> Vec<usize>,
        on_prompt: &mut dyn FnMut(usize, usize) -> bool,
        mut emit: impl FnMut(&[u8]) -> bool,
    ) -> (Stats, Lookup) {
        let steps = steps.min(self.model.config.seq_len);
        let mut hist = self.text.encode(prompt);
        let (mut stats, mut look) = (Stats::default(), Lookup::default());
        let mut len = DraftLen::new(k);
        let np = hist.len().min(steps);
        let t0 = Instant::now();
        let model = &mut self.model;
        let read = prompt_reported(&hist[..np], Some(crate::api::PROMPT_CHUNK), on_prompt, |part, at| Ok::<_, ()>(model.forward_batch(part, at).to_vec()));
        stats.prefill = t0.elapsed();
        let Ok((done, Some(mut logits))) = read else {
            stats.prefill_tokens = read.map_or(0, |(done, _)| done);
            return (stats, look);
        };
        stats.prefill_tokens = done;
        let mut next = sampler.pick(&mut logits);
        let t1 = Instant::now();
        let vocab = self.model.config.vocab_size;
        // `pos`: positions in the cache; `next` is certain but not yet in it.
        let mut pos = np;
        if np == hist.len() {
            'tokens: loop {
                if self.text.is_stop(next) || !emit(&self.text.piece(hist[pos - 1], next)) || pos >= steps {
                    break;
                }
                hist.push(next);
                let allow = if self.lookup_fixed { k } else { len.allow() };
                let draft = if allow == 0 { Vec::new() } else { propose(&mut self.model, &hist, (steps - pos - 1).min(allow)) };
                if draft.is_empty() {
                    next = sampler.pick(&mut self.model.forward(next, pos).to_vec());
                    pos += 1;
                    continue;
                }
                let input: Vec<usize> = std::iter::once(next).chain(draft.iter().copied()).collect();
                let mut rows = self.model.forward_batch_logits(&input, pos, 0).to_vec();
                look.passes += 1;
                look.drafted += draft.len();
                pos += 1;
                // Row r follows input[r]; draft[r] = input[r + 1].
                let mut rows = rows.chunks_exact_mut(vocab);
                for (i, &d) in draft.iter().enumerate() {
                    let (t, accepted) = sampler.pick_draft(rows.next().unwrap(), d);
                    if !accepted {
                        len.update(draft.len(), i);
                        self.model.restore_conv(pos - 1);
                        next = t;
                        continue 'tokens;
                    }
                    if self.text.is_stop(d) || !emit(&self.text.piece(hist[pos - 1], d)) {
                        break 'tokens;
                    }
                    look.accepted += 1;
                    hist.push(d);
                    pos += 1;
                }
                // Every draft accepted: the last row gives the next token.
                len.update(draft.len(), draft.len());
                next = sampler.pick(rows.next().unwrap());
            }
        }
        stats.decode = t1.elapsed();
        stats.decode_tokens = pos - np;
        (stats, look)
    }
}

/// A draft model for [`Session::generate_draft`], with the tokens its KV
/// cache holds (`fed[i]` at position i).
pub struct Drafter {
    pub model: Transformer,
    fed: Vec<usize>,
}

impl Drafter {
    /// The draft model of a loaded session (its tokenizer is not needed:
    /// draft and target share the vocabulary). It runs on the target's
    /// threads, borrowed for each proposal, so it should be opened without
    /// cores of its own: two pools spinning on the same cores would fight.
    pub fn new(session: Session) -> Drafter {
        Drafter::on(session.model)
    }

    /// A drafter around a model already built (on shared weights).
    pub fn on(model: Transformer) -> Drafter {
        Drafter { model, fed: Vec::new() }
    }

    /// Up to `k` greedy tokens to follow `hist`. Cache entries past the
    /// longest prefix `fed` shares with `hist` are stale (rejected drafts)
    /// and get overwritten: the missing part of `hist` is fed first (the
    /// whole prompt, the first time, in one batched pass).
    fn propose(&mut self, target: &mut Transformer, hist: &[usize], k: usize) -> Vec<usize> {
        if k == 0 {
            return Vec::new();
        }
        let keep = self.fed.iter().zip(hist).take_while(|(a, b)| a == b).count().min(hist.len() - 1);
        // A hybrid draft model's conv state goes back with the cache (a
        // no-op for all-attention models).
        if keep > 0 && keep < self.fed.len() {
            self.model.restore_conv(keep - 1);
        }
        self.fed.truncate(keep);
        target.swap_pool(&mut self.model);
        let mut logits = self.model.forward_batch(&hist[keep..], keep).to_vec();
        self.fed.extend_from_slice(&hist[keep..]);
        let mut draft = vec![argmax(&logits)];
        while draft.len() < k {
            let d = *draft.last().unwrap();
            logits.copy_from_slice(self.model.forward(d, self.fed.len()));
            self.fed.push(d);
            draft.push(argmax(&logits));
        }
        target.swap_pool(&mut self.model);
        draft
    }
}

/// The parts of `embeds` (`(first position, rows [n, dim])`) that fall in
/// positions `a .. b`, for one batch of a longer prompt.
#[cfg(any(feature = "vulkan", feature = "hexagon"))]
pub(crate) fn embeds_within<'a>(embeds: &[(usize, &'a [f32])], a: usize, b: usize, dim: usize) -> Vec<(usize, &'a [f32])> {
    embeds
        .iter()
        .filter_map(|&(first, e)| {
            let (lo, hi) = (first.max(a), (first + e.len() / dim).min(b));
            (lo < hi).then(|| (lo, &e[(lo - first) * dim..(hi - first) * dim]))
        })
        .collect()
}

/// A model decoding on the GPU (`--features vulkan`, a Q4_0 or Q4_K_M
/// GGUF; see `model::gpu`), the prompt batched on the GPU or on a CPU
/// copy of the model; sampling runs on the CPU.
#[cfg(feature = "vulkan")]
pub struct GpuSession {
    // Declared before `gpu` (as `vision`): its buffers must be freed while
    // the device lives.
    pub model: crate::model::gpu::GpuNet,
    /// LFM3-VL's vision encoder on this GPU (before `gpu`, as `model`), made at the first image
    /// ([`GpuSession::encode_image`]); `Err` once it could not be (the
    /// images then go through the CPU's encoder).
    pub(crate) vision: Option<Result<crate::model::vision_lfm3::gpu::VisionGpu, String>>,
    /// LFM3-Audio's audio encoder on this GPU, likewise
    /// ([`GpuSession::encode_audio`]).
    pub(crate) audio: Option<Result<crate::model::lfm3_audio::gpu::AudioGpu, String>>,
    /// LFM3-Audio's depth decoder on this GPU, likewise ([`GpuSession::depth_gpu`]).
    pub(crate) depth: Option<Result<crate::model::lfm3_audio::gpu::DepthGpu, String>>,
    pub gpu: crate::kernels::vulkan::Gpu,
    pub text: Arc<Text>,
    /// With [`GpuSession::open_hybrid`]: the CPU model that runs the
    /// prompt (batched), whose KV cache is then copied to the GPU.
    pub cpu: Option<Transformer>,
    /// With [`GpuSession::open_prompt_gpu`]: the CPU model that decodes,
    /// after the GPU prompt's KV cache (and LFM3's conv states) are copied
    /// into it.
    pub decode: Option<Transformer>,
    /// The cores [`GpuSession::decode`]'s pool runs on (for the summary).
    pub decode_cores: Vec<usize>,
    /// As [`Session::lookup_fixed`].
    pub lookup_fixed: bool,
}

// SAFETY: a GpuSession owns every Vulkan object it uses (the device, its
// queue and command pool, the buffers and their CPU mappings) and shares none
// with another value, so moving it to another thread moves all of them.
// Vulkan asks only that one object is not used from two threads at once,
// which `&mut self` on every call that records or submits work ensures. It
// is not `Sync`.
#[cfg(feature = "vulkan")]
unsafe impl Send for GpuSession {}

#[cfg(feature = "vulkan")]
impl GpuSession {
    pub fn open(path: &Path, max_seq: usize) -> io::Result<GpuSession> {
        GpuSession::open_with(path, max_seq, crate::model::gpu::Options::default())
    }

    pub(crate) fn open_with(path: &Path, max_seq: usize, opt: crate::model::gpu::Options) -> io::Result<GpuSession> {
        // The Adreno driver's shader compiler (vkCreateComputePipelines,
        // all of them made here) overflowed an Android app thread's 1 MB
        // stack on LFM3's pipelines (DuplexTest, 2026-12-06): open on a
        // thread of our own with room to spare (reserved, not committed).
        std::thread::scope(|s| {
            let open = std::thread::Builder::new().name("aether-gpu-open".into()).stack_size(32 << 20);
            match open.spawn_scoped(s, || GpuSession::open_on_this_thread(path, max_seq, opt))?.join() {
                Ok(r) => r,
                Err(panic) => std::panic::resume_unwind(panic),
            }
        })
    }

    fn open_on_this_thread(path: &Path, max_seq: usize, opt: crate::model::gpu::Options) -> io::Result<GpuSession> {
        let (config, weights, g) = gguf::load(path, max_seq)?;
        let text = Text::from_gguf(&g)?;
        config.device_path().map_err(|e| io::Error::new(io::ErrorKind::Unsupported, e))?;
        // No usable Vulkan device: this phone cannot, rather than a fault.
        let gpu = crate::kernels::vulkan::Gpu::new().map_err(|e| io::Error::new(io::ErrorKind::Unsupported, e))?;
        // Its refusals (a layer kind, a format, a head size) are what this
        // backend has no path for: the CPU may run the model.
        let model = crate::model::gpu::GpuNet::with(&gpu, config, weights, opt).map_err(|e| io::Error::new(io::ErrorKind::Unsupported, e))?;
        Ok(GpuSession {
            model,
            gpu,
            text: Arc::new(text),
            cpu: None,
            decode: None,
            decode_cores: Vec::new(),
            lookup_fixed: false,
            vision: None,
            audio: None,
            depth: None,
        })
    }

    /// [`GpuSession::open`] plus a CPU copy of the model on `cores` for the
    /// prompt, whose KV cache is then copied over (~24 KB per token for
    /// Qwen2.5-0.5B). On the phone the CPU's batched prompt pass is as fast
    /// as the GPU's f16 one for chat-length prompts (64 tokens: 777 against
    /// 691 tok/s for Qwen2.5-0.5B Q4_0; at 128, 669 against 813;
    /// results/backends). Costs a second copy of the weights in memory.
    /// The GPU's prompt pass never runs, so its f16 copy of the matrices
    /// is not built (`f32_gemm`): ~280 MB and ~2.5 s of loading less for
    /// Qwen2.5-0.5B Q4_0 on the phone.
    pub fn open_hybrid(path: &Path, max_seq: usize, cores: &[usize]) -> io::Result<GpuSession> {
        Self::open_hybrid_or_gpu(path, max_seq, cores, false)
    }

    /// [`GpuSession::open_hybrid`] where the model allows it, else (Gemma 4:
    /// its GPU path has no CPU prefill yet) [`GpuSession::open`], the prompt
    /// on the GPU. For callers that prefer the CPU's prompt but take the
    /// GPU's (the C ABI, the app); `cpu` tells which they got.
    pub fn open_prefer_hybrid(path: &Path, max_seq: usize, cores: &[usize]) -> io::Result<GpuSession> {
        Self::open_hybrid_or_gpu(path, max_seq, cores, true)
    }

    fn open_hybrid_or_gpu(path: &Path, max_seq: usize, cores: &[usize], fall_back: bool) -> io::Result<GpuSession> {
        let (config, weights, _) = gguf::load(path, max_seq)?;
        if !config.uniform() {
            if fall_back {
                drop(weights);
                return GpuSession::open(path, max_seq);
            }
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "the per-layer GPU path (Gemma 4, LFM3) runs its prompt on the GPU; a CPU prefill (cores) is not supported yet",
            ));
        }
        let mut s = GpuSession::open_with(path, max_seq, crate::model::gpu::Options { f32_gemm: true, ..Default::default() })?;
        let mut cpu = Transformer::new(config, weights);
        cpu.set_pool(ThreadPool::new(cores)?);
        s.cpu = Some(cpu);
        Ok(s)
    }

    /// [`GpuSession::open`] for the GPU prompt and the CPU decode: the
    /// prompt runs batched on the GPU, then its KV cache (and LFM3's conv
    /// states) is copied into a CPU copy of the model on `cores`, which
    /// decodes. The GPU's mapped weight pages are released after the upload
    /// ([`crate::model::gpu::GemmaGpu::release_uploaded`]) because only the
    /// CPU needs them from then on.
    ///
    /// Refused for the uniform GPU path (Qwen, SmolLM2, Llama): the CPU's
    /// prompt is slower there and its GPU decode is the reason to use the
    /// GPU at all. Costs a second copy of the weights in memory.
    pub fn open_prompt_gpu(path: &Path, max_seq: usize, cores: &[usize]) -> io::Result<GpuSession> {
        let (config, weights, g) = gguf::load(path, max_seq)?;
        if config.uniform() {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "the GPU-prompt/CPU-decode backend is for the per-layer GPU path (Gemma 4, LFM3); a uniform model (Qwen, SmolLM2, Llama) decodes faster on the GPU, so use Backend::Gpu",
            ));
        }
        let text = Text::from_gguf(&g)?;
        config.device_path().map_err(|e| io::Error::new(io::ErrorKind::Unsupported, e))?;
        // No usable Vulkan device: this phone cannot, rather than a fault.
        let gpu = crate::kernels::vulkan::Gpu::new().map_err(|e| io::Error::new(io::ErrorKind::Unsupported, e))?;
        // Its refusals (a layer kind, a format, a head size) are what this
        // backend has no path for: the CPU may run the model.
        let model = crate::model::gpu::GpuNet::with(&gpu, config, weights, crate::model::gpu::Options::default())
            .map_err(|e| io::Error::new(io::ErrorKind::Unsupported, e))?;
        // The CPU copy wants the memory; after the upload the GPU reads only
        // its own buffers (and the embedding/table rows the CPU shares).
        model.release_uploaded();
        let (config, weights, _) = gguf::load(path, max_seq)?;
        let mut cpu = Transformer::new(config, weights);
        cpu.set_pool(ThreadPool::new(cores)?);
        Ok(GpuSession {
            model,
            gpu,
            text: Arc::new(text),
            cpu: None,
            decode: Some(cpu),
            decode_cores: cores.to_vec(),
            lookup_fixed: false,
            vision: None,
            audio: None,
            depth: None,
        })
    }

    /// Runs `tokens` from position `start` (the KV cache holds 0..start)
    /// and returns the last token's logits: from 0 on the CPU model if
    /// there is one (batched, then its KV cache is copied to the GPU),
    /// otherwise batched on the GPU. The CPU model's cache holds only its
    /// own prompts, so with a CPU model a pass from `start` > 0 takes the
    /// GPU's decode step per token (the GPU's batched pass is not built
    /// then); [`GpuSession::hybrid`] tells callers to restart at 0 for
    /// long ones.
    pub fn prefill(&mut self, tokens: &[usize], start: usize) -> Result<Vec<f32>, String> {
        self.prefill_with(tokens, start, &[])
    }

    /// [`GpuSession::prefill`] where the tokens in `embeds` take the given
    /// rows (`(first position, rows [n, dim])`, positions within `start ..
    /// start + tokens.len()`): an image's or a clip's encoder rows, on
    /// whichever engine runs this prompt.
    pub fn prefill_with(&mut self, tokens: &[usize], start: usize, embeds: &[(usize, &[f32])]) -> Result<Vec<f32>, String> {
        let dim = self.model.config().dim;
        if let Some(cpu) = &mut self.decode {
            if start == 0 {
                let logits = self.gpu_batches(tokens, 0, embeds, dim)?;
                self.model.download_cache(self.decode.as_mut().unwrap(), tokens.len())?;
                return Ok(logits);
            }
            // The CPU's cache is the live one from the handover on; later
            // turns prompt on it (P6a: no upload back to the GPU).
            return Ok(cpu.forward_batch_with(tokens, start, embeds).to_vec());
        }
        if let Some(cpu) = &mut self.cpu {
            if start == 0 {
                let logits = cpu.forward_batch_with(tokens, 0, embeds).to_vec();
                let (k, v) = cpu.kv_cache();
                self.model.load_kv(k, v, cpu.config.seq_len, tokens.len())?;
                return Ok(logits);
            }
            if !embeds.is_empty() {
                return self.gpu_batches(tokens, start, embeds, dim);
            }
            let mut logits = Vec::new();
            for (i, &t) in tokens.iter().enumerate() {
                logits = self.model.forward(&self.gpu, t, start + i)?.to_vec();
            }
            return Ok(logits);
        }
        self.gpu_batches(tokens, start, embeds, dim)
    }

    /// The LM rows of image `p` from `v`'s encoder on this GPU (LFM3-VL; the
    /// patch embedding on `pool`), or `None` where the GPU cannot run it
    /// (another encoder, no int8 dot products), for the CPU's encoder.
    pub(crate) fn encode_image(
        &mut self,
        v: &crate::model::vision::Vision,
        p: &crate::image::Patches,
        pool: Option<&ThreadPool>,
    ) -> Option<Result<Vec<f32>, String>> {
        if self.vision.is_none() {
            let t = std::time::Instant::now();
            self.vision = Some(crate::model::vision_lfm3::gpu::VisionGpu::new(&self.gpu, v));
            if std::env::var_os("AETHER_GPU_PROFILE").is_some() {
                eprintln!("vision encoder made on the GPU in {:.0} ms", t.elapsed().as_secs_f64() * 1e3);
            }
        }
        match self.vision.as_mut() {
            Some(Ok(vg)) => Some(vg.encode(&self.gpu, v, p, pool)),
            _ => None,
        }
    }

    /// The LM rows of one clip's features from `enc` on this GPU (the
    /// downsampler on `pool`), or `None` where the GPU cannot run it, for
    /// the CPU's encoder.
    pub(crate) fn encode_audio(
        &mut self,
        enc: &crate::model::lfm3_audio::AudioEncoder,
        features: &[f32],
        pool: Option<&ThreadPool>,
    ) -> Option<Result<Vec<f32>, String>> {
        if self.audio.is_none() {
            self.audio = Some(crate::model::lfm3_audio::gpu::AudioGpu::new(&self.gpu, enc));
        }
        match self.audio.as_mut() {
            Some(Ok(ag)) => Some(ag.encode(&self.gpu, enc, features, pool)),
            _ => None,
        }
    }

    /// LFM3-Audio's depth decoder `dd` on this GPU with `AETHER_DEPTH_GPU=1`, made at the first speech frame;
    /// `None` otherwise or where the GPU cannot run it, for the CPU's. Off by default: on the phone it took 18–20 ms
    /// a frame against the CPU's 7 even with the transposed Q8_0 kernel (plans/lfm3-duplex.md, 4l S3).
    pub(crate) fn depth_gpu(
        &mut self,
        dd: &crate::model::lfm3_audio::DepthDecoder,
    ) -> Option<(&crate::kernels::vulkan::Gpu, &mut crate::model::lfm3_audio::gpu::DepthGpu)> {
        if self.depth.is_none() {
            self.depth = Some(if !std::env::var("AETHER_DEPTH_GPU").is_ok_and(|v| v == "1") {
                Err("the depth decoder on the GPU is off (AETHER_DEPTH_GPU=1 turns it on)".into())
            } else {
                crate::model::lfm3_audio::gpu::DepthGpu::new(&self.gpu, dd)
            });
        }
        match self.depth.as_mut() {
            Some(Ok(d)) => Some((&self.gpu, d)),
            _ => None,
        }
    }

    /// `tokens` at `start ..` through the GPU's batched pass, a batch at a
    /// time, each batch with its part of `embeds`.
    fn gpu_batches(&mut self, tokens: &[usize], start: usize, embeds: &[(usize, &[f32])], dim: usize) -> Result<Vec<f32>, String> {
        let b = self.model.batch();
        let mut logits = Vec::new();
        for (i, part) in tokens.chunks(b).enumerate() {
            let at = start + i * b;
            let mine = embeds_within(embeds, at, at + part.len(), dim);
            logits = self.model.forward_batch_with(&self.gpu, part, at, &mine)?.to_vec();
        }
        Ok(logits)
    }

    /// As [`Session::generate`] without echoing the prompt. The prompt runs
    /// on the CPU model if there is one (batched, then its KV cache is
    /// copied to the GPU), otherwise batched on the GPU
    /// ([`crate::model::gpu::GpuModel::forward_batch`]).
    /// (The API's own loop, `api::Session::plain`, runs on [`GpuSession::prefill`]
    /// and the decode step; this one stays as the tests' plain reference.)
    #[cfg(test)]
    pub fn generate(&mut self, prompt: &str, sampler: &mut Sampler, steps: usize, mut emit: impl FnMut(&[u8]) -> bool) -> Result<Stats, String> {
        let steps = steps.min(self.model.config().seq_len);
        let tokens = self.text.encode(prompt);
        let np = tokens.len().min(steps);
        let mut stats = Stats { prefill_tokens: np, ..Stats::default() };
        let t0 = Instant::now();
        let mut logits = self.prefill(&tokens[..np], 0)?;
        stats.prefill = t0.elapsed();
        let (t1, mut pos, mut token) = (Instant::now(), np, tokens[np - 1]);
        // Greedy decoding takes the GPU's argmax instead of reading the
        // logits (~1.1 ms per token on the phone for Qwen2.5's 151,936).
        let mut gpu_next = None;
        while np == tokens.len() {
            let next = gpu_next.unwrap_or_else(|| sampler.pick(&mut logits));
            if self.text.is_stop(next) || !emit(&self.text.piece(token, next)) || pos >= steps {
                break;
            }
            token = next;
            if let Some(cpu) = &mut self.decode {
                logits.copy_from_slice(cpu.forward(token, pos));
            } else {
                let l = self.model.forward(&self.gpu, token, pos)?;
                if sampler.temperature == 0.0 {
                    gpu_next = Some(self.model.greedy());
                } else {
                    logits.copy_from_slice(l);
                }
            }
            pos += 1;
        }
        stats.decode = t1.elapsed();
        stats.decode_tokens = pos - np;
        Ok(stats)
    }

    /// The tokens a prompt from `start` is run in at a time (at least
    /// `want`, a whole number of the device's batches), or `None` for all
    /// at once: a first prompt that is handed to another device (the CPU's
    /// for a GPU decode, the GPU's for a CPU decode) runs whole, as later
    /// chunks would go elsewhere.
    pub(crate) fn prompt_chunk(&self, start: usize, want: usize) -> Option<usize> {
        if self.cpu.is_some() || self.decode.is_some() {
            return (start > 0).then_some(want);
        }
        let b = self.model.batch().max(1);
        Some(want.div_ceil(b) * b)
    }

    /// Whether prompts run on a CPU copy of the model.
    pub fn hybrid(&self) -> bool {
        self.cpu.is_some()
    }

    /// Whether the prompt runs on the GPU and decode on a CPU copy of the
    /// model ([`GpuSession::open_prompt_gpu`]).
    pub fn decode_on_cpu(&self) -> bool {
        self.decode.is_some()
    }

    /// Prompt lookup decoding as [`Session::generate_lookup`]: up to `k`
    /// draft tokens (at most [`crate::model::gpu::GpuModel::few`] − 1)
    /// copied from the last earlier match of the last `ngram` tokens,
    /// checked in one pass of the decode shader for several tokens
    /// ([`crate::model::gpu::GpuModel::forward_few`]; x in 8 bits where the
    /// GPU has int8 dot products). Greedy text is plain GPU decoding's up
    /// to near ties; sampled text keeps the sampler's distribution.
    pub fn generate_lookup(
        &mut self,
        prompt: &str,
        sampler: &mut Sampler,
        steps: usize,
        k: usize,
        ngram: usize,
        on_prompt: &mut dyn FnMut(usize, usize) -> bool,
        mut emit: impl FnMut(&[u8]) -> bool,
    ) -> Result<(Stats, Lookup), String> {
        let steps = steps.min(self.model.config().seq_len);
        let k = k.min(self.model.few().saturating_sub(1));
        let mut hist = self.text.encode(prompt);
        let (mut stats, mut look) = (Stats::default(), Lookup::default());
        let mut len = DraftLen::new(k);
        let np = hist.len().min(steps);
        let t0 = Instant::now();
        let chunk = self.prompt_chunk(0, crate::api::PROMPT_CHUNK);
        let (done, logits) = prompt_reported(&hist[..np], chunk, on_prompt, |part, at| self.prefill(part, at))?;
        stats.prefill = t0.elapsed();
        stats.prefill_tokens = done;
        let Some(mut logits) = logits else { return Ok((stats, look)) };
        let mut next = sampler.pick(&mut logits);
        let t1 = Instant::now();
        let vocab = self.model.config().vocab_size;
        // `pos`: positions in the cache; `next` is certain but not yet in it.
        let mut pos = np;
        if np == hist.len() {
            'tokens: loop {
                if self.text.is_stop(next) || !emit(&self.text.piece(hist[pos - 1], next)) || pos >= steps {
                    break;
                }
                hist.push(next);
                let allow = if self.lookup_fixed { k } else { len.allow() };
                let draft = lookup_draft(&hist, ngram, allow.min(steps - pos - 1)).to_vec();
                if draft.is_empty() {
                    next = sampler.pick(&mut self.model.forward(&self.gpu, next, pos)?.to_vec());
                    pos += 1;
                    continue;
                }
                let input: Vec<usize> = std::iter::once(next).chain(draft.iter().copied()).collect();
                let mut rows = self.model.forward_few(&self.gpu, &input, pos)?.to_vec();
                look.passes += 1;
                look.drafted += draft.len();
                pos += 1;
                // Row r follows input[r]; draft[r] = input[r + 1].
                let mut rows = rows.chunks_exact_mut(vocab);
                for (i, &d) in draft.iter().enumerate() {
                    let (t, accepted) = sampler.pick_draft(rows.next().unwrap(), d);
                    if !accepted {
                        len.update(draft.len(), i);
                        next = t;
                        continue 'tokens;
                    }
                    if self.text.is_stop(d) || !emit(&self.text.piece(hist[pos - 1], d)) {
                        break 'tokens;
                    }
                    look.accepted += 1;
                    hist.push(d);
                    pos += 1;
                }
                // Every draft accepted: the last row gives the next token.
                len.update(draft.len(), draft.len());
                next = sampler.pick(rows.next().unwrap());
            }
        }
        stats.decode = t1.elapsed();
        stats.decode_tokens = pos - np;
        Ok((stats, look))
    }
}

/// A model on the Hexagon DSP (`--features hexagon`, a `--pure` Q4_0 GGUF
/// or a Q4_K_M one; see `model::dsp`): the prompt by prefills of up to
/// [`DspSession::BATCH`] tokens (products on HMX, for every format the
/// loader places; else passes of 8 tokens on HVX), then one decode step
/// per token; sampling on the CPU.
#[cfg(feature = "hexagon")]
pub struct DspSession {
    // Declared before `dsp`: its shared buffers must be freed while the
    // DSP session lives.
    pub model: crate::model::dsp::DspModel,
    /// LFM3-VL's vision encoder with its products on HMX (before `dsp`,
    /// as `model`), made at the first image; `Err` once it could not be
    /// (the CPU's encoder then).
    pub(crate) vision: Option<Result<crate::model::vision_lfm3::dsp::VisionDsp, String>>,
    pub dsp: crate::kernels::hexagon::Dsp,
    pub text: Arc<Text>,
    /// As [`Session::lookup_fixed`].
    pub lookup_fixed: bool,
    /// With [`DspSession::open_draft`]: the LFM3 DFlash2 drafter on the DSP.
    pub drafter: Option<crate::model::dsp::DspDrafter>,
    /// With [`DspSession::open_prompt_dsp`]: the CPU model that decodes,
    /// after the DSP prompt's KV cache (and LFM3's conv states) are copied
    /// into it.
    pub decode: Option<Transformer>,
    /// The cores [`DspSession::decode`]'s pool runs on (for the summary).
    pub decode_cores: Vec<usize>,
}

// SAFETY: a DspSession owns its FastRPC handle and its shared buffers (ION /
// rpcmem memory mapped into the whole process), and shares none with another
// value; FastRPC handles may be invoked from any thread of the process.
// Moving the session moves all of them; `&mut self` on every call keeps one
// thread at a time. It is not `Sync`. (Not yet run on the phone across
// threads.)
#[cfg(feature = "hexagon")]
unsafe impl Send for DspSession {}

#[cfg(feature = "hexagon")]
impl DspSession {
    /// Prompt tokens per prefill call (what Qwen2.5-0.5B's activations
    /// leave room for in VTCM is ~320).
    pub const BATCH: usize = 128;

    /// `dir`: a writable directory the DSP library is put in and loaded
    /// from (see [`crate::kernels::hexagon::Dsp::open`]); `threads`: DSP
    /// threads (6 is the fastest measured).
    pub fn open(path: &Path, max_seq: usize, dir: &Path, threads: u32) -> io::Result<DspSession> {
        Self::open_impl(path, max_seq, dir, threads, None)
    }

    /// [`DspSession::open`] with an LFM3 DFlash2 drafter (`draft`, a
    /// `dflash`-architecture GGUF; plans/lfm3-dflash2.md S7): the target is
    /// made for drafting (tapped layers, every check row's logits and conv
    /// rollback), and the drafter runs beside it on the DSP.
    pub fn open_draft(path: &Path, max_seq: usize, dir: &Path, threads: u32, draft: &Path) -> io::Result<DspSession> {
        Self::open_impl(path, max_seq, dir, threads, Some(draft))
    }

    fn open_impl(path: &Path, max_seq: usize, dir: &Path, threads: u32, draft: Option<&Path>) -> io::Result<DspSession> {
        let t = std::time::Instant::now();
        let prof = std::env::var_os("AETHER_DSP_PROFILE").is_some();
        let (config, weights, g) = gguf::load(path, max_seq)?;
        let text = Text::from_gguf(&g)?;
        if prof {
            eprintln!("dsp load: gguf and tokenizer {:.0} ms", t.elapsed().as_secs_f64() * 1e3);
        }
        let t = std::time::Instant::now();
        config.device_path().map_err(|e| io::Error::new(io::ErrorKind::Unsupported, e))?;
        // FastRPC missing or the unsigned module refused (a locked phone):
        // this phone cannot, rather than a fault.
        let dsp = crate::kernels::hexagon::Dsp::open(dir).map_err(|e| io::Error::new(io::ErrorKind::Unsupported, e))?;
        if prof {
            eprintln!("dsp load: Dsp::open {:.0} ms", t.elapsed().as_secs_f64() * 1e3);
        }
        // The per-layer path caps by what HMX fits (LFM3: 192, Gemma: 128).
        let batch = if config.uniform() { Self::BATCH } else { 192 }.min(config.seq_len);
        // Its refusals (a layer kind, a format, a head size) are what this
        // backend has no path for: the CPU may run the model.
        let (model, drafter) = match draft {
            None => {
                let model =
                    crate::model::dsp::DspModel::new(&dsp, config, weights, threads, batch, false).map_err(|e| io::Error::new(io::ErrorKind::Unsupported, e))?;
                (model, None)
            }
            Some(draft) => {
                use std::io::ErrorKind;
                let dflash = crate::model::dflash::Dflash::load(draft, &config)?;
                if !config.has_conv() {
                    return Err(io::Error::new(ErrorKind::Unsupported, "a DFlash2 drafter runs with LFM3 (a model with short-conv layers) only"));
                }
                let model = crate::model::dsp::DspModel::for_drafting(&dsp, config, weights, threads, batch, &dflash.config.target_layers)
                    .map_err(|e| io::Error::new(ErrorKind::Unsupported, e))?;
                // The Q4_0 copy of the target's first 64k output rows: 10.7 ms
                // a draft instead of 18.7 with the target's own Q6_K layer.
                let head = crate::model::dsp::Head::Q4_0(65536.min(model.config.vocab_size));
                let drafter = crate::model::dsp::DspDrafter::new(&dsp, dflash, &model, threads, head)
                    .map_err(|e| io::Error::new(ErrorKind::Unsupported, e))?;
                (model, Some(drafter))
            }
        };
        Ok(DspSession { model, drafter, vision: None, dsp, text: Arc::new(text), lookup_fixed: false, decode: None, decode_cores: Vec::new() })
    }

    /// [`DspSession::open`] for the DSP prompt and the CPU decode: the
    /// prompt runs on HMX, then its KV cache (and LFM3's conv states) is
    /// copied into a CPU copy of the model on `cores`, which decodes. For
    /// Gemma's DSP path (LFM3, Gemma 4), whose prompt is the DSP's
    /// strength and whose decode step is slower than the CPU's (LFM3: about
    /// 26 tok/s against 45–48 on the phone). Costs a second copy of the
    /// weights in memory (the CPU's, beside the DSP's repacked one).
    pub fn open_prompt_dsp(path: &Path, max_seq: usize, dir: &Path, threads: u32, cores: &[usize]) -> io::Result<DspSession> {
        let (config, _, _) = gguf::load(path, max_seq)?;
        if config.uniform() {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "the DSP-prompt/CPU-decode backend is for Gemma's DSP path (LFM3, Gemma 4); for a uniform model (Qwen, SmolLM2, Llama) use the CPU or the DSP",
            ));
        }
        let mut s = DspSession::open(path, max_seq, dir, threads)?;
        let (config, weights, _) = gguf::load(path, max_seq)?;
        let mut cpu = Transformer::new(config, weights);
        cpu.set_pool(ThreadPool::new(cores)?);
        s.decode = Some(cpu);
        s.decode_cores = cores.to_vec();
        Ok(s)
    }

    /// Whether the prompt runs on the DSP and decode on a CPU copy of the
    /// model ([`DspSession::open_prompt_dsp`]).
    pub fn decode_on_cpu(&self) -> bool {
        self.decode.is_some()
    }

    /// As [`Session::generate`] without echoing the prompt.
    /// (The API's own loop, `api::Session::plain`, runs on [`DspSession::prefill`]
    /// and the decode step; this one stays as the tests' plain reference.)
    #[cfg(test)]
    pub fn generate(&mut self, prompt: &str, sampler: &mut Sampler, steps: usize, mut emit: impl FnMut(&[u8]) -> bool) -> Result<Stats, String> {
        let steps = steps.min(self.model.config.seq_len);
        let tokens = self.text.encode(prompt);
        let np = tokens.len().min(steps);
        let mut stats = Stats { prefill_tokens: np, ..Stats::default() };
        let t0 = Instant::now();
        let mut logits = self.prefill(&tokens[..np], 0)?;
        stats.prefill = t0.elapsed();
        let (t1, mut pos, mut token) = (Instant::now(), np, tokens[np - 1]);
        // Greedy decoding takes the DSP's argmax instead of reading the logits.
        let mut dsp_next = (sampler.temperature == 0.0).then(|| self.model.greedy());
        while np == tokens.len() {
            let next = dsp_next.unwrap_or_else(|| sampler.pick(&mut logits));
            if self.text.is_stop(next) || !emit(&self.text.piece(token, next)) || pos >= steps {
                break;
            }
            token = next;
            let l = self.model.forward(&self.dsp, token, pos)?;
            if sampler.temperature == 0.0 {
                dsp_next = Some(self.model.greedy());
            } else {
                logits.copy_from_slice(l);
            }
            pos += 1;
        }
        stats.decode = t1.elapsed();
        stats.decode_tokens = pos - np;
        Ok(stats)
    }

    /// As the GPU session's `prompt_chunk`: a first prompt handed to the
    /// CPU's decode runs whole.
    pub(crate) fn prompt_chunk(&self, start: usize, want: usize) -> Option<usize> {
        if self.decode.is_some() {
            return (start > 0).then_some(want);
        }
        let b = self.model.batch.max(1);
        Some(want.div_ceil(b) * b)
    }

    /// Runs `tokens` from position `start` (the KV cache holds 0..start) in
    /// prefills of up to [`DspSession::BATCH`] tokens, or, when a matrix has
    /// no HMX dequantizer, in few-token passes of 8; returns the last
    /// token's logits.
    pub fn prefill(&mut self, tokens: &[usize], start: usize) -> Result<Vec<f32>, String> {
        self.prefill_with(tokens, start, &[])
    }

    /// [`DspSession::prefill`] where the tokens in `embeds` take the given
    /// rows (`(first position, rows [n, dim])`), as the GPU session's
    /// `prefill_with`.
    pub fn prefill_with(&mut self, tokens: &[usize], start: usize, embeds: &[(usize, &[f32])]) -> Result<Vec<f32>, String> {
        if self.decode.is_some() {
            if start == 0 {
                let logits = self.dsp_passes(tokens, 0, embeds)?;
                self.model.download_cache(&self.dsp, self.decode.as_mut().unwrap(), tokens.len())?;
                return Ok(logits);
            }
            // The CPU's cache is the live one from the hand-off on; later
            // turns prompt on it (no upload back to the DSP).
            return Ok(self.decode.as_mut().unwrap().forward_batch_with(tokens, start, embeds).to_vec());
        }
        self.dsp_passes(tokens, start, embeds)
    }

    /// `tokens` at `start ..` through the DSP's passes.
    fn dsp_passes(&mut self, tokens: &[usize], start: usize, embeds: &[(usize, &[f32])]) -> Result<Vec<f32>, String> {
        let (b, vocab, dim) = (self.model.batch, self.model.config.vocab_size, self.model.config.dim);
        let mut logits = Vec::new();
        if !self.model.hmx_prefill {
            let f = crate::kernels::hexagon::MAX_FEW;
            for (i, part) in tokens.chunks(f).enumerate() {
                let at = start + i * f;
                let rows = self.model.few_with(&self.dsp, part, at, &embeds_within(embeds, at, at + part.len(), dim))?;
                logits = rows[rows.len() - vocab..].to_vec();
            }
            return Ok(logits);
        }
        for (i, part) in tokens.chunks(b).enumerate() {
            let at = start + i * b;
            logits = self.model.prefill_last_with(&self.dsp, part, at, &embeds_within(embeds, at, at + part.len(), dim))?.to_vec();
        }
        Ok(logits)
    }

    /// Prompt lookup decoding as [`Session::generate_lookup`]: up to `k`
    /// draft tokens (at most [`crate::kernels::hexagon::MAX_FEW`] − 1)
    /// checked in one few-token pass ([`crate::model::dsp::DspModel::few`]),
    /// whose products are those of the decode step. Greedy text is the
    /// DSP's greedy text up to near-ties (the products add in another
    /// order); sampled text keeps the sampler's distribution.
    pub fn generate_lookup(
        &mut self,
        prompt: &str,
        sampler: &mut Sampler,
        steps: usize,
        k: usize,
        ngram: usize,
        on_prompt: &mut dyn FnMut(usize, usize) -> bool,
        mut emit: impl FnMut(&[u8]) -> bool,
    ) -> Result<(Stats, Lookup), String> {
        let steps = steps.min(self.model.config.seq_len);
        // LFM3's conv state cannot roll back a rejected draft.
        let k = if self.model.config.has_conv() { 0 } else { k.min(crate::kernels::hexagon::MAX_FEW - 1) };
        let mut hist = self.text.encode(prompt);
        let (mut stats, mut look) = (Stats::default(), Lookup::default());
        let mut len = DraftLen::new(k);
        let np = hist.len().min(steps);
        let t0 = Instant::now();
        let chunk = self.prompt_chunk(0, crate::api::PROMPT_CHUNK);
        let (done, logits) = prompt_reported(&hist[..np], chunk, on_prompt, |part, at| self.prefill(part, at))?;
        stats.prefill = t0.elapsed();
        stats.prefill_tokens = done;
        let Some(mut logits) = logits else { return Ok((stats, look)) };
        let mut next = sampler.pick(&mut logits);
        let t1 = Instant::now();
        let vocab = self.model.config.vocab_size;
        // `pos`: positions in the cache; `next` is certain but not yet in it.
        let mut pos = np;
        if np == hist.len() {
            'tokens: loop {
                if self.text.is_stop(next) || !emit(&self.text.piece(hist[pos - 1], next)) || pos >= steps {
                    break;
                }
                hist.push(next);
                let allow = if self.lookup_fixed { k } else { len.allow() };
                let draft = lookup_draft(&hist, ngram, allow.min(steps - pos - 1)).to_vec();
                if draft.is_empty() {
                    next = sampler.pick(&mut self.model.forward(&self.dsp, next, pos)?.to_vec());
                    pos += 1;
                    continue;
                }
                let input: Vec<usize> = std::iter::once(next).chain(draft.iter().copied()).collect();
                let mut rows = self.model.few(&self.dsp, &input, pos)?.to_vec();
                look.passes += 1;
                look.drafted += draft.len();
                pos += 1;
                // Row r follows input[r]; draft[r] = input[r + 1].
                let mut rows = rows.chunks_exact_mut(vocab);
                for (i, &d) in draft.iter().enumerate() {
                    let (t, accepted) = sampler.pick_draft(rows.next().unwrap(), d);
                    if !accepted {
                        len.update(draft.len(), i);
                        next = t;
                        continue 'tokens;
                    }
                    if self.text.is_stop(d) || !emit(&self.text.piece(hist[pos - 1], d)) {
                        break 'tokens;
                    }
                    look.accepted += 1;
                    hist.push(d);
                    pos += 1;
                }
                // Every draft accepted: the last row gives the next token.
                len.update(draft.len(), draft.len());
                next = sampler.pick(rows.next().unwrap());
            }
        }
        stats.decode = t1.elapsed();
        stats.decode_tokens = pos - np;
        Ok((stats, look))
    }

    /// LFM3 with a DFlash2 drafter on the DSP (plans/lfm3-dflash2.md S7):
    /// after the prompt, the drafter proposes a block of up to `k` tokens
    /// (the drafter's block - 1) and the target checks the anchor and the
    /// block in one DSP pass. Greedy checking reads the target's argmaxes;
    /// sampled checking reads each row's logits and accepts drafts with
    /// [`Sampler::pick_draft`], so its distribution is the target's plain
    /// one. The reply starts from position 0 on every call (the target's
    /// conv state is rolled back between passes, not kept across calls).
    pub fn generate_dflash(
        &mut self,
        prompt: &str,
        sampler: &mut Sampler,
        steps: usize,
        k: usize,
        on_prompt: &mut dyn FnMut(usize, usize) -> bool,
        mut emit: impl FnMut(&[u8]) -> bool,
    ) -> Result<(Stats, Lookup), String> {
        use crate::model::dsp::DspDrafter;
        let steps = steps.min(self.model.config.seq_len);
        let text = Arc::clone(&self.text);
        let fixed = self.lookup_fixed;
        let mut hist = text.encode(prompt);
        let (mut stats, mut look) = (Stats::default(), Lookup::default());
        let np = hist.len().min(steps);
        let t0 = Instant::now();
        // A pass pushes its tokens' features into the drafter's context, so
        // prompt chunks stay within the drafter's per-pass limit.
        let chunk = self
            .prompt_chunk(0, crate::api::PROMPT_CHUNK)
            .unwrap_or(np)
            .min(self.drafter.as_ref().map_or(1, |d| d.max_n()))
            .max(1);
        let DspSession { model, dsp, drafter, .. } = self;
        let drafter: &mut DspDrafter = drafter.as_mut().ok_or("this DSP session has no drafter")?;
        let k = k.min(drafter.drafter.config.block - 1);
        let mut len = DraftLen::new(k);
        if !on_prompt(0, np) {
            return Ok((stats, look));
        }
        drafter.truncate(0);
        model.clear_rollback();
        let mut logits = Vec::new();
        let mut at = 0;
        while at < np {
            let end = (at + chunk).min(np);
            logits = model.prefill_last(dsp, &hist[at..end], at).map_err(|e| e.to_string())?.to_vec();
            drafter.push(dsp, model, end - at).map_err(|e| e.to_string())?;
            at = end;
            if !on_prompt(at, np) {
                stats.prefill_tokens = at;
                stats.prefill = t0.elapsed();
                return Ok((stats, look));
            }
        }
        stats.prefill_tokens = at;
        stats.prefill = t0.elapsed();
        if np < hist.len() {
            return Ok((stats, look));
        }
        let vocab = model.config.vocab_size;
        let mut next = sampler.pick(&mut logits);
        let t1 = Instant::now();
        let mut pos = np;
        // Rows of the last target pass that are certain and not yet in the
        // drafter's context (after a check: the anchor and accepted drafts).
        let mut kept = 0usize;
        'tokens: loop {
            if text.is_stop(next) || !emit(&text.piece(hist[pos - 1], next)) || pos >= steps {
                break;
            }
            hist.push(next);
            let allow = if fixed { k } else { len.allow() }.min(steps.saturating_sub(pos + 1));
            let path = if allow == 0 && kept == 0 {
                Vec::new()
            } else {
                drafter.draft(dsp, model, kept, next, allow).map_err(|e| e.to_string())?
            };
            if path.is_empty() {
                let mut l = model.forward(dsp, next, pos).map_err(|e| e.to_string())?.to_vec();
                next = sampler.pick(&mut l);
                pos += 1;
                // The target's last pass ran this token; push it next time.
                kept = 1;
                continue;
            }
            let input: Vec<usize> = std::iter::once(next).chain(path.iter().copied()).collect();
            look.passes += 1;
            look.drafted += path.len();
            let check_start = pos;
            if sampler.temperature == 0.0 {
                let after: Vec<usize> = model
                    .check(dsp, &input, check_start)
                    .map_err(|e| e.to_string())?
                    .iter()
                    .map(|&t| t as usize)
                    .collect();
                pos += 1;
                let mut accepted = 0;
                let mut stopped = false;
                for (i, &d) in path.iter().enumerate() {
                    if after[i] != d {
                        break;
                    }
                    if text.is_stop(d) || !emit(&text.piece(hist[pos - 1], d)) {
                        stopped = true;
                        break;
                    }
                    look.accepted += 1;
                    hist.push(d);
                    pos += 1;
                    accepted += 1;
                }
                if stopped {
                    break 'tokens;
                }
                len.update(path.len(), accepted);
                model.roll_back(check_start + accepted + 1);
                kept = accepted + 1;
                next = after[accepted];
            } else {
                let (new_next, accepted, stopped) = {
                    let rows = model.prefill(dsp, &input, check_start).map_err(|e| e.to_string())?;
                    let mut chunks = rows.chunks_exact(vocab);
                    pos += 1;
                    let (mut accepted, mut stopped) = (0usize, false);
                    let mut replacement = None;
                    for &d in &path {
                        let mut row = chunks.next().expect("a row for every check token").to_vec();
                        let (t, ok) = sampler.pick_draft(&mut row, d);
                        if !ok {
                            replacement = Some(t);
                            break;
                        }
                        if text.is_stop(d) || !emit(&text.piece(hist[pos - 1], d)) {
                            stopped = true;
                            break;
                        }
                        look.accepted += 1;
                        hist.push(d);
                        pos += 1;
                        accepted += 1;
                    }
                    if !stopped && replacement.is_none() {
                        let mut last = chunks.next().expect("the last check row").to_vec();
                        replacement = Some(sampler.pick(&mut last));
                    }
                    (replacement, accepted, stopped)
                };
                if stopped {
                    break 'tokens;
                }
                len.update(path.len(), accepted);
                model.roll_back(check_start + accepted + 1);
                kept = accepted + 1;
                next = new_next.expect("a rejection replacement or the last row's pick");
            }
        }
        stats.decode = t1.elapsed();
        stats.decode_tokens = pos - np;
        Ok((stats, look))
    }

    /// The LM rows of one image from LFM3-VL's encoder with its products
    /// on HMX (`pool` for the rest), or `None` where the DSP cannot run it
    /// (another tower, an mmproj in a format HMX does not take), for the
    /// CPU's encoder. Made at the first image.
    pub(crate) fn encode_image(
        &mut self,
        v: &crate::model::vision::Vision,
        p: &crate::image::Patches,
        pool: Option<&ThreadPool>,
    ) -> Option<Result<Vec<f32>, String>> {
        if self.vision.is_none() {
            let t = std::time::Instant::now();
            self.vision = Some(crate::model::vision_lfm3::dsp::VisionDsp::new(&self.dsp, v));
            if std::env::var_os("AETHER_DSP_PROFILE").is_some() {
                eprintln!("vision encoder made on the DSP in {:.0} ms", t.elapsed().as_secs_f64() * 1e3);
            }
        }
        match self.vision.as_mut() {
            Some(Ok(vd)) => {
                let t = std::time::Instant::now();
                let rows = vd.encode(&self.dsp, v, p, pool);
                if std::env::var_os("AETHER_DSP_PROFILE").is_some() {
                    eprintln!("image encoded on the DSP in {:.0} ms ({} patches)", t.elapsed().as_secs_f64() * 1e3, p.pos.len());
                }
                Some(rows)
            }
            _ => None,
        }
    }
}

/// `tokens` from position 0 through `run(part, at)` in chunks of `chunk`
/// (`None`: all at once), asking `on_prompt(done, total)` before the first
/// and after each: the tokens read and the last chunk's logits, `None` for
/// them when it said stop.
fn prompt_reported<E>(
    tokens: &[usize],
    chunk: Option<usize>,
    on_prompt: &mut dyn FnMut(usize, usize) -> bool,
    mut run: impl FnMut(&[usize], usize) -> Result<Vec<f32>, E>,
) -> Result<(usize, Option<Vec<f32>>), E> {
    let n = tokens.len();
    if !on_prompt(0, n) {
        return Ok((0, None));
    }
    let chunk = chunk.unwrap_or(n).max(1);
    let (mut at, mut logits) = (0, Vec::new());
    while at < n {
        let end = (at + chunk).min(n);
        logits = run(&tokens[at..end], at)?;
        at = end;
        if !on_prompt(at, n) {
            return Ok((at, None));
        }
    }
    Ok((at, Some(logits)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::golden;

    /// Llama 3's BOS comes from the tokenizer's post-processor, once: a raw
    /// prompt gets it, a rendered chat template that starts with it does not
    /// get a second one.
    #[test]
    fn llama3_prompts_start_with_one_bos() {
        let Some(p) = crate::testutil::optional_golden("gguf/Llama-3.2-1B-Instruct-Q8_0.gguf") else { return };
        let text = Text::from_gguf(&crate::format::gguf::Gguf::open(p).unwrap()).unwrap();
        assert_eq!(text.encode("Hello")[0], 128000);
        let chat = text.render_chat(&[crate::chat::Message::user("Hello")], &[], false).unwrap();
        let ids = text.encode(&chat);
        assert_eq!((ids[0], ids.iter().filter(|&&id| id == 128000).count()), (128000, 1));
    }

    /// [`DraftLen`]'s rules: back to full length on any acceptance, shrink
    /// by one when nothing is accepted,
    /// back off from 1 by 1, 2, 4, 8, 8 plain tokens while 1-token drafts
    /// fail, and reset on an acceptance.
    #[test]
    fn draft_length_adapts() {
        let mut l = DraftLen::new(4);
        assert_eq!(l.allow(), 4);
        l.update(4, 1);
        assert_eq!(l.allow(), 4);
        l.update(4, 0);
        assert_eq!(l.allow(), 3);
        l.update(3, 3);
        assert_eq!(l.allow(), 4);
        l.update(4, 0);
        assert_eq!(l.allow(), 3);
        l.update(3, 0);
        assert_eq!(l.allow(), 2);
        l.update(2, 0);
        assert_eq!(l.allow(), 1);
        let mut skipped = Vec::new();
        for _ in 0..5 {
            l.update(1, 0);
            let mut n = 0;
            while l.allow() == 0 {
                n += 1;
            }
            skipped.push(n);
        }
        assert_eq!(skipped, [1, 2, 4, 8, 8]);
        l.update(1, 1);
        l.update(1, 0);
        assert_eq!((l.allow(), l.allow()), (0, 4));
    }

    /// The session reproduces llama2.c's greedy text byte for byte, and
    /// stops early when `emit` says so.
    #[test]
    fn generates_llama2c_text_and_stops_on_request() {
        let (Some(model), Some(want)) = (golden("models/stories15M/stories15M.bin"), golden("stories15M/greedy.txt")) else { return };
        let mut s = Session::open(&model, None, 256, Format::F32, None).unwrap();
        let mut out = Vec::new();
        let stats = s.generate("Once upon a time", &mut Sampler::unchecked(0.0, 0.9, 0, 1), 64, true, |b| {
            out.extend_from_slice(b);
            true
        });
        assert_eq!(String::from_utf8(out).unwrap() + "\n", std::fs::read_to_string(want).unwrap());
        assert_eq!(stats.prefill_tokens + stats.decode_tokens, 64);
        let mut pieces = 0;
        s.generate("Once upon a time", &mut Sampler::unchecked(0.0, 0.9, 0, 1), 64, false, |_| {
            pieces += 1;
            pieces < 3
        });
        assert_eq!(pieces, 3);
    }

    /// Prompt lookup decoding gives llama2.c's greedy text too (the story
    /// repeats names and phrases, so drafts are proposed and some accepted).
    #[test]
    fn lookup_decoding_gives_llama2c_greedy_text() {
        let (Some(model), Some(want)) = (golden("models/stories15M/stories15M.bin"), golden("stories15M/greedy.txt")) else { return };
        let mut s = Session::open(&model, None, 256, Format::F32, None).unwrap();
        let mut out = s.text.first_piece(s.text.encode("Once upon a time")[0]);
        let prompt_tokens = s.text.encode("Once upon a time");
        for p in 0..prompt_tokens.len() - 1 {
            out.extend(s.text.piece(prompt_tokens[p], prompt_tokens[p + 1]));
        }
        let (stats, look) = s.generate_lookup("Once upon a time", &mut Sampler::unchecked(0.0, 0.9, 0, 1), 64, 4, 1, &mut |_, _| true, |b| {
            out.extend_from_slice(b);
            true
        });
        assert_eq!(String::from_utf8(out).unwrap() + "\n", std::fs::read_to_string(want).unwrap());
        assert_eq!(stats.prefill_tokens + stats.decode_tokens, 64);
        assert!(look.drafted > 0 && look.accepted > 0, "{look:?}");
    }

    /// Draft-model decoding gives llama2.c's greedy text: the target is
    /// stories15M in f32 and the draft the same model in Q4_0, which
    /// disagrees now and then, so stale draft cache entries are exercised.
    #[test]
    fn draft_model_decoding_gives_llama2c_greedy_text() {
        let (Some(model), Some(want)) = (golden("models/stories15M/stories15M.bin"), golden("stories15M/greedy.txt")) else { return };
        let mut s = Session::open(&model, None, 256, Format::F32, None).unwrap();
        let mut draft = Drafter::new(Session::open(&model, None, 256, Format::Q4_0, None).unwrap());
        let prompt = s.text.encode("Once upon a time");
        let mut out = s.text.first_piece(prompt[0]);
        for p in 0..prompt.len() - 1 {
            out.extend(s.text.piece(prompt[p], prompt[p + 1]));
        }
        let (stats, look) = s.generate_draft(&mut draft, "Once upon a time", &mut Sampler::unchecked(0.0, 0.9, 0, 1), 64, 4, &mut |_, _| true, |b| {
            out.extend_from_slice(b);
            true
        });
        assert_eq!(String::from_utf8(out).unwrap() + "\n", std::fs::read_to_string(want).unwrap());
        assert_eq!(stats.prefill_tokens + stats.decode_tokens, 64);
        assert!(look.accepted > 0 && look.accepted < look.drafted, "{look:?}");
    }

    /// LFM3 with a draft model gives its own plain greedy text: the target
    /// is the Q4_K_M file and the draft the QAD-Q4_0 file, which disagrees
    /// now and then, so rejected drafts are rolled back in the conv layers
    /// of both models as well as their KV caches. On the host the batched
    /// check and plain decode do the same arithmetic and the texts are
    /// equal; on the phone the check's batches take the i8mm GEMM and plain
    /// decode the GEMV, whose rounding differs, so greedy text may fork
    /// where two tokens nearly tie (results/phase-6.md, "Prompt lookup
    /// decoding"). The fork must be such a tie in plain decode's logits.
    #[test]
    fn lfm3_draft_decoding_keeps_the_greedy_text() {
        let (Some(model), Some(qad)) = (golden("gguf/LFM3-1.7B-Q4_K_M.gguf"), golden("gguf/LFM3-1.7B-QAD-Q4_0.gguf")) else { return };
        let prompt = "The three primary colours are";
        let steps = 48;
        let mut s = Session::open(&model, None, 64, Format::F32, None).unwrap();
        // Plain greedy decoding, as `generate` does it, keeping each step's
        // logits; like it, the token sampled after position `steps - 1` is
        // emitted too.
        let mut ids = s.text.encode(prompt);
        let np = ids.len();
        let mut logits = vec![s.model.forward_batch(&ids, 0).to_vec()];
        while ids.len() <= steps {
            let next = crate::kernels::argmax(logits.last().unwrap());
            if s.text.is_stop(next) {
                break;
            }
            ids.push(next);
            let pos = ids.len() - 1;
            logits.push(s.model.forward(next, pos).to_vec());
        }
        let mut draft = Drafter::new(Session::open(&qad, None, 64, Format::F32, None).unwrap());
        let mut spec: Vec<Vec<u8>> = Vec::new();
        let (_, look) = s.generate_draft(&mut draft, prompt, &mut Sampler::unchecked(0.0, 0.9, 0, 1), steps, 4, &mut |_, _| true, |b| {
            spec.push(b.to_vec());
            true
        });
        assert!(look.accepted > 0 && look.accepted < look.drafted, "{look:?}");
        let plain: Vec<Vec<u8>> = ids[np..].iter().map(|&t| s.text.piece(0, t)).collect();
        let Some(d) = plain.iter().zip(&spec).position(|(a, b)| a != b) else {
            assert_eq!(spec.len(), plain.len(), "spec {} tokens, plain {}", spec.len(), plain.len());
            println!("{look:?}: same {} tokens", plain.len());
            return;
        };
        assert!(cfg!(target_arch = "aarch64"), "the host's texts fork at token {d}");
        let l = &logits[d];
        let ours = ids[np + d];
        let theirs = (0..s.model.config.vocab_size).find(|&t| s.text.piece(0, t) == spec[d]).unwrap();
        let scale = l.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let gap = (l[ours] - l[theirs]) / scale;
        println!(
            "{look:?}: fork at token {d} ({:?} vs {:?}), gap {gap:.2e} of max |logit|",
            String::from_utf8_lossy(&plain[d]),
            String::from_utf8_lossy(&spec[d])
        );
        // The index is incidental (K2's Q8_K rounding moved it from 8 to 7
        // with a 4.6e-4 gap); the gap is what says the fork is a near tie.
        assert!(gap < 2e-2, "fork at token {d}, gap {gap:.2e}");
    }

    /// The GPU's argmax (greedy decoding) is the index the CPU's argmax
    /// finds in the same logits, after a prompt batch and after each step.
    #[cfg(feature = "vulkan")]
    #[test]
    fn gpu_argmax_matches_the_logits() {
        let Some(model) = golden("gguf/smollm2-135m-q4_0.gguf") else { return };
        let Ok(mut s) = GpuSession::open(&model, 64) else {
            assert!(!cfg!(target_os = "android"), "no GPU");
            return;
        };
        let tokens = s.text.encode("The capital of France is");
        let mut next = argmax(s.model.forward_batch(&s.gpu, &tokens, 0).unwrap());
        assert_eq!(s.model.greedy(), next);
        for pos in tokens.len()..tokens.len() + 16 {
            next = argmax(s.model.forward(&s.gpu, next, pos).unwrap());
            assert_eq!(s.model.greedy(), next, "at {pos}");
        }
    }

    /// Prompt lookup on the GPU leaves greedy text as it is: the same text
    /// as plain GPU decoding of the same file, with drafts proposed (the
    /// reply repeats itself) and some accepted, checked by the few-token
    /// pass. A different text would mean a wrong KV position or row. The
    /// pass runs with x in f32 (`few_f32`), whose products are the decode
    /// step's: the int8 pass rounds x and may part from plain decoding at
    /// a near tie (it is checked against numpy and by perplexity).
    #[cfg(feature = "vulkan")]
    #[test]
    fn gpu_lookup_keeps_the_greedy_text() {
        let Some(model) = golden("gguf/smollm2-135m-q4_0.gguf") else { return };
        let Ok(mut s) = GpuSession::open_with(&model, 96, crate::model::gpu::Options { few_f32: true, ..Default::default() }) else {
            assert!(!cfg!(target_os = "android"), "no GPU");
            return;
        };
        let prompt = "The capital of France is";
        let mut plain = Vec::new();
        s.generate(prompt, &mut Sampler::unchecked(0.0, 0.9, 0, 1), 96, |b| {
            plain.extend_from_slice(b);
            true
        })
        .unwrap();
        let mut looked = Vec::new();
        let (stats, look) = s
            .generate_lookup(prompt, &mut Sampler::unchecked(0.0, 0.9, 0, 1), 96, 4, 2, &mut |_, _| true, |b| {
                looked.extend_from_slice(b);
                true
            })
            .unwrap();
        assert_eq!(String::from_utf8_lossy(&looked), String::from_utf8_lossy(&plain));
        assert_eq!(stats.prefill_tokens + stats.decode_tokens, 96);
        assert!(look.drafted > 0 && look.accepted > 0, "{look:?}");
    }

    /// Prompt lookup on the DSP leaves greedy text as it is: the few-token
    /// pass's logits are the decode step's (same products, same order; see
    /// `model::dsp`'s test), so the text equals plain DSP decoding's, with
    /// drafts proposed and some accepted.
    #[cfg(feature = "hexagon")]
    #[test]
    fn dsp_lookup_keeps_the_greedy_text() {
        let Some(model) = golden("gguf/smollm2-135m-q4_0.gguf") else { return };
        let _one = crate::kernels::hexagon::MODEL_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        let dir = std::env::current_exe().unwrap().parent().unwrap().to_path_buf();
        let Ok(mut s) = DspSession::open(&model, 96, &dir, 6) else {
            assert!(!cfg!(target_os = "android"), "no DSP");
            return;
        };
        let prompt = "The capital of France is";
        let mut plain = Vec::new();
        s.generate(prompt, &mut Sampler::unchecked(0.0, 0.9, 0, 1), 96, |b| {
            plain.extend_from_slice(b);
            true
        })
        .unwrap();
        let mut looked = Vec::new();
        let (stats, look) = s
            .generate_lookup(prompt, &mut Sampler::unchecked(0.0, 0.9, 0, 1), 96, 4, 2, &mut |_, _| true, |b| {
                looked.extend_from_slice(b);
                true
            })
            .unwrap();
        assert_eq!(String::from_utf8_lossy(&looked), String::from_utf8_lossy(&plain));
        assert_eq!(stats.prefill_tokens + stats.decode_tokens, 96);
        assert!(look.drafted > 0 && look.accepted > 0, "{look:?}");
    }
}
