//! Where a Hugging Face–named model's tensors come from: its checkpoint's
//! safetensors (each matrix widened to f32 and passed through a converter
//! as it is read, to quantize it at load time) or a GGUF that holds the same
//! tensors under the same names, already in the formats they are used in
//! (read in place). Shapes are Hugging Face's, `[rows, cols]`; a GGUF stores
//! them reversed (`dims[0]` is the row length), as ggml does.

use crate::aligned::AlignedBuf;
use crate::format::gguf::Gguf;
use crate::format::safetensors::SafeTensors;
use crate::weight::{Rows, Weight};
use std::io;

fn bad(msg: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg)
}

/// Converts a matrix read from safetensors: `(matrix, columns, kind)`, where
/// `kind` is the matrix's llama.cpp tensor name (`blk.3.attn_v.weight`,
/// `token_embd.weight`, `output.weight`) or another tag the converter knows.
pub(crate) type Convert<'a> = &'a dyn Fn(Weight, usize, &str) -> Weight;

pub(crate) enum Tensors<'a> {
    Safetensors {
        st: &'a [SafeTensors],
        conv: Convert<'a>,
    },
    /// Tensor names are the checkpoint's with `prefix` in front.
    Gguf {
        g: &'a Gguf,
        prefix: &'a str,
    },
}

impl Tensors<'_> {
    /// The tensor's shape, Hugging Face's order, if it is there.
    pub fn shape(&self, name: &str) -> Option<Vec<usize>> {
        match self {
            Tensors::Safetensors { st, .. } => st.iter().find_map(|s| s.info(name)).map(|i| i.shape.clone()),
            Tensors::Gguf { g, prefix } => g.tensor(&format!("{prefix}{name}")).map(|t| t.dims.iter().rev().copied().collect()),
        }
    }

    pub fn has(&self, name: &str) -> bool {
        self.shape(name).is_some()
    }

    fn check(&self, name: &str, shape: &[usize]) -> io::Result<()> {
        match self.shape(name) {
            None => Err(bad(format!("missing tensor {name}"))),
            Some(s) if s != shape => Err(bad(format!("{name}: shape {s:?}, expected {shape:?}"))),
            Some(_) => Ok(()),
        }
    }

    /// Any float tensor of `shape`, copied as f32; a safetensors tensor's
    /// pages are released after the copy.
    pub fn floats(&self, name: &str, shape: &[usize]) -> io::Result<AlignedBuf> {
        self.check(name, shape)?;
        match self {
            Tensors::Safetensors { st, .. } => {
                let s = st.iter().find(|s| s.info(name).is_some()).expect("checked");
                let v = s.get(name).expect("checked");
                let mut buf = AlignedBuf::zeros(v.numel());
                v.to_f32(&mut buf);
                s.release(name);
                Ok(buf)
            }
            Tensors::Gguf { g, prefix } => super::gguf::floats(g, &format!("{prefix}{name}"), shape.iter().product()),
        }
    }

    /// A `[rows, cols]` matrix for matrix products: from safetensors,
    /// converted by the converter as `kind`; from a GGUF, as stored.
    pub fn matrix(&self, name: &str, shape: [usize; 2], kind: &str) -> io::Result<Weight> {
        match self {
            Tensors::Safetensors { conv, .. } => Ok(conv(Weight::from(self.floats(name, &shape)?), shape[1], kind)),
            Tensors::Gguf { g, prefix } => {
                self.check(name, &shape)?;
                super::gguf::matrix(g, &format!("{prefix}{name}"), shape[0], shape[1])
            }
        }
    }

    /// A `[rows, cols]` table read one row at a time, left in the mapping.
    pub fn rows(&self, name: &str, shape: [usize; 2]) -> io::Result<Rows> {
        self.check(name, &shape)?;
        match self {
            Tensors::Safetensors { st, .. } => st.iter().find(|s| s.info(name).is_some()).expect("checked").rows(name),
            Tensors::Gguf { g, prefix } => super::gguf::rows(g, &format!("{prefix}{name}"), shape[0], shape[1]),
        }
    }
}
