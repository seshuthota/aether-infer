//! WAV files for `aether transcribe` (read) and `aether speak` (written as
//! 16-bit PCM, mono): RIFF / WAVE with PCM samples of 8,
//! 16, 24 or 32 bits or 32-bit floats (`WAVE_FORMAT_PCM`,
//! `WAVE_FORMAT_IEEE_FLOAT`, or either inside `WAVE_FORMAT_EXTENSIBLE`),
//! any number of channels, averaged to mono. Integers are scaled to [-1, 1)
//! by their full range (16-bit: / 32768, as Python's `wave` and
//! whisper.cpp read them). Decoding is the CLI's: the library takes samples.

/// A decoded file: mono samples and their rate.
#[derive(Debug)]
pub struct Wav {
    pub rate: u32,
    pub samples: Vec<f32>,
}

pub fn read(bytes: &[u8]) -> Result<Wav, String> {
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err("not a WAV file (no RIFF / WAVE header)".into());
    }
    let u16_at = |b: &[u8], i: usize| u16::from_le_bytes([b[i], b[i + 1]]);
    let u32_at = |b: &[u8], i: usize| u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]);
    let (mut fmt, mut data) = (None, None);
    let mut at = 12;
    while at + 8 <= bytes.len() {
        let (id, len) = (&bytes[at..at + 4], u32_at(bytes, at + 4) as usize);
        let body = &bytes[at + 8..(at + 8 + len).min(bytes.len())];
        match id {
            b"fmt " => fmt = Some(body),
            b"data" => data = Some(body),
            _ => {}
        }
        // Chunks are padded to an even length.
        at += 8 + len + (len & 1);
    }
    let fmt = fmt.ok_or("no fmt chunk")?;
    let data = data.ok_or("no data chunk")?;
    if fmt.len() < 16 {
        return Err("a fmt chunk shorter than 16 bytes".into());
    }
    let mut format = u16_at(fmt, 0);
    let (channels, rate, bits) = (u16_at(fmt, 2) as usize, u32_at(fmt, 4), u16_at(fmt, 14));
    // WAVE_FORMAT_EXTENSIBLE: the real format is the sub-format GUID's
    // first two bytes.
    if format == 0xfffe {
        if fmt.len() < 26 {
            return Err("an extensible fmt chunk without its sub-format".into());
        }
        format = u16_at(fmt, 24);
    }
    if channels == 0 || rate == 0 {
        return Err(format!("{channels} channels at {rate} Hz"));
    }
    let width = (bits as usize).div_ceil(8);
    let sample: fn(&[u8]) -> f32 = match (format, bits) {
        (1, 8) => |b| (b[0] as f32 - 128.0) / 128.0,
        (1, 16) => |b| i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.0,
        (1, 24) => |b| (i32::from_le_bytes([0, b[0], b[1], b[2]]) >> 8) as f32 / 8_388_608.0,
        (1, 32) => |b| (i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f64 / 2_147_483_648.0) as f32,
        (3, 32) => |b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]),
        _ => return Err(format!("format {format} with {bits}-bit samples is not supported (PCM 8/16/24/32-bit or 32-bit float)")),
    };
    let frame = width * channels;
    let samples =
        data.chunks_exact(frame).map(|f| if channels == 1 { sample(f) } else { f.chunks_exact(width).map(sample).sum::<f32>() / channels as f32 }).collect();
    Ok(Wav { rate, samples })
}

/// A mono 16-bit PCM WAV of `samples` (clamped to [-1, 1], scaled by
/// 32767 and rounded).
pub fn write(rate: u32, samples: &[f32]) -> Vec<u8> {
    let data = (samples.len() * 2) as u32;
    let mut b = Vec::with_capacity(44 + data as usize);
    b.extend(b"RIFF");
    b.extend((36 + data).to_le_bytes());
    b.extend(b"WAVEfmt ");
    b.extend(16u32.to_le_bytes());
    b.extend(1u16.to_le_bytes()); // PCM
    b.extend(1u16.to_le_bytes()); // mono
    b.extend(rate.to_le_bytes());
    b.extend((rate * 2).to_le_bytes()); // bytes per second
    b.extend(2u16.to_le_bytes()); // bytes per frame
    b.extend(16u16.to_le_bytes());
    b.extend(b"data");
    b.extend(data.to_le_bytes());
    for &s in samples {
        b.extend(((s.clamp(-1.0, 1.0) * 32767.0).round() as i16).to_le_bytes());
    }
    b
}

/// A stereo 16-bit PCM WAV of `left` and `right` (clamped to [-1, 1]),
/// `left`'s length (a WAV needs both channels the same length).
pub fn write_stereo(rate: u32, left: &[f32], right: &[f32]) -> Vec<u8> {
    let n = left.len().min(right.len());
    let data = (n * 4) as u32;
    let mut b = Vec::with_capacity(44 + data as usize);
    b.extend(b"RIFF");
    b.extend((36 + data).to_le_bytes());
    b.extend(b"WAVEfmt ");
    b.extend(16u32.to_le_bytes());
    b.extend(1u16.to_le_bytes()); // PCM
    b.extend(2u16.to_le_bytes()); // stereo
    b.extend(rate.to_le_bytes());
    b.extend((rate * 4).to_le_bytes()); // bytes per second
    b.extend(4u16.to_le_bytes()); // bytes per frame
    b.extend(16u16.to_le_bytes());
    b.extend(b"data");
    b.extend(data.to_le_bytes());
    for i in 0..n {
        b.extend(((left[i].clamp(-1.0, 1.0) * 32767.0).round() as i16).to_le_bytes());
        b.extend(((right[i].clamp(-1.0, 1.0) * 32767.0).round() as i16).to_le_bytes());
    }
    b
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn written_files_read_back() {
        let samples = [0.0, 0.5, -0.5, 1.0, -1.0, 2.0];
        let w = read(&write(24000, &samples)).unwrap();
        assert_eq!(w.rate, 24000);
        let want = [0.0, 16384.0 / 32768.0, -16384.0 / 32768.0, 32767.0 / 32768.0, -32767.0 / 32768.0, 32767.0 / 32768.0];
        assert_eq!(w.samples, want);
    }
    use std::path::PathBuf;

    fn header(format: u16, channels: u16, rate: u32, bits: u16, data: &[u8]) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend(b"RIFF");
        b.extend(((36 + data.len()) as u32).to_le_bytes());
        b.extend(b"WAVEfmt ");
        b.extend(16u32.to_le_bytes());
        b.extend(format.to_le_bytes());
        b.extend(channels.to_le_bytes());
        b.extend(rate.to_le_bytes());
        b.extend((rate * channels as u32 * bits as u32 / 8).to_le_bytes());
        b.extend((channels * bits / 8).to_le_bytes());
        b.extend(bits.to_le_bytes());
        b.extend(b"data");
        b.extend((data.len() as u32).to_le_bytes());
        b.extend(data);
        b
    }

    /// The fetched jfk.wav decodes to the samples Python's `wave` gave the
    /// reference (`tools/hf_dump_whisper.py`), exactly.
    #[test]
    fn jfk_matches_the_reference_samples() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..").join("testdata");
        let (wav, refp) = (root.join("audio/jfk.wav"), root.join("whisper-tiny/ref.safetensors"));
        if !wav.exists() || !refp.exists() {
            eprintln!("SKIP: testdata/audio/jfk.wav or the Whisper reference missing (tools/fetch_models.sh whisper)");
            return;
        }
        let w = read(&std::fs::read(wav).unwrap()).unwrap();
        let st = aether::format::safetensors::SafeTensors::open(refp).unwrap();
        let v = st.get("clip0.samples").unwrap();
        let mut want = vec![0f32; v.numel()];
        v.to_f32(&mut want);
        assert_eq!((w.rate, w.samples.len()), (16000, want.len()));
        assert!(w.samples == want, "samples differ");
    }

    #[test]
    fn formats_and_channels() {
        // 16-bit stereo: each frame is the mean of its two channels.
        let data: Vec<u8> = [16384i16, -16384, 32767, 32767].iter().flat_map(|v| v.to_le_bytes()).collect();
        let w = read(&header(1, 2, 16000, 16, &data)).unwrap();
        assert_eq!(w.samples, vec![0.0, 32767.0 / 32768.0]);
        // 24-bit: sign extension.
        let w = read(&header(1, 1, 8000, 24, &[0x00, 0x00, 0x80, 0xff, 0xff, 0x7f])).unwrap();
        assert_eq!((w.rate, w.samples.clone()), (8000, vec![-1.0, 8_388_607.0 / 8_388_608.0]));
        // 8-bit is unsigned around 128.
        assert_eq!(read(&header(1, 1, 16000, 8, &[128, 0])).unwrap().samples, vec![0.0, -1.0]);
        // Float.
        let data: Vec<u8> = [0.25f32, -0.5].iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(read(&header(3, 1, 16000, 32, &data)).unwrap().samples, vec![0.25, -0.5]);
        assert!(read(b"RIFF\0\0\0\0WAVE").is_err());
        assert!(read(&header(2, 1, 16000, 4, &[0])).unwrap_err().contains("not supported"));
    }
}
