//! Images for a vision encoder: the preprocessing of Qwen-VL's image
//! processor (`Qwen2VLImageProcessor`, which Qwen3.5 uses).
//!
//! The library takes decoded pixels, not files: decoding is not inference.
//! An [`Image`] is resized so both sides are multiples of 32 (patch 16 ×
//! merge 2) within a pixel budget ([`smart_resize`]), with the antialiased
//! bicubic filter torchvision applies to 8-bit images ([`resize`]), then
//! normalized to `[-1, 1]` and cut into 16 × 16 patches in merge-block
//! order ([`patches`]): the four patches one LM token merges are adjacent.

/// Decoded pixels: `width × height`, row-major, RGB with 8 bits a channel.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Image {
    pub width: usize,
    pub height: usize,
    /// `3 · width · height` bytes: R, G, B for each pixel in turn.
    pub rgb: Vec<u8>,
}

impl Image {
    /// An image from its pixels; the size must match the bytes.
    pub fn new(width: usize, height: usize, rgb: Vec<u8>) -> Result<Image, String> {
        if width == 0 || height == 0 {
            return Err(format!("an image of {width} × {height} pixels"));
        }
        if width.checked_mul(height).and_then(|n| n.checked_mul(3)) != Some(rgb.len()) {
            return Err(format!("{} bytes for {width} × {height} RGB pixels (need {})", rgb.len(), width * height * 3));
        }
        Ok(Image { width, height, rgb })
    }
}

/// Python's `round`: to the nearest integer, halves to the even one.
fn round_half_even(x: f64) -> f64 {
    let r = x.round();
    if (x - x.trunc()).abs() == 0.5 && r % 2.0 != 0.0 { r - x.signum() } else { r }
}

/// The processor's `smart_resize`: the `(height, width)` an image is
/// resized to: both multiples of `factor`, as close to the original aspect
/// as it allows, and `min_pixels ≤ h · w ≤ max_pixels`.
pub fn smart_resize(height: usize, width: usize, factor: usize, min_pixels: usize, max_pixels: usize) -> Result<(usize, usize), String> {
    let (h, w, f) = (height as f64, width as f64, factor as f64);
    if h.max(w) / h.min(w) > 200.0 {
        return Err(format!("an image of {width} × {height}: the aspect ratio must be below 200"));
    }
    let mut hb = round_half_even(h / f) * f;
    let mut wb = round_half_even(w / f) * f;
    if hb * wb > max_pixels as f64 {
        let beta = (h * w / max_pixels as f64).sqrt();
        hb = f.max((h / beta / f).floor() * f);
        wb = f.max((w / beta / f).floor() * f);
    } else if hb * wb < min_pixels as f64 {
        let beta = (min_pixels as f64 / (h * w)).sqrt();
        hb = (h * beta / f).ceil() * f;
        wb = (w * beta / f).ceil() * f;
    }
    Ok((hb as usize, wb as usize))
}

/// The bicubic kernel (Keys, `a = -0.5`, as PIL and torchvision's
/// antialiased resize use it).
fn bicubic(x: f64) -> f64 {
    const A: f64 = -0.5;
    let x = x.abs();
    if x < 1.0 {
        ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        ((A * x - 5.0 * A) * x + 8.0 * A) * x - 4.0 * A
    } else {
        0.0
    }
}

/// One axis of a resize: for each output pixel, the first input pixel it
/// reads and its fixed-point weights (`taps` of them, zero padded), which
/// sum to about `1 << precision`.
struct Axis {
    first: Vec<usize>,
    count: Vec<usize>,
    taps: usize,
    weights: Vec<i32>,
    precision: u32,
}

/// The antialiased filter: when shrinking, the kernel widens by the scale,
/// so every input pixel contributes. Weights are normalized per output
/// pixel, then rounded to 16-bit fixed point with as many fraction bits as
/// the largest weight leaves room for.
fn axis(input: usize, output: usize) -> Axis {
    let scale = input as f64 / output as f64;
    let support = if scale >= 1.0 { 2.0 * scale } else { 2.0 };
    let inv = if scale >= 1.0 { 1.0 / scale } else { 1.0 };
    let taps = support.ceil() as usize * 2 + 1;
    let (mut first, mut count, mut real) = (Vec::with_capacity(output), Vec::with_capacity(output), vec![0f64; output * taps]);
    for i in 0..output {
        let center = scale * (i as f64 + 0.5);
        let lo = ((center - support + 0.5) as i64).max(0);
        let n = (((center + support + 0.5) as i64).min(input as i64) - lo).clamp(0, taps as i64) as usize;
        let w = &mut real[i * taps..i * taps + n];
        for (j, v) in w.iter_mut().enumerate() {
            *v = bicubic((j as f64 + lo as f64 - center + 0.5) * inv);
        }
        let total: f64 = w.iter().sum();
        if total != 0.0 {
            w.iter_mut().for_each(|v| *v /= total);
        }
        first.push(lo as usize);
        count.push(n);
    }
    let max = real.iter().copied().fold(0.0, f64::max);
    let mut precision = 0;
    while precision < 22 && ((0.5 + max * (1u64 << (precision + 1)) as f64) as i64) < (1 << 15) {
        precision += 1;
    }
    let one = (1u64 << precision) as f64;
    let weights = real.iter().map(|&v| if v < 0.0 { (v * one - 0.5) as i16 as i32 } else { (v * one + 0.5) as i16 as i32 }).collect();
    Axis { first, count, taps, weights, precision }
}

/// `Σ px · w` rounded back to 8 bits: the fixed-point sum starts at half a
/// unit, shifts right by the precision, and saturates.
#[inline]
fn finish(sum: i32, precision: u32) -> u8 {
    (sum >> precision).clamp(0, 255) as u8
}

/// Resizes interleaved RGB from `w × h` to `ow × oh`: a horizontal pass
/// into 8-bit rows, then a vertical one, each skipped when its size does
/// not change (torchvision's `resize` of a `uint8` image, bicubic,
/// antialiased: the same pixels).
pub fn resize(rgb: &[u8], w: usize, h: usize, ow: usize, oh: usize) -> Vec<u8> {
    assert_eq!(rgb.len(), w * h * 3);
    let horizontal = if ow != w {
        let ax = axis(w, ow);
        let mut out = vec![0u8; ow * h * 3];
        let half = 1i32 << (ax.precision - 1);
        for y in 0..h {
            let row = &rgb[y * w * 3..(y + 1) * w * 3];
            for x in 0..ow {
                let ws = &ax.weights[x * ax.taps..x * ax.taps + ax.count[x]];
                for c in 0..3 {
                    let mut s = half;
                    for (j, &wt) in ws.iter().enumerate() {
                        s += row[(ax.first[x] + j) * 3 + c] as i32 * wt;
                    }
                    out[(y * ow + x) * 3 + c] = finish(s, ax.precision);
                }
            }
        }
        out
    } else {
        rgb.to_vec()
    };
    if oh == h {
        return horizontal;
    }
    let ax = axis(h, oh);
    let mut out = vec![0u8; ow * oh * 3];
    let half = 1i32 << (ax.precision - 1);
    for y in 0..oh {
        let ws = &ax.weights[y * ax.taps..y * ax.taps + ax.count[y]];
        for x in 0..ow * 3 {
            let mut s = half;
            for (j, &wt) in ws.iter().enumerate() {
                s += horizontal[(ax.first[y] + j) * ow * 3 + x] as i32 * wt;
            }
            out[y * ow * 3 + x] = finish(s, ax.precision);
        }
    }
    out
}

/// An image ready for the encoder: `(gh · gw)` patches of `3 · p · p`
/// floats (channel, row, column), in merge-block order, and the patch grid.
pub struct Patches {
    pub data: Vec<f32>,
    pub grid_h: usize,
    pub grid_w: usize,
    /// Each patch's (row, column) in the grid, in the order of `data`.
    pub pos: Vec<(usize, usize)>,
}

/// The pixel budget and the encoder's geometry.
#[derive(Clone, Copy, Debug)]
pub struct Geometry {
    pub patch: usize,
    pub merge: usize,
    pub min_pixels: usize,
    pub max_pixels: usize,
    pub mean: [f32; 3],
    pub std: [f32; 3],
}

/// Resize, normalize (`(x − 255 · mean) / (255 · std)`, as the processor's
/// fused rescale-and-normalize computes it) and cut into patches.
pub fn patches(img: &Image, g: &Geometry) -> Result<Patches, String> {
    let f = g.patch * g.merge;
    let (oh, ow) = smart_resize(img.height, img.width, f, g.min_pixels, g.max_pixels)?;
    let px = resize(&img.rgb, img.width, img.height, ow, oh);
    let (gh, gw, p) = (oh / g.patch, ow / g.patch, g.patch);
    let (mean, std): (Vec<f32>, Vec<f32>) = (0..3).map(|c| (g.mean[c] * 255.0, g.std[c] * 255.0)).unzip();
    let mut data = Vec::with_capacity(gh * gw * 3 * p * p);
    let mut pos = Vec::with_capacity(gh * gw);
    for br in 0..gh / g.merge {
        for bc in 0..gw / g.merge {
            for ir in 0..g.merge {
                for ic in 0..g.merge {
                    let (r, col) = (br * g.merge + ir, bc * g.merge + ic);
                    pos.push((r, col));
                    for c in 0..3 {
                        for y in 0..p {
                            let row = (r * p + y) * ow;
                            for x in 0..p {
                                data.push((px[(row + col * p + x) * 3 + c] as f32 - mean[c]) / std[c]);
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(Patches { data, grid_h: gh, grid_w: gw, pos })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The processor's own sizes (computed with transformers' `smart_resize`).
    #[test]
    fn smart_resize_matches_the_processor() {
        let max = 256 * 32 * 32;
        for (h, w, want) in [
            (480, 360, (480, 352)),
            (150, 200, (224, 320)),
            (96, 640, (128, 672)),
            (720, 1280, (384, 672)),
            (32, 32, (256, 256)),
            (16, 3000, (32, 3520)),
            (48, 48, (256, 256)),
            (80, 80, (256, 256)),
            (1000, 1000, (512, 512)),
        ] {
            assert_eq!(smart_resize(h, w, 32, 65536, max).unwrap(), want, "{h} × {w}");
        }
        assert!(smart_resize(1, 300, 32, 65536, max).is_err());
    }

    #[test]
    fn python_rounding() {
        assert_eq!(round_half_even(2.5), 2.0);
        assert_eq!(round_half_even(3.5), 4.0);
        assert_eq!(round_half_even(15.5), 16.0);
        assert_eq!(round_half_even(14.5), 14.0);
        assert_eq!(round_half_even(14.4), 14.0);
    }

    /// The same size is the same image.
    #[test]
    fn resize_to_the_same_size_is_a_copy() {
        let rgb: Vec<u8> = (0..5 * 4 * 3).map(|i| (i * 37 % 256) as u8).collect();
        assert_eq!(resize(&rgb, 5, 4, 5, 4), rgb);
    }
}
