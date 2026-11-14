//! Image decoding for decision requests and chat with images: the library
//! takes RGB pixels (`aether::Image`); the tools decode PNG, JPEG and WebP
//! here.

use aether::Image;
use base64::Engine as _;
use std::path::Path;

/// Encoded image bytes (PNG, JPEG, WebP) to RGB pixels. Alpha is dropped
/// (as PIL's `convert("RGB")`), and no EXIF rotation is applied (neither
/// does PIL's `open`).
pub fn decode(bytes: &[u8]) -> Result<Image, String> {
    let img = image::load_from_memory(bytes).map_err(|e| e.to_string())?.to_rgb8();
    let (w, h) = (img.width() as usize, img.height() as usize);
    Image::new(w, h, img.into_raw())
}

pub fn open(path: &Path) -> Result<Image, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    decode(&bytes).map_err(|e| format!("{}: {e}", path.display()))
}

/// A `data:image/...;base64,...` URL to pixels: what a server accepts,
/// since it must not open files a request names.
pub fn from_data_url(s: &str) -> Result<Image, String> {
    let rest = s.strip_prefix("data:").ok_or("not a data URL; a server opens no files")?;
    let b64 = rest.split_once(";base64,").map(|(_, b)| b).ok_or("a data URL must be base64 (data:image/png;base64,...)")?;
    let bytes = base64::engine::general_purpose::STANDARD.decode(b64.trim()).map_err(|e| format!("base64: {e}"))?;
    decode(&bytes)
}

/// The `"images"` a request names (strings), if any.
pub fn named(request: &str) -> Result<Vec<String>, String> {
    let v: serde_json::Value = serde_json::from_str(request).map_err(|e| format!("the request is not JSON: {e}"))?;
    match v.get("images") {
        None | Some(serde_json::Value::Null) => Ok(Vec::new()),
        Some(serde_json::Value::Array(a)) => {
            a.iter().map(|i| i.as_str().map(str::to_string).ok_or_else(|| "\"images\" must be a list of strings".to_string())).collect()
        }
        Some(_) => Err("\"images\" must be a list of strings".into()),
    }
}

/// A 3 × 2 PNG as a data URL, for the server's tests.
#[cfg(test)]
pub fn tests_png_data_url() -> String {
    let mut png = Vec::new();
    let rgb: Vec<u8> = (0..3 * 2 * 3).map(|i| (i * 11) as u8).collect();
    image::RgbImage::from_raw(3, 2, rgb).unwrap().write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png).unwrap();
    format!("data:image/png;base64,{}", base64::engine::general_purpose::STANDARD.encode(&png))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn png_round_trip() {
        let mut png = Vec::new();
        let rgb: Vec<u8> = (0..4 * 3 * 3).map(|i| (i * 7) as u8).collect();
        image::RgbImage::from_raw(4, 3, rgb.clone()).unwrap().write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png).unwrap();
        assert_eq!(decode(&png).unwrap(), Image::new(4, 3, rgb.clone()).unwrap());
        let url = format!("data:image/png;base64,{}", base64::engine::general_purpose::STANDARD.encode(&png));
        assert_eq!(from_data_url(&url).unwrap().rgb, rgb);
        assert!(from_data_url("data:image/png,abc").is_err());
        assert!(from_data_url("/etc/passwd").unwrap_err().contains("not a data URL"));
    }
}
