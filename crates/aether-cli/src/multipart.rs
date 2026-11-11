//! `multipart/form-data` bodies (RFC 7578), as OpenAI's audio endpoints
//! receive them: parts separated by `--BOUNDARY` lines, each with its
//! headers (`Content-Disposition: form-data; name="file";
//! filename="a.wav"`), an empty line, then its bytes up to the CRLF before
//! the next boundary.

/// One part: its field name, the file name if it is a file, its bytes.
#[derive(Debug, PartialEq)]
pub struct Part {
    pub name: String,
    pub filename: Option<String>,
    pub data: Vec<u8>,
}

/// The boundary of a `Content-Type: multipart/form-data; boundary=...`
/// value (quoted or not).
pub fn boundary(content_type: &str) -> Option<String> {
    let (kind, params) = content_type.split_once(';')?;
    if !kind.trim().eq_ignore_ascii_case("multipart/form-data") {
        return None;
    }
    params.split(';').find_map(|p| {
        let (k, v) = p.split_once('=')?;
        k.trim().eq_ignore_ascii_case("boundary").then(|| v.trim().trim_matches('"').to_string())
    })
}

fn find(hay: &[u8], needle: &[u8], from: usize) -> Option<usize> {
    hay.get(from..)?.windows(needle.len()).position(|w| w == needle).map(|i| i + from)
}

/// A parameter of a `Content-Disposition` value: `name="file"` → `file`.
fn param(value: &str, key: &str) -> Option<String> {
    value.split(';').map(str::trim).find_map(|p| {
        let (k, v) = p.split_once('=')?;
        k.trim().eq_ignore_ascii_case(key).then(|| v.trim().trim_matches('"').to_string())
    })
}

/// The body's parts, in order.
pub fn parse(body: &[u8], boundary: &str) -> Result<Vec<Part>, String> {
    let delim = format!("--{boundary}").into_bytes();
    let next_delim = format!("\r\n--{boundary}").into_bytes();
    let mut at = find(body, &delim, 0).ok_or("no multipart boundary in the body")? + delim.len();
    let mut parts = Vec::new();
    loop {
        // After a boundary: `--` ends the body, else CRLF and a part.
        if body.get(at..at + 2) == Some(b"--") {
            return Ok(parts);
        }
        if body.get(at..at + 2) != Some(b"\r\n") {
            return Err("a multipart boundary not followed by a line break".into());
        }
        at += 2;
        let head_end = find(body, b"\r\n\r\n", at).ok_or("a multipart part without the empty line after its headers")?;
        let head = std::str::from_utf8(&body[at..head_end]).map_err(|_| "multipart headers that are not UTF-8")?;
        let disposition = head
            .split("\r\n")
            .find_map(|l| l.split_once(':').filter(|(k, _)| k.trim().eq_ignore_ascii_case("content-disposition")).map(|(_, v)| v.to_string()))
            .ok_or("a multipart part without Content-Disposition")?;
        let name = param(&disposition, "name").ok_or("a multipart part without a name")?;
        let data_start = head_end + 4;
        let end = find(body, &next_delim, data_start).ok_or("a multipart part without its closing boundary")?;
        parts.push(Part { name, filename: param(&disposition, "filename"), data: body[data_start..end].to_vec() });
        at = end + next_delim.len();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A body as curl writes it for `-F file=@a.wav -F language=en`.
    #[test]
    fn reads_curl_form_bodies() {
        let ct = "multipart/form-data; boundary=------------------------abc123";
        let b = boundary(ct).unwrap();
        assert_eq!(b, "------------------------abc123");
        let mut body = Vec::new();
        body.extend(format!("--{b}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\nContent-Type: audio/wav\r\n\r\n").as_bytes());
        body.extend([0u8, 1, 2, b'\r', b'\n', b'-', b'-', 3]);
        body.extend(format!("\r\n--{b}\r\nContent-Disposition: form-data; name=\"language\"\r\n\r\nen\r\n--{b}--\r\n").as_bytes());
        let parts = parse(&body, &b).unwrap();
        assert_eq!(
            parts,
            vec![
                Part { name: "file".into(), filename: Some("a.wav".into()), data: vec![0, 1, 2, b'\r', b'\n', b'-', b'-', 3] },
                Part { name: "language".into(), filename: None, data: b"en".to_vec() },
            ]
        );
        assert_eq!(boundary("multipart/form-data; boundary=\"q q\"").as_deref(), Some("q q"));
        assert_eq!(boundary("application/json"), None);
        assert!(parse(b"no boundary here", "x").is_err());
        assert!(parse(b"--x\r\nContent-Disposition: form-data; name=\"a\"\r\n\r\nunterminated", "x").is_err());
    }
}
