use std::io::Read;

use flate2::read::DeflateDecoder;

const EOCD_SIG: u32 = 0x0605_4b50;
const CD_SIG: u32 = 0x0201_4b50;
const LFH_SIG: u32 = 0x0403_4b50;

fn read_u16(buf: &[u8], offset: usize) -> Result<u16, String> {
    let end = offset.checked_add(2).ok_or("zip offset overflow")?;
    let bytes = buf.get(offset..end).ok_or("unexpected EOF reading zip u16")?;
    Ok(u16::from_le_bytes([bytes[0], bytes[1]]))
}

fn read_u32(buf: &[u8], offset: usize) -> Result<u32, String> {
    let end = offset.checked_add(4).ok_or("zip offset overflow")?;
    let bytes = buf.get(offset..end).ok_or("unexpected EOF reading zip u32")?;
    Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
}

fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &byte in data {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

fn basename(path: &str) -> &str {
    path.rsplit(['/', '\\']).next().unwrap_or(path)
}

/// Extracts a single file from an in-memory ZIP archive (supporting Stored and Deflate entries),
/// enforcing `max_uncompressed` to guard against zip bombs and verifying IEEE CRC-32.
pub fn extract_zip_entry(
    zip_bytes: &[u8],
    target_filename: &str,
    max_uncompressed: usize,
) -> Result<Vec<u8>, String> {
    if zip_bytes.len() < 22 {
        return Err("zip archive too small".to_owned());
    }

    let search_start = zip_bytes.len().saturating_sub(22 + 65_535);
    let mut eocd_off = None;
    for pos in (search_start..=zip_bytes.len() - 22).rev() {
        if read_u32(zip_bytes, pos)? == EOCD_SIG {
            let comment_len = read_u16(zip_bytes, pos + 20)? as usize;
            if pos + 22 + comment_len == zip_bytes.len() {
                eocd_off = Some(pos);
                break;
            }
        }
    }
    let eocd = eocd_off.ok_or("missing zip end-of-central-directory record")?;
    let entry_count = read_u16(zip_bytes, eocd + 10)? as usize;
    let cd_size = read_u32(zip_bytes, eocd + 12)? as usize;
    let cd_offset = read_u32(zip_bytes, eocd + 16)? as usize;
    let cd_end = cd_offset
        .checked_add(cd_size)
        .filter(|&e| e <= zip_bytes.len())
        .ok_or("invalid zip central directory bounds")?;

    let target_lower = target_filename.to_ascii_lowercase();
    let mut exact_match = None;
    let mut base_match = None;

    let mut cur = cd_offset;
    for _ in 0..entry_count {
        if cur >= cd_end {
            break;
        }
        if read_u32(zip_bytes, cur)? != CD_SIG {
            return Err("invalid zip central directory signature".to_owned());
        }
        let method = read_u16(zip_bytes, cur + 10)?;
        let expected_crc = read_u32(zip_bytes, cur + 16)?;
        let comp_size = read_u32(zip_bytes, cur + 20)? as usize;
        let uncomp_size = read_u32(zip_bytes, cur + 24)? as usize;
        let name_len = read_u16(zip_bytes, cur + 28)? as usize;
        let extra_len = read_u16(zip_bytes, cur + 30)? as usize;
        let comment_len = read_u16(zip_bytes, cur + 32)? as usize;
        let local_off = read_u32(zip_bytes, cur + 42)? as usize;

        let name_start = cur + 46;
        let name_end = name_start
            .checked_add(name_len)
            .filter(|&e| e <= cd_end)
            .ok_or("invalid zip entry name bounds")?;
        let name = std::str::from_utf8(&zip_bytes[name_start..name_end])
            .map_err(|_| "zip entry name is not valid UTF-8")?;

        let meta = (method, expected_crc, comp_size, uncomp_size, local_off);
        if name.eq_ignore_ascii_case(&target_lower) {
            exact_match = Some(meta);
        } else if base_match.is_none() && basename(name).eq_ignore_ascii_case(&target_lower) {
            base_match = Some(meta);
        }

        cur = name_end
            .checked_add(extra_len)
            .and_then(|v| v.checked_add(comment_len))
            .ok_or("zip entry header overflow")?;
    }

    let (method, expected_crc, comp_size, uncomp_size, local_off) = exact_match
        .or(base_match)
        .ok_or_else(|| format!("entry '{target_filename}' not found in zip archive"))?;

    if uncomp_size > max_uncompressed {
        return Err(format!(
            "entry '{target_filename}' exceeds size limit ({uncomp_size} > {max_uncompressed})"
        ));
    }

    if read_u32(zip_bytes, local_off)? != LFH_SIG {
        return Err("invalid zip local file header signature".to_owned());
    }
    let lfh_name_len = read_u16(zip_bytes, local_off + 26)? as usize;
    let lfh_extra_len = read_u16(zip_bytes, local_off + 28)? as usize;
    let data_start = local_off
        .checked_add(30)
        .and_then(|v| v.checked_add(lfh_name_len))
        .and_then(|v| v.checked_add(lfh_extra_len))
        .ok_or("zip local header offset overflow")?;
    let data_end = data_start
        .checked_add(comp_size)
        .filter(|&e| e <= zip_bytes.len())
        .ok_or("zip entry compressed data out of bounds")?;
    let comp_data = &zip_bytes[data_start..data_end];

    let out = match method {
        0 => {
            if comp_size != uncomp_size {
                return Err("stored zip entry size mismatch".to_owned());
            }
            comp_data.to_vec()
        }
        8 => {
            let cap = max_uncompressed
                .checked_add(1)
                .ok_or("zip size limit overflow")? as u64;
            let mut decoder = DeflateDecoder::new(comp_data).take(cap);
            let mut buf = Vec::with_capacity(uncomp_size.min(4 * 1024 * 1024));
            decoder
                .read_to_end(&mut buf)
                .map_err(|e| format!("deflate decode failed: {e}"))?;
            if buf.len() > max_uncompressed {
                return Err(format!(
                    "decompressed entry '{target_filename}' exceeds size limit ({max_uncompressed})"
                ));
            }
            buf
        }
        other => {
            return Err(format!("unsupported zip compression method: {other}"));
        }
    };

    if out.len() != uncomp_size {
        return Err(format!(
            "zip entry length mismatch (got {}, expected {uncomp_size})",
            out.len()
        ));
    }
    let actual_crc = crc32_ieee(&out);
    if actual_crc != expected_crc {
        return Err(format!(
            "zip entry CRC-32 mismatch (got 0x{actual_crc:08x}, expected 0x{expected_crc:08x})"
        ));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::Compression;
    use flate2::write::DeflateEncoder;
    use std::io::Write;

    fn build_zip(name: &str, payload: &[u8], deflate: bool, corrupt_crc: bool) -> Vec<u8> {
        let crc = crc32_ieee(payload) ^ if corrupt_crc { 1 } else { 0 };
        let (method, comp): (u16, Vec<u8>) = if deflate {
            let mut enc = DeflateEncoder::new(Vec::new(), Compression::default());
            enc.write_all(payload).unwrap();
            (8, enc.finish().unwrap())
        } else {
            (0, payload.to_vec())
        };
        let name_b = name.as_bytes();
        let mut out = Vec::new();
        // Local file header
        out.extend_from_slice(&LFH_SIG.to_le_bytes());
        out.extend_from_slice(&20u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&method.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&(comp.len() as u32).to_le_bytes());
        out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        out.extend_from_slice(&(name_b.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(name_b);
        out.extend_from_slice(&comp);

        let cd_off = out.len() as u32;
        // Central directory header
        out.extend_from_slice(&CD_SIG.to_le_bytes());
        out.extend_from_slice(&20u16.to_le_bytes());
        out.extend_from_slice(&20u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&method.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&(comp.len() as u32).to_le_bytes());
        out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        out.extend_from_slice(&(name_b.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(name_b);
        let cd_size = (out.len() as u32) - cd_off;

        // End of central directory
        out.extend_from_slice(&EOCD_SIG.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&cd_size.to_le_bytes());
        out.extend_from_slice(&cd_off.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out
    }

    #[test]
    fn extract_stored_and_deflated_entries() {
        let payload = b"MZrustle-test-payload-repeated-repeated-repeated-123456";
        let z_stored = build_zip("rustle.exe", payload, false, false);
        assert_eq!(extract_zip_entry(&z_stored, "rustle.exe", 1024).unwrap(), payload);

        let z_deflate = build_zip("bin/Rustle.EXE", payload, true, false);
        assert_eq!(extract_zip_entry(&z_deflate, "rustle.exe", 1024).unwrap(), payload);
    }

    #[test]
    fn rejects_crc_mismatch_missing_and_oversized() {
        let payload = b"MZ0123456789abcdef";
        let bad_crc = build_zip("rustle.exe", payload, true, true);
        assert!(extract_zip_entry(&bad_crc, "rustle.exe", 1024).unwrap_err().contains("CRC-32"));

        let valid = build_zip("other.exe", payload, false, false);
        assert!(extract_zip_entry(&valid, "rustle.exe", 1024).unwrap_err().contains("not found"));

        let big = build_zip("rustle.exe", payload, false, false);
        assert!(extract_zip_entry(&big, "rustle.exe", 8).unwrap_err().contains("size limit"));
    }
}
