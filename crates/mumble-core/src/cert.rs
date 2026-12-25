use std::fs;
use std::path::Path;

use mumble_client_protocol::pki_types::{CertificateDer, PrivateKeyDer, PrivatePkcs8KeyDer};
use mumble_client_protocol::{ClientIdentity, ServerCert};

use crate::config::{AppConfig, PinnedCert};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TofuReason {
    FirstConnect,
    FingerprintMismatch {
        expected_sha256: String,
        expected_sha1: String,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TofuPrompt {
    pub id: u64,
    pub host: String,
    pub port: u16,
    pub sha256_hex: String,
    pub sha1_hex: String,
    pub issuer: String,
    pub valid_from: String,
    pub valid_until: String,
    pub reason: TofuReason,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TofuDecision {
    TrustAndPin,
    TrustOnce,
    Reject,
}

pub enum TofuCheckResult {
    Trusted,
    NeedsPrompt(Box<TofuPrompt>),
}

pub fn check_tofu(
    cfg: &AppConfig,
    prompt_id: u64,
    host: &str,
    port: u16,
    cert: &ServerCert,
) -> TofuCheckResult {
    let key = AppConfig::cert_key(host, port);
    match cfg.known_certs.get(&key) {
        Some(pinned) if pinned.sha256_hex == cert.sha256_hex => TofuCheckResult::Trusted,
        Some(pinned) => TofuCheckResult::NeedsPrompt(Box::new(TofuPrompt {
            id: prompt_id,
            host: host.to_owned(),
            port,
            sha256_hex: cert.sha256_hex.clone(),
            sha1_hex: cert.sha1_hex.clone(),
            issuer: cert.issuer.clone().unwrap_or_else(|| "Unknown".to_owned()),
            valid_from: cert.valid_from.clone().unwrap_or_default(),
            valid_until: cert.valid_until.clone().unwrap_or_default(),
            reason: TofuReason::FingerprintMismatch {
                expected_sha256: pinned.sha256_hex.clone(),
                expected_sha1: pinned.sha1_hex.clone(),
            },
        })),
        None => TofuCheckResult::NeedsPrompt(Box::new(TofuPrompt {
            id: prompt_id,
            host: host.to_owned(),
            port,
            sha256_hex: cert.sha256_hex.clone(),
            sha1_hex: cert.sha1_hex.clone(),
            issuer: cert.issuer.clone().unwrap_or_else(|| "Unknown".to_owned()),
            valid_from: cert.valid_from.clone().unwrap_or_default(),
            valid_until: cert.valid_until.clone().unwrap_or_default(),
            reason: TofuReason::FirstConnect,
        })),
    }
}

pub fn pinned_from_cert(cert: &ServerCert) -> PinnedCert {
    PinnedCert {
        sha256_hex: cert.sha256_hex.clone(),
        sha1_hex: cert.sha1_hex.clone(),
        issuer: cert.issuer.clone(),
    }
}

fn is_valid_der_sequence(bytes: &[u8]) -> bool {
    if bytes.len() < 16 || bytes[0] != 0x30 {
        return false;
    }
    let len_byte = bytes[1];
    let (hdr_len, body_len) = if len_byte < 0x80 {
        (2usize, usize::from(len_byte))
    } else if len_byte == 0x81 && bytes.len() >= 3 {
        (3usize, usize::from(bytes[2]))
    } else if len_byte == 0x82 && bytes.len() >= 4 {
        (4usize, usize::from(u16::from_be_bytes([bytes[2], bytes[3]])))
    } else {
        return false;
    };
    hdr_len.checked_add(body_len) == Some(bytes.len())
}

/// Loads persisted client identity DER certificate/key, or generates a fresh self-signed
/// client certificate on first run so users can register on Mumble servers.
pub fn load_or_generate_identity(dir: &Path) -> Option<ClientIdentity> {
    let cert_path = dir.join("client_cert.der");
    let key_path = dir.join("client_key.der");

    if let (Ok(cert_bytes), Ok(key_bytes)) = (fs::read(&cert_path), fs::read(&key_path))
        && is_valid_der_sequence(&cert_bytes)
        && is_valid_der_sequence(&key_bytes)
    {
        return Some(ClientIdentity {
            chain: vec![CertificateDer::from(cert_bytes)],
            key: PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(key_bytes)),
        });
    }

    let generated = rcgen::generate_simple_self_signed(vec!["rustle".to_owned()]).ok()?;
    let cert_der = generated.cert.der().to_vec();
    let key_der = generated.signing_key.serialize_der();

    if fs::create_dir_all(dir).is_ok() {
        let _ = fs::write(&cert_path, &cert_der);
        let _ = fs::write(&key_path, &key_der);
    }

    Some(ClientIdentity {
        chain: vec![CertificateDer::from(cert_der)],
        key: PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(key_der)),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn generates_and_reloads_client_identity() {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("mumble_lite_id_test_{nonce}"));
        let id1 = load_or_generate_identity(&dir).expect("should generate identity");
        let id2 = load_or_generate_identity(&dir).expect("should reload identity");
        assert_eq!(id1.chain[0].as_ref(), id2.chain[0].as_ref());

        // Corrupt certificate DER and delete key -> inspect & load regenerate a valid identity
        fs::write(dir.join("client_cert.der"), [0x30u8, 0x82, 0x05, 0x00, 0x01]).unwrap();
        let _ = fs::remove_file(dir.join("client_key.der"));
        let summary = inspect_client_identity(&dir).expect("regenerates valid identity");
        assert!(summary.bytes > 32);
        let id3 = load_or_generate_identity(&dir).expect("reloads regenerated identity");
        assert_ne!(id1.chain[0].as_ref(), id3.chain[0].as_ref());
        let _ = fs::remove_dir_all(&dir);
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClientCertSummary {
    pub exists: bool,
    pub cert_path: String,
    pub sha1_hex: String,
    pub sha256_hex: String,
    pub bytes: usize,
}

pub(crate) fn sha256_digest(data: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];

    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded = Vec::with_capacity(data.len() + 64 + 8);
    padded.extend_from_slice(data);
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    for block in padded.as_chunks::<64>().0 {
        let mut w = [0u32; 64];
        for (i, chunk) in block.as_chunks::<4>().0.iter().enumerate() {
            w[i] = u32::from_be_bytes(*chunk);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        for (slot, delta) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *slot = slot.wrapping_add(delta);
        }
    }

    let mut out = [0u8; 32];
    for (i, word) in h.iter().enumerate() {
        out[i * 4..(i + 1) * 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

/// Computes the lowercase 64-character hexadecimal SHA-256 digest of `data`.
pub fn sha256_hex(data: &[u8]) -> String {
    let digest = sha256_digest(data);
    let mut out = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(out, "{b:02x}");
    }
    out
}

fn format_colon_hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len().saturating_mul(3));
    for (idx, b) in bytes.iter().enumerate() {
        if idx > 0 {
            out.push(':');
        }
        use std::fmt::Write as _;
        let _ = write!(out, "{b:02X}");
    }
    out
}

fn colon_from_compact_hex(hex_str: &str) -> String {
    let clean: Vec<u8> = hex_str.bytes().filter(|b| b.is_ascii_hexdigit()).collect();
    let mut out = String::with_capacity(clean.len() * 3 / 2);
    for (idx, pair) in clean.as_chunks::<2>().0.iter().enumerate() {
        if idx > 0 {
            out.push(':');
        }
        out.push((pair[0] as char).to_ascii_uppercase());
        out.push((pair[1] as char).to_ascii_uppercase());
    }
    out
}

/// Inspects the local client TLS certificate (`client_cert.der`), generating it on demand if absent.
pub fn inspect_client_identity(config_dir: &std::path::Path) -> Option<ClientCertSummary> {
    let cert_path = config_dir.join("client_cert.der");
    let key_path = config_dir.join("client_key.der");
    let valid_pair = std::fs::read(&cert_path)
        .ok()
        .is_some_and(|b| is_valid_der_sequence(&b))
        && std::fs::read(&key_path)
            .ok()
            .is_some_and(|b| is_valid_der_sequence(&b));
    if !valid_pair {
        let _ = load_or_generate_identity(config_dir)?;
    }
    let der = std::fs::read(&cert_path).ok()?;
    let sha1_raw = mumble_client_protocol::cert_hash(&der);
    let sha256_bytes = sha256_digest(&der);
    Some(ClientCertSummary {
        exists: true,
        cert_path: cert_path.display().to_string(),
        sha1_hex: colon_from_compact_hex(&sha1_raw),
        sha256_hex: format_colon_hex(&sha256_bytes),
        bytes: der.len(),
    })
}

/// Removes the persisted client certificate and private key, then regenerates a fresh Ed25519/ECDSA identity.
pub fn regenerate_client_identity(config_dir: &std::path::Path) -> Result<ClientCertSummary, String> {
    std::fs::create_dir_all(config_dir).map_err(|e| format!("failed to create config dir: {e}"))?;
    let cert_path = config_dir.join("client_cert.der");
    let key_path = config_dir.join("client_key.der");
    if cert_path.exists() {
        std::fs::remove_file(&cert_path).map_err(|e| format!("failed to remove old cert: {e}"))?;
    }
    if key_path.exists() {
        std::fs::remove_file(&key_path).map_err(|e| format!("failed to remove old key: {e}"))?;
    }
    let _ = load_or_generate_identity(config_dir)
        .ok_or_else(|| "failed to generate new client identity".to_owned())?;
    inspect_client_identity(config_dir)
        .ok_or_else(|| "generated certificate could not be read".to_owned())
}

#[cfg(test)]
mod client_cert_tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn sha256_matches_nist_abc_vector() {
        let digest = sha256_digest(b"abc");
        let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(
            hex,
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn inspect_and_regenerate_identity_produces_new_fingerprint() {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("mumble_cert_test_{nonce}"));
        let first = inspect_client_identity(&dir).expect("initial client identity");
        assert!(first.exists);
        assert!(first.bytes > 100);
        assert_eq!(first.sha256_hex.split(':').count(), 32);
        assert_eq!(first.sha1_hex.split(':').count(), 20);

        let second = regenerate_client_identity(&dir).expect("regenerated client identity");
        assert!(second.exists);
        assert_ne!(first.sha256_hex, second.sha256_hex);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
