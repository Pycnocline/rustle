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

/// Loads persisted client identity DER certificate/key, or generates a fresh self-signed
/// client certificate on first run so users can register on Mumble servers.
pub fn load_or_generate_identity(dir: &Path) -> Option<ClientIdentity> {
    let cert_path = dir.join("client_cert.der");
    let key_path = dir.join("client_key.der");

    if let (Ok(cert_bytes), Ok(key_bytes)) = (fs::read(&cert_path), fs::read(&key_path))
        && !cert_bytes.is_empty() && !key_bytes.is_empty() {
            return Some(ClientIdentity {
                chain: vec![CertificateDer::from(cert_bytes)],
                key: PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(key_bytes)),
            });
        }

    let generated = rcgen::generate_simple_self_signed(vec!["mumble-lite".to_owned()]).ok()?;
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
        let _ = fs::remove_dir_all(&dir);
    }
}
