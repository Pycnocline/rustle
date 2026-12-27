use std::fs;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::AtomicBool;

use mumble_core::{
    ConfigTseDevice, extract_zip_entry, has_voxlock_model_pair, sha256_hex, tse_runtime_dir,
    tse_runtime_lib_path, tse_voxlock_model_dir, voiceprint_ref_wav_path,
};

use crate::update_check::{download_https_bytes_cancellable, parse_https_url};

pub const VOXLOCK_REVISION: &str = "2413b292bc2c337bfc19a9802aaf3e011e68e9c4";
pub const ORT_DML_VERSION: &str = "1.24.4";
pub const ORT_DML_NUPKG_NAME: &str = "microsoft.ml.onnxruntime.directml.1.24.4.nupkg";
pub const ORT_DML_NUPKG_SIZE: u64 = 12_458_649;
pub const ORT_DML_NUPKG_SHA256: &str =
    "57e9f11b73437bef7a309496135d4c1f96b1a8e9ddba60013fa27bfc1d788681";

const MAX_IMPORT_BYTES: usize = 96 * 1024 * 1024;
const MAX_DOWNLOAD_BYTES: usize = 96 * 1024 * 1024;

#[derive(Debug, Clone, Copy)]
struct PinnedAsset {
    filename: &'static str,
    zip_entry: Option<&'static str>,
    size: u64,
    sha256: &'static str,
    is_runtime: bool,
}

const RUNTIME_DLLS: [PinnedAsset; 2] = [
    PinnedAsset {
        filename: "onnxruntime.dll",
        zip_entry: Some("runtimes/win-x64/native/onnxruntime.dll"),
        size: 17_328_152,
        sha256: "e7eedec6a6f26dc39dc948276a75ef6d2bee3fff944d874ceed0bbd3b97bff40",
        is_runtime: true,
    },
    PinnedAsset {
        filename: "onnxruntime_providers_shared.dll",
        zip_entry: Some("runtimes/win-x64/native/onnxruntime_providers_shared.dll"),
        size: 22_040,
        sha256: "265c8daf29637cb259cac8be9f08f2cd45f3883f0f0e4949cbfddd5b4cbec3b6",
        is_runtime: true,
    },
];

const MODEL_INT8: [PinnedAsset; 2] = [
    PinnedAsset {
        filename: "enroll.onnx",
        zip_entry: None,
        size: 21_023_799,
        sha256: "81f305c9b7a32f13d1401f53bb4c6301826a607c9e807e60912f36ef1b9fae29",
        is_runtime: false,
    },
    PinnedAsset {
        filename: "chunk_int8.onnx",
        zip_entry: None,
        size: 56_560_589,
        sha256: "c50ffdc8d723fd4f91cb08889f3d0143491f95967b705f35c444a0b4afe88172",
        is_runtime: false,
    },
];

const MODEL_FP16: [PinnedAsset; 2] = [
    PinnedAsset {
        filename: "enroll_fp16.onnx",
        zip_entry: None,
        size: 10_893_975,
        sha256: "96515a725cf0466450a41c565887a07e8c0fb0c89f6bbfbc01214433029a2f6c",
        is_runtime: false,
    },
    PinnedAsset {
        filename: "chunk_fp16.onnx",
        zip_entry: None,
        size: 38_947_947,
        sha256: "c4850d3bff7cacfed360ef4708a448ced1b6bf0eb43aff06e764099c9db02e3b",
        is_runtime: false,
    },
];

fn all_known_files() -> impl Iterator<Item = PinnedAsset> {
    RUNTIME_DLLS
        .into_iter()
        .chain(MODEL_INT8)
        .chain(MODEL_FP16)
}

fn target_path_for(config_dir: &Path, asset: PinnedAsset) -> PathBuf {
    if asset.is_runtime {
        tse_runtime_dir(config_dir).join(asset.filename)
    } else {
        tse_voxlock_model_dir(config_dir).join(asset.filename)
    }
}

fn write_file_atomic(target: &Path, bytes: &[u8]) -> Result<(), String> {
    if let Some(parent) = target.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("failed to create directory '{}': {e}", parent.display()))?;
    }
    let tmp = target.with_extension(format!(
        "{}.tmp",
        target
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("bin")
    ));
    fs::write(&tmp, bytes)
        .map_err(|e| format!("failed to write temp file '{}': {e}", tmp.display()))?;
    fs::rename(&tmp, target).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        format!("failed to commit '{}': {e}", target.display())
    })
}

fn normalized_mirror_base(custom_mirror: &str) -> Option<String> {
    let trimmed = custom_mirror.trim().trim_end_matches('/');
    if trimmed.is_empty() {
        return None;
    }
    parse_https_url(trimmed).ok()?;
    Some(trimmed.to_owned())
}

pub fn build_model_candidate_urls(filename: &str, custom_mirror: &str) -> Vec<String> {
    let mut urls = Vec::with_capacity(3);
    if let Some(base) = normalized_mirror_base(custom_mirror) {
        urls.push(format!("{base}/{filename}"));
    }
    urls.push(format!(
        "https://hf-mirror.com/arbazsiddiqui/voxlock/resolve/{VOXLOCK_REVISION}/onnx/v2/{filename}"
    ));
    urls.push(format!(
        "https://huggingface.co/arbazsiddiqui/voxlock/resolve/{VOXLOCK_REVISION}/onnx/v2/{filename}"
    ));
    urls
}

pub fn build_runtime_candidate_urls(custom_mirror: &str) -> Vec<String> {
    let mut urls = Vec::with_capacity(3);
    if let Some(base) = normalized_mirror_base(custom_mirror) {
        urls.push(format!("{base}/{ORT_DML_NUPKG_NAME}"));
    }
    urls.push(format!(
        "https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime.directml/{ORT_DML_VERSION}/{ORT_DML_NUPKG_NAME}"
    ));
    urls.push(format!(
        "https://mirrors.huaweicloud.com/repository/nuget/v3-flatcontainer/microsoft.ml.onnxruntime.directml/{ORT_DML_VERSION}/{ORT_DML_NUPKG_NAME}"
    ));
    urls
}

fn mirror_host_of(url: &str) -> String {
    parse_https_url(url)
        .map(|(h, _, _)| h)
        .unwrap_or_else(|_| "https".to_owned())
}

pub fn system_directml_supported() -> bool {
    static CACHED: OnceLock<bool> = OnceLock::new();
    *CACHED.get_or_init(|| {
        #[cfg(windows)]
        {
            use windows::Win32::System::LibraryLoader::LoadLibraryW;
            use windows::core::PCWSTR;
            let wide: Vec<u16> = "DirectML.dll".encode_utf16().chain(Some(0)).collect();
            unsafe { LoadLibraryW(PCWSTR(wide.as_ptr())).is_ok() }
        }
        #[cfg(not(windows))]
        {
            false
        }
    })
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TseAssetInventory {
    pub runtime_installed: bool,
    pub int8_installed: bool,
    pub fp16_installed: bool,
    pub ref_wav_installed: bool,
    pub directml_supported: bool,
}

impl TseAssetInventory {
    pub fn is_ready_for_device(&self, device: ConfigTseDevice) -> bool {
        if !self.runtime_installed {
            return false;
        }
        match device {
            ConfigTseDevice::Auto => self.int8_installed || self.fp16_installed,
            ConfigTseDevice::CpuInt8 => self.int8_installed,
            ConfigTseDevice::DirectMlFp16 => self.fp16_installed,
        }
    }

    pub fn recommended_pack_is_fp16(&self, device: ConfigTseDevice) -> bool {
        match device {
            ConfigTseDevice::DirectMlFp16 => true,
            ConfigTseDevice::CpuInt8 => false,
            ConfigTseDevice::Auto => self.directml_supported,
        }
    }
}

fn file_non_empty(path: &Path) -> bool {
    fs::metadata(path).is_ok_and(|m| m.is_file() && m.len() > 0)
}

pub fn inspect_tse_inventory(config_dir: &Path) -> TseAssetInventory {
    let model_dir = tse_voxlock_model_dir(config_dir);
    let runtime_installed = file_non_empty(&tse_runtime_lib_path(config_dir));
    let int8_installed = has_voxlock_model_pair(&model_dir, ConfigTseDevice::CpuInt8);
    let fp16_installed = has_voxlock_model_pair(&model_dir, ConfigTseDevice::DirectMlFp16);
    let ref_wav_installed = file_non_empty(&voiceprint_ref_wav_path(config_dir));
    TseAssetInventory {
        runtime_installed,
        int8_installed,
        fp16_installed,
        ref_wav_installed,
        directml_supported: system_directml_supported(),
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TseDownloadProgress {
    Starting {
        item_label: String,
        mirror_host: String,
    },
    Downloading {
        item_label: String,
        mirror_host: String,
        downloaded: u64,
        total: u64,
        overall_pct: u8,
    },
    Verifying {
        item_label: String,
    },
    Extracting {
        item_label: String,
    },
}

struct MirrorDownloadSpec<'a> {
    item_label: &'a str,
    expected_size: u64,
    expected_sha256: &'a str,
    base_bytes: u64,
    total_plan_bytes: u64,
}

fn download_with_mirrors(
    spec: &MirrorDownloadSpec<'_>,
    urls: &[String],
    cancel: &AtomicBool,
    on_progress: &mut impl FnMut(TseDownloadProgress),
) -> Result<Vec<u8>, String> {
    let mut last_err = String::new();
    for url in urls {
        let host = mirror_host_of(url);
        on_progress(TseDownloadProgress::Starting {
            item_label: spec.item_label.to_owned(),
            mirror_host: host.clone(),
        });
        let res = download_https_bytes_cancellable(
            url,
            "application/octet-stream",
            spec.expected_size,
            MAX_DOWNLOAD_BYTES,
            Some(cancel),
            |downloaded, total| {
                let done_all = spec.base_bytes.saturating_add(downloaded);
                let pct = done_all
                    .saturating_mul(100)
                    .checked_div(spec.total_plan_bytes)
                    .or_else(|| downloaded.saturating_mul(100).checked_div(total))
                    .unwrap_or(0)
                    .min(99) as u8;
                on_progress(TseDownloadProgress::Downloading {
                    item_label: spec.item_label.to_owned(),
                    mirror_host: host.clone(),
                    downloaded,
                    total,
                    overall_pct: pct,
                });
            },
        );
        match res {
            Ok(bytes) => {
                on_progress(TseDownloadProgress::Verifying {
                    item_label: spec.item_label.to_owned(),
                });
                let actual = sha256_hex(&bytes);
                if actual == spec.expected_sha256 {
                    return Ok(bytes);
                }
                last_err = format!("{} SHA-256 mismatch from {host}", spec.item_label);
            }
            Err(err) if err == "cancelled" => return Err(err),
            Err(err) => {
                last_err = format!("{host}: {err}");
            }
        }
    }
    Err(format!("failed to download {} ({last_err})", spec.item_label))
}

fn extract_and_install_ort_nupkg(config_dir: &Path, nupkg_bytes: &[u8]) -> Result<Vec<String>, String> {
    let mut installed = Vec::new();
    for dll in RUNTIME_DLLS {
        let entry = dll.zip_entry.unwrap_or(dll.filename);
        let bytes = extract_zip_entry(nupkg_bytes, entry, MAX_IMPORT_BYTES)?;
        let actual = sha256_hex(&bytes);
        if actual != dll.sha256 {
            return Err(format!("{} SHA-256 mismatch", dll.filename));
        }
        write_file_atomic(&target_path_for(config_dir, dll), &bytes)?;
        installed.push(dll.filename.to_owned());
    }
    Ok(installed)
}

pub fn download_missing_tse_assets(
    config_dir: &Path,
    device: ConfigTseDevice,
    custom_mirror: &str,
    cancel: &AtomicBool,
    mut on_progress: impl FnMut(TseDownloadProgress),
) -> Result<TseAssetInventory, String> {
    let inv = inspect_tse_inventory(config_dir);
    let want_fp16 = inv.recommended_pack_is_fp16(device);
    let model_pack = if want_fp16 { &MODEL_FP16 } else { &MODEL_INT8 };
    let model_dir = tse_voxlock_model_dir(config_dir);

    let need_runtime = !inv.runtime_installed;
    let missing_models: Vec<PinnedAsset> = model_pack
        .iter()
        .copied()
        .filter(|m| !file_non_empty(&model_dir.join(m.filename)))
        .collect();

    let total_plan_bytes = (if need_runtime { ORT_DML_NUPKG_SIZE } else { 0 })
        + missing_models.iter().map(|m| m.size).sum::<u64>();
    let mut base_bytes = 0u64;

    if need_runtime {
        let urls = build_runtime_candidate_urls(custom_mirror);
        let spec = MirrorDownloadSpec {
            item_label: "ONNX Runtime DirectML",
            expected_size: ORT_DML_NUPKG_SIZE,
            expected_sha256: ORT_DML_NUPKG_SHA256,
            base_bytes,
            total_plan_bytes,
        };
        let nupkg = download_with_mirrors(&spec, &urls, cancel, &mut on_progress)?;
        on_progress(TseDownloadProgress::Extracting {
            item_label: "ONNX Runtime DirectML".to_owned(),
        });
        extract_and_install_ort_nupkg(config_dir, &nupkg)?;
        base_bytes = base_bytes.saturating_add(ORT_DML_NUPKG_SIZE);
    }

    for model in missing_models {
        let urls = build_model_candidate_urls(model.filename, custom_mirror);
        let spec = MirrorDownloadSpec {
            item_label: model.filename,
            expected_size: model.size,
            expected_sha256: model.sha256,
            base_bytes,
            total_plan_bytes,
        };
        let bytes = download_with_mirrors(&spec, &urls, cancel, &mut on_progress)?;
        write_file_atomic(&target_path_for(config_dir, model), &bytes)?;
        base_bytes = base_bytes.saturating_add(model.size);
    }

    Ok(inspect_tse_inventory(config_dir))
}

/// Imports a locally downloaded `.onnx`, `.dll`, `.nupkg`, or `.zip` asset file by verifying
/// pinned SHA-256 digests (works even if the file was renamed by the browser).
pub fn import_local_tse_asset(config_dir: &Path, source_path: &Path) -> Result<Vec<String>, String> {
    let meta = fs::metadata(source_path)
        .map_err(|e| format!("failed to read '{}': {e}", source_path.display()))?;
    if meta.len() == 0 || meta.len() > MAX_IMPORT_BYTES as u64 {
        return Err(format!(
            "asset file size out of range ({} bytes)",
            meta.len()
        ));
    }
    let bytes = fs::read(source_path)
        .map_err(|e| format!("failed to read '{}': {e}", source_path.display()))?;
    let digest = sha256_hex(&bytes);

    if digest == ORT_DML_NUPKG_SHA256 {
        return extract_and_install_ort_nupkg(config_dir, &bytes);
    }

    for asset in all_known_files() {
        if digest == asset.sha256 {
            write_file_atomic(&target_path_for(config_dir, asset), &bytes)?;
            return Ok(vec![asset.filename.to_owned()]);
        }
    }

    // Check if archive is a ZIP containing any pinned ORT/VoxLock entries.
    if bytes.starts_with(b"PK\x03\x04") {
        let mut installed = Vec::new();
        for asset in all_known_files() {
            let entry_name = asset.zip_entry.unwrap_or(asset.filename);
            if let Ok(entry_bytes) = extract_zip_entry(&bytes, entry_name, MAX_IMPORT_BYTES)
                && sha256_hex(&entry_bytes) == asset.sha256
            {
                write_file_atomic(&target_path_for(config_dir, asset), &entry_bytes)?;
                installed.push(asset.filename.to_owned());
            }
        }
        if !installed.is_empty() {
            return Ok(installed);
        }
    }

    Err(format!(
        "unrecognized or SHA-256 mismatched asset file (sha256: {}…)",
        &digest[..12]
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn build_model_candidate_urls_orders_custom_then_hf_mirror_then_hf() {
        let urls = build_model_candidate_urls("enroll.onnx", "https://mirror.example.cn/voxlock/");
        assert_eq!(urls.len(), 3);
        assert_eq!(urls[0], "https://mirror.example.cn/voxlock/enroll.onnx");
        assert!(urls[1].starts_with("https://hf-mirror.com/"));
        assert!(urls[2].starts_with("https://huggingface.co/"));

        // Invalid or non-HTTPS custom mirrors are ignored safely.
        let no_http = build_model_candidate_urls("enroll.onnx", "http://insecure.example.com");
        assert_eq!(no_http.len(), 2);
        assert!(no_http[0].starts_with("https://hf-mirror.com/"));
    }

    #[test]
    fn import_local_tse_asset_rejects_tampered_file() {
        let dir = std::env::temp_dir().join(format!(
            "rustle-tse-tamper-{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        let bad = dir.join("enroll.onnx");
        fs::write(&bad, b"tampered payload").unwrap();
        let err = import_local_tse_asset(&dir, &bad).unwrap_err();
        assert!(err.contains("SHA-256"), "unexpected err: {err}");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn import_local_tse_asset_installs_verified_voxlock_and_ort_files() {
        let enroll_src = Path::new("/tmp/tse_spike/models/voxlock/enroll.onnx");
        let nupkg_src = Path::new("/tmp/tse_spike/ort_dml.nupkg");
        if !(enroll_src.is_file() && nupkg_src.is_file()) {
            return;
        }
        let dir = std::env::temp_dir().join(format!(
            "rustle-tse-import-{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();

        let imported_model = import_local_tse_asset(&dir, enroll_src).expect("import enroll.onnx");
        assert_eq!(imported_model, vec!["enroll.onnx".to_owned()]);
        assert!(tse_voxlock_model_dir(&dir).join("enroll.onnx").is_file());

        let imported_rt = import_local_tse_asset(&dir, nupkg_src).expect("import ort_dml.nupkg");
        assert_eq!(
            imported_rt,
            vec![
                "onnxruntime.dll".to_owned(),
                "onnxruntime_providers_shared.dll".to_owned()
            ]
        );
        assert_eq!(
            fs::metadata(tse_runtime_dir(&dir).join("onnxruntime.dll"))
                .unwrap()
                .len(),
            17_328_152
        );
        assert_eq!(
            fs::metadata(tse_runtime_dir(&dir).join("onnxruntime_providers_shared.dll"))
                .unwrap()
                .len(),
            22_040
        );

        let _ = fs::remove_dir_all(&dir);
    }
}
