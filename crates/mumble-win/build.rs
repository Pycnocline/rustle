fn main() {
    println!("cargo:rerun-if-changed=ui");
    println!("cargo:rerun-if-changed=ui/icons");
    println!("cargo:rerun-if-changed=ui/icons/solid");
    println!("cargo:rerun-if-changed=assets/rustle.ico");
    println!("cargo:rerun-if-changed=assets/rustle.rc");
    if let Ok(entries) = std::fs::read_dir("ui") {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) == Some("slint") {
                println!("cargo:rerun-if-changed={}", path.display());
            }
        }
    }

    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
        let out_dir = std::path::PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR unset"));
        let target_env = std::env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();
        if target_env == "msvc" {
            let res_file = out_dir.join("rustle.res");
            if let Some(rc_exe) = find_msvc_rc_exe() {
                let status = std::process::Command::new(&rc_exe)
                    .args(["/nologo", "/I", "assets", "/fo"])
                    .arg(&res_file)
                    .arg("assets/rustle.rc")
                    .status()
                    .unwrap_or_else(|e| panic!("failed to invoke {} for assets/rustle.rc: {e}", rc_exe.display()));
                assert!(status.success(), "rc.exe failed with status {status}");
                println!("cargo:rustc-link-arg-bin=rustle={}", res_file.display());
            } else if command_available("llvm-rc", &["--version"]) {
                let status = std::process::Command::new("llvm-rc")
                    .args(["/I", "assets", "/fo"])
                    .arg(&res_file)
                    .arg("assets/rustle.rc")
                    .status()
                    .expect("failed to invoke llvm-rc for assets/rustle.rc");
                assert!(status.success(), "llvm-rc failed with status {status}");
                println!("cargo:rustc-link-arg-bin=rustle={}", res_file.display());
            } else {
                let res_obj = out_dir.join("rustle_res.o");
                let status = std::process::Command::new("windres")
                    .args(["-c", "65001", "-I", "assets", "-O", "coff", "-i", "assets/rustle.rc", "-o"])
                    .arg(&res_obj)
                    .status()
                    .expect("failed to invoke rc.exe, llvm-rc, or windres for assets/rustle.rc");
                assert!(status.success(), "windres failed with status {status}");
                println!("cargo:rustc-link-arg-bin=rustle={}", res_obj.display());
            }
        } else {
            let res_obj = out_dir.join("rustle_res.o");
            let windres = if command_available("x86_64-w64-mingw32-windres", &["--version"]) {
                "x86_64-w64-mingw32-windres"
            } else {
                "windres"
            };
            let status = std::process::Command::new(windres)
                .args(["-c", "65001", "-I", "assets", "-O", "coff", "-i", "assets/rustle.rc", "-o"])
                .arg(&res_obj)
                .status()
                .expect("failed to invoke windres for assets/rustle.rc");
            assert!(status.success(), "windres failed with status {status}");
            println!("cargo:rustc-link-arg-bin=rustle={}", res_obj.display());
        }
    }

    let config = slint_build::CompilerConfiguration::new()
        .with_style("fluent".to_owned())
        .embed_resources(slint_build::EmbedResourcesKind::EmbedFiles);
    slint_build::compile_with_config("ui/app.slint", config)
        .expect("failed to compile Slint UI (ui/app.slint)");
}

fn command_available(cmd: &str, args: &[&str]) -> bool {
    std::process::Command::new(cmd)
        .args(args)
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

fn find_msvc_rc_exe() -> Option<std::path::PathBuf> {
    if let Some(path_var) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path_var) {
            let candidate = dir.join("rc.exe");
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    let mut kit_roots = Vec::new();
    if let Some(sdk_dir) = std::env::var_os("WindowsSdkDir") {
        kit_roots.push(std::path::PathBuf::from(sdk_dir).join("bin"));
    }
    kit_roots.push(std::path::PathBuf::from(
        r"C:\Program Files (x86)\Windows Kits\10\bin",
    ));
    for root in kit_roots {
        let Ok(entries) = std::fs::read_dir(&root) else {
            continue;
        };
        let mut versions: Vec<(Vec<u32>, std::path::PathBuf)> = Vec::new();
        for entry in entries.flatten() {
            let name = entry.file_name();
            let name_str = name.to_string_lossy();
            let parts: Vec<u32> = name_str
                .split('.')
                .filter_map(|p| p.parse::<u32>().ok())
                .collect();
            if parts.is_empty() {
                continue;
            }
            let candidate = entry.path().join("x64").join("rc.exe");
            if candidate.is_file() {
                versions.push((parts, candidate));
            }
        }
        versions.sort_by(|a, b| b.0.cmp(&a.0));
        if let Some((_, best)) = versions.into_iter().next() {
            return Some(best);
        }
    }
    None
}
