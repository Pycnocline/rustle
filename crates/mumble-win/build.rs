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
        let res_obj = out_dir.join("rustle_res.o");
        let windres = if std::process::Command::new("x86_64-w64-mingw32-windres")
            .arg("--version")
            .output()
            .is_ok()
        {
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

    let config = slint_build::CompilerConfiguration::new()
        .with_style("fluent".to_owned())
        .embed_resources(slint_build::EmbedResourcesKind::EmbedFiles);
    slint_build::compile_with_config("ui/app.slint", config)
        .expect("failed to compile Slint UI (ui/app.slint)");
}
