fn main() {
    println!("cargo:rerun-if-changed=ui");
    if let Ok(entries) = std::fs::read_dir("ui") {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) == Some("slint") {
                println!("cargo:rerun-if-changed={}", path.display());
            }
        }
    }
    let config = slint_build::CompilerConfiguration::new().with_style("fluent-light".to_owned());
    slint_build::compile_with_config("ui/app.slint", config)
        .expect("failed to compile Slint UI (ui/app.slint)");
}
