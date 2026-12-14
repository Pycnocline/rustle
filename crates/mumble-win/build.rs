fn main() {
    println!("cargo:rerun-if-changed=ui/app.slint");
    let config = slint_build::CompilerConfiguration::new().with_style("fluent-light".to_owned());
    slint_build::compile_with_config("ui/app.slint", config)
        .expect("failed to compile Slint UI (ui/app.slint)");
}
