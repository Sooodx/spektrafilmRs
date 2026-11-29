fn main() {
    const BRIDGE: &str = "src/photo/libraw_bridge.c";
    println!("cargo:rerun-if-changed={BRIDGE}");

    let mut libraw = pkg_config::Config::new();
    libraw.atleast_version("0.22").statik(false);
    let headers = libraw
        .cargo_metadata(false)
        .probe("libraw_r")
        .expect("install pkg-config and the LibRaw 0.22+ development package (libraw_r)");
    cc::Build::new()
        .includes(headers.include_paths)
        .file(BRIDGE)
        .compile("spektrafilm_libraw_bridge");

    // Put the shared library after the bridge that uses it in the linker arguments.
    libraw.cargo_metadata(true).probe("libraw_r").unwrap();
}
