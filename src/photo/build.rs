use std::{
    env,
    path::{Path, PathBuf},
};

const BRIDGE: &str = "src/photo/libraw_bridge.c";

struct ManualLibRaw {
    include_paths: Vec<PathBuf>,
    lib_dir: PathBuf,
    lib_name: String,
    is_static: bool,
}

fn main() {
    println!("cargo:rerun-if-changed={BRIDGE}");
    for var in [
        "LIBRAW_DIR",
        "LIBRAW_INCLUDE_DIR",
        "LIBRAW_LIB_DIR",
        "LIBRAW_LIB_NAME",
        "LIBRAW_STATIC",
        "VCPKG_ROOT",
        "VCPKG_INSTALLED_DIR",
        "VCPKG_TARGET_TRIPLET",
    ] {
        println!("cargo:rerun-if-env-changed={var}");
    }

    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let target_env = env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();
    let target_arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let is_windows = target_os == "windows";
    let is_msvc = target_env == "msvc";

    if let Some(libraw) = find_manual_libraw(is_windows, is_msvc, &target_arch) {
        let mut build = cc::Build::new();
        build
            .std("c11")
            .includes(&libraw.include_paths)
            .file(BRIDGE);
        if is_windows && libraw.is_static {
            build.define("LIBRAW_NODLL", None);
        }
        build.compile("spektrafilm_libraw_bridge");

        // Put LibRaw after the bridge that uses it in the linker arguments.
        println!(
            "cargo:rustc-link-search=native={}",
            libraw.lib_dir.display()
        );
        if libraw.is_static {
            println!("cargo:rustc-link-lib=static={}", libraw.lib_name);
            if is_windows {
                println!("cargo:rustc-link-lib=ws2_32");
            }
        } else {
            println!("cargo:rustc-link-lib={}", libraw.lib_name);
        }
        return;
    }

    let mut libraw = pkg_config::Config::new();
    libraw.atleast_version("0.22").statik(false);
    let headers = libraw.cargo_metadata(false).probe("libraw_r").unwrap_or_else(|err| {
        if is_windows {
            panic!(
                "could not locate LibRaw 0.22+ via LIBRAW_DIR, vcpkg, or pkg-config ({err}); \
                 install libraw with vcpkg or set LIBRAW_DIR (or LIBRAW_INCLUDE_DIR and LIBRAW_LIB_DIR)"
            );
        }
        panic!(
            "install pkg-config and the LibRaw 0.22+ development package (libraw_r), \
             or set LIBRAW_DIR ({err})"
        );
    });
    cc::Build::new()
        .std("c11")
        .includes(headers.include_paths)
        .file(BRIDGE)
        .compile("spektrafilm_libraw_bridge");

    // Put the shared library after the bridge that uses it in the linker arguments.
    libraw.cargo_metadata(true).probe("libraw_r").unwrap();
}

fn find_manual_libraw(is_windows: bool, is_msvc: bool, target_arch: &str) -> Option<ManualLibRaw> {
    let explicit_dir = env_path("LIBRAW_DIR");
    let explicit_include = env_path("LIBRAW_INCLUDE_DIR");
    let explicit_lib = env_path("LIBRAW_LIB_DIR");

    if explicit_dir.is_some() || explicit_include.is_some() || explicit_lib.is_some() {
        let root = explicit_dir.as_deref();
        let include_dir = explicit_include
            .or_else(|| root.map(|dir| dir.join("include")))
            .expect("LIBRAW_INCLUDE_DIR or LIBRAW_DIR must be set");
        let lib_dir = explicit_lib
            .or_else(|| root.map(|dir| dir.join("lib")))
            .expect("LIBRAW_LIB_DIR or LIBRAW_DIR must be set");
        return Some(
            resolve_prefix(&include_dir, &lib_dir, is_windows, is_msvc).unwrap_or_else(|err| {
                panic!("invalid LibRaw environment configuration: {err}");
            }),
        );
    }

    if is_windows {
        for prefix in vcpkg_prefixes(target_arch) {
            if let Ok(found) =
                resolve_prefix(&prefix.join("include"), &prefix.join("lib"), true, is_msvc)
            {
                return Some(found);
            }
        }
    }

    None
}

fn env_path(name: &str) -> Option<PathBuf> {
    env::var_os(name)
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
}

fn env_bool(name: &str) -> Option<bool> {
    let value = env::var(name).ok()?;
    match value.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Some(true),
        "0" | "false" | "no" | "off" => Some(false),
        _ => panic!("invalid boolean value for {name}: {value:?}"),
    }
}

fn vcpkg_prefixes(target_arch: &str) -> Vec<PathBuf> {
    let arch = match target_arch {
        "x86_64" => "x64",
        "aarch64" => "arm64",
        "x86" => "x86",
        other => other,
    };
    let mut triplets = Vec::new();
    if let Ok(triplet) = env::var("VCPKG_TARGET_TRIPLET")
        && !triplet.is_empty()
    {
        triplets.push(triplet);
    } else {
        triplets.push(format!("{arch}-windows"));
        triplets.push(format!("{arch}-windows-static-md"));
        triplets.push(format!("{arch}-windows-static"));
    }

    let mut roots = Vec::new();
    if let Some(installed) = env_path("VCPKG_INSTALLED_DIR") {
        roots.push(installed);
    }
    if let Some(vcpkg_root) = env_path("VCPKG_ROOT") {
        roots.push(vcpkg_root.join("installed"));
    }

    let mut prefixes = Vec::new();
    for root in roots {
        for triplet in &triplets {
            prefixes.push(root.join(triplet));
        }
    }
    prefixes
}

fn resolve_prefix(
    include_dir: &Path,
    lib_dir: &Path,
    is_windows: bool,
    is_msvc: bool,
) -> Result<ManualLibRaw, String> {
    let mut include_paths = Vec::new();
    let nested = include_dir.join("libraw");
    if nested.join("libraw.h").is_file() {
        include_paths.push(nested);
        include_paths.push(include_dir.to_path_buf());
    } else if include_dir.join("libraw.h").is_file() {
        include_paths.push(include_dir.to_path_buf());
    } else {
        return Err(format!(
            "libraw.h not found under {} or {}",
            include_dir.display(),
            nested.display()
        ));
    }

    let lib_name = if let Ok(explicit) = env::var("LIBRAW_LIB_NAME")
        && !explicit.is_empty()
    {
        explicit
    } else {
        find_lib_name(lib_dir, is_msvc).ok_or_else(|| {
            format!(
                "LibRaw library (raw_r / libraw_r / raw / libraw) not found in {}",
                lib_dir.display()
            )
        })?
    };

    let is_static = env_bool("LIBRAW_STATIC").unwrap_or_else(|| {
        if is_windows {
            !has_windows_dll(lib_dir, &lib_name)
        } else {
            false
        }
    });

    Ok(ManualLibRaw {
        include_paths,
        lib_dir: lib_dir.to_path_buf(),
        lib_name,
        is_static,
    })
}

fn find_lib_name(lib_dir: &Path, is_msvc: bool) -> Option<String> {
    const CANDIDATES: &[&str] = &["raw_r", "libraw_r", "raw", "libraw"];
    for &name in CANDIDATES {
        let exists = if is_msvc {
            lib_dir.join(format!("{name}.lib")).is_file()
        } else {
            lib_dir.join(format!("lib{name}.dll.a")).is_file()
                || lib_dir.join(format!("lib{name}.a")).is_file()
                || lib_dir.join(format!("lib{name}.so")).is_file()
                || lib_dir.join(format!("lib{name}.dylib")).is_file()
                || lib_dir.join(format!("{name}.lib")).is_file()
        };
        if exists {
            return Some(name.to_owned());
        }
    }
    None
}

fn has_windows_dll(lib_dir: &Path, lib_name: &str) -> bool {
    let dll = format!("{lib_name}.dll");
    let lib_prefixed_dll = format!("lib{lib_name}.dll");
    let dirs = [
        Some(lib_dir.to_path_buf()),
        lib_dir.parent().map(|parent| parent.join("bin")),
    ];
    dirs.into_iter().flatten().any(|dir| {
        dir.join(&dll).is_file()
            || dir.join(&lib_prefixed_dll).is_file()
            || dir.join("raw_r.dll").is_file()
            || dir.join("raw.dll").is_file()
    })
}
