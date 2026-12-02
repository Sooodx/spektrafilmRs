use std::{
    collections::{HashMap, HashSet},
    env, fs,
    path::{Path, PathBuf},
    process::Command,
};

const BRIDGE: &str = "src/photo/libraw_bridge.c";
const WINDOWS_ICO: &str = "assets/spektrafilm.ico";
const WINDOWS_RC: &str = "assets/spektrafilm.rc";

struct ManualLibRaw {
    include_paths: Vec<PathBuf>,
    lib_dir: PathBuf,
    lib_name: String,
    is_static: bool,
}

fn main() {
    println!("cargo:rerun-if-changed={BRIDGE}");
    println!("cargo:rerun-if-changed={WINDOWS_ICO}");
    println!("cargo:rerun-if-changed={WINDOWS_RC}");
    for var in [
        "LIBRAW_DIR",
        "LIBRAW_INCLUDE_DIR",
        "LIBRAW_LIB_DIR",
        "LIBRAW_LIB_NAME",
        "LIBRAW_STATIC",
        "LIBRAW_STATIC_LIBS",
        "VCPKG_ROOT",
        "VCPKG_INSTALLED_DIR",
        "VCPKG_TARGET_TRIPLET",
    ] {
        println!("cargo:rerun-if-env-changed={var}");
    }

    let target = env::var("TARGET").unwrap_or_default();
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let target_env = env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();
    let target_arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let is_windows = target_os == "windows";
    let is_unix = env::var("CARGO_CFG_TARGET_FAMILY")
        .is_ok_and(|family| family.split(',').any(|name| name == "unix"));
    let is_msvc = target_env == "msvc";

    if is_windows {
        embed_windows_icon(is_msvc, &target);
    }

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
            link_static_dependencies(&libraw, &target_os, is_unix, is_msvc);
        } else {
            println!("cargo:rustc-link-lib={}", libraw.lib_name);
        }
        return;
    }

    let mut libraw = pkg_config::Config::new();
    let want_static = env_bool("LIBRAW_STATIC").unwrap_or(false);
    libraw.atleast_version("0.22").statik(want_static);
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

    // Put LibRaw after the bridge that uses it in the linker arguments.
    libraw.cargo_metadata(true).probe("libraw_r").unwrap();
    if want_static
        && !is_msvc
        && let Some(flags) = query_pkg_config_static_flags(Path::new("libraw_r"), None)
    {
        for flag in flags {
            if let LinkFlag::LinkerArg(arg) = flag {
                println!("cargo:rustc-link-arg={arg}");
            }
        }
    }
}

enum LinkFlag {
    SearchPath(String),
    Library(String),
    LinkerArg(String),
}

fn link_static_dependencies(libraw: &ManualLibRaw, target_os: &str, is_unix: bool, is_msvc: bool) {
    let mut flags = Vec::new();
    if let Some(path) = find_libraw_pc(&libraw.lib_dir, &libraw.lib_name) {
        let pc_dir = path.parent().unwrap_or(Path::new("."));
        if let Some(queried) = query_pkg_config_static_flags(&path, Some(pc_dir)) {
            println!("cargo:rerun-if-changed={}", path.display());
            flags.extend(queried);
        } else {
            let mut visited = HashSet::new();
            collect_pc_link_flags(&path, &mut visited, &mut flags);
        }
    }
    if let Ok(libs) = env::var("LIBRAW_STATIC_LIBS") {
        flags.extend(parse_static_libs(&libs).map(|lib| LinkFlag::Library(lib.to_owned())));
    }

    let mut linked = HashSet::new();
    let mut link_args = HashSet::new();
    for flag in flags {
        match flag {
            LinkFlag::SearchPath(path) => println!("cargo:rustc-link-search=native={path}"),
            LinkFlag::Library(spec) => {
                let bare = spec.rsplit_once('=').map_or(spec.as_str(), |(_, n)| n);
                if is_msvc && matches!(bare, "m" | "c" | "pthread") {
                    continue;
                }
                // The fallback .pc file may name a different LibRaw variant.
                if bare != libraw.lib_name
                    && !matches!(bare, "raw" | "raw_r" | "libraw" | "libraw_r")
                {
                    println!("cargo:rustc-link-lib={spec}");
                    linked.insert(bare.to_owned());
                }
            }
            LinkFlag::LinkerArg(arg) => {
                if !is_msvc && link_args.insert(arg.clone()) {
                    println!("cargo:rustc-link-arg={arg}");
                }
            }
        }
    }
    if target_os == "windows"
        && !linked
            .iter()
            .any(|name| name.eq_ignore_ascii_case("ws2_32"))
    {
        println!("cargo:rustc-link-lib=ws2_32");
    }
    if is_unix {
        if !linked.contains("c++") && !linked.contains("stdc++") {
            let runtime = match target_os {
                "macos" | "ios" | "freebsd" | "openbsd" => "c++",
                _ => "stdc++",
            };
            println!("cargo:rustc-link-lib={runtime}");
        }
        if !linked.contains("m") {
            println!("cargo:rustc-link-lib=m");
        }
    }
}

fn query_pkg_config_static_flags(target: &Path, pc_dir: Option<&Path>) -> Option<Vec<LinkFlag>> {
    let bin = env::var_os("PKG_CONFIG").unwrap_or_else(|| "pkg-config".into());
    let mut cmd = Command::new(bin);
    if let Some(dir) = pc_dir {
        let mut paths = vec![dir.to_path_buf()];
        if let Some(existing) = env::var_os("PKG_CONFIG_PATH") {
            paths.extend(env::split_paths(&existing));
        }
        if let Ok(joined) = env::join_paths(paths) {
            cmd.env("PKG_CONFIG_PATH", joined);
        }
    }
    let output = cmd
        .arg("--static")
        .arg("--libs")
        .arg(target)
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let stdout = String::from_utf8(output.stdout).ok()?;
    Some(parse_linker_words(split_pc_words(&stdout), None))
}

fn collect_pc_link_flags(path: &Path, visited: &mut HashSet<PathBuf>, out: &mut Vec<LinkFlag>) {
    let canonical = path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
    if !visited.insert(canonical) {
        return;
    }
    println!("cargo:rerun-if-changed={}", path.display());
    let Ok(contents) = fs::read_to_string(path) else {
        return;
    };
    let pc_dir = path.parent().unwrap_or(Path::new("."));
    let (flags, requires) = parse_pc_file(&contents, &pc_dir.to_string_lossy());
    out.extend(flags);
    for req in requires {
        let req_path = pc_dir.join(format!("{req}.pc"));
        if req_path.is_file() {
            collect_pc_link_flags(&req_path, visited, out);
        }
    }
}

fn find_libraw_pc(lib_dir: &Path, lib_name: &str) -> Option<PathBuf> {
    let directories = [
        lib_dir.join("pkgconfig"),
        lib_dir.join("../share/pkgconfig"),
    ];
    [lib_name, "libraw_r", "libraw"]
        .into_iter()
        .flat_map(|name| {
            directories
                .iter()
                .map(move |dir| dir.join(format!("{name}.pc")))
        })
        .find(|path| path.is_file())
}

fn parse_static_libs(libs: &str) -> impl Iterator<Item = &str> {
    libs.split(|c: char| c == ',' || c.is_whitespace())
        .map(|name| name.strip_prefix("-l").unwrap_or(name))
        .filter(|name| !name.is_empty())
}

fn parse_pc_file(contents: &str, pc_dir: &str) -> (Vec<LinkFlag>, Vec<String>) {
    let contents = contents.replace("\\\r\n", " ").replace("\\\n", " ");
    let mut variables = HashMap::from([("pcfiledir", pc_dir)]);
    let mut libs = "";
    let mut private_libs = "";
    let mut requires = "";
    let mut private_requires = "";
    for line in contents.lines().map(str::trim) {
        if let Some(value) = line.strip_prefix("Libs:") {
            libs = value;
        } else if let Some(value) = line.strip_prefix("Libs.private:") {
            private_libs = value;
        } else if let Some(value) = line.strip_prefix("Requires:") {
            requires = value;
        } else if let Some(value) = line.strip_prefix("Requires.private:") {
            private_requires = value;
        } else if let Some((key, value)) = line.split_once('=')
            && !key.trim_start().starts_with('#')
            && !key.contains(':')
        {
            variables.insert(key.trim(), value.trim().trim_matches(['"', '\'']));
        }
    }

    let words = [libs, private_libs]
        .into_iter()
        .flat_map(split_pc_words)
        .collect();
    let flags = parse_linker_words(words, Some(&variables));
    let reqs = parse_pc_requires(&format!("{requires} {private_requires}"), &variables);
    (flags, reqs)
}

fn parse_pc_requires(raw: &str, variables: &HashMap<&str, &str>) -> Vec<String> {
    let expanded = expand_pc_value(raw, variables, variables.len()).unwrap_or_else(|| raw.into());
    let mut out = Vec::new();
    let mut tokens = expanded
        .split(|c: char| c == ',' || c.is_whitespace())
        .filter(|tok| !tok.is_empty());
    while let Some(tok) = tokens.next() {
        if matches!(tok, "=" | "<" | ">" | "<=" | ">=" | "!=") {
            let _ = tokens.next();
            continue;
        }
        out.push(tok.to_owned());
    }
    out
}

fn parse_linker_words(
    words: Vec<String>,
    variables: Option<&HashMap<&str, &str>>,
) -> Vec<LinkFlag> {
    let expand = |val: &str| match variables {
        Some(vars) => expand_pc_value(val, vars, vars.len()),
        None => Some(val.to_owned()),
    };
    let mut flags = Vec::new();
    let mut iter = words.into_iter();
    while let Some(word) = iter.next() {
        if matches!(word.as_str(), "-fopenmp" | "-pthread") {
            flags.push(LinkFlag::LinkerArg(word));
            continue;
        }
        let Some((search_path, value)) = word
            .strip_prefix("-L")
            .map(|value| (true, value))
            .or_else(|| word.strip_prefix("-l").map(|value| (false, value)))
        else {
            continue;
        };
        let separate_value;
        let value = if value.is_empty() {
            separate_value = iter.next().unwrap_or_default();
            &separate_value
        } else {
            value
        };
        if let Some(value) = expand(value)
            && !value.is_empty()
        {
            flags.push(if search_path {
                LinkFlag::SearchPath(value)
            } else {
                LinkFlag::Library(value)
            });
        }
    }
    flags
}

fn split_pc_words(flags: &str) -> Vec<String> {
    let mut words = Vec::new();
    let mut word = String::new();
    let mut quote = None;
    let mut chars = flags.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '\\' if chars
                .peek()
                .is_some_and(|c| c.is_whitespace() || matches!(c, '\\' | '"' | '\'' | '#')) =>
            {
                word.extend(chars.next());
            }
            '\'' | '"' if quote == Some(c) => quote = None,
            '\'' | '"' if quote.is_none() => quote = Some(c),
            '#' if quote.is_none() && word.is_empty() => break,
            c if c.is_whitespace() && quote.is_none() => {
                if !word.is_empty() {
                    words.push(std::mem::take(&mut word));
                }
            }
            _ => word.push(c),
        }
    }
    if !word.is_empty() {
        words.push(word);
    }
    words
}

fn expand_pc_value(
    value: &str,
    variables: &HashMap<&str, &str>,
    remaining_depth: usize,
) -> Option<String> {
    let mut expanded = String::new();
    let mut rest = value;
    while let Some((prefix, reference)) = rest.split_once("${") {
        let (name, suffix) = reference.split_once('}')?;
        let value = variables.get(name)?;
        let depth = remaining_depth.checked_sub(1)?;
        expanded.push_str(prefix);
        expanded.push_str(&expand_pc_value(value, variables, depth)?);
        rest = suffix;
    }
    expanded.push_str(rest);
    Some(expanded)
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

fn embed_windows_icon(is_msvc: bool, target: &str) {
    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR must be set"));
    if is_msvc {
        let res_path = out_dir.join("spektrafilm-icon.res");
        let compiled_with_rc = cc::windows_registry::find_tool(target, "rc.exe")
            .map(|tool| tool.to_command())
            .or_else(|| Some(Command::new("rc.exe")))
            .is_some_and(|mut cmd| {
                cmd.arg("/nologo")
                    .arg("/i")
                    .arg("assets")
                    .arg("/fo")
                    .arg(&res_path)
                    .arg(WINDOWS_RC)
                    .status()
                    .is_ok_and(|status| status.success())
            });
        if !compiled_with_rc {
            write_win32_icon_res(Path::new(WINDOWS_ICO), &res_path)
                .unwrap_or_else(|err| panic!("failed to build Windows icon resource: {err}"));
        }
        println!("cargo:rustc-link-arg-bins={}", res_path.display());
        return;
    }

    let obj_path = out_dir.join("spektrafilm-icon.o");
    let candidates = [
        format!("{target}-windres"),
        "x86_64-w64-mingw32-windres".to_owned(),
        "windres".to_owned(),
    ];
    for bin in candidates {
        if Command::new(&bin)
            .args(["-I", "assets", "-i", WINDOWS_RC, "-O", "coff", "-o"])
            .arg(&obj_path)
            .status()
            .is_ok_and(|status| status.success())
        {
            println!("cargo:rustc-link-arg-bins={}", obj_path.display());
            return;
        }
    }

    let res_path = out_dir.join("spektrafilm-icon.res");
    write_win32_icon_res(Path::new(WINDOWS_ICO), &res_path)
        .unwrap_or_else(|err| panic!("failed to build Windows icon resource: {err}"));
    println!("cargo:rustc-link-arg-bins={}", res_path.display());
}

/// Emit a standard Win32 binary `.res` file embedding ordinal `1` (`RT_GROUP_ICON`, matching
/// both Windows Explorer's primary executable icon and GPUI's `LoadImageW(module, PCWSTR(1))`).
fn write_win32_icon_res(ico_path: &Path, res_path: &Path) -> Result<(), String> {
    let ico = fs::read(ico_path).map_err(|err| format!("{}: {err}", ico_path.display()))?;
    if ico.len() < 6 {
        return Err("ICO header is truncated".into());
    }
    let reserved = u16::from_le_bytes([ico[0], ico[1]]);
    let kind = u16::from_le_bytes([ico[2], ico[3]]);
    let count = u16::from_le_bytes([ico[4], ico[5]]);
    let dir_end = 6 + usize::from(count) * 16;
    if reserved != 0 || kind != 1 || count == 0 || dir_end > ico.len() {
        return Err("invalid ICO directory header".into());
    }

    let push_record = |out: &mut Vec<u8>,
                       res_type: u16,
                       res_id: u16,
                       memory_flags: u16,
                       lang_id: u16,
                       data: &[u8]| {
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(&32_u32.to_le_bytes());
        out.extend_from_slice(&0xFFFF_u16.to_le_bytes());
        out.extend_from_slice(&res_type.to_le_bytes());
        out.extend_from_slice(&0xFFFF_u16.to_le_bytes());
        out.extend_from_slice(&res_id.to_le_bytes());
        out.extend_from_slice(&0_u32.to_le_bytes());
        out.extend_from_slice(&memory_flags.to_le_bytes());
        out.extend_from_slice(&lang_id.to_le_bytes());
        out.extend_from_slice(&0_u32.to_le_bytes());
        out.extend_from_slice(&0_u32.to_le_bytes());
        out.extend_from_slice(data);
        while !out.len().is_multiple_of(4) {
            out.push(0);
        }
    };

    const RT_ICON: u16 = 3;
    const RT_GROUP_ICON: u16 = 14;
    let mut res = Vec::with_capacity(ico.len() + 256);
    // Leading 32-byte null resource header identifying a 32-bit `.res` stream.
    push_record(&mut res, 0, 0, 0, 0, &[]);

    let mut group_dir = Vec::with_capacity(6 + usize::from(count) * 14);
    group_dir.extend_from_slice(&ico[0..6]);

    for idx in 0..usize::from(count) {
        let entry = &ico[6 + idx * 16..6 + (idx + 1) * 16];
        let size = u32::from_le_bytes(entry[8..12].try_into().unwrap()) as usize;
        let offset = u32::from_le_bytes(entry[12..16].try_into().unwrap()) as usize;
        let payload = ico
            .get(offset..offset.saturating_add(size))
            .ok_or_else(|| format!("ICO entry {idx} exceeds file bounds"))?;
        let icon_id = u16::try_from(idx + 1).map_err(|_| "too many ICO frames")?;
        push_record(&mut res, RT_ICON, icon_id, 0x1010, 0x0409, payload);
        group_dir.extend_from_slice(&entry[0..12]);
        group_dir.extend_from_slice(&icon_id.to_le_bytes());
    }

    push_record(&mut res, RT_GROUP_ICON, 1, 0x1030, 0x0409, &group_dir);
    fs::write(res_path, res).map_err(|err| format!("{}: {err}", res_path.display()))
}
