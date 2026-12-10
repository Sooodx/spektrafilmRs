#[cfg(any(target_os = "linux", test))]
use std::path::Path;

use super::plan::{TILE_SCRATCH_BUDGET_BYTES, full_frame_scratch_budget};

pub(super) fn resolve_headroom(
    override_bytes: Option<u64>,
    probe: impl FnOnce() -> Option<u64>,
) -> Option<u64> {
    override_bytes.or_else(probe)
}

pub(super) fn probe_headroom() -> Option<u64> {
    let mut system = sysinfo::System::new();
    system.refresh_memory_specifics(sysinfo::MemoryRefreshKind::new().with_ram());
    let available = system.available_memory();
    #[cfg(target_os = "linux")]
    return linux_cgroup_available_memory(available);
    #[cfg(not(target_os = "linux"))]
    Some(available)
}

pub(super) fn preview_scratch_budget(
    observed: Option<u64>,
    resident_input_bytes: u64,
    final_output_bytes: u64,
) -> u64 {
    // An unavailable observation keeps the legacy preview ceiling, unlike known zero.
    observed.map_or(TILE_SCRATCH_BUDGET_BYTES, |available| {
        full_frame_scratch_budget(
            available,
            resident_input_bytes.saturating_add(final_output_bytes),
        )
        .min(TILE_SCRATCH_BUDGET_BYTES)
    })
}

#[cfg(target_os = "linux")]
fn linux_cgroup_available_memory(available: u64) -> Option<u64> {
    let groups = std::fs::read_to_string("/proc/self/cgroup").ok()?;
    cgroup_available_memory_from(
        available,
        &groups,
        Path::new("/sys/fs/cgroup"),
        Path::new("/sys/fs/cgroup/memory"),
    )
}

#[cfg(any(target_os = "linux", test))]
pub(crate) fn cgroup_available_memory_from(
    mut available: u64,
    proc_cgroup: &str,
    v2_root: &Path,
    v1_memory_root: &Path,
) -> Option<u64> {
    // A host's MemAvailable can exceed the process's cgroup limit. Check its
    // group and ancestors for v2 and for the memory controller on v1.
    for line in proc_cgroup.lines() {
        let mut fields = line.splitn(3, ':');
        fields.next()?;
        let controllers = fields.next()?;
        let path = Path::new(fields.next()?);
        let (root, limit_name, used_name, reclaimable_key) = if controllers.is_empty() {
            (v2_root, "memory.max", "memory.current", "inactive_file")
        } else if controllers.split(',').any(|name| name == "memory") {
            (
                v1_memory_root,
                "memory.limit_in_bytes",
                "memory.usage_in_bytes",
                "total_inactive_file",
            )
        } else {
            continue;
        };
        let group = root.join(path.strip_prefix("/").ok()?);
        for dir in group.ancestors().take_while(|dir| dir.starts_with(root)) {
            let limit = match std::fs::read_to_string(dir.join(limit_name)) {
                Ok(limit) if limit.trim() == "max" => continue,
                Ok(limit) => limit.trim().parse::<u64>().ok()?,
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
                Err(_) => return None,
            };
            let used = std::fs::read_to_string(dir.join(used_name))
                .ok()?
                .trim()
                .parse::<u64>()
                .ok()?;
            if limit.saturating_sub(used) < available {
                let reclaimable = read_cgroup_stat_value(&dir.join("memory.stat"), reclaimable_key);
                let working_set = used.saturating_sub(reclaimable);
                available = available.min(limit.saturating_sub(working_set));
            }
        }
    }
    Some(available)
}

#[cfg(any(target_os = "linux", test))]
fn read_cgroup_stat_value(path: &Path, key: &str) -> u64 {
    let Ok(stat) = std::fs::read_to_string(path) else {
        return 0;
    };
    for line in stat.lines() {
        let mut parts = line.split_whitespace();
        if parts.next() == Some(key) {
            return parts
                .next()
                .and_then(|value| value.parse::<u64>().ok())
                .unwrap_or(0);
        }
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    #[test]
    fn explicit_headroom_including_zero_never_probes() {
        let calls = Cell::new(0);
        let probe = |result| {
            calls.set(calls.get() + 1);
            result
        };
        for bytes in [0, 100] {
            assert_eq!(resolve_headroom(Some(bytes), || probe(None)), Some(bytes));
        }
        assert_eq!(calls.get(), 0);
        assert_eq!(resolve_headroom(None, || probe(Some(0))), Some(0));
        assert_eq!(calls.get(), 1);
        assert_eq!(resolve_headroom(None, || probe(None)), None);
        assert_eq!(calls.get(), 2);
    }

    #[test]
    fn previews_reserve_live_images_and_cap_scratch() {
        assert_eq!(preview_scratch_budget(Some(1_000), 300, 75), 125);
        assert_eq!(preview_scratch_budget(Some(1_000), u64::MAX, 75), 0);
        assert_eq!(preview_scratch_budget(Some(0), 0, 0), 0);
        for observed in [None, Some(u64::MAX)] {
            assert_eq!(
                preview_scratch_budget(observed, 0, 0),
                TILE_SCRATCH_BUDGET_BYTES
            );
        }
    }
}
