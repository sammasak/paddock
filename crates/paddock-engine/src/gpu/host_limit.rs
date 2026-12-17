//! The host memory this process may use (cgroup v2 `memory.max` up the
//! hierarchy, capped by `MemTotal`), for planning page-locked K/V planes.
//! The SSD layer keeps its own copy in `moe_disk.rs` until the two meet.

/// The memory this process may use and where that limit comes from: the
/// lowest numeric `memory.max` on its cgroup `path`, from its own cgroup up
/// through every parent (`"max"` is no limit; `read_max` reads one file),
/// capped by the machine's `total`.
fn cgroup_limit(
    path: &str,
    read_max: impl Fn(&str) -> Option<String>,
    total: Option<u64>,
) -> Option<(u64, String)> {
    let mut best = total.map(|t| (t, "MemTotal".to_string()));
    let mut p = path.trim_end_matches('/');
    while !p.is_empty() {
        if let Some(b) = read_max(p).and_then(|m| m.trim().parse::<u64>().ok()) {
            let lower = match &best {
                Some((x, _)) => b < *x,
                None => true,
            };
            if lower {
                best = Some((b, format!("{p}/memory.max")));
            }
        }
        p = &p[..p.rfind('/').unwrap_or(0)];
    }
    best
}

/// [`cgroup_limit`] for this process (cgroup v2: `/proc/self/cgroup`'s
/// `0::<path>` under /sys/fs/cgroup), with the limit's source.
pub(crate) fn host_memory_limit_from() -> Option<(u64, String)> {
    let cgroups = std::fs::read_to_string("/proc/self/cgroup").unwrap_or_default();
    let path = cgroups
        .lines()
        .find_map(|l| l.strip_prefix("0::"))
        .unwrap_or("");
    cgroup_limit(
        path,
        |p| std::fs::read_to_string(format!("/sys/fs/cgroup{p}/memory.max")).ok(),
        mem_total(),
    )
}

/// [`host_memory_limit_from`] without the source.
pub(crate) fn host_memory_limit() -> Option<u64> {
    host_memory_limit_from().map(|(b, _)| b)
}

/// The machine's memory (`MemTotal`), where `/proc/meminfo` says it.
fn mem_total() -> Option<u64> {
    let info = std::fs::read_to_string("/proc/meminfo").ok()?;
    let kib = info.lines().find_map(|l| l.strip_prefix("MemTotal:"))?;
    kib.trim()
        .trim_end_matches("kB")
        .trim()
        .parse::<u64>()
        .ok()
        .map(|k| k << 10)
}

#[cfg(test)]
mod tests {
    use super::cgroup_limit;

    fn files<'a>(caps: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<String> + 'a {
        move |p| caps.iter().find(|c| c.0 == p).map(|c| c.1.to_string())
    }

    #[test]
    fn the_lowest_memory_max_up_the_hierarchy_bounds_the_host() {
        let scope = "/user.slice/user-1000.slice/run-x.scope";
        let unit = cgroup_limit(scope, files(&[(scope, "27917287424\n")]), Some(32 << 30));
        assert_eq!(unit, Some((26 << 30, format!("{scope}/memory.max"))));
        let parent = cgroup_limit(
            scope,
            files(&[(scope, "max\n"), ("/user.slice", "21474836480\n")]),
            Some(32 << 30),
        );
        assert_eq!(parent, Some((20 << 30, "/user.slice/memory.max".into())));
        assert_eq!(
            cgroup_limit(scope, files(&[(scope, "max\n")]), Some(32 << 30)),
            Some((32 << 30, "MemTotal".into()))
        );
        assert_eq!(
            cgroup_limit("", files(&[]), Some(32 << 30)),
            Some((32 << 30, "MemTotal".into()))
        );
        assert_eq!(cgroup_limit(scope, files(&[(scope, "max")]), None), None);
    }
}
