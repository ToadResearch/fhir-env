#[cfg(target_os = "linux")]
pub mod linux {
    use crate::spec::ResourceLimits;
    use std::fs;
    use std::io;

    #[cfg(target_arch = "x86_64")]
    const SYS_CLOSE_RANGE: libc::c_long = 436;
    #[cfg(target_arch = "aarch64")]
    const SYS_CLOSE_RANGE: libc::c_long = 436;

    /// Close all inherited file descriptors >= 3 except an optional `keep_fd` (e.g., CLOEXEC error pipe).
    pub fn close_inherited_fds_except(keep_fd: Option<i32>) -> Result<(), String> {
        if let Some(fd) = keep_fd {
            if fd >= 3 {
                // Ensure keep_fd has FD_CLOEXEC so it closes atomically on execve.
                let flags = unsafe { libc::fcntl(fd, libc::F_GETFD) };
                if flags >= 0 {
                    unsafe { libc::fcntl(fd, libc::F_SETFD, flags | libc::FD_CLOEXEC) };
                }
            }
        }

        // Fast path: Linux 5.9+ close_range(2).
        let fast_ok = match keep_fd {
            Some(fd) if fd == 3 => close_range_raw(4, u32::MAX),
            Some(fd) if fd > 3 => {
                close_range_raw(3, (fd - 1) as u32) && close_range_raw((fd + 1) as u32, u32::MAX)
            }
            _ => close_range_raw(3, u32::MAX),
        };

        if fast_ok {
            return Ok(());
        }

        // Fallback: sweep `/proc/self/fd`.
        let mut to_close = Vec::new();
        if let Ok(entries) = fs::read_dir("/proc/self/fd") {
            for entry in entries.flatten() {
                if let Some(name) = entry.file_name().to_str() {
                    if let Ok(fd) = name.parse::<i32>() {
                        if fd >= 3 && Some(fd) != keep_fd {
                            to_close.push(fd);
                        }
                    }
                }
            }
        } else {
            // Last resort if /proc is unavailable: close up to RLIMIT_NOFILE cap (bounded).
            for fd in 3..1024 {
                if Some(fd) != keep_fd {
                    to_close.push(fd);
                }
            }
        }

        for fd in to_close {
            unsafe {
                libc::close(fd);
            }
        }

        Ok(())
    }

    fn close_range_raw(first: u32, last: u32) -> bool {
        if first > last {
            return true;
        }
        let rc = unsafe {
            libc::syscall(
                SYS_CLOSE_RANGE,
                first as libc::c_uint,
                last as libc::c_uint,
                0 as libc::c_uint,
            )
        };
        if rc == 0 {
            true
        } else {
            let err = io::Error::last_os_error();
            // EBADF / EINVAL should not happen for valid range; ENOSYS falls back to /proc sweep.
            err.raw_os_error() != Some(libc::ENOSYS) && err.raw_os_error() != Some(libc::EINVAL)
        }
    }

    fn set_rlimit_capped(resource: libc::__rlimit_resource_t, desired: u64, name: &str) -> Result<(), String> {
        let mut cur = libc::rlimit {
            rlim_cur: 0,
            rlim_max: 0,
        };
        if unsafe { libc::getrlimit(resource, &mut cur) } != 0 {
            return Err(format!("getrlimit({name}) failed: {}", io::Error::last_os_error()));
        }
        // Never try to raise above hard limit (would return EPERM unprivileged).
        let capped = if cur.rlim_max == libc::RLIM_INFINITY {
            desired as libc::rlim_t
        } else {
            (desired as libc::rlim_t).min(cur.rlim_max)
        };
        let new_lim = libc::rlimit {
            rlim_cur: capped,
            rlim_max: capped,
        };
        if unsafe { libc::setrlimit(resource, &new_lim) } != 0 {
            return Err(format!(
                "setrlimit({name}, {capped}) failed: {}",
                io::Error::last_os_error()
            ));
        }
        Ok(())
    }

    /// Apply Layer-4 kernel resource limits.
    ///
    /// Note on `RLIMIT_NPROC`:
    /// - In Tier 1 (`in_userns == true`), we set `RLIMIT_NPROC` directly to `limits.nproc`
    ///   (Linux 5.14+ ucounts isolates per-userns RLIMIT_NPROC).
    /// - In Tier 2 (`in_userns == false`, shared host UID without userns), setting `RLIMIT_NPROC = 64`
    ///   could conflict with co-resident vLLM/Ray threads owned by the same host UID, so we only
    ///   apply `RLIMIT_NPROC` if the host UID currently has room or offset by current task count.
    pub fn apply_rlimits(limits: &ResourceLimits, in_userns: bool) -> Result<(), String> {
        // ZERO core dumps always.
        set_rlimit_capped(libc::RLIMIT_CORE, 0, "RLIMIT_CORE")?;
        if limits.cpu_seconds > 0 {
            set_rlimit_capped(libc::RLIMIT_CPU, limits.cpu_seconds, "RLIMIT_CPU")?;
        }
        if limits.memory_bytes > 0 {
            set_rlimit_capped(libc::RLIMIT_AS, limits.memory_bytes, "RLIMIT_AS")?;
        }
        if limits.fsize_bytes > 0 {
            set_rlimit_capped(libc::RLIMIT_FSIZE, limits.fsize_bytes, "RLIMIT_FSIZE")?;
        }
        if limits.nofile > 0 {
            set_rlimit_capped(libc::RLIMIT_NOFILE, limits.nofile, "RLIMIT_NOFILE")?;
        }
        if limits.nproc > 0 {
            if in_userns {
                set_rlimit_capped(libc::RLIMIT_NPROC, limits.nproc, "RLIMIT_NPROC")?;
            } else {
                // In Tier 2 (shared host UID), ensure we don't starve ourselves if the host user
                // already runs other threads on the node (e.g. vLLM / cargo test harness).
                let baseline = count_current_uid_tasks().unwrap_or(0);
                let target = baseline.saturating_add(limits.nproc);
                set_rlimit_capped(libc::RLIMIT_NPROC, target, "RLIMIT_NPROC")?;
            }
        }
        Ok(())
    }

    fn count_current_uid_tasks() -> Option<u64> {
        let uid = unsafe { libc::geteuid() };
        let mut total: u64 = 0;
        let proc_dir = fs::read_dir("/proc").ok()?;
        for entry in proc_dir.flatten() {
            let name = entry.file_name();
            let s = name.to_str()?;
            if !s.bytes().all(|b| b.is_ascii_digit()) {
                continue;
            }
            let path = entry.path();
            if let Ok(meta) = fs::metadata(&path) {
                use std::os::unix::fs::MetadataExt;
                if meta.uid() == uid {
                    if let Ok(tasks) = fs::read_dir(path.join("task")) {
                        total = total.saturating_add(tasks.count() as u64);
                    } else {
                        total = total.saturating_add(1);
                    }
                }
            }
        }
        Some(total)
    }
}
