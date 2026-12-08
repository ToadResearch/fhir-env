#[cfg(target_os = "linux")]
pub mod linux {
    use std::io;

    const PR_SET_DUMPABLE: libc::c_int = 4;
    const PR_CAPBSET_DROP: libc::c_int = 24;
    const PR_SET_NO_NEW_PRIVS: libc::c_int = 38;
    const PR_GET_NO_NEW_PRIVS: libc::c_int = 39;
    const PR_CAP_AMBIENT: libc::c_int = 47;
    const PR_CAP_AMBIENT_CLEAR_ALL: libc::c_ulong = 4;

    const LINUX_CAPABILITY_VERSION_3: u32 = 0x2008_0522;

    #[repr(C)]
    struct CapUserHeader {
        version: u32,
        pid: i32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct CapUserData {
        effective: u32,
        permitted: u32,
        inheritable: u32,
    }

    /// Prevent core dumps and block other processes from reading `/proc/<pid>/environ` or `/proc/<pid>/mem`.
    pub fn set_non_dumpable() -> Result<(), String> {
        let rc = unsafe { libc::prctl(PR_SET_DUMPABLE, 0, 0, 0, 0) };
        if rc != 0 {
            return Err(format!(
                "prctl(PR_SET_DUMPABLE, 0) failed: {}",
                io::Error::last_os_error()
            ));
        }
        Ok(())
    }

    /// Drop every Linux capability (bounding, ambient, effective, permitted, inheritable)
    /// and enforce `PR_SET_NO_NEW_PRIVS = 1`.
    pub fn drop_all_capabilities_and_no_new_privs() -> Result<(), String> {
        // 1. Drop all capabilities from the bounding set (needs CAP_SETPCAP; ignore EPERM if already unprivileged).
        for cap in 0..=63 {
            let rc = unsafe { libc::prctl(PR_CAPBSET_DROP, cap as libc::c_ulong, 0, 0, 0) };
            if rc != 0 {
                let err = io::Error::last_os_error();
                match err.raw_os_error() {
                    Some(libc::EINVAL) => break, // Past CAP_LAST_CAP
                    Some(libc::EPERM) => break,  // Already lack CAP_SETPCAP (e.g., Tier 2)
                    _ => return Err(format!("PR_CAPBSET_DROP({cap}) failed: {err}")),
                }
            }
        }

        // 2. Clear ambient capabilities.
        let rc = unsafe { libc::prctl(PR_CAP_AMBIENT, PR_CAP_AMBIENT_CLEAR_ALL, 0, 0, 0) };
        if rc != 0 {
            let err = io::Error::last_os_error();
            if err.raw_os_error() != Some(libc::EINVAL) {
                return Err(format!("PR_CAP_AMBIENT_CLEAR_ALL failed: {err}"));
            }
        }

        // 3. Clear effective, permitted, and inheritable capability sets via capset(2).
        let hdr = CapUserHeader {
            version: LINUX_CAPABILITY_VERSION_3,
            pid: 0,
        };
        let data = [CapUserData::default(); 2];
        let rc = unsafe { libc::syscall(libc::SYS_capset, &hdr as *const _, data.as_ptr()) };
        if rc != 0 {
            return Err(format!("capset(0) failed: {}", io::Error::last_os_error()));
        }

        // 4. Enforce PR_SET_NO_NEW_PRIVS = 1 (required for unprivileged Landlock & Seccomp).
        let rc = unsafe { libc::prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) };
        if rc != 0 {
            return Err(format!(
                "prctl(PR_SET_NO_NEW_PRIVS, 1) failed: {}",
                io::Error::last_os_error()
            ));
        }

        let check = unsafe { libc::prctl(PR_GET_NO_NEW_PRIVS, 0, 0, 0, 0) };
        if check != 1 {
            return Err(format!(
                "PR_GET_NO_NEW_PRIVS verification failed (got {check})"
            ));
        }

        Ok(())
    }
}
