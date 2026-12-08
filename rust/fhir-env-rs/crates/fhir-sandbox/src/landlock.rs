#[cfg(target_os = "linux")]
pub mod linux {
    use std::ffi::CString;
    use std::io;
    use std::os::unix::ffi::OsStrExt;
    use std::path::{Path, PathBuf};

    // Exact RHEL 9.8 / upstream Linux syscall numbers (verified against /usr/include/asm/unistd_64.h).
    const SYS_LANDLOCK_CREATE_RULESET: libc::c_long = 444;
    const SYS_LANDLOCK_ADD_RULE: libc::c_long = 445;
    const SYS_LANDLOCK_RESTRICT_SELF: libc::c_long = 446;

    const LANDLOCK_CREATE_RULESET_VERSION: u32 = 1 << 0;
    const LANDLOCK_RULE_PATH_BENEATH: u32 = 1;

    // Filesystem access rights (ABI v1..v5)
    pub const FS_EXECUTE: u64 = 1 << 0;
    pub const FS_WRITE_FILE: u64 = 1 << 1;
    pub const FS_READ_FILE: u64 = 1 << 2;
    pub const FS_READ_DIR: u64 = 1 << 3;
    pub const FS_REMOVE_DIR: u64 = 1 << 4;
    pub const FS_REMOVE_FILE: u64 = 1 << 5;
    pub const FS_MAKE_CHAR: u64 = 1 << 6;
    pub const FS_MAKE_DIR: u64 = 1 << 7;
    pub const FS_MAKE_REG: u64 = 1 << 8;
    pub const FS_MAKE_SOCK: u64 = 1 << 9;
    pub const FS_MAKE_FIFO: u64 = 1 << 10;
    pub const FS_MAKE_BLOCK: u64 = 1 << 11;
    pub const FS_MAKE_SYM: u64 = 1 << 12;
    pub const FS_REFER: u64 = 1 << 13; // ABI v2
    pub const FS_TRUNCATE: u64 = 1 << 14; // ABI v3
    pub const FS_IOCTL_DEV: u64 = 1 << 15; // ABI v5

    /// Subset of FS rights legal on non-directory inodes (regular files, sockets, char devices).
    const FS_FILE_APPLICABLE_MASK: u64 =
        FS_EXECUTE | FS_WRITE_FILE | FS_READ_FILE | FS_TRUNCATE | FS_IOCTL_DEV;

    // Network access rights (ABI v4+)
    const NET_BIND_TCP: u64 = 1 << 0;
    const NET_CONNECT_TCP: u64 = 1 << 1;

    // IPC scope flags (ABI v6+)
    const SCOPE_ABSTRACT_UNIX_SOCKET: u64 = 1 << 0;
    const SCOPE_SIGNAL: u64 = 1 << 1;

    #[repr(C)]
    struct LandlockRulesetAttr {
        handled_access_fs: u64,
        handled_access_net: u64,
        scoped: u64,
    }

    /// Packed 12-byte struct matching kernel `struct landlock_path_beneath_attr`.
    #[repr(C, packed)]
    struct LandlockPathBeneathAttr {
        allowed_access: u64,
        parent_fd: i32,
    }

    #[derive(Debug, Clone)]
    pub struct LandlockPolicy {
        /// Read + execute directories/files (e.g., `/usr`, `/bin`, `/lib`, `/lib64`, `fhir` binary).
        pub ro_exec_paths: Vec<PathBuf>,
        /// Read-only directories/files (e.g., `/etc/ld.so.cache`, `/workspace/artifacts`, `/proc/self`).
        pub ro_paths: Vec<PathBuf>,
        /// Read + write (NO execute, NO mknod, NO mksock) directories (e.g., `/workspace`, `/tmp`).
        pub rw_noexec_paths: Vec<PathBuf>,
        /// Safe character devices (`/dev/null`, `/dev/zero`, `/dev/urandom`, `/dev/full`).
        pub device_paths: Vec<PathBuf>,
        /// Single episode Unix domain socket path (`/run/fhir/rpc.sock`).
        pub socket_paths: Vec<PathBuf>,
    }

    /// Probe the kernel's Landlock ABI version (e.g. `6` on Linux 6.x).
    pub fn probe_abi_version() -> Result<u32, String> {
        let rc = unsafe {
            libc::syscall(
                SYS_LANDLOCK_CREATE_RULESET,
                std::ptr::null::<libc::c_void>(),
                0usize,
                LANDLOCK_CREATE_RULESET_VERSION,
            )
        };
        if rc < 0 {
            let err = io::Error::last_os_error();
            return Err(format!("landlock ABI probe failed: {err}"));
        }
        Ok(rc as u32)
    }

    fn handled_fs_for_abi(abi: u32) -> u64 {
        let mut mask = FS_EXECUTE
            | FS_WRITE_FILE
            | FS_READ_FILE
            | FS_READ_DIR
            | FS_REMOVE_DIR
            | FS_REMOVE_FILE
            | FS_MAKE_CHAR
            | FS_MAKE_DIR
            | FS_MAKE_REG
            | FS_MAKE_SOCK
            | FS_MAKE_FIFO
            | FS_MAKE_BLOCK
            | FS_MAKE_SYM;
        if abi >= 2 {
            mask |= FS_REFER;
        }
        if abi >= 3 {
            mask |= FS_TRUNCATE;
        }
        if abi >= 5 {
            mask |= FS_IOCTL_DEV;
        }
        mask
    }

    /// Create and enforce a Landlock ABI v1..v6 ruleset on the calling thread/process.
    ///
    /// Requires `PR_SET_NO_NEW_PRIVS = 1` to already be set.
    /// Returns the enforced ABI version on success.
    pub fn apply_landlock(policy: &LandlockPolicy) -> Result<u32, String> {
        let abi = probe_abi_version()?;
        let handled_fs = handled_fs_for_abi(abi);
        let handled_net = if abi >= 4 {
            NET_BIND_TCP | NET_CONNECT_TCP
        } else {
            0
        };
        let scoped = if abi >= 6 {
            SCOPE_ABSTRACT_UNIX_SOCKET | SCOPE_SIGNAL
        } else {
            0
        };

        let attr = LandlockRulesetAttr {
            handled_access_fs: handled_fs,
            handled_access_net: handled_net,
            scoped,
        };
        let attr_size: usize = if abi >= 6 {
            24
        } else if abi >= 4 {
            16
        } else {
            8
        };

        let ruleset_fd = unsafe {
            libc::syscall(
                SYS_LANDLOCK_CREATE_RULESET,
                &attr as *const LandlockRulesetAttr,
                attr_size,
                0u32,
            )
        };
        if ruleset_fd < 0 {
            return Err(format!(
                "landlock_create_ruleset(abi={abi}, size={attr_size}) failed: {}",
                io::Error::last_os_error()
            ));
        }
        let ruleset_fd = ruleset_fd as i32;

        let res = (|| -> Result<(), String> {
            let ro_exec_rights = (FS_READ_FILE | FS_READ_DIR | FS_EXECUTE) & handled_fs;
            let ro_rights = (FS_READ_FILE | FS_READ_DIR) & handled_fs;
            let rw_noexec_rights = (FS_READ_FILE
                | FS_WRITE_FILE
                | FS_READ_DIR
                | FS_REMOVE_DIR
                | FS_REMOVE_FILE
                | FS_MAKE_DIR
                | FS_MAKE_REG
                | FS_MAKE_FIFO
                | FS_MAKE_SYM
                | FS_REFER
                | FS_TRUNCATE)
                & handled_fs;
            let dev_rights = (FS_READ_FILE | FS_WRITE_FILE | FS_TRUNCATE | FS_IOCTL_DEV) & handled_fs;
            let sock_rights = (FS_READ_FILE | FS_WRITE_FILE) & handled_fs;

            for p in &policy.ro_exec_paths {
                add_path_rule_if_exists(ruleset_fd, p, ro_exec_rights)?;
            }
            for p in &policy.ro_paths {
                add_path_rule_if_exists(ruleset_fd, p, ro_rights)?;
            }
            for p in &policy.rw_noexec_paths {
                add_path_rule_if_exists(ruleset_fd, p, rw_noexec_rights)?;
            }
            for p in &policy.device_paths {
                add_path_rule_if_exists(ruleset_fd, p, dev_rights)?;
            }
            for p in &policy.socket_paths {
                add_path_rule_if_exists(ruleset_fd, p, sock_rights)?;
            }

            // NOTE: Zero NET_PORT rules are added -> ABI v4+ denies ALL TCP bind() and connect()!
            // NOTE: ABI v6+ scoped = ABSTRACT_UNIX_SOCKET | SIGNAL -> denies ALL host abstract
            //       Unix sockets (`\0...`) and ALL signals to processes outside this Landlock domain!

            let rc = unsafe { libc::syscall(SYS_LANDLOCK_RESTRICT_SELF, ruleset_fd, 0u32) };
            if rc != 0 {
                return Err(format!(
                    "landlock_restrict_self failed: {}",
                    io::Error::last_os_error()
                ));
            }
            Ok(())
        })();

        unsafe {
            libc::close(ruleset_fd);
        }
        res.map(|()| abi)
    }

    fn add_path_rule_if_exists(
        ruleset_fd: i32,
        path: &Path,
        desired_access: u64,
    ) -> Result<(), String> {
        let c_path = CString::new(path.as_os_str().as_bytes())
            .map_err(|_| format!("NUL byte in Landlock path: {}", path.display()))?;

        let fd = unsafe { libc::open(c_path.as_ptr(), libc::O_PATH | libc::O_CLOEXEC) };
        if fd < 0 {
            let err = io::Error::last_os_error();
            if err.raw_os_error() == Some(libc::ENOENT) {
                return Ok(()); // Optional path absent in this environment.
            }
            return Err(format!("open(O_PATH, {}) failed: {err}", path.display()));
        }

        let res = (|| -> Result<(), String> {
            let mut st: libc::stat = unsafe { std::mem::zeroed() };
            if unsafe { libc::fstat(fd, &mut st) } != 0 {
                return Err(format!(
                    "fstat({}) failed: {}",
                    path.display(),
                    io::Error::last_os_error()
                ));
            }
            let is_dir = (st.st_mode & libc::S_IFMT) == libc::S_IFDIR;
            let allowed = if is_dir {
                desired_access
            } else {
                desired_access & FS_FILE_APPLICABLE_MASK
            };
            if allowed == 0 {
                return Ok(());
            }

            let rule = LandlockPathBeneathAttr {
                allowed_access: allowed,
                parent_fd: fd,
            };
            let rc = unsafe {
                libc::syscall(
                    SYS_LANDLOCK_ADD_RULE,
                    ruleset_fd,
                    LANDLOCK_RULE_PATH_BENEATH,
                    &rule as *const LandlockPathBeneathAttr,
                    0u32,
                )
            };
            if rc != 0 {
                return Err(format!(
                    "landlock_add_rule({}, access=0x{allowed:x}, is_dir={is_dir}) failed: {}",
                    path.display(),
                    io::Error::last_os_error()
                ));
            }
            Ok(())
        })();

        unsafe {
            libc::close(fd);
        }
        res
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn packed_path_beneath_is_12_bytes() {
            assert_eq!(std::mem::size_of::<LandlockPathBeneathAttr>(), 12);
            assert_eq!(std::mem::size_of::<LandlockRulesetAttr>(), 24);
        }
    }
}
