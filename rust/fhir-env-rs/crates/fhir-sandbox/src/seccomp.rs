/// Layer 3: Pure-Rust Classic Seccomp-BPF filter (zero external C/libseccomp deps).
///
/// Enforces:
/// 1. Architecture check (`AUDIT_ARCH_X86_64`) + rejects x32 ABI bit -> `KILL_PROCESS`
///    (prevents 32-bit `int 0x80` / x32 syscall-table bypass).
/// 2. `socket()` and `socketpair()`: returns `EPERM` whenever `domain != AF_UNIX`
///    (blocks `AF_INET`, `AF_INET6`, `AF_NETLINK`, `AF_PACKET`, `AF_VSOCK`, etc.).
/// 3. `clone()`: returns `EPERM` if any `CLONE_NEW*` namespace creation flag is set.
/// 4. `clone3()`: returns `ENOSYS` so glibc cleanly falls back to `clone()`.
/// 5. Explicit denylist returning `EPERM` for `ptrace`, `process_vm_readv/writev`,
///    `pidfd_open`, `pidfd_getfd`, `pidfd_send_signal`, `kcmp`, `process_mrelease`, `bpf`,
///    `io_uring_{setup,enter,register}`, `userfaultfd`, `mount`, `umount2`, `pivot_root`,
///    `move_mount`, `fsmount`, `fsopen`, `fsconfig`, `open_tree`, `mount_setattr`,
///    `unshare`, `setns`, `keyctl`, `add_key`, `request_key`, `perf_event_open`,
///    `open_by_handle_at`, `kexec_load`, `kexec_file_load`, `init_module`, `finit_module`,
///    `delete_module`, `reboot`, `syslog`, `swapon`, `swapoff`, `acct`, `chroot`.

// Classic BPF opcodes (from <linux/filter.h>)
const BPF_LD: u16 = 0x00;
const BPF_W: u16 = 0x00;
const BPF_ABS: u16 = 0x20;
const BPF_JMP: u16 = 0x05;
const BPF_JEQ: u16 = 0x10;
const BPF_JSET: u16 = 0x40;
const BPF_K: u16 = 0x00;
const BPF_RET: u16 = 0x06;

// Seccomp return actions (from <linux/seccomp.h>)
pub const SECCOMP_RET_KILL_PROCESS: u32 = 0x8000_0000;
pub const SECCOMP_RET_ERRNO: u32 = 0x0005_0000;
pub const SECCOMP_RET_ALLOW: u32 = 0x7fff_0000;

pub const SECCOMP_RET_EPERM: u32 = SECCOMP_RET_ERRNO | 1; // EPERM = 1
pub const SECCOMP_RET_ENOSYS: u32 = SECCOMP_RET_ERRNO | 38; // ENOSYS = 38 on x86_64

// Offsets inside `struct seccomp_data` on little-endian x86_64:
//   0: nr (i32)
//   4: arch (u32)
//   8: instruction_pointer (u64)
//  16: args[0] low u32
//  20: args[0] high u32
const OFF_NR: u32 = 0;
const OFF_ARCH: u32 = 4;
const OFF_ARG0_LO: u32 = 16;
const OFF_ARG0_HI: u32 = 20;

// x86_64 constants (verified on Linux 6.x)
pub const AUDIT_ARCH_X86_64: u32 = 0xc000_003e;
const X32_SYSCALL_BIT: u32 = 0x4000_0000;
const AF_UNIX: u32 = 1;

// CLONE_NEWNS (0x00020000) | CLONE_NEWCGROUP (0x02000000) | CLONE_NEWUTS (0x04000000) |
// CLONE_NEWIPC (0x08000000) | CLONE_NEWUSER (0x10000000) | CLONE_NEWPID (0x20000000) |
// CLONE_NEWNET (0x40000000)
const CLONE_NEW_FLAGS_MASK: u32 = 0x7e02_0000;

// x86_64 syscall numbers
const NR_SOCKET: u32 = 41;
const NR_SOCKETPAIR: u32 = 53;
const NR_CLONE: u32 = 56;
const NR_CLONE3: u32 = 435;

pub const DENIED_SYSCALLS_X86_64: &[u32] = &[
    101, // ptrace
    103, // syslog
    155, // pivot_root
    161, // chroot
    163, // acct
    165, // mount
    166, // umount2
    167, // swapon
    168, // swapoff
    169, // reboot
    175, // init_module
    176, // delete_module
    246, // kexec_load
    248, // add_key
    249, // request_key
    250, // keyctl
    272, // unshare
    298, // perf_event_open
    304, // open_by_handle_at
    308, // setns
    310, // process_vm_readv
    311, // process_vm_writev
    312, // kcmp (blocks cross-process FD/VM inspection under Tier 2)
    313, // finit_module
    319, // memfd_create (prevents anonymous in-memory ELF exec bypassing noexec/Landlock)
    320, // kexec_file_load
    321, // bpf
    322, // execveat (prevents fd-based anonymous exec bypass)
    323, // userfaultfd
    424, // pidfd_send_signal (defense-in-depth against cross-process signaling)
    425, // io_uring_setup
    426, // io_uring_enter
    427, // io_uring_register
    428, // open_tree
    429, // move_mount
    430, // fsopen
    431, // fsconfig
    432, // fsmount
    434, // pidfd_open (blocks FD theft via pidfd_open + pidfd_getfd under Tier 2)
    438, // pidfd_getfd (blocks stealing host sockets/files/RPC FDs under Tier 2)
    442, // mount_setattr
    447, // memfd_secret
    448, // process_mrelease (blocks cross-process memory teardown under Tier 2)
];

/// Equivalent Linux aarch64 syscall numbers for cross-architecture parity (e.g., Grace/ARM nodes).
pub const DENIED_SYSCALLS_AARCH64: &[u32] = &[
    39,  // umount2
    40,  // mount
    41,  // pivot_root
    51,  // chroot
    89,  // acct
    97,  // unshare
    105, // init_module
    106, // delete_module
    116, // syslog
    117, // ptrace
    142, // reboot
    217, // add_key
    218, // request_key
    219, // keyctl
    224, // swapon
    225, // swapoff
    241, // perf_event_open
    265, // open_by_handle_at
    268, // setns
    270, // process_vm_readv
    271, // process_vm_writev
    272, // kcmp
    273, // finit_module
    279, // memfd_create
    280, // bpf
    281, // execveat
    282, // userfaultfd
    294, // kexec_file_load
    104, // kexec_load
    424, // pidfd_send_signal
    425, // io_uring_setup
    426, // io_uring_enter
    427, // io_uring_register
    428, // open_tree
    429, // move_mount
    430, // fsopen
    431, // fsconfig
    432, // fsmount
    434, // pidfd_open
    438, // pidfd_getfd
    442, // mount_setattr
    447, // memfd_secret
    448, // process_mrelease
];

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SockFilter {
    pub code: u16,
    pub jt: u8,
    pub jf: u8,
    pub k: u32,
}

#[repr(C)]
pub struct SockFprog {
    pub len: u16,
    pub filter: *const SockFilter,
}

const fn bpf_stmt(code: u16, k: u32) -> SockFilter {
    SockFilter {
        code,
        jt: 0,
        jf: 0,
        k,
    }
}

const fn bpf_jump(code: u16, k: u32, jt: u8, jf: u8) -> SockFilter {
    SockFilter { code, jt, jf, k }
}

/// Build the exact x86_64 Seccomp-BPF filter program with programmatically verified jump offsets.
pub fn build_x86_64_filter() -> Vec<SockFilter> {
    // Layout:
    //   [0..2]   Arch check (!= AUDIT_ARCH_X86_64 -> KILL)
    //   [2..4]   Load nr; check X32_SYSCALL_BIT -> KILL
    //   [4..6]   Dispatch socket / socketpair -> check_socket block
    //   [6]      Dispatch clone -> check_clone block
    //   [7]      Dispatch clone3 -> ret_enosys
    //   [8..8+D] Denylist checks (each JEQ -> ret_eperm)
    //   [allow]  RET ALLOW
    //   [check_socket] (4 insns): arg0_hi != 0 -> EPERM; arg0_lo != AF_UNIX -> EPERM; ALLOW
    //   [check_clone]  (4 insns): arg0_hi != 0 -> EPERM; arg0_lo & CLONE_NEW_MASK != 0 -> EPERM; ALLOW
    //   [ret_enosys]   RET ENOSYS
    //   [ret_eperm]    RET EPERM
    //   [ret_kill]     RET KILL_PROCESS

    let d = DENIED_SYSCALLS_X86_64.len();

    let idx_allow = 8 + d;
    let idx_check_socket = idx_allow + 1;
    let idx_check_clone = idx_check_socket + 5;
    let idx_ret_enosys = idx_check_clone + 5;
    let idx_ret_eperm = idx_ret_enosys + 1;
    let idx_ret_kill = idx_ret_eperm + 1;

    let jmp = |from: usize, to: usize| -> u8 {
        assert!(to > from, "BPF jumps must be strictly forward: {from} -> {to}");
        let delta = to - from - 1;
        assert!(
            delta <= u8::MAX as usize,
            "BPF jump overflow: {from} -> {to} (delta {delta})"
        );
        delta as u8
    };

    let mut f = Vec::with_capacity(idx_ret_kill + 1);

    // [0] Load arch
    f.push(bpf_stmt(BPF_LD | BPF_W | BPF_ABS, OFF_ARCH));
    // [1] If arch == AUDIT_ARCH_X86_64, continue; else jump to ret_kill
    f.push(bpf_jump(
        BPF_JMP | BPF_JEQ | BPF_K,
        AUDIT_ARCH_X86_64,
        0,
        jmp(1, idx_ret_kill),
    ));

    // [2] Load nr
    f.push(bpf_stmt(BPF_LD | BPF_W | BPF_ABS, OFF_NR));
    // [3] If nr & X32_SYSCALL_BIT != 0, jump to ret_kill
    f.push(bpf_jump(
        BPF_JMP | BPF_JSET | BPF_K,
        X32_SYSCALL_BIT,
        jmp(3, idx_ret_kill),
        0,
    ));

    // [4] If nr == socket -> check_socket
    f.push(bpf_jump(
        BPF_JMP | BPF_JEQ | BPF_K,
        NR_SOCKET,
        jmp(4, idx_check_socket),
        0,
    ));
    // [5] If nr == socketpair -> check_socket
    f.push(bpf_jump(
        BPF_JMP | BPF_JEQ | BPF_K,
        NR_SOCKETPAIR,
        jmp(5, idx_check_socket),
        0,
    ));
    // [6] If nr == clone -> check_clone
    f.push(bpf_jump(
        BPF_JMP | BPF_JEQ | BPF_K,
        NR_CLONE,
        jmp(6, idx_check_clone),
        0,
    ));
    // [7] If nr == clone3 -> ret_enosys
    f.push(bpf_jump(
        BPF_JMP | BPF_JEQ | BPF_K,
        NR_CLONE3,
        jmp(7, idx_ret_enosys),
        0,
    ));

    // [8..8+d] Denylist checks
    for (i, &nr) in DENIED_SYSCALLS_X86_64.iter().enumerate() {
        let pc = 8 + i;
        f.push(bpf_jump(
            BPF_JMP | BPF_JEQ | BPF_K,
            nr,
            jmp(pc, idx_ret_eperm),
            0,
        ));
    }

    // [idx_allow] Default allow
    debug_assert_eq!(f.len(), idx_allow);
    f.push(bpf_stmt(BPF_RET | BPF_K, SECCOMP_RET_ALLOW));

    // [idx_check_socket] Allow socket/socketpair ONLY when domain == AF_UNIX (args[0] == 1)
    debug_assert_eq!(f.len(), idx_check_socket);
    f.push(bpf_stmt(BPF_LD | BPF_W | BPF_ABS, OFF_ARG0_HI)); // +0
    f.push(bpf_jump(
        BPF_JMP | BPF_JEQ | BPF_K,
        0,
        0,
        jmp(idx_check_socket + 1, idx_ret_eperm),
    )); // +1
    f.push(bpf_stmt(BPF_LD | BPF_W | BPF_ABS, OFF_ARG0_LO)); // +2
    f.push(bpf_jump(
        BPF_JMP | BPF_JEQ | BPF_K,
        AF_UNIX,
        0,
        jmp(idx_check_socket + 3, idx_ret_eperm),
    )); // +3
    f.push(bpf_stmt(BPF_RET | BPF_K, SECCOMP_RET_ALLOW)); // +4

    // [idx_check_clone] Block CLONE_NEW* namespace creation via clone(flags, ...)
    debug_assert_eq!(f.len(), idx_check_clone);
    f.push(bpf_stmt(BPF_LD | BPF_W | BPF_ABS, OFF_ARG0_HI)); // +0
    f.push(bpf_jump(
        BPF_JMP | BPF_JEQ | BPF_K,
        0,
        0,
        jmp(idx_check_clone + 1, idx_ret_eperm),
    )); // +1
    f.push(bpf_stmt(BPF_LD | BPF_W | BPF_ABS, OFF_ARG0_LO)); // +2
    f.push(bpf_jump(
        BPF_JMP | BPF_JSET | BPF_K,
        CLONE_NEW_FLAGS_MASK,
        jmp(idx_check_clone + 3, idx_ret_eperm),
        0,
    )); // +3
    f.push(bpf_stmt(BPF_RET | BPF_K, SECCOMP_RET_ALLOW)); // +4

    // [idx_ret_enosys]
    debug_assert_eq!(f.len(), idx_ret_enosys);
    f.push(bpf_stmt(BPF_RET | BPF_K, SECCOMP_RET_ENOSYS));

    // [idx_ret_eperm]
    debug_assert_eq!(f.len(), idx_ret_eperm);
    f.push(bpf_stmt(BPF_RET | BPF_K, SECCOMP_RET_EPERM));

    // [idx_ret_kill]
    debug_assert_eq!(f.len(), idx_ret_kill);
    f.push(bpf_stmt(BPF_RET | BPF_K, SECCOMP_RET_KILL_PROCESS));

    f
}

#[cfg(target_os = "linux")]
pub mod linux {
    use super::*;
    use std::io;

    const SECCOMP_SET_MODE_FILTER: libc::c_uint = 1;
    const PR_SET_SECCOMP: libc::c_int = 22;
    const SECCOMP_MODE_FILTER: libc::c_ulong = 2;

    /// Install the Seccomp-BPF filter on the calling process.
    /// Requires `PR_SET_NO_NEW_PRIVS = 1` to already be set!
    pub fn apply_seccomp() -> Result<(), String> {
        #[cfg(not(target_arch = "x86_64"))]
        {
            return Err("seccomp filter currently targets x86_64 Linux".to_string());
        }

        #[cfg(target_arch = "x86_64")]
        {
            let filter = build_x86_64_filter();
            let prog = SockFprog {
                len: filter.len() as u16,
                filter: filter.as_ptr(),
            };

            let rc = unsafe {
                libc::syscall(
                    libc::SYS_seccomp,
                    SECCOMP_SET_MODE_FILTER,
                    0 as libc::c_uint,
                    &prog as *const SockFprog,
                )
            };
            if rc == 0 {
                return Ok(());
            }

            let err = io::Error::last_os_error();
            if err.raw_os_error() == Some(libc::ENOSYS) {
                let rc2 = unsafe {
                    libc::prctl(
                        PR_SET_SECCOMP,
                        SECCOMP_MODE_FILTER,
                        &prog as *const SockFprog,
                        0,
                        0,
                    )
                };
                if rc2 == 0 {
                    return Ok(());
                }
                return Err(format!(
                    "prctl(PR_SET_SECCOMP) failed: {}",
                    io::Error::last_os_error()
                ));
            }
            Err(format!("seccomp(SECCOMP_SET_MODE_FILTER) failed: {err}"))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Minimal classic BPF interpreter matching Linux kernel `struct seccomp_data` semantics
    /// to verify every jump offset and rule statically.
    fn eval_bpf(filter: &[SockFilter], arch: u32, nr: u32, arg0: u64) -> u32 {
        let mut data = [0u8; 64];
        data[0..4].copy_from_slice(&nr.to_le_bytes());
        data[4..8].copy_from_slice(&arch.to_le_bytes());
        data[16..24].copy_from_slice(&arg0.to_le_bytes());

        let mut pc: usize = 0;
        let mut a: u32 = 0;
        let mut steps = 0;
        while pc < filter.len() {
            steps += 1;
            assert!(steps < 10_000, "BPF infinite loop");
            let ins = filter[pc];
            pc += 1;
            match ins.code {
                c if c == (BPF_LD | BPF_W | BPF_ABS) => {
                    let off = ins.k as usize;
                    a = u32::from_le_bytes(data[off..off + 4].try_into().unwrap());
                }
                c if c == (BPF_JMP | BPF_JEQ | BPF_K) => {
                    pc += if a == ins.k { ins.jt } else { ins.jf } as usize;
                }
                c if c == (BPF_JMP | BPF_JSET | BPF_K) => {
                    pc += if (a & ins.k) != 0 { ins.jt } else { ins.jf } as usize;
                }
                c if c == (BPF_RET | BPF_K) => return ins.k,
                other => panic!("unsupported BPF opcode 0x{other:x}"),
            }
        }
        panic!("BPF program fell off the end without RET");
    }

    #[test]
    fn bpf_allows_normal_and_af_unix_blocks_network_and_dangerous_syscalls() {
        let f = build_x86_64_filter();

        // Wrong arch (32-bit i386 = 0x40000003) -> KILL_PROCESS
        assert_eq!(eval_bpf(&f, 0x4000_0003, 1, 0), SECCOMP_RET_KILL_PROCESS);
        // x32 syscall bit -> KILL_PROCESS
        assert_eq!(
            eval_bpf(&f, AUDIT_ARCH_X86_64, 0x4000_0001, 0),
            SECCOMP_RET_KILL_PROCESS
        );

        // Normal syscalls allowed (read=0, write=1, openat=257, execve=59)
        for nr in [0, 1, 2, 59, 257] {
            assert_eq!(eval_bpf(&f, AUDIT_ARCH_X86_64, nr, 0), SECCOMP_RET_ALLOW);
        }

        // socket / socketpair: AF_UNIX (1) allowed, everything else EPERM
        assert_eq!(
            eval_bpf(&f, AUDIT_ARCH_X86_64, NR_SOCKET, 1),
            SECCOMP_RET_ALLOW
        );
        assert_eq!(
            eval_bpf(&f, AUDIT_ARCH_X86_64, NR_SOCKETPAIR, 1),
            SECCOMP_RET_ALLOW
        );
        for domain in [2u64, 10, 16, 17, 40, (1u64 << 32) | 1] {
            // AF_INET=2, AF_INET6=10, AF_NETLINK=16, AF_PACKET=17, AF_VSOCK=40, high-bits spoof
            assert_eq!(
                eval_bpf(&f, AUDIT_ARCH_X86_64, NR_SOCKET, domain),
                SECCOMP_RET_EPERM,
                "socket domain {domain} must return EPERM"
            );
            assert_eq!(
                eval_bpf(&f, AUDIT_ARCH_X86_64, NR_SOCKETPAIR, domain),
                SECCOMP_RET_EPERM
            );
        }

        // clone: normal fork/thread allowed, CLONE_NEW* blocked
        assert_eq!(
            eval_bpf(&f, AUDIT_ARCH_X86_64, NR_CLONE, 17), // SIGCHLD
            SECCOMP_RET_ALLOW
        );
        assert_eq!(
            eval_bpf(&f, AUDIT_ARCH_X86_64, NR_CLONE, 0x1000_0000), // CLONE_NEWUSER
            SECCOMP_RET_EPERM
        );
        assert_eq!(
            eval_bpf(&f, AUDIT_ARCH_X86_64, NR_CLONE, 0x4000_0000), // CLONE_NEWNET
            SECCOMP_RET_EPERM
        );
        // clone3 -> ENOSYS (forces glibc fallback to clone)
        assert_eq!(
            eval_bpf(&f, AUDIT_ARCH_X86_64, NR_CLONE3, 0),
            SECCOMP_RET_ENOSYS
        );

        // Every denied syscall returns EPERM
        for &nr in DENIED_SYSCALLS_X86_64 {
            assert_eq!(
                eval_bpf(&f, AUDIT_ARCH_X86_64, nr, 0),
                SECCOMP_RET_EPERM,
                "syscall {nr} must return EPERM"
            );
        }

        // Explicitly assert Tier-2 FD-theft & cross-process escape syscalls are denied
        for (name, nr) in [
            ("kcmp", 312),
            ("pidfd_send_signal", 424),
            ("pidfd_open", 434),
            ("pidfd_getfd", 438),
            ("process_mrelease", 448),
        ] {
            assert!(
                DENIED_SYSCALLS_X86_64.contains(&nr),
                "{name} ({nr}) missing from DENIED_SYSCALLS_X86_64"
            );
            assert_eq!(
                eval_bpf(&f, AUDIT_ARCH_X86_64, nr, 0),
                SECCOMP_RET_EPERM,
                "{name} ({nr}) must return EPERM"
            );
        }
        for (name, nr) in [
            ("kcmp", 272),
            ("pidfd_send_signal", 424),
            ("pidfd_open", 434),
            ("pidfd_getfd", 438),
            ("process_mrelease", 448),
        ] {
            assert!(
                DENIED_SYSCALLS_AARCH64.contains(&nr),
                "{name} ({nr}) missing from DENIED_SYSCALLS_AARCH64"
            );
        }
    }
}
