//! The OS as TensorFold calls it, imported as `sys`: `c` is std.c or win_c.zig, `DynLib` is each system's loader.

const std = @import("std");
const builtin = @import("builtin");

pub const windows = builtin.os.tag == .windows;

pub const c = if (windows) @import("win_c.zig") else std.c;
/// The environment setters, on every platform: Windows through win_c.zig's wrappers, elsewhere through libc.
pub const env = if (windows) @import("win_c.zig") else struct {
    pub extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
    pub extern "c" fn unsetenv(name: [*:0]const u8) c_int;
};
pub const oom_score = @import("oom_score.zig");
pub const environment = @import("environment.zig");
pub const verify_sink = @import("environment_verify_sink.zig");
pub const tune_catalog = @import("tune_catalog.zig");
pub const atomic_file = @import("atomic_file.zig");
pub const folder_lock = @import("folder_lock.zig");
/// Original-span matching through arbitrarily nested percent encoding.
pub const credential = @import("credential.zig");
/// The rank group's key and the proof every rank connection makes before its first protocol byte.
pub const rank_auth = @import("rank_auth.zig");

/// std.posix, or its sockets, signals and limits over Winsock and console events.
pub const posix = if (windows) @import("win_posix.zig") else std.posix;

/// A library by path or by name. A bare name is never looked for in the working directory, on any system.
pub const DynLib = if (windows) WinDynLib else if (builtin.os.tag == .macos) MacDynLib else PosixDynLib;
/// --confidential's loader policy: once confined, every DynLib load outside Windows asks it first.
pub const load_policy = @import("load_policy.zig");
pub const experimental = @import("experimental.zig");
pub const process_resident = @import("process_resident.zig");
pub const memory_policy = @import("memory_policy.zig");
/// TF_METAL_IDLE_RESIDENCY_HOLD's startup gate, shared by the server and the native and direct CUDA starts.
pub const metal_idle_hold = @import("environment_metal_idle_hold_rules.zig");
/// TF_METAL_FP8_NAX41: the opt-in for the Metal 4.1 FP8 `*_nax41` pipelines of Ling, Dory and Inkling 2 (default 0).
pub const metal_fp8_nax41 = @import("environment_metal_fp8_nax41_rules.zig");
pub const machine = @import("machine.zig");
pub const working_set = @import("working_set.zig");
pub const optional_libraries = @import("optional_libraries.zig");
pub const picture_limits = @import("picture_limits.zig");

/// An environment variable's value, through libc (std.process.Environ.getPosix does not build on Windows).
pub fn getenv(name: [*:0]const u8) ?[:0]const u8 {
    return std.mem.span(c.getenv(name) orelse return null);
}

/// Windows SDK roots in preference order, as supplied by the installer or the toolchain.
pub fn hipSdkRoots() [2]?[]const u8 {
    if (!windows) return .{ null, null };
    return .{ getenv("HIP_PATH"), getenv("ROCM_PATH") };
}

/// The CUDA driver's file name: nvcuda.dll comes with the display driver on Windows.
pub const cuda_driver = if (windows) "nvcuda.dll" else "libcuda.so.1";

/// The file a loaded library's `symbol` comes from, as dladdr's dli_fname, in `buf` on Windows.
pub fn libraryOf(symbol: *const anyopaque, buf: []u8) ?[]const u8 {
    if (!windows) @compileError("libraryOf: dladdr gives the path elsewhere");
    var module: ?*anyopaque = null;
    // GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | UNCHANGED_REFCOUNT: the module holding the address, not pinned
    if (GetModuleHandleExA(0x4 | 0x2, @ptrCast(symbol), &module) == 0) return null;
    const n = GetModuleFileNameA(module, buf.ptr, @intCast(@min(buf.len, std.math.maxInt(u32))));
    return if (n == 0 or n >= buf.len) null else buf[0..n];
}

extern "kernel32" fn GetModuleHandleExA(flags: u32, name: ?[*]const u8, module: *?*anyopaque) callconv(.winapi) c_int;
extern "kernel32" fn GetModuleFileNameA(module: ?*anyopaque, name: [*]u8, size: u32) callconv(.winapi) u32;
extern "kernel32" fn GetFullPathNameW(name: [*:0]const u16, len: u32, buf: [*]u16, part: ?*?[*:0]u16) callconv(.winapi) u32;
extern "kernel32" fn LoadLibraryW(name: [*:0]const u16) callconv(.winapi) ?*anyopaque;
extern "kernel32" fn LoadLibraryExW(name: [*:0]const u16, file: ?*anyopaque, flags: u32) callconv(.winapi) ?*anyopaque;
extern "kernel32" fn GetProcAddress(module: *anyopaque, name: [*:0]const u8) callconv(.winapi) ?*anyopaque;
extern "kernel32" fn FreeLibrary(module: *anyopaque) callconv(.winapi) c_int;
extern "kernel32" fn SetDllDirectoryW(path: ?[*:0]const u16) callconv(.winapi) c_int;

/// std.DynLib on macOS, where dlopen would find a bare name in the working directory: mac_library.zig resolves it.
const MacDynLib = struct {
    inner: std.DynLib,

    pub const Error = error{FileNotFound};

    pub fn open(path: []const u8) Error!MacDynLib {
        return .{ .inner = @import("mac_library.zig").open(Dyld, path) orelse return error.FileNotFound };
    }
    pub fn openZ(path: [*:0]const u8) Error!MacDynLib {
        return open(std.mem.span(path));
    }
    pub fn close(self: *MacDynLib) void {
        self.inner.close();
    }
    pub fn lookup(self: *MacDynLib, comptime T: type, name: [:0]const u8) ?T {
        return self.inner.lookup(T, name);
    }
    const Dyld = struct {
        pub const Handle = std.DynLib;
        pub fn load(path: []const u8) ?Handle {
            if (!load_policy.allows(path)) return null; // a bare name arrives here resolved to its folder
            return std.DynLib.open(path) catch null;
        }
        pub fn variable(name: [*:0]const u8) ?[]const u8 {
            return getenv(name);
        }
    };
};

/// std.DynLib, asking --confidential's loader policy before each open.
const PosixDynLib = struct {
    inner: std.DynLib,

    pub const Error = std.DynLib.Error;

    pub fn open(path: []const u8) Error!PosixDynLib {
        if (!load_policy.allows(path)) return error.FileNotFound;
        return .{ .inner = try std.DynLib.open(path) };
    }
    pub fn openZ(path: [*:0]const u8) Error!PosixDynLib {
        return open(std.mem.span(path));
    }
    pub fn close(self: *PosixDynLib) void {
        self.inner.close();
    }
    pub fn lookup(self: *PosixDynLib, comptime T: type, name: [:0]const u8) ?T {
        return self.inner.lookup(T, name);
    }
};

const WinDynLib = struct {
    module: *anyopaque,

    pub const Error = error{ FileNotFound, NameTooLong, InvalidWtf8 };

    pub fn open(path: []const u8) Error!WinDynLib {
        return .{ .module = try @import("windows_library.zig").open(Kernel, path) };
    }
    pub fn openRestricted(path: []const u8) Error!WinDynLib {
        return .{ .module = try @import("windows_library.zig").open(RestrictedKernel, path) };
    }
    const Kernel = struct {
        pub const Handle = *anyopaque;
        pub fn fullPath(path: [:0]const u16, out: []u16) usize {
            return GetFullPathNameW(path.ptr, @intCast(out.len), out.ptr, null);
        }
        pub fn load(path: [:0]const u16) ?Handle {
            return LoadLibraryW(path.ptr);
        }
        pub fn loadAbsolute(path: [:0]const u16) ?Handle {
            const LOAD_WITH_ALTERED_SEARCH_PATH = 0x00000008;
            return LoadLibraryExW(path.ptr, null, LOAD_WITH_ALTERED_SEARCH_PATH);
        }
        /// An empty DLL directory takes the working directory out of this process's search, for a name and its imports.
        pub fn withoutWorkingDirectory() void {
            _ = SetDllDirectoryW(&[_:0]u16{});
        }
    };
    const RestrictedKernel = struct {
        pub const Handle = *anyopaque;
        pub const fullPath = Kernel.fullPath;
        pub const withoutWorkingDirectory = Kernel.withoutWorkingDirectory;
        const search_flags = 0x00000200 | 0x00000800; // APPLICATION_DIR | SYSTEM32
        pub fn load(path: [:0]const u16) ?Handle {
            return LoadLibraryExW(path.ptr, null, search_flags);
        }
        pub fn loadAbsolute(path: [:0]const u16) ?Handle {
            const LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR = 0x00000100;
            return LoadLibraryExW(path.ptr, null, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | search_flags);
        }
    };

    pub fn openZ(path: [*:0]const u8) Error!WinDynLib {
        return open(std.mem.span(path));
    }

    pub fn close(self: *WinDynLib) void {
        _ = FreeLibrary(self.module);
    }

    pub fn lookup(self: *WinDynLib, comptime T: type, name: [:0]const u8) ?T {
        const p = GetProcAddress(self.module, name.ptr) orelse return null;
        return @ptrCast(@alignCast(p));
    }
};

pub const file_identity = @import("file_identity.zig");
/// Tests only: a body run in a forked child, so code that panics fails its test without ending the binary.
pub const isolate = @import("isolate.zig");

/// Mach timebase fraction converting ticks to nanoseconds.
pub const MachTimebaseInfo = extern struct { numer: u32, denom: u32 };

/// Monotonic tick counter matching Apple Silicon's 24 MHz Mach timebase on Linux.
pub fn machAbsoluteTime() u64 {
    if (comptime builtin.os.tag.isDarwin()) return std.c.mach_absolute_time();
    if (comptime builtin.os.tag == .linux) {
        var ts: std.c.timespec = undefined;
        _ = std.c.clock_gettime(.MONOTONIC, &ts);
        const ns: u64 = @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
        return ns * 3 / 125;
    }
    return 0;
}

/// Fill the tick-to-nanosecond ratio for machAbsoluteTime().
pub fn machTimebaseInfo(info: *MachTimebaseInfo) c_int {
    if (comptime builtin.os.tag.isDarwin()) {
        var raw: std.c.mach_timebase_info_data = undefined;
        const r = std.c.mach_timebase_info(&raw);
        info.* = .{ .numer = raw.numer, .denom = raw.denom };
        return r;
    }
    info.* = .{ .numer = 125, .denom = 3 };
    return 0;
}

/// Native Darwin sysctlbyname; unsupported targets return -1.
pub fn sysctlByName(name: [*:0]const u8, oldp: ?*anyopaque, oldlenp: ?*usize, newp: ?*anyopaque, newlen: usize) c_int {
    if (comptime builtin.os.tag.isDarwin()) return std.c.sysctlbyname(name, oldp, oldlenp, newp, newlen);
    return -1;
}

test "platform clock: ticks advance across real elapsed time" {
    if (comptime !builtin.os.tag.isDarwin() and builtin.os.tag != .linux) return error.SkipZigTest;
    var info: MachTimebaseInfo = undefined;
    try std.testing.expectEqual(@as(c_int, 0), machTimebaseInfo(&info));
    try std.testing.expect(info.numer > 0 and info.denom > 0);
    const t0 = machAbsoluteTime();
    try std.Io.sleep(std.testing.io, .fromMilliseconds(5), .awake);
    const t1 = machAbsoluteTime();
    try std.testing.expect(t0 > 0 and t1 > t0);
    const elapsed_ns = @as(u128, t1 - t0) * info.numer / info.denom;
    try std.testing.expect(elapsed_ns > 0);
}
