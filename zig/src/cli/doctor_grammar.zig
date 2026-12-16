//! Grammar runtime discovery and ABI verification following optional_libraries.zig and mac_library.zig.
const std = @import("std");
const builtin = @import("builtin");
const checks = @import("doctor_checks.zig");
const Allocator = std.mem.Allocator;

pub const OwnedGrammarProbe = struct {
    arena: std.heap.ArenaAllocator,
    info: checks.GrammarInfo,

    pub fn deinit(self: *OwnedGrammarProbe) void {
        self.arena.deinit();
        self.* = undefined;
    }
};

pub const LibOpenStatus = enum { ok, open_failed, missing_symbols, loader_unverified };
pub const LibOpener = *const fn (path: []const u8) LibOpenStatus;

const required_grammar_symbols = [_][:0]const u8{
    "tfg_open",     "tfg_close",      "tfg_words",        "tfg_compile",
    "tfg_free",     "tfg_matcher",    "tfg_matcher_free", "tfg_accept",
    "tfg_rollback", "tfg_terminated", "tfg_fill",         "tfg_drafts",
};

const WinLibApi = if (builtin.os.tag == .windows) struct {
    extern "kernel32" fn GetFullPathNameW(name: [*:0]const u16, len: u32, buf: [*]u16, part: ?*?[*:0]u16) callconv(.winapi) u32;
    extern "kernel32" fn SetDllDirectoryW(path: [*:0]const u16) callconv(.winapi) c_int;
    extern "kernel32" fn LoadLibraryW(name: [*:0]const u16) callconv(.winapi) ?*anyopaque;
    extern "kernel32" fn GetProcAddress(module: *anyopaque, name: [*:0]const u8) callconv(.winapi) ?*anyopaque;
    extern "kernel32" fn FreeLibrary(module: *anyopaque) callconv(.winapi) c_int;
} else struct {};

/// Encodes WTF-8 `path` into a fixed null-terminated UTF-16LE buffer with preflight length check.
pub fn encodeWindowsWidePath(buf: *[1024:0]u16, path: []const u8) ?[:0]u16 {
    const need = std.unicode.calcWtf16LeLen(path) catch return null;
    if (need >= buf.len) return null;
    const n = std.unicode.wtf8ToWtf16Le(buf[0..need], path) catch return null;
    buf[n] = 0;
    return buf[0..n :0];
}

/// Attempts to open one candidate library and verify all twelve required tfg_* ABI symbols.
pub fn verifyDynLibUsable(path: []const u8) LibOpenStatus {
    if (comptime builtin.os.tag == .windows) {
        var wide: [1024:0]u16 = undefined;
        const encoded = encodeWindowsWidePath(&wide, path) orelse return .open_failed;
        const empty_dir = [_:0]u16{};
        _ = WinLibApi.SetDllDirectoryW(&empty_dir);
        var full: [1024:0]u16 = undefined;
        const load_ptr: [*:0]const u16 = blk: {
            if (std.mem.indexOfAny(u8, path, "\\/") != null) {
                for (encoded) |*ch| if (ch.* == '/') {
                    ch.* = '\\';
                };
                const fn_len = WinLibApi.GetFullPathNameW(encoded.ptr, full.len - 1, &full, null);
                if (fn_len > 0 and fn_len < full.len) {
                    full[fn_len] = 0;
                    break :blk &full;
                }
            }
            break :blk encoded.ptr;
        };
        const mod = WinLibApi.LoadLibraryW(load_ptr) orelse return .open_failed;
        defer _ = WinLibApi.FreeLibrary(mod);
        for (required_grammar_symbols) |sym| {
            if (WinLibApi.GetProcAddress(mod, sym.ptr) == null) return .missing_symbols;
        }
        return .ok;
    } else {
        if (builtin.os.tag == .linux and !builtin.link_libc and std.mem.indexOfScalar(u8, path, '/') == null) {
            return .loader_unverified;
        }
        var dl = std.DynLib.open(path) catch return .open_failed;
        defer dl.close();
        for (required_grammar_symbols) |sym| {
            if (dl.lookup(*const anyopaque, sym) == null) return .missing_symbols;
        }
        return .ok;
    }
}

/// Evaluates grammar discovery with an injectable opener and reclaimable ownership.
pub fn probeGrammarWith(
    backing: Allocator,
    io: std.Io,
    os: checks.OsKind,
    exe_dir: ?[]const u8,
    dyld_library_path: ?[]const u8,
    dyld_fallback_path: ?[]const u8,
    opener: LibOpener,
) Allocator.Error!OwnedGrammarProbe {
    var arena = std.heap.ArenaAllocator.init(backing);
    errdefer arena.deinit();
    const info = try probeGrammarInArena(&arena, io, os, exe_dir, dyld_library_path, dyld_fallback_path, opener);
    return .{ .arena = arena, .info = info };
}

/// Probes the local grammar runtime using the real OS dynamic library opener and reclaimable ownership.
pub fn probeGrammarInDir(
    backing: Allocator,
    io: std.Io,
    os: checks.OsKind,
    exe_dir: ?[]const u8,
    env: ?*const std.process.Environ.Map,
) Allocator.Error!OwnedGrammarProbe {
    const dyld_lib: ?[]const u8 = if (env) |m| m.get("DYLD_LIBRARY_PATH") else null;
    const dyld_fb: ?[]const u8 = if (env) |m| m.get("DYLD_FALLBACK_LIBRARY_PATH") else null;
    return probeGrammarWith(backing, io, os, exe_dir, dyld_lib, dyld_fb, verifyDynLibUsable);
}

/// Arena-bound grammar discovery: continues on open failure, stops on ABI mismatch.
pub fn probeGrammarInArena(
    arena: *std.heap.ArenaAllocator,
    io: std.Io,
    os: checks.OsKind,
    exe_dir: ?[]const u8,
    dyld_library_path: ?[]const u8,
    dyld_fallback_path: ?[]const u8,
    opener: LibOpener,
) Allocator.Error!checks.GrammarInfo {
    const a = arena.allocator();
    const lib = checks.grammarLibName(os);
    var info: checks.GrammarInfo = .{ .os = os, .library_name = lib, .exe_dir = if (exe_dir) |d| try a.dupe(u8, d) else "" };
    var first_bad_path: ?[]const u8 = null;
    var first_bad_err: ?[]const u8 = null;
    var loader_unverified = false;

    if (exe_dir) |dir| {
        const candidates = [_][]const []const u8{ &.{ dir, "..", "lib", lib }, &.{ dir, lib } };
        for (candidates) |parts| {
            const cand = try std.fs.path.join(a, parts);
            const st = std.Io.Dir.cwd().statFile(io, cand, .{}) catch continue;
            if (st.kind != .file) {
                if (first_bad_path == null) {
                    first_bad_path = cand;
                    first_bad_err = "path is not a regular library file";
                }
                continue;
            }
            if (st.size == 0) {
                if (first_bad_path == null) {
                    first_bad_path = cand;
                    first_bad_err = "shared library file is empty";
                }
                continue;
            }
            switch (opener(cand)) {
                .ok => {
                    info.state = .usable;
                    info.found_path = cand;
                    return info;
                },
                .missing_symbols => {
                    info.state = .found_unusable;
                    info.found_path = cand;
                    info.load_error = "missing required tfg_* ABI symbols";
                    return info;
                },
                .open_failed => {
                    if (first_bad_path == null) {
                        first_bad_path = cand;
                        first_bad_err = "shared library failed to load";
                    }
                },
                .loader_unverified => loader_unverified = true,
            }
        }
    }

    if (os == .macos) {
        const lists = [_]?[]const u8{ dyld_library_path, dyld_fallback_path orelse "/usr/lib" };
        for (lists) |maybe_list| {
            var folders = std.mem.tokenizeScalar(u8, maybe_list orelse continue, ':');
            while (folders.next()) |folder| {
                if (folder.len == 0 or folder[0] != '/') continue;
                const cand = try std.fs.path.join(a, &.{ folder, lib });
                if (std.Io.Dir.cwd().statFile(io, cand, .{})) |st| {
                    if (st.kind != .file or st.size == 0) continue;
                } else |_| {}
                switch (opener(cand)) {
                    .ok => {
                        info.state = .usable;
                        info.found_path = cand;
                        return info;
                    },
                    .missing_symbols => {
                        info.state = .found_unusable;
                        info.found_path = cand;
                        info.load_error = "missing required tfg_* ABI symbols";
                        return info;
                    },
                    .open_failed => {},
                    .loader_unverified => loader_unverified = true,
                }
            }
        }
    } else {
        switch (opener(lib)) {
            .ok => {
                info.state = .usable;
                info.found_path = lib;
                return info;
            },
            .missing_symbols => {
                info.state = .found_unusable;
                info.found_path = lib;
                info.load_error = "missing required tfg_* ABI symbols";
                return info;
            },
            .open_failed => {},
            .loader_unverified => loader_unverified = true,
        }
    }

    if (first_bad_path) |bad| {
        info.state = .found_unusable;
        info.found_path = bad;
        info.load_error = first_bad_err;
    } else if (loader_unverified) {
        info.state = .unverified;
    } else {
        info.state = .missing;
    }
    return info;
}
