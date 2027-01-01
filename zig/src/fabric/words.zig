//! Ordered mailbox words: MCDMA's libmcdma-rpc (ABI 1, rpc/mcdma_rpc.h) by dlopen, or its same rules in Zig.
const std = @import("std");
const platform = @import("sys");
const builtin = @import("builtin");
const layout = @import("layout.zig");

pub const abi: u32 = 1;

pub const Error = platform.optional_libraries.Failure || error{ LibraryUnavailable, MissingSymbol, WrongAbi };

/// A release store and an acquire wait on a mailbox word; wait returns the word, or 0 at the timeout.
pub const Words = struct {
    ptr: ?*anyopaque,
    store_fn: *const fn (ptr: ?*anyopaque, w: *u64, value: u64) void,
    wait_fn: *const fn (ptr: ?*anyopaque, w: *const u64, seq: u32, equal: bool, spin_ns: u64, timeout_ns: u64) u64,

    pub fn store(ws: Words, w: *u64, value: u64) void {
        ws.store_fn(ws.ptr, w, value);
    }

    /// Wait until the word's sequence equals `seq` (equal) or is non-zero and differs from it (not equal).
    pub fn wait(ws: Words, w: *const u64, seq: u32, equal: bool, spin_ns: u64, timeout_ns: u64) u64 {
        return ws.wait_fn(ws.ptr, w, seq, equal, spin_ns, timeout_ns);
    }
};

/// An acquire load; the library has none, and applications that can order loads themselves need none.
pub fn load(w: *const u64) u64 {
    return @atomicLoad(u64, w, .acquire);
}

/// CLOCK_MONOTONIC in nanoseconds, the clock libmcdma-rpc waits on.
pub fn nowNs() u64 {
    var ts: platform.c.timespec = undefined;
    _ = platform.c.clock_gettime(platform.c.CLOCK.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * std.time.ns_per_s + @as(u64, @intCast(ts.nsec));
}

/// Sleep about `ns` nanoseconds (the library's short step between polls).
pub fn pause(ns: u64) void {
    const ts: platform.c.timespec = .{ .sec = @intCast(ns / std.time.ns_per_s), .nsec = @intCast(ns % std.time.ns_per_s) };
    _ = platform.c.nanosleep(&ts, null);
}

pub fn checkedNowNs() error{ClockUnavailable}!u64 {
    var ts: platform.c.timespec = undefined;
    if (platform.c.clock_gettime(platform.c.CLOCK.MONOTONIC, &ts) != 0 or ts.sec < 0 or ts.nsec < 0 or ts.nsec >= std.time.ns_per_s) return error.ClockUnavailable;
    return @as(u64, @intCast(ts.sec)) * std.time.ns_per_s + @as(u64, @intCast(ts.nsec));
}

/// The library's rules in Zig, for in-process fakes and for checking the library against them.
pub const native: Words = .{ .ptr = null, .store_fn = nativeStore, .wait_fn = nativeWait };

fn nativeStore(_: ?*anyopaque, w: *u64, value: u64) void {
    @atomicStore(u64, w, value, .release);
}

/// Spins checked between monotonic clock reads inside `nativeWait` while within `spin_ns`.
pub const spin_batch: u32 = 64;

fn seqMatches(value: u64, seq: u32, equal: bool) bool {
    const current = layout.seqOf(value);
    return if (equal) current == seq else current != 0 and current != seq;
}

/// Wait on `w` with deferred clock entry and batched spin-loop checks (zero clock reads on immediate match).
pub fn waitWith(
    w: *const u64,
    seq: u32,
    equal: bool,
    spin_ns: u64,
    timeout_ns: u64,
    comptime clockNow: fn () u64,
    comptime sleepFn: fn (u64) void,
) u64 {
    const first = load(w);
    if (seqMatches(first, seq, equal)) return first;
    if (timeout_ns == 0) return 0;
    const start = clockNow();
    var elapsed: u64 = 0;
    while (true) {
        if (elapsed < spin_ns) {
            for (0..spin_batch) |_| {
                std.atomic.spinLoopHint();
                const value = load(w);
                if (seqMatches(value, seq, equal)) return value;
            }
        } else {
            sleepFn(20_000);
            const value = load(w);
            if (seqMatches(value, seq, equal)) return value;
        }
        elapsed = clockNow() -| start;
        if (elapsed >= timeout_ns) return 0;
    }
}

fn nativeWait(_: ?*anyopaque, w: *const u64, seq: u32, equal: bool, spin_ns: u64, timeout_ns: u64) u64 {
    return waitWith(w, seq, equal, spin_ns, timeout_ns, nowNs, pause);
}

const AbiFn = *const fn () callconv(.c) u32;
const WaitFn = *const fn (w: *const volatile u64, seq: u32, want_equal: c_int, spin_ns: u64, timeout_ns: u64) callconv(.c) u64;
const StoreFn = *const fn (w: *volatile u64, value: u64) callconv(.c) void;
const WrapFn = *const fn (memory: ?*anyopaque, length: usize) callconv(.c) ?*anyopaque;
const ContentsFn = *const fn (buffer: ?*anyopaque) callconv(.c) ?*anyopaque;
const ReleaseFn = *const fn (buffer: ?*anyopaque) callconv(.c) void;

/// Where MCDMA installs the helper (rpc/Makefile PREFIX=/usr/local), after MCDMA_RPC_LIBRARY.
const default_paths = platform.optional_libraries.rpcPaths(builtin.os.tag);

/// libmcdma-rpc opened at run time; the three Metal functions are optional, as the header says.
pub const Library = struct {
    lib: platform.DynLib,
    abi_fn: AbiFn,
    wait_word: WaitFn,
    store_word: StoreFn,
    metal_wrap: ?WrapFn = null,
    metal_contents: ?ContentsFn = null,
    metal_release: ?ReleaseFn = null,

    /// Open `path`, else MCDMA_RPC_LIBRARY, else the install prefix; refuse any ABI but 1.
    pub fn open(path: ?[:0]const u8) Error!Library {
        if (path) |p| return openPath(p);
        if (platform.c.getenv("MCDMA_RPC_LIBRARY")) |env| {
            const p = std.mem.span(env);
            if (p.len > 0) return openPath(p);
        }
        return openCandidates(default_paths);
    }

    pub fn openCandidates(paths: []const [:0]const u8) Error!Library {
        for (paths) |p| return openCandidate(p) catch |err| switch (err) {
            error.LibraryUnavailable => continue,
            error.McdmaRpcUnavailable => return platform.optional_libraries.unavailable(.mcdma_rpc),
            else => return err,
        };
        return platform.optional_libraries.unavailable(.mcdma_rpc);
    }

    pub fn openPath(path: [:0]const u8) Error!Library {
        return openCandidate(path) catch |err| switch (err) {
            error.LibraryUnavailable, error.McdmaRpcUnavailable => return platform.optional_libraries.unavailable(.mcdma_rpc),
            else => return err,
        };
    }

    fn openCandidate(path: [:0]const u8) Error!Library {
        var lib = platform.DynLib.openZ(path.ptr) catch return error.LibraryUnavailable;
        errdefer lib.close();
        var l: Library = .{
            .lib = lib,
            .abi_fn = lib.lookup(AbiFn, "mcdma_rpc_abi") orelse return error.McdmaRpcUnavailable,
            .wait_word = lib.lookup(WaitFn, "mcdma_rpc_wait_word") orelse return error.McdmaRpcUnavailable,
            .store_word = lib.lookup(StoreFn, "mcdma_rpc_store_word") orelse return error.McdmaRpcUnavailable,
        };
        if (l.abi_fn() != abi) return error.WrongAbi;
        if (builtin.os.tag == .macos) {
            l.metal_wrap = l.lib.lookup(WrapFn, "mcdma_rpc_metal_wrap");
            l.metal_contents = l.lib.lookup(ContentsFn, "mcdma_rpc_metal_contents");
            l.metal_release = l.lib.lookup(ReleaseFn, "mcdma_rpc_metal_release");
        }
        return l;
    }

    pub fn close(l: *Library) void {
        l.lib.close();
    }

    pub fn words(l: *Library) Words {
        return .{ .ptr = l, .store_fn = libStore, .wait_fn = libWait };
    }

    /// A Metal id<MTLBuffer> aliasing page-aligned `memory`, so the GPU reads what the NIC wrote; null without one.
    pub fn metalWrap(l: *const Library, memory: []align(std.heap.page_size_min) u8) ?*anyopaque {
        const wrap = l.metal_wrap orelse return null;
        const contents = l.metal_contents orelse return null;
        const buffer = wrap(memory.ptr, memory.len) orelse return null;
        if (contents(buffer) != @as(?*anyopaque, memory.ptr)) {
            l.metalRelease(buffer);
            return null;
        }
        return buffer;
    }

    /// Release a buffer from metalWrap; the memory stays mapped.
    pub fn metalRelease(l: *const Library, buffer: *anyopaque) void {
        if (l.metal_release) |release| release(buffer);
    }

    fn libStore(ptr: ?*anyopaque, w: *u64, value: u64) void {
        const l: *Library = @ptrCast(@alignCast(ptr.?));
        l.store_word(w, value);
    }

    fn libWait(ptr: ?*anyopaque, w: *const u64, seq: u32, equal: bool, spin_ns: u64, timeout_ns: u64) u64 {
        const l: *Library = @ptrCast(@alignCast(ptr.?));
        return l.wait_word(w, seq, @intFromBool(equal), spin_ns, timeout_ns);
    }
};

test "native waits follow the library's sequence rule" {
    var w: u64 = 0;
    try std.testing.expectEqual(@as(u64, 0), native.wait(&w, 7, true, 1000, 2_000_000));
    try std.testing.expectEqual(@as(u64, 0), native.wait(&w, 7, false, 1000, 2_000_000));
    native.store(&w, layout.word(7, 12));
    try std.testing.expectEqual(layout.word(7, 12), native.wait(&w, 7, true, 1000, 2_000_000));
    try std.testing.expectEqual(@as(u64, 0), native.wait(&w, 7, false, 1000, 2_000_000));
    try std.testing.expectEqual(layout.word(7, 12), native.wait(&w, 6, false, 1000, 2_000_000));
    const began = nowNs();
    try std.testing.expectEqual(@as(u64, 0), native.wait(&w, 9, true, 0, 30_000_000));
    try std.testing.expect(nowNs() - began >= 30_000_000);
}

test "a missing library is reported, not guessed" {
    const log_level = std.testing.log_level;
    std.testing.log_level = .err;
    defer std.testing.log_level = log_level;
    try std.testing.expectError(error.McdmaRpcUnavailable, Library.openPath("/nonexistent/libmcdma-rpc.dylib"));
}

test "waitWith skips clock reads on immediate match and batches spin clock checks" {
    const t = std.testing;
    const Clock = struct {
        var reads: u32 = 0;
        var sleeps: u32 = 0;
        var ns: u64 = 10_000;
        var step_ns: u64 = 400;
        fn read() u64 {
            reads += 1;
            const cur = ns;
            ns += step_ns;
            return cur;
        }
        fn sleep(_: u64) void {
            sleeps += 1;
        }
    };

    // 1. Already-matched word returns immediately with zero clock reads or sleeps.
    var w: u64 = layout.word(5, 99);
    Clock.reads = 0;
    Clock.sleeps = 0;
    try t.expectEqual(w, waitWith(&w, 5, true, 1000, 2000, Clock.read, Clock.sleep));
    try t.expectEqual(@as(u32, 0), Clock.reads);
    try t.expectEqual(@as(u32, 0), Clock.sleeps);

    // 2. Zero timeout returns 0 immediately without calling clockNow or sleep.
    w = 0;
    Clock.reads = 0;
    Clock.sleeps = 0;
    try t.expectEqual(@as(u64, 0), waitWith(&w, 5, true, 1000, 0, Clock.read, Clock.sleep));
    try t.expectEqual(@as(u32, 0), Clock.reads);
    try t.expectEqual(@as(u32, 0), Clock.sleeps);

    // 3. Spin window runs batched spins before transitioning to sleeps and timing out.
    Clock.reads = 0;
    Clock.sleeps = 0;
    Clock.ns = 10_000;
    Clock.step_ns = 400;
    try t.expectEqual(@as(u64, 0), waitWith(&w, 5, true, 800, 1200, Clock.read, Clock.sleep));
    // Clock reads: t0=10000 (spin1), 10400 (spin2), 10800 (sleep1), 11200 (elapsed=1200 >= 1200 -> timeout).
    try t.expectEqual(@as(u32, 4), Clock.reads);
    try t.expectEqual(@as(u32, 1), Clock.sleeps);
}
