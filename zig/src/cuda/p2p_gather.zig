//! Two ranks on one host: a stream's small all-gathers as one-shot stores into the peer's memory (CUDA IPC), no NCCL.
const std = @import("std");
const abi = @import("abi.zig");
const Driver = @import("driver.zig").Driver;
const memory = @import("memory.zig");
const launch = @import("launch.zig");
const Function = @import("module.zig").Function;
const Stream = @import("stream.zig").Stream;
const tp_group = @import("tp_group.zig");

/// glm_glue_p2p.cuh's kMaxBlocks and kFlagWords: a 128-byte flag line per block and parity.
pub const max_blocks = 32;
const flag_bytes = 128;
const threads = 512;
const block_bytes = 8 << 10; // a block a share of this many bytes, up to max_blocks

const ipc_mod = @import("ipc.zig");
const Ipc = ipc_mod.Ipc;
const IpcHandle = ipc_mod.Handle;
const ipc_lazy_enable_peer_access = ipc_mod.lazy_enable_peer_access;

/// A rank's region: inbox [2 parities][cap bytes], then flags [2 parities][max_blocks][128 bytes].
pub fn regionBytes(cap: usize) usize {
    return 2 * cap + 2 * max_blocks * flag_bytes;
}

/// Blocks for `bytes` a rank: one per 8 KiB share, 1 to max_blocks; both ranks compute it from the size alone.
pub fn blocksFor(bytes: usize) u32 {
    return @intCast(std.math.clamp(std.math.divCeil(usize, bytes, block_bytes) catch 1, 1, max_blocks));
}

/// The epoch after `e`: 0 is the flags' initial value, so the wrap lands on 2, and at 64 bits an epoch never repeats.
pub fn nextEpoch(e: u64) u64 {
    const n = e +% 1;
    return if (n == 0) 2 else n;
}

/// Teardown's mark in flags line 0's third word: a slot no kernel write touches; any nonzero value would do.
pub const farewell_mark: u32 = 0xF41E_0002;
/// How long teardown waits for the peer's farewell before freeing the region anyway; the expiry is logged.
pub const default_grace_ns: u64 = 100 * std.time.ns_per_ms;

/// What a rank tells the other while the two set up: wanted and ready, its cap, its region's handle.
const Offer = extern struct { ok: u32, cap_kib: u32, handle: IpcHandle };

pub const Gather = struct {
    d: *const Driver,
    gpa: std.mem.Allocator,
    io: std.Io, // the teardown's clock and sleeps (std.testing.io in the tests)
    ipc: Ipc,
    f: Function,
    stream: abi.Stream, // the one stream whose gathers come this way; any other stream's stay on NCCL
    rank: u32,
    cap: usize, // bytes a rank at most (the smaller rank's), a multiple of 16
    region: abi.DevicePtr = 0, // this rank's inbox and flags (the peer writes them)
    peer: abi.DevicePtr = 0, // the peer's region, opened through its handle
    status: memory.HostBuffer, // mapped words: [0] abort (the host raises it), [1..2] a failed wait's epoch (the GPU)
    status_dev: abi.DevicePtr,
    timeout_ns: u64,
    grace_ns: u64 = default_grace_ns, // the teardown's bounded wait for the peer's farewell
    peer_mapped: bool = false, // the peer opened my region: my free waits for its farewell word, bounded by grace_ns
    status_live: bool = false, // set once `status` holds its mapped words
    epoch: u64 = 1,
    gathers: u64 = 0,

    /// Both ranks call it; it returns a gather only when both wanted it and both mapped the other's region.
    pub fn open(gpa: std.mem.Allocator, io: std.Io, d: *const Driver, g: *const tp_group.Group, s: Stream, f: Function, wanted: bool, cap: usize, timeout_ns: u64) !?*Gather {
        if (g.world != 2) return null;
        const self = try gpa.create(Gather);
        var keep = false;
        var have_ipc = false;
        defer { // every error exit and the not-both-ranks-agreed exit release what was taken
            if (!keep) {
                self.farewell(); // the peer's import of my region closes before my free, or my grace runs out trying
                if (self.region != 0) _ = d.api.cuMemFree_v2(self.region);
                if (self.status_live) self.status.free();
                if (have_ipc) self.ipc.lib.close();
                gpa.destroy(self);
            }
        }
        self.* = .{ .d = d, .gpa = gpa, .io = io, .ipc = undefined, .f = f, .stream = s.handle, .rank = @intCast(g.rank), .cap = cap / 16 * 16, .status = undefined, .status_dev = 0, .timeout_ns = timeout_ns };
        var mine: Offer = .{ .ok = 0, .cap_kib = @intCast(self.cap >> 10), .handle = std.mem.zeroes(IpcHandle) };
        if (wanted and self.cap >= 16) prepare: {
            self.ipc = Ipc.load() catch break :prepare;
            have_ipc = true;
            self.status = memory.HostBuffer.allocMapped(d, 4096) catch break :prepare;
            self.status_live = true;
            @memset(self.status.bytes, 0);
            self.status_dev = self.status.device() catch break :prepare;
            if (d.api.cuMemAlloc_v2(&self.region, regionBytes(self.cap)) != abi.success) {
                self.region = 0;
                break :prepare;
            }
            if (d.api.cuMemsetD8_v2(self.region, 0, regionBytes(self.cap)) != abi.success) break :prepare;
            if (self.ipc.get(&mine.handle, self.region) != abi.success) break :prepare;
            mine.ok = 1;
        }
        var both: [2]Offer = undefined;
        try g.gather(Offer, d, s, mine, &both);
        const peer = both[1 - self.rank];
        var opened: u32 = 0;
        if (mine.ok == 1 and peer.ok == 1) {
            self.peer_mapped = true; // the peer is about to open my region: if its word never comes, grace_ns bounds my wait
            self.cap = @as(usize, @min(mine.cap_kib, peer.cap_kib)) << 10; // both ranks test the same cap
            if (self.ipc.open(&self.peer, peer.handle, ipc_lazy_enable_peer_access) == abi.success) opened = 1 else self.peer = 0;
        }
        var agreed: [2]u32 = undefined;
        try g.gather(u32, d, s, opened, &agreed);
        self.peer_mapped = agreed[1 - self.rank] == 1; // whose import actually opened: my free waits for that peer's word alone
        if (agreed[0] == 1 and agreed[1] == 1) {
            keep = true;
            return self;
        }
        return null;
    }

    /// Whether a gather on `s` of `bytes` a rank goes this way: stream and size alone decide, alike on both ranks.
    pub fn fits(x: *const Gather, s: abi.Stream, bytes: usize) bool {
        return s == x.stream and bytes > 0 and bytes <= x.cap and bytes % 16 == 0;
    }

    /// Both ranks' `bytes` from `mine` into `all` in rank order (as ncclAllGather); misaligned is an error.
    pub fn gather(x: *Gather, s: Stream, mine: abi.DevicePtr, all: abi.DevicePtr, bytes: usize) !void {
        if (mine % 16 != 0 or all % 16 != 0) return error.Misaligned;
        const flags = x.cap * 2;
        var a: launch.Args = .{};
        a.add(mine);
        a.add(all);
        a.add(@as(i64, @intCast(bytes / 16)));
        a.add(@as(c_int, @intCast(x.rank)));
        a.add(@as(c_int, @intFromBool(mine != all + x.rank * bytes)));
        a.add(x.peer);
        a.add(x.peer + flags);
        a.add(x.region);
        a.add(x.region + flags);
        a.add(@as(i64, @intCast(x.cap / 16)));
        a.add(x.epoch);
        a.add(x.timeout_ns);
        a.add(x.status_dev);
        try launch.launch(x.f, .{ .grid = .{ .x = blocksFor(bytes) }, .block = .{ .x = threads } }, s, &a);
        x.epoch = nextEpoch(x.epoch);
        x.gathers += 1;
    }

    /// An error if a wait timed out or was aborted (the host checks after a synchronize that reads a gather).
    pub fn check(x: *const Gather) !void {
        const words = x.status.slice(u32);
        const lo = @atomicLoad(u32, &words[1], .acquire);
        const hi = @atomicLoad(u32, &words[2], .acquire);
        if (lo == 0 and hi == 0) return;
        std.log.err("P2P all-gather {d} of rank {d} waited past its limit or was aborted: the peer never wrote it", .{ (@as(u64, hi) << 32) | lo, x.rank });
        return error.P2pGatherFailed;
    }

    /// Raised from any thread: a kernel still waiting for the peer gives up within a few microseconds.
    pub fn abort(x: *Gather) void {
        @atomicStore(u32, &x.status.slice(u32)[0], 1, .release);
    }

    /// Teardown leaves a farewell word in the peer's region, then waits, bounded by grace_ns, for the peer's word.
    fn farewell(x: *Gather) void {
        const at = x.cap * 2 + 8; // the flags begin after both parity slots (2 * cap bytes); a line's third word is 8 bytes into the area
        if (x.peer != 0) {
            const wrote = x.d.api.cuMemsetD32_v2(x.peer + at, farewell_mark, 1);
            if (wrote != abi.success) std.log.warn("p2p gather rank {d}: the farewell write failed ({d}); the peer's wait runs to its grace", .{ x.rank, wrote });
            _ = x.ipc.close(x.peer); // the word is in place, so the mapping closes and nothing reads the peer's region again
            x.peer = 0;
        }
        if (!x.peer_mapped or x.region == 0) return;
        var word: [4]u8 = @splat(0);
        const deadline = std.Io.Clock.awake.now(x.io).addDuration(std.Io.Duration.fromMilliseconds(@intCast(x.grace_ns / std.time.ns_per_ms)));
        while (true) {
            if (x.d.api.cuMemcpyDtoH_v2(&word, x.region + at, word.len) == abi.success and std.mem.readInt(u32, &word, .little) == farewell_mark) return;
            if (std.Io.Clock.awake.now(x.io).nanoseconds >= deadline.nanoseconds) {
                std.log.warn("p2p gather rank {d}: the peer's farewell never came within {d} ms; freeing the shared region anyway", .{ x.rank, x.grace_ns / std.time.ns_per_ms });
                return;
            }
            std.Io.sleep(x.io, .fromMilliseconds(1), .awake) catch {};
        }
    }

    pub fn deinit(x: *Gather) void {
        x.farewell(); // my word goes out and the peer's comes in (bounded) before my region frees
        if (x.region != 0) _ = x.d.api.cuMemFree_v2(x.region);
        if (x.status_live) x.status.free();
        x.ipc.lib.close();
        x.gpa.destroy(x);
    }

    /// Unbind from the group before freeing: the group's field must not outlive the gather.
    pub fn unhook(x: *Gather, g: *tp_group.Group) void {
        g.p2p = null;
        x.deinit();
    }
};

test "both ranks take the same grid and path from the size alone" {
    try std.testing.expectEqual(@as(u32, 1), blocksFor(16));
    try std.testing.expectEqual(@as(u32, 2), blocksFor(16 << 10));
    try std.testing.expectEqual(@as(u32, 16), blocksFor(128 << 10));
    try std.testing.expectEqual(@as(u32, max_blocks), blocksFor(512 << 10));
    try std.testing.expectEqual(@as(u32, max_blocks), blocksFor(4 << 20));
    try std.testing.expectEqual(@as(usize, 2 * (512 << 10) + 2 * 32 * 128), regionBytes(512 << 10));
    var x: Gather = undefined;
    x.stream = null;
    x.cap = 512 << 10;
    try std.testing.expect(x.fits(null, 16 << 10));
    try std.testing.expect(!x.fits(null, (512 << 10) + 16));
    try std.testing.expect(!x.fits(null, 24));
    try std.testing.expect(!x.fits(null, 0));
}

test "epochs never take 0 and their parities alternate across the wrap" {
    var e: u64 = 0xFFFF_FFFF_FFFF_FFFD;
    for (0..6) |_| {
        const n = nextEpoch(e);
        try std.testing.expect(n != 0);
        try std.testing.expect((n & 1) != (e & 1)); // the kernel's wait compares both words exactly, no signed read left to break
        e = n;
    }
    try std.testing.expectEqual(@as(u64, 2), nextEpoch(0xFFFF_FFFF_FFFF_FFFF));
}

const test_cap = 64 << 10;
const test_region = regionBytes(test_cap);

/// Two fake regions on one fake device: the teardown's driver calls and IPC closes land here, recorded in order.
const Fake = struct {
    const Kind = enum { write, read, close, free };
    const Ev = struct { kind: Kind, region: u32, value: u32 = 0 };
    var log: [64]Ev = undefined;
    var n: usize = 0;
    var wild: usize = 0;
    var r0: [test_region]u8 = @splat(0); // rank 0's region: inbox, then flags
    var r1: [test_region]u8 = @splat(0); // rank 1's region

    fn put(kind: Kind, region: u32, value: u32) void {
        if (n < log.len) {
            log[n] = .{ .kind = kind, .region = region, .value = value };
            n += 1;
        }
    }
    fn span(ptr: u64) ?struct { buf: []u8, region: u32 } {
        if (ptr >= @intFromPtr(&r0) and ptr < @intFromPtr(&r0) + r0.len) return .{ .buf = r0[0..], .region = 0 };
        if (ptr >= @intFromPtr(&r1) and ptr < @intFromPtr(&r1) + r1.len) return .{ .buf = r1[0..], .region = 1 };
        return null;
    }
    fn reset() void {
        n = 0;
        wild = 0;
        @memset(&r0, 0);
        @memset(&r1, 0);
    }
    fn times(kind: Kind, region: u32) usize {
        var c: usize = 0;
        for (log[0..n]) |e| if (e.kind == kind and e.region == region) {
            c += 1;
        };
        return c;
    }
    fn sawMark(region: u32) bool {
        for (log[0..n]) |e| if (e.kind == .read and e.region == region and e.value == farewell_mark) return true;
        return false;
    }
    /// Whether the first `a` on region `ra` comes before the first `b` on region `rb` in the log.
    fn before(a: Kind, ra: u32, b: Kind, rb: u32) bool {
        var seen = false;
        for (log[0..n]) |e| {
            if (e.kind == a and e.region == ra) seen = true;
            if (e.kind == b and e.region == rb) return seen;
        }
        return false;
    }

    fn set32(dst: abi.DevicePtr, value: c_uint, words: usize) callconv(.c) abi.Result {
        const s = span(dst) orelse {
            wild += 1;
            return abi.error_not_ready;
        };
        const at: usize = @intCast(dst - @intFromPtr(s.buf.ptr));
        if (at + words * 4 > s.buf.len) {
            wild += 1;
            return abi.error_not_ready;
        }
        for (0..words) |w| std.mem.writeInt(u32, s.buf[at + w * 4 ..][0..4], @intCast(value), .little);
        put(.write, s.region, @intCast(value));
        return abi.success;
    }
    fn dtoh(host: ?*anyopaque, src: abi.DevicePtr, bytes: usize) callconv(.c) abi.Result {
        const s = span(src) orelse {
            wild += 1;
            return abi.error_not_ready;
        };
        const at: usize = @intCast(src - @intFromPtr(s.buf.ptr));
        if (at + bytes > s.buf.len) {
            wild += 1;
            return abi.error_not_ready;
        }
        @memcpy(@as([*]u8, @ptrCast(host.?))[0..bytes], s.buf[at..][0..bytes]);
        put(.read, s.region, std.mem.readInt(u32, s.buf[at..][0..4], .little));
        return abi.success;
    }
    fn memFree(ptr: abi.DevicePtr) callconv(.c) abi.Result {
        const s = span(ptr) orelse {
            wild += 1;
            return abi.error_not_ready;
        };
        put(.free, s.region, 0);
        return abi.success;
    }
    fn ipcClose(ptr: abi.DevicePtr) callconv(.c) abi.Result {
        const s = span(ptr) orelse {
            wild += 1;
            return abi.error_not_ready;
        };
        put(.close, s.region, 0);
        return abi.success;
    }
    fn refuseGet(_: *ipc_mod.Handle, _: abi.DevicePtr) callconv(.c) abi.Result {
        return abi.error_not_ready;
    }
    fn refuseOpen(_: *abi.DevicePtr, _: ipc_mod.Handle, _: c_uint) callconv(.c) abi.Result {
        return abi.error_not_ready;
    }
    fn refuseRange(_: *abi.DevicePtr, _: *usize, _: abi.DevicePtr) callconv(.c) abi.Result {
        return abi.error_not_ready;
    }

    fn libOpen() !@import("sys").DynLib {
        return @import("sys").DynLib.open(if (@import("builtin").os.tag == .windows) "kernel32.dll" else if (@import("builtin").os.tag == .macos) "/usr/lib/libSystem.B.dylib" else "libc.so.6");
    }
    fn driver() !Driver {
        var d: Driver = .{ .lib = try libOpen(), .api = undefined, .func_name = null, .write_value32 = null };
        d.api.cuMemsetD32_v2 = Fake.set32;
        d.api.cuMemcpyDtoH_v2 = Fake.dtoh;
        d.api.cuMemFree_v2 = Fake.memFree;
        return d;
    }
    fn ipc(lib: @import("sys").DynLib) Ipc {
        return .{ .lib = lib, .get = refuseGet, .open = refuseOpen, .close = ipcClose, .range = refuseRange };
    }
    /// A hand-built rank: rank 0's region is r0, the peer's mapping and `peer_mapped` as the scenario needs.
    fn rank(d: *const Driver, table: Ipc, i: u32, peer_at: u64, peer_mapped: bool) Gather {
        return .{
            .d = d,
            .gpa = std.testing.allocator,
            .io = std.testing.io,
            .ipc = table,
            .f = undefined,
            .stream = null,
            .rank = i,
            .cap = test_cap,
            .region = if (i == 0) @intFromPtr(&r0) else @intFromPtr(&r1),
            .peer = peer_at,
            .status = undefined,
            .status_dev = 0,
            .timeout_ns = 0,
            .grace_ns = 2 * std.time.ns_per_ms,
            .peer_mapped = peer_mapped,
        };
    }
};

test "a one-sided open failure frees the mapped rank's region only after the importer's farewell and close" {
    Fake.reset();
    var d0 = try Fake.driver();
    var d1 = try Fake.driver();
    // rank 0 opened the peer's region; rank 1's open failed, so rank 1's region is the only one anyone imports
    const a = try std.testing.allocator.create(Gather);
    a.* = Fake.rank(&d0, Fake.ipc(try Fake.libOpen()), 0, @intFromPtr(&Fake.r1), false);
    const b = try std.testing.allocator.create(Gather);
    b.* = Fake.rank(&d1, Fake.ipc(try Fake.libOpen()), 1, 0, true);
    a.deinit(); // rank 0 owes rank 1 its farewell word and the import close, and waits for nothing itself
    b.deinit(); // rank 1 never held a mapping: its free waits for rank 0's word, already in place
    try std.testing.expectEqual(@as(usize, 0), Fake.wild);
    try std.testing.expectEqual(farewell_mark, std.mem.readInt(u32, Fake.r1[2 * test_cap + 8 ..][0..4], .little));
    try std.testing.expect(!Fake.sawMark(0)); // rank 0's free waited for nothing: rank 1 opened nothing of its own
    try std.testing.expect(Fake.sawMark(1)); // rank 1's poll met rank 0's word: its free is confirmed, not a guess
    try std.testing.expect(Fake.before(.write, 1, .close, 1)); // the word lands before the mapping closes
    try std.testing.expect(Fake.before(.close, 1, .free, 1)); // rank 0's import closes before rank 1's region frees
    try std.testing.expectEqual(@as(usize, 1), Fake.times(.free, 0));
    try std.testing.expectEqual(@as(usize, 1), Fake.times(.free, 1));
}

test "a staggered shutdown frees the first rank on its grace and the second on the peer's word" {
    Fake.reset();
    var d0 = try Fake.driver();
    var d1 = try Fake.driver();
    const a = try std.testing.allocator.create(Gather);
    a.* = Fake.rank(&d0, Fake.ipc(try Fake.libOpen()), 0, @intFromPtr(&Fake.r1), true);
    const b = try std.testing.allocator.create(Gather);
    b.* = Fake.rank(&d1, Fake.ipc(try Fake.libOpen()), 1, @intFromPtr(&Fake.r0), true);
    a.deinit(); // first down: the word goes out, the wait runs to the grace (the peer is still up), the region frees
    b.deinit(); // second down: its own word went in first, the peer's word is in place, the free is confirmed
    try std.testing.expectEqual(@as(usize, 0), Fake.wild);
    try std.testing.expect(Fake.before(.write, 1, .close, 1)); // rank 0: the word lands, then its mapping closes
    try std.testing.expect(Fake.before(.close, 1, .free, 0)); // rank 0: its import closes before its own region frees
    try std.testing.expect(!Fake.sawMark(0)); // rank 0's wait ran to the grace: the peer had not torn down yet
    try std.testing.expect(Fake.before(.free, 0, .write, 0)); // rank 1 tears down after rank 0 already freed on its grace
    try std.testing.expect(Fake.sawMark(1)); // rank 1's wait met rank 0's word: its free is confirmed, not a guess
    try std.testing.expect(Fake.before(.close, 1, .free, 1)); // rank 1's region frees only after rank 0's import closed
}
