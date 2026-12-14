//! Two Macs' tensor-parallel exchanges in a command buffer over MCDMA, and rank 0's commands to rank 1.
const std = @import("std");
const platform = @import("sys");
const mtl = @import("metal");
const fabric = @import("fabric");
const sources = @import("kernel_sources");
const failure = @import("peer_failure.zig");
const settings = @import("tp_settings.zig");

pub const Settings = settings.Settings;
pub const Ref = @import("exlr8_projection.zig").Ref;

const PAGE = 16384;
fn pages(n: usize) usize {
    return (n + PAGE - 1) / PAGE * PAGE;
}
/// A command's words at most: a 262,144-token prompt and its head.
pub const command_words = 262144 + 64;
const CMD_BYTES = pages(8 + 4 * command_words);
const JOBS = 4096;

/// The window on both Macs: parts in and out by parity (a page before each out), commands in and out, flags, GPU words.
const Layout = struct {
    slot: usize,

    fn recv(l: Layout, x: u64) usize {
        return @as(usize, @intCast(x % 2)) * l.slot;
    }
    fn send(l: Layout, x: u64) usize {
        return 2 * l.slot + @as(usize, @intCast(x % 2)) * (PAGE + l.slot) + PAGE;
    }
    fn cmdIn(l: Layout) usize {
        return 4 * l.slot + 2 * PAGE;
    }
    fn cmdOut(l: Layout) usize {
        return l.cmdIn() + CMD_BYTES + PAGE;
    }
    fn flags(l: Layout) usize {
        return l.cmdOut() + CMD_BYTES;
    }
    fn sync(l: Layout) usize {
        return l.flags() + PAGE;
    }
    fn window(l: Layout) usize {
        return l.sync() + PAGE;
    }
};
const FLAG = 0; // u64 in the flag page: the last exchange whose peer part has landed
const HELLO = 64;
const CMD_FLAG = 128; // u64, at rank 1: the last command rank 0 has written
const CMD_ACK = 192; // u64, at rank 0: the last command rank 1 has copied out
const READY = 256; // u64: the peer has loaded its model
const BEAT = 320; // u64: the peer's sending thread beats here once a second while it runs

/// Mach's clock: 24 MHz, so a millisecond is 24,000 ticks.
const ticks_per_ms: u64 = 24_000;
/// How often each Mac's sending thread beats; a beat is one 8-byte signal.
const beat_ms: u64 = 1_000;
/// A peer that beat once and then stays silent this long is gone or wedged: 60 missed beats, never a slow load.
pub const peer_silent_ms: u64 = 60_000;
/// Rank 0's wait for rank 1 to take the last command: the bound `send` has always had.
const cmd_ack_ms: u64 = 60_000;

threadlocal var raised = false;

/// This thread at the user-interactive QoS once: busy CPUs must not delay the pair's sends and commands.
pub fn raise() void {
    if (raised) return;
    if (comptime @import("builtin").os.tag == .macos) _ = platform.c.pthread_set_qos_class_self_np(.USER_INTERACTIVE, 0);
    raised = true;
}

/// Whether 32-bit counter a has reached b across the wrap.
fn reached(a: u32, b: u32) bool {
    return @as(i32, @bitCast(a -% b)) >= 0;
}

const PairRows = extern struct { width: u32, stride: u32, rank: u32, x: u32, eps: f32, pad0: f32 = 0, pad1: f32 = 0, pad2: f32 = 0 };

pub const Pair = struct {
    pub const failure_default = error.PairLinkFailed;
    pub const silent_error = error.PairPeerSilent;
    pub const down_error = error.PairPeerDown;
    pub const quarantine = failure.note;
    pub const healthSource = failure.health;
    failure_code: std.atomic.Value(u32) = .init(0),
    follower_done: std.atomic.Value(bool) = .init(false),
    peer_probe: ?failure.Probe = null,
    benchmark_group: ?[]const u8 = null,
    benchmark_allocator: ?std.mem.Allocator = null,
    rank: u32,
    peer: u32,
    /// One Mac, no link: `part` slots fold locally and every wait is a no-op.
    solo: bool = false,
    l: Layout,
    ep: *fabric.mcdma.Endpoint,
    rd: fabric.rdma.Rdma,
    win: []u8,
    wbuf: mtl.Buffer,
    add_rms: mtl.Pipeline,
    argmax_pipe: mtl.Pipeline,
    pick_pipe: mtl.Pipeline,
    /// Exchanges encoded so far: the same count on both Macs.
    x: u64 = 0,
    bytes: []u32,
    queued: std.atomic.Value(u32) = .init(0),
    thread: ?std.Thread = null,
    stop: std.atomic.Value(bool) = .init(false),
    failed: std.atomic.Value(bool) = .init(false),
    /// Commands sent (rank 0) or taken (rank 1) so far.
    cmd: u64 = 0,
    /// Beats this Mac sent; and how long a beating peer may stay silent (tests shorten it).
    beats: u64 = 0,
    silent_ms: u64 = peer_silent_ms,

    /// Connect to the peer named in `settings_path` (speed-up mode's file), exchanges up to `bytes`, and start sending.
    pub fn init(gpa: std.mem.Allocator, io: std.Io, device: mtl.Device, settings_path: []const u8, bytes: usize) !*Pair {
        const l: Layout = .{ .slot = pages(bytes) };
        const text = try std.Io.Dir.cwd().readFileAlloc(io, settings_path, gpa, .limited(1 << 20));
        const s = try settings.read(gpa, text);
        if (s.rank > 1 or s.links.len != 1) return error.PairTwoRanksOneLink;
        const lib = try gpa.dupeSentinel(u8, s.library, 0);
        const ep = try fabric.mcdma.Endpoint.create(gpa, lib, .{ .rank = s.rank, .ranks = 2, .window_bytes = l.window(), .staging_bytes = 4 << 20, .links = s.links, .timeout_ns = 60 * std.time.ns_per_s, .connect_timeout_ns = 300 * std.time.ns_per_s });
        errdefer ep.deinit();
        const rd = ep.rdma();
        const win = rd.window();
        const lib_m = try mtl.Library.fromSource(device, sources.core_pair, mtl.CompileOptions.mlx());
        defer lib_m.deinit();
        const p = try gpa.create(Pair);
        p.* = .{
            .benchmark_allocator = gpa,
            .rank = s.rank,
            .peer = 1 - s.rank,
            .l = l,
            .ep = ep,
            .peer_probe = failure.probe(ep),
            .rd = rd,
            .win = win,
            .wbuf = try device.bufferNoCopy(win.ptr, win.len, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked),
            .add_rms = try mtl.Pipeline.init(device, lib_m, "pair_add_rms", false),
            .argmax_pipe = try mtl.Pipeline.init(device, lib_m, "pair_argmax", false),
            .pick_pipe = try mtl.Pipeline.init(device, lib_m, "pair_pick", false),
            .bytes = try gpa.alloc(u32, JOBS),
        };
        // both Macs up before the first exchange: a word each way
        p.benchmark_group = try @import("benchmark_group.zig").metal(gpa, io, device, rd, l.flags() + 4096, l.flags() + HELLO, 2);
        errdefer if (p.benchmark_group) |b| gpa.free(b);
        p.thread = try std.Thread.spawn(.{}, service, .{p});
        return p;
    }

    /// One Mac, no link: the exchange slots stage in a private buffer and `addRms`/`argmax` fold them locally.
    pub fn initSolo(gpa: std.mem.Allocator, device: mtl.Device, bytes: usize) !*Pair {
        const l: Layout = .{ .slot = pages(bytes) };
        const lib_m = try mtl.Library.fromSource(device, sources.core_pair, mtl.CompileOptions.mlx());
        defer lib_m.deinit();
        const p = try gpa.create(Pair);
        p.* = .{
            .benchmark_allocator = gpa,
            .rank = 0,
            .peer = 0,
            .solo = true,
            .l = l,
            .ep = undefined,
            .rd = undefined,
            .win = &.{},
            .wbuf = try device.buffer(l.window(), mtl.ResourceOptions.private | mtl.ResourceOptions.untracked),
            .add_rms = try mtl.Pipeline.init(device, lib_m, "pair_solo_add_rms", false),
            .argmax_pipe = try mtl.Pipeline.init(device, lib_m, "pair_solo_argmax", false),
            .pick_pipe = undefined,
            .bytes = try gpa.alloc(u32, JOBS),
        };
        return p;
    }

    /// The world's size: the linked pair, or this one Mac.
    pub fn ranks(p: *const Pair) u32 {
        return if (p.solo) 1 else 2;
    }

    /// Rank 0 tells rank 1 it is done (its `next` returns null); then the sending thread and the link close.
    pub fn deinit(p: *Pair) void {
        if (p.solo) {
            p.wbuf.deinit();
            if (p.benchmark_allocator) |a| a.free(p.bytes);
        } else {
            if (p.rank == 0 and !p.failed.load(.acquire)) p.send(0, &.{}) catch {};
            p.rd.flush() catch {};
            p.stop.store(true, .release);
            if (p.thread) |t| t.join();
            p.ep.deinit();
        }
        if (p.benchmark_allocator) |a| if (p.benchmark_group) |b| a.free(b);
    }

    fn word64(p: *const Pair, off: usize) *u64 {
        return @ptrCast(@alignCast(p.win.ptr + off));
    }
    fn word32(p: *const Pair, off: usize) *u32 {
        return @ptrCast(@alignCast(p.win.ptr + off));
    }

    /// GPU waits that gave up (a peer that never answered): nonzero means the run is invalid.
    pub fn gaveUp(p: *const Pair) u32 {
        if (p.solo) return 0;
        return @atomicLoad(u32, p.word32(p.l.sync() + 16 * 4), .acquire);
    }

    /// Where the next exchange's part goes (rows x width fp32, rows packed): the producer writes it here.
    pub fn part(p: *const Pair) Ref {
        return .{ .buf = p.wbuf, .off = p.l.send(p.x + 1) };
    }

    fn queue(p: *Pair, bytes: usize) u32 {
        p.x += 1;
        const x: u32 = @truncate(p.x);
        p.bytes[x % JOBS] = @intCast(bytes);
        p.queued.store(x, .release);
        return x;
    }

    /// After `part()` was written: send it, wait for the peer's, h += the parts (solo folds its own), y = rms(h) w.
    pub fn addRms(p: *Pair, e: mtl.ComputeEncoder, h: Ref, w: Ref, y: Ref, rows: u32, width: u32, eps: f32) void {
        const x = p.queue(@as(usize, rows) * width * 4);
        if (p.solo) {
            e.setPipeline(p.add_rms);
            e.setValue(PairRows{ .width = width, .stride = width, .rank = p.rank, .x = x, .eps = eps }, 0);
            e.setBuffer(p.wbuf, p.l.send(x), 1);
            e.setBuffer(h.buf, h.off, 2);
            e.setBuffer(w.buf, w.off, 3);
            e.setBuffer(y.buf, y.off, 4);
            e.dispatchGroups(.{ .width = rows }, .{ .width = 256 });
            return;
        }
        e.setPipeline(p.add_rms);
        e.setBuffer(p.wbuf, p.l.sync(), 0);
        e.setBuffer(p.wbuf, p.l.flags() + FLAG, 1);
        e.setValue(PairRows{ .width = width, .stride = width, .rank = p.rank, .x = x, .eps = eps }, 2);
        e.setBuffer(p.wbuf, p.l.send(x), 3);
        e.setBuffer(p.wbuf, p.l.recv(x), 4);
        e.setBuffer(h.buf, h.off, 5);
        e.setBuffer(w.buf, w.off, 6);
        e.setBuffer(y.buf, y.off, 7);
        e.dispatchGroups(.{ .width = rows }, .{ .width = 256 });
    }

    /// Each row's pick over the world's logits (this one's n columns from id lo, row stride `stride`) into picks.
    pub fn argmax(p: *Pair, e: mtl.ComputeEncoder, logits: Ref, stride: u32, lo: u32, n: u32, rows: u32, picks: Ref) void {
        const x = p.queue(@as(usize, rows) * 8);
        if (p.solo) {
            e.setPipeline(p.argmax_pipe);
            e.setBuffer(logits.buf, logits.off, 0);
            e.setValue([4]u32{ stride, lo, n, 0 }, 1);
            e.setBuffer(picks.buf, picks.off, 2);
            e.dispatchGroups(.{ .width = rows }, .{ .width = 1024 });
            return;
        }
        e.setPipeline(p.argmax_pipe);
        e.setBuffer(logits.buf, logits.off, 0);
        e.setValue([4]u32{ stride, lo, n, 0 }, 1);
        e.setBuffer(p.wbuf, p.l.send(x), 2);
        e.dispatchGroups(.{ .width = rows }, .{ .width = 1024 });
        e.barrier();
        e.setPipeline(p.pick_pipe);
        e.setBuffer(p.wbuf, p.l.sync(), 0);
        e.setBuffer(p.wbuf, p.l.flags() + FLAG, 1);
        e.setValue([2]u32{ rows, x }, 2);
        e.setBuffer(p.wbuf, p.l.send(x), 3);
        e.setBuffer(p.wbuf, p.l.recv(x), 4);
        e.setBuffer(picks.buf, picks.off, 5);
        e.dispatchGroups(.{ .width = 1 }, .{ .width = 32 });
    }

    /// Rank 0: command `kind` (never 0, which ends rank 1's loop) and its words, once rank 1 took the one before.
    pub fn send(p: *Pair, kind: u32, words: []const u32) !void {
        if (p.rank != 0 or p.solo) return error.FollowsPeer;
        if (words.len > command_words) return error.CommandTooLong;
        raise();
        try p.reach(p.l.flags() + CMD_ACK, p.cmd, .deadline);
        p.cmd += 1;
        const head: [2]u32 = .{ kind, @intCast(words.len) };
        const out = p.l.cmdOut();
        @memcpy(p.win[out..][0..8], std.mem.asBytes(&head));
        @memcpy(p.win[out + 8 ..][0 .. 4 * words.len], std.mem.sliceAsBytes(words));
        try p.ep.writeSignalFrom(p.peer, out, p.l.cmdIn(), 8 + 4 * words.len, p.l.flags() + CMD_FLAG, p.cmd);
    }

    /// Rank 1: rank 0's next command's words into `out` and its kind; null once rank 0 is done or this Mac stops.
    pub fn next(p: *Pair, gpa: std.mem.Allocator, out: *std.ArrayList(u32)) !?u32 {
        if (p.solo) return error.FollowsPeer;
        raise();
        p.reach(p.l.flags() + CMD_FLAG, p.cmd + 1, .peer_alive) catch |err| return if (err == error.PairStopped) null else err;
        p.cmd += 1;
        const in = p.l.cmdIn();
        const head: *const [2]u32 = @ptrCast(@alignCast(p.win.ptr + in));
        if (head[1] > command_words) return error.CommandOutOfStep;
        out.clearRetainingCapacity();
        try out.appendSlice(gpa, @as([*]const u32, @ptrCast(@alignCast(p.win.ptr + in + 8)))[0..head[1]]);
        const kind = head[0];
        try p.rd.signal(p.peer, p.l.flags() + CMD_ACK, p.cmd);
        return if (kind == 0) null else kind;
    }

    /// Both Macs loaded before the first command: a word each way, waited for while the peer beats.
    pub fn ready(p: *Pair) !void {
        if (p.solo) return;
        try p.rd.signal(p.peer, p.l.flags() + READY, 1);
        try p.reach(p.l.flags() + READY, 1, .peer_alive);
    }

    /// This Mac's command wait ends (rank 1 at close).
    pub fn stopFollowing(p: *Pair) void {
        p.stop.store(true, .release);
    }

    /// Until this Mac's word at `off` reaches `value`: 60 s (`.deadline`), or while a peer that beat still beats.
    fn reach(p: *Pair, off: usize, value: u64, bound: Bound) !void {
        return p.reachWith(@import("../families/flashnext/tp_request_wait.zig").Clock, off, value, bound);
    }
    pub const Bound = enum { deadline, peer_alive };
    /// Spins the short handoffs' poll count, then sleeps 20 us a poll; the transport is read once a waited millisecond.
    pub fn reachWith(p: *Pair, comptime C: type, off: usize, value: u64, bound: Bound) !void {
        const t0 = try C.now();
        var beat = @atomicLoad(u64, p.word64(p.l.flags() + BEAT), .acquire);
        var heard = t0;
        var spins: usize = 0;
        var gate: failure.Gate = .{};
        try failure.checkFailed(p);
        while (@atomicLoad(u64, p.word64(off), .acquire) < value) {
            try failure.checkFailed(p);
            if (p.stop.load(.acquire)) return error.PairStopped;
            const t = try C.now();
            if (gate.due(t -% t0)) try failure.check(p);
            if (bound == .deadline and t -% t0 > cmd_ack_ms * std.time.ns_per_ms) {
                failure.note(p, error.PairPeerSilent);
                return error.PairPeerSilent;
            }
            const now_beat = @atomicLoad(u64, p.word64(p.l.flags() + BEAT), .acquire);
            if (now_beat != beat) {
                beat = now_beat;
                heard = t;
            } else if (bound == .peer_alive and beat != 0 and t -% heard > p.silent_ms * std.time.ns_per_ms) {
                std.log.err("pair rank {d}: the peer's beat stopped {d} s ago (beat {d}): it is gone or its link is wedged; restart both processes", .{ p.rank, p.silent_ms / 1000, beat });
                failure.note(p, error.PairPeerSilent);
                return error.PairPeerSilent;
            }
            spins += 1;
            if (spins > @import("../families/flashnext/tp_poll.zig").spin_polls) C.pause(20_000) else std.atomic.spinLoopHint();
        }
    }

    /// Each exchange the GPU posts goes to the peer, then its flag; a failed link lands its own flags (no GPU hang).
    fn service(p: *Pair) void {
        raise();
        var next_x: u32 = 1;
        var idle: usize = 0;
        var beat_at: u64 = 0;
        var probe_at: u64 = 0;
        while (!p.stop.load(.acquire)) {
            const now = platform.machAbsoluteTime();
            if (now -% probe_at >= 24_000) {
                probe_at = now;
                if (failure.poll(p, p.word64(p.l.flags() + FLAG), next_x -% 1)) |err|
                    std.log.err("pair rank {d}: peer lost: {s}", .{ p.rank, @errorName(err) });
            }
            if (!p.failed.load(.acquire) and (beat_at == 0 or now -% beat_at > beat_ms * ticks_per_ms)) {
                beat_at = now;
                p.beats += 1;
                p.rd.signal(p.peer, p.l.flags() + BEAT, p.beats) catch |err| {
                    std.log.err("pair rank {d}: beat {d} failed: {s}", .{ p.rank, p.beats, @errorName(err) });
                    failure.note(p, err);
                };
            }
            const posted = @atomicLoad(u32, p.word32(p.l.sync()), .acquire);
            if (!reached(posted, next_x) or !reached(p.queued.load(.acquire), next_x)) {
                idle += 1;
                if (idle > 1_000_000) {
                    const ts: platform.c.timespec = .{ .sec = 0, .nsec = 20_000 };
                    _ = platform.c.nanosleep(&ts, null);
                } else std.atomic.spinLoopHint();
                continue;
            }
            idle = 0;
            if (!p.failed.load(.acquire)) p.ep.writeSignalFrom(p.peer, p.l.send(next_x), p.l.recv(next_x), p.bytes[next_x % JOBS], p.l.flags() + FLAG, next_x) catch |err| {
                std.log.err("pair rank {d}: exchange {d} failed: {s}", .{ p.rank, next_x, @errorName(err) });
                failure.note(p, err);
            };
            if (p.failed.load(.acquire)) @atomicStore(u64, p.word64(p.l.flags() + FLAG), next_x, .release);
            next_x +%= 1;
        }
    }
};

test "the window's regions do not overlap and its words sit on their pages" {
    const l: Layout = .{ .slot = pages(256 * 6144 * 4) };
    try std.testing.expect(l.send(1) >= l.recv(1) + l.slot and l.send(0) >= 2 * l.slot + PAGE and l.send(0) + l.slot <= l.send(1));
    try std.testing.expect(l.cmdIn() >= l.send(1) + l.slot and l.cmdOut() >= l.cmdIn() + CMD_BYTES + 64);
    try std.testing.expect(l.flags() >= l.cmdOut() + 8 + 4 * command_words and BEAT + 8 <= PAGE and l.window() % PAGE == 0);
    try std.testing.expect(reached(1, 0xFFFFFFFF) and !reached(5, 6));
}

/// A Pair over a plain window: its wait paths only, with no link, device or sending thread.
fn bare(win: []u8, silent_ms: u64) Pair {
    return .{ .rank = 1, .peer = 0, .l = .{ .slot = PAGE }, .ep = undefined, .rd = undefined, .win = win, .wbuf = undefined, .add_rms = undefined, .argmax_pipe = undefined, .pick_pipe = undefined, .bytes = undefined, .silent_ms = silent_ms };
}

test "pair failure: a solo pair is a one-Mac world: rank 0, no give-ups, ready without a peer, no link calls reach the window" {
    var win: [64]u8 = @splat(0);
    var p = bare(&win, 200);
    p.solo = true;
    p.rank = 0;
    try std.testing.expectEqual(@as(u32, 1), p.ranks());
    try std.testing.expectEqual(@as(u32, 0), p.gaveUp());
    if (@import("builtin").os.tag == .macos) {
        try p.ready();
        try std.testing.expectError(error.FollowsPeer, p.send(1, &.{}));
        var out: std.ArrayList(u32) = .empty;
        defer out.deinit(std.testing.allocator);
        try std.testing.expectError(error.FollowsPeer, p.next(std.testing.allocator, &out));
    }
}

const Beater = struct {
    p: *Pair,
    beating: bool,
    /// For `ms`, beats every 5 ms (or stays silent), then stops the wait as a close would.
    fn run(b: Beater, ms: u64) void {
        var n: u64 = 1;
        while (n * 5 < ms) : (n += 1) {
            if (b.beating) @atomicStore(u64, b.p.word64(b.p.l.flags() + BEAT), n, .release);
            std.Io.sleep(std.testing.io, .fromMilliseconds(5), .awake) catch {};
        }
        b.p.stopFollowing();
    }
};

test "a peer whose beat stops ends the command and ready waits by name; a beating or older peer is waited for" {
    const a = std.testing.allocator;
    const l: Layout = .{ .slot = PAGE };
    const words = try a.alloc(u64, l.window() / 8);
    defer a.free(words);
    const win = std.mem.sliceAsBytes(words);
    var out: std.ArrayList(u32) = .empty;
    defer out.deinit(a);
    // the peer beat once and went quiet: rank 1's command wait and the ready wait end, and the pair is failed
    @memset(words, 0);
    @atomicStore(u64, @as(*u64, @ptrCast(@alignCast(win.ptr + l.flags() + BEAT))), 7, .release);
    var silent = bare(win, 200);
    try std.testing.expectError(error.PairPeerSilent, silent.next(a, &out)); // main: waits forever
    try std.testing.expect(silent.failed.load(.acquire));
    var loading = bare(win, 200);
    try std.testing.expectError(error.PairPeerSilent, loading.reach(l.flags() + READY, 1, .peer_alive));
    // a peer that beats through an idle stretch five times the bound is never failed; the close ends the wait
    @memset(words, 0);
    var idle = bare(win, 200);
    const t = try std.Thread.spawn(.{}, Beater.run, .{ Beater{ .p = &idle, .beating = true }, 1000 });
    try std.testing.expectEqual(@as(?u32, null), try idle.next(a, &out));
    t.join();
    try std.testing.expect(!idle.failed.load(.acquire));
    // a peer that never beat (a build without beats) keeps the old unbounded wait: silent five times the bound
    @memset(words, 0);
    var older = bare(win, 200);
    const s = try std.Thread.spawn(.{}, Beater.run, .{ Beater{ .p = &older, .beating = false }, 1000 });
    try std.testing.expectEqual(@as(?u32, null), try older.next(a, &out));
    s.join();
}

const FrozenClock = struct {
    var polls: usize = 0;
    var first: usize = 0;
    var p: *Pair = undefined;
    pub fn now() error{ClockUnavailable}!u64 {
        polls += 1;
        return 0;
    }
    pub fn pause(_: u64) void {
        if (first == 0) first = polls;
        p.stop.store(true, .release);
    }
};

test "pair failure: the GLM pair's waits spin the short handoffs' poll count, then sleep" {
    const a = std.testing.allocator;
    const l: Layout = .{ .slot = PAGE };
    const words = try a.alloc(u64, l.window() / 8);
    defer a.free(words);
    @memset(words, 0);
    var p = bare(std.mem.sliceAsBytes(words), 200);
    FrozenClock.polls = 0;
    FrozenClock.first = 0;
    FrozenClock.p = &p;
    try std.testing.expectError(error.PairStopped, p.reachWith(FrozenClock, l.flags() + READY, 1, .peer_alive));
    const spin = @import("../families/flashnext/tp_poll.zig").spin_polls;
    try std.testing.expect(FrozenClock.first > spin and FrozenClock.first <= spin + 2);
}
