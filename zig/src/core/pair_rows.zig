//! Two Macs' exchanges: GPU part, posted(x), host MCDMA relay, landed(x); the event wait is a real scheduler hand-off.
const std = @import("std");
const platform = @import("sys");
const mtl = @import("metal");
const fabric = @import("fabric");
const sources = @import("kernel_sources");
const settings = @import("tp_settings.zig");
const Fence = @import("fence.zig").Fence;
const Owner = @import("owned.zig").Owner;
const pair_layout = @import("pair_rows_layout.zig");
const pair_loopback = @import("pair_rows_loopback.zig");
const pair_start = @import("pair_rows_start.zig");

pub const Settings = settings.Settings;
pub const Ref = @import("exlr8_projection.zig").Ref;

/// The five facts that change a pair's bits or its commands, exchanged at `ready`; the wire never carries a 0.
pub const Fingerprint = struct {
    /// A hash of build_options.version, as `capabilities --json` prints it; 0 for a build with no version string.
    version: u64 = 0,
    /// The Apple GPU generation the Metal device names ("Apple M4 Max" is 4): the kernels' bits differ across them.
    chip: u64 = 0,
    /// The checkpoint identity's first eight bytes (config.json, the index, each shard's name, size and header).
    checkpoint: u64 = 0,
    /// The weight format tag the affine readers resolved (the widths tag), so a 4-bit stack refuses a 6-bit stack.
    format: u64 = 0,
    /// The commands rank 1 replays and their words: two builds with one version string may still differ here.
    protocol: u64 = 0,
};

/// The wire's encoding: ready cannot signal a 0, so a fact travels as @max(w,1); the comparison normalizes both sides.
fn wireWord(w: u64) u64 {
    return @max(w, 1);
}

/// A fingerprint fact's mismatch: names the fact and both sides' values, so the restart message says what differed.
pub fn fingerprintProblem(a: std.mem.Allocator, mine: Fingerprint, peer: Fingerprint) !?[]const u8 {
    const facts = .{ .{ "engine version", "version" }, .{ "GPU family", "chip" }, .{ "checkpoint", "checkpoint" }, .{ "weight format", "format" }, .{ "command protocol", "protocol" } };
    inline for (facts) |f| {
        const name = f[0];
        const field = f[1];
        const my = wireWord(@field(mine, field));
        const their = wireWord(@field(peer, field));
        if (my != their)
            return try std.fmt.allocPrint(a, "the pair's Macs do not match on the {s} ({x} against {x}): the bits come from the {s}," ++ " so the pair would serve tokens that match neither Mac alone; run the same build, checkpoint and format on both ranks", .{ name, my, their, name });
    }
    return null;
}

/// The fingerprint's words, in field order, at `FINGERPRINT` in the flag page: they must end before the beat word.
const fingerprint_fields = @typeInfo(Fingerprint).@"struct".field_names;
comptime {
    std.debug.assert(pair_layout.FINGERPRINT + 8 * fingerprint_fields.len <= pair_layout.BEAT);
}

pub const command_words = pair_layout.command_words;
pub const Slot = pair_layout.Slot;
pub const seam_failed = pair_layout.seam_failed;
pub const Seam = pair_layout.Seam;
pub const elems_per_word = pair_layout.elems_per_word;
pub const stageBytes = pair_layout.stageBytes;
pub const gatherBytes = pair_layout.gatherBytes;
pub const pickBytes = pair_layout.pickBytes;
pub const frameBytes = pair_layout.frameBytes;
pub const toFrame = pair_layout.toFrame;
pub const seedValue = pair_layout.seedValue;
pub const Loopback = pair_loopback.Loopback;

const PAGE = pair_layout.PAGE;
const pages = pair_layout.pages;
const CMD_BYTES = pair_layout.CMD_BYTES;
const JOBS = pair_layout.JOBS;
const slotOf = pair_layout.slotOf;
const Layout = pair_layout.Layout;
const FLAG = pair_layout.FLAG;
const HELLO = pair_layout.HELLO;
/// The flag word rank 1 waits on for the next command (the host tests post commands through it).
pub const CMD_FLAG = pair_layout.CMD_FLAG;
const CMD_ACK = pair_layout.CMD_ACK;
const READY = pair_layout.READY;
const FINGERPRINT = pair_layout.FINGERPRINT;
const BEAT = pair_layout.BEAT;
const POSTED = pair_layout.POSTED;
const FAILED = pair_layout.FAILED;
const OBSERVED = pair_layout.OBSERVED;
const PairRows = pair_layout.PairRows;
const seam = pair_layout.seam;

/// Mach's clock: 24 MHz, so a millisecond is 24,000 ticks -- the clock the probes' seam numbers are in.
const ticks_per_ms: u64 = 24_000;

/// How long the host waits for the GPU to reach a published seam: a hung GPU must fail the request, not wedge it.
const post_timeout_ms: u64 = 5_000;
/// The peer's part wait: 250 ms, 300x the measured tail (p99 ~700 us), so a dead peer fails fast.
const peer_timeout_ms: u64 = 250;
/// The cold-link peer wait: the first request pays one-time Metal pipelines (1.07 s measured, 0.14 s warm).
const cold_peer_timeout_ms: u64 = 5_000;
/// How long after the link's first relay the cold bound applies: 8 s covers a longer first prompt (prefill chunks).
const cold_window_ms: u64 = 8_000;

/// How long rank 1 waits for rank 0's acknowledgement of a replay: a stuck peer fails the request, it is not wedged.
const cmd_ack_timeout_ms: u64 = 60_000;

/// How long either rank waits for the other's ready word: a cold 27B load on the far Mac, five minutes at most.
const ready_timeout_ms: u64 = 300_000;

/// The service thread beats this often; a peer that beat and is then silent 60 beats is gone or wedged.
const beat_ms: u64 = 1_000;
pub const peer_silent_ms: u64 = 60_000;

/// The close's last flush: microseconds when the peer is there, and never the library's whole timeout when it is gone.
const last_flush_ns: u64 = 2 * std.time.ns_per_s;

threadlocal var raised = false;

/// This thread at the user-interactive QoS once: busy CPUs must not delay the pair's sends and commands.
pub fn raise() void {
    if (raised) return;
    _ = platform.c.pthread_set_qos_class_self_np(.USER_INTERACTIVE, 0);
    raised = true;
}

/// Whether 32-bit counter a has reached b across the wrap.
fn reached(a: u32, b: u32) bool {
    return @as(i32, @bitCast(a -% b)) >= 0;
}

fn ticksNow() u64 {
    return platform.c.mach_absolute_time();
}

/// A short sleep, for the host threads' waits that are not on the seam's critical path.
fn sleepUs(us: u64) void {
    const ts: platform.c.timespec = .{ .sec = @intCast(us / 1_000_000), .nsec = @intCast(us % 1_000_000 * 1000) };
    _ = platform.c.nanosleep(&ts, null);
}

pub const Pair = struct {
    rank: u32,
    peer: u32,
    l: Layout,
    ep: *fabric.mcdma.Endpoint,
    rd: fabric.rdma.Rdma,
    win: []u8,
    wbuf: mtl.Buffer,
    stage_pipe: mtl.Pipeline,
    gather_pipe: mtl.Pipeline,
    argmax_pipe: mtl.Pipeline,
    pick_pipe: mtl.Pipeline,
    /// Orders the window's untracked writes across the encoders a seam splits.
    fence: Fence,
    /// GPU -> host: seam x's part is written, relay it. Host -> GPU: the peer's part for x is in place, add it.
    posted: mtl.SharedEvent,
    landed: mtl.SharedEvent,
    /// Exchanges encoded so far: the same count on both Macs.
    x: u64 = 0,
    bytes: []u32,
    queued: std.atomic.Value(u32) = .init(0),
    thread: ?std.Thread = null,
    stop: std.atomic.Value(bool) = .init(false),
    broken: std.atomic.Value(bool) = .init(false),
    /// The exchange the service thread is on: the round number in a failure line.
    seam_x: std.atomic.Value(u32) = .init(0),
    /// The request this pair is on, for failure lines; `beginRound` bumps it -- a label only, failures are permanent.
    round: std.atomic.Value(u32) = .init(0),
    /// Commands sent (rank 0) or taken (rank 1) so far.
    cmd: u64 = 0,
    /// Beats this Mac's watchdog has signalled to the peer: its counter for the peer's silence check.
    beats: u64 = 0,
    /// How long a beating peer may go silent in rank 1's command wait (tests shorten it).
    silent_ms: u64 = peer_silent_ms,
    /// The GPU objects this pair holds: released in `deinit`, the window's buffer before the memory behind it.
    owned: Owner(mtl) = .{},
    /// The allocator `init` was given: `bytes`, the settings arena and this struct go back to it.
    gpa: std.mem.Allocator,
    /// The parsed settings file: the endpoint's config points into it, so it outlives `ep`.
    arena: *std.heap.ArenaAllocator,
    /// TF_Q27_PAIR_TRACE_EVERY's exchanges between trace lines, or 0 when TF_Q27_PAIR_TRACE is off.
    trace_every: u64 = 0,

    /// Connect to the peer named in `settings_path` (speed-up mode's file), exchanges up to `bytes`, and start sending.
    pub fn init(gpa: std.mem.Allocator, io: std.Io, device: mtl.Device, settings_path: []const u8, bytes: usize) !*Pair {
        // the trace settings are read before anything opens: a malformed one is refused by name, never read as off
        const trace = try platform.environment.read(bool, "TF_Q27_PAIR_TRACE", false);
        const trace_every = if (trace) try platform.environment.read(u64, "TF_Q27_PAIR_TRACE_EVERY", 2048) else 0;
        const l: Layout = .{ .slot = pages(bytes) };
        const text = try std.Io.Dir.cwd().readFileAlloc(io, settings_path, gpa, .limited(1 << 20));
        defer gpa.free(text);
        const arena = try gpa.create(std.heap.ArenaAllocator);
        errdefer gpa.destroy(arena);
        arena.* = .init(gpa);
        errdefer arena.deinit();
        // the endpoint's config keeps `s.links`, so the parse outlives `text` in the arena, not on the stack
        const s = try settings.read(arena.allocator(), text);
        if (s.rank > 1 or s.links.len != 1) return error.PairTwoRanksOneLink;
        const lib = try gpa.dupeSentinel(u8, s.library, 0);
        defer gpa.free(lib);
        var kit: Kit = .{ .gpa = gpa, .device = device, .library_path = lib, .s = s, .l = l, .arena = arena, .trace_every = trace_every };
        return pair_start.start(Kit, &kit, gpa, JOBS);
    }

    /// Rank 0 tells rank 1 it is done (its `next` returns null); then the sending thread and the link close.
    pub fn deinit(p: *Pair) void {
        if (p.rank == 0 and !p.failed()) p.send(0, &.{}) catch {};
        p.stop.store(true, .release);
        if (p.thread) |t| t.join();
        if (!p.failed()) flushLast(p);
        p.posted.deinit();
        p.landed.deinit();
        p.fence.deinit();
        p.owned.deinit(); // the window's buffer before the endpoint frees the memory it aliases
        p.ep.deinit();
        const gpa = p.gpa;
        gpa.free(p.bytes);
        p.arena.deinit();
        gpa.destroy(p.arena);
        gpa.destroy(p);
    }

    /// Hand the last seam over without the library's whole timeout: a peer that is gone leaves nothing to deliver.
    fn flushLast(p: *Pair) void {
        if (fabric.words.checkedNowNs()) |now| p.rd.setDeadline(now + last_flush_ns) else |_| return;
        p.rd.flush() catch {};
    }

    fn word64(p: *const Pair, off: usize) *u64 {
        return @ptrCast(@alignCast(p.win.ptr + off));
    }
    fn word32(p: *const Pair, off: usize) *u32 {
        return @ptrCast(@alignCast(p.win.ptr + off));
    }

    /// Seams the host gave up on: nonzero means the run is invalid.
    pub fn gaveUp(p: *const Pair) u32 {
        return @atomicLoad(u32, p.word32(p.l.sync() + FAILED * 4), .acquire);
    }

    /// Seams the GPU itself refused after seeing FAILED: this side's own record of a failed relay.
    pub fn observed(p: *const Pair) u32 {
        return @atomicLoad(u32, p.word32(p.l.sync() + OBSERVED * 4), .acquire);
    }

    /// The exchange the service thread is on (or the one it gave up on, if it has).
    pub fn failedSeam(p: *const Pair) u32 {
        return p.seam_x.load(.acquire);
    }

    /// Labels a request; never a reset: after a seam failure the pair is dead (a half-written ring corrupts).
    pub fn beginRound(p: *Pair) u32 {
        return p.round.fetchAdd(1, .monotonic) + 1;
    }

    /// Where this rank's part for exchange x goes, and where the peer's lands: the relay's two addresses.
    pub fn sendOffset(p: *const Pair, x: u32) usize {
        return p.l.send(x);
    }
    pub fn recvOffset(p: *const Pair, x: u32) usize {
        return p.l.recv(x);
    }

    /// The link is down: failed relay, dead peer, GPU never at the seam; check after every seam and command buffer.
    pub fn failed(p: *const Pair) bool {
        return p.broken.load(.acquire) or p.gaveUp() != 0;
    }

    /// The peer's watchdog is alive: its last beat, a word its watchdog wrote here; silence means the peer is gone.
    pub fn heartbeats(p: *const Pair) u64 {
        return @atomicLoad(u64, p.word64(p.l.flags() + pair_layout.BEAT), .acquire);
    }

    /// Tell the peer this rank's watchdog is alive; a failed signal is the peer gone, not nothing to do.
    pub fn beat(p: *Pair) void {
        p.beats +%= 1;
        p.rd.signal(p.peer, p.l.flags() + pair_layout.BEAT, p.beats) catch p.broken.store(true, .release);
    }

    /// The next exchange: take it before the producer writes, then pass the same x to stage/gather/argmax/pick.
    pub fn nextX(p: *const Pair) u32 {
        return @truncate(p.x + 1);
    }

    /// The exchange slot for this seam's part: where this rank's rows go, and where the peer's land.
    pub fn part(p: *const Pair) Seam {
        const x: u32 = @truncate(p.x + 1);
        return .{ .x = x, .ref = .{ .buf = p.wbuf, .off = p.l.send(x) } };
    }

    /// Publish x and its bytes to the service thread; x must be `part`'s, so an out-of-order one panics in release too.
    fn queue(p: *Pair, x: u32, bytes: usize) void {
        if (x != @as(u32, @truncate(p.x + 1))) @panic("pair: an exchange was encoded out of order (part() not called first)");
        if (bytes > p.l.slot) @panic("pair: this exchange's part does not fit the window's slot (speed-up's rows too large)");
        p.x += 1;
        p.bytes[x % JOBS] = @intCast(bytes);
        p.queued.store(x, .release);
    }

    /// Before `seam`: this rank's `width` columns of `rows` rows from `src` into the slot, bf16 to bf16, no arithmetic.
    pub fn stage(p: *Pair, e: *mtl.ComputeEncoder, x: u32, src: Ref, rows: u32, width: u32, stride: u32) void {
        if (rows == 0 or width == 0 or width > stride) @panic("pair: stage() wants rows > 0 and a width inside the source row");
        e.setPipeline(p.stage_pipe);
        e.setBuffer(p.wbuf, p.l.sync(), 0);
        e.setValue(PairRows{ .width = width, .stride = stride, .rank = p.rank, .x = x }, 1);
        e.setBuffer(src.buf, src.off, 2);
        e.setBuffer(p.wbuf, p.l.send(x), 3);
        e.dispatchGroups(.{ .width = rows }, .{ .width = 256 });
    }

    /// After `stage` (or the producer): relay, then pack this rank's `width` at `rank * width` and the peer's after.
    pub fn gather(p: *Pair, e: *mtl.ComputeEncoder, x: u32, mine: Ref, out: Ref, rows: u32, width: u32, out_stride: u32) void {
        if (rows == 0 or width == 0 or width % elems_per_word != 0) @panic("pair: gather() wants rows > 0 and a width that fills whole window words");
        if (out_stride < 2 * width) @panic("pair: gather()'s frame row is narrower than both halves");
        if (mine.buf.id != p.wbuf.id or mine.off != p.l.send(x)) @panic("pair: gather()'s part is not the region part() returned");
        p.queue(x, stageBytes(rows, width));
        seam(e, p.fence, p.posted, p.landed, x);
        e.setPipeline(p.gather_pipe);
        e.setBuffer(p.wbuf, p.l.sync(), 0);
        e.setValue(PairRows{ .width = width, .stride = out_stride, .rank = p.rank, .x = x }, 1);
        e.setBuffer(mine.buf, mine.off, 2);
        e.setBuffer(p.wbuf, p.l.recv(x), 3);
        e.setBuffer(out.buf, out.off, 4);
        e.dispatchGroups(.{ .width = rows }, .{ .width = 256 });
    }

    /// Each row's argmax over this rank's n fp32 logits from id lo, row stride `stride`, then the pick over both Macs'.
    pub fn argmax(p: *Pair, e: *mtl.ComputeEncoder, x: u32, logits: Ref, stride: u32, lo: u32, n: u32, rows: u32, picks: Ref) void {
        p.argmaxWidth(e, x, logits, stride, lo, n, rows, picks, 0);
    }

    /// The same seam over bf16 logits (Qwen3.8-27B's `frame.logits`): one kernel, `dims.w` selects the load width.
    pub fn argmaxBf16(p: *Pair, e: *mtl.ComputeEncoder, x: u32, logits: Ref, stride: u32, lo: u32, n: u32, rows: u32, picks: Ref) void {
        p.argmaxWidth(e, x, logits, stride, lo, n, rows, picks, 1);
    }

    /// `dtype` 0 is fp32 logits, 1 is bf16; the exchange is (fp32 value, id) either way, so pair_pick is one path.
    fn argmaxWidth(p: *Pair, e: *mtl.ComputeEncoder, x: u32, logits: Ref, stride: u32, lo: u32, n: u32, rows: u32, picks: Ref, dtype: u32) void {
        if (rows == 0 or n == 0) @panic("pair: argmax() wants rows > 0 and n > 0");
        p.queue(x, pickBytes(rows));
        e.setPipeline(p.argmax_pipe);
        e.setBuffer(logits.buf, logits.off, 0);
        e.setValue([4]u32{ stride, lo, n, dtype }, 1);
        e.setBuffer(p.wbuf, p.l.send(x), 2);
        e.dispatchGroups(.{ .width = rows }, .{ .width = 1024 });
        seam(e, p.fence, p.posted, p.landed, x); // the encoder boundary orders the argmax before the part is relayed
        e.setPipeline(p.pick_pipe);
        e.setBuffer(p.wbuf, p.l.sync(), 0);
        e.setValue([2]u32{ rows, x }, 1);
        e.setBuffer(p.wbuf, p.l.send(x), 2);
        e.setBuffer(p.wbuf, p.l.recv(x), 3);
        e.setBuffer(picks.buf, picks.off, 4);
        e.dispatchGroups(.{ .width = 1 }, .{ .width = 32 });
    }

    /// Rank 0: command `kind` (never 0, which ends rank 1's loop) and its words, once rank 1 took the one before.
    pub fn send(p: *Pair, kind: u32, words: []const u32) !void {
        if (p.rank != 0) return error.FollowsPeer;
        if (words.len > command_words) return error.CommandTooLong;
        raise();
        try p.reach(p.l.flags() + CMD_ACK, p.cmd, cmd_ack_timeout_ms);
        p.cmd += 1;
        const n = p.frame(kind, words);
        try p.ep.writeSignalFrom(p.peer, p.l.cmdOut(), p.l.cmdIn(), n, p.l.flags() + CMD_FLAG, p.cmd);
    }

    /// Rank 0's frame at its cmdOut, as `next` reads it at cmdIn: kind, word count, the words; its byte count.
    pub fn frame(p: *Pair, kind: u32, words: []const u32) usize {
        const head: [2]u32 = .{ kind, @intCast(words.len) };
        const out = p.l.cmdOut();
        @memcpy(p.win[out..][0..8], std.mem.asBytes(&head));
        @memcpy(p.win[out + 8 ..][0 .. 4 * words.len], std.mem.sliceAsBytes(words));
        return 8 + 4 * words.len;
    }

    /// Rank 1: rank 0's next command's words into `out` and its kind; null once rank 0 is done or this Mac stops.
    pub fn next(p: *Pair, gpa: std.mem.Allocator, out: *std.ArrayList(u32)) !?u32 {
        raise();
        p.reach(p.l.flags() + CMD_FLAG, p.cmd + 1, 0) catch |err| return if (err == error.PairStopped) null else err; // idle as long as rank 0 beats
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

    /// Both Macs loaded and alike where it changes the bits, before the first command: `why` names a mismatched fact.
    pub fn ready(p: *Pair, fp: Fingerprint, a: std.mem.Allocator, why: *[]const u8) !void {
        try p.rd.signal(p.peer, p.l.flags() + READY, 1);
        inline for (fingerprint_fields, 0..) |name, i| try p.rd.signal(p.peer, p.l.flags() + FINGERPRINT + 8 * i, wireWord(@field(fp, name)));
        try p.reach(p.l.flags() + READY, 1, ready_timeout_ms);
        var peer: Fingerprint = .{};
        inline for (fingerprint_fields, 0..) |name, i| {
            try p.reach(p.l.flags() + FINGERPRINT + 8 * i, 1, ready_timeout_ms);
            @field(peer, name) = @atomicLoad(u64, p.word64(p.l.flags() + FINGERPRINT + 8 * i), .acquire);
        }
        if (try fingerprintProblem(a, fp, peer)) |text| {
            why.* = text;
            return error.PairFingerprintMismatch;
        }
    }

    /// This Mac's command wait ends (rank 1 at close).
    pub fn stopFollowing(p: *Pair) void {
        p.stop.store(true, .release);
    }

    /// Until this Mac's word at `off` is `value`: `limit_ms`, or (0) while a peer that beat still beats.
    fn reach(p: *Pair, off: usize, value: u64, limit_ms: u64) !void {
        const t0 = ticksNow();
        var last_beat = p.heartbeats();
        var heard = t0;
        var spins: usize = 0;
        while (@atomicLoad(u64, p.word64(off), .acquire) < value) {
            if (p.stop.load(.acquire)) return error.PairStopped;
            if (p.failed()) return error.PairLinkFailed;
            const t = ticksNow();
            if (limit_ms != 0 and t -% t0 > limit_ms * ticks_per_ms) return error.PairPeerSilent;
            if (p.heartbeats() != last_beat) {
                last_beat = p.heartbeats();
                heard = t;
            } else if (limit_ms == 0 and last_beat != 0 and t -% heard > p.silent_ms * ticks_per_ms) {
                std.log.err("pair rank {d}: the peer's beat stopped {d} s ago (beat {d}): it is gone or its link is wedged; restart both processes", .{ p.rank, p.silent_ms / 1000, last_beat });
                p.broken.store(true, .release);
                return error.PairPeerSilent;
            }
            spins += 1;
            if (spins > 200_000) sleepUs(20) else std.atomic.spinLoopHint();
        }
    }

    /// Give up on x: release every event wait with the sentinel, so the blocked GPU resumes and the request aborts.
    fn fail(p: *Pair, x: u32, comptime what: []const u8, peer_ms: u64) void {
        p.broken.store(true, .release);
        _ = @atomicRmw(u32, p.word32(p.l.sync() + FAILED * 4), .Add, 1, .monotonic);
        std.log.err("pair rank {d}: request {d} seam {d} failed: {s}; the link is down and stays down (posted {d}, flag {d}, queued {d}, GPU-observed {d}; deadlines {d} ms post, {d} ms peer): restart both processes. The blocked GPU is released with the failure sentinel", .{
            p.rank, p.round.load(.acquire), x, what, p.posted.value(), @atomicLoad(u64, p.word64(p.l.flags() + FLAG), .acquire), p.queued.load(.acquire), p.observed(), post_timeout_ms, peer_ms,
        });
        p.landed.set(seam_failed);
    }

    /// One exchange at a time: part written, relay it, peer's lands, release the GPU; every wait has a deadline.
    fn service(p: *Pair) void {
        raise();
        var x: u32 = 1;
        // Ticks after which this link is no longer cold: set at the first relay, when both ranks have just loaded.
        var cold_until: u64 = 0;
        var beat_at: u64 = 0;
        const trace = p.trace_every != 0;
        var tr: Trace = .{};
        while (!p.stop.load(.acquire)) {
            p.seam_x.store(x, .release);
            // 1. The GPU must reach the seam: sleep while idle, spin once published, fail if it never arrives.
            var armed: u64 = 0;
            var t0: u64 = 0;
            if (trace) t0 = ticksNow();
            while (p.posted.value() < @as(u64, x)) {
                if (p.stop.load(.acquire)) return;
                if (!reached(p.queued.load(.acquire), x)) {
                    if (!p.failed() and (beat_at == 0 or ticksNow() -% beat_at > beat_ms * ticks_per_ms)) {
                        beat_at = ticksNow();
                        p.beat(); // idle: the peer's command and ready waits know this Mac is alive
                    }
                    sleepUs(20);
                    continue;
                }
                if (armed == 0) armed = ticksNow();
                if (ticksNow() -% armed > post_timeout_ms * ticks_per_ms) return p.fail(x, "this Mac's GPU never reached the seam", peer_timeout_ms);
                std.atomic.spinLoopHint();
            }
            if (trace) tr.post_wait += ticksNow() -% t0;
            // 2. Relay: part to the peer's recv slot, arrival flag in the same MCDMA write, data and count together.
            const at = x % JOBS;
            if (trace) t0 = ticksNow();
            p.ep.writeSignalFrom(p.peer, p.l.send(x), p.l.recv(x), p.bytes[at], p.l.flags() + FLAG, x) catch |err| {
                std.log.err("pair rank {d}: seam {d} relay write failed: {s}", .{ p.rank, x, @errorName(err) });
                return p.fail(x, "the relay write failed", peer_timeout_ms);
            };
            if (trace) tr.submit += ticksNow() -% t0;
            // 3. The peer's relay puts its part in our slot; its flag is proof; the cold bound, then the steady one.
            if (x == 1) cold_until = ticksNow() +% cold_window_ms * ticks_per_ms;
            const cold = cold_until != 0 and ticksNow() < cold_until;
            const budget_ms = if (cold) cold_peer_timeout_ms else peer_timeout_ms;
            const t1 = ticksNow();
            while (@atomicLoad(u64, p.word64(p.l.flags() + FLAG), .acquire) < x) {
                if (p.stop.load(.acquire)) return;
                if (ticksNow() -% t1 > budget_ms * ticks_per_ms) return p.fail(x, "the peer's part never landed", budget_ms);
                std.atomic.spinLoopHint();
            }
            if (trace) {
                tr.peer_wait += ticksNow() -% t1;
                tr.n += 1;
                if (tr.n % p.trace_every == 0) tr.log(p.rank, p.trace_every);
            }
            // 4. Release the GPU: both parts are in; the event's wait is the acquire that makes them visible.
            @atomicStore(u32, p.word32(p.l.sync() + POSTED * 4), x, .release);
            p.landed.set(x);
            x +%= 1;
        }
    }
};

/// Pair.init's makers for `pair_rows_start.start`: the link, the Metal objects, the hello and the service thread.
const Kit = struct {
    pub const Made = Pair;
    pub const Owned = Owner(mtl);
    gpa: std.mem.Allocator,
    device: mtl.Device,
    library_path: [:0]const u8,
    s: Settings,
    l: Layout,
    arena: *std.heap.ArenaAllocator,
    trace_every: u64,

    pub fn endpoint(k: *Kit) !*fabric.mcdma.Endpoint {
        return fabric.mcdma.Endpoint.create(k.gpa, k.library_path, .{ .rank = k.s.rank, .ranks = 2, .window_bytes = k.l.window(), .staging_bytes = 4 << 20, .links = k.s.links, .timeout_ns = 60 * std.time.ns_per_s, .connect_timeout_ns = 300 * std.time.ns_per_s });
    }
    pub fn library(k: *Kit) !mtl.Library {
        return mtl.Library.fromSource(k.device, sources.core_pair_rows, mtl.CompileOptions.mlx());
    }
    pub fn fence(k: *Kit) !Fence {
        return Fence.init(k.device);
    }
    pub fn event(k: *Kit) !mtl.SharedEvent {
        return k.device.sharedEvent();
    }
    pub fn window(k: *Kit, win: []u8) !mtl.Buffer {
        return k.device.bufferNoCopy(win.ptr, win.len, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
    }
    pub fn pipeline(k: *Kit, lib: mtl.Library, name: []const u8) !mtl.Pipeline {
        return mtl.Pipeline.init(k.device, lib, name, false);
    }

    /// The pair around what `start` made; `owned` and `thread` stay empty until start's last step.
    pub fn assemble(k: *Kit, p: *Pair, o: anytype) void {
        p.* = .{
            .rank = k.s.rank,
            .peer = 1 - k.s.rank,
            .l = k.l,
            .ep = o.ep,
            .rd = o.rd,
            .win = o.win,
            .wbuf = o.wbuf,
            .stage_pipe = o.stage_pipe,
            .gather_pipe = o.gather_pipe,
            .argmax_pipe = o.argmax_pipe,
            .pick_pipe = o.pick_pipe,
            .fence = o.fence,
            .posted = o.posted,
            .landed = o.landed,
            .bytes = o.bytes,
            .gpa = k.gpa,
            .arena = k.arena,
            .trace_every = k.trace_every,
        };
    }

    /// Both Macs up before the first exchange: a word each way.
    pub fn hello(_: *Kit, p: *Pair) !void {
        try p.rd.signal(p.peer, p.l.flags() + HELLO, 1);
        while (@atomicLoad(u64, p.word64(p.l.flags() + HELLO), .acquire) < 1) std.atomic.spinLoopHint();
    }
    pub fn spawn(_: *Kit, p: *Pair) !std.Thread {
        return std.Thread.spawn(.{}, Pair.service, .{p});
    }
};

/// Host-side atomic-step timings for TF_Q27_PAIR_TRACE: where a relayed seam's wall time goes.
const Trace = struct {
    n: u64 = 0,
    /// Step 1: from the loop top to posted(x) — encode/commit lag while the seam is queued.
    post_wait: u64 = 0,
    /// Step 2: the writeSignalFrom call itself (kext submit, no flush).
    submit: u64 = 0,
    /// Step 3: from submit to the peer's flag word reaching x (the peer land RTT).
    peer_wait: u64 = 0,

    /// The mean over the last `n` exchanges, the TF_Q27_PAIR_TRACE_EVERY that ended them.
    fn log(t: *Trace, rank: u32, n: u64) void {
        const us = struct {
            fn f(ticks: u64, count: u64) u64 {
                return if (count == 0) 0 else ticks * 1000 / (count * ticks_per_ms);
            }
        }.f;
        std.log.info("pair rank {d}: trace n={d} post_wait={d}us submit={d}us peer_wait={d}us sum={d}us/exchange", .{
            rank, t.n, us(t.post_wait, n), us(t.submit, n), us(t.peer_wait, n), us(t.post_wait + t.submit + t.peer_wait, n),
        });
        t.post_wait = 0;
        t.submit = 0;
        t.peer_wait = 0;
    }
};

test "the window's regions do not overlap and its words sit on their pages" {
    const l: Layout = .{ .slot = pages(stageBytes(256, 6144)) };
    try std.testing.expect(l.send(1) >= l.recv(1) + l.slot and l.send(0) >= 2 * l.slot + PAGE and l.send(0) + l.slot <= l.send(1));
    try std.testing.expect(l.cmdIn() >= l.send(1) + l.slot and l.cmdOut() >= l.cmdIn() + CMD_BYTES + 64);
    try std.testing.expect(l.flags() >= l.cmdOut() + 8 + 4 * command_words and BEAT + 8 <= PAGE and l.window() % PAGE == 0);
    try std.testing.expect(reached(1, 0xFFFFFFFF) and !reached(5, 6));
}

test "the parity ring alternates and one sentinel releases every exchange" {
    try std.testing.expect(slotOf(1) == .b and slotOf(2) == .a and slotOf(3) == .b);
    const l: Layout = .{ .slot = pages(stageBytes(16, 5120)) };
    try std.testing.expect(l.recv(1) == l.slot and l.recv(2) == 0 and l.send(2) == 2 * l.slot + PAGE);
    try std.testing.expectEqual(pages(stageBytes(16, 5120)), l.slot); // the 27B's 16-row prefill part, page-rounded
    try std.testing.expect(seam_failed > std.math.maxInt(u32)); // every waitFor(x) in a buffer is satisfied by it
}

/// A Pair over a plain window: its command wait only, with no link, device, events or service thread.
fn bare(win: []u8, silent_ms: u64) Pair {
    return .{ .rank = 1, .peer = 0, .l = .{ .slot = PAGE }, .ep = undefined, .rd = undefined, .win = win, .wbuf = undefined, .stage_pipe = undefined, .gather_pipe = undefined, .argmax_pipe = undefined, .pick_pipe = undefined, .fence = undefined, .posted = undefined, .landed = undefined, .bytes = undefined, .gpa = std.testing.allocator, .arena = undefined, .silent_ms = silent_ms };
}

test "rank 1's command wait ends by name once a beating peer goes silent, and waits on while it beats" {
    const a = std.testing.allocator;
    const l: Layout = .{ .slot = PAGE };
    const words = try a.alloc(u64, l.window() / 8);
    defer a.free(words);
    const win = std.mem.sliceAsBytes(words);
    var out: std.ArrayList(u32) = .empty;
    defer out.deinit(a);
    @memset(words, 0);
    @atomicStore(u64, @as(*u64, @ptrCast(@alignCast(win.ptr + l.flags() + BEAT))), 3, .release);
    var silent = bare(win, 200);
    try std.testing.expectError(error.PairPeerSilent, silent.next(a, &out)); // main: waits forever
    try std.testing.expect(silent.failed());
    const Beats = struct {
        fn run(p: *Pair) void {
            var n: u64 = 4;
            while (n < 204) : (n += 1) {
                @atomicStore(u64, p.word64(p.l.flags() + BEAT), n, .release);
                std.Io.sleep(std.testing.io, .fromMilliseconds(5), .awake) catch {};
            }
            p.stopFollowing();
        }
    };
    @memset(words, 0);
    var idle = bare(win, 200);
    const t = try std.Thread.spawn(.{}, Beats.run, .{&idle});
    try std.testing.expectEqual(@as(?u32, null), try idle.next(a, &out));
    t.join();
    try std.testing.expect(!idle.failed());
}
