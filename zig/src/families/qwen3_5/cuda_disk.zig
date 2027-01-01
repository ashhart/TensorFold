//! Qwen3.5 CUDA kept states on disk (--learn-conversations): the host copy's image, a blank copy, and the probe.
const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const api = @import("engine_api");
const reuse = @import("cuda_reuse.zig");
const engine = @import("cuda_engine.zig");
const spares = @import("cuda_spares.zig");
const keep = @import("cuda_keep.zig");
const rows = api.prompt_cache.rows;
const Target = reuse.Target;
const Copy = reuse.Copy;
const Allocator = std.mem.Allocator;

/// The store's view of a kept state: its words, then the host copy as cuda_reuse.zig lays it out.
pub const image: rows.Image = .{ .parts = parts, .gather = gather, .blank = blank, .scatter = scatter, .whole = whole };
pub const one_rank = true; // Qwen3.5 disk images hold one rank only

const words = 16; // the position, the rotary shift and the cache format
const Words = extern struct { at: u32, delta: i32, format: u32, pad: u32 = 0 };

fn target(ptr: *anyopaque) *Target {
    const t: *Target = @ptrCast(@alignCast(ptr));
    if (t.ctx) |c| c.makeCurrent() catch {};
    return t;
}

/// The words, the recurrences and tails whole, then each (layer, key/value, head) piece's rows, as the copy holds them.
fn parts(ptr: *anyopaque, at: u32, out: *std.ArrayList(rows.image.Part), a: Allocator) anyerror!void {
    const t: *Target = @ptrCast(@alignCast(ptr));
    try partsOf(t.e, at, out, a);
}

pub fn partsOf(e: *const engine.Engine, at: u32, out: *std.ArrayList(rows.image.Part), a: Allocator) !void {
    const l = reuse.layoutOf(e, at);
    const one = reuse.layoutOf(e, 1); // a piece's row: its bytes at one position
    try out.append(a, .{ .bytes = words });
    for (0..l.count()) |i| try out.append(a, .{ .bytes = l.piece(i).len, .row = if (i == 0) 0 else @intCast(one.piece(i).len) });
}

fn wordsOf(c: *const Copy) Words {
    return .{ .at = @intCast(c.at), .delta = c.delta, .format = @backingInt(c.format) };
}

fn gather(ptr: *anyopaque, saved: api.prompt_cache.Saved, ranges: []const rows.image.Range, out: []u8) anyerror!void {
    const t: *Target = @ptrCast(@alignCast(ptr));
    const c: *Copy = @ptrCast(@alignCast(saved));
    if (c.dev != null) return error.KeptOnDevice; // the disk tier's states are saved on the host (Target.ctx)
    try keep.stash(t.e, c); // cuda_keep.zig: a state whose rows are still only in its cache
    const w = wordsOf(c);
    var o: usize = 0;
    for (ranges) |g| {
        var off: usize = @intCast(g.off);
        var len: usize = @intCast(g.len);
        if (off + len > words + c.len) return error.BadKeptRange;
        if (off < words) {
            const n = @min(len, words - off);
            @memcpy(out[o..][0..n], std.mem.asBytes(&w)[off..][0..n]);
            o += n;
            off += n;
            len -= n;
        }
        if (len == 0) continue;
        keep.read(t.e, c, off - words, out[o..][0..len]);
        o += len;
    }
}

/// A host copy of `at` positions in the engine's cache format, filled by `scatter`, restored as any other.
fn blank(ptr: *anyopaque, at: u32) anyerror!api.prompt_cache.Saved {
    const t = target(ptr);
    return @ptrCast(try blankCopy(t.e, at, &t.spares));
}

/// A blank of `at` positions on pinned memory: a spare of its size from `kept` when given, else newly pinned.
pub fn blankCopy(e: *engine.Engine, at: u32, kept: ?*spares.Spares) !*Copy {
    const n = reuse.layoutOf(e, at).total();
    const copy = try e.gpa.create(Copy);
    errdefer e.gpa.destroy(copy);
    const images = try e.gpa.alloc(reuse.Seen, 0);
    errdefer e.gpa.free(images);
    copy.* = .{ .host = try spares.pin(kept, e.d, n), .len = n, .at = at, .delta = 0, .format = reuse.formatOf(e), .images = images, .spares = kept };
    return copy;
}

fn scatter(_: *anyopaque, saved: api.prompt_cache.Saved, ranges: []const rows.image.Range, in: []const u8) anyerror!void {
    const c: *Copy = @ptrCast(@alignCast(saved));
    var w = wordsOf(c);
    var o: usize = 0;
    for (ranges) |g| {
        var off: usize = @intCast(g.off);
        var len: usize = @intCast(g.len);
        if (off + len > words + c.len) return error.BadKeptRange;
        if (off < words) {
            const n = @min(len, words - off);
            @memcpy(std.mem.asBytes(&w)[off..][0..n], in[o..][0..n]);
            o += n;
            off += n;
            len -= n;
        }
        if (len == 0) continue;
        @memcpy(c.host.bytes[off - words ..][0..len], in[o..][0..len]);
        o += len;
    }
    // a state read back stands where it was kept, in the format it was kept in: else it restores nowhere
    if (w.at != c.at or w.format != @backingInt(c.format)) return error.KeptWordsDiffer;
    c.delta = w.delta;
}

/// A state whose prompt holds images names them in RAM only: on disk it would lose them, so it stays off disk.
fn whole(_: *anyopaque, saved: api.prompt_cache.Saved) bool {
    const c: *const Copy = @ptrCast(@alignCast(saved));
    return c.images.len == 0;
}

/// The context the disk tier's copies make current (they may run off the engine's thread).
pub fn bind(t: *Target, ctx: *const cuda.Context) void {
    t.ctx = ctx;
}

// Keep a reply slot and a suffix so the probe can capture a complete interior cut.
pub fn probe(_: Allocator, io: std.Io, backend: lanes.backend.Backend, t: *Target) !struct { hash: u64, rate: f64 } {
    const a = t.e.gpa; // The backend appends completed prefill widths with the engine allocator.
    var toks: [engine.grid_rows + 40 + 7]u32 = undefined;
    if (t.capacity < 3) return error.InvalidQwenPrompt;
    const count = @min(toks.len, t.capacity - 1);
    const shortened = count < toks.len;
    const cut = if (shortened) count - @min(47, count / 2) else engine.grid_rows;
    for (toks[0..count], 0..) |*x, i| x.* = @intCast(1000 + i * 7919 % 50000);
    const Hook = struct {
        t: *Target,
        saved: ?*anyopaque = null,
        failed: ?anyerror = null,
        fn at(ptr: *anyopaque, s: *lanes.Stream, mark: u32) void {
            const p: *@This() = @ptrCast(@alignCast(ptr));
            p.saved = reuse.save(p.t, s, mark) catch |e| {
                p.failed = e;
                return;
            };
        }
    };
    var hook: Hook = .{ .t = t };
    defer if (hook.saved) |saved| reuse.drop(t, saved);
    const marks = [_]u32{@intCast(cut)};
    var s = try lanes.Stream.init(a, .{ .id = "probe", .prompt = toks[0..count], .chunks = if (shortened) &marks else &.{}, .max_new = 1, .reuse = .{ .marks = &marks, .hook = .{ .ptr = &hook, .at = Hook.at } } });
    defer s.deinit(a);
    const ns = pass: {
        defer backend.vtable.release(backend.ptr, &s); // once, whether the pass, its wait or nothing failed
        const t0 = std.Io.Clock.awake.now(io).toNanoseconds();
        try backend.vtable.prefill(backend.ptr, &s);
        try t.e.stream.synchronize();
        break :pass std.Io.Clock.awake.now(io).toNanoseconds() - t0;
    };
    const saved = hook.saved orelse return hook.failed orelse error.ProbeUnmarked;
    const c: *Copy = @ptrCast(@alignCast(saved));
    try keep.stash(t.e, c);
    var h = std.hash.Wyhash.init(0x7135);
    h.update(std.mem.asBytes(&wordsOf(c)));
    var buf: [1 << 16]u8 = undefined;
    var o: usize = 0;
    while (o < c.len) : (o += buf.len) {
        const n: usize = @intCast(@min(buf.len, c.len - o));
        keep.read(t.e, c, o, buf[0..n]);
        h.update(buf[0..n]);
    }
    return .{ .hash = h.final(), .rate = @as(f64, @floatFromInt(count)) / (@as(f64, @floatFromInt(@max(ns, 1))) / 1e9) };
}

/// The execution witness's first path: the 2B's geometry, every module MLX affine 4-bit; null for any other checkpoint.
pub fn witnessPath(t: *const Target) ?[]const u8 {
    return pathOf(t.e.g);
}

/// `witnessPath` over a loaded geometry.
pub fn pathOf(g: anytype) ?[]const u8 {
    if (g.hidden != 2048 or g.layers != 24 or g.experts != 0 or g.exl3 or g.tfq3 or g.tfq5 or g.fitq or g.bf16 or g.kinds.modelopt or g.kinds.ct) return null;
    return if (g.bits.mixed(g.layers)) null else "qwen3_5-2b/cuda/tp1/mlx-q4g64/text";
}

/// What else the states depend on: the cache format, target taps, int8 projections, rotary inputs and EXLR8 width.
pub fn facts(t: *const Target) [4]u64 {
    var rope = std.hash.Wyhash.init(0x726f7065);
    switch (t.e.g.rope) {
        .plain => rope.update("plain"),
        .yarn => |y| {
            rope.update("yarn");
            rope.update(std.mem.asBytes(&y.table)); // the actual kernel inputs, independent of a finite probe
        },
    }
    // one EXLR8 folder serves each stored width; its weights live under dense/, outside the checkpoint hash
    if (t.e.exlr8) |k| if (k.reader.plan.unselected != 0) rope.update(std.mem.asBytes(&k.reader.fingerprint));
    if (t.e.lp) |lp| @import("looped_identity.zig").bind(&rope, lp.identity); // a looped state: its depth, adapter and arithmetic
    if (t.e.lora) |lora| rope.update(&lora.digest);
    const topo = [_]u64{ t.e.g.layers, t.e.g.first, t.e.g.whole };
    rope.update(std.mem.sliceAsBytes(&topo));
    rope.update(std.mem.sliceAsBytes(t.e.g.linear[0..@min(t.e.g.layers, t.e.g.linear.len)]));
    return .{ @backingInt(reuse.formatOf(t.e)), @intFromBool(t.e.n_taps > 0), @intFromBool(t.e.int8.on), rope.final() };
}

test {
    _ = @import("cuda_disk_test.zig");
}
