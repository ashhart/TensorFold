//! CUDA DFlash2 absorb: a round's streams in one call give each serial call's K/V bytes and lane state.
const std = @import("std");
const core = @import("core");
const cuda = @import("cuda");
const lanes = @import("lanes");
const ink = @import("inkling2");
const check = @import("check.zig");

const df = ink.cuda_dflash2;
const cfg = ink.cuda_dflash2_config;
const Gpu = check.Gpu;
const Drafter = df.Drafter;
const Model = std.meta.Child(@FieldType(Drafter, "target"));
const TargetKernels = std.meta.Child(@FieldType(Drafter, "target_kernels"));
const row_bytes = cfg.taps_n * cfg.hidden * 2;
const streams_n = 4;
const tap_rows = 3072;

/// One absorb item: stream `at`, positions [start, start + rows), its taps from row `src` of the tap buffer.
const Item = struct { at: usize, start: u64, src: usize, rows: u32, prompt: bool = false };

/// One shared round a list: gathers of 65 rows (split) and 64, back to back 257 (split) and 256, a ring wrap at 2170.
const live = [_][]const Item{
    &.{ .{ .at = 0, .start = 0, .src = 0, .rows = 40 }, .{ .at = 1, .start = 0, .src = 100, .rows = 25 }, .{ .at = 2, .start = 2170, .src = 200, .rows = 16 }, .{ .at = 3, .start = 0, .src = 300, .rows = 1 } },
    &.{ .{ .at = 0, .start = 40, .src = 400, .rows = 200 }, .{ .at = 1, .start = 25, .src = 600, .rows = 57 } },
    &.{ .{ .at = 0, .start = 240, .src = 700, .rows = 1 }, .{ .at = 1, .start = 82, .src = 701, .rows = 1 }, .{ .at = 2, .start = 2186, .src = 702, .rows = 1 }, .{ .at = 3, .start = 1, .src = 800, .rows = 64 } },
    &.{ .{ .at = 0, .start = 241, .src = 900, .rows = 32 }, .{ .at = 1, .start = 83, .src = 1000, .rows = 32 } },
    &.{ .{ .at = 0, .start = 273, .src = 1100, .rows = 128 }, .{ .at = 1, .start = 115, .src = 1228, .rows = 128 }, .{ .at = 2, .start = 2187, .src = 1356, .rows = 7 } },
};

/// A 3000-token prompt with a reuse mark at 1500: passes of 2048 rows (before) against passes of 8192 (now).
const narrow = [_][]const Item{
    &.{.{ .at = 0, .start = 0, .src = 0, .rows = 1500, .prompt = true }},
    &.{.{ .at = 0, .start = 1500, .src = 1500, .rows = 548, .prompt = true }},
    &.{.{ .at = 0, .start = 2048, .src = 2048, .rows = 952, .prompt = true }},
    &.{.{ .at = 0, .start = 3000, .src = 40, .rows = 8 }},
};
const wide = [_][]const Item{
    &.{.{ .at = 0, .start = 0, .src = 0, .rows = 1500, .prompt = true }},
    &.{.{ .at = 0, .start = 1500, .src = 1500, .rows = 1500, .prompt = true }},
    &.{.{ .at = 0, .start = 3000, .src = 40, .rows = 8 }},
};

const Rig = struct {
    gpu: Gpu,
    s: cuda.Stream,
    target: Model = undefined,
    tk: TargetKernels = undefined,
    loaded: ink.cuda_dflash2_weights.Weights,
    kernels: ink.cuda_dflash2_ops.Kernels,
    prompt: []const u32,
};

/// A drafter over the shared weights with `streams_n` fresh lanes, each opened for one stream.
fn open(r: *Rig, d: *Drafter, streams: []lanes.Stream) !void {
    d.* = .{ .gpa = r.gpu.gpa, .target = &r.target, .target_kernels = &r.tk, .s = r.s, .config = .{}, .loaded = r.loaded, .kernels = r.kernels, .scratch = try df.Scratch.init(r.gpu.d, cfg.block_size), .io = r.gpu.io };
    for (0..streams_n) |i| {
        d.lanes[i] = try df.Lane.init(r.gpu.d, r.s, cfg.layers_n);
        d.reserved += 1;
    }
    for (streams) |*s| s.* = try lanes.Stream.init(r.gpu.gpa, .{ .id = "absorb", .prompt = r.prompt, .max_new = 1 });
    const v = d.drafter();
    for (streams) |*s| try v.vtable.open(v.ptr, s);
}

fn close(d: *Drafter, streams: []lanes.Stream, gpa: std.mem.Allocator) void {
    d.s.synchronize() catch {};
    for (d.lanes[0..d.reserved]) |*l| l.*.?.deinit();
    d.scratch.deinit();
    d.contexts.deinit(gpa);
    for (streams) |*s| s.deinit(gpa);
}

/// Every round's items in one absorb call (`batched`), else each item in its own call, as before.
fn absorb(d: *Drafter, streams: []lanes.Stream, taps: u64, rounds: []const []const Item, batched: bool) !void {
    const v = d.drafter();
    var items: [streams_n]lanes.drafter.Absorb = undefined;
    for (rounds) |round| {
        for (round, items[0..round.len]) |it, *a| a.* = .{
            .stream = &streams[it.at],
            .features = .{ .buffer = taps, .offset = it.src * row_bytes, .rows = it.rows, .row_bytes = row_bytes, .space = .device, .dtype = .bf16 },
            .start = it.start,
            .follow = &.{},
            .prompt = it.prompt,
        };
        if (batched) try v.vtable.absorb(v.ptr, items[0..round.len]) else for (0..round.len) |i| try v.vtable.absorb(v.ptr, items[i..][0..1]);
    }
    try d.s.synchronize();
}

/// Equal K/V rings and lane bounds over every lane; prints the first difference.
fn same(gpa: std.mem.Allocator, a: *Drafter, b: *Drafter) !bool {
    const ring = cfg.ring_size * cfg.kv_width * 2;
    const x = try gpa.alloc(u8, ring);
    defer gpa.free(x);
    const y = try gpa.alloc(u8, ring);
    defer gpa.free(y);
    var written = false;
    for (a.lanes[0..streams_n], b.lanes[0..streams_n], 0..) |la, lb, i| {
        const p = la.?;
        const q = lb.?;
        if (p.from != q.from or p.end != q.end or p.held_len != q.held_len) {
            std.debug.print("lane {d}: from {d}/{d} end {d}/{d}\n", .{ i, p.from, q.from, p.end, q.end });
            return false;
        }
        if (p.n_layers != q.n_layers) return false;
        for (0..2 * p.n_layers) |j| {
            const l = j / 2;
            try (if (j % 2 == 0) p.k[l] else p.v[l]).download(0, x);
            try (if (j % 2 == 0) q.k[l] else q.v[l]).download(0, y);
            if (std.mem.indexOfDiff(u8, x, y)) |at| {
                std.debug.print("lane {d} ring {d}: first byte apart at {d}\n", .{ i, j, at });
                return false;
            }
            written = written or std.mem.indexOfNone(u8, x, &.{0}) != null;
        }
    }
    return written;
}

/// Two drafters fed `first` and `second`; `batched` selects one call a round for the second.
fn pair(r: *Rig, taps: u64, other_taps: u64, first: []const []const Item, second: []const []const Item, batched: bool) !bool {
    var sa: [streams_n]lanes.Stream = undefined;
    var sb: [streams_n]lanes.Stream = undefined;
    var a: Drafter = undefined;
    var b: Drafter = undefined;
    try open(r, &a, &sa);
    defer close(&a, &sa, r.gpu.gpa);
    try open(r, &b, &sb);
    defer close(&b, &sb, r.gpu.gpa);
    try absorb(&a, &sa, taps, first, false);
    try absorb(&b, &sb, other_taps, second, batched);
    return same(r.gpu.gpa, &a, &b);
}

pub fn run(gpu: Gpu, dir: []const u8) !void {
    var s = try cuda.Stream.init(gpu.d, false);
    defer s.deinit();
    var ck = try core.Checkpoint.openModel(gpu.gpa, gpu.io, dir);
    defer ck.close();
    defer ck.release();
    var r: Rig = .{ .gpu = gpu, .s = s, .loaded = try ink.cuda_dflash2_weights.Weights.load(gpu.d, &ck, cfg.layers_n), .kernels = try ink.cuda_dflash2_ops.Kernels.load(gpu.d), .prompt = &(@as([3000]u32, @splat(7))) };
    defer r.loaded.deinit();
    defer r.kernels.unload();
    r.target.d = gpu.d;
    r.tk.glue = try ink.ops.Kernels.load(gpu.d);
    defer r.tk.glue.unload();
    // tapped rows: bf16 of uniform [-2, 2), fixed seed; `planted` differs in one element of row 100
    const host = try gpu.gpa.alloc(u16, tap_rows * row_bytes / 2);
    defer gpu.gpa.free(host);
    var prng = std.Random.DefaultPrng.init(7462);
    for (host) |*h| h.* = @truncate(@as(u32, @bitCast(prng.random().float(f32) * 4 - 2)) >> 16);
    var taps = try cuda.DeviceBuffer.alloc(gpu.d, host.len * 2);
    defer taps.free();
    try taps.upload(0, std.mem.sliceAsBytes(host));
    host[100 * row_bytes / 2 + 5] ^= 1;
    var planted = try cuda.DeviceBuffer.alloc(gpu.d, host.len * 2);
    defer planted.free();
    try planted.upload(0, std.mem.sliceAsBytes(host));
    try check.expect(try pair(&r, taps.ptr, taps.ptr, &live, &live, true), "DFlash2 absorb: one call a round differs from one call a stream", .{});
    check.pass("DFlash2 absorb: one call a round == one call a stream (gather 64/65, back to back 256/257, ring wrap)", .{});
    try check.expect(try pair(&r, taps.ptr, taps.ptr, &narrow, &wide, false), "DFlash2 absorb: 8192-row prompt passes differ from 2048", .{});
    check.pass("DFlash2 absorb: a 3000-token prompt marked at 1500 in 8192-row passes == 2048-row passes", .{});
    try check.expect(!try pair(&r, taps.ptr, planted.ptr, &live, &live, true), "DFlash2 absorb control: a changed tap row stayed equal", .{});
    check.pass("DFlash2 absorb control: one changed tap element goes red", .{});
}
