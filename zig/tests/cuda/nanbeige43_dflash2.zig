//! Nanbeige4.3-3B DFlash2 acceptance: the published tap map vs planted wrong-pass and block-input maps, and 4 bits.
const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const dense = @import("cuda_dense");
const df = @import("dflash");
const family = @import("nanbeige43_cuda");
const check = @import("check.zig");

const steps = 44;
const Map = struct { name: []const u8, layers: [5]u32 };
/// The published map, then each tap moved to its other pass, then to the step before (the block's input).
const maps = [_]Map{
    .{ .name = "published", .layers = .{ 1, 10, 22, 32, 40 } },
    .{ .name = "plant wrong pass", .layers = .{ 23, 32, 0, 10, 18 } },
    .{ .name = "plant block input", .layers = .{ 0, 9, 21, 31, 39 } },
};

const Case = struct { ids: []const u32, prompt_tokens: ?usize = null };
/// Each block's accepted drafts, in the same block order for every map (the pairing the plant verdict reads).
const Sum = struct { each: std.ArrayList(u8) = .empty };
/// Consecutive blocks overlap (block t's drafts are block t+1's targets): the noise comes from means of this many.
const batch = 8;
/// Of every 20 drafts accepted with the published matrices, the rounded ones must keep this many, over every block.
const rounded_keep = 19;

/// Every step's post-block residual of each row the stream runs, kept on the host ([row][step][hidden] bf16).
const Capture = struct {
    a: std.mem.Allocator,
    d: *const cuda.Driver,
    rows: std.ArrayList(u16) = .empty,
    width: usize,

    fn take(p: *anyopaque, _: *lanes.Stream, f: lanes.backend.Features, start: u64) anyerror!void {
        const c: *Capture = @ptrCast(@alignCast(p));
        if (start * c.width != c.rows.items.len or f.row_bytes != c.width * 2) return error.CaptureGap;
        const at = c.rows.items.len;
        try c.rows.resize(c.a, at + f.rows * c.width);
        const b: cuda.DeviceBuffer = .{ .d = c.d, .ptr = f.buffer + f.offset, .len = f.rows * f.row_bytes, .borrowed = true };
        try b.download(0, std.mem.sliceAsBytes(c.rows.items[at..]));
    }
};

/// `tf-cuda-test nanbeige43-dflash2 MODEL DRAFT CASE.json [CASE.json ...]`: mean accepted drafts a block by map.
pub fn run(gpu: check.Gpu, args: []const [:0]const u8) !void {
    if (args.len < 3) {
        std.debug.print("usage: tf-cuda-test nanbeige43-dflash2 MODEL_DIR DRAFT_DIR CASE.json...\n", .{});
        return error.MissingArgument;
    }
    const a = gpu.gpa;
    const opened = try family.native.open(a, gpu.io, gpu.ctx, args[0], null, .{ .context = 8192, .drafts = false, .lanes = 1 });
    defer opened.deinit(opened.ctx);
    try family.native.attach(opened.ctx, 0, opened.target.m.perSlot());
    const d = opened.target;
    const hidden = d.m.g.hidden;
    var all: [steps]u32 = undefined;
    for (&all, 0..) |*l, i| l.* = @intCast(i);
    try d.setTaps(&all);
    const x = try family.Drafter.init(a, gpu.io, d, args[1], 0);
    defer x.deinit();
    const q = try family.Drafter.init(a, gpu.io, d, args[1], 4);
    defer q.deinit();
    for ([_]@TypeOf(x){ x, q }, [_]cuda.qmmf.Mode{ .bf16, .fp4 }) |dr, mode| try holds(dr, mode);
    try rounded(a, q);
    var four: Sum = .{};
    defer four.each.deinit(a);
    var sums: [maps.len]Sum = @splat(.{});
    defer for (&sums) |*m| m.each.deinit(a);
    for (args[2..]) |path| {
        const json = try std.Io.Dir.cwd().readFileAlloc(gpu.io, path, a, .limited(1 << 22));
        defer a.free(json);
        const parsed = try std.json.parseFromSlice(Case, a, json, .{ .ignore_unknown_fields = true });
        defer parsed.deinit();
        const prefix = parsed.value.prompt_tokens orelse parsed.value.ids.len;
        const ids = parsed.value.ids[0..prefix];
        var tokens: std.ArrayList(u32) = .empty;
        defer tokens.deinit(a);
        var cap: Capture = .{ .a = a, .d = gpu.d, .width = steps * hidden };
        defer cap.rows.deinit(a);
        try greedy(gpu, opened.backend, d, ids, 96, &tokens, &cap);
        for (maps, 0..) |m, i| {
            try score(a, gpu, x, cap.rows.items, steps, hidden, m.layers, tokens.items, prefix, &sums[i]);
        }
        try score(a, gpu, q, cap.rows.items, steps, hidden, maps[0].layers, tokens.items, prefix, &four);
    }
    const base = sums[0].each.items;
    const blocks = base.len;
    var missed: usize = 0;
    for (maps, sums, 0..) |m, plant, i| {
        const got = mean(plant.each.items);
        const loss = paired(base, plant.each.items);
        // red: the loss a block against the published map exceeds three standard errors of its batch means
        const red = i > 0 and loss.mean > 3 * loss.se;
        if (i > 0 and !red) missed += 1;
        const label = if (i == 0) "BASE" else if (red) "RED" else "MISSED";
        const fmt = "{s} {s} taps {any}: {d:.3} drafts accepted a block over {d} blocks (accept length {d:.3}); " ++
            "loss {d:.3} a block, standard error {d:.3}\n";
        std.debug.print(fmt, .{ label, m.name, m.layers, got, blocks, got + 1, loss.mean, loss.se });
    }
    const say = "SUMMARY Nanbeige DFlash2: published map {d:.3} accepted a block, {d} of {d} plants red\n";
    std.debug.print(say, .{ mean(base), maps.len - 1 - missed, maps.len - 1 });
    if (blocks < 4 * batch or mean(base) < 1.0) return error.AcceptanceFloor;
    if (missed > 0) return error.PlantMissed;
    if (four.each.items.len != blocks) return error.RoundedAcceptance;
    const kept = mean(four.each.items) / mean(base);
    const loss = paired(base, four.each.items);
    std.debug.print("--drafter-bits 4: {d:.3} accepted a block, {d:.4} of BF16's; loss {d:.3} a block, standard error {d:.3}\n", .{ mean(four.each.items), kept, loss.mean, loss.se });
    if (20 * drafts(four.each.items) < rounded_keep * drafts(base)) return error.RoundedAcceptance;
}

/// The drafter declares its form and holds it: the selector's projection in BF16, every other matrix as `mode`.
fn holds(x: anytype, mode: cuda.qmmf.Mode) !void {
    const want: df.operators.Mode = if (mode == .bf16) .bf16_reference else .prepared_q4_reference;
    if (x.inner.preparation.mode != want or x.ops.mode != want or x.ops.head_copy != null) return error.DraftForm;
    var it = x.ops.bound.iterator();
    while (it.next()) |e| switch (e.value_ptr.*) {
        .lane => |w| if (w.mode != if (e.key_ptr.* == @intFromPtr(x.graph.hidden_projection.bytes.ptr)) .bf16 else mode) return error.DraftForm,
        else => {},
    };
    for (x.ops.fused.items) |w| if (w.mode != mode) return error.DraftForm;
}

/// Every rounded matrix of the draft, one of edge values and a copy of a lane's: on the device the host rule's bytes.
fn rounded(a: std.mem.Allocator, x: anytype) !void {
    const g = &x.graph;
    const Tensor = @TypeOf(g.fusion);
    var made: std.ArrayList([2]?Tensor) = .empty; // a weight's tensors in its row order
    defer made.deinit(a);
    try made.append(a, .{ g.fusion, null });
    for (g.layers) |ly| {
        const at = ly.attention;
        for ([_]Tensor{ at.q, at.k, at.v, at.o, ly.mlp.down, ly.attention_conv.projection, ly.mlp_conv.projection }) |t| try made.append(a, .{ t, null });
        try made.append(a, .{ ly.mlp.gate, ly.mlp.up });
    }
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    for (made.items) |part| {
        defer _ = arena.reset(.retain_capacity);
        const first = part[0].?;
        var rows: std.ArrayList(u8) = .empty;
        for (part) |t| if (t) |v| try rows.appendSlice(arena.allocator(), v.bytes);
        const w = switch (x.ops.bound.get(@intFromPtr(first.bytes.ptr)) orelse return error.RoundedWeights) {
            .lane => |w| w,
            .gate => |i| x.ops.fused.items[i],
            else => return error.RoundedWeights,
        };
        try same(arena.allocator(), x.b.d, w, rows.items, first.shape[1]);
    }
    // a step of exactly 1: ties, both zeros, a negative rounded to zero; then scales down through e4m3's subnormals
    var edge: [2 * 64]f32 = @splat(0);
    @memcpy(edge[0..12], &[_]f32{ 6, -6, 0.25, -0.75, 2.5, 5, 5.5, -0.0, -0.2, 0.2, 1.25, -1.75 });
    for (edge[32..], 0..) |*v, i| v.* = std.math.ldexp(@as(f32, if (i % 3 == 0) -1.4375 else 1.0625), -@as(i32, @intCast(4 + i / 6)));
    var bits: [edge.len]u16 = undefined;
    for (&bits, edge) |*b, v| b.* = @intCast(@as(u32, @bitCast(v)) >> 16);
    var buffers: dense.bf16_weights.Buffers = .{};
    defer buffers.deinit(a);
    var stage = try cuda.DeviceBuffer.alloc(x.b.d, dense.nvfp4_draft.stageBytes(1154, 64));
    defer stage.free();
    var pack = try cuda.modelopt.Packer.load(x.b.d);
    defer pack.unload();
    var rounder = try dense.nvfp4_draft.Rounder.load(x.b.d);
    defer rounder.unload();
    const l: dense.bf16_weights.Loader = .{ .a = a, .buffers = &buffers, .s = x.b.e.s, .pack = &pack, .stage = stage };
    defer l.settle();
    try stage.upload(0, std.mem.sliceAsBytes(&bits));
    const w = try rounder.lane(l, 2, 64);
    try same(arena.allocator(), x.b.d, w, std.mem.sliceAsBytes(&bits), 64);
    var part = g.fusion; // more rows than a copy takes at a time, and not whole tiles of them
    part.shape[0..2].* = .{ 1154, 64 };
    part.bytes = part.bytes[0 .. 1154 * 64 * 2];
    try same(arena.allocator(), x.b.d, try rounder.copy(l, try l.lane(&.{part}, 64)), part.bytes, 64);
    std.debug.print("--drafter-bits 4: {d} matrices hold the host rule's bytes\n", .{made.items.len + 2});
}

/// `w` on the device against the host rule over the BF16 rows it was made of.
fn same(a: std.mem.Allocator, d: *const cuda.Driver, w: cuda.qmmf.Weight, rows: []const u8, k: usize) !void {
    const n = rows.len / 2 / k;
    if (w.mode != .fp4 or w.k != k or w.n != n or w.npad != cuda.nvfp4.padded(n) or w.codes == 0 or w.scales == 0) return error.RoundedWeights;
    const wide = try a.alloc(u16, n * k);
    @memcpy(std.mem.sliceAsBytes(wide), rows);
    const codes = try a.alloc(u8, n * k / 2);
    const scales = try a.alloc(u8, n * k / 16);
    if (w.scale != dense.nvfp4_draft.reference(wide, codes, scales)) return error.RoundedWeights;
    const words = try a.alloc(u32, @as(usize, w.npad) * k / 8);
    cuda.nvfp4.packWords(words, codes, n, k);
    const tiles = try a.alloc(u8, @as(usize, w.npad) * k / 16);
    cuda.nvfp4.packScales(tiles, scales, n, k);
    for ([_]u64{ w.codes, w.scales }, [_][]const u8{ std.mem.sliceAsBytes(words), tiles }) |ptr, want| {
        const got = try a.alloc(u8, want.len);
        const b: cuda.DeviceBuffer = .{ .d = d, .ptr = ptr, .len = got.len, .borrowed = true };
        try b.download(0, got);
        if (!std.mem.eql(u8, want, got)) return error.RoundedWeights;
    }
}

fn drafts(xs: []const u8) u64 {
    var n: u64 = 0;
    for (xs) |v| n += v;
    return n;
}

fn mean(xs: []const u8) f64 {
    return if (xs.len == 0) 0 else @as(f64, @floatFromInt(drafts(xs))) / @as(f64, @floatFromInt(xs.len));
}

/// The mean of base - plant a block, and its standard error from the means of `batch`-block runs.
fn paired(base: []const u8, plant: []const u8) struct { mean: f64, se: f64 } {
    const runs = base.len / batch;
    if (runs < 2) return .{ .mean = 0, .se = std.math.inf(f64) };
    var means: [512]f64 = undefined;
    const k = @min(runs, means.len);
    var total: f64 = 0;
    for (means[0..k], 0..) |*m, r| {
        var d: f64 = 0;
        for (r * batch..(r + 1) * batch) |j| d += @as(f64, @floatFromInt(base[j])) - @as(f64, @floatFromInt(plant[j]));
        m.* = d / batch;
        total += m.*;
    }
    const mu = total / @as(f64, @floatFromInt(k));
    var v: f64 = 0;
    for (means[0..k]) |m| v += (m - mu) * (m - mu);
    const sd = @sqrt(v / @as(f64, @floatFromInt(k - 1)));
    return .{ .mean = mu, .se = sd / @sqrt(@as(f64, @floatFromInt(k))) };
}

/// The prompt and `n` greedy tokens through the served backend, every row's 44 residuals into `cap`.
fn greedy(gpu: check.Gpu, b: lanes.backend.Backend, d: anytype, ids: []const u32, n: u32, out: *std.ArrayList(u32), cap: *Capture) !void {
    var s = try lanes.Stream.init(gpu.gpa, .{ .id = "nanbeige43-dflash2", .prompt = ids, .max_new = n, .eos = &.{}, .drafts = false });
    defer s.deinit(gpu.gpa);
    defer b.release(&s);
    try out.appendSlice(gpu.gpa, ids);
    try b.vtable.prefill_features.?(b.ptr, &s, d.tap_layers, .{ .ptr = cap, .take = Capture.take });
    var handle = try b.first(&s, ids.len);
    for (0..n) |i| {
        const t = try b.read(handle);
        try out.append(gpu.gpa, t);
        if (i + 1 == n) break;
        const at = ids.len + i;
        handle = try b.queue(&s, .{ .value = t }, at + 1);
        // the one-row step's residuals sit in row 0 of the engine's step taps
        const f: lanes.backend.Features = .{ .buffer = d.tap_step.?.ptr, .offset = 0, .rows = 1, .row_bytes = @intCast(cap.width * 2), .space = .device, .dtype = .bf16 };
        try Capture.take(cap, &s, f, at);
    }
}

/// Drafts a block at each decoded row after prompt: context [0, t], anchor tokens[t + 1], scored t + 2..
fn score(a: std.mem.Allocator, gpu: check.Gpu, x: anytype, rows: []const u16, n_steps: usize, hidden: usize, layers: [5]u32, tokens: []const u32, prefix: usize, out: *Sum) !void {
    const g = &x.graph;
    const c = g.config;
    const total = rows.len / (n_steps * hidden);
    const width: usize = c.tapWidth();
    const host = try a.alloc(u16, total * width);
    defer a.free(host);
    for (0..total) |r| for (layers, 0..) |l, j| {
        @memcpy(host[(r * 5 + j) * hidden ..][0..hidden], rows[(r * n_steps + l) * hidden ..][0..hidden]);
    };
    var dev = try cuda.DeviceBuffer.alloc(gpu.d, host.len * 2);
    defer dev.free();
    try dev.upload(0, std.mem.sliceAsBytes(host));
    const ops = x.ops.ops();
    const prep = x.inner.preparation;
    var ctx: df.operators.Context = .{ .cache = try x.ops.reset(0), .begin = 0, .end = 0 };
    var t: usize = prefix - 1;
    while (t + 1 + c.depth() < tokens.len and t + 1 < total) : (t += 1) {
        while (ctx.end < t + 1) {
            const n: u32 = @intCast(@min(dense.dflash2_ops.absorb_rows, t + 1 - ctx.end));
            var positions: [dense.dflash2_ops.absorb_rows]u64 = undefined;
            for (positions[0..n], 0..) |*p, i| p.* = ctx.end + i;
            const view = try x.ops.tapView(dev.ptr + ctx.end * width * 2, n);
            const next: df.operators.Context = .{ .cache = ctx.cache, .begin = @max(ctx.begin, (ctx.end + n) -| (@as(u64, c.span()) - 1)), .end = ctx.end + n };
            try df.execution.append(ops, g, prep, ctx, view, positions[0..n], next);
            ctx = next;
        }
        var lattice = try df.execution.forwardBlock(ops, g, prep, ctx, tokens[t + 1], c.block);
        defer lattice.deinit();
        // a chain with the edges at the drafter's own weight
        var tree = try df.selector.propose(a, g, lattice, tokens[t + 1], t + 2, .{ .nodes = c.depth(), .children = 1, .edge = 1 });
        defer tree.deinit();
        var k: usize = 0;
        while (k < tree.tokens.len and tree.parents[k] == @as(i32, @intCast(k)) - 1 and tree.tokens[k] == tokens[t + 2 + k]) k += 1;
        try out.each.append(a, @intCast(k));
    }
}
