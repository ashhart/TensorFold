//! Host recording and deterministic scalar evaluation of real reset wrappers; no Metal shader runs.
const std = @import("std");
const mtl = @import("metal");
const ck = @import("../../../core/checkpoint_metal.zig");
const layer_plan = @import("../plan.zig");
const state = @import("state.zig");
const model_file = @import("model.zig");
const batch = @import("inkling2_glue_plan").reset_batch;
const Ref = @import("inkling2_metal_ref").Ref;
const metal_reset = @import("reset.zig");
const tree_gpu_test = @import("tree_gpu_test.zig");
const synthetic_model = @import("synthetic_model.zig");
const t = std.testing;

fn dummyBuf(tag: usize) mtl.Buffer {
    return .{ .id = @ptrFromInt(tag * 0x1000) };
}

const FakeWeights = struct { attn_queries: [23]ck.Tensor };
const FakeModel = struct {
    glue: struct { cached_ar: u32 },
    batch_reset: bool,
    runtime: [std.enums.values(model_file.RuntimeOp).len]u32,
    weights: FakeWeights,
    weight_plan: layer_plan.Plan,
};
const Dispatch = enum { none, groups, threads };
const Launch = struct {
    pipeline: u32 = 0,
    buffers: [5]usize = @splat(0),
    offsets: [5]usize = @splat(0),
    sources: u32 = 0,
    queries: u32 = 0,
    rows: u32 = 0,
    blocks_stride: u32 = 0,
    partial_stride: u32 = 0,
    inv_stride: u32 = 0,
    out_stride: u32 = 0,
    role_stride: u32 = 0,
    count: u32 = 0,
    width: u32 = 0,
    src_stride: u32 = 0,
    dst_stride: u32 = 0,
    value_slot: usize = std.math.maxInt(usize),
    dispatch: Dispatch = .none,
    groups: mtl.Size = mtl.Size.of(0, 0, 0),
    threads: mtl.Size = mtl.Size.of(0, 0, 0),
};
const Recorder = struct {
    launches: [3 * batch.max_rows]Launch = undefined,
    count: usize = 0,
    current: Launch = .{},
    pub fn setPipeline(r: *Recorder, pipeline: u32) void {
        r.current.pipeline = pipeline;
    }
    pub fn setBuffer(r: *Recorder, buf: mtl.Buffer, off: usize, slot: usize) void {
        r.current.buffers[slot] = @intFromPtr(buf.id);
        r.current.offsets[slot] = off;
    }
    pub fn setValue(r: *Recorder, val: anytype, slot: usize) void {
        r.current.value_slot = slot;
        inline for (@typeInfo(@TypeOf(val)).@"struct".field_names) |name| {
            if (@hasField(Launch, name)) @field(r.current, name) = @field(val, name);
        }
    }
    fn finish(r: *Recorder, groups: mtl.Size, threads: mtl.Size) void {
        r.current.groups = groups;
        r.current.threads = threads;
        r.launches[r.count] = r.current;
        r.count += 1;
        r.current = .{};
    }
    pub fn dispatchGroups(r: *Recorder, groups: mtl.Size, threads: mtl.Size) void {
        r.current.dispatch = .groups;
        r.finish(groups, threads);
    }
    pub fn dispatchThreads(r: *Recorder, groups: mtl.Size, threads: mtl.Size) void {
        r.current.dispatch = .threads;
        r.finish(groups, threads);
    }
};

const query_base = 17 * 4;
fn fakeModel(queries: u8, sources: u32, opt_in: bool) FakeModel {
    var m: FakeModel = undefined;
    m.glue = .{ .cached_ar = 55 };
    m.batch_reset = opt_in;
    for (&m.runtime, 0..) |*p, i| p.* = @intCast(100 + i);
    m.weight_plan.n = 24;
    m.weight_plan.layers[1] = undefined;
    m.weight_plan.layers[1].kind = .local;
    m.weight_plan.layers[1].attn_queries = queries;
    m.weight_plan.layers[1].attn_sources = sources;
    m.weights.attn_queries[0] = .{ .buffer = dummyBuf(4), .offset = query_base, .bytes = (17 + 3 * batch.hidden) * 4, .dtype = .f32, .shape = .{ 3, batch.hidden, 1, 1, 1 }, .rank = 2 };
    return m;
}

fn fakeScratch() state.Scratch {
    var s: state.Scratch = undefined;
    s.blocks = dummyBuf(1);
    s.partial = dummyBuf(2);
    s.block_inv_rms = dummyBuf(3);
    s.ar = dummyBuf(5);
    return s;
}

fn encode(m: *FakeModel, s: *state.Scratch, rows: usize) Recorder {
    const v: layer_plan.Visit = .{ .layer = 1, .pass = 0, .cache_slot = 0, .previous_core_start = null };
    var rec: Recorder = .{};
    metal_reset.cachedAttention(m, &rec, s, &v, rows);
    return rec;
}

fn bf16(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    return @truncate((bits +% 0x7fff +% ((bits >> 16) & 1)) >> 16);
}
fn fromBf16(x: u16) f32 {
    return @bitCast(@as(u32, x) << 16);
}

const Inputs = struct {
    blocks: []const u16,
    partial: []const f32,
    inv: []const f32,
    queries: []const f32,
};

fn evaluate(launch: Launch, input: Inputs, out: []f32) void {
    for (0..launch.queries) |query| for (0..launch.rows) |row| {
        const partial_base = launch.offsets[1] / 4 + row * launch.partial_stride;
        var square: f32 = 0;
        for (0..batch.hidden) |d| {
            const x = input.partial[partial_base + d];
            square += x * x;
        }
        var means: [5]f32 = undefined;
        for (0..launch.sources) |source| means[source] = if (source + 1 == launch.sources) 1 / @sqrt(square / batch.hidden + 1e-6) else input.inv[launch.offsets[2] / 4 + row * launch.inv_stride + source];
        var weights: [5]f32 = undefined;
        var peak = -std.math.inf(f32);
        for (0..launch.sources) |source| {
            var dot: f32 = 0;
            for (0..batch.hidden) |d| {
                const value = if (source + 1 == launch.sources) input.partial[partial_base + d] else fromBf16(input.blocks[launch.offsets[0] / 2 + row * launch.blocks_stride + source * batch.hidden + d]);
                dot += input.queries[launch.offsets[3] / 4 + query * batch.hidden + d] * (value * means[source]);
            }
            weights[source] = dot * (@as(f32, 1) / 48);
            peak = @max(peak, weights[source]);
        }
        var denominator: f32 = 0;
        for (0..launch.sources) |source| {
            weights[source] = @exp(weights[source] - peak);
            denominator += weights[source];
        }
        for (0..launch.sources) |source| weights[source] /= denominator;
        const out_base = launch.offsets[4] / 4 + query * launch.role_stride + row * launch.out_stride;
        for (0..batch.hidden) |d| {
            var acc: f32 = 0;
            for (0..launch.sources) |source| {
                const value = if (source + 1 == launch.sources) input.partial[partial_base + d] else fromBf16(input.blocks[launch.offsets[0] / 2 + row * launch.blocks_stride + source * batch.hidden + d]);
                acc += weights[source] * (value * means[source]);
            }
            out[out_base + d] = acc;
        }
    };
}

fn expectBuffer(want: mtl.Buffer, got: usize) !void {
    try t.expectEqual(@intFromPtr(want.id), got);
}

fn expectCachedAbi(launch: Launch, m: *const FakeModel, s: *const state.Scratch, offsets: [5]usize) !void {
    try t.expectEqual(m.glue.cached_ar, launch.pipeline);
    try t.expectEqual(Dispatch.groups, launch.dispatch);
    try t.expectEqual(@as(usize, 5), launch.value_slot);
    try t.expectEqual(@as(u32, 256), launch.threads.width);
    try t.expectEqual(@as(u32, 1), launch.threads.height);
    try t.expectEqual(@as(u32, 1), launch.threads.depth);
    const buffers = [_]mtl.Buffer{ s.blocks, s.partial, s.block_inv_rms, m.weights.attn_queries[0].buffer, s.ar };
    for (0..5) |slot| {
        try expectBuffer(buffers[slot], launch.buffers[slot]);
        try t.expectEqual(offsets[slot], launch.offsets[slot]);
    }
}

test "production reset synthetic constructor initializes batch reset on raw model memory" {
    const m = try t.allocator.create(model_file.Model);
    defer t.allocator.destroy(m);
    @memset(std.mem.asBytes(m), 0xaa);
    synthetic_model.init(m, tree_gpu_test.syntheticConfig());
    try t.expectEqual(false, m.batch_reset);
    try t.expect(m.decode_projections == null);
}

test "production reset copy wrapper covers the 256-row boundary in one launch" {
    var m = fakeModel(1, 1, true);
    const from: Ref = .{ .buf = dummyBuf(8), .off = 128 };
    const to: Ref = .{ .buf = dummyBuf(9), .off = 256 };
    var rec: Recorder = .{};
    metal_reset.copyBF16Rows(&m, &rec, from, to, batch.max_rows);
    try t.expectEqual(@as(usize, 1), rec.count);
    const launch = rec.launches[0];
    try t.expectEqual(m.runtime[@backingInt(model_file.RuntimeOp.copy_bf16_rows)], launch.pipeline);
    try expectBuffer(from.buf, launch.buffers[0]);
    try expectBuffer(to.buf, launch.buffers[1]);
    try t.expectEqual(@as(usize, 2), launch.value_slot);
    try t.expectEqual(Dispatch.threads, launch.dispatch);
    try t.expectEqual(@as(u32, 256), launch.threads.width);
    try t.expectEqual(@as(u32, 1), launch.threads.height);
    try t.expectEqual(@as(u32, 1), launch.threads.depth);
    try t.expectEqual(@as(u32, batch.max_rows * batch.hidden), launch.count);
    try t.expectEqual(batch.hidden, launch.width);
    try t.expectEqual(batch.block_slots * batch.hidden, launch.src_stride);
    try t.expectEqual(batch.hidden, launch.dst_stride);
    try t.expectEqual(from.off, launch.offsets[0]);
    try t.expectEqual(to.off, launch.offsets[1]);
    try t.expectEqual(launch.count, launch.groups.width);
}

test "production reset batched and default-off cached AR output bytes match" {
    const a = t.allocator;
    const blocks = try a.alloc(u16, batch.max_rows * batch.block_slots * batch.hidden);
    defer a.free(blocks);
    const partial = try a.alloc(f32, batch.max_rows * batch.hidden);
    defer a.free(partial);
    const inv = try a.alloc(f32, batch.max_rows * batch.block_slots);
    defer a.free(inv);
    const queries = try a.alloc(f32, 17 + 3 * batch.hidden);
    defer a.free(queries);
    const batched_out = try a.alloc(f32, 3 * batch.max_rows * batch.hidden);
    defer a.free(batched_out);
    const legacy_out = try a.alloc(f32, 3 * batch.max_rows * batch.hidden);
    defer a.free(legacy_out);
    for (blocks, 0..) |*v, i| v.* = bf16(@as(f32, @floatFromInt(@as(i32, @intCast(i % 17)) - 8)) / 16);
    for (partial, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 13)) - 6)) / 32;
    for (inv, 0..) |*v, i| v.* = 1 + @as(f32, @floatFromInt(i % 7)) / 10;
    for (queries, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 11)) - 5)) / 16;
    const input: Inputs = .{ .blocks = blocks, .partial = partial, .inv = inv, .queries = queries };
    var s = fakeScratch();
    for ([_]usize{ 1, 2, 3, 32, 256 }) |rows| for ([_]u8{ 2, 3 }) |query_count| for (1..6) |source_count| {
        const used = @as(usize, query_count) * rows * batch.hidden;
        @memset(batched_out[0..used], std.math.nan(f32));
        @memset(legacy_out[0..used], std.math.nan(f32));
        var batched_model = fakeModel(query_count, @intCast(source_count), true);
        const batched = encode(&batched_model, &s, rows);
        try t.expectEqual(@as(usize, 1), batched.count);
        const batched_launch = batched.launches[0];
        try t.expectEqual(source_count, batched_launch.sources);
        try t.expectEqual(query_count, batched_launch.queries);
        try t.expectEqual(rows, batched_launch.rows);
        try t.expectEqual(batch.block_slots * batch.hidden, batched_launch.blocks_stride);
        try t.expectEqual(batch.hidden, batched_launch.partial_stride);
        try t.expectEqual(batch.block_slots, batched_launch.inv_stride);
        try t.expectEqual(batch.hidden, batched_launch.out_stride);
        try t.expectEqual(rows * batch.hidden, batched_launch.role_stride);
        try t.expectEqual(query_count, batched_launch.groups.width);
        try t.expectEqual(rows, batched_launch.groups.height);
        try t.expectEqual(@as(u32, 1), batched_launch.groups.depth);
        try expectCachedAbi(batched_launch, &batched_model, &s, .{ 0, 0, 0, query_base, 0 });
        evaluate(batched_launch, input, batched_out);

        var legacy_model = fakeModel(query_count, @intCast(source_count), false);
        const legacy = encode(&legacy_model, &s, rows);
        try t.expectEqual(query_count * rows, legacy.count);
        for (0..query_count) |role| for (0..rows) |row| {
            const launch = legacy.launches[role * rows + row];
            try t.expectEqual(source_count, launch.sources);
            try t.expectEqual(@as(u32, 1), launch.queries);
            try t.expectEqual(@as(u32, 1), launch.rows);
            try t.expectEqual(@as(u32, 0), launch.blocks_stride);
            try t.expectEqual(@as(u32, 0), launch.partial_stride);
            try t.expectEqual(@as(u32, 0), launch.inv_stride);
            try t.expectEqual(@as(u32, 0), launch.out_stride);
            try t.expectEqual(batch.hidden, launch.role_stride);
            try t.expectEqual(@as(u32, 1), launch.groups.width);
            try t.expectEqual(@as(u32, 1), launch.groups.height);
            try t.expectEqual(@as(u32, 1), launch.groups.depth);
            try expectCachedAbi(launch, &legacy_model, &s, .{
                row * batch.block_slots * batch.hidden * 2,
                row * batch.hidden * 4,
                row * batch.block_slots * 4,
                query_base + role * batch.hidden * 4,
                (role * rows + row) * batch.hidden * 4,
            });
            evaluate(launch, input, legacy_out);
        };
        try t.expectEqualSlices(u8, std.mem.sliceAsBytes(legacy_out[0..used]), std.mem.sliceAsBytes(batched_out[0..used]));
    };
}
