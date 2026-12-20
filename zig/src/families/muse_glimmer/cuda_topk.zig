//! Exact FP32 GPU Top-K sampler helper (k <= 128) matching `lanes.gpu_rule.sample` bit-for-bit.
const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const kern = @import("cuda_kernels.zig");
const fwd = @import("cuda_forward.zig");

pub const chunks: u32 = 32;
pub const max_k: u32 = 128;
pub const max_vocab: usize = chunks * 6400;
const threads: u32 = kern.ops_threads;

pub const TopkSampler = struct {
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    p1: cuda.Function,
    p2: cuda.Function,
    part_k: cuda.DeviceBuffer,
    part_i: cuda.DeviceBuffer,
    out_v: cuda.DeviceBuffer,
    out_i: cuda.DeviceBuffer,
    host_v: []f32,
    host_i: []u32,
    max_rows: usize,
    vocab: usize,

    pub fn init(gpa: std.mem.Allocator, d: *const cuda.Driver, ops: *const kern.Ops, max_rows: usize, vocab: usize) !?TopkSampler {
        if (vocab == 0 or vocab > max_vocab or max_rows == 0) return null;
        const p1 = ops.ops_mod.function("tf_mg_topk_f32_p1") catch return null;
        const p2 = ops.ops_mod.function("tf_mg_topk_f32_p2") catch return null;

        const part_bytes: usize = max_rows * chunks * max_k * @sizeOf(u32);
        const out_bytes: usize = max_rows * max_k * @sizeOf(u32);
        var part_k = try cuda.DeviceBuffer.alloc(d, part_bytes);
        errdefer part_k.free();
        var part_i = try cuda.DeviceBuffer.alloc(d, part_bytes);
        errdefer part_i.free();
        var out_v = try cuda.DeviceBuffer.alloc(d, out_bytes);
        errdefer out_v.free();
        var out_i = try cuda.DeviceBuffer.alloc(d, out_bytes);
        errdefer out_i.free();
        const host_v = try gpa.alloc(f32, max_rows * max_k);
        errdefer gpa.free(host_v);
        const host_i = try gpa.alloc(u32, max_rows * max_k);
        errdefer gpa.free(host_i);

        return .{
            .gpa = gpa,
            .d = d,
            .p1 = p1,
            .p2 = p2,
            .part_k = part_k,
            .part_i = part_i,
            .out_v = out_v,
            .out_i = out_i,
            .host_v = host_v,
            .host_i = host_i,
            .max_rows = max_rows,
            .vocab = vocab,
        };
    }

    pub fn deinit(t: *TopkSampler) void {
        t.gpa.free(t.host_i);
        t.gpa.free(t.host_v);
        t.out_i.free();
        t.out_v.free();
        t.part_i.free();
        t.part_k.free();
        t.* = undefined;
    }

    pub fn canUse(t: *const TopkSampler, smp: lanes.Sampling, rows: usize) bool {
        return rows > 0 and rows <= t.max_rows and smp.temperature > 0.0 and
            smp.top_k >= 1 and smp.top_k <= max_k;
    }

    pub fn launch(t: *const TopkSampler, s: cuda.Stream, logits: u64, rows: usize, smp: lanes.Sampling) !void {
        const k: u32 = @intCast(@min(@as(usize, smp.top_k), t.vocab));
        const inv_t: f32 = @floatCast(1.0 / @max(smp.temperature, 1e-6));
        var a1: cuda.Args = .{};
        a1.add(logits);
        a1.add(t.part_k.ptr);
        a1.add(t.part_i.ptr);
        a1.add(@as(i32, @intCast(t.vocab)));
        a1.add(@as(i32, @intCast(rows)));
        a1.add(@as(i32, @intCast(chunks)));
        a1.add(@as(i32, @intCast(k)));
        a1.add(inv_t);
        try cuda.launch.launch(t.p1, .{ .grid = .{ .x = chunks, .y = @intCast(rows) }, .block = .{ .x = threads } }, s, &a1);

        var a2: cuda.Args = .{};
        a2.add(logits);
        a2.add(t.part_k.ptr);
        a2.add(t.part_i.ptr);
        a2.add(t.out_v.ptr);
        a2.add(t.out_i.ptr);
        a2.add(@as(i32, @intCast(t.vocab)));
        a2.add(@as(i32, @intCast(rows)));
        a2.add(@as(i32, @intCast(chunks * k)));
        a2.add(@as(i32, @intCast(k)));
        try cuda.launch.launch(t.p2, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = threads } }, s, &a2);
    }

    pub fn finishBatch(
        t: *TopkSampler,
        s: cuda.Stream,
        smp: lanes.Sampling,
        rows: usize,
        picks: []const fwd.Pick,
        positions: []const u64,
        out_tokens: []u32,
        need_sync: bool,
    ) !void {
        if (need_sync) try s.synchronize();
        const k: usize = @min(@as(usize, smp.top_k), t.vocab);
        const count = rows * k;
        try cuda.memory.download(t.d, t.out_v.ptr, std.mem.sliceAsBytes(t.host_v[0..count]));
        try cuda.memory.download(t.d, t.out_i.ptr, std.mem.sliceAsBytes(t.host_i[0..count]));
        for (0..rows) |r| {
            if (picks[r].nonfinite) return error.NonFiniteLogits;
            const vals = t.host_v[r * k ..][0..k];
            const ids = t.host_i[r * k ..][0..k];
            out_tokens[r] = try lanes.gpu_rule.sample(t.gpa, vals, smp, @intCast(positions[r] - 1), ids);
        }
    }
};
