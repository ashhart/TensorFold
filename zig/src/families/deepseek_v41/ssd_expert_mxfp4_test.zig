//! Host unit tests for native MXFP4 unified-memory SSD routed-expert residency.
const std = @import("std");
const t = std.testing;
const core = @import("core");
const espa = core.espa_expert_stream;
const pk = @import("pack.zig");
const plan = @import("plan.zig");
const names = @import("names.zig");
const named = @import("named.zig");
const ssd_pack = @import("ssd_expert_pack.zig");
const ssd_rt = @import("ssd_expert_runtime.zig");

fn fillPattern(buf: []u8, seed: usize) void {
    for (buf, 0..) |*b, i| b.* = @truncate(seed * 53 +% i * 19 +% (i / 23));
}

fn writeSyntheticMxfp4Checkpoint(a: std.mem.Allocator, io: std.Io, dir: std.Io.Dir) !void {
    const D: usize = 64;
    const I: usize = 64;
    const proj_names = [_][]const u8{ "w1", "w2", "w3" };
    var specs: std.ArrayList(pk.Spec) = .empty;
    defer {
        for (specs.items) |s| {
            a.free(s.name);
            a.free(s.shape);
        }
        specs.deinit(a);
    }
    var sizes: std.ArrayList(usize) = .empty;
    defer sizes.deinit(a);
    for ([_]u32{ 0, 1 }) |layer| {
        for (0..6) |e| {
            for (proj_names) |pn| {
                const rows: usize = if (std.mem.eql(u8, pn, "w2")) D else I;
                const cols: usize = if (std.mem.eql(u8, pn, "w2")) I else D;
                const wnm = try std.fmt.allocPrint(a, "model.layers.{d}.ffn.experts.{d}.{s}.weight", .{ layer, e, pn });
                try specs.append(a, .{ .name = wnm, .dtype = "U8", .shape = try a.dupe(usize, &.{ rows, cols / 2 }) });
                try sizes.append(a, rows * (cols / 2));
                const snm = try std.fmt.allocPrint(a, "model.layers.{d}.ffn.experts.{d}.{s}.scale", .{ layer, e, pn });
                try specs.append(a, .{ .name = snm, .dtype = "U8", .shape = try a.dupe(usize, &.{ rows, cols / 32 }) });
                try sizes.append(a, rows * (cols / 32));
            }
        }
    }
    const img = try pk.image(a, specs.items);
    defer a.free(img);
    var total: usize = 0;
    for (sizes.items) |sz| total += sz;
    var at = img.len - total;
    for (sizes.items, 0..) |sz, idx| {
        fillPattern(img[at .. at + sz], idx + 7);
        at += sz;
    }
    try dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = img });
}

fn buildMxfp4Plan(a: std.mem.Allocator, rank: u32, world: u32) !plan.Plan {
    var arena = std.heap.ArenaAllocator.init(a);
    errdefer arena.deinit();
    const al = arena.allocator();
    const projs = [_]names.ExpertProj{ .w1, .w2, .w3 };
    const layers = try al.alloc(plan.LayerPlan, 2);
    const half: u32 = 64 / world;
    for ([_]u32{ 0, 1 }, layers) |layer_idx, *lp| {
        const block = try std.fmt.allocPrint(al, "model.layers.{d}", .{layer_idx});
        var ex_plans: [3]plan.ExpertsPlan = undefined;
        for (projs, 0..) |proj, pi| {
            const is_down = proj == .w2;
            ex_plans[pi] = .{
                .proj = proj,
                .form = .{ .mxfp4 = .{
                    .count = 6,
                    .ids = .{ .lo = 0, .len = 6 },
                    .n = 64,
                    .k = 64,
                    .rows = if (is_down) .{ .lo = 0, .len = 64 } else .{ .lo = rank * half, .len = half },
                    .cols = if (is_down) .{ .lo = rank * half, .len = half } else .{ .lo = 0, .len = 64 },
                } },
            };
        }
        lp.* = .{ .index = layer_idx, .prefix = block, .mode = .swa, .groups = &.{}, .natives = &.{}, .experts = ex_plans, .gate_up_mismatch = 0 };
    }
    return .{ .arena = arena, .rank = rank, .world = world, .layers = layers, .top = &.{}, .head = null, .dspark = null, .leftovers = &.{} };
}

const MockMxfp4Sink = struct {
    row_ptrs: [2][6]u64 = .{ .{ 0, 0, 0, 0, 0, 0 }, .{ 0, 0, 0, 0, 0, 0 } },
    uploads: u32 = 0,

    pub fn uploadLayer(self: *MockMxfp4Sink, checkpoint_layer: u32, ptrs: [3][]const u64) !void {
        try t.expectEqual(@as(usize, 6), ptrs[0].len);
        try t.expectEqual(@as(usize, 0), ptrs[1].len);
        try t.expectEqual(@as(usize, 0), ptrs[2].len);
        @memcpy(&self.row_ptrs[checkpoint_layer], ptrs[0]);
        self.uploads += 1;
    }
};

test "dsv41 ssd runtime: native MXFP4 TP=2 eviction, zeroing, 6-tensor byte parity, and releaseExperts skip" {
    const a = t.allocator;
    const io = t.io;
    var tmp_ckpt = t.tmpDir(.{ .iterate = true });
    defer tmp_ckpt.cleanup();
    var tmp_ssd = t.tmpDir(.{ .iterate = true });
    defer tmp_ssd.cleanup();

    try writeSyntheticMxfp4Checkpoint(a, io, tmp_ckpt.dir);
    const ckpt_dir = try tmp_ckpt.dir.realPathFileAlloc(io, ".", a);
    defer a.free(ckpt_dir);
    var pack = try pk.Pack.open(a, io, ckpt_dir);
    defer pack.deinit();

    for ([_]u32{ 0, 1 }) |rank| {
        var pl = try buildMxfp4Plan(a, rank, 2);
        defer pl.deinit();
        const built = try ssd_pack.packFromPlan(a, io, &pack, &pl, tmp_ssd.dir);

        var rt = try ssd_rt.Runtime.open(a, io, tmp_ssd.dir, rank, 2, built.stride_bytes * 4, 2, .{ .verify_rows = true });
        defer rt.deinit();
        try t.expectEqual(espa.WeightFormat.mxfp4, rt.weightFormat());
        try t.expectEqual(@as(usize, 1), rt.tableCount());
        try rt.validateAgainstPlan(&pl);
        try rt.verifyCheckpointAnchors(io, &pack, &pl);

        var sink: MockMxfp4Sink = .{};
        const s1 = try rt.ensureLayer(0, &.{ 0, 2 }, &sink);
        try t.expectEqual(@as(u32, 2), s1.misses);
        const s2 = try rt.ensureLayer(1, &.{ 1, 3 }, &sink);
        try t.expectEqual(@as(u32, 2), s2.misses);
        const s3 = try rt.ensureLayer(0, &.{ 4, 5, 1 }, &sink);
        try t.expectEqual(@as(u32, 3), s3.evictions);
        try rt.cache.verifyInvariants();

        // Verify all 6 packed tensors (w1.w/s, w3.w/s, w2.w/s) match stage_release byte-for-byte.
        const lay = rt.reader.layout();
        const sr = @import("stage_release.zig");
        for ([_]usize{ 4, 5, 1 }) |e| {
            const rb = sink.row_ptrs[0][e];
            try t.expect(rb != 0);
            for (ssd_rt.proj_order, 0..) |pi, slot| {
                const ep = &pl.layers[0].experts[pi];
                var full = try sr.experts(a, io, &pack, pl.layers[0].prefix, ep);
                defer full.deinit(a);
                const w_len: usize = @intCast(lay.tensor_spans[slot * 2].byte_len);
                const s_len: usize = @intCast(lay.tensor_spans[slot * 2 + 1].byte_len);
                const got_w: [*]const u8 = @ptrFromInt(@as(usize, @intCast(rb + lay.tensor_spans[slot * 2].offset)));
                const got_s: [*]const u8 = @ptrFromInt(@as(usize, @intCast(rb + lay.tensor_spans[slot * 2 + 1].offset)));
                try t.expectEqualSlices(u8, full.w[e * w_len ..][0..w_len], got_w[0..w_len]);
                try t.expectEqualSlices(u8, full.s[e * s_len ..][0..s_len], got_s[0..s_len]);
            }
        }
        // Evicted experts have row_ptrs zeroed.
        for (0..2) |L| for (0..6) |e| {
            const res = (try rt.cache.gpuSlotOf(.{ .layer = @intCast(L), .expert = @intCast(e) })) != null;
            try t.expectEqual(res, sink.row_ptrs[L][e] != 0);
        };
        try rt.releasePinned();

        // named.Builder.skip_routed_trellis omits MXFP4 routed expert weights.
        var b_skip: named.Builder = .{ .gpa = a, .io = io, .pack = &pack, .skip_routed_trellis = true };
        defer b_skip.deinit();
        try b_skip.layer(&pl.layers[0], 2, rank, 2);
        try t.expectEqual(@as(usize, 0), b_skip.out.items.len);
    }
}
