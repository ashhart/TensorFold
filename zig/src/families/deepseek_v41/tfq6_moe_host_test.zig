//! Host-only tests for DeepSeek-V4.1 CUDA TFQ MoE admission, planning, emission, and combine ABI.
const std = @import("std");
const testing = std.testing;
const Config = @import("config.zig").Config;
const cuda_format = @import("cuda_format.zig");
const block = @import("block.zig");
const rd = @import("release_dense.zig");
const rm = @import("release_moe.zig");
const plan = @import("plan.zig");
const stage_release = @import("stage_release.zig");
const kr_ex = @import("dsv41_kernels").release.ex;

test "DeepSeek TFQ MoE: CUDA format gate admits world=1 and world=3 TFQ MoE while preserving release refusals" {
    const a = testing.allocator;
    var release = try Config.parse(a, @embedFile("fixtures/flash1017-config.json"));
    try testing.expect(!release.tfq6_moe);
    try testing.expectEqualStrings(cuda_format.release_world_problem, cuda_format.problem(&release, 1, false).?);
    try testing.expectEqualStrings(cuda_format.release_preview_problem, cuda_format.problem(&release, 4, false).?);
    try testing.expect(cuda_format.problem(&release, 4, true) == null);

    release.tfq6_moe = true;
    try testing.expect(cuda_format.problem(&release, 1, false) == null);
    try testing.expect(cuda_format.problem(&release, 1, true) == null);
    // world 3: every rank a 768-column share of every expert, the shared expert's cut, on TFQ's 128-column tiles
    try testing.expect(cuda_format.problem(&release, 3, false) == null);
    for (0..3) |r| try testing.expectEqual(@as(u32, 768), (try @import("partition.zig").expertShare(&release, r, 3)).len);
    // world 4's 576 columns are off the grid; world 2 has no receipts yet
    try testing.expect(!cuda_format.tfq6Cuts(&release, 4));
    for ([_]u32{ 2, 4, 8 }) |w| try testing.expectEqualStrings(cuda_format.tfq6_world_problem, cuda_format.problem(&release, w, true).?);
}

test "DeepSeek TFQ MoE: backbone emits TFQ MoE call while non-backbone and off keep release MXFP4" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var cfg: Config = .{ .format = .release_fp8, .tfq6_moe = true };
    var w: block.Widths = .{};
    const L: u32 = 3;
    inline for (.{ "w1", "w2", "w3" }) |p| try w.release.put(a, "L3.moe.shared.0." ++ p, .fp8);

    var e: block.Emitter = .{
        .a = a,
        .cfg = &cfg,
        .w = &w,
        .o = .{ .format = .release_fp8, .tfq6_moe = true, .world = 1 },
        .n = 4,
        .start = 0,
    };
    const x = try e.buf("w.out", .{}, .bf16, &.{ 4, cfg.hidden });
    const out = try e.buf("L.moe", .{}, .f32, &.{ 4, cfg.hidden });
    try rm.body(&e, L, 4, x, "bias", out);
    const last = e.out.items[e.out.items.len - 1];
    try testing.expectEqualStrings(rd.ext ++ ".tfq6_moe", last.name);
    try testing.expectEqual(@as(i64, L), last.args[6].arg.i);
    try testing.expectEqualStrings("L.rel.sy", last.args[4].arg.t.role.buf);
    try testing.expectEqualStrings("L.moe", last.args[5].arg.t.role.buf);

    // Without shared experts, shared argument stays an empty bf16 tensor.
    cfg.shared_experts = 0;
    var e0: block.Emitter = .{
        .a = a,
        .cfg = &cfg,
        .w = &w,
        .o = .{ .format = .release_fp8, .tfq6_moe = true, .world = 1 },
        .n = 2,
        .start = 0,
    };
    const x0 = try e0.buf("w.out", .{}, .bf16, &.{ 2, cfg.hidden });
    const out0 = try e0.buf("L.moe", .{}, .bf16, &.{ 2, cfg.hidden });
    try rm.body(&e0, L, 2, x0, "bias", out0);
    const last0 = e0.out.items[e0.out.items.len - 1];
    try testing.expectEqualStrings(rd.ext ++ ".tfq6_moe", last0.name);
    try testing.expect(last0.args[4].arg.t.role == .empty);
}

test "DeepSeek TFQ MoE: stage_release refuses TFQ experts and combine enforces ABI and bounds" {
    try testing.expectEqual(@as(usize, 80), @sizeOf(kr_ex.Tfq6Combine));
    const tfq_plan: plan.ExpertsPlan = .{ .proj = .w1, .form = .{ .tfq6 = .{ .count = 256, .n = 2048, .k = 5120 } } };
    try testing.expectError(error.UnexpectedTensor, stage_release.experts(testing.allocator, testing.io, undefined, "L0", &tfq_plan));

    var ops: kr_ex.Ops = .{ .f = undefined, .s = undefined };
    const base_p: kr_ex.Tfq6Combine = .{
        .ey = 0x1000,
        .wts = 0x2000,
        .wts_ld = 6,
        .shared = 0x3000,
        .shared_ld = 5120,
        .y = 0x4000,
        .y_ld = 5120,
        .m = 1,
        .n = 5120,
        .topk = 6,
    };
    var bad = base_p;
    bad.m = 0;
    try testing.expectError(error.Shape, ops.tfq6Combine(bad));
    bad = base_p;
    bad.wts_ld = 5;
    try testing.expectError(error.Shape, ops.tfq6Combine(bad));
    bad = base_p;
    bad.shared_ld = 256;
    try testing.expectError(error.Shape, ops.tfq6Combine(bad));
    bad = base_p;
    bad.y_ld = 5119;
    try testing.expectError(error.Shape, ops.tfq6Combine(bad));
}

test "DeepSeek TFQ MoE: readShardBatch joins threads, closes files, and keeps buffers valid on error" {
    const dk = @import("dsv41_kernels");
    const a = testing.allocator;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "s0.bin", .data = "alpha-00" });
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "s1.bin", .data = "beta-1111" });
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "s2.bin", .data = "gamma-222222" });
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "s3.bin", .data = "delta-333333333333" });
    const dir = try tmp.dir.realPathFileAlloc(testing.io, ".", a);
    defer a.free(dir);

    var p_owned: [5][]u8 = undefined;
    p_owned[0] = try std.fs.path.join(a, &.{ dir, "s0.bin" });
    p_owned[1] = try std.fs.path.join(a, &.{ dir, "s1.bin" });
    p_owned[2] = try std.fs.path.join(a, &.{ dir, "s2.bin" });
    p_owned[3] = try std.fs.path.join(a, &.{ dir, "s3.bin" });
    p_owned[4] = try std.fs.path.join(a, &.{ dir, "missing.bin" });
    defer for (p_owned) |p| a.free(p);

    var slots: [4]dk.ShardSlot = .{ .{}, .{}, .{}, .{} };
    defer for (&slots) |*sl| sl.deinit(a, testing.io);

    // Parallel 4-slot read succeeds and closes every file handle cleanly.
    const p4 = [4][]const u8{ p_owned[0], p_owned[1], p_owned[2], p_owned[3] };
    try dk.readShardBatch(a, testing.io, &slots, &p4);
    try testing.expectEqualStrings("alpha-00", slots[0].buf[0..slots[0].len]);
    try testing.expectEqualStrings("beta-1111", slots[1].buf[0..slots[1].len]);
    try testing.expectEqualStrings("gamma-222222", slots[2].buf[0..slots[2].len]);
    try testing.expectEqualStrings("delta-333333333333", slots[3].buf[0..slots[3].len]);
    for (&slots) |*sl| try testing.expect(sl.file == null);

    // Missing later shard refuses in setup phase and closes earlier opened files with zero leaks.
    const p_miss = [2][]const u8{ p_owned[0], p_owned[4] };
    try testing.expectError(error.FileNotFound, dk.readShardBatch(a, testing.io, &slots, &p_miss));
    for (&slots) |*sl| try testing.expect(sl.file == null);

    // OOM while growing an existing slot buffer preserves the prior buffer without double-free.
    var fail_alloc = testing.FailingAllocator.init(a, .{ .fail_index = 0 });
    const p_grow = [1][]const u8{p_owned[3]};
    try testing.expectError(error.OutOfMemory, dk.readShardBatch(fail_alloc.allocator(), testing.io, &slots, &p_grow));
    try testing.expectEqual(@as(usize, "alpha-00".len), slots[0].buf.len);
    try testing.expect(slots[0].file == null);
}

test "TF_DSV41_EXPERT_TOPP is admitted for TFQ MoE release runs and emits router prune list on backbone only" {
    // Non-TFQ release checkpoints still refuse TF_DSV41_EXPERT_TOPP; TFQ MoE admits it.
    try testing.expect(cuda_format.exl3Knob(.{ .format = .release_fp8, .expert_topp = 0.9, .tfq6_moe = false }, false, false, false) != null);
    try testing.expect(cuda_format.exl3Knob(.{ .format = .release_fp8, .expert_topp = 0.9, .tfq6_moe = true }, false, false, false) == null);

    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const c: Config = .{ .format = .release_fp8, .tfq6_moe = true };
    var w: block.Widths = .{};
    for ([_]u32{ 0, 40 }) |L| {
        for ([_][]const u8{ "attn.wq_a", "attn.wkv", "attn.wq_b", "attn.wo_b", "moe.shared.0.w1", "moe.shared.0.w2", "moe.shared.0.w3" }) |nm| {
            try w.release.put(a, try std.fmt.allocPrint(a, "L{d}.{s}", .{ L, nm }), .fp8);
        }
        for (0..8) |i| try w.release.put(a, try std.fmt.allocPrint(a, "L{d}.attn.wo_a.{d}", .{ L, i }), .fp8);
    }

    // Default (expert_topp = null) keeps empty router prune list.
    const cs_def = try block.emit(a, &c, &w, .{ .format = .release_fp8, .tfq6_moe = true, .world = 1 }, &.{0}, 1, 0, false);
    var saw_route = false;
    for (cs_def) |call| if (std.mem.eql(u8, call.name, "tf_dsv41_router_gemv_v2.route")) {
        try testing.expectEqual(@as(usize, 0), call.args[20].arg.list.len);
        saw_route = true;
    };
    try testing.expect(saw_route);

    // Opt-in expert_topp emits 7-item prune list on backbone layer 0 and empty list on non-backbone layer 40.
    const cs_bb = try block.emit(a, &c, &w, .{ .format = .release_fp8, .tfq6_moe = true, .world = 1, .expert_topp = 0.85 }, &.{0}, 1, 0, false);
    saw_route = false;
    for (cs_bb) |call| if (std.mem.eql(u8, call.name, "tf_dsv41_router_gemv_v2.route")) {
        try testing.expectEqual(@as(usize, 7), call.args[20].arg.list.len);
        try testing.expectApproxEqAbs(@as(f64, 0.85), call.args[20].arg.list[1].f, 1e-6);
        saw_route = true;
    };
    try testing.expect(saw_route);

    const cs_nb = try block.emit(a, &c, &w, .{ .format = .release_fp8, .tfq6_moe = true, .world = 1, .expert_topp = 0.85 }, &.{40}, 1, 0, false);
    saw_route = false;
    for (cs_nb) |call| if (std.mem.eql(u8, call.name, "tf_dsv41_router_gemv_v2.route")) {
        try testing.expectEqual(@as(usize, 0), call.args[20].arg.list.len);
        saw_route = true;
    };
    try testing.expect(saw_route);
}
