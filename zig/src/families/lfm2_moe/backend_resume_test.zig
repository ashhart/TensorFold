//! Nonempty target-only snapshot resume through Metal stepped prefill for copy-only streams under prepared taps.
const std = @import("std");
const mtl = @import("metal");
const lanes = @import("lanes");
const c = @import("config.zig");
const st = @import("state.zig");
const kernels = @import("kernels.zig");
const wts = @import("weights.zig");
const ckpt = @import("../../core/checkpoint_metal.zig");
const Model = @import("model.zig").Model;
const snapshot = @import("snapshot.zig");
const backend = @import("backend.zig");
const Metal = backend.Metal;
const t = std.testing;

const shared = mtl.ResourceOptions.shared;

fn makeTensor(buf: mtl.Buffer, bytes: usize, dtype: ckpt.DType, rank: usize, shape: [4]usize) wts.Tensor {
    var s: @FieldType(wts.Tensor, "shape") = @splat(1);
    @memcpy(s[0..4], &shape);
    return .{ .buffer = buf, .offset = 0, .bytes = bytes, .dtype = dtype, .rank = rank, .shape = s };
}

fn makeLin(w_buf: mtl.Buffer, s_buf: mtl.Buffer, b_buf: mtl.Buffer, n: usize, k: usize) !wts.Linear {
    const out: wts.Linear = .{ .w = w_buf, .scales = s_buf, .biases = b_buf, .n = n, .k = k, .group = c.group, .bits = 4 };
    try out.validate();
    return out;
}

const Rig = struct {
    gpa: std.mem.Allocator,
    w_buf: mtl.Buffer,
    s_buf: mtl.Buffer,
    b_buf: mtl.Buffer,
    norm_buf: mtl.Buffer,
    conv_buf: mtl.Buffer,
    router_buf: mtl.Buffer,
    rbias_buf: mtl.Buffer,
    model: *Model,
    metal: *Metal,

    fn init(gpa: std.mem.Allocator) !Rig {
        const device = mtl.Device.init() catch return error.SkipZigTest;
        errdefer device.deinit();
        const queue = try device.queue();
        errdefer queue.deinit();
        const w_buf = try device.buffer(c.vocab * c.hidden / 2, shared);
        errdefer w_buf.deinit();
        const s_buf = try device.buffer(c.vocab * (c.hidden / c.group) * 2, shared);
        errdefer s_buf.deinit();
        const b_buf = try device.buffer(c.vocab * (c.hidden / c.group) * 2, shared);
        errdefer b_buf.deinit();
        const norm_buf = try device.buffer(c.hidden * 2, shared);
        errdefer norm_buf.deinit();
        const conv_buf = try device.buffer(c.hidden * c.conv_taps * 2, shared);
        errdefer conv_buf.deinit();
        const router_buf = try device.buffer(c.experts * c.hidden * 4, shared);
        errdefer router_buf.deinit();
        const rbias_buf = try device.buffer(c.experts * 4, shared);
        errdefer rbias_buf.deinit();

        const w_u8 = w_buf.slice(u8, c.vocab * c.hidden / 2);
        @memset(w_u8, 0x88);
        for (0..64) |row| {
            for (0..c.hidden / 2) |col| {
                const lo: u8 = @intCast(7 + ((row + col) % 3));
                const hi: u8 = @intCast(7 + ((row * 3 + col) % 3));
                w_u8[row * (c.hidden / 2) + col] = (hi << 4) | lo;
            }
        }
        const groups_per_row = c.hidden / c.group;
        const s_u16 = s_buf.slice(u16, c.vocab * groups_per_row);
        @memset(s_u16, 0x3b80);
        for (0..64) |row| {
            const val: u16 = 0x3b80 + @as(u16, @intCast(row % 8));
            @memset(s_u16[row * groups_per_row ..][0..groups_per_row], val);
        }
        @memset(b_buf.slice(u16, c.vocab * groups_per_row), 0xbd00);
        @memset(norm_buf.slice(u16, c.hidden), 0x3f80);
        @memset(conv_buf.slice(u16, c.hidden * c.conv_taps), 0x3e80);
        @memset(router_buf.slice(f32, c.experts * c.hidden), 0.001);
        for (rbias_buf.slice(f32, c.experts), 0..) |*v, i| v.* = @as(f32, @floatFromInt(i)) * 0.01;

        var attn: [c.layers]bool = @splat(false);
        attn[2] = true;
        attn[6] = true;
        const cfg: c.Config = .{ .context = 512, .theta = 1_000_000.0, .scale = 1.0, .bits = 4, .embed_bits = 4, .attention = attn };
        const norm_t = makeTensor(norm_buf, c.hidden * 2, .bf16, 1, .{ c.hidden, 1, 1, 1 });
        const qk_t = makeTensor(norm_buf, c.head_dim * 2, .bf16, 1, .{ c.head_dim, 1, 1, 1 });
        const conv_t = makeTensor(conv_buf, c.hidden * c.conv_taps * 2, .bf16, 3, .{ c.hidden, c.conv_taps, 1, 1 });
        const router_t = makeTensor(router_buf, c.experts * c.hidden * 4, .f32, 2, .{ c.experts, c.hidden, 1, 1 });
        const bias_t = makeTensor(rbias_buf, c.experts * 4, .f32, 1, .{ c.experts, 1, 1, 1 });

        var weights: wts.Weights = .{ .embedding = try makeLin(w_buf, s_buf, b_buf, c.vocab, c.hidden), .norm = norm_t, .blocks = undefined };
        for (&weights.blocks, 0..) |*blk, i| {
            blk.operator_norm = norm_t;
            blk.ffn_norm = norm_t;
            blk.mixer = if (attn[i]) .{ .attention = .{
                .q = try makeLin(w_buf, s_buf, b_buf, c.query_heads * c.head_dim, c.hidden),
                .k = try makeLin(w_buf, s_buf, b_buf, c.kv_heads * c.head_dim, c.hidden),
                .v = try makeLin(w_buf, s_buf, b_buf, c.kv_heads * c.head_dim, c.hidden),
                .out = try makeLin(w_buf, s_buf, b_buf, c.hidden, c.query_heads * c.head_dim),
                .q_norm = qk_t,
                .k_norm = qk_t,
            } } else .{ .conv = .{ .in = try makeLin(w_buf, s_buf, b_buf, 3 * c.hidden, c.hidden), .out = try makeLin(w_buf, s_buf, b_buf, c.hidden, c.hidden), .weight = conv_t } };
            blk.ffn = if (cfg.moe(i)) blk_moe: {
                const moe_up: wts.Linear = try makeLin(w_buf, s_buf, b_buf, c.moe_intermediate, c.hidden);
                const moe_down: wts.Linear = try makeLin(w_buf, s_buf, b_buf, c.hidden, c.moe_intermediate);
                break :blk_moe .{ .moe = .{ .router = router_t, .bias = bias_t, .gate = .{ .one = moe_up, .experts = c.experts, .repeat = c.topk }, .up = .{ .one = moe_up, .experts = c.experts, .repeat = c.topk }, .down = .{ .one = moe_down, .experts = c.experts, .repeat = 1 } } };
            } else .{ .dense = .{
                .gate = try makeLin(w_buf, s_buf, b_buf, c.intermediate, c.hidden),
                .up = try makeLin(w_buf, s_buf, b_buf, c.intermediate, c.hidden),
                .down = try makeLin(w_buf, s_buf, b_buf, c.hidden, c.intermediate),
            } };
        }

        const k = try kernels.load(device);
        const model = try gpa.create(Model);
        errdefer gpa.destroy(model);
        model.* = .{ .gpa = gpa, .device = device, .queue = queue, .config = cfg, .checkpoint = ckpt.Checkpoint.init(gpa), .weights = weights, .kernels = k };
        const metal = try gpa.create(Metal);
        errdefer gpa.destroy(metal);
        metal.* = .{ .gpa = gpa, .model = model, .options = .{ .capacity = 32, .chunk = 4 }, .scratch = try st.Scratch.init(gpa, device, &cfg.attention, st.batch_rows), .width = st.window_rows };
        return .{ .gpa = gpa, .w_buf = w_buf, .s_buf = s_buf, .b_buf = b_buf, .norm_buf = norm_buf, .conv_buf = conv_buf, .router_buf = router_buf, .rbias_buf = rbias_buf, .model = model, .metal = metal };
    }

    fn deinit(r: *Rig) void {
        r.metal.deinit();
        r.model.deinit();
        r.rbias_buf.deinit();
        r.router_buf.deinit();
        r.conv_buf.deinit();
        r.norm_buf.deinit();
        r.b_buf.deinit();
        r.s_buf.deinit();
        r.w_buf.deinit();
    }
};

test "lfm2_moe: copy-only stepped prefill reuses nonempty target-only snapshot and matches fresh continuation" {
    const gpa = t.allocator;
    var rig = try Rig.init(gpa);
    defer rig.deinit();
    const be = rig.metal.backend();
    try be.vtable.prepare_features.?(be.ptr, &.{ 1, 20, 39 });

    const ids = [_]u32{ 3, 7, 11, 17, 23, 29, 31, 37 };
    const marks = [_]u32{4};
    var saved_snap: ?*snapshot.Snap = null;
    defer if (saved_snap) |s| snapshot.drop(gpa, s);

    const Hook = struct {
        metal: *Metal,
        out: *?*snapshot.Snap,
        fn at(ptr: *anyopaque, stream: *lanes.Stream, row: u32) void {
            const self: *@This() = @ptrCast(@alignCast(ptr));
            const raw = backend.Snaps.save(self.metal, stream, row) catch @panic("snap save");
            self.out.* = @ptrCast(@alignCast(raw));
        }
    };
    var hk: Hook = .{ .metal = rig.metal, .out = &saved_snap };

    var fresh = try lanes.Stream.init(gpa, .{ .id = "fresh", .prompt = &ids, .max_new = 4, .drafts = true, .reuse = .{ .marks = &marks, .hook = .{ .ptr = &hk, .at = Hook.at } } });
    defer fresh.deinit(gpa);
    fresh.head_context = false;
    while (!try be.vtable.prefill_step.?(be.ptr, &fresh, 1)) {}
    const snap = saved_snap orelse return error.MissingSnapshot;
    try t.expectEqual(@as(u32, 4), snap.at);
    try t.expect(snap.bytes.len > 0);
    try t.expect(snap.draft == null);
    const fresh_first = try be.vtable.first(be.ptr, &fresh, ids.len);
    const fresh_logits = try gpa.dupe(u8, (try rig.metal.cacheOf(&fresh)).logits.contents()[0 .. c.vocab * 2]);
    defer gpa.free(fresh_logits);
    const fresh_next = try be.vtable.read(be.ptr, try be.vtable.queue(be.ptr, &fresh, .{ .handle = fresh_first }, ids.len + 1));
    be.vtable.release(be.ptr, &fresh);

    var resumed = try lanes.Stream.init(gpa, .{ .id = "resumed", .prompt = &ids, .max_new = 4, .drafts = true, .reuse = .{ .saved = snap } });
    defer resumed.deinit(gpa);
    resumed.head_context = false;
    const gen_before = rig.metal.gen;
    var steps_run: usize = 0;
    while (!try be.vtable.prefill_step.?(be.ptr, &resumed, 1)) steps_run += 1;
    steps_run += 1;
    try t.expectEqual(@as(u32, 4), resumed.cached);
    try t.expect(!resumed.reuse_failed);
    try t.expectEqual(@as(usize, 1), steps_run);
    try t.expectEqual(@as(u64, 1), rig.metal.gen - gen_before);
    const resumed_first = try be.vtable.first(be.ptr, &resumed, ids.len);
    try t.expectEqual(fresh_first, resumed_first);
    try t.expectEqualSlices(u8, fresh_logits, (try rig.metal.cacheOf(&resumed)).logits.contents()[0 .. c.vocab * 2]);
    const resumed_next = try be.vtable.read(be.ptr, try be.vtable.queue(be.ptr, &resumed, .{ .handle = resumed_first }, ids.len + 1));
    try t.expectEqual(fresh_next, resumed_next);
    be.vtable.release(be.ptr, &resumed);

    var headed = try lanes.Stream.init(gpa, .{ .id = "headed", .prompt = &ids, .max_new = 4, .drafts = true, .reuse = .{ .saved = snap } });
    defer headed.deinit(gpa);
    headed.head_context = true;
    try t.expect(!try be.vtable.prefill_step.?(be.ptr, &headed, 1));
    try t.expectEqual(@as(u32, 0), headed.cached);
    try t.expect(headed.reuse_failed);
    try t.expectEqual(@as(u32, 4), headed.fill_at.load(.monotonic));
    be.vtable.release(be.ptr, &headed);
}

test "lfm2_moe: copy-only stream resumes target-only snapshot under prepared drafter taps" {
    const gpa = std.testing.allocator;
    var backend_: Metal = .{ .gpa = gpa, .model = undefined, .options = .{ .capacity = 512 }, .scratch = undefined, .width = st.window_rows };
    backend_.scratch.taps = .{ .count = 1, .buf = undefined, .gpu_base = 0, .table_at = 0 };
    var copy_only = try lanes.Stream.init(gpa, .{ .id = "c", .prompt = &.{ 1, 2, 3, 4, 5, 6, 7, 8 }, .max_new = 4, .drafts = true });
    defer copy_only.deinit(gpa);
    copy_only.head_context = false;
    var headed = try lanes.Stream.init(gpa, .{ .id = "h", .prompt = &.{ 1, 2, 3, 4, 5, 6, 7, 8 }, .max_new = 4, .drafts = true });
    defer headed.deinit(gpa);
    headed.head_context = true;
    const target_only: snapshot.Snap = .{ .at = 4, .bytes = &.{}, .draft = null };
    const with_draft: snapshot.Snap = .{ .at = 4, .bytes = &.{}, .draft = &.{} };
    try std.testing.expect(!backend_.stepDrafts(&copy_only));
    try std.testing.expect(Metal.canResume(&target_only, 8, backend_.stepDrafts(&copy_only)));
    try std.testing.expect(backend_.stepDrafts(&headed));
    try std.testing.expect(!Metal.canResume(&target_only, 8, backend_.stepDrafts(&headed)));
    try std.testing.expect(Metal.canResume(&with_draft, 8, backend_.stepDrafts(&headed)));
}
