//! Fault-injection host tests proving single-owner pipeline error cleanup across compile and model_init.
const std = @import("std");
const owner = @import("pipeline_owner.zig");
const kgdn_chunk = @import("kernels_gdn_chunk.zig");

const FakePipe = struct {
    id: u32,
};

const FakeCtx = struct {
    next_id: u32 = 1,
    created: u32 = 0,
    destroyed: u32 = 0,
    double_destroyed: u32 = 0,
    unknown_destroyed: u32 = 0,
    live: [32]bool = @splat(false),
    fail_on_call: ?u32 = null,
    last_recurrence_words: usize = 0,

    pub fn createPipeline(self: *FakeCtx, spv: []const u32, name: []const u8, _: bool) !FakePipe {
        const call = self.created;
        if (self.fail_on_call) |target| {
            if (call == target) return error.PipelineCreateFailed;
        }
        if (std.mem.eql(u8, name, "gdn_recurrence")) self.last_recurrence_words = spv.len;
        const id = self.next_id;
        self.next_id += 1;
        self.created += 1;
        self.live[id] = true;
        return .{ .id = id };
    }

    pub fn destroyPipeline(self: *FakeCtx, p: FakePipe) void {
        if (p.id == 0 or p.id >= self.live.len) {
            self.unknown_destroyed += 1;
            return;
        }
        if (!self.live[p.id]) {
            self.double_destroyed += 1;
            return;
        }
        self.live[p.id] = false;
        self.destroyed += 1;
    }

    fn liveCount(self: *const FakeCtx) u32 {
        var n: u32 = 0;
        for (self.live) |alive| {
            if (alive) n += 1;
        }
        return n;
    }
};

const FakePipelines = struct {
    ctx: *FakeCtx,
    embed: FakePipe,
    mlp_act: FakePipe,
    argmax_f32: FakePipe,
    gdn_conv1d_silu: ?FakePipe = null,
    gdn_recurrence: ?FakePipe = null,
    gdn_norm_gate: ?FakePipe = null,
    copy_f32: ?FakePipe = null,

    pub fn deinit(self: *FakePipelines) void {
        self.ctx.destroyPipeline(self.embed);
        self.ctx.destroyPipeline(self.mlp_act);
        self.ctx.destroyPipeline(self.argmax_f32);
        if (self.gdn_conv1d_silu) |x| self.ctx.destroyPipeline(x);
        if (self.gdn_recurrence) |x| self.ctx.destroyPipeline(x);
        if (self.gdn_norm_gate) |x| self.ctx.destroyPipeline(x);
        if (self.copy_f32) |x| self.ctx.destroyPipeline(x);
    }
};

const FakeModel = struct {
    p: FakePipelines,
    scratch_freed: bool = false,

    fn freeScratch(self: *FakeModel) void {
        self.scratch_freed = true;
    }

    fn deinit(self: *FakeModel) void {
        self.freeScratch();
        self.p.deinit();
    }
};

fn compileCoreAndGdn(a: std.mem.Allocator, ctx: *FakeCtx, env_val: ?[]const u8) !FakePipelines {
    var embed_slot = owner.Slot(FakeCtx, FakePipe).init(ctx, try ctx.createPipeline(&.{1}, "embed_lookup", false));
    errdefer embed_slot.deinitIfOwned();

    var mlp_slot = owner.Slot(FakeCtx, FakePipe).init(ctx, try ctx.createPipeline(&.{2}, "swiglu", false));
    errdefer mlp_slot.deinitIfOwned();

    var argmax_slot = owner.Slot(FakeCtx, FakePipe).init(ctx, try ctx.createPipeline(&.{3}, "argmax_f32", false));
    errdefer argmax_slot.deinitIfOwned();

    var p = FakePipelines{
        .ctx = ctx,
        .embed = embed_slot.move(),
        .mlp_act = mlp_slot.move(),
        .argmax_f32 = argmax_slot.move(),
    };
    errdefer p.deinit();

    try owner.compileGdn(a, ctx, &p, env_val);
    return p;
}

const InitFault = enum {
    none,
    pre_transfer,
    post_transfer_before_extra,
    post_transfer_after_extra,
};

fn initModelWithFault(a: std.mem.Allocator, ctx: *FakeCtx, env_val: ?[]const u8, fault: InitFault) !FakeModel {
    var p_owner = owner.Transfer(FakePipelines).init(try compileCoreAndGdn(a, ctx, env_val));
    errdefer p_owner.deinitIfOwned();

    if (fault == .pre_transfer) return error.PreTransferFailed;

    var m = FakeModel{ .p = p_owner.move() };
    errdefer {
        m.freeScratch();
        m.p.deinit();
    }

    if (fault == .post_transfer_before_extra) return error.ScratchAllocFailed;

    // Simulates post-transfer pipeline creation on m.p (such as Model.enableTaps creating copy_f32).
    m.p.copy_f32 = try ctx.createPipeline(&.{9}, "copy_f32", false);

    if (fault == .post_transfer_after_extra) return error.HostLogitsAllocFailed;
    return m;
}

test "pipeline_owner: core and GDN compile failures destroy every prior handle exactly once" {
    const a = std.testing.allocator;
    const envs = [_]?[]const u8{ null, "0", "1" };
    for (envs) |env_val| {
        // Calls 0..5 are embed, mlp, argmax, gdn_conv1d_silu, gdn_recurrence, gdn_norm_gate.
        for (0..6) |fail_idx| {
            var ctx = FakeCtx{ .fail_on_call = @intCast(fail_idx) };
            try std.testing.expectError(error.PipelineCreateFailed, compileCoreAndGdn(a, &ctx, env_val));
            try std.testing.expectEqual(@as(u32, @intCast(fail_idx)), ctx.created);
            try std.testing.expectEqual(ctx.created, ctx.destroyed);
            try std.testing.expectEqual(@as(u32, 0), ctx.liveCount());
            try std.testing.expectEqual(@as(u32, 0), ctx.double_destroyed);
            try std.testing.expectEqual(@as(u32, 0), ctx.unknown_destroyed);
        }

        // Success path selects chunked vs default recurrence SPIR-V and cleans up once on deinit.
        var ok_ctx = FakeCtx{};
        var p = try compileCoreAndGdn(a, &ok_ctx, env_val);
        try std.testing.expectEqual(@as(u32, 6), ok_ctx.created);
        try std.testing.expectEqual(@as(u32, 6), ok_ctx.liveCount());
        const expected_spv = if (kgdn_chunk.requested(env_val))
            try kgdn_chunk.buildGdnRecurrenceChunked(a)
        else
            try @import("kernels_ops.zig").buildGdnRecurrence(a);
        defer a.free(expected_spv);
        try std.testing.expectEqual(expected_spv.len, ok_ctx.last_recurrence_words);
        p.deinit();
        try std.testing.expectEqual(@as(u32, 0), ok_ctx.liveCount());
        try std.testing.expectEqual(@as(u32, 6), ok_ctx.destroyed);
        try std.testing.expectEqual(@as(u32, 0), ok_ctx.double_destroyed);
    }
}

test "pipeline_owner: GDN SPIR-V emission OOM releases prior pipelines without leaks or double destroy" {
    const a = std.testing.allocator;
    for ([_]?[]const u8{ null, "1" }) |env_val| {
        var ctx = FakeCtx{};
        var failing = std.testing.FailingAllocator.init(a, .{ .fail_index = 2 });
        try std.testing.expectError(error.OutOfMemory, compileCoreAndGdn(failing.allocator(), &ctx, env_val));
        try std.testing.expect(ctx.created >= 3);
        try std.testing.expectEqual(ctx.created, ctx.destroyed);
        try std.testing.expectEqual(@as(u32, 0), ctx.liveCount());
        try std.testing.expectEqual(@as(u32, 0), ctx.double_destroyed);
    }
}

test "pipeline_owner: model_init Transfer owns post-transfer pipelines and never double-destroys" {
    const a = std.testing.allocator;

    var ctx_pre = FakeCtx{};
    try std.testing.expectError(error.PreTransferFailed, initModelWithFault(a, &ctx_pre, "1", .pre_transfer));
    try std.testing.expectEqual(@as(u32, 6), ctx_pre.created);
    try std.testing.expectEqual(@as(u32, 6), ctx_pre.destroyed);
    try std.testing.expectEqual(@as(u32, 0), ctx_pre.liveCount());
    try std.testing.expectEqual(@as(u32, 0), ctx_pre.double_destroyed);

    var ctx_mid = FakeCtx{};
    try std.testing.expectError(error.ScratchAllocFailed, initModelWithFault(a, &ctx_mid, "1", .post_transfer_before_extra));
    try std.testing.expectEqual(@as(u32, 6), ctx_mid.created);
    try std.testing.expectEqual(@as(u32, 6), ctx_mid.destroyed);
    try std.testing.expectEqual(@as(u32, 0), ctx_mid.liveCount());
    try std.testing.expectEqual(@as(u32, 0), ctx_mid.double_destroyed);

    var ctx_post = FakeCtx{};
    try std.testing.expectError(error.HostLogitsAllocFailed, initModelWithFault(a, &ctx_post, "1", .post_transfer_after_extra));
    try std.testing.expectEqual(@as(u32, 7), ctx_post.created);
    try std.testing.expectEqual(@as(u32, 7), ctx_post.destroyed);
    try std.testing.expectEqual(@as(u32, 0), ctx_post.liveCount());
    try std.testing.expectEqual(@as(u32, 0), ctx_post.double_destroyed);

    var ctx_ok = FakeCtx{};
    var m = try initModelWithFault(a, &ctx_ok, "1", .none);
    try std.testing.expectEqual(@as(u32, 7), ctx_ok.liveCount());
    m.deinit();
    try std.testing.expect(m.scratch_freed);
    try std.testing.expectEqual(@as(u32, 0), ctx_ok.liveCount());
    try std.testing.expectEqual(@as(u32, 7), ctx_ok.destroyed);
    try std.testing.expectEqual(@as(u32, 0), ctx_ok.double_destroyed);
}

test "pipeline_owner: negative control catches stale-copy leak when post-transfer m.p is mutated" {
    const a = std.testing.allocator;
    var ctx = FakeCtx{};
    // Stale copy `p` cleaned up instead of `m.p`: leaks any pipeline added to `m.p` after construction.
    const leaky = struct {
        fn run(alloc: std.mem.Allocator, c: *FakeCtx) !FakeModel {
            var p = try compileCoreAndGdn(alloc, c, "1");
            errdefer p.deinit();
            var m = FakeModel{ .p = p };
            errdefer m.freeScratch();
            m.p.copy_f32 = try c.createPipeline(&.{9}, "copy_f32", false);
            return error.HostLogitsAllocFailed;
        }
    }.run;
    try std.testing.expectError(error.HostLogitsAllocFailed, leaky(a, &ctx));
    try std.testing.expectEqual(@as(u32, 7), ctx.created);
    try std.testing.expectEqual(@as(u32, 6), ctx.destroyed);
    try std.testing.expectEqual(@as(u32, 1), ctx.liveCount());
}
