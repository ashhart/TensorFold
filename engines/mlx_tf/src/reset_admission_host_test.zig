//! Host regressions: a refused reset or unproven GPU completion blocks staging until drain, recovery and reset.
const std = @import("std");
const lifecycle = @import("metal4_lifecycle.zig");
const fake = @import("const_pages_host_test.zig");
const owner_life = @import("owner_lifecycle.zig");
const staging = @import("model_staging.zig");
const t = std.testing;

const Hooks = struct {
    allow_wait: bool = false,
    allocator_resets: usize = 0,

    pub fn waitForTick(self: *Hooks, _: u64, _: u64) bool {
        return self.allow_wait;
    }

    pub fn resetAllocator(self: *Hooks) void {
        self.allocator_resets += 1;
    }
};

const Ctx = struct {
    life: lifecycle.State(fake.FakeBuf) = .{},
    hooks: Hooks = .{},

    pub fn canReset(self: *const Ctx) bool {
        return self.life.canReset();
    }
};

const Shared = struct {
    ptr: [*]u8,
    len: usize,
};

const Rows = struct {
    bytes: [64]u8 align(16) = @splat(0xa5),

    pub fn slice(self: *Rows, comptime T: type, n: usize) []T {
        return @alignCast(std.mem.bytesAsSlice(T, self.bytes[0 .. n * @sizeOf(T)]));
    }

    fn untouched(self: *const Rows) bool {
        for (self.bytes) |b| if (b != 0xa5) return false;
        return true;
    }
};

const FakeModel = struct {
    const Arch = enum { qwen, nemotron_h };
    const Cfg = struct { arch: Arch = .nemotron_h, is_lfm: bool = true };

    ctx: *Ctx,
    c: Cfg = .{},
    state: [7][8]u8 = @splat(@splat(0x5a)),
    gdn_state_buf: Shared = undefined,
    gdn_hist_buf: Shared = undefined,
    gdn_hist_alt_buf: Shared = undefined,
    mamba_state_buf: Shared = undefined,
    mamba_hist_buf: Shared = undefined,
    mamba_hist_alt_buf: Shared = undefined,
    lfm_hist_buf: Shared = undefined,
    pos: u32 = 42,
    reset_owed: bool = false,
    max_rows: u32 = 4,
    max_context: u32 = 64,
    tokens_buf: Rows = .{},
    positions_buf: Rows = .{},
    kv_slots_buf: Rows = .{},
    seq_lens_buf: Rows = .{},
    conv_windows_buf: Rows = .{},
    scan_steps_buf: Rows = .{},

    fn bind(self: *FakeModel) void {
        const bufs = [_]*Shared{ &self.gdn_state_buf, &self.gdn_hist_buf, &self.gdn_hist_alt_buf, &self.mamba_state_buf, &self.mamba_hist_buf, &self.mamba_hist_alt_buf, &self.lfm_hist_buf };
        for (bufs, 0..) |b, i| b.* = .{ .ptr = &self.state[i], .len = self.state[i].len };
    }

    fn stateIs(self: *const FakeModel, v: u8) bool {
        for (self.state) |row| for (row) |b| if (b != v) return false;
        return true;
    }

    fn stagingUntouched(self: *const FakeModel) bool {
        const all = [_]*const Rows{ &self.tokens_buf, &self.positions_buf, &self.kv_slots_buf, &self.seq_lens_buf, &self.conv_windows_buf, &self.scan_steps_buf };
        for (all) |r| if (!r.untouched()) return false;
        return true;
    }
};

const prompt = [_]u32{ 11, 12, 13 };

fn expectNoStaging(m: *FakeModel, want: anyerror) !void {
    try t.expectError(want, staging.stageChain(m, &prompt));
    try t.expect(m.stagingUntouched());
    try t.expectEqual(@as(u32, 42), m.pos);
    try t.expect(m.stateIs(0x5a));
}

test "reset admission: a timed-out request's refused reset stops the next prefill before any staging write" {
    var ctx: Ctx = .{};
    var m: FakeModel = .{ .ctx = &ctx };
    m.bind();
    _ = ctx.life.recordCommit();
    try t.expectError(error.GpuTimeout, ctx.life.waitIdleWithin(&ctx.hooks, 50));

    try t.expectError(error.ResetRefused, owner_life.resetChecked(&m));
    try t.expect(m.reset_owed);
    try expectNoStaging(&m, error.ModelBusy);
    try t.expect(!owner_life.resetModel(&m));
    try expectNoStaging(&m, error.ModelBusy);
    try t.expectEqual(@as(usize, 0), ctx.hooks.allocator_resets);

    ctx.hooks.allow_wait = true;
    try t.expect(ctx.life.ensureDrained(&ctx.hooks, 50));
    try expectNoStaging(&m, error.ResetOwed);

    try owner_life.resetChecked(&m);
    try t.expect(!m.reset_owed);
    try t.expectEqual(@as(u32, 0), m.pos);
    try t.expect(m.stateIs(0));
    try t.expectEqual(@as(u32, 3), try staging.stageChain(&m, &prompt));
    try t.expectEqualSlices(u32, &prompt, m.tokens_buf.slice(u32, 3));
    try t.expectEqualSlices(u32, &.{ 0, 1, 2 }, m.positions_buf.slice(u32, 3));
    try t.expectEqualSlices(u32, &.{ 0, 1, 2 }, m.kv_slots_buf.slice(u32, 3));
    try t.expectEqualSlices(u32, &.{ 1, 2, 3 }, m.seq_lens_buf.slice(u32, 3));
    try t.expectEqualSlices(u32, &.{ 0, 1, 2 }, m.scan_steps_buf.slice(u32, 3));
    try t.expectEqual([4]u32{ 2, 3, 4, 5 }, m.conv_windows_buf.slice([4]u32, 3)[2]);
}

test "reset admission: a drained sticky stage error refuses reuse until recovery, then the owed reset" {
    var ctx: Ctx = .{};
    var m: FakeModel = .{ .ctx = &ctx };
    m.bind();
    ctx.life.stage_error = error.ConstantPagesExhausted;
    _ = ctx.life.recordCommit();
    ctx.hooks.allow_wait = true;
    try t.expectError(error.ConstantPagesExhausted, ctx.life.waitIdleWithin(&ctx.hooks, 50));
    try t.expect(!ctx.life.hasPendingWork());

    try t.expectError(error.ResetRefused, owner_life.resetChecked(&m));
    try expectNoStaging(&m, error.ModelBusy);
    ctx.life.prepareCommandBuffer(&ctx.hooks);
    try t.expectEqual(@as(usize, 0), ctx.hooks.allocator_resets);

    try ctx.life.recover(&ctx.hooks, 50);
    try t.expectEqual(@as(usize, 1), ctx.hooks.allocator_resets);
    try expectNoStaging(&m, error.ResetOwed);
    try owner_life.resetChecked(&m);
    try t.expectEqual(@as(u32, 3), try staging.stageChain(&m, &prompt));
}

test "reset admission: a successful reset and in-bounds chain stage exactly as before, and bounds refuse first" {
    var ctx: Ctx = .{};
    var m: FakeModel = .{ .ctx = &ctx, .pos = 5 };
    m.bind();
    try t.expectError(error.EmptyPrompt, staging.stageChain(&m, &.{}));
    try t.expectError(error.BatchTooLarge, staging.stageChain(&m, &.{ 1, 2, 3, 4, 5 }));
    m.pos = 62;
    try t.expectError(error.ContextLengthExceeded, staging.stageChain(&m, &prompt));
    try t.expect(m.stagingUntouched());
    m.pos = 5;
    try t.expectEqual(@as(u32, 3), try staging.stageChain(&m, &prompt));
    try t.expectEqualSlices(u32, &.{ 5, 6, 7 }, m.positions_buf.slice(u32, 3));
    try t.expectEqualSlices(u32, &.{ 6, 7, 8 }, m.seq_lens_buf.slice(u32, 3));
    try t.expectEqualSlices(u32, &.{ 0, 1, 2 }, m.scan_steps_buf.slice(u32, 3));
    try t.expectEqual(@as(u32, 5), m.pos);
}

test "reset admission: every request reset is checked and every Model staging entry admits first" {
    const server = @embedFile("server_completion.zig");
    try t.expect(std.mem.indexOf(u8, server, "self.model.?.reset();") == null);
    try t.expectEqual(@as(usize, 3), std.mem.count(u8, server, "try self.model.?.resetChecked();"));
    const io = @embedFile("model_io.zig");
    const stage_at = std.mem.indexOf(u8, io, "staging.stageChain(self, tokens)").?;
    try t.expect(stage_at < std.mem.indexOf(u8, io, "self.executeForward(rows").?);
    try t.expect(std.mem.indexOf(u8, io, "if (vis_embs.len == 0) return self.prefill(prompt, chunk_size);\n        try owner_life.admitStaging(self);") != null);
    const admit = "@import(\"owner_lifecycle.zig\").admitStaging(";
    try t.expectEqual(@as(usize, 2), std.mem.count(u8, @embedFile("model_verify.zig"), admit));
    try t.expectEqual(@as(usize, 2), std.mem.count(u8, @embedFile("batch.zig"), admit));
    try t.expectEqual(@as(usize, 1), std.mem.count(u8, @embedFile("batch_step.zig"), admit));
    try t.expectEqual(@as(usize, 1), std.mem.count(u8, @embedFile("dual_rewind_restore.zig"), admit));
    const cache = @embedFile("prefix_cache.zig");
    try t.expectEqual(@as(usize, 1), std.mem.count(u8, cache, admit));
    try t.expect(std.mem.indexOf(u8, cache, "m.reset();") == null);
}
