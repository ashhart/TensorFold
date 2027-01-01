//! Host P0 reliability tests for model_staging vis_buf ownership, Metal4 drain gating, and drafter dispatchQk bounds.
const std = @import("std");
const staging = @import("model_staging.zig");
const drafter_runtime = @import("drafter_runtime.zig");
const t = std.testing;

const metal4_src = @embedFile("metal4.zig");
const runtime_src = @embedFile("drafter_runtime.zig");

const FakeBuf = struct {
    id: usize,
    storage: []u8,

    pub fn slice(self: FakeBuf, comptime T: type, n: usize) []T {
        return @alignCast(std.mem.bytesAsSlice(T, self.storage[0 .. n * @sizeOf(T)]));
    }

    pub fn view(self: FakeBuf, off: usize) usize {
        return self.id + off;
    }
};

const FakeCtx = struct {
    a: std.mem.Allocator,
    can_reset: bool = true,
    pending_work: bool = false,
    alloc_calls: usize = 0,
    free_calls: usize = 0,
    live: [8]bool = @splat(false),

    pub fn canReset(self: *const FakeCtx) bool {
        return self.can_reset;
    }

    pub fn hasPendingWork(self: *const FakeCtx) bool {
        return self.pending_work;
    }

    pub fn allocBuffer(self: *FakeCtx, byte_len: usize) !FakeBuf {
        const storage = try self.a.alloc(u8, @max(byte_len, 16));
        const id = self.alloc_calls;
        self.alloc_calls += 1;
        self.live[id] = true;
        return .{ .id = id, .storage = storage };
    }

    pub fn commitResidency(_: *FakeCtx) void {}

    pub fn freeBuffer(self: *FakeCtx, buf: FakeBuf) void {
        if (self.live[buf.id]) {
            self.live[buf.id] = false;
            self.free_calls += 1;
            self.a.free(buf.storage);
        }
    }
};

const FakeRows = struct {
    bytes: [64]u8 align(16) = @splat(0xa5),
    writes: usize = 0,

    pub fn slice(self: *FakeRows, comptime T: type, n: usize) []T {
        if (n > 0) self.writes += 1;
        return @alignCast(std.mem.bytesAsSlice(T, self.bytes[0 .. n * @sizeOf(T)]));
    }
};

const FakeModel = struct {
    const Cfg = struct { hidden_size: usize = 2 };

    a: std.mem.Allocator,
    ctx: *FakeCtx,
    c: Cfg = .{},
    pos: u32 = 0,
    reset_owed: bool = false,
    max_rows: u32 = 2,
    max_context: u32 = 64,
    tokens_buf: FakeRows = .{},
    positions_buf: FakeRows = .{},
    kv_slots_buf: FakeRows = .{},
    seq_lens_buf: FakeRows = .{},
    conv_windows_buf: FakeRows = .{},
    scan_steps_buf: FakeRows = .{},
    splice_idx_buf: FakeRows = .{},
    splice_embs_ref: ?usize = null,
    retained_splice_buf: ?FakeBuf = null,
    chunks_run: usize = 0,
    poison_after_first_chunk: bool = false,

    pub fn prefillChunkSize(self: *const FakeModel) u32 {
        return self.max_rows;
    }

    pub fn prefill(_: *FakeModel, _: []const u32, _: u32) !u32 {
        return 0;
    }

    pub fn forwardCommitChain(self: *FakeModel, tokens: []const u32, _: bool, _: bool) !u32 {
        const rows = try staging.stageChain(self, tokens);
        self.chunks_run += 1;
        self.pos += rows;
        if (self.poison_after_first_chunk and self.chunks_run == 1) {
            self.ctx.can_reset = false;
            self.ctx.pending_work = true;
        }
        return 55;
    }
};

test "staging safety: prefillWithEmbeddings refuses unreleased retained splice and zero cap before GPU alloc" {
    const a = t.allocator;
    const toks = [_]u32{ 1, 999, 2 };
    const vis = [_]u16{ 0x3C00, 0x4000 };

    // Case 1: if an older retained_splice_buf cannot be released, refuse before overwriting/leaking it.
    var ctx1: FakeCtx = .{ .a = a, .can_reset = true, .pending_work = true };
    const prev = try ctx1.allocBuffer(16);
    var m1: FakeModel = .{ .a = a, .ctx = &ctx1, .retained_splice_buf = prev };
    defer ctx1.freeBuffer(prev);
    try t.expectError(error.ModelBusy, staging.prefillWithEmbeddings(&m1, &toks, &vis, 999, 2));
    try t.expectEqual(@as(usize, 1), ctx1.alloc_calls);
    try t.expectEqual(@as(usize, 0), ctx1.free_calls);
    try t.expectEqual(prev.id, m1.retained_splice_buf.?.id);

    // Case 2: zero max_rows refuses BatchTooLarge before allocating vis_buf.
    var ctx2: FakeCtx = .{ .a = a };
    var m2: FakeModel = .{ .a = a, .ctx = &ctx2, .max_rows = 0 };
    try t.expectError(error.BatchTooLarge, staging.prefillWithEmbeddings(&m2, &toks, &vis, 999, 4));
    try t.expectEqual(@as(usize, 0), ctx2.alloc_calls);
}

test "staging safety: multi-chunk prefillWithEmbeddings re-admits before writing splice_idx_buf on chunk 2" {
    const a = t.allocator;
    const toks = [_]u32{ 1, 999, 2, 3 };
    const vis = [_]u16{ 0x3C00, 0x4000 };
    var ctx: FakeCtx = .{ .a = a };
    var m: FakeModel = .{ .a = a, .ctx = &ctx, .max_rows = 2, .poison_after_first_chunk = true };
    defer {
        ctx.pending_work = false;
        if (m.retained_splice_buf) |b| ctx.freeBuffer(b);
    }

    try t.expectError(error.ModelBusy, staging.prefillWithEmbeddings(&m, &toks, &vis, 999, 2));
    try t.expectEqual(@as(usize, 1), m.chunks_run);
    try t.expectEqual(@as(usize, 1), m.splice_idx_buf.writes);
    try t.expect(m.retained_splice_buf != null);
    try t.expectEqual(@as(usize, 0), ctx.free_calls);
}

test "metal4 lifecycle contract: drain and reset gates check has_metal4 instead of transient api mode" {
    const fn_can = std.mem.indexOf(u8, metal4_src, "pub fn canReset(self: *const Context) bool {") orelse return error.MissingFn;
    const fn_deinit = std.mem.indexOfPos(u8, metal4_src, fn_can, "pub fn deinit(") orelse return error.MissingEnd;
    const body = metal4_src[fn_can..fn_deinit];
    try t.expect(std.mem.indexOf(u8, body, "self.isMetal4()") == null);
    try t.expect(std.mem.indexOf(u8, body, "self.has_metal4") != null);

    const fn_drain = std.mem.indexOf(u8, metal4_src, "pub fn ensureDrained(") orelse return error.MissingFn;
    const drain_body = metal4_src[fn_drain..fn_can];
    try t.expect(std.mem.indexOf(u8, drain_body, "self.isMetal4()") == null);
    try t.expect(std.mem.indexOf(u8, drain_body, "self.has_metal4") != null);
}

test "metal4 compile contract: safe IEEE math mode with macOS 14 fastMathEnabled=false fallback" {
    const fn_start = std.mem.indexOf(u8, metal4_src, "pub fn compileSourceVersion(") orelse return error.MissingFn;
    const fn_end = std.mem.indexOfPos(u8, metal4_src, fn_start, "pub fn makePipeline(") orelse return error.MissingEnd;
    const body = metal4_src[fn_start..fn_end];
    try t.expect(std.mem.indexOf(u8, body, "objc.send(void, opts, \"setMathMode:\", .{@as(isize, 0)});") != null);
    try t.expect(std.mem.indexOf(u8, body, "objc.send(void, opts, \"setFastMathEnabled:\", .{false});") != null);
}

test "drafter_runtime contract: dispatchQk uses planQkDispatch with qk_64 support and sums_stride clamp" {
    const fn_disp = std.mem.indexOf(u8, runtime_src, "pub fn dispatchQk(") orelse return error.MissingFn;
    const body = runtime_src[fn_disp..];
    try t.expect(std.mem.indexOf(u8, body, "planQkDispatch(") != null);
    try t.expect(std.mem.indexOf(u8, body, "self.target.p.qk_64") != null);

    try t.expectEqual(@as(?drafter_runtime.QkDispatchPlan, null), drafter_runtime.planQkDispatch(0, 16, 64, true));
    try t.expectEqual(@as(?drafter_runtime.QkDispatchPlan, null), drafter_runtime.planQkDispatch(16, 0, 64, true));
    try t.expectEqual(@as(?drafter_runtime.QkDispatchPlan, null), drafter_runtime.planQkDispatch(16, 16, 0, true));

    const p16 = drafter_runtime.planQkDispatch(16, 8, 64, true).?;
    try t.expectEqual(drafter_runtime.QkKernel.qk_16, p16.kernel);
    try t.expectEqual(@as(u32, 1), p16.m_tiles);

    const p32 = drafter_runtime.planQkDispatch(32, 8, 64, true).?;
    try t.expectEqual(drafter_runtime.QkKernel.qk_32, p32.kernel);
    try t.expectEqual(@as(u32, 1), p32.m_tiles);

    const p48 = drafter_runtime.planQkDispatch(48, 8, 64, true).?;
    try t.expectEqual(drafter_runtime.QkKernel.qk_48, p48.kernel);
    try t.expectEqual(@as(u32, 1), p48.m_tiles);

    // Rows 49..64 select a single 64-row tile when qk_64 is present, or 2x32-row tiles otherwise.
    for ([_]u32{ 49, 50, 63, 64 }) |rows| {
        const p64 = drafter_runtime.planQkDispatch(rows, 8, 64, true).?;
        try t.expectEqual(drafter_runtime.QkKernel.qk_64, p64.kernel);
        try t.expectEqual(@as(u32, 64), p64.tile_rows);
        try t.expectEqual(@as(u32, 1), p64.m_tiles);
        try t.expectEqual(rows, p64.active_rows);

        const pfb = drafter_runtime.planQkDispatch(rows, 8, 64, false).?;
        try t.expectEqual(drafter_runtime.QkKernel.qk_32, pfb.kernel);
        try t.expectEqual(@as(u32, 32), pfb.tile_rows);
        try t.expectEqual(@as(u32, 2), pfb.m_tiles);
        try t.expectEqual(rows, pfb.active_rows);
    }

    // Oversized row requests clamp to sums_stride (64), while wider max_rows tiles cleanly by 32.
    const pclamped = drafter_runtime.planQkDispatch(96, 8, 64, true).?;
    try t.expectEqual(@as(u32, 64), pclamped.active_rows);
    try t.expectEqual(drafter_runtime.QkKernel.qk_64, pclamped.kernel);
    try t.expectEqual(@as(u32, 1), pclamped.m_tiles);

    var r: u32 = 1;
    while (r <= 128) : (r += 1) {
        const p = drafter_runtime.planQkDispatch(r, 8, 128, true).?;
        try t.expectEqual(r, p.active_rows);
        try t.expect(p.m_tiles * p.tile_rows >= p.active_rows);
        try t.expect((p.m_tiles - 1) * p.tile_rows < p.active_rows);
    }
}

test {
    _ = @import("model_io.zig");
}
