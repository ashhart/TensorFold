//! model: reset, prefill, prefillWithEmbeddings, step, stepWithLogits, forwardCommitChain in their own module.
const std = @import("std");
const owner_mod = @import("model.zig");
const Model = owner_mod.Model;
const nowMs = owner_mod.nowMs;
const executeForward = owner_mod.Model.executeForward;
const owner_life = @import("owner_lifecycle.zig");
const staging = @import("model_staging.zig");

/// Each staged token indexes the embedding table on the GPU, whose lookup kernels do not clamp it.
fn checkTokens(self: anytype, tokens: []const u32) error{TokenOutOfRange}!void {
    for (tokens) |tok| if (tok >= self.c.vocab_size) return error.TokenOutOfRange;
}

/// Chunked prefill refusing zero chunk capacity and checking `pos + prompt.len` without integer overflow.
pub fn prefillGeneric(self: anytype, prompt: []const u32, chunk_size: u32) !u32 {
    if (prompt.len == 0) return error.EmptyPrompt;
    try checkTokens(self, prompt);
    if (self.pos > self.max_context or prompt.len > self.max_context - self.pos) return error.ContextLengthExceeded;
    const req = if (chunk_size == 0) self.prefillChunkSize() else chunk_size;
    const cap = @min(req, self.max_rows);
    if (cap == 0) return error.BatchTooLarge;
    var offset: usize = 0;
    var next_tok: u32 = 0;
    while (offset < prompt.len) {
        const n: u32 = @intCast(@min(prompt.len - offset, cap));
        const is_last = (offset + n == prompt.len);
        next_tok = try self.forwardCommitChain(prompt[offset..][0..n], is_last, is_last);
        offset += n;
    }
    return next_tok;
}

/// Runs one committed chain, draining pending GPU work before reading `out_tok_buf` when `want_logits` is true.
pub fn forwardCommitChainGeneric(
    self: anytype,
    tokens: []const u32,
    want_logits: bool,
    need_full_logits: bool,
    t_start: f64,
) !u32 {
    try checkTokens(self, tokens);
    const rows = try staging.stageChain(self, tokens);

    try self.executeForward(rows, want_logits, true, false, need_full_logits, false, 0, t_start);
    if (want_logits and self.ctx.hasPendingWork()) try self.ctx.waitIdle();
    self.pos += rows;
    return if (want_logits) self.out_tok_buf.slice(u32, 1)[0] else 0;
}

pub const Methods = struct {
    /// Resets when the context is idle; a refusal is latched, so staging fails closed until a reset succeeds.
    pub fn reset(self: *Model) void {
        _ = owner_life.resetModel(self);
    }

    pub fn resetChecked(self: *Model) error{ResetRefused}!void {
        return owner_life.resetChecked(self);
    }

    pub fn prefill(self: *Model, prompt: []const u32, chunk_size: u32) !u32 {
        return prefillGeneric(self, prompt, chunk_size);
    }

    pub fn prefillWithEmbeddings(
        self: *Model,
        prompt: []const u32,
        vis_embs: []const u16,
        image_token_id: u32,
        chunk_size: u32,
    ) !u32 {
        return staging.prefillWithEmbeddings(self, prompt, vis_embs, image_token_id, chunk_size);
    }

    pub fn step(self: *Model, token: u32) !u32 {
        const one = [1]u32{token};
        return self.forwardCommitChain(&one, true, false);
    }

    pub fn stepWithLogits(self: *Model, token: u32) !u32 {
        const one = [1]u32{token};
        return self.forwardCommitChain(&one, true, true);
    }

    pub fn forwardCommitChain(self: *Model, tokens: []const u32, want_logits: bool, need_full_logits: bool) !u32 {
        return forwardCommitChainGeneric(self, tokens, want_logits, need_full_logits, nowMs());
    }
};

const HostBuf = struct {
    storage: [64]u32 = @splat(0),

    pub fn slice(self: *HostBuf, comptime T: type, n: usize) []T {
        const bytes = std.mem.sliceAsBytes(&self.storage);
        return @alignCast(std.mem.bytesAsSlice(T, bytes[0 .. n * @sizeOf(T)]));
    }
};

const HostCtx = struct {
    pending: bool = false,
    fail_wait: bool = false,
    wait_calls: usize = 0,
    out_buf: *HostBuf,
    gpu_result: u32 = 42,

    pub fn canReset(self: *const HostCtx) bool {
        return !self.pending;
    }

    pub fn hasPendingWork(self: *const HostCtx) bool {
        return self.pending;
    }

    pub fn waitIdle(self: *HostCtx) !void {
        self.wait_calls += 1;
        if (self.fail_wait) return error.GpuTimeout;
        self.out_buf.storage[0] = self.gpu_result;
        self.pending = false;
    }
};

const HostModel = struct {
    pos: u32 = 0,
    max_rows: u32 = 8,
    max_context: usize = 64,
    reset_owed: bool = false,
    ctx: *HostCtx,
    tokens_buf: HostBuf = .{},
    positions_buf: HostBuf = .{},
    kv_slots_buf: HostBuf = .{},
    seq_lens_buf: HostBuf = .{},
    conv_windows_buf: HostBuf = .{},
    scan_steps_buf: HostBuf = .{},
    out_tok_buf: HostBuf = .{},
    leave_pending: bool = false,
    c: struct { vocab_size: usize = 64 } = .{},

    fn prefillChunkSize(self: *const HostModel) u32 {
        return self.max_rows;
    }

    fn executeForward(
        self: *HostModel,
        _: u32,
        want_logits: bool,
        _: bool,
        _: bool,
        _: bool,
        _: bool,
        _: u32,
        _: f64,
    ) !void {
        if (self.leave_pending) {
            self.out_tok_buf.storage[0] = 0xDEAD;
            self.ctx.pending = true;
            return;
        }
        if (want_logits) self.out_tok_buf.storage[0] = self.ctx.gpu_result;
    }

    fn forwardCommitChain(self: *HostModel, tokens: []const u32, want_logits: bool, need_full_logits: bool) !u32 {
        return forwardCommitChainGeneric(self, tokens, want_logits, need_full_logits, 0.0);
    }
};

test "model_io: forwardCommitChainGeneric drains pending GPU work before reading out_tok_buf" {
    var out_sink: HostBuf = .{};
    var ctx: HostCtx = .{ .out_buf = &out_sink, .gpu_result = 77 };
    var m: HostModel = .{ .ctx = &ctx, .leave_pending = true };
    ctx.out_buf = &m.out_tok_buf;

    const tok = try forwardCommitChainGeneric(&m, &.{ 5, 6 }, true, false, 0.0);
    try std.testing.expectEqual(@as(u32, 77), tok);
    try std.testing.expectEqual(@as(usize, 1), ctx.wait_calls);
    try std.testing.expectEqual(@as(u32, 2), m.pos);
    try std.testing.expect(!ctx.pending);

    ctx.fail_wait = true;
    try std.testing.expectError(error.GpuTimeout, forwardCommitChainGeneric(&m, &.{7}, true, false, 0.0));
    try std.testing.expectEqual(@as(u32, 2), m.pos);

    ctx.pending = false;
    ctx.fail_wait = false;
    const no_logits = try forwardCommitChainGeneric(&m, &.{8}, false, false, 0.0);
    try std.testing.expectEqual(@as(u32, 0), no_logits);
    try std.testing.expectEqual(@as(u32, 3), m.pos);
}

test "model_io: prefillGeneric refuses zero chunk capacity and context overflow without looping" {
    var out_sink: HostBuf = .{};
    var ctx: HostCtx = .{ .out_buf = &out_sink, .gpu_result = 99 };
    var m: HostModel = .{ .ctx = &ctx, .max_rows = 0 };
    ctx.out_buf = &m.out_tok_buf;

    try std.testing.expectError(error.BatchTooLarge, prefillGeneric(&m, &.{ 1, 2 }, 0));

    m.max_rows = 4;
    m.pos = 64;
    try std.testing.expectError(error.ContextLengthExceeded, prefillGeneric(&m, &.{1}, 4));
    m.pos = 65;
    try std.testing.expectError(error.ContextLengthExceeded, prefillGeneric(&m, &.{1}, 4));

    m.pos = 0;
    const tok = try prefillGeneric(&m, &.{ 1, 2, 3, 4, 5 }, 2);
    try std.testing.expectEqual(@as(u32, 99), tok);
    try std.testing.expectEqual(@as(u32, 5), m.pos);
}

test "model_io: token ids past the vocabulary refuse before staging, committing or moving pos" {
    var out_sink: HostBuf = .{};
    var ctx: HostCtx = .{ .out_buf = &out_sink, .gpu_result = 11 };
    var m: HostModel = .{ .ctx = &ctx, .max_rows = 2, .c = .{ .vocab_size = 16 } };
    ctx.out_buf = &m.out_tok_buf;
    m.tokens_buf.storage[0] = 0xAAAA;

    try std.testing.expectError(error.TokenOutOfRange, forwardCommitChainGeneric(&m, &.{ 3, 16 }, true, false, 0.0));
    try std.testing.expectError(error.TokenOutOfRange, prefillGeneric(&m, &.{ 1, 2, std.math.maxInt(u32) }, 2));
    try std.testing.expectEqual(@as(u32, 0), m.pos);
    try std.testing.expectEqual(@as(u32, 0xAAAA), m.tokens_buf.storage[0]);

    try std.testing.expectEqual(@as(u32, 11), try prefillGeneric(&m, &.{ 0, 15, 7 }, 2));
    try std.testing.expectEqual(@as(u32, 3), m.pos);
    try std.testing.expectEqual(@as(u32, 7), m.tokens_buf.storage[0]);
}
