//! Chain staging and drain-gated embeddings splice ownership for Model forward passes.
const std = @import("std");
const owner_life = @import("owner_lifecycle.zig");

/// Writes one chain's staging rows and returns the row count; any refusal returns before the first staging write.
pub fn stageChain(m: anytype, tokens: []const u32) !u32 {
    if (tokens.len == 0) return error.EmptyPrompt;
    if (tokens.len > m.max_rows) return error.BatchTooLarge;
    const rows: u32 = @intCast(tokens.len);
    if (@as(usize, m.pos) + rows > m.max_context) return error.ContextLengthExceeded;
    try owner_life.admitStaging(m);

    const tok_dst = m.tokens_buf.slice(u32, rows);
    const pos_dst = m.positions_buf.slice(u32, rows);
    const slot_dst = m.kv_slots_buf.slice(u32, rows);
    const seq_dst = m.seq_lens_buf.slice(u32, rows);
    const win_dst = m.conv_windows_buf.slice([4]u32, rows);
    const step_dst = m.scan_steps_buf.slice(u32, rows);
    for (0..rows) |r| {
        const ur: u32 = @intCast(r);
        tok_dst[r] = tokens[r];
        pos_dst[r] = m.pos + ur;
        slot_dst[r] = m.pos + ur;
        seq_dst[r] = m.pos + ur + 1;
        win_dst[r] = .{ ur, ur + 1, ur + 2, ur + 3 };
        step_dst[r] = ur;
    }
    return rows;
}

/// Runs embeddings-spliced prefill while retaining `vis_buf` across unproven GPU waits until completion is proven.
pub fn prefillWithEmbeddings(
    self: anytype,
    prompt: []const u32,
    vis_embs: []const u16,
    image_token_id: u32,
    chunk_size: u32,
) !u32 {
    if (prompt.len == 0) return error.EmptyPrompt;
    if (@as(usize, self.pos) + prompt.len > self.max_context) return error.ContextLengthExceeded;
    if (vis_embs.len == 0) return self.prefill(prompt, chunk_size);
    try owner_life.admitStaging(self);
    if (!owner_life.releaseRetainedSplice(self)) return error.ModelBusy;
    const req = if (chunk_size == 0) self.prefillChunkSize() else chunk_size;
    const cap = @min(req, self.max_rows);
    if (cap == 0) return error.BatchTooLarge;
    if (self.c.hidden_size == 0 or vis_embs.len % self.c.hidden_size != 0) return error.InvalidEmbeddingShape;
    const total_vis: usize = vis_embs.len / self.c.hidden_size;
    // One placeholder per image row: prompt text that spells the placeholder would shift every row after it.
    var placeholders: usize = 0;
    for (prompt) |tid| placeholders += @intFromBool(tid == image_token_id);
    if (placeholders != total_vis) return error.ImageTokenMismatch;
    if (total_vis > std.math.maxInt(i32)) return error.BufferAllocFailed;
    const vis_bytes = std.math.mul(usize, vis_embs.len, 2) catch return error.BufferAllocFailed;

    const vis_buf = try self.ctx.allocBuffer(vis_bytes);
    self.retained_splice_buf = vis_buf;
    defer _ = owner_life.releaseRetainedSplice(self);
    @memcpy(vis_buf.slice(u16, vis_embs.len), vis_embs);
    self.ctx.commitResidency();

    const safe_toks = try self.a.alloc(u32, cap);
    defer self.a.free(safe_toks);

    self.splice_embs_ref = vis_buf.view(0);
    defer self.splice_embs_ref = null;

    var offset: usize = 0;
    var vis_cursor: usize = 0;
    var next_tok: u32 = 0;
    while (offset < prompt.len) {
        if (offset > 0) try owner_life.admitStaging(self);
        const n: u32 = @intCast(@min(prompt.len - offset, cap));
        const is_last = (offset + n == prompt.len);
        const sidx = self.splice_idx_buf.slice(i32, n);
        var has_any_vis = false;
        for (0..n) |r| {
            const tid = prompt[offset + r];
            if (tid == image_token_id and vis_cursor < total_vis) {
                sidx[r] = @intCast(vis_cursor);
                safe_toks[r] = 0;
                vis_cursor += 1;
                has_any_vis = true;
            } else {
                sidx[r] = -1;
                safe_toks[r] = tid;
            }
        }
        self.splice_embs_ref = if (has_any_vis) vis_buf.view(0) else null;
        next_tok = try self.forwardCommitChain(safe_toks[0..n], is_last, is_last);
        offset += n;
    }
    return next_tok;
}

test "embedding prefill refuses a partial hidden row before allocation" {
    const Buf = struct {
        pub fn slice(_: @This(), comptime T: type, _: usize) []T {
            return &.{};
        }
        pub fn view(_: @This(), _: usize) usize {
            return 0;
        }
    };
    const Ctx = struct {
        allocs: usize = 0,
        pub fn canReset(_: *const @This()) bool {
            return true;
        }
        pub fn hasPendingWork(_: *const @This()) bool {
            return false;
        }
        pub fn allocBuffer(s: *@This(), _: usize) error{UnexpectedAllocation}!Buf {
            s.allocs += 1;
            return error.UnexpectedAllocation;
        }
        pub fn freeBuffer(_: *@This(), _: Buf) void {}
        pub fn commitResidency(_: *@This()) void {}
    };
    const Model = struct {
        a: std.mem.Allocator = std.testing.allocator,
        ctx: *Ctx,
        c: struct { hidden_size: usize = 2 } = .{},
        pos: u32 = 0,
        max_context: usize = 8,
        max_rows: u32 = 2,
        reset_owed: bool = false,
        retained_splice_buf: ?Buf = null,
        splice_embs_ref: ?usize = null,
        splice_idx_buf: Buf = .{},
        pub fn prefillChunkSize(_: *const @This()) u32 {
            return 2;
        }
        pub fn prefill(_: *@This(), _: []const u32, _: u32) !u32 {
            return error.UnexpectedPrefill;
        }
        pub fn forwardCommitChain(_: *@This(), _: []const u32, _: bool, _: bool) !u32 {
            return error.UnexpectedForward;
        }
    };
    var ctx: Ctx = .{};
    var m: Model = .{ .ctx = &ctx };
    const vis = [_]u16{ 1, 2, 3 };
    try std.testing.expectError(error.InvalidEmbeddingShape, prefillWithEmbeddings(&m, &.{999}, vis[0..3], 999, 1));
    try std.testing.expectEqual(@as(usize, 0), ctx.allocs);
    try std.testing.expectEqual(@as(u32, 0), m.pos);
    try std.testing.expectError(error.UnexpectedAllocation, prefillWithEmbeddings(&m, &.{999}, vis[0..2], 999, 1));
    try std.testing.expectEqual(@as(usize, 1), ctx.allocs);
    m.c.hidden_size = 0;
    try std.testing.expectError(error.InvalidEmbeddingShape, prefillWithEmbeddings(&m, &.{999}, vis[0..2], 999, 1));
    try std.testing.expectEqual(@as(usize, 1), ctx.allocs);
}

test "staging: image placeholders must match the image embedding rows before any allocation" {
    const Buf = struct {
        bytes: []u8,
        pub fn slice(self: @This(), comptime T: type, n: usize) []T {
            return @alignCast(std.mem.bytesAsSlice(T, self.bytes[0 .. n * @sizeOf(T)]));
        }
        pub fn view(_: @This(), off: usize) usize {
            return off;
        }
    };
    const Ctx = struct {
        a: std.mem.Allocator,
        allocs: usize = 0,
        pub fn canReset(_: *const @This()) bool {
            return true;
        }
        pub fn hasPendingWork(_: *const @This()) bool {
            return false;
        }
        pub fn allocBuffer(self: *@This(), n: usize) !Buf {
            self.allocs += 1;
            return .{ .bytes = try self.a.alloc(u8, n) };
        }
        pub fn freeBuffer(self: *@This(), b: Buf) void {
            self.a.free(b.bytes);
        }
        pub fn commitResidency(_: *@This()) void {}
    };
    const Model = struct {
        a: std.mem.Allocator,
        ctx: *Ctx,
        c: struct { hidden_size: usize = 2 } = .{},
        pos: u32 = 0,
        reset_owed: bool = false,
        max_rows: u32 = 8,
        max_context: u32 = 64,
        splice_idx_buf: Buf,
        splice_embs_ref: ?usize = null,
        retained_splice_buf: ?Buf = null,
        pub fn prefillChunkSize(self: *const @This()) u32 {
            return self.max_rows;
        }
        pub fn prefill(_: *@This(), _: []const u32, _: u32) !u32 {
            return 0;
        }
        pub fn forwardCommitChain(_: *@This(), _: []const u32, _: bool, _: bool) !u32 {
            return 55;
        }
    };
    const a = std.testing.allocator;
    var idx: [32]u8 align(4) = undefined;
    var ctx: Ctx = .{ .a = a };
    var m: Model = .{ .a = a, .ctx = &ctx, .splice_idx_buf = .{ .bytes = &idx } };
    const one_row = [_]u16{ 0x3C00, 0x4000 };
    const two_rows = [_]u16{ 0x3C00, 0x4000, 0x4200, 0x4400 };
    try std.testing.expectError(error.ImageTokenMismatch, prefillWithEmbeddings(&m, &.{ 1, 999, 999, 2 }, &one_row, 999, 8));
    try std.testing.expectError(error.ImageTokenMismatch, prefillWithEmbeddings(&m, &.{ 1, 999, 2 }, &two_rows, 999, 8));
    try std.testing.expectError(error.InvalidEmbeddingShape, prefillWithEmbeddings(&m, &.{ 1, 999, 2 }, two_rows[0..3], 999, 8));
    try std.testing.expectEqual(@as(usize, 0), ctx.allocs);
    try std.testing.expectEqual(@as(u32, 55), try prefillWithEmbeddings(&m, &.{ 1, 999, 999, 2 }, &two_rows, 999, 8));
    try std.testing.expectEqual(@as(usize, 1), ctx.allocs);
}
