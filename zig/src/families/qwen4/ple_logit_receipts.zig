//! Optional exact CUDA logit receipts.
const std = @import("std");
pub fn reportLogits(comptime G: type, comptime B: type, e: anytype, slot: anytype, kind: []const u8, position: usize) !void {
    if (comptime @import("builtin").is_test or !@hasField(G, "ple_diagnostics") or !@hasDecl(B, "read")) return;
    if (!e.gpu.ple_diagnostics) return;
    const bytes = try e.a.alloc(u8, e.plan.last_logits);
    defer e.a.free(bytes);
    try e.backend.read(slot.last, 0, bytes);
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes, &digest, .{});
    const hex = std.fmt.bytesToHex(digest, .lower);
    var token_digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(std.mem.sliceAsBytes(slot.state.tokens[0..position]), &token_digest, .{});
    const token_hex = std.fmt.bytesToHex(token_digest, .lower);
    std.debug.print("qwen4_logits_receipt kind={s} source=slot position={d} bytes={d} tokens_sha256={s} sha256={s}\n", .{ kind, position, bytes.len, &token_hex, &hex });
}

fn reportWindow(comptime G: type, comptime B: type, e: anytype, logits: anytype, head_rows: anytype, items: anytype) !void {
    if (comptime @import("builtin").is_test or !@hasField(G, "ple_diagnostics") or !@hasDecl(B, "read")) return;
    if (!e.gpu.ple_diagnostics or logits.width != e.c.vocab or head_rows.count == 0) return;
    const row_bytes = e.c.vocab * 2;
    const scratch = try e.a.alloc(u8, row_bytes);
    defer e.a.free(scratch);
    var at: usize = 0;
    for (items) |item| {
        const lo = @max(at, head_rows.start);
        const hi = @min(at + item.tokens.len, head_rows.start + head_rows.count);
        if (lo < hi) {
            var sha = std.crypto.hash.sha2.Sha256.init(.{});
            for (lo..hi) |row| {
                try e.backend.read(logits.buffer, logits.offset + (row - head_rows.start) * row_bytes, scratch);
                sha.update(scratch);
            }
            var digest: [32]u8 = undefined;
            sha.final(&digest);
            var tokens_digest: [32]u8 = undefined;
            std.crypto.hash.sha2.Sha256.hash(std.mem.sliceAsBytes(item.state.tokens[0 .. item.state.base_pos + item.tokens.len]), &tokens_digest, .{});
            const hex = std.fmt.bytesToHex(digest, .lower);
            const token_hex = std.fmt.bytesToHex(tokens_digest, .lower);
            std.debug.print("qwen4_verify_logits_sha256 start={d} rows={d} bytes={d} tokens_sha256={s} sha256={s}\n", .{ item.state.base_pos + lo - at, hi - lo, (hi - lo) * row_bytes, &token_hex, &hex });
        }
        at += item.tokens.len;
    }
}

/// Publish the final logit flags for every segment, including passes with diagnostics disabled.
pub fn finishForward(comptime G: type, comptime B: type, e: anytype, logits: anytype, head_rows: anytype, items: anytype) !void {
    try reportWindow(G, B, e, logits, head_rows, items);
    var off: usize = 0;
    for (items) |item| {
        const row = off + item.tokens.len - 1;
        const slot = try e.slotOf(item.state);
        slot.has_logits = row >= head_rows.start and row - head_rows.start < head_rows.count;
        if (slot.has_logits) try e.reportLogits(slot, "forward", item.state.base_pos + item.tokens.len);
        off += item.tokens.len;
    }
}
