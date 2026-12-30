//! The same ordered row gather with optional byte receipts for diagnostics.
const flashnext_geom = @import("cuda_shape.zig");
pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        const std = @import("std");
        const ple = @import("cuda_ple.zig").NS(S);
        const ple_pool = @import("cuda_ple_pool.zig");
        pub fn rowsWithReceipt(g: *const ple.Ngram, history: []i64, tokens: []const u32, out: []u16, xs: []f32, prepared: ?*const ple.PreparedRows, receipt: bool, observed: ?[]i64) !void {
            const w = g.width();
            if (history.len != g.hash.n - 1 or out.len != tokens.len * w or xs.len != out.len / 32) return error.UnexpectedTensor;
            const start = if (g.profile_io) |io| std.Io.Clock.awake.now(io).toNanoseconds() else 0;
            var prepared_rows = try ple.prepareRows(g.gpa, g.hash, history, tokens, if (flashnext_geom.isQwen4Moe(S) and g.prepared_rows) prepared else null);
            defer prepared_rows.deinit();
            const hashed = if (g.profile_io) |io| std.Io.Clock.awake.now(io).toNanoseconds() else 0;
            var history_before: [ple.max_n]i64 = undefined;
            @memcpy(history_before[0..history.len], history);
            var complete = false;
            defer if (g.profile_io != null) prepared_rows.report(prepared, history_before[0..history.len], receipt and complete, complete);
            if (observed) |dest| {
                if (dest.len != prepared_rows.ids.len) return error.UnexpectedTensor;
                @memcpy(dest, prepared_rows.ids);
            }
            try gatherRows(g, history, tokens, prepared_rows.ids, out, xs, prepared_rows.history_after[0..history.len]);
            complete = true;
            if (g.profile_io != null and receipt) reportExact(prepared_rows.ids, tokens, out, xs, history_before[0..history.len], prepared_rows.history_after[0..history.len]);
            if (g.profile_io) |io| ple.reportTiming(hashed - start, std.Io.Clock.awake.now(io).toNanoseconds() - hashed, out.len, xs.len);
        }
        pub fn reportExact(ids: []const i64, tokens: []const u32, out: []const u16, xs: []const f32, before: []const i64, after: []const i64) void {
            var ids_digest: [32]u8 = undefined;
            var tokens_digest: [32]u8 = undefined;
            var staged_digest: [32]u8 = undefined;
            var sums_digest: [32]u8 = undefined;
            var before_digest: [32]u8 = undefined;
            var after_digest: [32]u8 = undefined;
            std.crypto.hash.sha2.Sha256.hash(std.mem.sliceAsBytes(ids), &ids_digest, .{});
            std.crypto.hash.sha2.Sha256.hash(std.mem.sliceAsBytes(tokens), &tokens_digest, .{});
            std.crypto.hash.sha2.Sha256.hash(std.mem.sliceAsBytes(out), &staged_digest, .{});
            std.crypto.hash.sha2.Sha256.hash(std.mem.sliceAsBytes(xs), &sums_digest, .{});
            std.crypto.hash.sha2.Sha256.hash(std.mem.sliceAsBytes(before), &before_digest, .{});
            std.crypto.hash.sha2.Sha256.hash(std.mem.sliceAsBytes(after), &after_digest, .{});
            const ids_hex = std.fmt.bytesToHex(ids_digest, .lower);
            const tokens_hex = std.fmt.bytesToHex(tokens_digest, .lower);
            const staged_hex = std.fmt.bytesToHex(staged_digest, .lower);
            const sums_hex = std.fmt.bytesToHex(sums_digest, .lower);
            const before_hex = std.fmt.bytesToHex(before_digest, .lower);
            const after_hex = std.fmt.bytesToHex(after_digest, .lower);
            std.debug.print("ple_exact rows={d} tokens_sha256={s} id_sha256={s} staged_sha256={s} sums_sha256={s} history_before_sha256={s} history_after_sha256={s}\n", .{ tokens.len, &tokens_hex, &ids_hex, &staged_hex, &sums_hex, &before_hex, &after_hex });
        }
        fn gatherRows(g: *const ple.Ngram, history: []i64, tokens: []const u32, ids: []const i64, out: []u16, xs: []f32, history_after: []const i64) !void {
            const w = g.width();
            if (history.len != g.hash.n - 1 or ids.len != tokens.len * g.hash.heads or out.len != tokens.len * w or xs.len != out.len / 32 or history_after.len != history.len) return error.UnexpectedTensor;
            const items = ids.len;
            const n_threads = @min(ple_pool.max_parts, items / 4);
            if (g.format != .mlx and items > 1) {
                try @import("cuda_ple_gather.zig").run(g, ids, out);
            } else if (n_threads <= 1 or g.pool == null) {
                try g.fill(ids, out, 0, items);
            } else {
                const split: ple.Ngram.Split = .{ .g = g, .ids = ids, .out = out, .per = (items + n_threads - 1) / n_threads };
                try g.pool.?.run(n_threads, .{ .ctx = &split, .run = ple.Ngram.Split.part });
            }
            for (0..tokens.len) |t| {
                const row = out[t * w ..][0..w];
                if (g.format == .mlx and g.scale != 1) {
                    for (row) |*v| {
                        const f: f32 = @bitCast(@as(u32, v.*) << 16);
                        v.* = ple.toBf16(f * g.scale);
                    }
                }
                ple.sumGroups(row, xs[t * (w / 32) ..][0 .. w / 32]);
            }
            @memcpy(history, history_after);
        }
    };
}
