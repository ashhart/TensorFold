//! A shared round packs independent stream windows; only their stateful mixers split at stream boundaries.
const std = @import("std");
pub fn Batch(comptime S: type) type {
    return struct {
        const Self = @This();
        pub const CommitMode = if (@hasDecl(S, "CommitMode")) S.CommitMode else enum { full_or_zero, arbitrary_prefix };
        pub const Segment = struct { state: *S, tokens: []const u32, commit_mode: CommitMode = .arbitrary_prefix };
        items: []const Segment,
        last_only: bool = false,
        /// One-row segments ping-pong their recurrent frames in place: no full-state copy at begin or keep.
        in_place: bool = false,
        pub fn segments(b: *const Self) []const Segment {
            return b.items;
        }
        pub fn count(b: *const Self) !usize {
            if (b.items.len == 0) return error.Qwen4EmptyBatch;
            const max_seg: usize = if (b.last_only and b.items.len == 1) 8192 else 16;
            const max_tot: usize = if (b.last_only and b.items.len == 1) 8192 else 128;
            var total: usize = 0;
            for (b.items, 0..) |item, i| {
                if (item.tokens.len == 0 or item.tokens.len > max_seg) return error.Qwen4BatchWindow;
                for (b.items[0..i]) |prior| if (prior.state == item.state) return error.Qwen4DuplicateStream;
                total = try std.math.add(usize, total, item.tokens.len);
            }
            if (total > max_tot) return error.Qwen4BatchRows;
            return total;
        }
        pub fn begin(b: *Self) !void {
            _ = try b.count();
            const last_only = b.last_only and b.items.len == 1 and !(b.in_place and b.items[0].tokens.len == 1);
            if (comptime @hasDecl(S, "canBeginCommitMode")) {
                for (b.items) |item| try item.state.canBeginCommitMode(item.tokens.len, last_only, item.commit_mode);
                errdefer b.poison();
                for (b.items) |item| {
                    if (comptime @hasDecl(S, "beginInPlace")) if (b.in_place and item.tokens.len == 1) {
                        if (comptime @hasDecl(S, "hasFrameRotation")) if (item.state.hasFrameRotation()) {
                            // Rotated states must publish their separate recurrent candidate through beginMode.
                            try item.state.beginMode(item.tokens.len, false, item.commit_mode);
                            continue;
                        };
                        try item.state.beginInPlace();
                        continue;
                    };
                    if (comptime @hasDecl(S, "beginVerify")) {
                        if (b.in_place and item.tokens.len > 1 and !last_only) {
                            if (comptime @hasDecl(S, "hasFrameRotation")) if (item.state.hasFrameRotation()) {
                                // Split recurrent state uses its replay candidate; keep the normal transaction.
                                try item.state.beginMode(item.tokens.len, false, item.commit_mode);
                                continue;
                            };
                            if (comptime @hasDecl(S, "beginVerifyMode")) {
                                try item.state.beginVerifyMode(item.tokens.len, item.commit_mode);
                            } else {
                                try item.state.beginVerify(item.tokens.len);
                            }
                            continue;
                        }
                    }
                    try item.state.beginMode(item.tokens.len, last_only, item.commit_mode);
                }
                return;
            }
            if (comptime @hasDecl(S, "canBeginMode")) if (last_only) {
                try b.items[0].state.canBeginMode(b.items[0].tokens.len, true);
                errdefer b.poison();
                try b.items[0].state.beginMode(b.items[0].tokens.len, true);
                return;
            };
            for (b.items) |item| try item.state.canBegin(item.tokens.len);
            errdefer b.poison();
            for (b.items) |item| {
                if (comptime @hasDecl(S, "beginInPlace")) if (b.in_place and item.tokens.len == 1) {
                    try item.state.beginInPlace();
                    continue;
                };
                if (comptime @hasDecl(S, "beginVerify")) if (b.in_place and item.tokens.len > 1) {
                    try item.state.beginVerify(item.tokens.len);
                    continue;
                };
                try item.state.begin(item.tokens.len);
            }
        }
        pub fn layers(b: *const Self) usize {
            return if (b.items.len == 0) 0 else b.items[0].state.layers();
        }
        pub fn admit(b: *const Self, rows: usize) !void {
            if (try b.count() != rows) return error.Qwen4BatchRows;
            for (b.items) |item| {
                if (item.state.layers() != b.layers()) return error.Qwen4BatchLayers;
                try item.state.admit(item.tokens.len);
            }
        }
        pub fn poison(b: *Self) void {
            for (b.items) |item| item.state.poison();
        }
        pub fn captured(b: *Self, layer: usize) !void {
            for (b.items) |item| try item.state.captured(layer);
        }
        pub fn advanced(b: *Self, tokens: []const u32) !void {
            try b.admit(tokens.len);
            var off: usize = 0;
            for (b.items) |item| {
                if (!std.mem.eql(u32, item.tokens, tokens[off..][0..item.tokens.len])) return error.Qwen4BatchTokens;
                off += item.tokens.len;
            }
            for (b.items) |item| try item.state.advanced(item.tokens);
        }
    };
}
