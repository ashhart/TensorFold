//! Ergo/SentencePiece metaspace helpers for mlx_tf: dummy-prefix detection and whitespace-run added tokens.
const std = @import("std");

pub const ws_run_cap = 64;
const meta = "\xE2\x96\x81";

/// Does Hugging Face prepend a dummy "\u{2581}" to text runs? Not with a bare Replace normalizer and no pre-tokenizer.
pub fn hfAddsDummyPrefix(root: std.json.ObjectMap) bool {
    const norm = root.get("normalizer") orelse return true;
    const pre = root.get("pre_tokenizer") orelse return true;
    if (pre != .null or norm != .object) return true;
    const ty = norm.object.get("type") orelse return true;
    if (ty != .string or !std.mem.eql(u8, ty.string, "Replace")) return true;
    return false;
}

pub const WsRun = struct { kind: usize, len: usize };
pub const WsMatch = struct { id: u32, len: usize };

/// Added tokens that are runs of one whitespace character, by kind (' ', '\n', '\t') and run length; 0 = none.
pub const WsRuns = struct {
    table: [3][ws_run_cap + 1]u32 = @splat(@splat(0)),
    max_len: [3]u8 = @splat(0),
    any: bool = false,

    pub fn record(self: *WsRuns, content: []const u8, id: u32, spaces_as_metaspace: bool) void {
        if (wsRunOf(content, spaces_as_metaspace)) |r| {
            self.table[r.kind][r.len] = id;
            // ID 0 reads as none in matchAt, as it always has, so it widens no scan bound
            if (id == 0) return;
            const len_u8: u8 = @intCast(r.len);
            if (len_u8 > self.max_len[r.kind]) self.max_len[r.kind] = len_u8;
            self.any = true;
        }
    }

    /// The longest whitespace-run added token starting at `pos`.
    pub fn matchAt(self: *const WsRuns, text: []const u8, pos: usize) ?WsMatch {
        if (!self.any or pos >= text.len) return null;
        const c = text[pos];
        const kind: usize = switch (c) {
            ' ', 0xE2 => 0,
            '\n' => 1,
            '\t' => 2,
            else => return null,
        };
        const lim: usize = self.max_len[kind];
        if (lim == 0) return null;
        var ends: [ws_run_cap + 1]usize = undefined;
        var n: usize = 0;
        var p = pos;
        while (n < lim and p < text.len) {
            if (kind == 0) {
                if (text[p] == ' ') {
                    p += 1;
                } else if (std.mem.startsWith(u8, text[p..], meta)) {
                    p += meta.len;
                } else break;
            } else if (text[p] == c) {
                p += 1;
            } else break;
            n += 1;
            ends[n] = p;
        }
        while (n > 0) : (n -= 1) {
            const id = self.table[kind][n];
            if (id != 0) return .{ .id = id, .len = ends[n] - pos };
        }
        return null;
    }
};

pub fn wsRunOf(content: []const u8, spaces_as_metaspace: bool) ?WsRun {
    if (content.len == 0) return null;
    if (std.mem.startsWith(u8, content, meta)) {
        if (!spaces_as_metaspace or content.len % meta.len != 0) return null;
        var i: usize = 0;
        while (i < content.len) : (i += meta.len) {
            if (!std.mem.eql(u8, content[i .. i + meta.len], meta)) return null;
        }
        const n = content.len / meta.len;
        return if (n <= ws_run_cap) .{ .kind = 0, .len = n } else null;
    }
    const kind: usize = switch (content[0]) {
        '\n' => 1,
        '\t' => 2,
        else => return null,
    };
    for (content) |b| {
        if (b != content[0]) return null;
    }
    return if (content.len <= ws_run_cap) .{ .kind = kind, .len = content.len } else null;
}
