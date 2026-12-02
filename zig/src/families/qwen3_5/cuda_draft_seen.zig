//! TF_X_DRAFT_HEAD_SEEN's side matrix of seen head tiles and the head rules' token scans (TF_X_DRAFT_HEAD_RECENT).
const std = @import("std");
const cuda = @import("cuda");
const draft = @import("cuda_draft.zig");
const frame = @import("cuda_draft_frame.zig");
const layers = @import("cuda_layers.zig");

/// TF_X_DRAFT_HEAD_SEEN: the narrow head plus a side matrix of the 64-row head tiles an out-of-span token lives in.
pub const seen_tiles = 192;
pub const Seen = struct {
    tiles: [seen_tiles]u32 = undefined, // head tiles (row / 64), first-seen order; columns follow this order
    n: usize = 0,
    copied: usize = 0,
    buf: cuda.DeviceBuffer,
    npad: usize = seen_tiles * 64,

    pub fn create(gpa: std.mem.Allocator, e: anytype) !?*Seen {
        const q = switch (e.head) {
            .a4 => |q| q,
            else => return null,
        };
        if (q.n != frame.spans[1][1] or q.k % 64 != 0) return null;
        const npad = seen_tiles * 64;
        const bytes = npad * q.k / 2 + 2 * (q.k / 64) * npad * 2;
        const sn = try gpa.create(Seen);
        errdefer gpa.destroy(sn);
        sn.* = .{ .buf = try cuda.DeviceBuffer.alloc(e.d, bytes) };
        try sn.buf.fill8(0, null);
        return sn;
    }
    pub fn has(sn: *const Seen, tile: u32) bool {
        for (sn.tiles[0..sn.n]) |t| if (t == tile) return true;
        return false;
    }
    /// The side matrix as an affine-4 projection of `seen_tiles` tiles (unfilled tiles are zeros, never packed).
    pub fn proj(sn: *const Seen, q: anytype) layers.Proj {
        const w = sn.buf.ptr;
        const sc = w + sn.npad * q.k / 2;
        return .{ .a4 = .{ .w = w, .s = sc, .b = sc + (q.k / 64) * sn.npad * 2, .n = sn.npad, .k = q.k, .npad = sn.npad } };
    }
    /// Copy the tiles read since the last hold from the head into their slots.
    pub fn sync(sn: *Seen, e: anytype, q: anytype) !void {
        const own = sn.proj(q).a4;
        while (sn.copied < sn.n) : (sn.copied += 1) {
            const row = @as(usize, sn.tiles[sn.copied]) * 64;
            const at = sn.copied * 64;
            try e.d.check(e.d.api.cuMemcpyDtoDAsync_v2(own.w + at * q.k / 2, q.w + row * q.k / 2, 64 * q.k / 2, e.stream.handle), "cuMemcpyDtoDAsync");
            const copies = [2]cuda.abi.Memcpy2D{
                .{ .src = q.s + row * 2, .src_pitch = q.npad * 2, .dst = own.s + at * 2, .dst_pitch = sn.npad * 2, .width = 64 * 2, .height = q.k / 64 },
                .{ .src = q.b + row * 2, .src_pitch = q.npad * 2, .dst = own.b + at * 2, .dst_pitch = sn.npad * 2, .width = 64 * 2, .height = q.k / 64 },
            };
            for (&copies) |*m| try e.d.check(e.d.api.cuMemcpy2DAsync_v2(m, e.stream.handle), "cuMemcpy2DAsync");
        }
    }
};

/// TF_X_DRAFT_HEAD_SEEN's scan: out-of-span tokens add their tile to the cache instead of widening the stream.
pub fn scanSeen(ctx: *draft.Ctx, toks: []const u32, sn: *Seen) void {
    for (toks[@min(ctx.scanned, toks.len)..]) |t| if (t >= frame.spans[0][1] and t < frame.spans[1][0]) {
        if (t >= frame.tail_tile) {
            ctx.wide = true; // the tail view drops these columns
            continue;
        }
        const tile: u32 = t / 64;
        if (sn.has(tile)) continue;
        if (sn.n == seen_tiles) {
            ctx.wide = true;
            continue;
        }
        sn.tiles[sn.n] = tile;
        sn.n += 1;
    };
    ctx.scanned = toks.len;
}

/// A packed top-k column's token id under TF_X_DRAFT_HEAD_SEEN: the first span, the seen tiles in slot order, the tail.
pub fn columnIdSeen(column: u32, sn: *const Seen) u32 {
    if (column < frame.spans[0][1]) return column;
    const c = column - @as(u32, @intCast(frame.spans[0][1]));
    const seen_cols: u32 = @intCast(sn.n * 64);
    if (c < seen_cols) return sn.tiles[c / 64] * 64 + c % 64;
    return c - seen_cols + @as(u32, @intCast(frame.spans[1][0]));
}

/// The packed width the top-k reads: the spans, plus the seen tiles' columns under TF_X_DRAFT_HEAD_SEEN.
pub fn packedWidth(d: anytype) usize {
    const sn = seenOf(d) orelse return frame.span_width;
    return frame.span_width + sn.n * 64;
}

pub fn seenOf(d: anytype) ?*Seen {
    return if (@hasField(@TypeOf(d.*), "head_seen")) d.head_seen else null;
}

/// TF_X_DRAFT_HEAD_RECENT=N: the stream is wide only while one of its last N tokens lies outside the spans.
pub fn scanRecent(ctx: *draft.Ctx, toks: []const u32, n: usize) void {
    ctx.wide = false;
    for (toks[toks.len - @min(n, toks.len) ..]) |t| if (t >= frame.spans[0][1] and t < frame.spans[1][0]) {
        ctx.wide = true;
        break;
    };
    ctx.scanned = toks.len;
}
