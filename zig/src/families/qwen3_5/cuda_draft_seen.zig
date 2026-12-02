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
    gen: u32 = 1, // bumped when a full cache is cleared: every stream rescans its whole context against the new one
    resets: u64 = 0,
    narrow_holds: u64 = 0,
    wide_holds: u64 = 0,
    buf: cuda.DeviceBuffer,
    npad: usize = seen_tiles * 64,
    // TF_X_DRAFT_HEAD_SEEN=2 (verify): every narrow hold also runs the full head and compares the rows' words
    verify: ?struct { words: cuda.DeviceBuffer, host: []u32, rows: u64 = 0, equal: u64 = 0, unseen: u64 = 0, other: u64 = 0, oos: u64 = 0, holds: u64 = 0 } = null,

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
    pub fn startVerify(sn: *Seen, gpa: std.mem.Allocator, e: anytype) !void {
        sn.verify = .{ .words = try cuda.DeviceBuffer.alloc(e.d, frame.max_rows * frame.lp_words * 4), .host = try gpa.alloc(u32, frame.max_rows * frame.lp_words) };
    }
    /// Frees what create and startVerify allocated, then the value; without it a SafeAllocator line reports it.
    pub fn destroy(sn: *Seen, gpa: std.mem.Allocator) void {
        sn.buf.free();
        if (sn.verify) |*v| {
            v.words.free();
            gpa.free(v.host);
        }
        gpa.destroy(sn);
    }
    /// The full head's words for the same rows (x still holds the frame's normed rows), into the verify buffer.
    pub fn fullWords(sn: *Seen, d: anytype, rows: usize) !void {
        const v = &sn.verify.?;
        _ = try frame.full(d, d.x, d.logits, rows);
        try d.e.draws.topkRows(d.e.stream, d.logits, d.c.vocab, @intCast(d.c.topk), d.parts, v.words.ptr, rows);
        try d.e.d.check(d.e.d.api.cuMemcpyDtoHAsync_v2(v.host.ptr, v.words.ptr, rows * frame.lp_words * 4, d.e.stream.handle), "cuMemcpyDtoHAsync");
    }
    /// After the sync: each row's seen-head words against the full head's; an unpackable difference is "unseen".
    pub fn compare(sn: *Seen, st: []u8, rows: usize, topk: usize) void {
        const v = &sn.verify.?;
        v.holds += 1;
        for (0..rows) |row| {
            const a = std.mem.bytesAsSlice(u32, st[frame.words_at + row * frame.lp_words * 4 ..][0 .. frame.lp_words * 4]);
            const b = v.host[row * frame.lp_words ..][0..frame.lp_words];
            v.rows += 1;
            var has_oos = false;
            var unseen = false;
            for (b[2..][0..topk]) |id| if (id >= frame.spans[0][1] and id < frame.spans[1][0]) {
                has_oos = true;
                if (id >= frame.tail_tile or !sn.has(id / 64)) unseen = true;
            };
            if (has_oos) v.oos += 1;
            var same = true;
            for (0..topk) |j| same = same and a[2 + j] == b[2 + j] and a[2 + 20 + j] == b[2 + 20 + j];
            if (same) v.equal += 1 else if (unseen) v.unseen += 1 else v.other += 1;
        }
        if (v.holds % 200 == 0) std.debug.print("seen-verify: holds {d} rows {d} equal {d} differ-unseen {d} differ-other {d} rows-with-oos-in-full-topk {d} seen-tiles {d} narrow-holds {d} wide-holds {d} resets {d}\n", .{ v.holds, v.rows, v.equal, v.unseen, v.other, v.oos, sn.n, sn.narrow_holds, sn.wide_holds, sn.resets });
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

/// TF_X_DRAFT_HEAD_SEEN's scan: an out-of-span token adds its tile to the cache or widens the stream; false: full.
fn scanSeenOne(ctx: *draft.Ctx, toks: []const u32, sn: *Seen) bool {
    if (ctx.seen_gen != sn.gen) {
        ctx.seen_gen = sn.gen;
        ctx.scanned = 0;
        ctx.wide = false;
    }
    for (toks[@min(ctx.scanned, toks.len)..], @min(ctx.scanned, toks.len)..) |t, at| if (t >= frame.spans[0][1] and t < frame.spans[1][0]) {
        if (t >= frame.tail_tile) {
            ctx.wide = true; // the tail view drops these columns
            continue;
        }
        const tile: u32 = t / 64;
        if (sn.has(tile)) continue;
        if (sn.n == seen_tiles) {
            ctx.scanned = at;
            return false;
        }
        sn.tiles[sn.n] = tile;
        sn.n += 1;
    };
    ctx.scanned = toks.len;
    return true;
}

/// Every held stream's scan; a full cache is cleared (a new generation, so all streams rescan) and scanned again.
pub fn scanSeen(contexts: []const *draft.Ctx, tokens: []const []const u32, sn: *Seen) void {
    var overflow = false;
    for (contexts, tokens) |ctx, toks| if (!scanSeenOne(ctx, toks, sn)) {
        overflow = true;
    };
    if (!overflow) return;
    sn.n = 0;
    sn.copied = 0;
    sn.gen +%= 1;
    if (sn.gen == 0) sn.gen = 1;
    sn.resets += 1;
    std.debug.print("seen tiles: cache full, cleared (reset {d})\n", .{sn.resets});
    for (contexts, tokens) |ctx, toks| if (!scanSeenOne(ctx, toks, sn)) {
        ctx.wide = true;
        ctx.scanned = toks.len;
    };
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
