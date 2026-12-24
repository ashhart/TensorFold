//! A chunk's input sets. Sets alternate 0, 1, 0 and other slots arrive between them, so a hold records which chunk.
const std = @import("std");
const host = @import("dsv41");
const prompt = @import("prompt.zig");
const prep = @import("vision_prep.zig");
const pe = @import("prompt_engram.zig");
const pp = @import("prompt_prof.zig");

const Prompt = prompt.Prompt;
const Env = prompt.Env;

/// One Engram layer's rows in a set: a digest of the table row ids read into its first `n` rows.
pub const Rows = struct { n: u32 = 0, digest: u64 = 0 };

/// Which chunk filled input set `set`: its range and slot. An Engram row hashes the n-gram before it, so `a` counts.
pub const Key = struct { tail: ?*const prompt.Tail = null, a: u32 = 0, n: u32 = 0 };

/// What filled input set `set`: the chunk `key` its ids hold and, per Engram layer index, the rows it holds.
pub const Held = struct {
    key: Key = .{},
    ids: u32 = 0,
    rows: [host.engram_host.max_layers]Rows = @splat(Rows{}),

    /// Whether this hold is the chunk `k` (the same slot's, range's and length's ids, all of them written).
    pub fn isChunk(h: Held, k: Key) bool {
        return h.key.tail == k.tail and h.key.a == k.a and h.key.n == k.n and h.ids == k.n;
    }

    /// Whether Engram layer index `li` holds the rows `digest` names, `n` of them.
    pub fn holds(h: Held, li: usize, n: u32, digest: u64) bool {
        return h.rows[li].n >= n and h.rows[li].digest == digest;
    }
};

pub fn rowsTimed(pr: *Prompt, env: Env, held: *[2]Held, set: usize, li: usize, r0: u32, r1: u32) !void {
    return rowsTimedInto(pr, env, held, set, li, r0, r1, &pr.prof);
}

/// `rowsTimed` into `prof`: the prep thread fills the other set on its own profile, merged after the join.
pub fn rowsTimedInto(pr: *Prompt, env: Env, held: *[2]Held, set: usize, li: usize, r0: u32, r1: u32, prof: *pp.Prof) !void {
    // a set holding these rows reads nothing: the check is their digest from `ix`, never a count another chunk left
    if (r0 == 0 and held[set].holds(li, r1, rowDigest(pr, env, set, li, r1))) return;
    const t0 = pp.now();
    const s0 = pp.statsOf(env.lookup);
    defer {
        const dt = pp.now() - t0;
        prof.prep_ns += dt;
        prof.eng[li].add(dt, s0, pp.statsOf(env.lookup), @as(u64, r1 - r0) * env.c.hashCols());
    }
    return engramRows(pr, env, held, set, li, r0, r1);
}

/// Writes `hist[a, b)` into `set` with its Engram gate; with `key`, a set its own chunk filled keeps the equal rows.
pub fn writeIds(pr: *Prompt, env: Env, held: *[2]Held, hist: []const u32, a: u32, b: u32, key: ?Key, set: usize) !void {
    const rows = b - a;
    const st = &pr.b.sets[set];
    const emb: []u32 = @alignCast(std.mem.bytesAsSlice(u32, pr.b.bytes(st.ids, 4 * rows)));
    const mask = pr.b.bytes(st.mask, rows);
    // the rows this set keeps are its own chunk's: any other chunk (another range, another slot) rewrote all of them
    const kept: u32 = if (key) |k| if (held[set].isChunk(k)) @min(held[set].ids, rows) else 0 else 0;
    if (kept == 0) held[set] = .{};
    var r: usize = 0;
    while (r < rows) : (r += 1) {
        const id = hist[a + r];
        const image = prep.isVid(id);
        if (image and pr.images == null) return error.BadToken;
        if (!image and id >= env.c.vocab) return error.BadToken;
        const value = if (image) pr.images.?.embed_id else id;
        const open: u8 = @intFromBool(!image);
        // the value alone is not the row: a shut and an open gate over one value are two different rows
        if (r < kept and emb[r] == value and mask[r] == open) continue;
        emb[r] = value;
        mask[r] = open;
    }
    // the set now holds this chunk: the ids it wrote (all of them) and the chunk they belong to
    held[set].ids = rows;
    if (key) |k| held[set].key = k;
}

/// Engram layer index `li`'s rows of set `set` (their ids from `hashRows`) into the set.
fn engramRows(pr: *Prompt, env: Env, held: *[2]Held, set: usize, li: usize, r0: u32, r1: u32) !void {
    const c = env.c;
    const l = env.lookup orelse return error.EngramLookupMissing;
    const K = c.hashCols() * c.engram_head_dim;
    const all: []u16 = @alignCast(std.mem.bytesAsSlice(u16, pr.b.bytes(pr.b.sets[set].rows[li], 2 * @as(usize, r1) * K)));
    const out = all[r0 * K ..];
    const hl = pe.hostIndex(l, c, li) orelse return error.NotEngram;
    const idx = pr.ixOf(c, set, hl, r1)[r0 * c.hashCols() ..];
    // the ids these rows were read for, before a slower layer's chunk replaces them
    const d = digestOf(idx);
    // The provider may overwrite only part of out before failing; no old digest survives any attempted read.
    held[set].rows[li] = .{};
    if (l.source) |s| {
        try s.vtable.rows(s.ptr, hl, idx, c.engram_head_dim, out);
    } else host.engram_host.indexRows(idx, c.engram_head_dim, out);
    // Only a successful prefix read describes a reusable prefix; a suffix leaves the hold invalid.
    if (r0 == 0) held[set].rows[li] = .{ .n = r1, .digest = d };
}

/// Engram layer `li`'s row ids in `set`'s first `n` rows: a hold carrying this digest carries these rows.
pub fn rowDigest(pr: *const Prompt, env: Env, set: usize, li: usize, n: u32) u64 {
    const c = env.c;
    const hl = pe.hostIndex(env.lookup orelse return 0, c, li) orelse return 0;
    return digestOf(pr.ixOf(c, set, hl, n));
}

fn digestOf(idx: []const i64) u64 {
    var h = std.hash.Wyhash.init(0x11277);
    h.update(std.mem.sliceAsBytes(idx));
    return h.final();
}
