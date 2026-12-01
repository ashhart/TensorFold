//! A GLM kept state's disk image on one rank: its parts at a position, and where each image byte sits in its lease.
const std = @import("std");
const cuda = @import("cuda");
const st_mod = @import("cuda_state.zig");
const config = @import("config.zig");
const Config = config.Config;
const pages = @import("cuda_snapshot_pages.zig");
const State = st_mod.State;
const window_rows = st_mod.window_rows;

/// The image's first bytes: its KDA form, position, head rows, ring bases, copy bits, layout, owner and cuts digest.
pub const Words = struct {
    at: u64,
    mtp_len: u64,
    base: u64,
    mtp_base: u64,
    cur: u64,
    world: u64, // the ranks that wrote it
    layout: Layout = .unsplit,
    form: Form = .whole,
    owner: u64 = no_owner, // the rank holding its latent rows alone (split layouts); unsplit: no_owner
    below: u64 = 0, // cuda_prompt_cuts.below of the pass that kept it: a resume must cut the same chunks below `at`

    pub const count = 10;
    pub const bytes: u64 = count * 8;
    pub const Form = enum(u64) { whole = 1, live_half = 2 };

    pub fn checkForm(raw: u64, expected: Form) !Form {
        const form: Form = switch (raw) {
            1 => .whole,
            2 => .live_half,
            else => return error.DiskWords,
        };
        if (form != expected) return error.DiskKdaForm;
        return form;
    }

    /// Which rows each rank's image holds: unsplit, every rank every row (the only layout written so far).
    pub const Layout = enum(u64) { unsplit = 0, _ };
    pub const no_owner: u64 = std.math.maxInt(u64);

    pub fn encode(w: Words) [count]u64 {
        return .{ @backingInt(w.form), w.at, w.mtp_len, w.base, w.mtp_base, w.cur, w.world, @backingInt(w.layout), w.owner, w.below };
    }

    /// Words read back, refused by name unless this format at `at`, written by `world` ranks in this server's `layout`.
    pub fn decode(x: [count]u64, at: u32, world: u32, layout: Layout) !Words {
        return decodeForm(x, at, world, layout, .whole);
    }

    pub fn decodeForm(x: [count]u64, at: u32, world: u32, layout: Layout, expected: Form) !Words {
        const form = try checkForm(x[0], expected);
        if (x[1] != at) return error.DiskWords;
        if (x[6] != world) return error.DiskWorld;
        const l: Layout = @fromBackingInt(@intCast(x[7]));
        if (l != layout) return error.DiskLayout;
        if (if (l == .unsplit) x[8] != no_owner else x[8] >= world) return error.DiskLayout;
        return .{ .form = form, .at = x[1], .mtp_len = x[2], .base = x[3], .mtp_base = x[4], .cur = x[5], .world = x[6], .layout = l, .owner = x[8], .below = x[9] };
    }
};

pub fn formNow() Words.Form {
    return if (@import("cuda_snapshot_layout.zig").liveHalfEnabled()) .live_half else .whole;
}

/// A part as the rows store takes it: `row` bytes for each `per` tokens from position 0, or the state's own (row 0).
pub const Part = struct { bytes: u64, row: u32 = 0, per: u32 = 1 };

/// `len` image bytes from `img`: the words, `lease` bytes into the state's lease, `live` device bytes, or zeros.
pub const Seg = struct { img: u64, len: u64, from: union(enum) { words, lease: u64, live: u64, zeros } };

/// What a rank's kept state holds, read from a sequence of the engine (its addresses are not used past here).
pub const Shape = struct {
    form: Words.Form = .whole,
    prefix: u64, // the sequence's own fields before its caches: KDA conv and states, a window's saved rows
    tail: u64, // its fields after them: the head's position and first-draft row
    layers: u32, // DSA layers, whose rows are shared by position
    keyless: std.StaticBitSet(config.max_layers) = .empty, // layers that keep latent rows alone (full GLM-5.3's shared)
    pool: u32, // rows a pooled key sums (GLM-5.3-Flash's 4, full GLM-5.3's 1)
    latent: u32, // a latent row's bytes
    scales: bool, // fp8 latent rows: a 4-byte scale each
    ring_rows: u32,
    ring_row: u32,
    pk_rows: u32,
    pooled_row: u32,
    capacity: u32,
    head: bool, // the MTP head's caches are kept (drafting)
    window: u64, // the prefix's bytes before a verify window's rows (its KDA projections and saves, read by its keep)
    draft: u64, // the tail's bytes before the first-draft row (written at a prompt pass's end)

    pub fn of(st: *const State, c: *const Config, capacity: usize, head: bool) !Shape {
        return withForm(st, c, capacity, head, formNow());
    }

    pub fn withForm(st: *const State, c: *const Config, capacity: usize, head: bool, form: Words.Form) !Shape {
        if (st.rings.len == 0) return error.SnapshotShape;
        const base = st.arena.buf.ptr;
        const first = if (st.table != 0) st.rings[0] else if (st.caches.len > 0) st.caches[0].lc else st.mtp_caches.lc;
        const end = if (st.table != 0) st.table else base + st.arena.buf.len;
        if (first < base or st.mtp_pos_dev < first or end < st.mtp_pos_dev) return error.SnapshotShape;
        if (st.proj < base or first < st.proj or st.prompt_hidden < st.mtp_pos_dev or end < st.prompt_hidden) return error.SnapshotShape;
        const dead = if (form == .live_half) try std.math.mul(u64, st.kda_layers, st.rec_layer) else 0;
        if (dead > 0 and (st.rec < base or st.rec > st.proj or dead > (st.proj - st.rec) / 2))
            return error.SnapshotShape;
        const fp8 = st.kv8;
        var keyless: std.StaticBitSet(config.max_layers) = .empty;
        for (st.caches, 0..) |x, j| if (x.pk_rows == 0) keyless.set(j);
        return .{
            .form = form,
            .keyless = keyless,
            .pool = c.kpool,
            .window = st.proj - base - dead,
            .draft = st.prompt_hidden - st.mtp_pos_dev,
            .prefix = first - base - dead,
            .tail = end - st.mtp_pos_dev,
            .layers = @intCast(st.caches.len),
            .latent = c.latentRow() * @as(u32, if (fp8) 1 else 2),
            .scales = fp8,
            .ring_rows = @intCast(st.ring_rows),
            .ring_row = @intCast(st.ring_row),
            .pk_rows = @intCast(capacity / c.kpool + 2),
            .pooled_row = c.i_dim * 2,
            .capacity = @intCast(capacity),
            .head = head,
        };
    }

    /// Rows the image keeps of the head's caches at `at`: a verify window past it, as the cache charges a state.
    pub fn headRows(sh: Shape, at: u32) u32 {
        return @min(sh.capacity, at + window_rows);
    }
};

/// One cache's parts in the lease's order, for `n` rows: latent, scales, the two index rings, the pooled keys.
fn cache(sh: Shape, n: u64, keyed: bool) [5]u64 {
    const k: u64 = @intFromBool(keyed); // a keyless layer's rings and pooled keys take no bytes
    return .{
        n * sh.latent,
        if (sh.scales) n * 4 else 0,
        k * @min(n, sh.ring_rows) * sh.ring_row,
        k * @min(n, sh.ring_rows) * sh.ring_row,
        k * @min(n / sh.pool + 2, sh.pk_rows) * sh.pooled_row,
    };
}

/// Layer `j`'s cache keeps index keys (the MTP head's always does).
fn keeps(sh: Shape, j: usize) bool {
    return !sh.keyless.isSet(j);
}

/// The longest state an image holds: the capacity's whole pools (`parts` takes no other position).
pub fn longest(sh: Shape) u32 {
    return sh.capacity - sh.capacity % sh.pool;
}

/// The image at `at` (a chunk start): the words, the prefix, each DSA layer's rows, the head's caches, the tail.
pub fn parts(sh: Shape, at: u32, out: *std.ArrayList(Part), a: std.mem.Allocator) !void {
    if (at == 0 or at % sh.pool != 0 or at > sh.capacity) return error.SnapshotShape;
    try out.appendSlice(a, &.{ .{ .bytes = Words.bytes }, .{ .bytes = sh.prefix } });
    const pooled: u64 = at / sh.pool;
    for (0..sh.layers) |j| {
        const c = cache(sh, at, keeps(sh, j));
        try out.append(a, .{ .bytes = c[0], .row = sh.latent });
        if (sh.scales) try out.append(a, .{ .bytes = c[1], .row = 4 });
        if (!keeps(sh, j)) continue;
        try out.appendSlice(a, &.{ .{ .bytes = c[2] }, .{ .bytes = c[3] } });
        // whole pools are rows by position; the pool past them and the spare row stay the state's own
        try out.appendSlice(a, &.{ .{ .bytes = pooled * sh.pooled_row, .row = sh.pooled_row, .per = sh.pool }, .{ .bytes = c[4] - pooled * sh.pooled_row } });
    }
    if (sh.head) for (cache(sh, sh.headRows(at), true)) |n| if (n > 0) try out.append(a, .{ .bytes = n });
    try out.append(a, .{ .bytes = sh.tail });
}

/// The image's segments in order for a state at `at` whose head holds `mtp_len` rows (0 without a head).
pub fn segments(sh: Shape, at: u32, mtp_len: u64, out: *std.ArrayList(Seg), a: std.mem.Allocator) !void {
    if (sh.head and mtp_len > sh.headRows(at)) return error.SnapshotShape;
    var img: u64 = Words.bytes;
    var lease: u64 = 0;
    try out.append(a, .{ .img = 0, .len = Words.bytes, .from = .words });
    const f = front(sh, at);
    try out.append(a, .{ .img = img, .len = f, .from = .{ .lease = 0 } });
    img += f;
    lease += f;
    if (sh.head) for (cache(sh, sh.headRows(at), true), cache(sh, mtp_len, true)) |full, held| {
        if (held > 0) try out.append(a, .{ .img = img, .len = held, .from = .{ .lease = lease } });
        if (full > held) try out.append(a, .{ .img = img + held, .len = full - held, .from = .zeros });
        img += full;
        lease += held;
    };
    if (sh.tail > 0) try out.append(a, .{ .img = img, .len = sh.tail, .from = .{ .lease = lease } });
}

/// The image's segments for a resident snapshot: small parts from its lease, latent rows/scales from `st`.
pub fn segmentsResident(sh: Shape, st: *const State, at: u32, mtp_len: u64, out: *std.ArrayList(Seg), a: std.mem.Allocator) !void {
    if (sh.head and mtp_len > sh.headRows(at)) return error.SnapshotShape;
    if (st.table != 0 or st.caches.len != sh.layers) return error.SnapshotShape;
    var img: u64 = Words.bytes;
    var lease: u64 = 0;
    try out.append(a, .{ .img = 0, .len = Words.bytes, .from = .words });
    if (sh.prefix > 0) {
        try out.append(a, .{ .img = img, .len = sh.prefix, .from = .{ .lease = lease } });
        img += sh.prefix;
        lease += sh.prefix;
    }
    for (0..sh.layers) |j| {
        const c = cache(sh, at, keeps(sh, j));
        if (c[0] > 0) {
            try out.append(a, .{ .img = img, .len = c[0], .from = .{ .live = st.caches[j].lc } });
            img += c[0];
        }
        if (c[1] > 0) {
            if (st.caches[j].ls == 0) return error.SnapshotShape;
            try out.append(a, .{ .img = img, .len = c[1], .from = .{ .live = st.caches[j].ls } });
            img += c[1];
        }
        const rest = c[2] + c[3] + c[4];
        if (rest > 0) {
            try out.append(a, .{ .img = img, .len = rest, .from = .{ .lease = lease } });
            img += rest;
            lease += rest;
        }
    }
    if (sh.head) for (cache(sh, sh.headRows(at), true), cache(sh, mtp_len, true)) |full, held| {
        if (held > 0) try out.append(a, .{ .img = img, .len = held, .from = .{ .lease = lease } });
        if (full > held) try out.append(a, .{ .img = img + held, .len = full - held, .from = .zeros });
        img += full;
        lease += held;
    };
    if (sh.tail > 0) try out.append(a, .{ .img = img, .len = sh.tail, .from = .{ .lease = lease } });
}

/// The image bytes after the words that sit in the lease as in the image: the prefix and every DSA layer's parts.
pub fn front(sh: Shape, at: u32) u64 {
    var n: u64 = sh.prefix;
    for (0..sh.layers) |j| for (cache(sh, at, keeps(sh, j))) |x| {
        n += x;
    };
    return n;
}

/// The lease bytes of a state at `at` whose head holds `mtp_len` rows (layout.Plan's length for it).
pub fn leaseBytes(sh: Shape, at: u32, mtp_len: u64) u64 {
    var n: u64 = sh.prefix + sh.tail;
    for (0..sh.layers) |j| for (cache(sh, at, keeps(sh, j))) |x| {
        n += x;
    };
    if (sh.head) for (cache(sh, mtp_len, true)) |x| {
        n += x;
    };
    return n;
}

/// Rank 0's image bytes at `at` (its head counted at a verify window past `at`).
pub fn imageBytes(sh: Shape, at: u32) u64 {
    var n: u64 = Words.bytes + front(sh, at) + sh.tail;
    if (sh.head) for (cache(sh, sh.headRows(at), true)) |x| {
        n += x;
    };
    return n;
}

/// `len` bytes at `off` of rank `rank`'s image; `shared`: past rank 0's prefix, the same bytes every rank holds.
pub const Piece = struct { rank: u32, off: u64, len: u64, shared: bool };

/// The store's image at `at`: rank 0's, then each other rank's prefix (rank 0's bytes stand for all the rest).
pub fn storeParts(sh: Shape, prefixes: []const u64, at: u32, out: *std.ArrayList(Part), a: std.mem.Allocator) !void {
    try parts(sh, at, out, a);
    for (prefixes[1..]) |p| try out.append(a, .{ .bytes = p });
}

/// Store image bytes [off, off + len) split by rank: rank 0's image, then rank r's prefix after its words.
pub fn route(sh: Shape, prefixes: []const u64, at: u32, off: u64, len: u64, out: *std.ArrayList(Piece), a: std.mem.Allocator) !void {
    const own = Words.bytes + sh.prefix; // rank 0's bytes no other rank holds
    var start: u64 = 0; // the section's first store byte
    for (prefixes, 0..) |p, r| {
        const size = if (r == 0) imageBytes(sh, at) else p;
        defer start += size;
        const lo = @max(off, start);
        const hi = @min(off + len, start + size);
        if (lo >= hi) continue;
        if (r > 0) {
            try out.append(a, .{ .rank = @intCast(r), .off = Words.bytes + lo - start, .len = hi - lo, .shared = false });
            continue;
        }
        if (lo < own) try out.append(a, .{ .rank = 0, .off = lo, .len = @min(hi, own) - lo, .shared = false });
        if (hi > own) try out.append(a, .{ .rank = 0, .off = @max(lo, own), .len = hi - @max(lo, own), .shared = true });
    }
    if (off + len > start) return error.SnapshotShape;
}

/// `len` store image bytes at `off`.
pub const Span = struct { off: u64, len: u64 };

/// Store image bytes no prompt pass to `at` writes: each rank's window rows, pools past the whole ones, the draft row.
pub fn unwritten(sh: Shape, prefixes: []const u64, windows: []const u64, at: u32, mtp_len: u64, out: *std.ArrayList(Span), a: std.mem.Allocator) !void {
    if (windows.len != prefixes.len or windows.len == 0 or windows[0] != sh.window) return error.SnapshotShape;
    if (sh.head and mtp_len > sh.headRows(at)) return error.SnapshotShape;
    var img: u64 = Words.bytes + sh.prefix;
    try out.append(a, .{ .off = Words.bytes + sh.window, .len = sh.prefix - sh.window });
    for (0..sh.layers) |j| {
        const c = cache(sh, at, keeps(sh, j));
        const whole = at / sh.pool * sh.pooled_row;
        img += c[0] + c[1] + c[2] + c[3];
        if (keeps(sh, j)) try out.append(a, .{ .off = img + whole, .len = c[4] - whole });
        img += c[4];
    }
    if (sh.head) {
        const full = cache(sh, sh.headRows(at), true);
        const held = cache(sh, mtp_len, true)[4];
        const whole = mtp_len / sh.pool * sh.pooled_row;
        img += full[0] + full[1] + full[2] + full[3];
        try out.append(a, .{ .off = img + whole, .len = held - whole }); // past `held`, the image's zeros
        img += full[4];
    }
    try out.append(a, .{ .off = img + sh.draft, .len = sh.tail - sh.draft });
    img += sh.tail;
    for (prefixes[1..], windows[1..]) |p, w| {
        if (w > p) return error.SnapshotShape;
        try out.append(a, .{ .off = img + w, .len = p - w }); // a rank's section is its prefix alone
        img += p;
    }
}

/// Zeros `spans` of `bytes`, store image bytes from `from`, where they overlap.
pub fn clear(spans: []const Span, from: u64, bytes: []u8) void {
    for (spans) |s| {
        const lo = @max(s.off, from);
        const hi = @min(s.off + s.len, from + bytes.len);
        if (lo < hi) @memset(bytes[@intCast(lo - from)..@intCast(hi - from)], 0);
    }
}

/// Copies between `host` and image bytes [off, off + host.len) of a lease: out (lease to host) or in.
pub const Copy = struct {
    d: *const cuda.Driver,
    pool: *const pages.Pool,
    lease: *const pages.Lease,
    segs: []const Seg,
    words: *[Words.count]u64,

    pub fn run(c: Copy, off: u64, host: []u8, out: bool) !void {
        const end = off + host.len;
        for (c.segs) |s| {
            const lo = @max(off, s.img);
            const hi = @min(end, s.img + s.len);
            if (lo >= hi) continue;
            const h = host[@intCast(lo - off)..][0..@intCast(hi - lo)];
            switch (s.from) {
                .words => {
                    const w = std.mem.asBytes(c.words)[@intCast(lo - s.img)..][0..h.len];
                    if (out) @memcpy(h, w) else @memcpy(w, h);
                },
                .zeros => if (out) @memset(h, 0),
                .lease => |at| try c.leased(at + (lo - s.img), h, out),
                .live => |dev| {
                    if (!out) return error.SnapshotShape;
                    try cuda.memory.download(c.d, dev + (lo - s.img), h);
                },
            }
        }
    }

    /// `len` device bytes at `src` into image bytes from `off`, queued on `stream`: no host copy (a link's buffer).
    pub fn fromDevice(c: Copy, off: u64, src: u64, len: u64, stream: cuda.abi.Stream) !void {
        const arena = c.pool.arena orelse return error.NoSnapshotRoom;
        const end = off + len;
        for (c.segs) |s| {
            const lo = @max(off, s.img);
            const hi = @min(end, s.img + s.len);
            if (lo >= hi) continue;
            const at = switch (s.from) {
                .words, .live => return error.SnapshotShape, // words go with seal; live resident slots are read-only
                .zeros => continue,
                .lease => |x| x + (lo - s.img),
            };
            if (at + (hi - lo) > c.lease.ids.items.len * pages.page) return error.SnapshotSize;
            var done: u64 = 0;
            while (done < hi - lo) {
                const x = at + done;
                const n = @min(hi - lo - done, pages.page - x % pages.page);
                const dev = arena.ptr() + @as(u64, c.lease.ids.items[@intCast(x / pages.page)]) * pages.page + x % pages.page;
                try c.d.check(c.d.api.cuMemcpyDtoDAsync_v2(dev, src + (lo - off) + done, @intCast(n), stream), "cuMemcpyDtoDAsync");
                done += n;
            }
        }
    }

    /// Lease bytes from `at`, a page at a time (each page is a run of the snapshot arena).
    fn leased(c: Copy, at: u64, host: []u8, out: bool) !void {
        const arena = c.pool.arena orelse return error.NoSnapshotRoom;
        if (at + host.len > c.lease.ids.items.len * pages.page) return error.SnapshotSize;
        var done: usize = 0;
        while (done < host.len) {
            const x = at + done;
            const n = @min(host.len - done, pages.page - x % pages.page);
            const dev = arena.ptr() + @as(u64, c.lease.ids.items[@intCast(x / pages.page)]) * pages.page + x % pages.page;
            const p = host[done..][0..n];
            if (out) {
                try cuda.memory.download(c.d, dev, p); // staged through the pinned buffer on an integrated GPU
            } else try c.d.check(c.d.api.cuMemcpyHtoD_v2(dev, p.ptr, n), "cuMemcpyHtoD");
            done += n;
        }
    }
};

test {
    _ = @import("cuda_disk_image_test.zig");
}
