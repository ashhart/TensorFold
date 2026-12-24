//! One paged state for every mixer: where each byte of a kept image lives while its stream runs.
const std = @import("std");
const Allocator = std.mem.Allocator;
const kv = @import("../kv_pool.zig");
const image = @import("../rows_image.zig");
const mixers = @import("token_mixers.zig");

/// One head's rows of an append plane: one run in a kept image, and one run in each page.
pub const Strip = struct {
    role: mixers.Role,
    row: u32, // bytes
    before: usize, // bytes a token of the strips ahead: times the rows held, its offset in an image or a page
};

/// A plane held at any length: at `off` in the stream's fixed block, and at the same offset in a kept image.
pub const Held = struct {
    growth: mixers.Growth,
    off: usize,
    bytes: usize,
    rows: u32,
};

/// One run of a kept image, and where the running stream holds the same bytes.
pub const Slice = struct {
    image: usize,
    page: ?u32, // the lease's table entry; null: the stream's fixed block
    off: usize, // in that page or block
    len: usize,

    pub fn live(x: Slice, mem: Pages, s: *const Stream) []u8 {
        const home = if (x.page) |p| mem.page(s.lease.ids.items[p]) else s.fixed;
        return home[x.off..][0..x.len];
    }
};

/// The pool's pages as bytes the host reaches: page `id` starts at id * page_bytes.
pub const Pages = struct {
    pool: *kv.Pool,
    memory: []u8,

    pub fn page(p: Pages, id: u32) []u8 {
        const n: usize = @intCast(p.pool.page_bytes);
        return p.memory[@as(usize, id) * n ..][0..n];
    }
};

/// A running stream: its committed tokens, its own fixed block, and its lease on the pool.
pub const Stream = struct {
    length: u32 = 0,
    fixed: []u8,
    lease: kv.Lease = .{},
};

/// A verify window past the committed tokens: rows on the pages from `length` on, the fixed block untouched.
pub const Window = struct {
    rows: u32,
    log: []const u8, // [rows][inputs]: what each row adds to every slide plane, planes in order
};

/// A stack's planes laid out once at load; every call below walks them without knowing whose they are.
pub const StateMap = struct {
    fixed: usize,
    token: usize,
    inputs: usize, // a window row's bytes in `Window.log`
    page_tokens: u32,
    held: []const Held,
    strips: []const Strip,

    pub fn init(gpa: Allocator, stack: []const mixers.Group, page_tokens: u32) !StateMap {
        if (page_tokens == 0) return error.BadPages;
        const f = try mixers.footprint(stack);
        const most = try f.at(std.math.maxInt(u32)); // every length has a size, so no offset below overflows
        _ = std.math.cast(usize, most) orelse return error.MixerTooLarge;
        var held: std.ArrayList(Held) = .empty;
        errdefer held.deinit(gpa);
        var strips: std.ArrayList(Strip) = .empty;
        errdefer strips.deinit(gpa);
        var off: usize = 0;
        var before: usize = 0;
        var inputs: usize = 0;
        for (stack) |g| {
            const layer = try g.spec.planes();
            for (0..g.layers) |_| for (layer.slice()) |p| {
                if (p.growth == .append) {
                    for (0..p.heads) |_| {
                        try strips.append(gpa, .{ .role = p.role, .row = p.stride(), .before = before });
                        before += p.stride();
                    }
                    continue;
                }
                const n: usize = @intCast(p.bytes());
                try held.append(gpa, .{ .growth = p.growth, .off = off, .bytes = n, .rows = p.rows });
                off += n;
                if (p.growth == .slide) inputs += n / p.rows;
            };
        }
        const own = try held.toOwnedSlice(gpa);
        errdefer gpa.free(own);
        return .{ .fixed = off, .token = before, .inputs = inputs, .page_tokens = page_tokens, .held = own, .strips = try strips.toOwnedSlice(gpa) };
    }

    pub fn deinit(m: *StateMap, gpa: Allocator) void {
        gpa.free(m.held);
        gpa.free(m.strips);
        m.* = undefined;
    }

    /// What the pool and its ledger count: rows on pages, and a fixed block for each stream and each kept state.
    pub fn layout(m: *const StateMap) kv.Layout {
        return .{ .fixed_bytes = m.fixed, .token_bytes = m.token, .page_tokens = if (m.token == 0) 0 else m.page_tokens, .snap_bytes = m.fixed };
    }

    /// Pages `tokens` rows take: none for a stack that keeps no rows.
    pub fn pages(m: *const StateMap, tokens: u64) usize {
        return m.layout().pages(tokens);
    }

    /// A kept image's size at `at` tokens.
    pub fn size(m: *const StateMap, at: u32) usize {
        return m.fixed + m.token * at;
    }

    /// The image as the disk store reads it: the fixed block whole, then each strip's rows from position 0.
    pub fn parts(m: *const StateMap, at: u32, out: *std.ArrayList(image.Part), a: Allocator) Allocator.Error!void {
        if (m.fixed > 0) try out.append(a, .{ .bytes = m.fixed });
        for (m.strips) |s| try out.append(a, .{ .bytes = @as(u64, at) * s.row, .row = s.row });
    }

    /// The `n`th strip that plays `role`: for index keys, `n` counts the layers that keep their own.
    pub fn find(m: *const StateMap, role: mixers.Role, n: usize) ?usize {
        var left = n;
        for (m.strips, 0..) |x, i| if (x.role == role) {
            if (left == 0) return i;
            left -= 1;
        };
        return null;
    }

    /// A range of the image at `at` tokens as live slices, in order, each byte once.
    pub fn walk(m: *const StateMap, at: u32, range: image.Range) Walk {
        const off: usize = @intCast(range.off);
        const len: usize = @intCast(range.len);
        std.debug.assert(off + len <= m.size(at));
        return .{ .m = m, .at = at, .off = off, .end = off + len };
    }

    /// Token `at`'s row of strip `i`, on whichever page the lease holds it.
    pub fn rowAt(m: *const StateMap, mem: Pages, s: *const Stream, i: usize, at: u32) []u8 {
        const x = m.strips[i];
        const home = mem.page(s.lease.ids.items[at / m.page_tokens]);
        return home[x.before * m.page_tokens + @as(usize, at % m.page_tokens) * x.row ..][0..x.row];
    }

    /// The committed state into `out`, which is exactly its size.
    pub fn freeze(m: *const StateMap, mem: Pages, s: *const Stream, out: []u8) error{ImageSize}!void {
        if (out.len != m.size(s.length)) return error.ImageSize;
        var w = m.walk(s.length, .{ .off = 0, .len = out.len });
        while (w.next()) |x| @memcpy(out[x.image..][0..x.len], x.live(mem, s));
    }

    /// A stream that holds no pages yet takes the image of `at` tokens, on pages from its lease's promise.
    pub fn thaw(m: *const StateMap, mem: Pages, s: *Stream, at: u32, in: []const u8) !void {
        if (in.len != m.size(at)) return error.ImageSize;
        if (s.lease.ids.items.len > 0) return error.HoldsPages; // they may be another stream's too
        try mem.pool.cover(&s.lease, m.pages(at), null);
        var w = m.walk(at, .{ .off = 0, .len = in.len });
        while (w.next()) |x| @memcpy(x.live(mem, s), in[x.image..][0..x.len]);
        s.length = at;
    }

    /// `to` becomes `from` at `at`: whole pages shared (neither writes them again), the open page's rows copied.
    pub fn fork(m: *const StateMap, mem: Pages, from: *const Stream, at: u32, to: *Stream) !void {
        const cut = at < from.length and m.fixed > 0; // a recurrence has no earlier state to give
        if (at > from.length or cut) return error.NeedsKeptState;
        if (to.lease.ids.items.len > 0) return error.HoldsPages;
        const n = m.pages(at);
        const whole = @min(n, at / m.page_tokens);
        if (n > whole and to.lease.promised == 0) return error.PastReservation;
        try to.lease.ids.ensureTotalCapacity(mem.pool.gpa, n); // nothing past this fails: a refusal holds no page
        const shared = from.lease.ids.items[0..whole];
        for (shared) |id| mem.pool.retain(id);
        try mem.pool.adopt(&to.lease, shared);
        if (n > whole) {
            const src = mem.page(from.lease.ids.items[whole]);
            const dst = mem.page(try mem.pool.take(&to.lease));
            for (m.strips) |x| {
                const off = x.before * m.page_tokens;
                const len = @as(usize, at % m.page_tokens) * x.row;
                @memcpy(dst[off..][0..len], src[off..][0..len]);
            }
        }
        @memcpy(to.fixed, from.fixed);
        to.length = at;
    }

    /// Keep window rows `path`, ascending: they close up, pages past them return to the promise, conv tails slide.
    pub fn rollback(m: *const StateMap, mem: Pages, s: *Stream, w: Window, path: []const u32) error{BadWindow}!void {
        const end = std.math.add(u32, s.length, w.rows) catch return error.BadWindow;
        if (w.log.len != m.inputs * w.rows or s.lease.ids.items.len < m.pages(end)) return error.BadWindow;
        for (path, 0..) |r, i| if (r >= w.rows or (i > 0 and r <= path[i - 1])) return error.BadWindow;
        var to = s.length;
        for (path) |r| {
            const from = s.length + r;
            if (from != to) for (0..m.strips.len) |i| @memcpy(m.rowAt(mem, s, i, to), m.rowAt(mem, s, i, from));
            to += 1;
        }
        var in: usize = 0;
        for (m.held) |h| {
            if (h.growth != .slide) continue; // a fold is as the window found it: its mixer replays `path` over it
            const tail = s.fixed[h.off..][0..h.bytes];
            const row = h.bytes / h.rows;
            for (path[path.len -| h.rows ..]) |r| {
                std.mem.copyForwards(u8, tail[0 .. tail.len - row], tail[row..]);
                @memcpy(tail[tail.len - row ..], w.log[r * m.inputs + in ..][0..row]);
            }
            in += row;
        }
        s.length = to;
        mem.pool.trim(&s.lease, m.pages(to));
    }
};

/// A range of an image, cut wherever its live bytes stop being contiguous.
pub const Walk = struct {
    m: *const StateMap,
    at: u32,
    off: usize,
    end: usize,
    i: usize = 0, // the strip `off` lies in, once past the fixed block

    pub fn next(w: *Walk) ?Slice {
        if (w.off >= w.end) return null;
        var x: Slice = if (w.off < w.m.fixed) .{ .image = w.off, .page = null, .off = w.off, .len = w.m.fixed - w.off } else w.paged();
        x.len = @min(x.len, w.end - w.off);
        w.off += x.len;
        return x;
    }

    /// From `off` to the end of its strip's rows, or of the page they are on.
    fn paged(w: *Walk) Slice {
        const m = w.m;
        const rows = w.off - m.fixed;
        while (w.i + 1 < m.strips.len and rows >= m.strips[w.i + 1].before * w.at) w.i += 1;
        const s = m.strips[w.i];
        const in = rows - s.before * w.at;
        const span = @as(usize, m.page_tokens) * s.row;
        const page: u32 = @intCast(in / span);
        const left = @as(usize, w.at) * s.row - in;
        return .{ .image = w.off, .page = page, .off = s.before * m.page_tokens + in % span, .len = @min(left, span - in % span) };
    }
};
