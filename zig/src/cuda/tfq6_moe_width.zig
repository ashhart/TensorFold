//! CUDA TFQ v6 experts cut by width for tensor-parallel ranks, exact on TFQ's standalone 128 x 128 tiles.
const std = @import("std");
const tfq6 = @import("tfq3_format.zig").tfq6;
const moe = @import("tfq6_moe.zig");
const flags = @import("tfq6_flags.zig");
const Driver = @import("driver.zig").Driver;
const DeviceBuffer = @import("memory.zig").DeviceBuffer;

/// Threads that read a shard's tensors, the caller's own among them.
pub const max_readers = 16;

/// A tensor's words the rank keeps: `runs` runs of `take`, one every `every` from `from`, laid end to end at `to`.
const Piece = struct { from: usize = 0, take: usize = 0, every: usize = 0, runs: usize = 0, to: usize = 0 };

/// The words of a shard whose bytes are all in memory: a source `compact` reads tensors from without room of its own.
pub const Held = struct {
    shard: tfq6.Tfp6Shard,

    pub fn room(_: Held, _: usize) usize {
        return 0;
    }

    pub fn words(h: Held, _: []align(std.heap.page_size_min) u8, m: *align(1) const tfq6.Tfp6TensorMeta) ![]const u8 {
        return std.mem.sliceAsBytes(h.shard.tensorWords(m));
    }
};

/// Every tensor of `p` read from `source` once, on up to `readers` threads: its XXH64 checked, its piece put in `out`.
fn read(gpa: std.mem.Allocator, p: tfq6.Tfp6Shard, source: anytype, readers: usize, pieces: []const Piece, out: []u8) !void {
    const Work = struct {
        p: tfq6.Tfp6Shard,
        source: @TypeOf(source),
        pieces: []const Piece,
        out: []u8,
        next: std.atomic.Value(usize) = .init(0),

        fn run(w: *@This(), room: []align(std.heap.page_size_min) u8, failed: *?anyerror) void {
            while (true) {
                const i = w.next.fetchAdd(1, .monotonic);
                if (i >= w.pieces.len) return;
                w.one(&w.p.metas[i], w.pieces[i], room) catch |e| {
                    failed.* = e;
                    w.next.store(w.pieces.len, .monotonic); // the others stop at their next tensor
                    return;
                };
            }
        }

        fn one(w: *@This(), m: *align(1) const tfq6.Tfp6TensorMeta, c: Piece, room: []align(std.heap.page_size_min) u8) !void {
            const words = try w.source.words(room, m);
            try tfq6.checkWords(m, words);
            for (0..c.runs) |r| @memcpy(w.out[(c.to + r * c.take) * 4 ..][0 .. c.take * 4], words[(c.from + r * c.every) * 4 ..][0 .. c.take * 4]);
        }
    };
    var most: usize = 0;
    for (p.metas) |*m| most = @max(most, @as(usize, @intCast(m.word_count * 4)));
    const n = @max(1, @min(readers, max_readers, pieces.len));
    const each = std.mem.alignForward(usize, source.room(most), std.heap.page_size_min);
    const rooms = try gpa.alignedAlloc(u8, .fromByteUnits(std.heap.page_size_min), n * each);
    defer gpa.free(rooms);
    var w: Work = .{ .p = p, .source = source, .pieces = pieces, .out = out };
    var threads: [max_readers]?std.Thread = @splat(null);
    var failed: [max_readers]?anyerror = @splat(null);
    // a thread that does not start leaves its tensors to the others
    for (1..n) |t| threads[t] = std.Thread.spawn(.{}, Work.run, .{ &w, @as([]align(std.heap.page_size_min) u8, @alignCast(rooms[t * each ..][0..each])), &failed[t] }) catch null;
    w.run(rooms[0..each], &failed[0]);
    for (threads[1..n]) |t| if (t) |x| x.join();
    for (failed[0..n]) |f| if (f) |e| return e;
}

const Lists = struct {
    pieces: []Piece, // one a tensor, empty for a tensor no expert has
    words: usize = 0,
    scales: std.ArrayList(u16) = .empty,
    susv: std.ArrayList(u16) = .empty,

    fn deinit(l: *Lists, gpa: std.mem.Allocator) void {
        gpa.free(l.pieces);
        l.scales.deinit(gpa);
        l.susv.deinit(gpa);
    }

    fn put(comptime T: type, gpa: std.mem.Allocator, to: *std.ArrayList(T), v: []align(1) const T) !void {
        @memcpy(try to.addManyAsSlice(gpa, v.len), v);
    }

    fn at32(len: usize) !u32 {
        return std.math.cast(u32, len) orelse error.Tfq6Overflow;
    }

    /// `runs` runs of `take` blocks of expert `e`'s `name`, one every `every` from `from`; gives (word, scale) offsets.
    fn part(l: *Lists, gpa: std.mem.Allocator, p: tfq6.Tfp6Shard, e: usize, name: []const u8, from: usize, take: usize, every: usize, runs: usize) !struct { u64, u32 } {
        var buf: [32]u8 = undefined;
        const want = std.fmt.bufPrint(&buf, "e{d:0>3}.{s}", .{ e, name }) catch return error.InvalidTfq6Shard;
        const i = for (p.metas, 0..) |*m, i| {
            if (std.mem.eql(u8, m.nameSlice(), want)) break i;
        } else return error.InvalidTfq6Shard;
        const m = &p.metas[i];
        const bw: usize = (try tfq6.rateSpec(m.rate_x2)).block128Words();
        const at: struct { u64, u32 } = .{ l.words, try at32(l.scales.items.len) };
        l.pieces[i] = .{ .from = from * bw, .take = take * bw, .every = every * bw, .runs = runs, .to = l.words };
        l.words += runs * take * bw;
        for (0..runs) |r| try put(u16, gpa, &l.scales, p.scales[m.sc_off + from + r * every ..][0..take]);
        return at;
    }

    fn halves(l: *Lists, gpa: std.mem.Allocator, v: []align(1) const u16) !u32 {
        const at = try at32(l.susv.items.len);
        try put(u16, gpa, &l.susv, v);
        return at;
    }
};

/// Every expert of a shard whose layout is valid, cut to width [lo, lo + len) of `inter`; its words are checked here.
pub fn compact(gpa: std.mem.Allocator, p: tfq6.Tfp6Shard, source: anytype, readers: usize, experts: u32, dims: u32, inter: u32, lo: u32, len: u32) !moe.CompactedMoeSlice {
    if (len == 0 or lo % 128 != 0 or len % 128 != 0 or @as(u64, lo) + len > inter) return error.InvalidTfq6Geometry;
    const full = try moe.buildMoeMetas(gpa, p, experts, dims, inter, 0, experts);
    defer gpa.free(full);
    const a8 = try flags.uniformMoe("MoE metadata", p.metas);
    var l: Lists = .{ .pieces = try gpa.alloc(Piece, p.metas.len) };
    defer l.deinit(gpa);
    @memset(l.pieces, .{});
    const metas = try gpa.alloc(tfq6.ExpertMeta, experts);
    errdefer gpa.free(metas);
    const r0: usize = lo / 128;
    const nr: usize = len / 128;
    const in_blocks: usize = dims / 128; // gate and up columns, down rows: a rank keeps whole rows of the first two
    const out_blocks: usize = inter / 128; // gate and up rows, down columns: and columns of every row of the third
    for (full, metas, 0..) |em, *nm, e| {
        nm.* = em;
        if (em.hasGate()) {
            nm.gate_word_off, nm.gate_sc_off = try l.part(gpa, p, e, "gate", r0 * in_blocks, nr * in_blocks, 0, 1);
            if (em.flags & 1 != 0) nm.gate_su_off = try l.halves(gpa, p.su_sv[em.gate_su_off..][0..dims]);
            if (em.flags & 2 != 0) nm.gate_sv_off = try l.halves(gpa, p.su_sv[em.gate_sv_off + lo ..][0..len]);
        }
        nm.up_word_off, nm.up_sc_off = try l.part(gpa, p, e, "up", r0 * in_blocks, nr * in_blocks, 0, 1);
        // gate and up may share one S_u (shared groups); keep the alias
        const shared_su = em.hasGate() and em.flags & 1 != 0 and em.flags & 4 != 0 and em.gate_su_off == em.up_su_off;
        if (em.flags & 4 != 0) nm.up_su_off = if (shared_su) nm.gate_su_off else try l.halves(gpa, p.su_sv[em.up_su_off..][0..dims]);
        if (em.flags & 8 != 0) nm.up_sv_off = try l.halves(gpa, p.su_sv[em.up_sv_off + lo ..][0..len]);
        nm.down_word_off, nm.down_sc_off = try l.part(gpa, p, e, "down", r0, nr, out_blocks, in_blocks);
        if (em.flags & 16 != 0) nm.down_su_off = try l.halves(gpa, p.su_sv[em.down_su_off + lo ..][0..len]);
        if (em.flags & 32 != 0) nm.down_sv_off = try l.halves(gpa, p.su_sv[em.down_sv_off..][0..dims]);
    }
    const words = try gpa.alloc(u8, l.words * 4);
    errdefer gpa.free(words);
    try read(gpa, p, source, readers, l.pieces, words);
    const scales = try gpa.dupe(u8, std.mem.sliceAsBytes(l.scales.items));
    errdefer gpa.free(scales);
    const su_sv = try gpa.dupe(u8, std.mem.sliceAsBytes(l.susv.items));
    return .{ .words = words, .scales = scales, .su_sv = su_sv, .metas = metas, .has_gate = full[0].hasGate(), .prefers_a8 = a8 };
}

/// Upload one layer's shard bytes cut to width [lo, lo + len): the rank holds every expert, `len` wide.
pub fn upload(gpa: std.mem.Allocator, d: *const Driver, path: []const u8, bytes: []const u8, experts: u32, dims: u32, inter: u32, lo: u32, len: u32) !moe.OwnedMoeLayer {
    const p = try tfq6.validateTfp6Layout(bytes);
    return uploadFrom(gpa, d, path, p, Held{ .shard = p }, 1, experts, dims, inter, lo, len);
}

/// As `upload`, the words from `source` on up to `readers` threads (compact) and the rest from `p`, its layout valid.
pub fn uploadFrom(gpa: std.mem.Allocator, d: *const Driver, path: []const u8, p: tfq6.Tfp6Shard, source: anytype, readers: usize, experts: u32, dims: u32, inter: u32, lo: u32, len: u32) !moe.OwnedMoeLayer {
    const has_gate = try moe.shardHasGate(p, experts);
    try flags.validateMoeBackend(path, p.metas, try flags.uniformMoe(path, p.metas), has_gate, experts);
    var c = try compact(gpa, p, source, readers, experts, dims, inter, lo, len);
    defer c.deinit(gpa);
    var w = try DeviceBuffer.fromHost(d, c.words);
    errdefer w.free();
    var sc = try DeviceBuffer.fromHost(d, c.scales);
    errdefer sc.free();
    var susv: ?DeviceBuffer = if (c.su_sv.len > 0) try DeviceBuffer.fromHost(d, c.su_sv) else null;
    errdefer if (susv) |*b| b.free();
    var m = try DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(c.metas));
    errdefer m.free();
    return .{
        .layer = .{
            .words = w.ptr,
            .scales = sc.ptr,
            .su_sv = if (susv) |b| b.ptr else 0,
            .metas = m.ptr,
            .dims = dims,
            .inter = len,
            .experts = experts,
            .total_experts = experts,
            .has_gate = c.has_gate,
            .prefers_a8 = c.prefers_a8,
        },
        .words = w,
        .scales = sc,
        .su_sv = susv,
        .metas = m,
        .bytes = w.len + sc.len + (if (susv) |b| b.len else 0) + m.len,
    };
}
