//! GLM-5.4 beside its MXFP8 release: a layer's own matrices from its 6-bit TFQ v6 shard, proj_LNN.tffp6.
const std = @import("std");
const cuda = @import("cuda");
const cfg = @import("config.zig");
const formats = @import("cuda_formats.zig");
const mlp = @import("cuda_mlp.zig");
const projection = @import("cuda_proj.zig");
const share_ = @import("cuda_shard.zig");
const experts = @import("cuda_tfq6.zig");
const Source = experts.Source;
const tfq6 = cuda.tfq3_format.tfq6;
const block = @import("cuda_oproj.zig").block;
const quiet = @import("builtin").is_test;

/// The matrices a shard may hold, by the checkpoint's names after the layer's; kv_b's two halves are its own.
const known = [_][]const u8{
    "self_attn.q_a_proj",           "self_attn.kv_a_proj_with_mqa", "self_attn.q_b_proj",           "self_attn.kv_b_proj.keys",
    "self_attn.kv_b_proj.values",   "self_attn.o_proj",             "self_attn.indexer.wq_b",       "mlp.gate_proj",
    "mlp.up_proj",                  "mlp.down_proj",                "mlp.shared_experts.gate_proj", "mlp.shared_experts.up_proj",
    "mlp.shared_experts.down_proj",
};

/// Whether `name` is the checkpoint's `layers.{layer}.{rel}`, with or without a prefix.
fn named(name: []const u8, layer: u32, rel: []const u8) bool {
    var want: [96]u8 = undefined;
    const end = std.fmt.bufPrint(&want, "layers.{d}.{s}", .{ layer, rel }) catch return false;
    return std.mem.endsWith(u8, name, end) and (name.len == end.len or name[name.len - end.len - 1] == '.');
}

/// The shard of the layer being loaded, mapped until the next layer's: its words are checked as they are cut.
pub const Shard = struct {
    layer: ?u32 = null,
    io: std.Io = undefined,
    file: std.Io.File = undefined,
    map: ?std.Io.File.MemoryMap = null, // null: this layer has no shard
    parsed: tfq6.Tfp6Shard = undefined,

    /// Turns to layer `i`'s shard in `from`; whether it has one.
    fn turn(s: *Shard, gpa: std.mem.Allocator, from: Source, i: u32) !bool {
        if (s.layer == i) return s.map != null;
        s.close();
        var name: [32]u8 = undefined;
        const path = try std.fs.path.join(gpa, &.{ from.dir, try std.fmt.bufPrint(&name, "proj_L{d:0>2}.tffp6", .{i}) });
        defer gpa.free(path);
        s.io = from.io;
        s.file = std.Io.Dir.cwd().openFile(from.io, path, .{}) catch |e| {
            if (e != error.FileNotFound) return e;
            s.layer = i;
            return false;
        };
        errdefer s.file.close(from.io);
        const len = std.math.cast(usize, (try s.file.stat(from.io)).size) orelse return error.InvalidTfq6Shard;
        if (len == 0) return error.InvalidTfq6Shard; // a map of no bytes fails without a name
        var map = try std.Io.File.MemoryMap.create(from.io, s.file, .{ .len = len, .protection = .{ .read = true, .write = false }, .populate = false });
        errdefer map.destroy(from.io);
        s.parsed = try tfq6.validateTfp6Layout(map.memory);
        for (s.parsed.metas) |*m| for (known) |rel| {
            if (named(m.nameSlice(), i, rel)) break;
        } else {
            if (!quiet) std.log.err("proj_L{d:0>2}.tffp6 holds {s}, which is no matrix layer {d} reads from it", .{ i, m.nameSlice(), i });
            return error.InvalidTfq6Shard;
        };
        s.map = map;
        s.layer = i;
        return true;
    }

    pub fn close(s: *Shard) void {
        if (s.map) |*m| {
            m.destroy(s.io);
            s.file.close(s.io);
        }
        s.map = null;
        s.layer = null;
    }

    /// The one matrix stored under the checkpoint's name `layers.{layer}.{rel}`, with or without a prefix.
    fn find(s: *const Shard, rel: []const u8) !?*align(1) const tfq6.Tfp6TensorMeta {
        var got: ?*align(1) const tfq6.Tfp6TensorMeta = null;
        for (s.parsed.metas) |*m| {
            if (!named(m.nameSlice(), s.layer.?, rel)) continue;
            if (got != null) return error.InvalidTfq6Shard; // two prefixes
            got = m;
        }
        return got;
    }
};

/// Blocks of 128 that hold elements [lo, hi) of `total`; the cut starts on a block and ends on one or at the axis end.
fn blocks(at: ?[2]usize, total: usize) ![3]usize {
    const lo, const hi = at orelse .{ 0, total };
    if (lo >= hi or hi > total or lo % 128 != 0 or (hi % 128 != 0 and hi != total)) return error.InvalidTfq6Geometry;
    return .{ lo / 128, (hi + 127) / 128, hi - lo };
}

/// Blocks [cols.lo, cols.hi) of block rows [rows.lo, rows.hi), `size` bytes each, onto `out`.
fn gather(gpa: std.mem.Allocator, out: *std.ArrayList(u8), from: []const u8, size: usize, across: usize, rows: [3]usize, cols: [3]usize) !void {
    for (rows[0]..rows[1]) |r| try out.appendSlice(gpa, from[(r * across + cols[0]) * size .. (r * across + cols[1]) * size]);
}

/// Whether layer `i` has a shard with all of `rels`; one that holds only some of them is refused.
fn holds(L: anytype, i: u32, rels: []const []const u8) !bool {
    const from: Source = L.tfq6 orelse return false;
    if (!experts.halves(&L.w.config) or !try L.mats.turn(L.gpa, from, i)) return false;
    var held: usize = 0;
    var lacks: []const u8 = "";
    for (rels) |rel| {
        if (try L.mats.find(rel) != null) held += 1 else lacks = rel;
    }
    if (held == 0 or held == rels.len) return held > 0;
    if (!quiet) std.log.err("layer {d}: proj_L{d:0>2}.tffp6 lacks {s}, which goes with another matrix it holds", .{ i, i, lacks });
    return error.MissingTfq6Shard;
}

/// The release's tensor `rel` of the same layer has `m`'s rows and columns, or `m` is refused by its name.
fn asReleased(L: anytype, rel: []const u8, m: *align(1) const tfq6.Tfp6TensorMeta) !void {
    const t = try L.get("layers.{d}.{s}.weight", .{ L.mats.layer.?, rel });
    if (t.rank == 2 and t.shape[0] == m.origR() and t.shape[1] == m.origC()) return;
    if (!quiet) std.log.err("{s}: {d} by {d} in its TFQ v6 shard, {any} in the release", .{ m.nameSlice(), m.origR(), m.origC(), t.shape[0..t.rank] });
    return error.InvalidTfq6Geometry;
}

/// Matrix `q.rel` cut as `q` onto the device under `name`: it takes FP16 inputs, also from a shard marked A8.
fn one(L: anytype, s: *const Shard, q: formats.Part, comptime name: []const u8) !cuda.tfq6.DenseWeight {
    const i = s.layer.?;
    const m = (try s.find(q.rel)).?;
    if (m.rate_x2 != 12 or !m.hasSu() or !m.hasSv()) return error.InvalidTfq6Geometry;
    try asReleased(L, q.rel, m);
    const rows = try blocks(q.rows, m.origR());
    const cols = try blocks(q.cols, m.origC());
    const across = m.c / 128;
    const words = std.mem.sliceAsBytes(s.parsed.tensorWords(m));
    try tfq6.checkWords(m, words);
    try gather(L.gpa, &L.host, words, block, across, rows, cols);
    const d_words = try L.put(name ++ ".words", .{i});
    try gather(L.gpa, &L.host, std.mem.sliceAsBytes(s.parsed.tensorScales(m)), 2, across, rows, cols);
    const d_scales = try L.put(name ++ ".scales", .{i});
    try L.host.appendSlice(L.gpa, std.mem.sliceAsBytes(s.parsed.su_sv[m.su_off..][cols[0] * 128 .. cols[1] * 128]));
    const su = try L.put(name ++ ".su", .{i});
    try L.host.appendSlice(L.gpa, std.mem.sliceAsBytes(s.parsed.su_sv[m.sv_off..][rows[0] * 128 .. rows[1] * 128]));
    const sv = try L.put(name ++ ".sv", .{i});
    return .{ .words = d_words, .scales = d_scales, .su = su, .sv = sv, .n = @intCast((rows[1] - rows[0]) * 128), .k = @intCast((cols[1] - cols[0]) * 128), .orig_n = @intCast(rows[2]), .orig_k = @intCast(cols[2]), .rate_x2 = 12, .flags = m.flags & ~tfq6.flag_a8_hadamard };
}

/// Layer `i`'s `parts` as `name` from its shard, one matrix or two stacked; null where the checkpoint keeps them.
pub fn cut(L: anytype, i: u32, parts: []const formats.Part, comptime name: []const u8) !?projection.Proj {
    if (!@hasField(std.meta.Child(@TypeOf(L)), "mats")) return null; // another loader's
    if (parts.len == 0 or parts.len > 2) return null;
    const rels = [2][]const u8{ parts[0].rel, parts[parts.len - 1].rel };
    if (!try holds(L, i, rels[0..parts.len])) return null;
    const first = try one(L, &L.mats, parts[0], name ++ ".tfq6");
    if (parts.len == 1) return .{ .tfq6 = first };
    return .{ .tfq6_pair = .{ first, try one(L, &L.mats, parts[1], name ++ ".tfq6.second") } };
}

/// Layer `i`'s kv_b for heads `h`: `keys` as [latent][heads][q_nope in blocks], `values` as [heads][v][latent].
pub fn headed(L: anytype, i: u32, h: share_.Span) !?[2]cuda.tfq6_f16.Heads {
    if (!@hasField(std.meta.Child(@TypeOf(L)), "mats")) return null; // another loader's
    const halves = [2][]const u8{ "self_attn.kv_b_proj.keys", "self_attn.kv_b_proj.values" };
    if (!try holds(L, i, &halves)) return null;
    const c = &L.w.config;
    const keys = (try L.mats.find(halves[0])).?;
    const values = (try L.mats.find(halves[1])).?;
    const wide = std.mem.alignForward(usize, c.nope, 128);
    if (c.v_dim % 128 != 0) return error.InvalidTfq6Geometry;
    for ([_]*align(1) const tfq6.Tfp6TensorMeta{ keys, values }, [_][2]usize{ .{ c.kv_lora, c.mla_heads * wide }, .{ c.mla_heads * c.v_dim, c.kv_lora } }) |m, z|
        if (m.r != z[0] or m.c != z[1] or m.origR() != z[0] or m.origC() != z[1]) return error.InvalidTfq6Geometry;
    const all: [3]usize = .{ 0, c.kv_lora / 128, 0 };
    return .{
        try perHead(L, keys, "layers.{d}.dsa.absorb.keys", h, wide, all, null, .{ .n = @intCast(c.kv_lora), .k = @intCast(wide), .orig_k = @intCast(c.nope), .su_head = @intCast(wide), .sv_head = 0 }),
        try perHead(L, values, "layers.{d}.dsa.absorb.values", h, c.v_dim, null, all, .{ .n = @intCast(c.v_dim), .k = @intCast(c.kv_lora), .orig_k = @intCast(c.kv_lora), .su_head = 0, .sv_head = @intCast(c.v_dim) }),
    };
}

/// A head in a matrix of heads side by side: its blocks' shape, and how far its vectors lie from the last one's.
const Cut = struct { n: u32, k: u32, orig_k: u32, su_head: u32, sv_head: u32 };

/// `m`'s blocks for heads `h`, each `step` wide along the axis whose blocks are null, head by head onto the device.
fn perHead(L: anytype, m: *align(1) const tfq6.Tfp6TensorMeta, comptime name: []const u8, h: share_.Span, step: usize, rows: ?[3]usize, cols: ?[3]usize, w: Cut) !cuda.tfq6_f16.Heads {
    if (m.rate_x2 != 12 or !m.hasSu() or !m.hasSv()) return error.InvalidTfq6Geometry;
    const s = &L.mats;
    const words = std.mem.sliceAsBytes(s.parsed.tensorWords(m));
    try tfq6.checkWords(m, words);
    var at: [2]u64 = undefined;
    inline for (.{ words, std.mem.sliceAsBytes(s.parsed.tensorScales(m)) }, .{ block, 2 }, .{ ".words", ".scales" }, 0..) |from, size, part, q| {
        for (h.lo..h.hi) |head| {
            const own = [3]usize{ head * step / 128, (head + 1) * step / 128, 0 };
            try gather(L.gpa, &L.host, from, size, m.c / 128, rows orelse own, cols orelse own);
        }
        at[q] = try L.put(name ++ part, .{s.layer.?});
    }
    const su = s.parsed.su_sv[m.su_off..][0..m.c];
    try L.host.appendSlice(L.gpa, std.mem.sliceAsBytes(if (w.su_head == 0) su else su[h.lo * step .. h.hi * step]));
    const d_su = try L.put(name ++ ".su", .{s.layer.?});
    const sv = s.parsed.su_sv[m.sv_off..][0..m.r];
    try L.host.appendSlice(L.gpa, std.mem.sliceAsBytes(if (w.sv_head == 0) sv else sv[h.lo * step .. h.hi * step]));
    return .{ .words = at[0], .scales = at[1], .su = d_su, .sv = try L.put(name ++ ".sv", .{s.layer.?}), .n = w.n, .k = w.k, .orig_k = w.orig_k, .su_head = w.su_head, .sv_head = w.sv_head };
}

/// Dense layer `i` from its shard: gate and up by the rank's rows, down by its columns; null where it has none.
pub fn dense(L: anytype, i: u32) !?mlp.Layer {
    if (!try holds(L, i, &.{ "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj" })) return null;
    const c = &L.w.config;
    const s = L.w.share.dense;
    const gu = (try cut(L, i, &.{ .{ .rel = "mlp.gate_proj", .rows = .{ s.lo, s.hi } }, .{ .rel = "mlp.up_proj", .rows = .{ s.lo, s.hi } } }, "layers.{d}.mlp.gu")).?;
    const down = (try cut(L, i, &.{.{ .rel = "mlp.down_proj", .cols = .{ s.lo, s.hi } }}, "layers.{d}.mlp.down")).?;
    return .{ .w = .{ .tfq6 = .{ .gu = gu.tfq6_pair, .down = down.tfq6 } }, .width = s.len(), .dims = c.hidden, .limit = c.swiglu_limit };
}

/// Whether `dir` holds any layer's shard.
fn has(io: std.Io, dir: []const u8) !bool {
    var d = try std.Io.Dir.cwd().openDir(io, dir, .{ .iterate = true });
    defer d.close(io);
    var it = d.iterate();
    while (try it.next(io)) |e| if (std.mem.startsWith(u8, e.name, "proj_L") and std.mem.endsWith(u8, e.name, ".tffp6")) return true;
    return false;
}

/// Whether to read shards: a folder with some is refused where its experts take other inputs than these matrices do.
fn wanted(io: std.Io, dir: []const u8, c: *const cfg.Config) !bool {
    if (!try has(io, dir)) return false;
    if (experts.halves(c)) return true;
    if (!quiet) std.log.err("{s} holds proj_L*.tffp6, which only GLM-5.4 beside its MXFP8 release reads", .{dir});
    return error.ProjectionsNeedMxfp8Release;
}

/// Room for the widest matrix a rank cuts from its shards, when `dir` has any: refused where nothing would read them.
pub fn reserve(k: *cuda.tfq6.Kernels, io: std.Io, dir: []const u8, c: *const cfg.Config, share: share_.Share) !void {
    if (!try wanted(io, dir, c)) return;
    try cuda.tfq6_f16.reserve(k, @max(c.hidden, share.mla.len() * c.v_dim, c.q_lora, share.dense.len(), share.shared.len()));
}

/// A shard of the named matrices, rows by columns as in the checkpoint: words, scales and vectors tell their place.
fn shardOf(a: std.mem.Allocator, names: []const []const u8, all: []const [2]u32) ![]u8 {
    const sizes = all[0..names.len];
    const metas = try a.alloc(tfq6.Tfp6TensorMeta, names.len);
    var words: u64 = 0;
    var scales: u32 = 0;
    var halves: u32 = 0;
    for (metas, names, sizes) |*m, name, z| {
        m.* = std.mem.zeroes(tfq6.Tfp6TensorMeta);
        @memcpy(m.name[0..name.len], name);
        m.orig_r, m.orig_c = z;
        m.r, m.c = .{ std.mem.alignForward(u32, z[0], 128), std.mem.alignForward(u32, z[1], 128) };
        m.rate_x2 = 12;
        m.flags = tfq6.flag_has_su | tfq6.flag_has_sv | tfq6.flag_a8_hadamard;
        m.word_off, m.word_count = .{ words, try tfq6.tensorU32Words(m.r, m.c, 12) };
        m.sc_off, m.su_off, m.sv_off = .{ scales, halves, halves + m.c };
        words += m.word_count;
        scales += @intCast(tfq6.matScales(m.r, m.c));
        halves += m.c + m.r;
    }
    const at = tfq6.align_16k; // the scales, the vectors and the words each start on one
    const out = try a.alloc(u8, @intCast(tfq6.alignUp16k(3 * at + words * 4)));
    @memset(out, 0);
    for (std.mem.bytesAsSlice(u32, out[3 * at ..][0..@intCast(words * 4)]), 0..) |*v, i| v.* = @intCast(i / (block / 4));
    for (std.mem.bytesAsSlice(u16, out[at..][0 .. scales * 2]), 0..) |*v, i| v.* = @intCast(i);
    for (std.mem.bytesAsSlice(u16, out[2 * at ..][0 .. halves * 2]), 0..) |*v, i| v.* = @intCast(i);
    for (metas) |*m| m.weight_xxh64 = std.hash.XxHash64.hash(0, out[@intCast(3 * at + m.word_off * 4)..][0..@intCast(m.word_count * 4)]);
    const h: tfq6.Tfp6Header = .{ .magic = tfq6.magic_tfp6, .version = tfq6.format_version, .num_tensors = @intCast(names.len), .flags = tfq6.flag_a8_hadamard, .off_meta = 64, .off_scales = at, .off_su_sv = 2 * at, .off_weights = 3 * at, .total_scale_halfs = scales, .total_weight_words = words };
    @memcpy(out[0..64], std.mem.asBytes(&h));
    @memcpy(out[64..][0 .. metas.len * 128], std.mem.sliceAsBytes(metas));
    return out;
}

/// The checks' loader: what it puts on the device, and the release's shapes, those of `sizes` by the order of `rels`.
const Mock = struct {
    gpa: std.mem.Allocator,
    tfq6: ?Source,
    mats: Shard = .{},
    w: struct { config: cfg.Config, share: struct { dense: share_.Span } = .{ .dense = .{ .lo = 0, .hi = 128 } } },
    rels: []const []const u8 = &.{},
    sizes: []const [2]u32 = &.{},
    host: std.ArrayList(u8) = .empty,
    puts: std.ArrayList([]const u8) = .empty,

    fn put(L: *Mock, comptime _: []const u8, _: anytype) !u64 {
        try L.puts.append(L.gpa, try L.gpa.dupe(u8, L.host.items));
        L.host.clearRetainingCapacity();
        return L.puts.items.len - 1;
    }
    fn get(L: *Mock, comptime _: []const u8, args: anytype) !struct { rank: u8, shape: [5]usize } {
        for (L.rels, L.sizes) |rel, z| if (std.mem.eql(u8, rel, args[1])) return .{ .rank = 2, .shape = .{ z[0], z[1], 0, 0, 0 } };
        return error.MissingTensor;
    }
    fn at(L: *Mock, which: u64, comptime T: type, byte: usize) T {
        return std.mem.readInt(T, L.puts.items[@intCast(which)][byte..][0..@sizeOf(T)], .little);
    }
};

test "GLM TFQ6: a layer's projections come from its shard, cut to a rank's blocks, and stay the checkpoint's where it has none" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    var L: Mock = .{ .gpa = a, .tfq6 = .{ .io = io, .dir = dir }, .w = .{ .config = .{ .layers = 3, .loop = .{ .prelude = 1, .body = 1, .coda = 1, .mxfp8 = true } } }, .rels = &.{ "self_attn.q_a_proj", "self_attn.kv_a_proj_with_mqa", "self_attn.o_proj" }, .sizes = &.{ .{ 256, 384 }, .{ 72, 384 }, .{ 256, 512 } } };
    defer L.mats.close();
    const pair = [_]formats.Part{ .{ .rel = "self_attn.q_a_proj", .rows = .{ 128, 256 } }, .{ .rel = "self_attn.kv_a_proj_with_mqa", .rows = .{ 0, 72 } } };
    try std.testing.expect(!try has(io, dir));
    try std.testing.expectEqual(null, try cut(&L, 1, &pair, "layers.{d}.dsa.proj"));
    const names = [_][]const u8{ "model.layers.1.self_attn.q_a_proj", "model.layers.1.self_attn.kv_a_proj_with_mqa", "model.layers.1.self_attn.o_proj" };
    try tmp.dir.writeFile(io, .{ .sub_path = "proj_L01.tffp6", .data = try shardOf(a, &names, L.sizes) });
    try std.testing.expect(try has(io, dir));
    L.mats.close(); // a layer once found without a shard is not looked for again
    const two = (try cut(&L, 1, &pair, "layers.{d}.dsa.proj")).?.tfq6_pair;
    try std.testing.expectEqual([4]u32{ 128, 128, 72, 384 }, [4]u32{ two[0].n, two[0].effN(), two[1].effN(), two[1].effK() });
    try std.testing.expectEqual([4]u16{ 3, 3, 0, 384 + 128 }, [4]u16{ L.at(two[0].words, u16, 0), L.at(two[0].scales, u16, 0), L.at(two[0].su, u16, 0), L.at(two[0].sv, u16, 0) });
    try std.testing.expectEqual([2]usize{ 3 * block, 256 * 3 }, [2]usize{ L.puts.items[@intCast(two[0].words)].len, L.puts.items[@intCast(two[0].su)].len });
    try std.testing.expect(!two[0].prefersA8() and !two[1].prefersA8());
    const o = (try cut(&L, 1, &.{.{ .rel = "self_attn.o_proj", .cols = .{ 128, 384 } }}, "layers.{d}.dsa.o")).?.tfq6;
    try std.testing.expectEqual([4]u32{ 256, 256, 256, 256 }, [4]u32{ o.n, o.k, o.orig_n, o.orig_k });
    try std.testing.expectEqual([2]u16{ 9 + 1, 9 + 1 }, [2]u16{ L.at(o.words, u16, 0), L.at(o.scales, u16, 0) });
    const second = L.puts.items[@intCast(o.scales)][4..6]; // the next row of blocks, past the two a rank leaves
    try std.testing.expectEqual(@as(u16, 9 + 5), std.mem.readInt(u16, second[0..2], .little));
    try std.testing.expectEqual(null, try cut(&L, 1, &.{.{ .rel = "self_attn.q_b_proj" }}, "layers.{d}.dsa.q_b"));
    try std.testing.expectError(error.MissingTfq6Shard, cut(&L, 1, &.{ pair[0], .{ .rel = "self_attn.q_b_proj" } }, "layers.{d}.dsa.proj"));
    for ([_][2]usize{ .{ 64, 256 }, .{ 0, 64 }, .{ 128, 384 }, .{ 128, 128 } }) |r| try std.testing.expectError(error.InvalidTfq6Geometry, cut(&L, 1, &.{.{ .rel = "self_attn.o_proj", .rows = r }}, "layers.{d}.dsa.o"));
    L.sizes = &.{ .{ 256, 384 }, .{ 72, 384 }, .{ 256, 640 } }; // the release's own o_proj is wider
    try std.testing.expectError(error.InvalidTfq6Geometry, cut(&L, 1, &.{.{ .rel = "self_attn.o_proj" }}, "layers.{d}.dsa.o"));
    try std.testing.expectEqual(null, try cut(&L, 2, &pair, "layers.{d}.dsa.proj"));
    try std.testing.expect(try wanted(io, dir, &L.w.config));
    for ([_]cfg.Config{ .{ .layers = 3 }, .{ .layers = 3, .loop = .{ .prelude = 1, .body = 1, .coda = 1 } } }) |c| { // GLM-5.3, and GLM-5.4's BF16 release
        L.w.config = c;
        try std.testing.expectError(error.ProjectionsNeedMxfp8Release, wanted(io, dir, &c));
        try std.testing.expectEqual(null, try cut(&L, 1, &pair, "layers.{d}.dsa.proj"));
    }
}

test "GLM TFQ6: a shard holds its layer's matrices alone, each once, and those that go together all or none" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    var L: Mock = .{ .gpa = a, .tfq6 = .{ .io = io, .dir = dir }, .w = .{ .config = .{ .layers = 2, .mla_heads = 4, .nope = 192, .v_dim = 256, .kv_lora = 512, .loop = .{ .prelude = 1, .body = 1, .coda = 1, .mxfp8 = true } } } };
    defer L.mats.close();
    const o = [_]formats.Part{.{ .rel = "self_attn.o_proj" }};
    const bad = error.InvalidTfq6Shard;
    const Case = struct { names: []const []const u8, o: ?anyerror = null, dense: ?anyerror = null, kv_b: ?anyerror = null };
    for ([_]Case{
        .{ .names = &.{"model.sublayers.1.self_attn.o_proj"}, .o = bad, .dense = bad, .kv_b = bad }, // another name's end
        .{ .names = &.{"layers.11.self_attn.o_proj"}, .o = bad, .dense = bad, .kv_b = bad }, // another layer's
        .{ .names = &.{ "layers.1.self_attn.o_proj", "layers.1.self_attn.o_proj.weight" }, .o = bad, .dense = bad, .kv_b = bad },
        .{ .names = &.{"layers.1.self_attn.kv_b_proj"}, .o = bad, .dense = bad, .kv_b = bad }, // kv_b whole
        .{ .names = &.{ "layers.1.self_attn.o_proj", "model.layers.1.self_attn.o_proj" }, .o = error.InvalidTfq6Shard },
        .{ .names = &.{"layers.1.mlp.down_proj"}, .dense = error.MissingTfq6Shard },
        .{ .names = &.{ "layers.1.mlp.gate_proj", "layers.1.mlp.up_proj" }, .dense = error.MissingTfq6Shard },
        .{ .names = &.{"layers.1.self_attn.kv_b_proj.keys"}, .kv_b = error.MissingTfq6Shard },
        .{ .names = &.{"layers.1.self_attn.kv_b_proj.values"}, .kv_b = error.MissingTfq6Shard },
    }) |x| {
        L.mats.close();
        try tmp.dir.writeFile(io, .{ .sub_path = "proj_L01.tffp6", .data = try shardOf(a, x.names, &@as([2][2]u32, @splat(.{ 128, 128 }))) });
        if (x.o) |e| try std.testing.expectError(e, cut(&L, 1, &o, "layers.{d}.dsa.o")) else try std.testing.expectEqual(null, try cut(&L, 1, &o, "layers.{d}.dsa.o"));
        if (x.dense) |e| try std.testing.expectError(e, dense(&L, 1)) else try std.testing.expect(try dense(&L, 1) == null);
        if (x.kv_b) |e| try std.testing.expectError(e, headed(&L, 1, .{ .lo = 0, .hi = 4 })) else try std.testing.expect(try headed(&L, 1, .{ .lo = 0, .hi = 4 }) == null);
    }
}

test "GLM TFQ6: kv_b's heads come from its shard, each head's blocks together, with the vectors that are its own" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    var L: Mock = .{ .gpa = a, .tfq6 = .{ .io = io, .dir = dir }, .w = .{ .config = .{ .layers = 2, .mla_heads = 4, .nope = 192, .v_dim = 256, .kv_lora = 512, .loop = .{ .prelude = 1, .body = 1, .coda = 1, .mxfp8 = true } } } };
    defer L.mats.close();
    const keys = "model.layers.1.self_attn.kv_b_proj.keys";
    const values = "model.layers.1.self_attn.kv_b_proj.values";
    try tmp.dir.writeFile(io, .{ .sub_path = "proj_L01.tffp6", .data = try shardOf(a, &.{ keys, values }, &.{ .{ 512, 1024 }, .{ 1024, 512 } }) });
    const h: share_.Span = .{ .lo = 1, .hi = 3 };
    const k, const v = (try headed(&L, 1, h)).?;
    try std.testing.expectEqual([5]u32{ 512, 256, 192, 256, 0 }, [5]u32{ k.n, k.k, k.orig_k, k.su_head, k.sv_head });
    try std.testing.expectEqual([5]u32{ 256, 512, 512, 0, 256 }, [5]u32{ v.n, v.k, v.orig_k, v.su_head, v.sv_head });
    for ([_]u32{ 2, 3, 10, 11, 18, 19, 26, 27, 4, 5, 12, 13, 20, 21, 28, 29 }, 0..) |want, i| { // keys: a head is two columns of blocks
        try std.testing.expectEqual(want, L.at(k.words, u32, i * block));
        try std.testing.expectEqual(@as(u16, @intCast(want)), L.at(k.scales, u16, i * 2));
    }
    for (0..16) |i| try std.testing.expectEqual(@as(u32, @intCast(32 + 8 + i)), L.at(v.words, u32, i * block)); // values, past the keys' 32: a head is two rows
    try std.testing.expectEqual([2]usize{ 2 * 256 * 2, 512 * 2 }, [2]usize{ L.puts.items[@intCast(k.su)].len, L.puts.items[@intCast(k.sv)].len });
    try std.testing.expectEqual([2]usize{ 512 * 2, 2 * 256 * 2 }, [2]usize{ L.puts.items[@intCast(v.su)].len, L.puts.items[@intCast(v.sv)].len });
    try std.testing.expectEqual([2]u16{ 256, 1024 }, [2]u16{ L.at(k.su, u16, 0), L.at(k.sv, u16, 0) });
    try std.testing.expectEqual([2]u16{ 1536, 1536 + 512 + 256 }, [2]u16{ L.at(v.su, u16, 0), L.at(v.sv, u16, 0) });
    L.w.config.v_dim = 128;
    try std.testing.expectError(error.InvalidTfq6Geometry, headed(&L, 1, h));
    L.w.config.v_dim = 256;
    L.mats.close();
    try tmp.dir.writeFile(io, .{ .sub_path = "proj_L01.tffp6", .data = try shardOf(a, &.{ keys, values }, &.{ .{ 512, 960 }, .{ 1024, 512 } }) }); // keys cut short of a head's zeros
    try std.testing.expectError(error.InvalidTfq6Geometry, headed(&L, 1, h));
}
