//! A layer's own projections from its TFQ v6 shard (proj_LNN.tffp6, 6 bits) beside its experts', in a rank's blocks.
const std = @import("std");
const cuda = @import("cuda");
const cfg = @import("config.zig");
const formats = @import("cuda_formats.zig");
const mlp = @import("cuda_mlp.zig");
const projection = @import("cuda_proj.zig");
const share_ = @import("cuda_shard.zig");
const Source = @import("cuda_tfq6.zig").Source;
const tfq6 = cuda.tfq3_format.tfq6;
const block = @import("cuda_oproj.zig").block;
const quiet = @import("builtin").is_test;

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

    /// The matrix stored under the checkpoint's name `layers.{layer}.{rel}`.
    fn find(s: *const Shard, rel: []const u8) !?*align(1) const tfq6.Tfp6TensorMeta {
        var want: [96]u8 = undefined;
        const end = try std.fmt.bufPrint(&want, "layers.{d}.{s}", .{ s.layer.?, rel });
        for (s.parsed.metas) |*m| if (std.mem.endsWith(u8, m.nameSlice(), end)) return m;
        return null;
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

/// Matrix `q.rel` cut as `q` onto the device under `name`; GLM-5.4's take FP16 inputs, also from a shard marked A8.
fn one(L: anytype, s: *const Shard, q: formats.Part, comptime name: []const u8) !cuda.tfq6.DenseWeight {
    const i = s.layer.?;
    const m = (try s.find(q.rel)).?;
    if (m.rate_x2 != 12 or !m.hasSu() or !m.hasSv()) return error.InvalidTfq6Geometry;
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
    const flags = if (L.w.config.loop.body > 0) m.flags & ~tfq6.flag_a8_hadamard else m.flags;
    return .{ .words = d_words, .scales = d_scales, .su = su, .sv = sv, .n = @intCast((rows[1] - rows[0]) * 128), .k = @intCast((cols[1] - cols[0]) * 128), .orig_n = @intCast(rows[2]), .orig_k = @intCast(cols[2]), .rate_x2 = 12, .flags = flags };
}

/// Layer `i`'s `parts` as `name` from its shard, one matrix or two stacked; null where the checkpoint keeps them.
pub fn cut(L: anytype, i: u32, parts: []const formats.Part, comptime name: []const u8) !?projection.Proj {
    if (!@hasField(std.meta.Child(@TypeOf(L)), "mats")) return null;
    const from: Source = L.tfq6 orelse return null;
    if (!try L.mats.turn(L.gpa, from, i)) return null;
    var held: usize = 0;
    for (parts) |q| held += @intFromBool(try L.mats.find(q.rel) != null);
    if (held == 0) return null;
    if (held != parts.len or parts.len > 2) {
        if (!quiet) std.log.err("layer {d}: proj_L{d:0>2}.tffp6 holds {d} of the {d} matrices stacked as " ++ name, .{ i, i, held, parts.len, i });
        return error.MissingTfq6Shard;
    }
    const first = try one(L, &L.mats, parts[0], name ++ ".tfq6");
    if (parts.len == 1) return .{ .tfq6 = first };
    return .{ .tfq6_pair = .{ first, try one(L, &L.mats, parts[1], name ++ ".tfq6.second") } };
}

/// Dense layer `i` from its shard: gate and up by the rank's rows, down by its columns; null where it has none.
pub fn dense(L: anytype, i: u32) !?mlp.Layer {
    const c = &L.w.config;
    const s = L.w.share.dense;
    const gu = try cut(L, i, &.{ .{ .rel = "mlp.gate_proj", .rows = .{ s.lo, s.hi } }, .{ .rel = "mlp.up_proj", .rows = .{ s.lo, s.hi } } }, "layers.{d}.mlp.gu") orelse return null;
    const down = try cut(L, i, &.{.{ .rel = "mlp.down_proj", .cols = .{ s.lo, s.hi } }}, "layers.{d}.mlp.down") orelse return error.MissingTfq6Shard;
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

/// Room for the widest matrix a rank cuts from its shards, when `dir` has any.
pub fn reserve(k: *cuda.tfq6.Kernels, io: std.Io, dir: []const u8, c: *const cfg.Config, share: share_.Share) !void {
    if (!try has(io, dir)) return;
    const inputs = @max(c.hidden, share.mla.len() * c.v_dim, c.q_lora, share.dense.len(), share.shared.len());
    const outputs = @max(c.hidden, share.mla.len() * (c.nope + c.rope), c.i_heads * c.i_dim, share.dense.len());
    try cuda.qlinear.tfq6_project.reserve(k, inputs, outputs); // a shard marked A8 on GLM-5.3
    try cuda.tfq6_f16.reserve(k, inputs);
}

/// A shard of the named matrices, rows by columns as in the checkpoint: words, scales and vectors tell their place.
fn shardOf(a: std.mem.Allocator, names: []const []const u8, sizes: []const [2]u32) ![]u8 {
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

test "GLM TFQ6: a layer's projections come from its shard, cut to a rank's blocks, and stay the checkpoint's where it has none" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    const Mock = struct {
        gpa: std.mem.Allocator,
        tfq6: ?Source,
        mats: Shard = .{},
        w: struct { config: cfg.Config },
        host: std.ArrayList(u8) = .empty,
        puts: std.ArrayList([]const u8) = .empty,
        fn put(L: *@This(), comptime _: []const u8, _: anytype) !u64 {
            try L.puts.append(L.gpa, try L.gpa.dupe(u8, L.host.items));
            L.host.clearRetainingCapacity();
            return L.puts.items.len - 1;
        }
        fn first(L: *@This(), at: u64) u16 {
            return std.mem.readInt(u16, L.puts.items[@intCast(at)][0..2], .little);
        }
    };
    var L: Mock = .{ .gpa = a, .tfq6 = .{ .io = io, .dir = dir }, .w = .{ .config = .{ .layers = 3, .loop = .{ .prelude = 1, .body = 1, .coda = 1 } } } };
    defer L.mats.close();
    const pair = [_]formats.Part{ .{ .rel = "self_attn.q_a_proj", .rows = .{ 128, 256 } }, .{ .rel = "self_attn.kv_a_proj_with_mqa", .rows = .{ 0, 72 } } };
    try std.testing.expect(!try has(io, dir));
    try std.testing.expectEqual(null, try cut(&L, 1, &pair, "layers.{d}.dsa.proj"));
    const names = [_][]const u8{ "model.layers.1.self_attn.q_a_proj", "model.layers.1.self_attn.kv_a_proj_with_mqa", "model.layers.1.self_attn.o_proj" };
    try tmp.dir.writeFile(io, .{ .sub_path = "proj_L01.tffp6", .data = try shardOf(a, &names, &.{ .{ 256, 384 }, .{ 72, 384 }, .{ 256, 512 } }) });
    try std.testing.expect(try has(io, dir));
    L.mats.close(); // a layer once found without a shard is not looked for again
    const two = (try cut(&L, 1, &pair, "layers.{d}.dsa.proj")).?.tfq6_pair;
    try std.testing.expectEqual([4]u32{ 128, 128, 72, 384 }, [4]u32{ two[0].n, two[0].effN(), two[1].effN(), two[1].effK() });
    try std.testing.expectEqual([4]u16{ 3, 3, 0, 384 + 128 }, [4]u16{ L.first(two[0].words), L.first(two[0].scales), L.first(two[0].su), L.first(two[0].sv) });
    try std.testing.expectEqual([2]usize{ 3 * block, 256 * 3 }, [2]usize{ L.puts.items[@intCast(two[0].words)].len, L.puts.items[@intCast(two[0].su)].len });
    try std.testing.expect(!two[0].prefersA8() and !two[1].prefersA8());
    const o = (try cut(&L, 1, &.{.{ .rel = "self_attn.o_proj", .cols = .{ 128, 384 } }}, "layers.{d}.dsa.o")).?.tfq6;
    try std.testing.expectEqual([4]u32{ 256, 256, 256, 256 }, [4]u32{ o.n, o.k, o.orig_n, o.orig_k });
    try std.testing.expectEqual([2]u16{ 9 + 1, 9 + 1 }, [2]u16{ L.first(o.words), L.first(o.scales) });
    const second = L.puts.items[@intCast(o.scales)][4..6]; // the next row of blocks, past the two a rank leaves
    try std.testing.expectEqual(@as(u16, 9 + 5), std.mem.readInt(u16, second[0..2], .little));
    L.w.config.loop = .{};
    try std.testing.expect((try cut(&L, 1, &.{.{ .rel = "self_attn.o_proj" }}, "layers.{d}.dsa.o")).?.tfq6.prefersA8());
    try std.testing.expectEqual(null, try cut(&L, 1, &.{.{ .rel = "self_attn.q_b_proj" }}, "layers.{d}.dsa.q_b"));
    try std.testing.expectError(error.MissingTfq6Shard, cut(&L, 1, &.{ pair[0], .{ .rel = "self_attn.q_b_proj" } }, "layers.{d}.dsa.proj"));
    for ([_][2]usize{ .{ 64, 256 }, .{ 0, 64 }, .{ 128, 384 }, .{ 128, 128 } }) |r| try std.testing.expectError(error.InvalidTfq6Geometry, cut(&L, 1, &.{.{ .rel = "self_attn.o_proj", .rows = r }}, "layers.{d}.dsa.o"));
    try std.testing.expectEqual(null, try cut(&L, 2, &pair, "layers.{d}.dsa.proj"));
}
