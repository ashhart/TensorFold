//! Full GLM's o_proj from TFQ v6 shards (o_proj_LNN.tffp6, 6 bits) beside its experts', cut to a rank's columns.
const std = @import("std");
const cuda = @import("cuda");
const shard = @import("cuda_shard.zig");
const Source = @import("cuda_tfq6.zig").Source;
const tfq6 = cuda.tfq3_format.tfq6;

/// Rows of a prompt chunk's inputs quantized at once.
const at_once = 512;

/// A 128x128 block's bytes at 6 bits.
pub const block = 64 * 48 * 4;

/// Layer `i`'s shard, opened by name.
fn open(gpa: std.mem.Allocator, from: Source, i: u32) !std.Io.File {
    var name: [32]u8 = undefined;
    const path = try std.fs.path.join(gpa, &.{ from.dir, try std.fmt.bufPrint(&name, "o_proj_L{d:0>2}.tffp6", .{i}) });
    defer gpa.free(path);
    return std.Io.Dir.cwd().openFile(from.io, path, .{});
}

/// Whether `dir` holds any layer's shard; the loader then wants one of every body layer.
pub fn has(io: std.Io, dir: []const u8) !bool {
    var d = try std.Io.Dir.cwd().openDir(io, dir, .{ .iterate = true });
    defer d.close(io);
    var it = d.iterate();
    while (try it.next(io)) |e| if (std.mem.startsWith(u8, e.name, "o_proj_L") and std.mem.endsWith(u8, e.name, ".tffp6")) return true;
    return false;
}

/// Whether to read o_proj from shards: never past ones this model or its experts' format cannot take.
pub fn wanted(io: std.Io, dir: []const u8, c: *const @import("config.zig").Config, tfq6_experts: bool) !bool {
    if (!try has(io, dir)) return false;
    if (c.dsa and tfq6_experts) return true;
    if (!@import("builtin").is_test) std.log.err("{s} holds o_proj_L*.tffp6, which only full GLM with TFQ v6 experts reads", .{dir});
    return error.OprojNeedsTfq6Experts;
}

/// Room for a rank's `inputs` columns and `outputs` rows, beside the experts' own.
pub fn reserve(k: *cuda.tfq6.Kernels, inputs: usize, outputs: usize) !void {
    try k.reserve(at_once * inputs, 8 * outputs);
}

/// Column blocks [lo, lo + n) of `rows` rows of `blocks` blocks, `size` bytes each, onto `out`.
pub fn cut(gpa: std.mem.Allocator, out: *std.ArrayList(u8), from: []const u8, size: usize, rows: usize, blocks: usize, lo: usize, n: usize) !void {
    for (0..rows) |r| try out.appendSlice(gpa, from[(r * blocks + lo) * size ..][0 .. n * size]);
}

/// Layer `i`'s o_proj, input columns [span.lo, span.hi); null without shards, or for an MTP layer.
pub fn load(L: anytype, i: u32, span: shard.Span) !?cuda.tfq6.DenseWeight {
    const c = &L.w.config;
    if (!c.oproj or i >= c.layers) return null;
    const from: Source = L.tfq6 orelse return error.MissingTfq6Shard;
    var f = open(L.gpa, from, i) catch |e| {
        if (!@import("builtin").is_test) std.log.err("layer {d}: {t}: o_proj_L{d:0>2}.tffp6 in {s}, which has other layers'", .{ i, e, i, from.dir });
        return e;
    };
    defer f.close(from.io);
    const len = std.math.cast(usize, (try f.stat(from.io)).size) orelse return error.InvalidTfq6Shard;
    if (len == 0) return error.InvalidTfq6Shard; // a map of no bytes fails without a name
    var map = try std.Io.File.MemoryMap.create(from.io, f, .{ .len = len, .protection = .{ .read = true, .write = false }, .populate = false });
    defer map.destroy(from.io);
    const parsed = try tfq6.validateTfp6Shard(map.memory);
    const h = parsed.header;
    if (parsed.metas.len != 1) return error.InvalidTfq6Shard;
    const m = &parsed.metas[0];
    var want: [96]u8 = undefined;
    if (!std.mem.endsWith(u8, m.nameSlice(), try std.fmt.bufPrint(&want, "layers.{d}.self_attn.o_proj", .{i}))) return error.InvalidTfq6Shard;
    if (m.rate_x2 != 12 or m.r != c.hidden or m.c != c.mla_heads * c.v_dim or !m.hasSu() or !m.hasSv() or m.flags & tfq6.flag_a8_hadamard == 0 or span.lo % 128 != 0 or span.hi % 128 != 0) return error.InvalidTfq6Geometry;
    const blocks = m.c / 128;
    const lo = span.lo / 128;
    const n = span.len() / 128;
    const words = map.memory[@intCast(h.off_weights + m.word_off * 4)..];
    const scales = map.memory[@intCast(h.off_scales + @as(u64, m.sc_off) * 2)..];
    try cut(L.gpa, &L.host, words, block, m.r / 128, blocks, lo, n);
    const d_words = try L.put("layers.{d}.dsa.o.tfq6.words", .{i});
    try cut(L.gpa, &L.host, scales, 2, m.r / 128, blocks, lo, n);
    const d_scales = try L.put("layers.{d}.dsa.o.tfq6.scales", .{i});
    const vectors = map.memory[@intCast(h.off_su_sv)..];
    try L.host.appendSlice(L.gpa, vectors[(@as(usize, m.su_off) + span.lo) * 2 ..][0 .. span.len() * 2]);
    const su = try L.put("layers.{d}.dsa.o.tfq6.su", .{i});
    try L.host.appendSlice(L.gpa, vectors[@as(usize, m.sv_off) * 2 ..][0 .. @as(usize, m.r) * 2]);
    const sv = try L.put("layers.{d}.dsa.o.tfq6.sv", .{i});
    return .{ .words = d_words, .scales = d_scales, .su = su, .sv = sv, .n = m.r, .k = @intCast(span.len()), .orig_n = m.r, .orig_k = @intCast(span.len()), .rate_x2 = 12, .flags = m.flags };
}

test "GLM o_proj: any shard asks for every body layer's, layer 0's too; other models refuse them; a cut takes a rank's columns" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [128]u8 = undefined;
    const dir = try std.fmt.bufPrint(&buf, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    const full: @import("config.zig").Config = .{ .layers = 3, .dsa = true, .oproj = true };
    try tmp.dir.writeFile(io, .{ .sub_path = "moe_L01.tffp6", .data = "" });
    try std.testing.expect(!try wanted(io, dir, &full, false)); // none: nothing to refuse
    try std.testing.expectError(error.FileNotFound, has(io, "no such folder"));
    try tmp.dir.writeFile(io, .{ .sub_path = "o_proj_L01.tffp6", .data = "" });
    try std.testing.expect(try wanted(io, dir, &full, true));
    try std.testing.expectError(error.OprojNeedsTfq6Experts, wanted(io, dir, &full, false));
    try std.testing.expectError(error.OprojNeedsTfq6Experts, wanted(io, dir, &.{ .layers = 3 }, true));
    const Put = struct {
        gpa: std.mem.Allocator,
        tfq6: ?Source,
        w: struct { config: @import("config.zig").Config },
        host: std.ArrayList(u8) = .empty,
        fn put(_: *@This(), comptime _: []const u8, _: anytype) !u64 {
            return error.Unexpected;
        }
    };
    var L: Put = .{ .gpa = gpa, .tfq6 = .{ .io = io, .dir = dir }, .w = .{ .config = full } };
    try std.testing.expectError(error.InvalidTfq6Shard, load(&L, 1, .{ .lo = 0, .hi = 128 })); // no bytes in it
    for ([_]u32{ 0, 2 }) |i| try std.testing.expectError(error.FileNotFound, load(&L, i, .{ .lo = 0, .hi = 128 }));
    try std.testing.expectEqual(null, try load(&L, 3, .{ .lo = 0, .hi = 128 }));
    L.w.config.oproj = false;
    try std.testing.expectEqual(null, try load(&L, 1, .{ .lo = 0, .hi = 128 }));
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(gpa);
    try cut(gpa, &out, "aabbccddeeffgghh", 2, 2, 4, 1, 2);
    try std.testing.expectEqualStrings("bbccffgg", out.items);
}
