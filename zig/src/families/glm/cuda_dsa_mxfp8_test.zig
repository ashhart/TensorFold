//! A body layer's latent attention stored MXFP8 loads as the MTP layer's does, against the same values stored bf16.
const std = @import("std");
const core = @import("core");
const cuda = @import("cuda");
const cfg = @import("config.zig");
const formats = @import("cuda_formats.zig");
const load = @import("cuda_dsa_load.zig");
const shard = @import("cuda_shard.zig");

const testing = std.testing;
const Tensor = core.checkpoint.Tensor;
const MX = formats.mxfp8;
const at = "layers.3.self_attn.";
const Matrix = struct { []const u8, usize, usize };
const matrices = [_]Matrix{
    .{ "q_a_proj", 64, 64 }, .{ "kv_a_proj_with_mqa", 64, 64 }, .{ "q_b_proj", 64, 64 },            .{ "kv_b_proj", 192, 64 },
    .{ "o_proj", 64, 128 },  .{ "indexer.wk", 64, 64 },         .{ "indexer.weights_proj", 2, 64 }, .{ "indexer.wq_b", 128, 64 },
};

const Held = struct { config: cfg.Config, share: shard.Share, rope_inv: u64 = 0 };

/// What dsa asks of the loader, each upload kept by its name.
const Kept = struct {
    tfq6: ?@import("cuda_tfq6.zig").Source = null,
    a: std.mem.Allocator,
    gpa: std.mem.Allocator,
    ck: *core.Checkpoint,
    w: *Held,
    tools: @import("cuda_weights.zig").Tools,
    stream: cuda.Stream = undefined, // mul1's, never reached here
    prefix: []const u8 = "",
    host: std.ArrayList(u8) = .empty,
    out: std.StringHashMapUnmanaged([]const u8) = .empty,

    pub fn get(L: *Kept, comptime fmt: []const u8, args: anytype) !Tensor {
        return L.ck.get(try std.fmt.allocPrint(L.a, fmt, args));
    }
    pub fn has(L: *Kept, comptime fmt: []const u8, args: anytype) !bool {
        return L.ck.has(try std.fmt.allocPrint(L.a, fmt, args));
    }
    pub fn format(L: *Kept, comptime fmt: []const u8, args: anytype, want: formats.Format) !void {
        _ = try L.formatOne(L.ck, try std.fmt.allocPrint(L.a, fmt, args), &.{want});
    }
    pub fn formatOne(L: *Kept, ck: *core.Checkpoint, module: []const u8, wants: []const formats.Format) !formats.Format {
        const w = try ck.get(try std.fmt.allocPrint(L.a, "{s}.weight", .{module}));
        const inv = try std.fmt.allocPrint(L.a, "{s}.weight_scale_inv", .{module});
        const scale = if (ck.has(inv)) inv else try std.fmt.allocPrint(L.a, "{s}.weight_scale", .{module});
        const s: ?Tensor = if (ck.has(scale)) try ck.get(scale) else null;
        const f = try formats.of(.{ .mixed = if (s != null) .mxfp8 else null }, .{ .weight = formats.metaOf(&w), .scale = if (s) |*t| formats.metaOf(t) else null });
        for (wants) |want| if (f == want) return f;
        return error.UnreadableFormat;
    }
    pub fn rows(L: *Kept, t: Tensor, lo: usize, hi: usize, total: usize, to: core.checkpoint.DType) !void {
        if (t.dtype != to) return error.UnexpectedTensor;
        const per = t.bytes.len / total;
        try L.host.appendSlice(L.a, t.bytes[lo * per .. hi * per]);
    }
    pub fn cols(L: *Kept, t: Tensor, lo: usize, hi: usize, to: core.checkpoint.DType) !void {
        if (t.dtype != to) return error.UnexpectedTensor;
        for (0..t.dim(0)) |r| try L.host.appendSlice(L.a, t.bytes[2 * (r * t.dim(1) + lo) .. 2 * (r * t.dim(1) + hi)]);
    }
    pub fn whole(L: *Kept, t: Tensor, to: core.checkpoint.DType) !void {
        if (t.dtype != to) return error.UnexpectedTensor;
        try L.host.appendSlice(L.a, t.bytes);
    }
    pub fn put(L: *Kept, comptime fmt: []const u8, args: anytype) !u64 {
        try L.out.put(L.a, try std.fmt.allocPrint(L.a, fmt, args), try L.host.toOwnedSlice(L.a));
        return 1;
    }
};

/// Module `m`'s stored matrix: e4m3 codes and UE8M0 scales, no NaN, every value a bf16.
fn stored(a: std.mem.Allocator, m: usize) !MX.Mxfp8 {
    const n = matrices[m][1];
    const k = matrices[m][2];
    const codes = try a.alloc(u8, n * k);
    for (codes, 0..) |*c, j| c.* = @intCast((j * 37 + m * 11 + j / 251) % 0x7f);
    const scales = try a.alloc(u8, n * k / 32);
    for (scales, 0..) |*s, j| s.* = @intCast(118 + (j + m) % 5);
    return .{ .n = n, .k = k, .codes = codes, .scales = scales };
}

/// Every matrix widened to bf16, every one MXFP8, or as GLM-5.4's release: its scale names, weights_proj alone bf16.
const Form = enum { wide, mxfp8, release };

/// Rank 1 of 2's uploads of layer 3, its matrices stored as `form`; `columns`: [q_a | kv_a] split too.
fn uploads(a: std.mem.Allocator, form: Form, columns: bool) !std.StringHashMapUnmanaged([]const u8) {
    var list: std.ArrayList(core.checkpoint_fixture.Entry) = .empty;
    for (matrices, 0..) |x, m| {
        const p = try stored(a, m);
        const mxfp8 = form == .mxfp8 or (form == .release and !std.mem.eql(u8, x[0], "indexer.weights_proj"));
        const name = try std.fmt.allocPrint(a, at ++ "{s}.weight", .{x[0]});
        const wide = try a.alloc(u16, x[1] * x[2]);
        try MX.bf16Rows(p, 0, p.n, wide);
        const shape = try a.dupe(usize, &.{ x[1], x[2] });
        try list.append(a, .{ .name = name, .dtype = if (mxfp8) "F8_E4M3" else "BF16", .shape = shape, .bytes = if (mxfp8) p.codes else std.mem.sliceAsBytes(wide) });
        if (mxfp8) try list.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}_scale{s}", .{ name, if (form == .release) "_inv" else "" }), .dtype = "U8", .shape = try a.dupe(usize, &.{ x[1], x[2] / 32 }), .bytes = p.scales });
    }
    for ([_][]const u8{ "q_a_layernorm.weight", "kv_a_layernorm.weight", "indexer.k_norm.weight", "indexer.k_norm.bias" }) |n| {
        const ones = try a.alloc(u16, 64);
        @memset(ones, 0x3f80);
        try list.append(a, .{ .name = try std.fmt.allocPrint(a, at ++ "{s}", .{n}), .dtype = "BF16", .shape = &.{64}, .bytes = std.mem.sliceAsBytes(ones) });
    }
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try core.checkpoint_fixture.write(testing.allocator, testing.io, tmp.dir, "model.safetensors", list.items);
    var ck = try core.Checkpoint.openModelPrefix(testing.allocator, testing.io, try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path}), "layers.");
    defer ck.close();
    var lane: cuda.qmmf.Lane = undefined;
    lane.clusters = true;
    const c: cfg.Config = .{ .hidden = 64, .layers = 4, .vocab = 128, .mla_heads = 2, .nope = 32, .v_dim = 64, .q_lora = 64, .kv_lora = 64, .i_heads = 2, .i_dim = 64, .i_topk = 64, .kpool = 1, .moe_inter = 128, .shared_inter = 128, .dense_inter = 128, .kda_heads = 2, .experts = 8, .topk = 2, .dsa = columns };
    var w: Held = .{ .config = c, .share = try shard.Share.of(&c, 1, 2) };
    w.share.dsa_columns = columns;
    var L: Kept = .{ .a = a, .gpa = a, .ck = &ck, .w = &w, .tools = .{ .pack_dense = undefined, .lane = &lane } };
    const l = try load.dsa(&L, 3);
    try testing.expect((l.q_b == .mxfp8) == (form != .wide) and (l.index.kw == .mxfp8) == (form == .mxfp8));
    try testing.expectEqual(@as(?shard.Span, if (columns) .{ .lo = 64, .hi = 128 } else null), l.proj_columns);
    try testing.expectEqual(@as(?shard.Span, null), l.index.qb_columns);
    return L.out;
}

test "GLM DSA load: a body layer's MXFP8 attention packs its rank's cuts for the lane, kv_b's halves the bytes of its bf16 twin" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const twin = try uploads(a, .wide, false);
    const got = try uploads(a, .mxfp8, false);
    inline for (.{ "dsa.absorb.wk", "dsa.absorb.wv", "dsa.q_norm", "dsa.kv_norm", "dsa.index.ln_w", "dsa.index.ln_b" }) |n| {
        try testing.expectEqualSlices(u8, twin.get("layers.3." ++ n).?, got.get("layers.3." ++ n).?);
    }
    var p: [matrices.len]MX.Mxfp8 = undefined;
    for (&p, 0..) |*x, m| x.* = try stored(a, m);
    const all = struct {
        fn of(q: *const MX.Mxfp8) MX.Share {
            return .{ .p = q, .lo = 0, .hi = q.n, .klo = 0, .khi = q.k };
        }
    }.of;
    const wants = [_]struct { []const u8, []const MX.Share }{
        .{ "dsa.proj", &.{ all(&p[0]), all(&p[1]) } },
        .{ "dsa.q_b", &.{.{ .p = &p[2], .lo = 32, .hi = 64, .klo = 0, .khi = 64 }} },
        .{ "dsa.o", &.{.{ .p = &p[4], .lo = 0, .hi = 64, .klo = 64, .khi = 128 }} },
        .{ "dsa.index.kw", &.{ all(&p[5]), all(&p[6]) } },
        .{ "dsa.index.qb", &.{all(&p[7])} },
    };
    for (wants) |w| {
        const z = try MX.sizes(w[1]);
        const codes = try a.alloc(u8, z.codes);
        const scales = try a.alloc(u8, z.scales);
        try MX.pack(a, w[1], codes, scales);
        try testing.expectEqualSlices(u8, codes, got.get(try std.fmt.allocPrint(a, "layers.3.{s}.codes", .{w[0]})).?);
        try testing.expectEqualSlices(u8, scales, got.get(try std.fmt.allocPrint(a, "layers.3.{s}.scales", .{w[0]})).?);
    }
}

test "GLM DSA load: split [q_a | kv_a] columns pack a rank's own MXFP8 rows, the rest as without the split" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const whole = try uploads(a, .mxfp8, false);
    const got = try uploads(a, .mxfp8, true);
    const kv = try stored(a, 1); // rank 1's 64 of the 128 outputs: all of kv_a, none of q_a
    const share = [_]MX.Share{.{ .p = &kv, .lo = 0, .hi = 64, .klo = 0, .khi = 64 }};
    const z = try MX.sizes(&share);
    const codes = try a.alloc(u8, z.codes);
    const scales = try a.alloc(u8, z.scales);
    try MX.pack(a, &share, codes, scales);
    try testing.expectEqualSlices(u8, codes, got.get("layers.3.dsa.proj.codes").?);
    try testing.expectEqualSlices(u8, scales, got.get("layers.3.dsa.proj.scales").?);
    var it = whole.iterator();
    while (it.next()) |e| if (std.mem.indexOf(u8, e.key_ptr.*, "dsa.proj") == null) {
        try testing.expectEqualSlices(u8, e.value_ptr.*, got.get(e.key_ptr.*).?);
    };
    try testing.expectEqual(whole.count(), got.count());
}

test "GLM DSA load: GLM-5.4's names and its bf16 weights_proj beside an MXFP8 wk upload what the other forms do" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const mx = try uploads(a, .mxfp8, false);
    const wide = try uploads(a, .wide, false);
    const got = try uploads(a, .release, false);
    try testing.expectEqualSlices(u8, wide.get("layers.3.dsa.index.kw").?, got.get("layers.3.dsa.index.kw").?);
    var it = mx.iterator();
    while (it.next()) |e| if (std.mem.indexOf(u8, e.key_ptr.*, "dsa.index.kw") == null) {
        try testing.expectEqualSlices(u8, e.value_ptr.*, got.get(e.key_ptr.*).?);
    };
    try testing.expectEqual(mx.count() - 1, got.count()); // kw: one bf16 matrix, not codes and scales
}

var said_buf: [512]u8 = undefined;
var said: []const u8 = "";

/// Keeps what the loader would log when it refuses a weight.
pub fn refused(comptime fmt: []const u8, args: anytype) void {
    said = std.fmt.bufPrint(&said_buf, fmt, args) catch &said_buf;
}

/// The real loader's answer for a module stored under each name of the scale, without a recipe table.
pub fn releaseNames(comptime Loader: type) !void {
    const gpa = testing.allocator;
    const codes: [64 * 64]u8 = @splat(0x38);
    const scales: [64 * 2]u8 = @splat(127);
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try core.checkpoint_fixture.write(gpa, testing.io, tmp.dir, "model.safetensors", &.{
        .{ .name = "a.weight", .dtype = "F8_E4M3", .shape = &.{ 64, 64 }, .bytes = &codes },
        .{ .name = "a.weight_scale_inv", .dtype = "U8", .shape = &.{ 64, 2 }, .bytes = &scales },
        .{ .name = "b.weight", .dtype = "BF16", .shape = &.{ 64, 32 }, .bytes = &codes },
        .{ .name = "b.weight_scale_inv", .dtype = "U8", .shape = &.{ 64, 2 }, .bytes = &scales },
    });
    var dir: [96]u8 = undefined;
    var ck = try core.Checkpoint.openModel(gpa, testing.io, try std.fmt.bufPrint(&dir, ".zig-cache/tmp/{s}", .{tmp.sub_path}));
    defer ck.close();
    var l: Loader = undefined;
    l.recipes = null;
    try testing.expectEqual(formats.Format.mxfp8, try l.formatOne(&ck, "a", &.{ .bf16, .mxfp8 }));
    // a bf16 matrix beside such a scale is no MXFP8 one, and the refusal names the scale, not config.json
    try testing.expectError(error.UnreadableFormat, l.formatOne(&ck, "b", &.{ .bf16, .mxfp8 }));
    try testing.expectStringStartsWith(said, "b: declared MXFP8 by its weight_scale_inv, stored bf16 { 64, 32 } (FormatMismatch)");
}

test "GLM DSA load: a weight that does not fit its weight_scale_inv is refused by that name, which config.json never says" {
    const block: formats.Stored = .{ .weight = .{ .dtype = .f8_e4m3, .shape = &.{ 512, 4096 } }, .scale = .{ .dtype = .f32, .shape = &.{ 4, 1, 32, 1 } } }; // 128x128 block FP8
    try testing.expectError(error.FormatMismatch, formats.of(.release, block));
    try testing.expectEqual(formats.Format.mxfp8, try formats.of(.release, .{ .weight = block.weight, .scale = .{ .dtype = .u8, .shape = &.{ 512, 128 } } }));
    var buf: [160]u8 = undefined;
    try testing.expectEqualStrings("a: declared MXFP8 by its weight_scale_inv, stored f8_e4m3 { 512, 4096 }", formats.describe(&buf, "a", .release, block));
}
