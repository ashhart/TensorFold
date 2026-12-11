//! Molmo3's checkpoint tensors: every name, shape and stored dtype, admitted against an index without a GPU.
const std = @import("std");
const safetensors = @import("safetensors");
const config = @import("config.zig");

pub const DType = safetensors.DType;
pub const max_rank = safetensors.max_rank;
/// The pinned checkpoint stores every tensor as F32; a cast to a narrower type would be a lossy weight format.
pub const stored: DType = .f32;
/// The rows `model.transformer.wte.embedding` holds; `new_embedding` holds the rest of `vocab_size`.
pub const base_vocab = 151936;

pub const Group = enum { text, vision, adapter, heads };

pub const Tensor = struct {
    name: []const u8,
    group: Group,
    rank: u8,
    shape: [max_rank]usize,

    pub fn dims(self: *const Tensor) []const usize {
        return self.shape[0..self.rank];
    }
};

/// What an index holds for one name: its stored dtype and shape.
pub const Found = struct {
    dtype: DType,
    rank: u8,
    shape: [max_rank]usize,
};

/// The first tensor a failed check refused, by name.
pub const Diag = struct {
    buf: [160]u8 = undefined,
    len: usize = 0,

    pub fn name(self: *const Diag) []const u8 {
        return self.buf[0..self.len];
    }

    fn set(self: *Diag, text: []const u8) void {
        self.len = @min(text.len, self.buf.len);
        @memcpy(self.buf[0..self.len], text[0..self.len]);
    }
};

/// Output heads with no config field that fixes their shape: pinned from the checkpoint's own shard headers.
const pinned_heads = [_]struct { []const u8, []const usize }{
    .{ "model.build_location_embeddings.weight", &.{ 16, 2560 } },
    .{ "model.build_subpatch_embeddings.bias", &.{2560} },
    .{ "model.build_subpatch_embeddings.weight", &.{ 2560, 512 } },
    .{ "model.loc_q.bias", &.{16} },
    .{ "model.loc_q.weight", &.{ 16, 2560 } },
    .{ "model.mask_affinity.conv.bias", &.{128} },
    .{ "model.mask_affinity.conv.weight", &.{ 128, 2304, 3, 3 } },
    .{ "model.mask_q.bias", &.{1056} },
    .{ "model.mask_q.weight", &.{ 1056, 2560 } },
    .{ "model.patch_k.bias", &.{512} },
    .{ "model.patch_k.weight", &.{ 512, 2560 } },
    .{ "model.patch_q.bias", &.{512} },
    .{ "model.patch_q.weight", &.{ 512, 2560 } },
    .{ "model.subpatch_conv.conv.bias", &.{512} },
    .{ "model.subpatch_conv.conv.weight", &.{ 512, 512, 3, 3 } },
    .{ "model.subpatch_conv.proj.bias", &.{512} },
    .{ "model.subpatch_conv.proj.weight", &.{ 512, 2304, 1, 1 } },
    .{ "model.subpatch_hidden.bias", &.{512} },
    .{ "model.subpatch_hidden.weight", &.{ 512, 2304 } },
    .{ "model.subpatch_loc_k.w_in1.weight", &.{ 2048, 512 } },
    .{ "model.subpatch_loc_k.w_in2.weight", &.{ 2048, 2560 } },
    .{ "model.subpatch_loc_k.w_out.bias", &.{1024} },
    .{ "model.subpatch_loc_k.w_out.weight", &.{ 1024, 1024 } },
    .{ "model.subpatch_pos_embed.proj.bias", &.{2304} },
    .{ "model.subpatch_pos_embed.proj.weight", &.{ 2304, 1536 } },
    .{ "model.subpatch_q.bias", &.{512} },
    .{ "model.subpatch_q.weight", &.{ 512, 2560 } },
    .{ "model.x_norm.weight", &.{2560} },
};

const List = std.ArrayList(Tensor);

const Builder = struct {
    a: std.mem.Allocator,
    list: List = .empty,

    fn add(self: *Builder, group: Group, prefix: []const u8, suffix: []const u8, shape: []const usize) !void {
        var t: Tensor = .{ .name = undefined, .group = group, .rank = @intCast(shape.len), .shape = @splat(0) };
        @memcpy(t.shape[0..shape.len], shape);
        t.name = try std.fmt.allocPrint(self.a, "{s}{s}", .{ prefix, suffix });
        try self.list.append(self.a, t);
    }
};

/// Every tensor `cfg` implies, in a fixed order; names and the slice live in `a` (an arena suits).
pub fn expected(a: std.mem.Allocator, cfg: config.Config) ![]Tensor {
    var b: Builder = .{ .a = a };
    const t = cfg.text;
    if (t.vocab <= base_vocab) return error.BadMolmo3Text;
    const qkv = (t.heads + 2 * t.kv_heads) * t.head_dim;
    try b.add(.text, "model.transformer.", "wte.embedding", &.{ base_vocab, t.hidden });
    try b.add(.text, "model.transformer.", "wte.new_embedding", &.{ t.vocab - base_vocab, t.hidden });
    try b.add(.text, "model.transformer.", "ln_f.weight", &.{t.hidden});
    try b.add(.text, "", "lm_head.weight", &.{ t.vocab, t.hidden });
    for (0..t.layers) |i| {
        var buf: [64]u8 = undefined;
        const p = try std.fmt.bufPrint(&buf, "model.transformer.blocks.{d}.", .{i});
        try b.add(.text, p, "attn_norm.weight", &.{t.hidden});
        try b.add(.text, p, "att_proj.weight", &.{ qkv, t.hidden });
        try b.add(.text, p, "q_norm.weight", &.{t.head_dim});
        try b.add(.text, p, "k_norm.weight", &.{t.head_dim});
        try b.add(.text, p, "attn_out.weight", &.{ t.hidden, t.heads * t.head_dim });
        try b.add(.text, p, "ff_norm.weight", &.{t.hidden});
        try b.add(.text, p, "ff_proj.weight", &.{ 2 * t.intermediate, t.hidden });
        try b.add(.text, p, "ff_out.weight", &.{ t.hidden, t.intermediate });
    }
    const v = cfg.vision;
    const kv = v.kv_heads * v.head_dim;
    try b.add(.vision, "model.vit.", "patch_embedding.weight", &.{ v.hidden, v.channels * v.patch * v.patch });
    try b.add(.vision, "model.vit.", "patch_embedding.bias", &.{v.hidden});
    try b.add(.vision, "model.vit.", "positional_embedding", &.{ v.positions, v.hidden });
    for (0..v.layers) |i| {
        var buf: [64]u8 = undefined;
        const p = try std.fmt.bufPrint(&buf, "model.vit.transformer.resblocks.{d}.", .{i});
        for ([_][]const u8{ "attention_norm", "ffn_norm" }) |norm| {
            try b.add(.vision, p, try std.fmt.allocPrint(a, "{s}.weight", .{norm}), &.{v.hidden});
            try b.add(.vision, p, try std.fmt.allocPrint(a, "{s}.bias", .{norm}), &.{v.hidden});
        }
        for ([_]struct { []const u8, usize }{ .{ "wq", v.hidden }, .{ "wk", kv }, .{ "wv", kv } }) |proj| {
            try b.add(.vision, p, try std.fmt.allocPrint(a, "attention.{s}.weight", .{proj[0]}), &.{ proj[1], v.hidden });
            try b.add(.vision, p, try std.fmt.allocPrint(a, "attention.{s}.bias", .{proj[0]}), &.{proj[1]});
        }
        try b.add(.vision, p, "attention.wo.weight", &.{ v.hidden, v.hidden });
        try b.add(.vision, p, "attention.wo.bias", &.{v.hidden});
        try b.add(.vision, p, "feed_forward.w1.weight", &.{ v.intermediate, v.hidden });
        try b.add(.vision, p, "feed_forward.w1.bias", &.{v.intermediate});
        try b.add(.vision, p, "feed_forward.w2.weight", &.{ v.hidden, v.intermediate });
        try b.add(.vision, p, "feed_forward.w2.bias", &.{v.hidden});
    }
    const ad = cfg.adapter;
    const features = ad.feature_layers.len * v.hidden;
    const pool = "model.connector.image_pooling_2d.";
    try b.add(.adapter, pool, "wq.weight", &.{ ad.heads * ad.head_dim, features });
    try b.add(.adapter, pool, "wq.bias", &.{ad.heads * ad.head_dim});
    try b.add(.adapter, pool, "wk.weight", &.{ ad.kv_heads * ad.head_dim, features });
    try b.add(.adapter, pool, "wk.bias", &.{ad.kv_heads * ad.head_dim});
    try b.add(.adapter, pool, "wv.weight", &.{ ad.kv_heads * ad.head_dim, features });
    try b.add(.adapter, pool, "wv.bias", &.{ad.kv_heads * ad.head_dim});
    try b.add(.adapter, "model.connector.", "positional_embeddings.bias", &.{ ad.pooling_positions, features });
    try b.add(.adapter, "model.connector.image_projector.", "w1.weight", &.{ ad.intermediate, ad.hidden });
    try b.add(.adapter, "model.connector.image_projector.", "w3.weight", &.{ ad.intermediate, ad.hidden });
    try b.add(.adapter, "model.connector.image_projector.", "w2.weight", &.{ ad.text_hidden, ad.intermediate });
    for (pinned_heads) |h| try b.add(.heads, "", h[0], h[1]);
    return b.list.toOwnedSlice(a);
}

/// Checks `source` (`find(name) !?Found` and `keys()`, an iterator of every name) holds exactly `cfg`'s tensors.
pub fn check(gpa: std.mem.Allocator, cfg: config.Config, source: anytype, diag: ?*Diag) !void {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const want = try expected(a, cfg);
    var names: std.StringHashMapUnmanaged(void) = .empty;
    try names.ensureTotalCapacity(a, @intCast(want.len));
    for (want) |*t| {
        if (names.fetchPutAssumeCapacity(t.name, {}) != null) unreachable;
        errdefer note(diag, t.name);
        const found = (try source.find(t.name)) orelse return error.MissingMolmo3Tensor;
        if (found.rank != t.rank or !std.mem.eql(usize, found.shape[0..found.rank], t.dims()))
            return error.Molmo3TensorShape;
        if (found.dtype != stored) return error.Molmo3TensorDtype;
    }
    var it = source.keys();
    while (it.next()) |name| if (!names.contains(name)) {
        note(diag, name);
        return error.UnexpectedMolmo3Tensor;
    };
}

fn note(diag: ?*Diag, name: []const u8) void {
    if (diag) |d| d.set(name);
}
