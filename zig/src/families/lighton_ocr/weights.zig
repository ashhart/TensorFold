//! LightOnOCR's BF16 tensor map: validated checkpoint views and aligned offsets for one owned device allocation.
const std = @import("std");
const core = @import("core");
const config = @import("config.zig");
const Allocator = std.mem.Allocator;

pub const TextLayer = struct {
    input_norm: u64,
    post_norm: u64,
    q_norm: u64,
    k_norm: u64,
    q: u64,
    k: u64,
    v: u64,
    o: u64,
    gate: u64,
    up: u64,
    down: u64,
};

pub const VisionLayer = struct {
    input_norm: u64,
    post_norm: u64,
    q: u64,
    k: u64,
    v: u64,
    o: u64,
    gate: u64,
    up: u64,
    down: u64,
};

/// Borrowed from the mapped checkpoint until upload completes; offsets are relative to the device arena's base.
pub const Entry = struct { offset: u64, bytes: []const u8 };

pub const Layout = struct {
    gpa: Allocator,
    c: config.Config,
    bytes: usize = 0,
    entries: std.ArrayList(Entry) = .empty,
    text: []TextLayer = &.{},
    vision: []VisionLayer = &.{},
    embedding: u64 = 0,
    final_norm: u64 = 0,
    patch: u64 = 0,
    pre_norm: u64 = 0,
    projector_norm: u64 = 0,
    merger: u64 = 0,
    project1: u64 = 0,
    project2: u64 = 0,

    /// All required tensors are shape-checked before the caller starts any device allocation or upload.
    pub fn init(gpa: Allocator, ck: anytype, c: config.Config) !Layout {
        var l: Layout = .{ .gpa = gpa, .c = c };
        errdefer l.deinit();
        l.text = try gpa.alloc(TextLayer, c.layers);
        l.vision = try gpa.alloc(VisionLayer, c.vision.layers);
        const h: usize = c.hidden;
        const mid: usize = c.intermediate;
        const qw = @as(usize, c.heads) * c.head_dim;
        const kw = @as(usize, c.kv_heads) * c.head_dim;
        const vh: usize = c.vision.hidden;
        const vmid: usize = c.vision.intermediate;
        const text = "language_model.model.";
        const tower = "model.vision_encoder.";
        const projector = "model.vision_projection.";
        l.embedding = try l.tensor(ck, text ++ "embed_tokens.weight", &.{ c.vocab, h });
        l.final_norm = try l.tensor(ck, text ++ "norm.weight", &.{h});
        for (l.text, 0..) |*b, i| {
            var name: [192]u8 = undefined;
            const prefix = try std.fmt.bufPrint(&name, text ++ "layers.{d}.", .{i});
            b.* = .{
                .input_norm = try l.named(ck, prefix, "input_layernorm.weight", &.{h}),
                .post_norm = try l.named(ck, prefix, "post_attention_layernorm.weight", &.{h}),
                .q_norm = try l.named(ck, prefix, "self_attn.q_norm.weight", &.{c.head_dim}),
                .k_norm = try l.named(ck, prefix, "self_attn.k_norm.weight", &.{c.head_dim}),
                .q = try l.named(ck, prefix, "self_attn.q_proj.weight", &.{ qw, h }),
                .k = try l.named(ck, prefix, "self_attn.k_proj.weight", &.{ kw, h }),
                .v = try l.named(ck, prefix, "self_attn.v_proj.weight", &.{ kw, h }),
                .o = try l.named(ck, prefix, "self_attn.o_proj.weight", &.{ h, qw }),
                .gate = try l.named(ck, prefix, "mlp.gate_proj.weight", &.{ mid, h }),
                .up = try l.named(ck, prefix, "mlp.up_proj.weight", &.{ mid, h }),
                .down = try l.named(ck, prefix, "mlp.down_proj.weight", &.{ h, mid }),
            };
        }
        l.patch = try l.tensor(ck, tower ++ "patch_conv.weight", &.{ vh, 3, c.vision.patch, c.vision.patch });
        l.pre_norm = try l.tensor(ck, tower ++ "ln_pre.weight", &.{vh});
        for (l.vision, 0..) |*b, i| {
            var name: [192]u8 = undefined;
            const prefix = try std.fmt.bufPrint(&name, tower ++ "transformer.layers.{d}.", .{i});
            b.* = .{
                .input_norm = try l.named(ck, prefix, "attention_norm.weight", &.{vh}),
                .post_norm = try l.named(ck, prefix, "ffn_norm.weight", &.{vh}),
                .q = try l.named(ck, prefix, "attention.q_proj.weight", &.{ vh, vh }),
                .k = try l.named(ck, prefix, "attention.k_proj.weight", &.{ vh, vh }),
                .v = try l.named(ck, prefix, "attention.v_proj.weight", &.{ vh, vh }),
                .o = try l.named(ck, prefix, "attention.o_proj.weight", &.{ vh, vh }),
                .gate = try l.named(ck, prefix, "feed_forward.gate_proj.weight", &.{ vmid, vh }),
                .up = try l.named(ck, prefix, "feed_forward.up_proj.weight", &.{ vmid, vh }),
                .down = try l.named(ck, prefix, "feed_forward.down_proj.weight", &.{ vh, vmid }),
            };
        }
        l.projector_norm = try l.tensor(ck, projector ++ "norm.weight", &.{vh});
        l.merger = try l.tensor(ck, projector ++ "patch_merger.merging_layer.weight", &.{ vh, vh * c.merge * c.merge });
        l.project1 = try l.tensor(ck, projector ++ "linear_1.weight", &.{ h, vh });
        l.project2 = try l.tensor(ck, projector ++ "linear_2.weight", &.{ h, h });
        return l;
    }

    pub fn deinit(l: *Layout) void {
        l.gpa.free(l.text);
        l.gpa.free(l.vision);
        l.entries.deinit(l.gpa);
        l.* = undefined;
    }

    /// Removes the leading embedding, rebases every remaining offset and returns its borrowed checkpoint bytes.
    pub fn compactEmbedding(l: *Layout) !Entry {
        if (l.embedding != 0 or l.entries.items.len == 0) return error.BadEmbeddingLayout;
        const embedding = l.entries.items[0];
        if (embedding.offset != 0) return error.BadEmbeddingLayout;
        const span = try alignedSpan(embedding.bytes.len);
        if (l.bytes < span) return error.BadEmbeddingLayout;
        const shift: u64 = @intCast(span);

        const entries = try l.gpa.alloc(Entry, l.entries.items.len - 1);
        defer l.gpa.free(entries);
        for (l.entries.items[1..], entries) |entry, *rebased| {
            if (entry.offset < shift) return error.BadEmbeddingLayout;
            rebased.* = .{ .offset = entry.offset - shift, .bytes = entry.bytes };
        }

        const text_layers = try l.gpa.alloc(TextLayer, l.text.len);
        defer l.gpa.free(text_layers);
        for (l.text, text_layers) |layer, *rebased| rebased.* = try checkedRebase(layer, shift);

        const vision_layers = try l.gpa.alloc(VisionLayer, l.vision.len);
        defer l.gpa.free(vision_layers);
        for (l.vision, vision_layers) |layer, *rebased| rebased.* = try checkedRebase(layer, shift);

        const offsets = try checkedRebase(LayoutOffsets{
            .final_norm = l.final_norm,
            .patch = l.patch,
            .pre_norm = l.pre_norm,
            .projector_norm = l.projector_norm,
            .merger = l.merger,
            .project1 = l.project1,
            .project2 = l.project2,
        }, shift);

        std.mem.copyForwards(Entry, l.entries.items[0..entries.len], entries);
        l.entries.items.len = entries.len;
        @memcpy(l.text, text_layers);
        @memcpy(l.vision, vision_layers);
        l.bytes -= span;
        l.final_norm = offsets.final_norm;
        l.patch = offsets.patch;
        l.pre_norm = offsets.pre_norm;
        l.projector_norm = offsets.projector_norm;
        l.merger = offsets.merger;
        l.project1 = offsets.project1;
        l.project2 = offsets.project2;
        return embedding;
    }

    fn named(l: *Layout, ck: anytype, prefix: []const u8, name: []const u8, shape: []const usize) !u64 {
        var buf: [256]u8 = undefined;
        return l.tensor(ck, try std.fmt.bufPrint(&buf, "{s}{s}", .{ prefix, name }), shape);
    }

    fn tensor(l: *Layout, ck: anytype, name: []const u8, shape: []const usize) !u64 {
        const t = try ck.expect(name, .bf16, shape);
        var elements: usize = 1;
        for (shape) |d| elements = try std.math.mul(usize, elements, d);
        if (t.bytes.len != try std.math.mul(usize, elements, 2)) return error.UnexpectedTensor;
        const offset = std.mem.alignForward(usize, l.bytes, 256);
        const end = try std.math.add(usize, offset, t.bytes.len);
        try l.entries.append(l.gpa, .{ .offset = offset, .bytes = t.bytes });
        l.bytes = std.mem.alignForward(usize, end, 256);
        return offset;
    }
};

fn alignedSpan(bytes: usize) !usize {
    return (try std.math.add(usize, bytes, 255)) & ~@as(usize, 255);
}

const LayoutOffsets = struct {
    final_norm: u64,
    patch: u64,
    pre_norm: u64,
    projector_norm: u64,
    merger: u64,
    project1: u64,
    project2: u64,
};

/// Rebase every u64 offset in a tensor record, rejecting underflow before returning a changed copy.
fn checkedRebase(value: anytype, shift: u64) !@TypeOf(value) {
    var rebased = value;
    const info = @typeInfo(@TypeOf(value)).@"struct";
    inline for (info.field_names, info.field_types) |name, Field| {
        if (Field != u64) @compileError("embedding offset records may contain only u64 fields");
        const offset = @field(value, name);
        if (offset < shift) return error.BadEmbeddingLayout;
        @field(rebased, name) = offset - shift;
    }
    return rebased;
}

test {
    _ = @import("weights_test.zig");
}
