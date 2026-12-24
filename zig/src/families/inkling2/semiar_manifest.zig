//! Semi-AR block-causal DFlash2 model.safetensors: its 84 BF16 tensors by name, dtype, shape and byte range.
const std = @import("std");
const st = @import("core").safetensors;
const geometry = @import("semiar_config.zig");

pub const Error = error{
    OutOfMemory,
    NoSpaceLeft,
    SemiARManifestCount,
    SemiARManifestTensor,
    SemiARManifestShape,
    SemiARManifestPayload,
};

const Shape = struct { name: []const u8, dims: []const usize };

/// The nine tensors beside the layers; the standard DFlash2 six and the token injector's three.
pub const globals = [_]Shape{
    .{ .name = "fc.weight", .dims = &.{ geometry.hidden, geometry.taps.len * geometry.hidden } },
    .{ .name = "hidden_norm.weight", .dims = &.{geometry.hidden} },
    .{ .name = "norm.weight", .dims = &.{geometry.hidden} },
    .{ .name = "tok_injector.tok_proj.weight", .dims = &.{ geometry.hidden, geometry.hidden } },
    .{ .name = "tok_injector.tok_gate", .dims = &.{geometry.hidden} },
    .{ .name = "tok_injector.mask_gate", .dims = &.{geometry.hidden} },
    .{ .name = "candidate_selector.hidden_projection.weight", .dims = &.{ geometry.rank, geometry.hidden } },
    .{ .name = "candidate_selector.predecessor_codebook", .dims = &.{ geometry.padded_vocab, geometry.rank } },
    .{ .name = "candidate_selector.successor_codebook", .dims = &.{ geometry.padded_vocab, geometry.rank } },
};

/// The fifteen tensors of each `layers.N.`.
pub const layer = [_]Shape{
    .{ .name = "input_layernorm.weight", .dims = &.{geometry.hidden} },
    .{ .name = "post_attention_layernorm.weight", .dims = &.{geometry.hidden} },
    .{ .name = "attention_conv.base_kernel", .dims = &.{ 2, geometry.conv_kernel_size, geometry.hidden } },
    .{ .name = "attention_conv.kernel_projection.weight", .dims = &.{ geometry.conv_projection, geometry.hidden } },
    .{ .name = "mlp_conv.base_kernel", .dims = &.{ 2, geometry.conv_kernel_size, geometry.hidden } },
    .{ .name = "mlp_conv.kernel_projection.weight", .dims = &.{ geometry.conv_projection, geometry.hidden } },
    .{ .name = "self_attn.q_proj.weight", .dims = &.{ geometry.query_width, geometry.hidden } },
    .{ .name = "self_attn.k_proj.weight", .dims = &.{ geometry.kv_width, geometry.hidden } },
    .{ .name = "self_attn.v_proj.weight", .dims = &.{ geometry.kv_width, geometry.hidden } },
    .{ .name = "self_attn.o_proj.weight", .dims = &.{ geometry.hidden, geometry.query_width } },
    .{ .name = "self_attn.q_norm.weight", .dims = &.{geometry.head_dim} },
    .{ .name = "self_attn.k_norm.weight", .dims = &.{geometry.head_dim} },
    .{ .name = "mlp.gate_proj.weight", .dims = &.{ geometry.intermediate, geometry.hidden } },
    .{ .name = "mlp.up_proj.weight", .dims = &.{ geometry.intermediate, geometry.hidden } },
    .{ .name = "mlp.down_proj.weight", .dims = &.{ geometry.hidden, geometry.intermediate } },
};

pub const tensor_count: usize = globals.len + geometry.layers_n * layer.len;

fn shapeBytes(s: Shape) usize {
    var n: usize = st.DType.bf16.size();
    for (s.dims) |d| n *= d;
    return n;
}

/// The bytes the `tensor_count` BF16 tensors hold, with no header.
pub fn payloadBytes() usize {
    var total: usize = 0;
    for (globals) |s| total += shapeBytes(s);
    for (layer) |s| total += geometry.layers_n * shapeBytes(s);
    return total;
}

fn layerTensor(buf: []u8, index: usize, s: Shape) Error![]const u8 {
    return std.fmt.bufPrint(buf, "layers.{d}.{s}", .{ index, s.name });
}

/// Checks a parsed header and returns its payload bytes; a tensor of another name, dtype, rank or shape is refused.
pub fn validate(names: *const st.Header, data_len: usize) Error!usize {
    if (names.count() != tensor_count) return error.SemiARManifestCount;
    var covered: usize = 0;
    for (globals) |s| covered += try check(names, s.name, s.dims);
    var name: [96]u8 = undefined;
    for (0..geometry.layers_n) |index| {
        for (layer) |s| covered += try check(names, try layerTensor(&name, index, s), s.dims);
    }
    // The ranges are disjoint and end within data_len (the parser checked), so covering data_len leaves no hole.
    if (covered != payloadBytes() or data_len != covered) return error.SemiARManifestPayload;
    return covered;
}

fn check(names: *const st.Header, name: []const u8, dims: []const usize) Error!usize {
    const e = names.get(name) orelse return error.SemiARManifestTensor;
    if (e.dtype != .bf16 or e.rank != dims.len) return error.SemiARManifestShape;
    for (dims, 0..) |d, i| if (e.shape[i] != d) return error.SemiARManifestShape;
    return e.end - e.begin;
}

/// Reads only `path`'s header from disk, checks it, and returns its payload bytes.
pub fn readFile(gpa: std.mem.Allocator, io: std.Io, path: []const u8) !usize {
    var meta = try st.Metadata.read(gpa, io, path);
    defer meta.deinit();
    return validate(&meta.names, meta.file_size - meta.data);
}
