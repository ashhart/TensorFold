//! The row metadata record the Metal kernels read: eight `uint` fields, mirrored by `RowMeta` byte for byte.
const std = @import("std");
const packer = @import("packer.zig");

/// One row of `device const RowMeta* rows`, in the MSL declaration's field order; every field is a 4-byte `uint`.
pub const RowMeta = extern struct {
    stream_idx: u32,
    slot: u32,
    row_in_stream: u32,
    token_id: u32,
    abs_pos: u32,
    causal_limit: u32,
    page_off: u32,
    page_cnt: u32,
};

/// Metal's layout of the MSL struct: 4-byte `uint`s packed in order, so a 32-byte stride.
pub const metal_uint_bytes: usize = 4;
pub const metal_fields: usize = 8;
pub const metal_stride: usize = metal_uint_bytes * metal_fields;

comptime {
    const names = @typeInfo(RowMeta).@"struct".field_names;
    std.debug.assert(names.len == metal_fields and @sizeOf(RowMeta) == metal_stride and @alignOf(RowMeta) == 4);
    for (names, 0..) |name, i| std.debug.assert(@offsetOf(RowMeta, name) == i * metal_uint_bytes);
}

/// The MSL declaration, generated from `RowMeta` so the shader and the host record cannot drift apart.
pub const msl_declaration: []const u8 = blk: {
    var text: []const u8 = "struct RowMeta {";
    for (@typeInfo(RowMeta).@"struct".field_names) |name| text = text ++ " uint " ++ name ++ ";";
    break :blk text ++ " };";
};

/// The wire form of one packed host row; every host field widens losslessly to `uint`.
pub fn encode(row: packer.PackedRow) RowMeta {
    return .{
        .stream_idx = row.stream_index,
        .slot = row.slot,
        .row_in_stream = row.row_in_stream,
        .token_id = row.token_id,
        .abs_pos = row.abs_pos,
        .causal_limit = row.causal_limit,
        .page_off = row.page_table_offset,
        .page_cnt = row.page_count,
    };
}

/// Encodes a batch's rows into `out`, which must hold exactly `plan.row_meta_bytes`.
pub fn encodeRows(batch: *const packer.PackedBatch, out: []u8) packer.Error!void {
    if (out.len != batch.plan.row_meta_bytes) return error.BufferSizeOverflow;
    const records = std.mem.bytesAsSlice(RowMeta, out);
    for (batch.activeRows(), 0..) |row, i| records[i] = encode(row);
}
