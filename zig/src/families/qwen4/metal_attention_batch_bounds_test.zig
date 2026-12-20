//! The batched Metal QSA path at 32 and 64 streams on the host: descriptor sizes within setBytes, the kernel ABI.
const std = @import("std");
const batch = @import("metal_attention_batch.zig");
const t = std.testing;

/// Metal's inline argument limit for setBytes: each descriptor table below goes through one call.
const set_bytes_limit = 4096;
const kernel = @embedFile("../../../kernels/metal/qwen4/qsa_batch.metal");

test "Qwen4 Metal batch bounds: 64 prep descriptors, 32 attention descriptors and 128 positions fit setBytes" {
    try t.expect(@sizeOf(batch.PrepBatchStream) * 64 <= set_bytes_limit);
    try t.expect(@sizeOf(batch.AttnBatchStream) * 32 <= set_bytes_limit);
    try t.expect(@sizeOf(i32) * 128 <= set_bytes_limit);
}

test "Qwen4 Metal batch bounds: rows a stream stay the kernel's nk_sparse width; 64 rows would pass setBytes" {
    var buf: [64]u8 = undefined;
    const decl = try std.fmt.bufPrint(&buf, "uint nk_sparse[{d}];", .{batch.max_batch_rows});
    try t.expect(std.mem.indexOf(u8, kernel, decl) != null);
    const wide = @sizeOf(batch.AttnBatchStream) + (64 - batch.max_batch_rows) * @sizeOf(u32);
    try t.expect(wide * 32 > set_bytes_limit);
}
