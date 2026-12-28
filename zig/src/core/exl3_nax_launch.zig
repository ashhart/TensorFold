//! The Metal 4 NAX EXL3 matmul kernel a launch of `rows` rows runs, and which kernels share one K order.
const std = @import("std");

/// The prefill (`rows > 64`) reduction kernel: `split_k4` matches main bit for bit; `seq_128x64` is sequential.
pub const PrefillMode = enum { split_k4, seq_128x64 };

/// The kernels `exl3_nax.Pipelines.encodeMatmulPrefill` dispatches.
pub const Kernel = enum { m8, m16, m32, m64, prefill, prefill_seq };

/// The widest SK=8 launch: up to it a row's sums are the same bits at any row count.
pub const sk8_rows: usize = 64;

/// The kernel for `rows` rows: m8..m64 through `sk8_rows`, then the prefill kernel `mode` names.
pub fn kernel(rows: usize, mode: PrefillMode) Kernel {
    if (rows <= 8) return .m8;
    if (rows <= 16) return .m16;
    if (rows <= 32) return .m32;
    if (rows <= sk8_rows) return .m64;
    return switch (mode) {
        .split_k4 => .prefill,
        .seq_128x64 => .prefill_seq,
    };
}

/// m8..m64 split K in 8 contiguous slices and add them slice 0 first; the prefill kernels sum K another way.
pub fn sk8(k: Kernel) bool {
    return switch (k) {
        .m8, .m16, .m32, .m64 => true,
        .prefill, .prefill_seq => false,
    };
}

test "NAX EXL3 launches through 64 rows keep the SK=8 order; 65 rows take a prefill kernel" {
    const t = std.testing;
    const want = [_]struct { rows: usize, k: Kernel }{
        .{ .rows = 1, .k = .m8 },            .{ .rows = 8, .k = .m8 },   .{ .rows = 9, .k = .m16 },
        .{ .rows = 16, .k = .m16 },          .{ .rows = 17, .k = .m32 }, .{ .rows = 32, .k = .m32 },
        .{ .rows = 33, .k = .m64 },          .{ .rows = 64, .k = .m64 }, .{ .rows = 65, .k = .prefill_seq },
        .{ .rows = 128, .k = .prefill_seq },
    };
    for (want) |w| try t.expectEqual(w.k, kernel(w.rows, .seq_128x64));
    try t.expectEqual(Kernel.prefill, kernel(65, .split_k4));
    for (1..sk8_rows + 1) |r| try t.expect(sk8(kernel(r, .seq_128x64)) and sk8(kernel(r, .split_k4)));
    for (sk8_rows + 1..2049) |r| try t.expect(!sk8(kernel(r, .seq_128x64)) and !sk8(kernel(r, .split_k4)));
}
