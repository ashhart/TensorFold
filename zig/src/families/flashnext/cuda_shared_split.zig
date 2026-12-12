//! A shared expert keeps full dot products: gather BF16 intermediate rows, then write disjoint output columns.
//! Under `TF_THOR_V13_F1_EPIQ=1`, 1-rank prompt shared experts run an L2-hot strip-tiled fused pipeline
//! (`shared_gate -> shared_up [ActCache hit] -> tf_thor_shared_swiglu_* -> shared_down [PrequantSlot hit]`)
//! keeping all intermediate activations (~15.3 MiB NVFP4 / 21.4 MiB MXFP8 @ S=4096) strictly inside Thor's 32 MiB L2.
const std = @import("std");
const cuda = @import("cuda");
const wt = @import("cuda_prompt_wt.zig");
const ops = @import("cuda_batch_ops.zig");
const mixed = @import("cuda_mixed_experts.zig");

pub const strip_env = "TF_THOR_V13_SHARED_STRIP";
pub const default_strip_rows: usize = 4096;
pub const min_strip_rows: usize = 1024;

fn envSlice(name: [*:0]const u8) ?[]const u8 {
    return if (std.c.getenv(name)) |v| std.mem.span(v) else null;
}

/// L2-hot shared-expert strip height (`TF_THOR_V13_SHARED_STRIP`): default 4096 rows when `f1_epiq=true`, 0 when off.
/// Clamped to multiples of 128 >= 1024 so every strip aligns cleanly to Blackwell 128x4 scale tiles.
pub fn sharedStripRowsFrom(v: ?[]const u8, f1_epiq: bool) usize {
    if (!f1_epiq) return 0;
    const s = v orelse return default_strip_rows;
    if (std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "off") or std.mem.eql(u8, s, "false")) return 0;
    const raw = std.fmt.parseInt(usize, s, 10) catch return default_strip_rows;
    if (raw == 0) return 0;
    return @max(min_strip_rows, raw & ~@as(usize, 127));
}

/// Height of the next strip from `rem` remaining rows; absorbs a small trailing tail (< min_rows) into the current strip
/// so every strip stays >= `thor_lane.min_rows` with zero fallback.
pub fn stripHeightFor(rem: usize, strip: usize, min_rows: usize) usize {
    if (strip == 0 or rem < strip + min_rows) return rem;
    return strip;
}

pub fn run(self: anytype, native: *const mixed.Owned, n: usize) !void {
    if (!native.split_shared and native.rank != 0) return;
    if (!native.split_shared and (native.shared[0].exl3 != null or native.shared[1].exl3 != null or native.shared[2].exl3 != null)) {
        return @import("cuda_batch_side.zig").run(self, self.stream, native, n);
    }
    const s = self.s;
    const dims = wt.dims;
    const glue = self.tri.own orelse return error.NativeGlueRequired;
    const width = if (native.split_shared) native.shared_width / 2 else native.shared_width;
    const w0 = native.shared[0].native.?;
    const w1 = native.shared[1].native.?;
    if (!native.split_shared) {
        if (self.k.native_lane.thor) |tl| {
            if (tl.f1_epiq_on) {
                const thor_pass = @import("cuda_thor_pass.zig");
                const w2 = native.shared[2].native.?;
                const direct = thor_pass.wantsSharedDirect(self, self.stream, native.world, n);
                const sh_bf16 = direct and thor_pass.wantsSharedBf16(self, self.stream, native.world, n);
                const out_kind: cuda.qmmf.Out = if (sh_bf16) .bf16 else .f32;
                const out_stride: usize = dims * (if (sh_bf16) @as(usize, 2) else 4);
                const strip = sharedStripRowsFrom(envSlice(strip_env), tl.f1_epiq_on);
                // Path A: L2-hot strip-tiled shared expert (gate -> up [PrequantSlot slice or ActCache] -> fused SwiGLU+quant -> down [disjoint bank]).
                // Works seamlessly BOTH standalone AND when F3 HC `upmix_256_dual_*` pre-quantized full-n `s.mixed`
                // (2-bank `PrequantPool` slices `s.mixed` on 128-row boundaries while `runFusedSharedSwiGLU` uses the opposite bank!).
                if (direct and strip > 0 and n >= 2 * strip and
                    tl.takes(self.stream, strip, w0, dims) and
                    tl.takes(self.stream, strip, w1, dims) and
                    tl.takesOut(self.stream, strip, w2, width, out_kind) and
                    tl.canFuseSharedSwiGLU(strip, width, w2))
                {
                    thor_pass.setSharedBf16(self, false);
                    var r0: usize = 0;
                    while (r0 < n) {
                        const m = stripHeightFor(n - r0, strip, tl.min_rows);
                        const x_s = s.mixed + r0 * dims * 2;
                        const y_s = s.shared_out + r0 * out_stride;
                        try tl.run(self.stream, x_s, dims, m, w0, s.shared_gate, .bf16);
                        try tl.run(self.stream, x_s, dims, m, w1, s.shared_up, .bf16);
                        const fused_ok = try tl.runFusedSharedSwiGLU(self.stream, s.shared_gate, s.shared_up, s.shared_act, m, width, w2, out_kind);
                        if (!fused_ok) try glue.sharedSwiGLU(self.stream, s.shared_gate, s.shared_up, s.shared_act, m, width);
                        try tl.run(self.stream, s.shared_act, width, m, w2, y_s, out_kind);
                        r0 += m;
                    }
                    if (comptime @hasField(@TypeOf(self.*), "shared_direct")) self.shared_direct = true;
                    thor_pass.setSharedBf16(self, sh_bf16);
                    return;
                }
            }
        }
    }
    if (!native.split_shared and cuda.qmmf_rht4.pairEligible(self.k.native_lane, n, w0, w1)) {
        try cuda.qmmf_rht4.matmulPair(self.k.native_lane, self.stream, s.mixed, dims, n, w0, s.shared_gate, w1, s.shared_up);
    } else {
        try self.k.native_lane.matmul(self.stream, s.mixed, dims, n, w0, s.shared_gate, s.native_part);
        try self.k.native_lane.matmul(self.stream, s.mixed, dims, n, w1, s.shared_up, s.native_part);
    }
    // Path B: full-n fused SwiGLU + inline RHT4/FP4/MXFP8 quant (handles S=0, n < 2*S, or upstream F3 pre-quantized s.mixed).
    if (!native.split_shared) {
        if (self.k.native_lane.thor) |tl| {
            if (tl.f1_epiq_on) {
                const thor_pass = @import("cuda_thor_pass.zig");
                const w2 = native.shared[2].native.?;
                const direct = thor_pass.wantsSharedDirect(self, self.stream, native.world, n);
                const sh_bf16 = direct and thor_pass.wantsSharedBf16(self, self.stream, native.world, n);
                const out_kind: cuda.qmmf.Out = if (sh_bf16) .bf16 else .f32;
                if (direct and try tl.runFusedSharedSwiGLU(self.stream, s.shared_gate, s.shared_up, s.shared_act, n, width, w2, out_kind)) {
                    return @import("cuda_batch_side.zig").down(self, self.stream, s.shared_act, native, n);
                }
            }
        }
    }
    try glue.sharedSwiGLU(self.stream, s.shared_gate, s.shared_up, s.shared_act, n, width);
    var input = s.shared_act;
    if (native.split_shared) {
        const c = self.m.collective orelse return error.TensorParallelUnavailable;
        try c.gather(self.stream, input, s.rank_gather, n * width);
        // one row: the ranks' gathered blocks [2, 1, width] are the row [1, shared_width] the down projection reads
        if (n > 1) for (0..2) |rank| try ops.copyCols(self.k, self.stream, s.rank_gather + rank * n * width * 2, width, s.rank_input + rank * width * 2, native.shared_width, width, n);
        input = if (n == 1) s.rank_gather else s.rank_input;
    }
    // the whole expert's down goes straight into its slot (cuda_batch_side.down), as on the side stream
    if (!native.split_shared) return @import("cuda_batch_side.zig").down(self, self.stream, input, native, n);
    try self.k.native_lane.matmulF32(self.stream, input, native.shared_width, n, native.shared[2].native.?, s.shared_out, s.native_part);
    // Every routed slot and the peer's output columns stay at the zeros set before the expert launches.
    try ops.copyCols(self.k, self.stream, s.shared_out, dims, s.y + (s.slots - 1) * dims * 4 + native.rank * dims * 2, s.slots * dims * 2, dims, n);
}

test "V13-F1 shared-expert L2-hot strip policy and tail absorption" {
    try std.testing.expectEqual(@as(usize, 0), sharedStripRowsFrom(null, false));
    try std.testing.expectEqual(@as(usize, 0), sharedStripRowsFrom("4096", false));
    try std.testing.expectEqual(@as(usize, 4096), sharedStripRowsFrom(null, true));
    try std.testing.expectEqual(@as(usize, 0), sharedStripRowsFrom("0", true));
    try std.testing.expectEqual(@as(usize, 0), sharedStripRowsFrom("off", true));
    try std.testing.expectEqual(@as(usize, 1024), sharedStripRowsFrom("512", true));
    try std.testing.expectEqual(@as(usize, 2048), sharedStripRowsFrom("2100", true));

    // Exact 32K -> 8x4096 strips.
    try std.testing.expectEqual(@as(usize, 4096), stripHeightFor(32768, 4096, 512));
    try std.testing.expectEqual(@as(usize, 4096), stripHeightFor(8192, 4096, 512));
    // 28500 -> 6x4096 + 3924 (each strip >= 512).
    var rem: usize = 28500;
    var strips: usize = 0;
    while (rem > 0) {
        const m = stripHeightFor(rem, 4096, 512);
        try std.testing.expect(m >= 512 and m <= 4096 + 511);
        rem -= m;
        strips += 1;
    }
    try std.testing.expectEqual(@as(usize, 7), strips);
    // 8500 -> 4096 + 4404 (absorbs 308 < 512 tail so thor_lane never falls back).
    try std.testing.expectEqual(@as(usize, 4096), stripHeightFor(8500, 4096, 512));
    try std.testing.expectEqual(@as(usize, 4404), stripHeightFor(8500 - 4096, 4096, 512));
}
