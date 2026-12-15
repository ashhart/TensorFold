//! Dense Metal 4 NAX K-contiguous EXL3 projection pipelines and one-shot GPU K-repack.
const std = @import("std");
const mtl = @import("metal");
const ks = @import("kernel_sources");
const exl3 = @import("exl3_projection.zig");

pub const FastKind = enum {
    mul1_6,
    mcg_6,
    mul1_7,
    mul1_8,
    mcg_8,
    mul1_10,
    mcg_10,
    mul1_12,
    mcg_12,
    mul1_16,
    mcg_16,

    pub fn from(cb: exl3.format.Codebook, halves: u16) ?FastKind {
        return switch (cb) {
            .mul1 => switch (halves) {
                6 => .mul1_6,
                7 => .mul1_7,
                8 => .mul1_8,
                10 => .mul1_10,
                12 => .mul1_12,
                16 => .mul1_16,
                else => null,
            },
            .mcg => switch (halves) {
                6 => .mcg_6,
                8 => .mcg_8,
                10 => .mcg_10,
                12 => .mcg_12,
                16 => .mcg_16,
                else => null,
            },
            .inst3 => null,
        };
    }

    pub fn suffix(self: FastKind) []const u8 {
        return @tagName(self);
    }
};

pub const KindPipes = struct {
    m8: mtl.Pipeline,
    m16: mtl.Pipeline,
    m32: mtl.Pipeline,
    m64: mtl.Pipeline,
    prefill: mtl.Pipeline,
    deq: mtl.Pipeline,
    m8_b: mtl.Pipeline,
    m16_b: mtl.Pipeline,
    m32_b: mtl.Pipeline,
    m64_b: mtl.Pipeline,
    prefill_b: mtl.Pipeline,
    deq_b: mtl.Pipeline,

    pub fn deinit(self: *KindPipes) void {
        self.deq_b.deinit();
        self.prefill_b.deinit();
        self.m64_b.deinit();
        self.m32_b.deinit();
        self.m16_b.deinit();
        self.m8_b.deinit();
        self.deq.deinit();
        self.prefill.deinit();
        self.m64.deinit();
        self.m32.deinit();
        self.m16.deinit();
        self.m8.deinit();
    }
};

const RepackArgs = extern struct {
    k_tiles: u32,
    n_pairs: u32,
    tile_u16: u32,
    pad0: u32 = 0,
    tile_k_stride: u64,
    tile_n_stride: u64,
};

const NaxArgs = extern struct {
    rows: u32,
    k: u32,
    n: u32,
    pad0: u32 = 0,
};

pub const BatchArgs = extern struct {
    rows: u32,
    k: u32,
    n: u32,
    groups: u32,
    trellis: [16]u64 = @splat(0),
    rot_off: [16]u64 = @splat(0),
    sum_off: [16]u64 = @splat(0),
};

pub const DeqArgs = extern struct {
    k: u32,
    n: u32,
    su_signs: u32,
    sv_signs: u32,
    tile_k_stride: u64,
    tile_n_stride: u64,
};

pub const DeqBatchItem = extern struct {
    trellis: u64 = 0,
    su: u64 = 0,
    sv: u64 = 0,
    dst_off: u64 = 0,
    tile_k_stride: u64 = 0,
    tile_n_stride: u64 = 0,
    su_signs: u32 = 0,
    sv_signs: u32 = 0,
};

pub const DeqBatchArgs = extern struct {
    k: u32,
    n: u32,
    groups: u32,
    pad0: u32 = 0,
    g: [16]DeqBatchItem = @splat(.{}),
};

pub const BfGemmArgs = extern struct {
    rows: u32,
    k: u32,
    n: u32,
    x_stride: u32,
    y_stride: u32,
    has_bias: u32,
    output_f32: u32,
    pad0: u32 = 0,
};

pub const BfRopeArgs = extern struct {
    rows: u32,
    k: u32,
    n: u32,
    head_dim: u32,
    positions: u32,
    has_bias: u32,
    pad0: u32 = 0,
    pad1: u32 = 0,
};

pub const BfWoaArgs = extern struct {
    rows: u32,
    kg: u32,
    ol: u32,
    groups: u32,
    bias_mask: u32 = 0,
    pad0: u32 = 0,
    pad1: u32 = 0,
    pad2: u32 = 0,
    bias: [16]u64 = @splat(0),
};

pub const BfSwigluArgs = extern struct {
    rows: u32,
    n: u32,
    limit: f32,
    pad0: u32 = 0,
};

comptime {
    std.debug.assert(@sizeOf(BatchArgs) == 400);
    std.debug.assert(@sizeOf(DeqArgs) == 32);
    std.debug.assert(@sizeOf(DeqBatchItem) == 56 and @sizeOf(DeqBatchArgs) == 912);
    std.debug.assert(@sizeOf(BfGemmArgs) == 32 and @sizeOf(BfRopeArgs) == 32);
    std.debug.assert(@sizeOf(BfWoaArgs) == 160 and @sizeOf(BfSwigluArgs) == 16);
}

pub const Pipelines = struct {
    repack: mtl.Pipeline,
    bf_gemm: mtl.Pipeline,
    bf_gemm_rope: mtl.Pipeline,
    bf_gemm_woa_actq: mtl.Pipeline,
    bf_swiglu_actq: mtl.Pipeline,
    kinds: [std.enums.values(FastKind).len]KindPipes,

    pub fn load(device: mtl.Device) !Pipelines {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const lib = try mtl.Library.fromSource(device, ks.core_exl3_nax, mtl.CompileOptions.mlx());
        defer lib.deinit();
        const repack = try mtl.Pipeline.init(device, lib, "tf_exl3_repack_k", false);
        errdefer repack.deinit();
        const bf_gemm = try mtl.Pipeline.init(device, lib, "tf_exl3_bf_gemm", false);
        errdefer bf_gemm.deinit();
        const bf_gemm_rope = try mtl.Pipeline.init(device, lib, "tf_exl3_bf_gemm_rope", false);
        errdefer bf_gemm_rope.deinit();
        const bf_gemm_woa_actq = try mtl.Pipeline.init(device, lib, "tf_exl3_bf_gemm_woa_actq", false);
        errdefer bf_gemm_woa_actq.deinit();
        const bf_swiglu_actq = try mtl.Pipeline.init(device, lib, "tf_exl3_bf_swiglu_actq", false);
        errdefer bf_swiglu_actq.deinit();

        const all_kinds = std.enums.values(FastKind);
        var kinds: [all_kinds.len]KindPipes = undefined;
        var built: usize = 0;
        errdefer for (kinds[0..built]) |*kp| kp.deinit();

        inline for (all_kinds, 0..) |k, i| {
            var b0: [64]u8 = undefined;
            var b1: [64]u8 = undefined;
            var b2: [64]u8 = undefined;
            var b3: [64]u8 = undefined;
            var b4: [64]u8 = undefined;
            var b5: [64]u8 = undefined;
            var b6: [64]u8 = undefined;
            var b7: [64]u8 = undefined;
            var b8: [64]u8 = undefined;
            var b9: [64]u8 = undefined;
            var b10: [64]u8 = undefined;
            var b11: [64]u8 = undefined;
            const n8 = try std.fmt.bufPrintSentinel(&b0, "tf_exl3_nax_{s}_m8", .{@tagName(k)}, 0);
            const n16 = try std.fmt.bufPrintSentinel(&b1, "tf_exl3_nax_{s}_m16", .{@tagName(k)}, 0);
            const n32 = try std.fmt.bufPrintSentinel(&b2, "tf_exl3_nax_{s}_m32", .{@tagName(k)}, 0);
            const n64 = try std.fmt.bufPrintSentinel(&b3, "tf_exl3_nax_{s}_m64", .{@tagName(k)}, 0);
            const npf = try std.fmt.bufPrintSentinel(&b4, "tf_exl3_nax_{s}_prefill", .{@tagName(k)}, 0);
            const ndeq = try std.fmt.bufPrintSentinel(&b10, "tf_exl3_deq_{s}", .{@tagName(k)}, 0);
            const n8b = try std.fmt.bufPrintSentinel(&b5, "tf_exl3_nax_{s}_m8_b", .{@tagName(k)}, 0);
            const n16b = try std.fmt.bufPrintSentinel(&b6, "tf_exl3_nax_{s}_m16_b", .{@tagName(k)}, 0);
            const n32b = try std.fmt.bufPrintSentinel(&b7, "tf_exl3_nax_{s}_m32_b", .{@tagName(k)}, 0);
            const n64b = try std.fmt.bufPrintSentinel(&b8, "tf_exl3_nax_{s}_m64_b", .{@tagName(k)}, 0);
            const npfb = try std.fmt.bufPrintSentinel(&b9, "tf_exl3_nax_{s}_prefill_b", .{@tagName(k)}, 0);
            const ndeqb = try std.fmt.bufPrintSentinel(&b11, "tf_exl3_deq_{s}_b", .{@tagName(k)}, 0);
            const m8 = try mtl.Pipeline.init(device, lib, n8, false);
            errdefer m8.deinit();
            const m16 = try mtl.Pipeline.init(device, lib, n16, false);
            errdefer m16.deinit();
            const m32 = try mtl.Pipeline.init(device, lib, n32, false);
            errdefer m32.deinit();
            const m64 = try mtl.Pipeline.init(device, lib, n64, false);
            errdefer m64.deinit();
            const pf = try mtl.Pipeline.init(device, lib, npf, false);
            errdefer pf.deinit();
            const deq = try mtl.Pipeline.init(device, lib, ndeq, false);
            errdefer deq.deinit();
            const m8_b = try mtl.Pipeline.init(device, lib, n8b, false);
            errdefer m8_b.deinit();
            const m16_b = try mtl.Pipeline.init(device, lib, n16b, false);
            errdefer m16_b.deinit();
            const m32_b = try mtl.Pipeline.init(device, lib, n32b, false);
            errdefer m32_b.deinit();
            const m64_b = try mtl.Pipeline.init(device, lib, n64b, false);
            errdefer m64_b.deinit();
            const pf_b = try mtl.Pipeline.init(device, lib, npfb, false);
            errdefer pf_b.deinit();
            const deq_b = try mtl.Pipeline.init(device, lib, ndeqb, false);
            kinds[i] = .{ .m8 = m8, .m16 = m16, .m32 = m32, .m64 = m64, .prefill = pf, .deq = deq, .m8_b = m8_b, .m16_b = m16_b, .m32_b = m32_b, .m64_b = m64_b, .prefill_b = pf_b, .deq_b = deq_b };
            built += 1;
        }
        return .{
            .repack = repack,
            .bf_gemm = bf_gemm,
            .bf_gemm_rope = bf_gemm_rope,
            .bf_gemm_woa_actq = bf_gemm_woa_actq,
            .bf_swiglu_actq = bf_swiglu_actq,
            .kinds = kinds,
        };
    }

    pub fn deinit(self: *Pipelines) void {
        for (&self.kinds) |*kp| kp.deinit();
        self.bf_swiglu_actq.deinit();
        self.bf_gemm_woa_actq.deinit();
        self.bf_gemm_rope.deinit();
        self.bf_gemm.deinit();
        self.repack.deinit();
    }

    pub fn encodeRepack(self: *const Pipelines, e: mtl.ComputeEncoder, m: exl3.Matrix, dst: mtl.Buffer, dst_off: usize) !void {
        const args = RepackArgs{
            .k_tiles = @intCast(m.k / 16),
            .n_pairs = @intCast(m.n / 32),
            .tile_u16 = m.width.halves * 8,
            .tile_k_stride = try m.kStride(),
            .tile_n_stride = m.nStride(),
        };
        e.setPipeline(self.repack);
        e.setBuffer(m.trellis.buffer, m.trellis.offset, 0);
        e.setBuffer(dst, dst_off, 1);
        e.setValue(args, 2);
        e.dispatchGroups(mtl.Size.of(m.k / 16, m.n / 32, 1), mtl.Size.of(32, 1, 1));
    }

    /// Runs Metal 4 NAX K-contiguous matmul without a trailing barrier (caller batches concurrent dispatches).
    pub fn encodeMatmulNoBarrier(
        self: *const Pipelines,
        e: mtl.ComputeEncoder,
        m: exl3.Matrix,
        kind: FastKind,
        repacked: mtl.Buffer,
        repacked_off: usize,
        rotated: exl3.View,
        sums: exl3.View,
        rows: usize,
    ) void {
        const kp = &self.kinds[@backingInt(kind)];
        const na = NaxArgs{ .rows = @intCast(rows), .k = @intCast(m.k), .n = @intCast(m.n) };
        if (rows <= 64) {
            const pipe = if (rows <= 8) kp.m8 else if (rows <= 16) kp.m16 else if (rows <= 32) kp.m32 else kp.m64;
            e.setPipeline(pipe);
            exl3.bind(e, rotated, 0);
            e.setBuffer(repacked, repacked_off, 1);
            exl3.bind(e, sums, 2);
            e.setValue(na, 3);
            e.dispatchGroups(mtl.Size.of(m.n / 32, 1, 1), mtl.Size.of(256, 1, 1));
        } else {
            e.setPipeline(kp.prefill);
            exl3.bind(e, rotated, 0);
            e.setBuffer(repacked, repacked_off, 1);
            exl3.bind(e, sums, 2);
            e.setValue(na, 3);
            e.dispatchGroups(mtl.Size.of(m.n / 32, (rows + 31) / 32, 1), mtl.Size.of(128, 1, 1));
        }
    }

    /// Runs `ba.groups` same-shape/same-kind NAX matmuls in a single Metal dispatch (no trailing barrier).
    pub fn encodeBatchMatmulNoBarrier(
        self: *const Pipelines,
        e: mtl.ComputeEncoder,
        kind: FastKind,
        scratch: mtl.Buffer,
        ba: BatchArgs,
    ) void {
        const kp = &self.kinds[@backingInt(kind)];
        if (ba.rows <= 64) {
            const pipe = if (ba.rows <= 8) kp.m8_b else if (ba.rows <= 16) kp.m16_b else if (ba.rows <= 32) kp.m32_b else kp.m64_b;
            e.setPipeline(pipe);
            e.setBuffer(scratch, 0, 0);
            e.setValue(ba, 1);
            e.dispatchGroups(mtl.Size.of(ba.n / 32, ba.groups, 1), mtl.Size.of(256, 1, 1));
        } else {
            e.setPipeline(kp.prefill_b);
            e.setBuffer(scratch, 0, 0);
            e.setValue(ba, 1);
            e.dispatchGroups(mtl.Size.of(ba.n / 32, (ba.rows + 31) / 32, ba.groups), mtl.Size.of(128, 1, 1));
        }
    }

    /// 1-pass 128x128 Hadamard dequant of disk trellis `m` into `w_eff` [N, K] bf16 (no trailing barrier).
    pub fn encodeDeqNoBarrier(self: *const Pipelines, e: mtl.ComputeEncoder, m: exl3.Matrix, kind: FastKind, w_eff: exl3.View) !void {
        const kp = &self.kinds[@backingInt(kind)];
        const args = DeqArgs{
            .k = @intCast(m.k),
            .n = @intCast(m.n),
            .su_signs = @intFromBool(m.suh_format == .packed_signs),
            .sv_signs = @intFromBool(m.svh_format == .packed_signs),
            .tile_k_stride = try m.kStride(),
            .tile_n_stride = m.nStride(),
        };
        e.setPipeline(kp.deq);
        exl3.bind(e, m.trellis, 0);
        exl3.bind(e, m.suh, 1);
        exl3.bind(e, m.svh, 2);
        exl3.bind(e, w_eff, 3);
        e.setValue(args, 4);
        e.dispatchGroups(mtl.Size.of(m.k / 128, m.n / 128, 1), mtl.Size.of(256, 1, 1));
    }

    /// Batched 1-pass 128x128 Hadamard dequant of `ba.groups` same-shape matrices into `scratch` (no barrier).
    pub fn encodeDeqBatchNoBarrier(self: *const Pipelines, e: mtl.ComputeEncoder, kind: FastKind, scratch: mtl.Buffer, ba: DeqBatchArgs) void {
        const kp = &self.kinds[@backingInt(kind)];
        e.setPipeline(kp.deq_b);
        e.setBuffer(scratch, 0, 0);
        e.setValue(ba, 1);
        e.dispatchGroups(mtl.Size.of(ba.k / 128, ba.n / 128, ba.groups), mtl.Size.of(256, 1, 1));
    }

    /// Native Metal 4 dynamic-K matmul2d(64, 128) on BF16 X x BF16 W_eff^T -> Y (no trailing barrier).
    pub fn encodeBfGemmNoBarrier(
        self: *const Pipelines,
        e: mtl.ComputeEncoder,
        m: exl3.Matrix,
        x: exl3.View,
        w_eff: exl3.View,
        y: exl3.View,
        rows: u32,
        f32_out: bool,
    ) void {
        const bias = m.bias orelse m.svh;
        const args = BfGemmArgs{
            .rows = rows,
            .k = @intCast(m.k),
            .n = @intCast(m.n),
            .x_stride = @intCast(m.k),
            .y_stride = @intCast(m.n),
            .has_bias = @intFromBool(m.bias != null),
            .output_f32 = @intFromBool(f32_out),
        };
        e.setPipeline(self.bf_gemm);
        exl3.bind(e, x, 0);
        exl3.bind(e, w_eff, 1);
        exl3.bind(e, bias, 2);
        exl3.bind(e, y, 3);
        e.setValue(args, 4);
        e.dispatchGroups(mtl.Size.of(m.n / 128, (rows + 63) / 64, 1), mtl.Size.of(128, 1, 1));
    }

    /// Native Metal 4 dynamic-K matmul2d(64, 128) + fused head-tail 64-dim RoPE (emits barrier).
    pub fn encodeBfGemmRope(
        self: *const Pipelines,
        e: mtl.ComputeEncoder,
        m: exl3.Matrix,
        x: exl3.View,
        w_eff: exl3.View,
        y: exl3.View,
        pos: exl3.View,
        table: exl3.View,
        rows: u32,
        head_dim: u32,
        positions: u32,
    ) void {
        const bias = m.bias orelse m.svh;
        const args = BfRopeArgs{
            .rows = rows,
            .k = @intCast(m.k),
            .n = @intCast(m.n),
            .head_dim = head_dim,
            .positions = positions,
            .has_bias = @intFromBool(m.bias != null),
        };
        e.setPipeline(self.bf_gemm_rope);
        exl3.bind(e, x, 0);
        exl3.bind(e, w_eff, 1);
        exl3.bind(e, bias, 2);
        exl3.bind(e, y, 3);
        exl3.bind(e, pos, 4);
        exl3.bind(e, table, 5);
        e.setValue(args, 6);
        e.dispatchGroups(mtl.Size.of(m.n / 128, (rows + 63) / 64, 1), mtl.Size.of(128, 1, 1));
        e.barrier();
    }

    /// Batched G-group wo_a dynamic-K matmul2d(64, 128) + fused act_quant -> ob (emits barrier).
    pub fn encodeBfWoaActq(self: *const Pipelines, e: mtl.ComputeEncoder, x: exl3.View, w_all: exl3.View, out: exl3.View, args: BfWoaArgs) void {
        e.setPipeline(self.bf_gemm_woa_actq);
        exl3.bind(e, x, 0);
        exl3.bind(e, w_all, 1);
        exl3.bind(e, out, 2);
        e.setValue(args, 3);
        e.dispatchGroups(mtl.Size.of(args.ol / 128, (args.rows + 63) / 64, args.groups), mtl.Size.of(128, 1, 1));
        e.barrier();
    }

    /// In-place clamped SwiGLU + 32-value act_quant on BF16 shared gate (y) and up (yq) buffers (emits barrier).
    pub fn encodeBfSwigluActq(self: *const Pipelines, e: mtl.ComputeEncoder, y: exl3.View, yq: exl3.View, rows: u32, n: u32, limit: f32) void {
        const args = BfSwigluArgs{ .rows = rows, .n = n, .limit = limit };
        e.setPipeline(self.bf_swiglu_actq);
        exl3.bind(e, y, 0);
        exl3.bind(e, yq, 1);
        e.setValue(args, 2);
        e.dispatchGroups(mtl.Size.of(n / 128, rows, 1), mtl.Size.of(128, 1, 1));
        e.barrier();
    }

    /// Full dense prefill projection: 1-pass Hadamard dequant -> BF16 W_eff + dynamic-K matmul2d(64, 128).
    pub fn encodeDeqProj(
        self: *const Pipelines,
        e: mtl.ComputeEncoder,
        m: exl3.Matrix,
        kind: FastKind,
        x: exl3.View,
        y: exl3.View,
        scratch: exl3.View,
        rows: u32,
        f32_out: bool,
    ) !void {
        try self.encodeDeqNoBarrier(e, m, kind, scratch);
        e.barrier();
        self.encodeBfGemmNoBarrier(e, m, x, scratch, y, rows, f32_out);
        e.barrier();
    }

    /// Runs Metal 4 NAX K-contiguous matmul only: rotated [rows][k] fp16 -> sums [rows][n] fp32.
    pub fn encodeMatmul(
        self: *const Pipelines,
        e: mtl.ComputeEncoder,
        m: exl3.Matrix,
        kind: FastKind,
        repacked: mtl.Buffer,
        repacked_off: usize,
        rotated: exl3.View,
        sums: exl3.View,
        rows: usize,
    ) void {
        self.encodeMatmulNoBarrier(e, m, kind, repacked, repacked_off, rotated, sums, rows);
        e.barrier();
    }

    /// Runs rotate_in -> Metal 4 NAX K-contiguous matmul -> rotate_out using the caller's EXL3 scratch.
    pub fn encode(
        self: *const Pipelines,
        base: *const exl3.Pipelines,
        e: mtl.ComputeEncoder,
        m: exl3.Matrix,
        kind: FastKind,
        repacked: mtl.Buffer,
        repacked_off: usize,
        x: exl3.View,
        y: exl3.View,
        scratch: exl3.View,
        r: exl3.Rows,
    ) !void {
        const a = try exl3.matrixArgs(m, x, y, scratch, r);
        const rotated = scratch;
        const sums = exl3.View{
            .buffer = scratch.buffer,
            .offset = scratch.offset + try exl3.rotatedBytes(m.k, r.count),
        };
        const bias = m.bias orelse m.svh;

        // Stage 1: rotate_in (same exact kernel as exl3_projection).
        e.setPipeline(base.rotate_in);
        exl3.bind(e, x, 0);
        exl3.bind(e, m.suh, 1);
        exl3.bind(e, rotated, 2);
        e.setValue(a, 3);
        exl3.bind(e, scratch, 4);
        exl3.bind(e, scratch, 5);
        exl3.bind(e, scratch, 6);
        e.dispatchGroups(mtl.Size.of(m.k / 128, r.count, 1), mtl.Size.of(32, 1, 1));
        e.barrier();

        // Stage 2: Metal 4 NAX K-contiguous matmul (1x-W m8/m16/m32/m64 for <=64 rows, prefill for >64).
        const kp = &self.kinds[@backingInt(kind)];
        const na = NaxArgs{ .rows = @intCast(r.count), .k = @intCast(m.k), .n = @intCast(m.n) };
        if (r.count <= 64) {
            const pipe = if (r.count <= 8) kp.m8 else if (r.count <= 16) kp.m16 else if (r.count <= 32) kp.m32 else kp.m64;
            e.setPipeline(pipe);
            exl3.bind(e, rotated, 0);
            e.setBuffer(repacked, repacked_off, 1);
            exl3.bind(e, sums, 2);
            e.setValue(na, 3);
            e.dispatchGroups(mtl.Size.of(m.n / 32, 1, 1), mtl.Size.of(256, 1, 1));
        } else {
            e.setPipeline(kp.prefill);
            exl3.bind(e, rotated, 0);
            e.setBuffer(repacked, repacked_off, 1);
            exl3.bind(e, sums, 2);
            e.setValue(na, 3);
            e.dispatchGroups(mtl.Size.of(m.n / 32, (r.count + 31) / 32, 1), mtl.Size.of(128, 1, 1));
        }
        e.barrier();

        // Stage 3: rotate_out (same exact kernel as exl3_projection).
        e.setPipeline(base.rotate_out);
        exl3.bind(e, sums, 0);
        exl3.bind(e, m.svh, 1);
        exl3.bind(e, bias, 2);
        exl3.bind(e, y, 3);
        e.setValue(a, 4);
        exl3.bind(e, scratch, 5);
        exl3.bind(e, scratch, 6);
        exl3.bind(e, scratch, 7);
        e.dispatchGroups(mtl.Size.of(m.n / 128, r.count, 1), mtl.Size.of(32, 1, 1));
        e.barrier();
    }
};
