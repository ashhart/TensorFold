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

    pub fn deinit(self: *KindPipes) void {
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

pub const Pipelines = struct {
    repack: mtl.Pipeline,
    kinds: [std.enums.values(FastKind).len]KindPipes,

    pub fn load(device: mtl.Device) !Pipelines {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const lib = try mtl.Library.fromSource(device, ks.core_exl3_nax, mtl.CompileOptions.mlx());
        defer lib.deinit();
        const repack = try mtl.Pipeline.init(device, lib, "tf_exl3_repack_k", false);
        errdefer repack.deinit();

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
            const n8 = try std.fmt.bufPrintSentinel(&b0, "tf_exl3_nax_{s}_m8", .{@tagName(k)}, 0);
            const n16 = try std.fmt.bufPrintSentinel(&b1, "tf_exl3_nax_{s}_m16", .{@tagName(k)}, 0);
            const n32 = try std.fmt.bufPrintSentinel(&b2, "tf_exl3_nax_{s}_m32", .{@tagName(k)}, 0);
            const n64 = try std.fmt.bufPrintSentinel(&b3, "tf_exl3_nax_{s}_m64", .{@tagName(k)}, 0);
            const npf = try std.fmt.bufPrintSentinel(&b4, "tf_exl3_nax_{s}_prefill", .{@tagName(k)}, 0);
            const m8 = try mtl.Pipeline.init(device, lib, n8, false);
            errdefer m8.deinit();
            const m16 = try mtl.Pipeline.init(device, lib, n16, false);
            errdefer m16.deinit();
            const m32 = try mtl.Pipeline.init(device, lib, n32, false);
            errdefer m32.deinit();
            const m64 = try mtl.Pipeline.init(device, lib, n64, false);
            errdefer m64.deinit();
            const pf = try mtl.Pipeline.init(device, lib, npf, false);
            kinds[i] = .{ .m8 = m8, .m16 = m16, .m32 = m32, .m64 = m64, .prefill = pf };
            built += 1;
        }
        return .{ .repack = repack, .kinds = kinds };
    }

    pub fn deinit(self: *Pipelines) void {
        for (&self.kinds) |*kp| kp.deinit();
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
        if (rows <= 8) {
            e.setPipeline(kp.m8);
            exl3.bind(e, rotated, 0);
            e.setBuffer(repacked, repacked_off, 1);
            exl3.bind(e, sums, 2);
            e.setValue(na, 3);
            e.dispatchGroups(mtl.Size.of(m.n / 32, 1, 1), mtl.Size.of(256, 1, 1));
        } else if (rows <= 16) {
            e.setPipeline(kp.m16);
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
