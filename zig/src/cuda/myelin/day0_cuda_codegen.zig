//! Launch-parameterized CUDA C++ variant synthesizer for all 8 Day-0 OpenKinds via runtime NVRTC JIT.
const std = @import("std");
const Driver = @import("../driver.zig").Driver;
const Module = @import("../module.zig").Module;
const Function = @import("../module.zig").Function;
const nvrtc = @import("nvrtc.zig");
const ls = @import("launch_spec.zig");
const sandbox = @import("sandbox.zig");
const emit = @import("day0_cuda_codegen_emit.zig");
const Allocator = std.mem.Allocator;

pub const OpenKind = enum(u8) {
    day0_qmv = 0,
    day0_qmm = 1,
    day0_gemv = 2,
    day0_gemm = 3,
    day0_add_norm = 4,
    day0_attn = 5,
    day0_prefill = 6,
    day0_deltanet = 7,
    day0_gate_up = 8,
    day0_moe_bf16 = 9,

    pub const all = [_]OpenKind{
        .day0_qmv,
        .day0_qmm,
        .day0_gemv,
        .day0_gemm,
        .day0_add_norm,
        .day0_attn,
        .day0_prefill,
        .day0_deltanet,
        .day0_gate_up,
        .day0_moe_bf16,
    };

    pub fn name(k: OpenKind) []const u8 {
        return switch (k) {
            .day0_qmv => "day0_qmv",
            .day0_qmm => "day0_qmm",
            .day0_gemv => "day0_gemv",
            .day0_gemm => "day0_gemm",
            .day0_add_norm => "day0_add_norm",
            .day0_attn => "day0_attn",
            .day0_prefill => "day0_prefill",
            .day0_deltanet => "day0_deltanet",
            .day0_gate_up => "day0_gate_up",
            .day0_moe_bf16 => "day0_moe_bf16",
        };
    }

    pub fn entry(k: OpenKind) [:0]const u8 {
        return switch (k) {
            .day0_qmv => "day0_cuda_qmv_affine",
            .day0_qmm => "day0_cuda_qmm_affine",
            .day0_gemv => "day0_cuda_gemv_bf16",
            .day0_gemm => "day0_cuda_gemm_bf16",
            .day0_add_norm => "day0_cuda_fused_add_norm",
            .day0_attn => "day0_cuda_gqa_attn",
            .day0_prefill => "day0_cuda_gqa_prefill",
            .day0_deltanet => "day0_cuda_gdn_step",
            .day0_gate_up => "day0_cuda_fused_gate_up_silu",
            .day0_moe_bf16 => "day0_cuda_moe_linear_bf16",
        };
    }

    pub fn fromName(s: []const u8) ?OpenKind {
        for (all) |k| if (std.mem.eql(u8, k.name(), s)) return k;
        return null;
    }

    pub fn fromInt(v: u8) ?OpenKind {
        if (v >= all.len) return null;
        return @fromBackingInt(@intCast(v));
    }
};

pub const OpenKey = struct {
    kind: OpenKind,
    k: u32,
    n: u32,
    bits: u8 = 0,
    group: u16 = 0,

    pub fn eql(a: OpenKey, b: OpenKey) bool {
        return a.kind == b.kind and a.k == b.k and a.n == b.n and a.bits == b.bits and a.group == b.group;
    }

    pub fn formatName(self: OpenKey, buf: []u8) []const u8 {
        if (self.bits > 0) {
            return std.fmt.bufPrint(buf, "{s}_{d}x{d}_q{d}g{d}", .{ self.kind.name(), self.k, self.n, self.bits, self.group }) catch self.kind.name();
        }
        return std.fmt.bufPrint(buf, "{s}_{d}x{d}", .{ self.kind.name(), self.k, self.n }) catch self.kind.name();
    }
};

/// Parameterized CUDA C++ schedule genome across SM architectures (80/86/89/110/120/121).
pub const CudaGenome = struct {
    block_x: u16 = 128,
    warps: u8 = 4,
    cols_per_warp: u8 = 1,
    unroll: u8 = 1,
    vec_width: u8 = 4,
    tile_m: u8 = 32,
    tile_n: u8 = 32,
    tile_k: u8 = 16,
    smem_stages: u8 = 0,
    sm_arch: u16 = 120,
    use_mma: bool = false,
    use_cp_async: bool = false,

    pub fn eql(a: CudaGenome, b: CudaGenome) bool {
        return a.block_x == b.block_x and a.warps == b.warps and a.cols_per_warp == b.cols_per_warp and
            a.unroll == b.unroll and a.vec_width == b.vec_width and a.tile_m == b.tile_m and
            a.tile_n == b.tile_n and a.tile_k == b.tile_k and a.smem_stages == b.smem_stages and
            a.sm_arch == b.sm_arch and a.use_mma == b.use_mma and a.use_cp_async == b.use_cp_async;
    }
};

/// Extended launch metadata combining `launch_spec.LaunchSpec` with Day-0 work-distribution hints.
pub const Day0LaunchSpec = struct {
    base: ls.LaunchSpec = .{},
    cols_per_warp: u32 = 1,
    tile_m: u32 = 32,
    tile_n: u32 = 32,
    tile_k: u32 = 16,
};

pub const CompiledCandidate = struct {
    mod: Module,
    func: Function,
    launch: Day0LaunchSpec,
    max_threads: u32,
    source: []u8,
    sha256: [64]u8,
    genome: CudaGenome,

    pub fn deinit(self: *CompiledCandidate, gpa: Allocator) void {
        self.mod.unload();
        gpa.free(self.source);
    }
};

/// Canonicalizes SM architecture to supported targets (80/86/89/110/120/121) while allowing any 70..200.
pub fn normalizeSm(sm: u32) u16 {
    if (sm < 70) return 80;
    if (sm > 200) return 121;
    return @intCast(sm);
}

pub fn defaultGenome(kind: OpenKind, sm: u32) CudaGenome {
    const arch = normalizeSm(sm);
    return switch (kind) {
        .day0_qmv => .{ .block_x = 128, .warps = 4, .cols_per_warp = 1, .unroll = 1, .vec_width = 4, .tile_m = 1, .tile_n = 1, .tile_k = 16, .smem_stages = 0, .sm_arch = arch },
        .day0_qmm => .{ .block_x = 128, .warps = 4, .cols_per_warp = 1, .unroll = 1, .vec_width = 4, .tile_m = 4, .tile_n = 1, .tile_k = 16, .smem_stages = 0, .sm_arch = arch },
        .day0_gemv => .{ .block_x = 128, .warps = 4, .cols_per_warp = 1, .unroll = 1, .vec_width = 4, .tile_m = 1, .tile_n = 1, .tile_k = 16, .smem_stages = 0, .sm_arch = arch },
        .day0_gemm => .{ .block_x = 128, .warps = 4, .cols_per_warp = 1, .unroll = 1, .vec_width = 4, .tile_m = 32, .tile_n = 32, .tile_k = 16, .smem_stages = 1, .sm_arch = arch },
        .day0_add_norm => .{ .block_x = 256, .warps = 8, .cols_per_warp = 1, .unroll = 1, .vec_width = 4, .tile_m = 1, .tile_n = 1, .tile_k = 4, .smem_stages = 0, .sm_arch = arch },
        .day0_attn, .day0_prefill => .{ .block_x = 128, .warps = 4, .cols_per_warp = 1, .unroll = 1, .vec_width = 2, .tile_m = 1, .tile_n = 1, .tile_k = 1, .smem_stages = 0, .sm_arch = arch },
        .day0_deltanet => .{ .block_x = 32, .warps = 1, .cols_per_warp = 1, .unroll = 1, .vec_width = 4, .tile_m = 1, .tile_n = 1, .tile_k = 4, .smem_stages = 0, .sm_arch = arch },
        .day0_gate_up => .{ .block_x = 64, .warps = 2, .cols_per_warp = 1, .unroll = 1, .vec_width = 4, .tile_m = 1, .tile_n = 1, .tile_k = 16, .smem_stages = 0, .sm_arch = arch },
        .day0_moe_bf16 => .{ .block_x = 128, .warps = 4, .cols_per_warp = 1, .unroll = 1, .vec_width = 4, .tile_m = 1, .tile_n = 1, .tile_k = 16, .smem_stages = 0, .sm_arch = arch },
    };
}

/// Clamps every gene to a valid, deadlock-free, shared-memory-safe configuration for `key`.
pub fn normalizeGenome(key: OpenKey, raw: CudaGenome) CudaGenome {
    var g = raw;
    g.sm_arch = normalizeSm(g.sm_arch);
    if (g.sm_arch < 80) {
        g.use_mma = false;
        g.use_cp_async = false;
    }
    g.unroll = clampPow2(g.unroll, 1, 4);
    g.vec_width = clampPow2(g.vec_width, 1, 4);
    switch (key.kind) {
        .day0_qmv => {
            g.warps = clampPow2(g.warps, 2, 16);
            g.block_x = @as(u16, g.warps) * 32;
            g.cols_per_warp = clampPow2(g.cols_per_warp, 1, 8);
            g.smem_stages = if (g.smem_stages > 0 and key.k <= 8192) 1 else 0;
            g.tile_m = 1;
            g.tile_n = g.cols_per_warp;
            g.tile_k = 16;
        },
        .day0_qmm => {
            g.warps = clampPow2(g.warps, 2, 16);
            g.block_x = @as(u16, g.warps) * 32;
            g.cols_per_warp = clampPow2(g.cols_per_warp, 1, 4);
            g.tile_m = clampPow2(g.tile_m, 2, 16);
            g.tile_n = g.cols_per_warp;
            g.tile_k = 16;
            const need_bytes: u64 = @as(u64, g.tile_m) * @as(u64, key.k) * 2;
            g.smem_stages = if (g.smem_stages > 0 and need_bytes <= 32768) 1 else 0;
        },
        .day0_gemv => {
            g.warps = clampPow2(g.warps, 2, 16);
            g.block_x = @as(u16, g.warps) * 32;
            g.cols_per_warp = clampPow2(g.cols_per_warp, 1, 8);
            g.vec_width = if (g.vec_width >= 4) 4 else 2;
            g.smem_stages = if (g.smem_stages > 0 and key.k <= 16384) 1 else 0;
            g.tile_m = 1;
            g.tile_n = g.cols_per_warp;
            g.tile_k = 16;
        },
        .day0_gemm => {
            g.warps = clampPow2(g.warps, 2, 8);
            g.block_x = @as(u16, g.warps) * 32;
            g.tile_m = clampPow2(g.tile_m, 16, 64);
            g.tile_n = clampPow2(g.tile_n, 16, 64);
            g.tile_k = clampPow2(g.tile_k, 8, 32);
            g.cols_per_warp = 1;
            if (g.use_mma and g.sm_arch >= 80) {
                g.warps = if (g.warps >= 8 and g.tile_m >= 64) 8 else 4;
                g.block_x = @as(u16, g.warps) * 32;
                g.tile_m = if (g.tile_m >= 64) 64 else 32;
                g.tile_n = if (g.tile_n >= 64) 64 else 32;
                g.tile_k = 16;
                g.smem_stages = 2;
                g.use_cp_async = true;
            } else {
                g.use_mma = false;
                g.smem_stages = if (g.smem_stages >= 2) 2 else 1;
                const per_stage: u32 = (@as(u32, g.tile_m) + @as(u32, g.tile_n)) * (@as(u32, g.tile_k) + 1) * 4;
                if (@as(u32, g.smem_stages) * per_stage > 45056) g.smem_stages = 1;
                if (per_stage > 45056) g.tile_k = 16;
            }
        },
        .day0_add_norm => {
            // Keep 8-warp (256-thread) reduction tree identical to day0_cuda_fused_add_norm baseline.
            g.warps = 8;
            g.block_x = 256;
            g.cols_per_warp = 1;
            g.smem_stages = if (g.smem_stages > 0 and key.k <= 16384) 1 else 0;
            g.tile_m = 1;
            g.tile_n = 1;
            g.tile_k = 4;
        },
        .day0_attn, .day0_prefill => {
            g.warps = 4;
            g.block_x = 128;
            g.cols_per_warp = 1;
            g.tile_m = 1;
            g.tile_n = 1;
            g.tile_k = clampPow2(g.tile_k, 1, 4);
            g.smem_stages = if (g.smem_stages > 0) 1 else 0;
        },
        .day0_deltanet => {
            g.use_mma = false;
            g.use_cp_async = false;
            g.warps = clampPow2(g.warps, 1, 8);
            if (key.n > 0 and g.warps > key.n) g.warps = clampPow2(@intCast(@min(key.n, 8)), 1, 8);
            g.block_x = @as(u16, g.warps) * 32;
            g.cols_per_warp = g.warps;
            g.smem_stages = if (g.smem_stages > 0 and g.warps > 1 and key.k <= 256) 1 else 0;
            g.tile_m = 1;
            g.tile_n = g.warps;
            g.tile_k = 4;
        },
        .day0_gate_up, .day0_moe_bf16 => {
            g.use_mma = false;
            g.warps = clampPow2(g.warps, 2, 8);
            g.block_x = @as(u16, g.warps) * 32;
            g.cols_per_warp = clampPow2(g.cols_per_warp, 1, 4);
            g.vec_width = if (g.vec_width >= 4) 4 else 2;
            g.smem_stages = if (g.smem_stages > 0 and key.k <= 16384) 1 else 0;
            if (key.kind != .day0_gate_up or g.smem_stages == 0 or g.sm_arch < 80) g.use_cp_async = false;
            g.tile_m = 1;
            g.tile_n = g.cols_per_warp;
            g.tile_k = 16;
        },
    }
    if (key.kind != .day0_gemm) g.use_mma = false;
    if (key.kind != .day0_gemm and key.kind != .day0_gate_up) g.use_cp_async = false;
    return g;
}

/// Parses `MYELIN_BLOCK`, `MYELIN_SMEM`, `MYELIN_COLS`, and `MYELIN_TILE` metadata from synthesized CUDA source.
pub fn parseDay0LaunchSpec(src: []const u8) Day0LaunchSpec {
    var out: Day0LaunchSpec = .{ .base = ls.parseLaunchSpec(src) };
    var lines = std.mem.splitScalar(u8, src, '\n');
    while (lines.next()) |raw| {
        const line = std.mem.trim(u8, raw, " \t\r");
        if (std.mem.indexOf(u8, line, "MYELIN_COLS:")) |pos| {
            const rest = std.mem.trim(u8, line[pos + "MYELIN_COLS:".len ..], " \t;");
            const end = std.mem.indexOfAny(u8, rest, " \t;,") orelse rest.len;
            if (std.fmt.parseInt(u32, rest[0..end], 10)) |v| {
                if (v > 0 and v <= 32) out.cols_per_warp = v;
            } else |_| {}
        }
        if (std.mem.indexOf(u8, line, "MYELIN_TILE:")) |pos| {
            const rest = std.mem.trim(u8, line[pos + "MYELIN_TILE:".len ..], " \t");
            var parts = std.mem.splitScalar(u8, rest, ',');
            var dims = [3]u32{ out.tile_m, out.tile_n, out.tile_k };
            var i: usize = 0;
            while (parts.next()) |p| : (i += 1) {
                if (i >= 3) break;
                if (std.fmt.parseInt(u32, std.mem.trim(u8, p, " \t;"), 10)) |v| {
                    if (v > 0 and v <= 128) dims[i] = v;
                } else |_| {}
            }
            out.tile_m = dims[0];
            out.tile_n = dims[1];
            out.tile_k = dims[2];
        }
    }
    return out;
}

/// Generates a curated SM-aware initial search sweep (up to `out.len` unique normalized genomes) for `key`.
pub fn curatedSweep(key: OpenKey, sm: u32, out: []CudaGenome) usize {
    const arch = normalizeSm(sm);
    const high_occ: u8 = if (arch >= 120) 8 else 4;
    var n: usize = 0;
    const raw_list: []const CudaGenome = switch (key.kind) {
        .day0_qmv => &.{
            .{ .warps = 4, .cols_per_warp = 2, .unroll = 2, .smem_stages = 1, .sm_arch = arch },
            .{ .warps = 8, .cols_per_warp = 2, .unroll = 2, .smem_stages = 1, .sm_arch = arch },
            .{ .warps = 8, .cols_per_warp = 4, .unroll = 2, .smem_stages = 1, .sm_arch = arch },
            .{ .warps = 4, .cols_per_warp = 4, .unroll = 4, .smem_stages = 0, .sm_arch = arch },
            .{ .warps = high_occ, .cols_per_warp = 1, .unroll = 4, .smem_stages = 1, .sm_arch = arch },
            .{ .warps = 16, .cols_per_warp = 2, .unroll = 2, .smem_stages = 1, .sm_arch = arch },
        },
        .day0_qmm => &.{
            .{ .warps = 2, .cols_per_warp = 1, .tile_m = 4, .unroll = 4, .smem_stages = 0, .sm_arch = arch },
            .{ .warps = 4, .cols_per_warp = 2, .tile_m = 4, .unroll = 2, .smem_stages = 1, .sm_arch = arch },
            .{ .warps = 8, .cols_per_warp = 2, .tile_m = 8, .unroll = 2, .smem_stages = 1, .sm_arch = arch },
            .{ .warps = 4, .cols_per_warp = 4, .tile_m = 4, .unroll = 2, .smem_stages = 0, .sm_arch = arch },
            .{ .warps = 8, .cols_per_warp = 1, .tile_m = 8, .unroll = 4, .smem_stages = 0, .sm_arch = arch },
            .{ .warps = 8, .cols_per_warp = 2, .tile_m = 4, .unroll = 4, .smem_stages = 1, .sm_arch = arch },
        },
        .day0_gemv => &.{
            .{ .warps = 2, .cols_per_warp = 1, .unroll = 4, .vec_width = 4, .smem_stages = 0, .sm_arch = arch },
            .{ .warps = 4, .cols_per_warp = 1, .unroll = 4, .vec_width = 4, .smem_stages = 1, .sm_arch = arch },
            .{ .warps = 4, .cols_per_warp = 2, .unroll = 2, .vec_width = 4, .smem_stages = 1, .sm_arch = arch },
            .{ .warps = 8, .cols_per_warp = 2, .unroll = 2, .vec_width = 4, .smem_stages = 1, .sm_arch = arch },
            .{ .warps = 8, .cols_per_warp = 4, .unroll = 2, .vec_width = 4, .smem_stages = 1, .sm_arch = arch },
            .{ .warps = 4, .cols_per_warp = 4, .unroll = 4, .vec_width = 4, .smem_stages = 0, .sm_arch = arch },
        },
        .day0_gemm => &.{
            .{ .warps = 4, .tile_m = 32, .tile_n = 32, .tile_k = 16, .unroll = 2, .smem_stages = 2, .sm_arch = arch, .use_mma = (arch >= 80), .use_cp_async = (arch >= 80) },
            .{ .warps = 4, .tile_m = 32, .tile_n = 64, .tile_k = 16, .unroll = 2, .smem_stages = 2, .sm_arch = arch, .use_mma = (arch >= 80), .use_cp_async = (arch >= 80) },
            .{ .warps = 8, .tile_m = 64, .tile_n = 64, .tile_k = 16, .unroll = 2, .smem_stages = 2, .sm_arch = arch, .use_mma = (arch >= 80), .use_cp_async = (arch >= 80) },
            .{ .warps = 4, .tile_m = 32, .tile_n = 32, .tile_k = 16, .unroll = 2, .smem_stages = 2, .sm_arch = arch },
            .{ .warps = 8, .tile_m = 64, .tile_n = 32, .tile_k = 16, .unroll = 2, .smem_stages = 2, .sm_arch = arch },
            .{ .warps = 8, .tile_m = 32, .tile_n = 64, .tile_k = 16, .unroll = 2, .smem_stages = 2, .sm_arch = arch },
            .{ .warps = 4, .tile_m = 32, .tile_n = 32, .tile_k = 32, .unroll = 4, .smem_stages = 1, .sm_arch = arch },
        },
        .day0_add_norm => &.{
            .{ .warps = 8, .unroll = 2, .vec_width = 4, .smem_stages = 1, .sm_arch = arch },
            .{ .warps = 8, .unroll = 4, .vec_width = 4, .smem_stages = 1, .sm_arch = arch },
            .{ .warps = 8, .unroll = 2, .vec_width = 4, .smem_stages = 0, .sm_arch = arch },
            .{ .warps = 8, .unroll = 4, .vec_width = 4, .smem_stages = 0, .sm_arch = arch },
        },
        .day0_attn, .day0_prefill => &.{
            .{ .warps = 4, .unroll = 2, .vec_width = 2, .tile_k = 1, .smem_stages = 0, .sm_arch = arch },
            .{ .warps = 4, .unroll = 4, .vec_width = 4, .tile_k = 2, .smem_stages = 0, .sm_arch = arch },
            .{ .warps = 4, .unroll = 2, .vec_width = 4, .tile_k = 4, .smem_stages = 0, .sm_arch = arch },
            .{ .warps = 4, .unroll = 4, .vec_width = 2, .tile_k = 1, .smem_stages = 1, .sm_arch = arch },
        },
        .day0_deltanet => &.{
            .{ .warps = 2, .cols_per_warp = 2, .unroll = 2, .smem_stages = 1, .sm_arch = arch },
            .{ .warps = 4, .cols_per_warp = 4, .unroll = 2, .smem_stages = 1, .sm_arch = arch },
            .{ .warps = 8, .cols_per_warp = 8, .unroll = 2, .smem_stages = 1, .sm_arch = arch },
            .{ .warps = 4, .cols_per_warp = 4, .unroll = 4, .smem_stages = 0, .sm_arch = arch },
            .{ .warps = 1, .cols_per_warp = 1, .unroll = 4, .smem_stages = 0, .sm_arch = arch },
        },
        .day0_gate_up => &.{
            .{ .warps = 4, .cols_per_warp = 2, .unroll = 2, .smem_stages = 1, .sm_arch = arch, .use_cp_async = (arch >= 80) },
            .{ .warps = 8, .cols_per_warp = 2, .unroll = 2, .smem_stages = 1, .sm_arch = arch, .use_cp_async = (arch >= 80) },
            .{ .warps = 4, .cols_per_warp = 4, .unroll = 2, .smem_stages = 1, .sm_arch = arch, .use_cp_async = false },
            .{ .warps = 2, .cols_per_warp = 2, .unroll = 4, .smem_stages = 0, .sm_arch = arch, .use_cp_async = false },
        },
        .day0_moe_bf16 => &.{
            .{ .warps = 4, .cols_per_warp = 2, .unroll = 2, .smem_stages = 1, .sm_arch = arch },
            .{ .warps = 8, .cols_per_warp = 2, .unroll = 2, .smem_stages = 1, .sm_arch = arch },
            .{ .warps = 4, .cols_per_warp = 4, .unroll = 2, .smem_stages = 1, .sm_arch = arch },
            .{ .warps = 4, .cols_per_warp = 2, .unroll = 4, .smem_stages = 0, .sm_arch = arch },
        },
    };
    for (raw_list) |cand| {
        const norm = normalizeGenome(key, cand);
        if (containsGenome(out[0..n], norm)) continue;
        if (n >= out.len) break;
        out[n] = norm;
        n += 1;
    }
    return n;
}

/// Deterministic 1-2 gene evolutionary mutation driven by caller PRNG state.
pub fn mutateGenome(key: OpenKey, base: CudaGenome, rng: *u64) CudaGenome {
    var g = base;
    const flips: usize = 1 + @as(usize, @intCast(nextRand(rng) & 1));
    for (0..flips) |_| {
        const gene = nextRand(rng) % 8;
        switch (gene) {
            0 => g.warps = pick(u8, &.{ 1, 2, 4, 8, 16 }, rng),
            1 => g.cols_per_warp = pick(u8, &.{ 1, 2, 4, 8 }, rng),
            2 => g.unroll = pick(u8, &.{ 1, 2, 4 }, rng),
            3 => g.vec_width = pick(u8, &.{ 1, 2, 4 }, rng),
            4 => g.tile_m = pick(u8, &.{ 2, 4, 8, 16, 32, 64 }, rng),
            5 => g.tile_n = pick(u8, &.{ 16, 32, 64 }, rng),
            6 => {
                g.tile_k = pick(u8, &.{ 1, 2, 4, 8, 16, 32 }, rng);
                g.smem_stages = pick(u8, &.{ 0, 1, 2 }, rng);
            },
            else => {
                g.use_mma = (nextRand(rng) & 1) != 0;
                g.use_cp_async = (nextRand(rng) & 1) != 0;
            },
        }
    }
    return normalizeGenome(key, g);
}

/// Synthesizes self-contained headerless CUDA C++ source for `(key, genome)`.
pub fn emitSource(a: Allocator, key: OpenKey, raw_genome: CudaGenome) ![]u8 {
    const g = normalizeGenome(key, raw_genome);
    var w: std.Io.Writer.Allocating = .init(a);
    errdefer w.deinit();
    try emit.writeVariant(&w.writer, key, g);
    return w.toOwnedSlice();
}

/// Synthesizes, statically validates, NVRTC-compiles (IEEE, never fast-math), and loads a CUDA candidate module.
pub fn compileGenome(
    gpa: Allocator,
    d: *const Driver,
    nv: *const nvrtc.Nvrtc,
    key: OpenKey,
    raw_genome: CudaGenome,
    max_smem_optin: u32,
    err_buf: []u8,
    err_len: *usize,
) !CompiledCandidate {
    const g = normalizeGenome(key, raw_genome);
    const src = try emitSource(gpa, key, g);
    errdefer gpa.free(src);
    const entry = key.kind.entry();
    const loaded = try sandbox.compileAndLoadCuda(gpa, d, nv, g.sm_arch, entry, src, max_smem_optin, err_buf, err_len);
    const spec = parseDay0LaunchSpec(src);
    return .{
        .mod = loaded.mod,
        .func = loaded.func,
        .launch = spec,
        .max_threads = loaded.max_threads,
        .source = src,
        .sha256 = sandbox.sha256Hex(src),
        .genome = g,
    };
}

fn containsGenome(haystack: []const CudaGenome, needle: CudaGenome) bool {
    for (haystack) |g| if (g.eql(needle)) return true;
    return false;
}

fn clampPow2(v: u8, lo: u8, hi: u8) u8 {
    var x = v;
    if (x < lo) x = lo;
    if (x > hi) x = hi;
    var p: u8 = lo;
    while (p < x and p < hi) : (p *|= 2) {}
    return @min(p, hi);
}

fn nextRand(state: *u64) u64 {
    var x = state.*;
    if (x == 0) x = 0x9e3779b97f4a7c15;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    state.* = x;
    return x *% 0x2545F4914F6CDD1D;
}

fn pick(comptime T: type, vals: []const T, rng: *u64) T {
    return vals[@intCast(nextRand(rng) % vals.len)];
}
