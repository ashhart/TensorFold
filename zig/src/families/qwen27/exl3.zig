//! Native Metal EXL3 weight loading, fast BF16 backbone, and Metal 4 NAX EXL3 MoE dispatch for Qwen3.5 checkpoints.
const std = @import("std");
const mtl = @import("metal");
const core = @import("core");
const cp = core.checkpoint_metal;
const proj = core.exl3_projection;
const nax_mod = core.exl3_nax;
const format = core.exl3_format;
const markers = core.exl3_load.markers;
const profile = core.gpu_profile;
const source = @import("qwen_runtime_sources");
const cfg = @import("config.zig");
const wts = @import("gpu_weights.zig");
const Frame = @import("gpu_frame.zig").Frame;
const projection = @import("projection.zig");

pub const Bf16Mat = projection.Exl3Bf16Mat;
pub const NaxRepack = projection.Exl3NaxRepack;
pub const Exl3Entry = projection.Exl3Entry;
pub const Exl3Mat = projection.Exl3Mat;
pub const Exl3Run = projection.Exl3Run;
pub const Exl3Linear = projection.Exl3Linear;

pub const Exl3Moe = struct {
    router: Bf16Mat,
    shared_gate: Bf16Mat,
    shared_g: ?Bf16Mat = null,
    shared_u: ?Bf16Mat = null,
    shared_down: ?Bf16Mat = null,
    shared_affine: bool = false,
    slab: mtl.Buffer,
    gate_desc: mtl.Buffer,
    up_desc: mtl.Buffer,
    down_desc: mtl.Buffer,
    nax_cb: u8,
};

const Bf16Args = extern struct {
    k: u32,
    n: u32,
    rows: u32,
    x_stride: u32,
    y_stride: u32,
    y_col: u32,
};

const Bf16FastArgs = extern struct {
    rows: u32,
    n: u32,
    k: u32,
    ldy: u32,
    col_off: u32,
    act_mode: u32 = 0,
    streams: u32 = 1,
    pad0: u32 = 0,
};

const MoeArgs = extern struct {
    rows: u32,
    hidden: u32,
    num_experts: u32,
    top_k: u32,
    moe_inter: u32,
    has_shared: u32,
};

const MoeNaxArgs = extern struct {
    rows: u32,
    hidden: u32,
    num_experts: u32,
    top_k: u32,
    moe_inter: u32,
    use_buckets: u32,
};

const ExpertDesc = extern struct {
    trellis: u64,
    su: u64,
    sv: u64,
    bias: u64 = 0,
    tile_k_stride: u64,
    tile_n_stride: u64,
    halves: u32,
    codebook: u32,
    su_signs: u32,
    sv_signs: u32,
    has_bias: u32 = 0,
    reserved: u32 = 0,
};

const bf16_proj_source =
    \\#include <metal_stdlib>
    \\using namespace metal;
    \\struct Bf16Args {
    \\    uint k;
    \\    uint n;
    \\    uint rows;
    \\    uint x_stride;
    \\    uint y_stride;
    \\    uint y_col;
    \\};
    \\kernel void q27_exl3_bf16_proj(
    \\    device const bfloat* x [[buffer(0)]],
    \\    device const bfloat* w [[buffer(1)]],
    \\    device bfloat* y [[buffer(2)]],
    \\    constant Bf16Args& a [[buffer(3)]],
    \\    uint2 gid [[threadgroup_position_in_grid]],
    \\    uint lane [[thread_index_in_simdgroup]]
    \\) {
    \\    uint col = gid.x;
    \\    uint row = gid.y;
    \\    if (col >= a.n || row >= a.rows) return;
    \\    device const bfloat* xp = x + (ulong)row * a.x_stride;
    \\    device const bfloat* wp = w + (ulong)col * a.k;
    \\    float acc = 0.0f;
    \\    for (uint i = lane; i < a.k; i += 32) {
    \\        acc = fma(float(xp[i]), float(wp[i]), acc);
    \\    }
    \\    acc = simd_sum(acc);
    \\    if (lane == 0) {
    \\        y[(ulong)row * a.y_stride + a.y_col + col] = bfloat(acc);
    \\    }
    \\}
;

/// 64 MiB shared scratch holds 64 lm_head rows or 1000+ MLP rows without overflowing.
const scratch_bytes: usize = 64 << 20;
const moe_chunk_rows: u32 = 4096;

fn align16(v: usize) usize {
    return std.mem.alignForward(usize, v, 16);
}

fn moeScratchBytes(c: cfg.Config, rows: usize) usize {
    const pairs = rows * c.top_k;
    const act_bytes = align16(pairs * c.moe_intermediate * 2);
    const stage1 = align16(pairs * c.hidden * 2) * 2 + align16(pairs * c.moe_intermediate * 4) * 2;
    const stage2 = align16(pairs * c.hidden * 4);
    const buckets = align16(pairs * 16) + align16(pairs * 4) * 2 + 16;
    return act_bytes + @max(stage1, stage2) + buckets + 256;
}

const MoeOffsets = struct {
    act: usize,
    xrg: usize,
    xru: usize,
    sg: usize,
    su: usize,
    sd: usize,
    buckets: usize,
    bpairs: usize,
    p2s: usize,
    bcount: usize,
};

fn moeScratchOffsets(pairs: usize, hidden: usize, inter: usize) MoeOffsets {
    const act_bytes = align16(pairs * inter * 2);
    const xrg = act_bytes;
    const xru = xrg + align16(pairs * hidden * 2);
    const sg = xru + align16(pairs * hidden * 2);
    const su = sg + align16(pairs * inter * 4);
    const stage1 = align16(pairs * hidden * 2) * 2 + align16(pairs * inter * 4) * 2;
    const stage2 = align16(pairs * hidden * 4);
    const buckets = act_bytes + @max(stage1, stage2);
    const bpairs = buckets + align16(pairs * 16);
    const p2s = bpairs + align16(pairs * 4);
    return .{
        .act = 0,
        .xrg = xrg,
        .xru = xru,
        .sg = sg,
        .su = su,
        .sd = act_bytes,
        .buckets = buckets,
        .bpairs = bpairs,
        .p2s = p2s,
        .bcount = p2s + align16(pairs * 4),
    };
}

const Bf16NaxPipes = struct {
    gemm: mtl.Pipeline,
    gemm_sn: mtl.Pipeline,
    gu_swiglu: mtl.Pipeline,

    fn load(device: mtl.Device) ?Bf16NaxPipes {
        if (!device.tensorUnits()) return null;
        const lib = mtl.Library.fromSourceNoLog(device, source.bf16_nax, mtl.CompileOptions.mlx()) catch return null;
        defer lib.deinit();
        const gemm = mtl.Pipeline.initOptional(device, lib, "qwen4_bf16_nax_gemm", false) catch return null;
        errdefer gemm.deinit();
        const gemm_sn = mtl.Pipeline.initOptional(device, lib, "qwen4_bf16_nax_gemm_sn", false) catch return null;
        errdefer gemm_sn.deinit();
        const gu_swiglu = mtl.Pipeline.initOptional(device, lib, "qwen4_bf16_gu_swiglu_nax", false) catch return null;
        errdefer gu_swiglu.deinit();
        if (gemm.maxThreads() < 128 or gemm_sn.maxThreads() < 128 or gu_swiglu.maxThreads() < 128) return null;
        return .{ .gemm = gemm, .gemm_sn = gemm_sn, .gu_swiglu = gu_swiglu };
    }

    fn deinit(p: *Bf16NaxPipes) void {
        p.gu_swiglu.deinit();
        p.gemm_sn.deinit();
        p.gemm.deinit();
    }
};

const Bf16FastPipes = struct {
    gemv: [4]mtl.Pipeline,
    ksplit: [4]mtl.Pipeline,
    gu_swiglu: [4]mtl.Pipeline,
    nax: ?Bf16NaxPipes = null,

    fn load(device: mtl.Device) !Bf16FastPipes {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const bf16_src = source.bf16_proj ++ "\n" ++ source.bf16_proj_fused;
        const lib = try mtl.Library.fromSource(device, bf16_src, mtl.CompileOptions.mlx());
        defer lib.deinit();
        const g_names = [4][:0]const u8{ "qwen4_bf16_gemv_r1", "qwen4_bf16_gemv_r4", "qwen4_bf16_gemv_r8", "qwen4_bf16_gemv_r16" };
        const k_names = [4][:0]const u8{ "qwen4_bf16_ksplit_r1", "qwen4_bf16_ksplit_r4", "qwen4_bf16_ksplit_r8", "qwen4_bf16_ksplit_r16" };
        const u_names = [4][:0]const u8{ "qwen4_bf16_gu_swiglu_r1", "qwen4_bf16_gu_swiglu_r4", "qwen4_bf16_gu_swiglu_r8", "qwen4_bf16_gu_swiglu_r16" };
        var out: Bf16FastPipes = undefined;
        var g_done: usize = 0;
        var k_done: usize = 0;
        var u_done: usize = 0;
        errdefer {
            for (0..u_done) |i| out.gu_swiglu[i].deinit();
            for (0..k_done) |i| out.ksplit[i].deinit();
            for (0..g_done) |i| out.gemv[i].deinit();
        }
        for (g_names, 0..) |name, i| {
            out.gemv[i] = try mtl.Pipeline.init(device, lib, name, false);
            g_done += 1;
        }
        for (k_names, 0..) |name, i| {
            out.ksplit[i] = try mtl.Pipeline.init(device, lib, name, false);
            k_done += 1;
        }
        for (u_names, 0..) |name, i| {
            out.gu_swiglu[i] = try mtl.Pipeline.init(device, lib, name, false);
            u_done += 1;
        }
        out.nax = Bf16NaxPipes.load(device);
        return out;
    }

    fn deinit(p: *Bf16FastPipes) void {
        if (p.nax) |*n| n.deinit();
        for (p.gu_swiglu) |pipe| pipe.deinit();
        for (p.ksplit) |pipe| pipe.deinit();
        for (p.gemv) |pipe| pipe.deinit();
    }
};

const MoeNaxPipes = struct {
    bucket: mtl.Pipeline,
    route_bucket: mtl.Pipeline,
    gu: [3][5]mtl.Pipeline,
    down: [3][5]mtl.Pipeline,
    gu_fused: ?[3][2]mtl.Pipeline = null,

    fn load(device: mtl.Device) ?MoeNaxPipes {
        if (!device.tensorUnits()) return null;
        const nax_src = source.moe_exl3_nax ++ "\n" ++ source.moe_exl3_nax_fused;
        const lib = mtl.Library.fromSourceNoLog(device, nax_src, mtl.CompileOptions.mlx()) catch return null;
        defer lib.deinit();
        const gu_names = [3][5][:0]const u8{
            .{ "qwen4_moe_exl3_nax_gu_m1_mcg", "qwen4_moe_exl3_nax_gu_m8_mcg", "qwen4_moe_exl3_nax_gu_m16_mcg", "qwen4_moe_exl3_nax_gu_p32_mcg", "qwen4_moe_exl3_nax_gu_p64_mcg" },
            .{ "qwen4_moe_exl3_nax_gu_m1_mul1", "qwen4_moe_exl3_nax_gu_m8_mul1", "qwen4_moe_exl3_nax_gu_m16_mul1", "qwen4_moe_exl3_nax_gu_p32_mul1", "qwen4_moe_exl3_nax_gu_p64_mul1" },
            .{ "qwen4_moe_exl3_nax_gu_m1_mul1_8bpw", "qwen4_moe_exl3_nax_gu_m8_mul1_8bpw", "qwen4_moe_exl3_nax_gu_m16_mul1_8bpw", "qwen4_moe_exl3_nax_gu_p32_mul1_8bpw", "qwen4_moe_exl3_nax_gu_p64_mul1_8bpw" },
        };
        const dn_names = [3][5][:0]const u8{
            .{ "qwen4_moe_exl3_nax_down_m1_mcg", "qwen4_moe_exl3_nax_down_m8_mcg", "qwen4_moe_exl3_nax_down_m16_mcg", "qwen4_moe_exl3_nax_down_p32_mcg", "qwen4_moe_exl3_nax_down_p64_mcg" },
            .{ "qwen4_moe_exl3_nax_down_m1_mul1", "qwen4_moe_exl3_nax_down_m8_mul1", "qwen4_moe_exl3_nax_down_m16_mul1", "qwen4_moe_exl3_nax_down_p32_mul1", "qwen4_moe_exl3_nax_down_p64_mul1" },
            .{ "qwen4_moe_exl3_nax_down_m1_mul1_8bpw", "qwen4_moe_exl3_nax_down_m8_mul1_8bpw", "qwen4_moe_exl3_nax_down_m16_mul1_8bpw", "qwen4_moe_exl3_nax_down_p32_mul1_8bpw", "qwen4_moe_exl3_nax_down_p64_mul1_8bpw" },
        };
        const fused_names = [3][2][:0]const u8{
            .{ "qwen4_moe_exl3_nax_gu_p32_mcg_fused", "qwen4_moe_exl3_nax_gu_p64_mcg_fused" },
            .{ "qwen4_moe_exl3_nax_gu_p32_mul1_fused", "qwen4_moe_exl3_nax_gu_p64_mul1_fused" },
            .{ "qwen4_moe_exl3_nax_gu_p32_mul1_8bpw_fused", "qwen4_moe_exl3_nax_gu_p64_mul1_8bpw_fused" },
        };
        var out: MoeNaxPipes = undefined;
        out.gu_fused = null;
        out.bucket = mtl.Pipeline.initOptional(device, lib, "qwen4_moe_exl3_bucket", false) catch return null;
        errdefer out.bucket.deinit();
        out.route_bucket = mtl.Pipeline.initOptional(device, lib, "qwen4_moe_exl3_route_bucket", false) catch return null;
        var loaded_gu: usize = 0;
        var loaded_dn: usize = 0;
        errdefer {
            for (0..loaded_dn) |i| out.down[i / 5][i % 5].deinit();
            for (0..loaded_gu) |i| out.gu[i / 5][i % 5].deinit();
            out.route_bucket.deinit();
        }
        for (0..15) |i| {
            const p = mtl.Pipeline.initOptional(device, lib, gu_names[i / 5][i % 5], false) catch return null;
            out.gu[i / 5][i % 5] = p;
            loaded_gu += 1;
            if (p.maxThreads() < (if (i % 5 >= 3) @as(usize, 128) else 256)) return null;
        }
        for (0..15) |i| {
            const p = mtl.Pipeline.initOptional(device, lib, dn_names[i / 5][i % 5], false) catch return null;
            out.down[i / 5][i % 5] = p;
            loaded_dn += 1;
            if (p.maxThreads() < 128) return null;
        }
        if (out.bucket.maxThreads() < 256 or out.route_bucket.maxThreads() < 256) return null;
        var fused: [3][2]mtl.Pipeline = undefined;
        var loaded_fused: usize = 0;
        var fused_ok = true;
        for (0..6) |i| {
            const p = mtl.Pipeline.initOptional(device, lib, fused_names[i / 2][i % 2], false) catch {
                fused_ok = false;
                break;
            };
            fused[i / 2][i % 2] = p;
            loaded_fused += 1;
            if (p.maxThreads() < 128) {
                fused_ok = false;
                break;
            }
        }
        if (fused_ok) {
            out.gu_fused = fused;
        } else {
            for (0..loaded_fused) |i| fused[i / 2][i % 2].deinit();
        }
        return out;
    }

    fn deinit(p: *MoeNaxPipes) void {
        if (p.gu_fused) |*f| for (0..3) |c| for (0..2) |m| f[c][m].deinit();
        for (0..3) |c| for (0..5) |m| {
            p.down[c][m].deinit();
            p.gu[c][m].deinit();
        };
        p.route_bucket.deinit();
        p.bucket.deinit();
    }
};

const MoeGpu = struct {
    route: mtl.Pipeline,
    rot_gu_in: mtl.Pipeline,
    route_rot_gu_r1: mtl.Pipeline,
    gu_matmul: mtl.Pipeline,
    swiglu_rot_in: mtl.Pipeline,
    down_matmul: mtl.Pipeline,
    rot_out_combine: mtl.Pipeline,
    nax: ?MoeNaxPipes = null,
    scratch: mtl.Buffer,
    shared_gate: mtl.Buffer,
    max_rows: u32,
    fuse_rot: bool = false,

    fn init(device: mtl.Device, c: cfg.Config) !MoeGpu {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const lib = try mtl.Library.fromSource(device, source.moe_exl3, mtl.CompileOptions.mlx());
        defer lib.deinit();
        const route = try mtl.Pipeline.init(device, lib, "qwen4_moe_exl3_route", false);
        errdefer route.deinit();
        const rot_gu_in = try mtl.Pipeline.init(device, lib, "qwen4_moe_exl3_rot_gu_in", false);
        errdefer rot_gu_in.deinit();
        const route_rot_gu_r1 = try mtl.Pipeline.init(device, lib, "qwen4_moe_exl3_route_rot_gu_r1", false);
        errdefer route_rot_gu_r1.deinit();
        const gu_matmul = try mtl.Pipeline.init(device, lib, "qwen4_moe_exl3_gu_matmul", false);
        errdefer gu_matmul.deinit();
        const swiglu_rot_in = try mtl.Pipeline.init(device, lib, "qwen4_moe_exl3_swiglu_rot_in", false);
        errdefer swiglu_rot_in.deinit();
        const down_matmul = try mtl.Pipeline.init(device, lib, "qwen4_moe_exl3_down_matmul", false);
        errdefer down_matmul.deinit();
        const rot_out_combine = try mtl.Pipeline.init(device, lib, "qwen4_moe_exl3_rot_out_combine", false);
        errdefer rot_out_combine.deinit();
        const nax = MoeNaxPipes.load(device);
        errdefer if (nax) |*n| {
            var tmp = n.*;
            tmp.deinit();
        };
        const req_rows: u32 = if (std.c.getenv("TF_PROMPT_ROWS")) |raw| blk: {
            const v = std.fmt.parseInt(u32, std.mem.span(raw), 10) catch moe_chunk_rows;
            break :blk if (v >= 16 and v <= 4096 and v % 16 == 0) v else moe_chunk_rows;
        } else moe_chunk_rows;
        const chunk_cap: u32 = @max(moe_chunk_rows, req_rows);
        const sc_bytes = moeScratchBytes(c, chunk_cap);
        const scratch = try device.buffer(sc_bytes, mtl.ResourceOptions.private);
        errdefer scratch.deinit();
        const shared_gate = try device.buffer(@as(usize, chunk_cap) * 2, mtl.ResourceOptions.private);
        const fuse_rot = if (std.c.getenv("TF_EXL3_FUSE_ROT")) |v| std.mem.eql(u8, std.mem.span(v), "1") else false;
        return .{
            .route = route,
            .rot_gu_in = rot_gu_in,
            .route_rot_gu_r1 = route_rot_gu_r1,
            .gu_matmul = gu_matmul,
            .swiglu_rot_in = swiglu_rot_in,
            .down_matmul = down_matmul,
            .rot_out_combine = rot_out_combine,
            .nax = nax,
            .scratch = scratch,
            .shared_gate = shared_gate,
            .max_rows = chunk_cap,
            .fuse_rot = fuse_rot,
        };
    }

    fn deinit(m: *MoeGpu) void {
        m.shared_gate.deinit();
        m.scratch.deinit();
        if (m.nax) |*n| n.deinit();
        m.rot_out_combine.deinit();
        m.down_matmul.deinit();
        m.swiglu_rot_in.deinit();
        m.gu_matmul.deinit();
        m.route_rot_gu_r1.deinit();
        m.rot_gu_in.deinit();
        m.route.deinit();
    }
};

pub const Gpu = struct {
    pipes: proj.Pipelines,
    nax: ?nax_mod.Pipelines,
    bf16_proj: mtl.Pipeline,
    bf16_fast: Bf16FastPipes,
    moe: ?MoeGpu = null,
    scratch: mtl.Buffer,

    pub fn init(device: mtl.Device, c: cfg.Config) !Gpu {
        var pipes = try proj.Pipelines.load(device);
        errdefer pipes.deinit();
        pipes.gpu_cores = if (device.tensorUnits()) 80 else 32;
        var nax: ?nax_mod.Pipelines = if (device.tensorUnits()) nax_mod.Pipelines.load(device) catch null else null;
        errdefer if (nax) |*p| p.deinit();
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const lib = try mtl.Library.fromSource(device, bf16_proj_source, mtl.CompileOptions.mlx());
        defer lib.deinit();
        const bf16_proj = try mtl.Pipeline.init(device, lib, "q27_exl3_bf16_proj", false);
        errdefer bf16_proj.deinit();
        var bf16_fast = try Bf16FastPipes.load(device);
        errdefer bf16_fast.deinit();
        var moe: ?MoeGpu = if (c.moe()) try MoeGpu.init(device, c) else null;
        errdefer if (moe) |*m| m.deinit();
        const scratch = try device.buffer(scratch_bytes, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
        return .{ .pipes = pipes, .nax = nax, .bf16_proj = bf16_proj, .bf16_fast = bf16_fast, .moe = moe, .scratch = scratch };
    }

    pub fn deinit(g: *Gpu) void {
        g.scratch.deinit();
        if (g.moe) |*m| m.deinit();
        g.bf16_fast.deinit();
        g.bf16_proj.deinit();
        if (g.nax) |*p| p.deinit();
        g.pipes.deinit();
    }

    pub fn appendBuffers(g: *const Gpu, a: std.mem.Allocator, list: *std.ArrayList(mtl.Buffer)) !void {
        try list.appendSlice(a, &.{ g.pipes.lut, g.scratch });
        if (g.moe) |m| try list.appendSlice(a, &.{ m.scratch, m.shared_gate });
    }

    /// Repacks EXL3 trellis matrices into K-contiguous Metal 4 NAX slabs once at load time.
    pub fn repackWeights(g: *const Gpu, a: std.mem.Allocator, device: mtl.Device, w: *wts.Weights) !void {
        const np = if (g.nax) |*p| p else return;
        const slab_cap: usize = 1 << 30;
        const Item = struct { entry: *Exl3Entry, kind: nax_mod.FastKind, bytes: usize };
        var items: std.ArrayList(Item) = .empty;
        defer items.deinit(a);
        for (w.exl3_runs.items) |runs| {
            for (runs) |*run| switch (run.mat) {
                .exl3 => |*em| {
                    const m = em.mat;
                    if (m.k % 128 != 0 or m.n % 32 != 0) continue;
                    const kind = nax_mod.FastKind.from(m.codebook, m.width.halves) orelse continue;
                    const bytes = (m.k / 16) * (m.n / 16) * @as(usize, m.width.halves) * 16;
                    try items.append(a, .{ .entry = em, .kind = kind, .bytes = bytes });
                },
                .bf16 => {},
            };
        }
        if (items.items.len == 0) return;
        var idx: usize = 0;
        var slabs: usize = 0;
        while (idx < items.items.len) {
            var end = idx;
            var total: usize = 0;
            while (end < items.items.len) : (end += 1) {
                const off = std.mem.alignForward(usize, total, 256);
                if (end > idx and off + items.items[end].bytes > slab_cap) break;
                total = off + items.items[end].bytes;
            }
            const buf = try device.buffer(total, mtl.ResourceOptions.private | mtl.ResourceOptions.untracked);
            try ownBuffer(a, &w.owned, buf);
            slabs += 1;
            var cursor: usize = 0;
            for (items.items[idx..end]) |it| {
                const off = std.mem.alignForward(usize, cursor, 256);
                it.entry.nax = .{ .kind = it.kind, .buf = buf, .offset = off };
                cursor = off + it.bytes;
            }
            idx = end;
        }
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const q = try device.queue();
        defer q.deinit();
        const cb = q.commandBuffer();
        const enc = cb.compute(.concurrent);
        for (items.items) |it| {
            const nr = it.entry.nax.?;
            try np.encodeRepack(enc, it.entry.mat, nr.buf, nr.offset);
        }
        enc.end();
        cb.commit();
        cb.wait();
        if (cb.status() != .completed) return error.MetalRepackFailed;
        std.log.info("qwen27: repacked {d} EXL3 matrices into {d} Metal 4 NAX slabs", .{ items.items.len, slabs });
    }

    fn encodeBf16Mat(g: *const Gpu, enc: mtl.ComputeEncoder, mat: Bf16Mat, x: projection.Ref, y: projection.Ref, rows: u32, ldy: u32, col_off: u32, with_barrier: bool) void {
        if (mat.k > 0 and (mat.k & 7) == 0 and (x.offset & 7) == 0 and (mat.offset & 7) == 0) {
            const args = Bf16FastArgs{
                .rows = rows,
                .n = mat.n,
                .k = mat.k,
                .ldy = ldy,
                .col_off = col_off,
            };
            if (rows >= 32 and mat.n >= 32 and (y.offset & 7) == 0) if (g.bf16_fast.nax) |nax| {
                const small_n = mat.n <= 512;
                enc.setPipeline(if (small_n) nax.gemm_sn else nax.gemm);
                enc.setBuffer(x.buffer, x.offset, 0);
                enc.setBuffer(mat.weight, mat.offset, 1);
                enc.setBuffer(y.buffer, y.offset, 2);
                enc.setValue(args, 3);
                if (small_n) {
                    enc.dispatchGroups(.{ .width = (mat.n + 63) / 64, .height = (rows + 63) / 64 }, .{ .width = 128 });
                } else {
                    enc.dispatchGroups(.{ .width = (mat.n + 127) / 128, .height = (rows + 63) / 64 }, .{ .width = 128 });
                }
                if (with_barrier) enc.barrier();
                return;
            };
            const use_ksplit = mat.n <= 640 and mat.k >= 1024;
            const row_idx: usize = if (rows == 1) 0 else if (rows <= 4) 1 else if (rows <= 8) 2 else 3;
            const tg: usize = if (use_ksplit or rows == 1) 128 else 64;
            const grid_x: usize = if (use_ksplit) mat.n else if (rows == 1) (mat.n + 7) / 8 else (mat.n + 1) / 2;
            const grid_y: usize = if (use_ksplit and row_idx == 3) (rows + 15) / 16 else 1;
            enc.setPipeline(if (use_ksplit) g.bf16_fast.ksplit[row_idx] else g.bf16_fast.gemv[row_idx]);
            enc.setBuffer(x.buffer, x.offset, 0);
            enc.setBuffer(mat.weight, mat.offset, 1);
            enc.setBuffer(y.buffer, y.offset, 2);
            enc.setValue(args, 3);
            enc.dispatchGroups(.{ .width = grid_x, .height = grid_y }, .{ .width = tg });
            if (with_barrier) enc.barrier();
            return;
        }
        enc.setPipeline(g.bf16_proj);
        enc.setBuffer(x.buffer, x.offset, 0);
        enc.setBuffer(mat.weight, mat.offset, 1);
        enc.setBuffer(y.buffer, y.offset, 2);
        enc.setValue(Bf16Args{
            .k = mat.k,
            .n = mat.n,
            .rows = rows,
            .x_stride = mat.k,
            .y_stride = ldy,
            .y_col = col_off,
        }, 3);
        enc.dispatchGroups(.{ .width = mat.n, .height = rows }, .{ .width = 32 });
        if (with_barrier) enc.barrier();
    }

    fn encodeBf16GuSwiglu(g: *const Gpu, enc: mtl.ComputeEncoder, gm: Bf16Mat, um: Bf16Mat, x: projection.Ref, act: projection.Ref, rows: u32, with_barrier: bool) void {
        const args = Bf16FastArgs{ .rows = rows, .n = gm.n, .k = gm.k, .ldy = gm.n, .col_off = 0 };
        if (rows >= 32 and gm.n >= 32 and (act.offset & 7) == 0) if (g.bf16_fast.nax) |nax| {
            enc.setPipeline(nax.gu_swiglu);
            enc.setBuffer(x.buffer, x.offset, 0);
            enc.setBuffer(gm.weight, gm.offset, 1);
            enc.setBuffer(um.weight, um.offset, 2);
            enc.setBuffer(act.buffer, act.offset, 3);
            enc.setValue(args, 4);
            enc.dispatchGroups(.{ .width = (gm.n + 63) / 64, .height = (rows + 63) / 64 }, .{ .width = 128 });
            if (with_barrier) enc.barrier();
            return;
        };
        const row_idx: usize = if (rows == 1) 0 else if (rows <= 4) 1 else if (rows <= 8) 2 else 3;
        enc.setPipeline(g.bf16_fast.gu_swiglu[row_idx]);
        enc.setBuffer(x.buffer, x.offset, 0);
        enc.setBuffer(gm.weight, gm.offset, 1);
        enc.setBuffer(um.weight, um.offset, 2);
        enc.setBuffer(act.buffer, act.offset, 3);
        enc.setValue(args, 4);
        enc.dispatchGroups(.{ .width = gm.n }, .{ .width = 128 });
        if (with_barrier) enc.barrier();
    }

    pub fn encode(g: *const Gpu, profiler: ?*profile.Trace, e: mtl.ComputeEncoder, lin: Exl3Linear, x: projection.Ref, y: projection.Ref, rows: u32) !void {
        if (lin.runs.len == 0 or rows == 0) return error.BadCoreProjectionRows;
        var span = profile.begin(profiler, e, .dense);
        const first_bits: u8 = switch (lin.runs[0].mat) {
            .exl3 => |em| @intCast(em.mat.width.halves / 2),
            .bf16 => 16,
        };
        span.shape = .{ .n = lin.n, .k = lin.k, .sk = 1, .bits = first_bits };
        errdefer span.cancel();
        const enc = span.encoder;
        for (lin.runs) |run| {
            switch (run.mat) {
                .exl3 => |em| {
                    const mat = em.mat;
                    const per_row = mat.k * 2 + mat.n * 4 + 16;
                    const max_r: u32 = @intCast(@max(@as(usize, 1), g.scratch.length() / per_row));
                    var done: u32 = 0;
                    while (done < rows) {
                        const take = @min(rows - done, max_r);
                        const xv = proj.View{ .buffer = x.buffer, .offset = x.offset + @as(usize, done) * lin.k * 2 };
                        const yv = proj.View{ .buffer = y.buffer, .offset = y.offset + (@as(usize, done) * lin.n + run.first) * 2 };
                        const sv = proj.View{ .buffer = g.scratch, .offset = 0 };
                        const r = proj.Rows{ .count = take, .x_stride = lin.k, .y_stride = lin.n, .output = .bf16 };
                        if (g.nax) |*np| if (em.nax) |nr| {
                            try np.encode(&g.pipes, enc, mat, nr.kind, nr.buf, nr.offset, xv, yv, sv, r);
                            done += take;
                            continue;
                        };
                        try proj.encode(&g.pipes, enc, mat, xv, yv, sv, r);
                        done += take;
                    }
                },
                .bf16 => |mat| {
                    g.encodeBf16Mat(enc, mat, x, y, rows, lin.n, run.first, false);
                },
            }
        }
        try span.end();
    }

    /// Fused BF16 router + shared expert + Metal 4 NAX grouped EXL3 routed experts + combine into `y`.
    pub fn encodeMoe(g: *const Gpu, profiler: ?*profile.Trace, e: mtl.ComputeEncoder, c: cfg.Config, emo: *const Exl3Moe, f: *const Frame, x: projection.Ref, y: projection.Ref, total_rows: u32) !void {
        if (total_rows == 0) return error.BadCoreProjectionRows;
        const moe = g.moe orelse return error.UnqualifiedQwenFormat;
        var span = profile.begin(profiler, e, .experts);
        errdefer span.cancel();
        const enc = span.encoder;
        const hidden = c.hidden;
        const inter = c.moe_intermediate;
        const experts = c.experts;
        const top_k = c.top_k;
        const logits = f.get(.router);
        const picks = f.get(.picks);
        const weights = f.get(.route_weights);
        const shared_act = f.get(.activated);
        const shared_out = f.get(.mixed);
        const shared_gate = projection.Ref{ .buffer = moe.shared_gate };

        enc.useResource(emo.slab, mtl.ResourceUsage.read);

        var done: u32 = 0;
        while (done < total_rows) {
            const rows = @min(total_rows - done, moe.max_rows);
            const pairs = @as(usize, rows) * top_k;
            const off = moeScratchOffsets(pairs, hidden, inter);
            const xc = projection.Ref{ .buffer = x.buffer, .offset = x.offset + @as(usize, done) * hidden * 2 };
            const yc = projection.Ref{ .buffer = y.buffer, .offset = y.offset + @as(usize, done) * hidden * 2 };
            const shared_out_c = projection.Ref{ .buffer = shared_out.buffer, .offset = shared_out.offset + @as(usize, done) * hidden * 2 };
            const args = MoeArgs{
                .rows = rows,
                .hidden = @intCast(hidden),
                .num_experts = @intCast(experts),
                .top_k = @intCast(top_k),
                .moe_inter = @intCast(inter),
                .has_shared = 1,
            };
            const nargs = MoeNaxArgs{
                .rows = rows,
                .hidden = @intCast(hidden),
                .num_experts = @intCast(experts),
                .top_k = @intCast(top_k),
                .moe_inter = @intCast(inter),
                .use_buckets = @intFromBool(rows > 1),
            };
            const use_nax = moe.nax != null and emo.nax_cb != 0;
            const sorted = use_nax and rows >= 32;
            const use_fused_gu = sorted and (hidden & 127) == 0 and moe.fuse_rot and moe.nax.?.gu_fused != null;
            const sorted_args = MoeArgs{
                .rows = rows,
                .hidden = @intCast(hidden),
                .num_experts = @intCast(experts),
                .top_k = @intCast(top_k),
                .moe_inter = @intCast(inter),
                .has_shared = if (sorted) 3 else 1,
            };
            const can_route_bucket = use_nax and rows > 1 and rows <= 16 and experts <= 256 and top_k > 0 and top_k <= 8;

            // 1. Router logits + shared gate (+ BF16 shared SwiGLU if not precomputed by affine path) before first barrier.
            g.encodeBf16Mat(enc, emo.router, xc, logits, rows, @intCast(experts), 0, false);
            if (!emo.shared_affine) {
                g.encodeBf16Mat(enc, emo.shared_gate, xc, shared_gate, rows, 1, 0, false);
                g.encodeBf16GuSwiglu(enc, emo.shared_g.?, emo.shared_u.?, xc, shared_act, rows, true);
            } else {
                g.encodeBf16Mat(enc, emo.shared_gate, xc, shared_gate, rows, 1, 0, true);
            }

            // 2. Overlap shared_down with routing (+ input rotation or bucketing).
            if (rows == 1 and experts <= 256) {
                enc.setPipeline(moe.route_rot_gu_r1);
                inline for (.{
                    .{ logits.buffer, logits.offset },
                    .{ xc.buffer, xc.offset },
                    .{ emo.gate_desc, @as(usize, 0) },
                    .{ emo.up_desc, @as(usize, 0) },
                    .{ picks.buffer, picks.offset },
                    .{ weights.buffer, weights.offset },
                    .{ moe.scratch, off.xrg },
                    .{ moe.scratch, off.xru },
                }, 0..) |b, i| enc.setBuffer(b[0], b[1], i);
                enc.setValue(args, 8);
                enc.dispatchGroups(.{ .width = hidden / 128, .height = pairs }, .{ .width = 64 });
                if (!emo.shared_affine) {
                    g.encodeBf16Mat(enc, emo.shared_down.?, shared_act, shared_out_c, rows, @intCast(hidden), 0, true);
                } else {
                    enc.barrier();
                }
            } else if (can_route_bucket) {
                enc.setPipeline(moe.nax.?.route_bucket);
                inline for (.{
                    .{ logits.buffer, logits.offset },
                    .{ picks.buffer, picks.offset },
                    .{ weights.buffer, weights.offset },
                    .{ moe.scratch, off.buckets },
                    .{ moe.scratch, off.bpairs },
                    .{ moe.scratch, off.bcount },
                }, 0..) |b, i| enc.setBuffer(b[0], b[1], i);
                enc.setValue(nargs, 6);
                enc.dispatchGroups(.{ .width = 1 }, .{ .width = 256 });
                if (!emo.shared_affine) {
                    g.encodeBf16Mat(enc, emo.shared_down.?, shared_act, shared_out_c, rows, @intCast(hidden), 0, true);
                } else {
                    enc.barrier();
                }
                enc.setPipeline(moe.rot_gu_in);
                inline for (.{
                    .{ xc.buffer, xc.offset },
                    .{ emo.gate_desc, @as(usize, 0) },
                    .{ emo.up_desc, @as(usize, 0) },
                    .{ picks.buffer, picks.offset },
                    .{ moe.scratch, off.xrg },
                    .{ moe.scratch, off.xru },
                }, 0..) |b, i| enc.setBuffer(b[0], b[1], i);
                enc.setValue(sorted_args, 6);
                enc.setBuffer(moe.scratch, off.bpairs, 7);
                enc.dispatchGroups(.{ .width = (hidden + 511) / 512, .height = pairs }, .{ .width = 128 });
                enc.barrier();
            } else {
                enc.setPipeline(moe.route);
                enc.setBuffer(logits.buffer, logits.offset, 0);
                enc.setBuffer(picks.buffer, picks.offset, 1);
                enc.setBuffer(weights.buffer, weights.offset, 2);
                enc.setValue(args, 3);
                enc.dispatchGroups(.{ .width = rows }, .{ .width = 32 });
                if (!emo.shared_affine) {
                    g.encodeBf16Mat(enc, emo.shared_down.?, shared_act, shared_out_c, rows, @intCast(hidden), 0, true);
                } else {
                    enc.barrier();
                }
                if (use_nax and rows > 1) {
                    enc.setPipeline(moe.nax.?.bucket);
                    inline for (.{
                        .{ picks.buffer, picks.offset },
                        .{ moe.scratch, off.buckets },
                        .{ moe.scratch, off.bpairs },
                        .{ moe.scratch, off.bcount },
                        .{ moe.scratch, off.p2s },
                    }, 0..) |b, i| enc.setBuffer(b[0], b[1], i);
                    enc.setValue(nargs, 5);
                    enc.dispatchGroups(.{ .width = 1 }, .{ .width = 256 });
                    if (sorted) enc.barrier();
                }
                if (!use_fused_gu) {
                    enc.setPipeline(moe.rot_gu_in);
                    inline for (.{
                        .{ xc.buffer, xc.offset },
                        .{ emo.gate_desc, @as(usize, 0) },
                        .{ emo.up_desc, @as(usize, 0) },
                        .{ picks.buffer, picks.offset },
                        .{ moe.scratch, off.xrg },
                        .{ moe.scratch, off.xru },
                    }, 0..) |b, i| enc.setBuffer(b[0], b[1], i);
                    enc.setValue(sorted_args, 6);
                    enc.setBuffer(moe.scratch, off.bpairs, 7);
                    enc.dispatchGroups(.{ .width = (hidden + 511) / 512, .height = pairs }, .{ .width = 128 });
                    enc.barrier();
                }
            }

            // 3. Routed gate + up EXL3 matmul (fused H_128 prefill NAX, standard NAX, or fallback).
            if (use_fused_gu) {
                const fi: usize = if (rows < 1024) 0 else 1;
                enc.setPipeline(moe.nax.?.gu_fused.?[@as(usize, emo.nax_cb - 1)][fi]);
                inline for (.{
                    .{ xc.buffer, xc.offset },
                    .{ emo.gate_desc, @as(usize, 0) },
                    .{ emo.up_desc, @as(usize, 0) },
                    .{ moe.scratch, off.buckets },
                    .{ moe.scratch, off.bpairs },
                    .{ moe.scratch, off.bcount },
                    .{ moe.scratch, off.sg },
                    .{ moe.scratch, off.su },
                }, 0..) |b, i| enc.setBuffer(b[0], b[1], i);
                enc.setValue(nargs, 8);
                const bmax: usize = if (fi == 1) 64 else 32;
                const max_b = @min(pairs, experts + pairs / bmax);
                enc.dispatchGroups(.{ .width = (inter + 127) / 128, .height = max_b, .depth = 2 }, .{ .width = 128 });
            } else if (use_nax) {
                const mi: usize = if (rows == 1) 0 else if (rows <= 8) 1 else if (rows < 32) 2 else if (rows < 1024) 3 else 4;
                enc.setPipeline(moe.nax.?.gu[@as(usize, emo.nax_cb - 1)][mi]);
                inline for (.{
                    .{ moe.scratch, off.xrg },
                    .{ moe.scratch, off.xru },
                    .{ emo.gate_desc, @as(usize, 0) },
                    .{ emo.up_desc, @as(usize, 0) },
                    .{ picks.buffer, picks.offset },
                    .{ moe.scratch, off.buckets },
                    .{ moe.scratch, off.bpairs },
                    .{ moe.scratch, off.bcount },
                    .{ moe.scratch, off.sg },
                    .{ moe.scratch, off.su },
                }, 0..) |b, i| enc.setBuffer(b[0], b[1], i);
                enc.setValue(nargs, 10);
                if (mi >= 3) {
                    const bmax: usize = if (mi == 4) 64 else 32;
                    const max_b = @min(pairs, experts + pairs / bmax);
                    enc.dispatchGroups(.{ .width = (inter + 127) / 128, .height = max_b, .depth = 2 }, .{ .width = 128 });
                } else {
                    enc.dispatchGroups(.{ .width = inter / 32, .height = pairs, .depth = 2 }, .{ .width = 256 });
                }
            } else {
                enc.setPipeline(moe.gu_matmul);
                inline for (.{
                    .{ moe.scratch, off.xrg },
                    .{ moe.scratch, off.xru },
                    .{ emo.gate_desc, @as(usize, 0) },
                    .{ emo.up_desc, @as(usize, 0) },
                    .{ picks.buffer, picks.offset },
                    .{ moe.scratch, off.sg },
                    .{ moe.scratch, off.su },
                }, 0..) |b, i| enc.setBuffer(b[0], b[1], i);
                enc.setValue(args, 7);
                enc.dispatchGroups(.{ .width = inter / 32, .height = pairs, .depth = 2 }, .{ .width = 256 });
            }
            enc.barrier();

            // 4. Fused rotate_out + SwiGLU + down rotate_in.
            enc.setPipeline(moe.swiglu_rot_in);
            inline for (.{
                .{ moe.scratch, off.sg },
                .{ moe.scratch, off.su },
                .{ emo.gate_desc, @as(usize, 0) },
                .{ emo.up_desc, @as(usize, 0) },
                .{ emo.down_desc, @as(usize, 0) },
                .{ picks.buffer, picks.offset },
                .{ moe.scratch, off.act },
            }, 0..) |b, i| enc.setBuffer(b[0], b[1], i);
            enc.setValue(sorted_args, 7);
            enc.setBuffer(moe.scratch, off.bpairs, 8);
            enc.dispatchGroups(.{ .width = (inter + 511) / 512, .height = pairs }, .{ .width = 128 });
            enc.barrier();

            // 5. Routed down EXL3 matmul (Metal 4 NAX m1/m8/m16/p32/p64 or fallback).
            if (use_nax) {
                const mi: usize = if (rows == 1) 0 else if (rows <= 8) 1 else if (rows < 32) 2 else if (rows < 1024) 3 else 4;
                enc.setPipeline(moe.nax.?.down[@as(usize, emo.nax_cb - 1)][mi]);
                inline for (.{
                    .{ moe.scratch, off.act },
                    .{ emo.down_desc, @as(usize, 0) },
                    .{ picks.buffer, picks.offset },
                    .{ moe.scratch, off.buckets },
                    .{ moe.scratch, off.bpairs },
                    .{ moe.scratch, off.bcount },
                    .{ moe.scratch, off.sd },
                }, 0..) |b, i| enc.setBuffer(b[0], b[1], i);
                enc.setValue(nargs, 7);
                if (mi >= 3) {
                    const bmax: usize = if (mi == 4) 64 else 32;
                    const max_b = @min(pairs, experts + pairs / bmax);
                    enc.dispatchGroups(.{ .width = (hidden + 127) / 128, .height = max_b }, .{ .width = 128 });
                } else {
                    enc.dispatchGroups(.{ .width = hidden / 32, .height = pairs }, .{ .width = 128 });
                }
            } else {
                enc.setPipeline(moe.down_matmul);
                inline for (.{
                    .{ moe.scratch, off.act },
                    .{ emo.down_desc, @as(usize, 0) },
                    .{ picks.buffer, picks.offset },
                    .{ moe.scratch, off.sd },
                }, 0..) |b, i| enc.setBuffer(b[0], b[1], i);
                enc.setValue(args, 4);
                enc.dispatchGroups(.{ .width = hidden / 32, .height = pairs }, .{ .width = 128 });
            }
            enc.barrier();

            // 6. Rotate_out + weighted top-k combine + sigmoid-gated shared expert add into yc.
            enc.setPipeline(moe.rot_out_combine);
            inline for (.{
                .{ moe.scratch, off.sd },
                .{ emo.down_desc, @as(usize, 0) },
                .{ picks.buffer, picks.offset },
                .{ weights.buffer, weights.offset },
                .{ shared_out_c.buffer, shared_out_c.offset },
                .{ shared_gate.buffer, shared_gate.offset },
                .{ yc.buffer, yc.offset },
            }, 0..) |b, i| enc.setBuffer(b[0], b[1], i);
            enc.setValue(sorted_args, 7);
            enc.setBuffer(moe.scratch, off.p2s, 8);
            enc.dispatchGroups(.{ .width = hidden / 128, .height = rows }, .{ .width = 256 });
            enc.barrier();

            done += rows;
        }
        try span.end();
    }
};

/// Prefixes kept resident when loading a Qwen3.5 EXL3 checkpoint (omits vision tower and MTP).
pub const prefixes = [_][]const u8{
    "model.language_model.",
    "language_model.",
    "model.layers.",
    "model.embed_tokens.",
    "model.norm.",
    "lm_head.",
};

/// Deferred tensors stay in their shard files until loadWeights packs them into owned layouts without RAM duplication.
pub fn deferred(name: []const u8, size: usize) bool {
    return std.mem.indexOf(u8, name, ".mlp.experts.") != null or
        std.mem.indexOf(u8, name, ".mlp.shared_expert.") != null or
        wts.repacked(name, size);
}

fn f32ToBf16(x: f32) u16 {
    const u: u32 = @bitCast(x);
    if ((u & 0x7fff_ffff) > 0x7f80_0000) return @truncate((u >> 16) | 0x0040);
    return @truncate((u +% 0x7fff +% ((u >> 16) & 1)) >> 16);
}

fn ownBuffer(a: std.mem.Allocator, owned: *std.ArrayList(mtl.Buffer), b: mtl.Buffer) !void {
    owned.append(a, b) catch |err| {
        b.deinit();
        return err;
    };
}

fn checked(t: cp.Tensor, dtype: cp.DType, shape: []const usize) !cp.Tensor {
    if (t.dtype != dtype or t.rank != shape.len or !std.mem.eql(usize, t.shape[0..t.rank], shape)) return error.BadNativeTensor;
    return t;
}

fn checkedConv(t: cp.Tensor, n: usize, kernel: usize) !cp.Tensor {
    if (t.dtype != .bf16) return error.BadNativeTensor;
    const ok = (t.rank == 2 and t.shape[0] == n and t.shape[1] == kernel) or
        (t.rank == 3 and t.shape[0] == n and ((t.shape[1] == kernel and t.shape[2] == 1) or (t.shape[1] == 1 and t.shape[2] == kernel)));
    if (!ok) return error.BadNativeTensor;
    var out = t;
    out.rank = 3;
    out.shape = .{ n, kernel, 1, 1, 1 };
    return out;
}

fn decayLog(t: cp.Tensor, n: usize) !cp.Tensor {
    return checked(t, if (t.dtype == .f32) .f32 else .bf16, &.{n});
}

fn scalarBf16(a: std.mem.Allocator, device: mtl.Device, owned: *std.ArrayList(mtl.Buffer), t: cp.Tensor, n: usize) !cp.Tensor {
    if (t.rank != 1 or t.shape[0] != n) return error.BadNativeTensor;
    if (t.dtype == .bf16) return t;
    if (t.dtype != .f32 and t.dtype != .f16) return error.BadNativeTensor;
    const buf = try device.buffer(n * 2, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
    try ownBuffer(a, owned, buf);
    const dst = buf.slice(u16, n);
    if (t.dtype == .f32) {
        for (t.host(f32)[0..n], dst) |v, *d| d.* = f32ToBf16(v);
    } else {
        for (t.host(f16)[0..n], dst) |v, *d| d.* = f32ToBf16(@floatCast(v));
    }
    return .{ .buffer = buf, .offset = 0, .bytes = n * 2, .dtype = .bf16, .shape = .{ n, 1, 1, 1, 1 }, .rank = 1 };
}

const TensorMeta = struct {
    dtype: cp.DType,
    shape: [core.safetensors.max_rank]usize,
    rank: usize,
    bytes: usize,
};

fn inspectMeta(ck: *const cp.Checkpoint, name: []const u8) !TensorMeta {
    if (ck.deferred.get(name)) |d| return .{ .dtype = d.dtype, .shape = d.shape, .rank = d.rank, .bytes = d.bytes };
    if (ck.tensors.get(name)) |t| return .{ .dtype = t.dtype, .shape = t.shape, .rank = t.rank, .bytes = t.bytes };
    return error.MissingTensor;
}

fn readBytesAny(ck: *const cp.Checkpoint, name: []const u8, dest: []u8) !void {
    if (ck.deferred.contains(name)) return ck.read(name, 0, dest);
    const t = try ck.get(name);
    if (dest.len != t.bytes) return error.ShortRead;
    @memcpy(dest, t.buffer.contents()[t.offset..][0..t.bytes]);
}

fn codebookOf(ta: std.mem.Allocator, ck: *const cp.Checkpoint, module: []const u8) !format.Codebook {
    var book: format.Codebook = .inst3;
    var seen = false;
    for (markers) |m| {
        const name = try std.mem.concat(ta, u8, &.{ module, ".", m.name });
        if (!ck.has(name)) continue;
        if (seen) return error.BadNativeTensor;
        const meta = try inspectMeta(ck, name);
        if (meta.dtype != .i32 or meta.bytes != 4) return error.BadNativeTensor;
        var raw: [4]u8 = undefined;
        try readBytesAny(ck, name, &raw);
        const val = std.mem.readInt(u32, &raw, .little);
        if (val != m.value) return error.BadNativeTensor;
        book = switch (m.codebook) {
            .inst3 => .inst3,
            .mcg => .mcg,
            .mul1 => .mul1,
        };
        seen = true;
    }
    return book;
}

const MoeProjMeta = struct {
    trellis_bytes: usize,
    su_bytes: usize,
    sv_bytes: usize,
    su_ext: []const u8,
    sv_ext: []const u8,
    halves: u32,
    codebook: u32,
    su_signs: u32,
    sv_signs: u32,
    tile_k_stride: u64,
    tile_n_stride: u64,
};

fn inspectMoeProj(ta: std.mem.Allocator, ck: *const cp.Checkpoint, stem: []const u8, k: usize, n: usize) !MoeProjMeta {
    const t_name = try std.mem.concat(ta, u8, &.{ stem, ".trellis" });
    const te = try inspectMeta(ck, t_name);
    if (te.dtype != .i16 or te.rank != 3 or te.shape[0] != k / 16 or te.shape[1] != n / 16 or te.shape[2] == 0 or te.shape[2] % 8 != 0)
        return error.BadNativeTensor;
    const halves: u32 = @intCast(te.shape[2] / 8);
    if (halves < 2 or halves > 16) return error.BadNativeTensor;
    const suh_name = try std.mem.concat(ta, u8, &.{ stem, ".suh" });
    const su_packed = !ck.has(suh_name);
    const su_ext: []const u8 = if (su_packed) "su" else "suh";
    const sv_ext: []const u8 = if (su_packed) "sv" else "svh";
    const su_m = try inspectMeta(ck, if (su_packed) try std.mem.concat(ta, u8, &.{ stem, ".su" }) else suh_name);
    const sv_m = try inspectMeta(ck, try std.mem.concat(ta, u8, &.{ stem, ".", sv_ext }));
    const su_ok = if (su_packed) (su_m.rank == 1 and su_m.shape[0] == k / 16) else (su_m.dtype == .f16 and su_m.rank == 1 and su_m.shape[0] == k);
    const sv_ok = if (su_packed) (sv_m.rank == 1 and sv_m.shape[0] == n / 16) else (sv_m.dtype == .f16 and sv_m.rank == 1 and sv_m.shape[0] == n);
    if (!su_ok or !sv_ok) return error.BadNativeTensor;
    const cb_enum = try codebookOf(ta, ck, stem);
    const cb: u32 = switch (cb_enum) {
        .inst3 => 0,
        .mcg => 1,
        .mul1 => 2,
    };
    const tile_n_stride: u64 = @as(u64, te.shape[2]) * 2;
    const tile_k_stride: u64 = @as(u64, te.shape[1]) * tile_n_stride;
    return .{
        .trellis_bytes = te.bytes,
        .su_bytes = su_m.bytes,
        .sv_bytes = sv_m.bytes,
        .su_ext = su_ext,
        .sv_ext = sv_ext,
        .halves = halves,
        .codebook = cb,
        .su_signs = @intFromBool(su_packed),
        .sv_signs = @intFromBool(su_packed),
        .tile_k_stride = tile_k_stride,
        .tile_n_stride = tile_n_stride,
    };
}

fn loadBf16Mat(a: std.mem.Allocator, device: mtl.Device, ck: *const cp.Checkpoint, stage: *cp.Stage, owned: *std.ArrayList(mtl.Buffer), module: []const u8, n: usize, k: usize) !Bf16Mat {
    return switch (try loadMat(a, device, ck, stage, owned, module, n, k)) {
        .bf16 => |m| m,
        .exl3 => return error.BadNativeTensor,
    };
}

fn loadExl3MoeLayer(a: std.mem.Allocator, device: mtl.Device, ck: *const cp.Checkpoint, stage: *cp.Stage, owned: *std.ArrayList(mtl.Buffer), lp: []const u8, c: cfg.Config) !Exl3Moe {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const ta = arena.allocator();
    const cat = struct {
        fn f(alloc: std.mem.Allocator, p: []const u8, sub: []const u8) ![]const u8 {
            return std.mem.concat(alloc, u8, &.{ p, sub });
        }
    }.f;

    const router = try loadBf16Mat(a, device, ck, stage, owned, try cat(ta, lp, "mlp.gate"), c.experts, c.hidden);
    const shared_gate = try loadBf16Mat(a, device, ck, stage, owned, try cat(ta, lp, "mlp.shared_expert_gate"), 1, c.hidden);
    const shared_affine = ck.has(try cat(ta, lp, "mlp.shared_expert.gate_proj.scales"));
    const shared_g: ?Bf16Mat = if (shared_affine) null else try loadBf16Mat(a, device, ck, stage, owned, try cat(ta, lp, "mlp.shared_expert.gate_proj"), c.intermediate, c.hidden);
    const shared_u: ?Bf16Mat = if (shared_affine) null else try loadBf16Mat(a, device, ck, stage, owned, try cat(ta, lp, "mlp.shared_expert.up_proj"), c.intermediate, c.hidden);
    const shared_down: ?Bf16Mat = if (shared_affine) null else try loadBf16Mat(a, device, ck, stage, owned, try cat(ta, lp, "mlp.shared_expert.down_proj"), c.hidden, c.intermediate);

    var slab_bytes: usize = 0;
    var max_trellis_bytes: usize = 0;
    for (0..c.experts) |e| {
        for ([_]struct { []const u8, usize, usize }{
            .{ "gate_proj", c.hidden, c.moe_intermediate },
            .{ "up_proj", c.hidden, c.moe_intermediate },
            .{ "down_proj", c.moe_intermediate, c.hidden },
        }) |spec| {
            const stem = try std.fmt.allocPrint(ta, "{s}mlp.experts.{d}.{s}", .{ lp, e, spec[0] });
            const info = try inspectMoeProj(ta, ck, stem, spec[1], spec[2]);
            slab_bytes += align16(info.trellis_bytes) + align16(info.su_bytes) + align16(info.sv_bytes);
            max_trellis_bytes = @max(max_trellis_bytes, info.trellis_bytes);
        }
    }

    const slab = try device.buffer(align16(slab_bytes), mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
    try ownBuffer(a, owned, slab);
    const slab_dst = slab.contents()[0..align16(slab_bytes)];
    @memset(slab_dst, 0);

    const tmp_trellis = try a.alloc(u8, max_trellis_bytes);
    defer a.free(tmp_trellis);
    const dg = try a.alloc(ExpertDesc, c.experts);
    defer a.free(dg);
    const du = try a.alloc(ExpertDesc, c.experts);
    defer a.free(du);
    const dd = try a.alloc(ExpertDesc, c.experts);
    defer a.free(dd);

    var off: usize = 0;
    var nax_cb: u8 = 0;
    var nax_ok = c.experts <= 512;
    const base_addr = slab.gpuAddress();

    for (0..c.experts) |e| {
        var iter_arena = std.heap.ArenaAllocator.init(a);
        defer iter_arena.deinit();
        const ia = iter_arena.allocator();
        const targets = [_]struct { []const u8, usize, usize, *ExpertDesc }{
            .{ "gate_proj", c.hidden, c.moe_intermediate, &dg[e] },
            .{ "up_proj", c.hidden, c.moe_intermediate, &du[e] },
            .{ "down_proj", c.moe_intermediate, c.hidden, &dd[e] },
        };
        for (targets) |spec| {
            const stem = try std.fmt.allocPrint(ia, "{s}mlp.experts.{d}.{s}", .{ lp, e, spec[0] });
            const info = try inspectMoeProj(ia, ck, stem, spec[1], spec[2]);
            const t_name = try std.mem.concat(ia, u8, &.{ stem, ".trellis" });
            const raw_t = tmp_trellis[0..info.trellis_bytes];
            try readBytesAny(ck, t_name, raw_t);

            const toff = off;
            const k_tiles: usize = spec[1] / 16;
            const n_tiles: usize = spec[2] / 16;
            const tile_b: usize = @intCast(info.tile_n_stride);
            const pair_repack = (n_tiles & 1) == 0;
            if (pair_repack) {
                const pair_b = tile_b * 2;
                const n_pairs = n_tiles / 2;
                const src_ks = n_tiles * tile_b;
                const dst_ns = k_tiles * pair_b;
                for (0..k_tiles) |kt| {
                    const src_row = kt * src_ks;
                    for (0..n_pairs) |np| {
                        @memcpy(slab_dst[toff + np * dst_ns + kt * pair_b ..][0..pair_b], raw_t[src_row + np * pair_b ..][0..pair_b]);
                    }
                }
            } else {
                @memcpy(slab_dst[toff..][0..info.trellis_bytes], raw_t);
            }
            off = align16(toff + info.trellis_bytes);

            const uoff = off;
            const su_name = try std.fmt.allocPrint(ia, "{s}.{s}", .{ stem, info.su_ext });
            try readBytesAny(ck, su_name, slab_dst[uoff..][0..info.su_bytes]);
            off = align16(uoff + info.su_bytes);

            const voff = off;
            const sv_name = try std.fmt.allocPrint(ia, "{s}.{s}", .{ stem, info.sv_ext });
            try readBytesAny(ck, sv_name, slab_dst[voff..][0..info.sv_bytes]);
            off = align16(voff + info.sv_bytes);

            const cb_slot: u8 = if (pair_repack and info.halves == 8 and (info.codebook == 1 or info.codebook == 2))
                @intCast(info.codebook)
            else if (pair_repack and info.halves == 16 and info.codebook == 2)
                3
            else
                0;
            if (cb_slot == 0) {
                nax_ok = false;
            } else if (nax_cb == 0) {
                nax_cb = cb_slot;
            } else if (nax_cb != cb_slot) {
                nax_ok = false;
            }

            spec[3].* = .{
                .trellis = base_addr + toff,
                .su = base_addr + uoff,
                .sv = base_addr + voff,
                .tile_k_stride = if (pair_repack) @as(u64, tile_b * 2) else info.tile_k_stride,
                .tile_n_stride = if (pair_repack) @as(u64, k_tiles * tile_b * 2) else info.tile_n_stride,
                .halves = info.halves,
                .codebook = info.codebook,
                .su_signs = info.su_signs,
                .sv_signs = info.sv_signs,
                .reserved = @intFromBool(pair_repack),
            };
        }
    }

    const desc_bytes = c.experts * @sizeOf(ExpertDesc);
    const gb = try device.buffer(desc_bytes, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
    try ownBuffer(a, owned, gb);
    @memcpy(gb.contents()[0..desc_bytes], std.mem.sliceAsBytes(dg));

    const ub = try device.buffer(desc_bytes, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
    try ownBuffer(a, owned, ub);
    @memcpy(ub.contents()[0..desc_bytes], std.mem.sliceAsBytes(du));

    const db = try device.buffer(desc_bytes, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
    try ownBuffer(a, owned, db);
    @memcpy(db.contents()[0..desc_bytes], std.mem.sliceAsBytes(dd));

    return .{
        .router = router,
        .shared_gate = shared_gate,
        .shared_g = shared_g,
        .shared_u = shared_u,
        .shared_down = shared_down,
        .shared_affine = shared_affine,
        .slab = slab,
        .gate_desc = gb,
        .up_desc = ub,
        .down_desc = db,
        .nax_cb = if (nax_ok) nax_cb else 0,
    };
}

fn loadMat(a: std.mem.Allocator, device: mtl.Device, ck: *const cp.Checkpoint, stage: *cp.Stage, owned: *std.ArrayList(mtl.Buffer), module: []const u8, n: usize, k: usize) !Exl3Mat {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const ta = arena.allocator();
    const trellis_name = try std.mem.concat(ta, u8, &.{ module, ".trellis" });
    if (ck.has(trellis_name)) {
        const trellis = try ck.get(trellis_name);
        if (trellis.dtype != .i16 or trellis.rank != 3 or trellis.shape[0] != k / 16 or trellis.shape[1] != n / 16 or trellis.shape[2] % 8 != 0)
            return error.BadNativeTensor;
        const halves: u8 = std.math.cast(u8, trellis.shape[2] / 8) orelse return error.BadNativeTensor;
        const codebook = try codebookOf(ta, ck, module);
        if (halves % 2 == 1 and codebook == .mcg) return error.UnsupportedExl3Width; // mcg half: DSV4.1 only
        const suh_name = try std.mem.concat(ta, u8, &.{ module, ".suh" });
        const su_packed = !ck.has(suh_name);
        const su_t = try ck.get(if (su_packed) try std.mem.concat(ta, u8, &.{ module, ".su" }) else suh_name);
        const sv_t = try ck.get(try std.mem.concat(ta, u8, &.{ module, if (su_packed) ".sv" else ".svh" }));
        if (su_packed) {
            _ = try checked(su_t, .i16, &.{k / 16});
            _ = try checked(sv_t, .i16, &.{n / 16});
        } else {
            _ = try checked(su_t, .f16, &.{k});
            _ = try checked(sv_t, .f16, &.{n});
        }
        const bias_name = try std.mem.concat(ta, u8, &.{ module, ".bias" });
        const bias: ?proj.View = if (ck.has(bias_name)) blk: {
            const bt = try checked(try ck.get(bias_name), .f16, &.{n});
            break :blk .{ .buffer = bt.buffer, .offset = bt.offset };
        } else null;
        const mat = proj.Matrix{
            .trellis = .{ .buffer = trellis.buffer, .offset = trellis.offset },
            .suh = .{ .buffer = su_t.buffer, .offset = su_t.offset },
            .svh = .{ .buffer = sv_t.buffer, .offset = sv_t.offset },
            .bias = bias,
            .k = k,
            .n = n,
            .width = .{ .halves = halves },
            .codebook = codebook,
            .suh_format = if (su_packed) .packed_signs else .f16,
            .svh_format = if (su_packed) .packed_signs else .f16,
        };
        try mat.validate();
        return .{ .exl3 = .{ .mat = mat } };
    }
    const wname = try std.mem.concat(ta, u8, &.{ module, ".weight" });
    const resident = ck.tensors.contains(wname);
    var t: cp.Tensor = undefined;
    if (resident) {
        t = try ck.get(wname);
    } else {
        try stage.reserve(ck, &.{wname});
        t = try stage.read(ck, wname);
    }
    defer if (!resident) stage.reset();
    if (t.rank != 2 or t.shape[0] != n or t.shape[1] != k) return error.BadNativeTensor;
    if (t.dtype == .bf16 and resident) {
        return .{ .bf16 = .{ .weight = t.buffer, .offset = t.offset, .n = @intCast(n), .k = @intCast(k) } };
    }
    const count = n * k;
    const buf = try device.buffer(count * 2, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
    try ownBuffer(a, owned, buf);
    const dst = buf.slice(u16, count);
    switch (t.dtype) {
        .bf16 => @memcpy(dst, t.host(u16)[0..count]),
        .f16 => for (t.host(f16)[0..count], dst) |v, *d| {
            d.* = f32ToBf16(@floatCast(v));
        },
        .f32 => for (t.host(f32)[0..count], dst) |v, *d| {
            d.* = f32ToBf16(v);
        },
        else => return error.BadNativeTensor,
    }
    return .{ .bf16 = .{ .weight = buf, .offset = 0, .n = @intCast(n), .k = @intCast(k) } };
}

const Part = struct { name: []const u8, n: usize };

fn readTensorAny(ck: *const cp.Checkpoint, stage: *cp.Stage, name: []const u8) !cp.Tensor {
    if (ck.tensors.contains(name)) return ck.get(name);
    return stage.read(ck, name);
}

fn loadLinear(a: std.mem.Allocator, device: mtl.Device, ck: *const cp.Checkpoint, stage: *cp.Stage, owned: *std.ArrayList(mtl.Buffer), exl3_runs: *std.ArrayList([]Exl3Run), parts: []const Part, k: usize) !projection.Linear {
    if (parts.len == 0) return error.BadProjectionShape;
    {
        var arena = std.heap.ArenaAllocator.init(a);
        defer arena.deinit();
        const ta = arena.allocator();
        const first_scales = try std.mem.concat(ta, u8, &.{ parts[0].name, ".scales" });
        if (ck.has(first_scales)) {
            if (parts.len > 3) return error.BadProjectionShape;
            var to_stage: [9][]const u8 = undefined;
            var n_stage: usize = 0;
            var names: [9][]const u8 = undefined;
            for (parts, 0..) |p, i| {
                for ([_][]const u8{ ".weight", ".scales", ".biases" }, 0..) |sfx, j| {
                    const nm = try std.mem.concat(ta, u8, &.{ p.name, sfx });
                    names[i * 3 + j] = nm;
                    if (!ck.tensors.contains(nm)) {
                        to_stage[n_stage] = nm;
                        n_stage += 1;
                    }
                }
            }
            if (n_stage > 0) try stage.reserve(ck, to_stage[0..n_stage]);
            defer if (n_stage > 0) stage.reset();
            var triples: [3]projection.Triple = undefined;
            for (parts, 0..) |p, i| {
                const wt = try readTensorAny(ck, stage, names[i * 3]);
                const sc = try readTensorAny(ck, stage, names[i * 3 + 1]);
                const bi = try readTensorAny(ck, stage, names[i * 3 + 2]);
                if (wt.rank != 2 or wt.dtype != .u32 or wt.shape[0] != p.n or wt.shape[1] == 0) return error.BadNativeTensor;
                if (sc.rank != 2 or sc.dtype != .bf16 or sc.shape[0] != p.n or sc.shape[1] == 0) return error.BadNativeTensor;
                if (bi.rank != 2 or bi.dtype != .bf16 or bi.shape[0] != p.n or bi.shape[1] != sc.shape[1]) return error.BadNativeTensor;
                if ((wt.shape[1] * 32) % k != 0 or k % sc.shape[1] != 0) return error.BadAffineMetadata;
                const bits: u8 = @intCast((wt.shape[1] * 32) / k);
                const group: u32 = @intCast(k / sc.shape[1]);
                triples[i] = .{ .weight = wt, .scales = sc, .biases = bi, .bits = bits, .group = group, .gn = p.n };
            }
            return projection.prepare(device, a, owned, triples[0..parts.len], 32);
        }
    }
    const runs = try a.alloc(Exl3Run, parts.len);
    errdefer a.free(runs);
    var first: u32 = 0;
    for (parts, runs) |p, *r| {
        r.* = .{ .mat = try loadMat(a, device, ck, stage, owned, p.name, p.n, k), .first = first };
        first += @intCast(p.n);
    }
    try exl3_runs.append(a, runs);
    const dummy = projection.Ref{ .buffer = owned.items[0] };
    return .{
        .words = dummy,
        .pairs = dummy,
        .n = first,
        .k = @intCast(k),
        .tile = 32,
        .slices = 1,
        .bits = 4,
        .group = 64,
        .exl3 = .{ .runs = runs, .n = first, .k = @intCast(k) },
    };
}

fn namespace(ck: *const cp.Checkpoint) !struct { text: []const u8, head: []const u8 } {
    const text: []const u8 = if (ck.has("model.language_model.embed_tokens.weight"))
        "model.language_model."
    else if (ck.has("language_model.model.embed_tokens.weight"))
        "language_model.model."
    else if (ck.has("model.embed_tokens.weight"))
        "model."
    else
        return error.MissingTextNamespace;
    const head = if (ck.has("lm_head.trellis") or ck.has("lm_head.weight"))
        "lm_head"
    else
        try std.fmt.allocPrint(ck.allocator, "{s}lm_head", .{text});
    return .{ .text = text, .head = head };
}

pub fn loadWeights(a: std.mem.Allocator, device: mtl.Device, ck: *const cp.Checkpoint, s: *const cfg.Shard) !wts.Weights {
    if (s.ranks != 1) return error.UnqualifiedQwenFormat;
    const c = s.local;
    const ns = try namespace(ck);
    defer if (!std.mem.eql(u8, ns.head, "lm_head")) a.free(ns.head);
    var owned: std.ArrayList(mtl.Buffer) = .empty;
    errdefer {
        for (owned.items) |b| b.deinit();
        owned.deinit(a);
    }
    var exl3_runs: std.ArrayList([]Exl3Run) = .empty;
    errdefer {
        for (exl3_runs.items) |r| a.free(r);
        exl3_runs.deinit(a);
    }
    const layers = try a.alloc(wts.Layer, c.layers);
    errdefer a.free(layers);
    try ownBuffer(a, &owned, try device.buffer(16, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked));
    var stage = cp.Stage{ .device = device };
    defer stage.deinit();
    const embed_name = try std.mem.concat(a, u8, &.{ ns.text, "embed_tokens.weight" });
    defer a.free(embed_name);
    const embed_bf16 = try checked(try ck.get(embed_name), .bf16, &.{ c.vocab, c.hidden });
    var total_moe_slab_bytes: usize = 0;
    var first_nax_cb: u8 = 0;
    for (layers, 0..) |*l, i| {
        var arena = std.heap.ArenaAllocator.init(a);
        defer arena.deinit();
        const ta = arena.allocator();
        const lp = try std.fmt.allocPrint(ta, "{s}layers.{d}.", .{ ns.text, i });
        const cat = struct {
            fn f(alloc: std.mem.Allocator, p: []const u8, sub: []const u8) ![]const u8 {
                return std.mem.concat(alloc, u8, &.{ p, sub });
            }
        }.f;
        const mixer: @FieldType(wts.Layer, "mixer") = switch (c.kind(i)) {
            .linear => .{ .linear = .{
                .qkv = try loadLinear(a, device, ck, &stage, &owned, &exl3_runs, &.{.{ .name = try cat(ta, lp, "linear_attn.in_proj_qkv"), .n = c.gdnQkvDim() }}, c.hidden),
                .zba = try loadLinear(a, device, ck, &stage, &owned, &exl3_runs, &.{
                    .{ .name = try cat(ta, lp, "linear_attn.in_proj_z"), .n = c.gdnValueDim() },
                    .{ .name = try cat(ta, lp, "linear_attn.in_proj_b"), .n = c.v_heads },
                    .{ .name = try cat(ta, lp, "linear_attn.in_proj_a"), .n = c.v_heads },
                }, c.hidden),
                .out = try loadLinear(a, device, ck, &stage, &owned, &exl3_runs, &.{.{ .name = try cat(ta, lp, "linear_attn.out_proj"), .n = c.hidden }}, c.gdnValueDim()),
                .conv = try checkedConv(try ck.get(try cat(ta, lp, "linear_attn.conv1d.weight")), c.gdnQkvDim(), c.conv_kernel),
                .a_log = try decayLog(try ck.get(try cat(ta, lp, "linear_attn.A_log")), c.v_heads),
                .dt = try scalarBf16(a, device, &owned, try ck.get(try cat(ta, lp, "linear_attn.dt_bias")), c.v_heads),
                .norm = try scalarBf16(a, device, &owned, try ck.get(try cat(ta, lp, "linear_attn.norm.weight")), c.dv),
            } },
            .attention => .{ .attention = .{
                .q = try loadLinear(a, device, ck, &stage, &owned, &exl3_runs, &.{.{ .name = try cat(ta, lp, "self_attn.q_proj"), .n = c.qDim() }}, c.hidden),
                .kv = try loadLinear(a, device, ck, &stage, &owned, &exl3_runs, &.{
                    .{ .name = try cat(ta, lp, "self_attn.k_proj"), .n = c.kvDim() },
                    .{ .name = try cat(ta, lp, "self_attn.v_proj"), .n = c.kvDim() },
                }, c.hidden),
                .out = try loadLinear(a, device, ck, &stage, &owned, &exl3_runs, &.{.{ .name = try cat(ta, lp, "self_attn.o_proj"), .n = c.hidden }}, c.heads * c.head_dim),
                .q_norm = try scalarBf16(a, device, &owned, try ck.get(try cat(ta, lp, "self_attn.q_norm.weight")), c.head_dim),
                .k_norm = try scalarBf16(a, device, &owned, try ck.get(try cat(ta, lp, "self_attn.k_norm.weight")), c.head_dim),
            } },
        };
        if (c.moe()) {
            const emo = try loadExl3MoeLayer(a, device, ck, &stage, &owned, lp, c);
            total_moe_slab_bytes += emo.slab.length();
            if (i == 0) first_nax_cb = emo.nax_cb;
            const dummy_ref = projection.Ref{ .buffer = owned.items[0] };
            const dummy_lin = projection.Linear{ .words = dummy_ref, .pairs = dummy_ref, .n = 0, .k = 0, .tile = 32, .slices = 1, .bits = 16, .group = 0 };
            const gu = if (emo.shared_affine) try loadLinear(a, device, ck, &stage, &owned, &exl3_runs, &.{
                .{ .name = try cat(ta, lp, "mlp.shared_expert.gate_proj"), .n = c.intermediate },
                .{ .name = try cat(ta, lp, "mlp.shared_expert.up_proj"), .n = c.intermediate },
            }, c.hidden) else dummy_lin;
            const down = if (emo.shared_affine) try loadLinear(a, device, ck, &stage, &owned, &exl3_runs, &.{
                .{ .name = try cat(ta, lp, "mlp.shared_expert.down_proj"), .n = c.hidden },
            }, c.intermediate) else dummy_lin;
            l.* = .{
                .norm = try scalarBf16(a, device, &owned, try ck.get(try cat(ta, lp, "input_layernorm.weight")), c.hidden),
                .post_norm = try scalarBf16(a, device, &owned, try ck.get(try cat(ta, lp, "post_attention_layernorm.weight")), c.hidden),
                .gu = gu,
                .down = down,
                .exl3_moe = emo,
                .mixer = mixer,
            };
        } else {
            l.* = .{
                .norm = try scalarBf16(a, device, &owned, try ck.get(try cat(ta, lp, "input_layernorm.weight")), c.hidden),
                .post_norm = try scalarBf16(a, device, &owned, try ck.get(try cat(ta, lp, "post_attention_layernorm.weight")), c.hidden),
                .gu = try loadLinear(a, device, ck, &stage, &owned, &exl3_runs, &.{
                    .{ .name = try cat(ta, lp, "mlp.gate_proj"), .n = c.intermediate },
                    .{ .name = try cat(ta, lp, "mlp.up_proj"), .n = c.intermediate },
                }, c.hidden),
                .down = try loadLinear(a, device, ck, &stage, &owned, &exl3_runs, &.{.{ .name = try cat(ta, lp, "mlp.down_proj"), .n = c.hidden }}, c.intermediate),
                .mixer = mixer,
            };
        }
    }
    if (c.moe()) {
        std.log.info("qwen27: loaded {d} EXL3 MoE layers ({d} experts/layer, {d} MiB slabs, nax_cb={d})", .{
            c.layers, c.experts, total_moe_slab_bytes >> 20, first_nax_cb,
        });
    }
    const norm_name = try std.mem.concat(a, u8, &.{ ns.text, "norm.weight" });
    defer a.free(norm_name);
    const norm = try scalarBf16(a, device, &owned, try ck.get(norm_name), c.hidden);
    const head = try loadLinear(a, device, ck, &stage, &owned, &exl3_runs, &.{.{ .name = ns.head, .n = c.vocab }}, c.hidden);
    const dummy_embed: projection.Triple = .{ .weight = embed_bf16, .scales = embed_bf16, .biases = embed_bf16, .bits = 4, .group = 64 };
    return .{
        .allocator = a,
        .layers = layers,
        .embed = dummy_embed,
        .embed_bf16 = embed_bf16,
        .norm = norm,
        .head = head,
        .owned = owned,
        .exl3_runs = exl3_runs,
    };
}
