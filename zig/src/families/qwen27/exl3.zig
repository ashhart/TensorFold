//! Native Metal EXL3 weight loading, row-invariant BF16 backbone, and Metal 4 NAX EXL3 MoE dispatch for Qwen3.5.
const std = @import("std");
const mtl = @import("metal");
const core = @import("core");
const proj = core.exl3_projection;
const nax_mod = core.exl3_nax;
const profile = core.gpu_profile;
const source = @import("qwen_runtime_sources");
const cfg = @import("config.zig");
const wts = @import("gpu_weights.zig");
const projection = @import("projection.zig");
const moe_mod = @import("exl3_moe.zig");
const load_mod = @import("exl3_load.zig");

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

pub const MoeArgs = extern struct {
    rows: u32,
    hidden: u32,
    num_experts: u32,
    top_k: u32,
    moe_inter: u32,
    has_shared: u32,
};

pub const MoeNaxArgs = extern struct {
    rows: u32,
    hidden: u32,
    num_experts: u32,
    top_k: u32,
    moe_inter: u32,
    use_buckets: u32,
};

pub const ExpertDesc = extern struct {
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

pub fn align16(v: usize) usize {
    return std.mem.alignForward(usize, v, 16);
}

pub fn ownBuffer(a: std.mem.Allocator, owned: *std.ArrayList(mtl.Buffer), b: mtl.Buffer) !void {
    owned.append(a, b) catch |err| {
        b.deinit();
        return err;
    };
}

/// Validates BF16 projection geometry and overflow-checked buffer bounds before GPU dispatch.
pub fn checkBf16Mat(n: u32, k: u32, rows: u32, ldy: u32, col_off: u32, x_off: usize, x_len: usize, w_off: usize, w_len: usize, y_off: usize, y_len: usize) !void {
    if (rows == 0) return error.BadCoreProjectionRows;
    if (n == 0 or k == 0) return error.BadProjectionShape;
    const col_end = std.math.add(u32, col_off, n) catch return error.InvalidExl3Stride;
    if (col_end > ldy) return error.InvalidExl3Stride;
    const x_elems = std.math.mul(usize, rows, k) catch return error.BufferOutOfBounds;
    const x_bytes = std.math.mul(usize, x_elems, 2) catch return error.BufferOutOfBounds;
    const x_end = std.math.add(usize, x_off, x_bytes) catch return error.BufferOutOfBounds;
    if (x_end > x_len) return error.BufferOutOfBounds;
    const w_elems = std.math.mul(usize, n, k) catch return error.BufferOutOfBounds;
    const w_bytes = std.math.mul(usize, w_elems, 2) catch return error.BufferOutOfBounds;
    const w_end = std.math.add(usize, w_off, w_bytes) catch return error.BufferOutOfBounds;
    if (w_end > w_len) return error.BufferOutOfBounds;
    const y_span = std.math.add(usize, std.math.mul(usize, rows - 1, ldy) catch return error.BufferOutOfBounds, col_end) catch return error.BufferOutOfBounds;
    const y_bytes = std.math.mul(usize, y_span, 2) catch return error.BufferOutOfBounds;
    const y_end = std.math.add(usize, y_off, y_bytes) catch return error.BufferOutOfBounds;
    if (y_end > y_len) return error.BufferOutOfBounds;
}

/// Validates fused BF16 gate+up+SwiGLU geometry, 16-byte alignment, and buffer bounds before GPU dispatch.
pub fn checkBf16GuSwiglu(gn: u32, gk: u32, un: u32, uk: u32, rows: u32, x_off: usize, x_len: usize, g_off: usize, g_len: usize, u_off: usize, u_len: usize, act_off: usize, act_len: usize) !void {
    if (rows == 0) return error.BadCoreProjectionRows;
    if (gn == 0 or gk == 0 or gn != un or gk != uk or (gk & 7) != 0) return error.BadProjectionShape;
    if ((x_off & 15) != 0 or (g_off & 15) != 0 or (u_off & 15) != 0) return error.BadProjectionShape;
    try checkBf16Mat(gn, gk, rows, gn, 0, x_off, x_len, g_off, g_len, act_off, act_len);
    const u_bytes = std.math.mul(usize, std.math.mul(usize, un, uk) catch return error.BufferOutOfBounds, 2) catch return error.BufferOutOfBounds;
    const u_end = std.math.add(usize, u_off, u_bytes) catch return error.BufferOutOfBounds;
    if (u_end > u_len) return error.BufferOutOfBounds;
}

const Bf16FastPipes = struct {
    gemv: [4]mtl.Pipeline,
    ksplit: [4]mtl.Pipeline,
    gu_swiglu: [4]mtl.Pipeline,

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
        return out;
    }

    fn deinit(p: *Bf16FastPipes) void {
        for (p.gu_swiglu) |pipe| pipe.deinit();
        for (p.ksplit) |pipe| pipe.deinit();
        for (p.gemv) |pipe| pipe.deinit();
    }
};

pub const Gpu = struct {
    pipes: proj.Pipelines,
    nax: ?nax_mod.Pipelines,
    bf16_proj: mtl.Pipeline,
    bf16_fast: Bf16FastPipes,
    moe: ?moe_mod.MoeGpu = null,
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
        var moe: ?moe_mod.MoeGpu = if (c.moe()) try moe_mod.MoeGpu.init(device, c) else null;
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

    /// Row-invariant BF16 projection (`rows = 1` vs `N` bit-exact across GEMV and K-split variants).
    pub fn encodeBf16Mat(g: *const Gpu, enc: mtl.ComputeEncoder, mat: Bf16Mat, x: projection.Ref, y: projection.Ref, rows: u32, ldy: u32, col_off: u32, with_barrier: bool) !void {
        try checkBf16Mat(mat.n, mat.k, rows, ldy, col_off, x.offset, x.buffer.length(), mat.offset, mat.weight.length(), y.offset, y.buffer.length());
        if ((mat.k & 7) == 0 and (x.offset & 15) == 0 and (mat.offset & 15) == 0) {
            const args = Bf16FastArgs{
                .rows = rows,
                .n = mat.n,
                .k = mat.k,
                .ldy = ldy,
                .col_off = col_off,
            };
            // Reduction order depends solely on (n, k), never on row count, preserving 0-ULP parity across rows.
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

    /// Row-invariant fused BF16 shared gate+up+SwiGLU (`rows = 1` vs `N` bit-exact 4-SG K-split order).
    pub fn encodeBf16GuSwiglu(g: *const Gpu, enc: mtl.ComputeEncoder, gm: Bf16Mat, um: Bf16Mat, x: projection.Ref, act: projection.Ref, rows: u32, with_barrier: bool) !void {
        try checkBf16GuSwiglu(gm.n, gm.k, um.n, um.k, rows, x.offset, x.buffer.length(), gm.offset, gm.weight.length(), um.offset, um.weight.length(), act.offset, act.buffer.length());
        const args = Bf16FastArgs{ .rows = rows, .n = gm.n, .k = gm.k, .ldy = gm.n, .col_off = 0 };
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
                    if (mat.k != lin.k) return error.BadProjectionShape;
                    try g.encodeBf16Mat(enc, mat, x, y, rows, lin.n, run.first, false);
                },
            }
        }
        try span.end();
    }

    /// Fused BF16 router + shared expert + row-invariant Metal 4 NAX EXL3 routed experts + combine into `y`.
    pub const encodeMoe = moe_mod.encodeMoe;
};

pub const prefixes = load_mod.prefixes;
pub const deferred = load_mod.deferred;
pub const loadWeights = load_mod.loadWeights;
