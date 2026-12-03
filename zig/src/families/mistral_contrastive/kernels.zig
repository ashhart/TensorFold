//! Metal pipelines and encoder dispatch helpers for mistral_contrastive.
const std = @import("std");
const mtl = @import("metal");
const frags = @import("../../core/frags.zig");
const contracts = @import("contracts.zig");
const wts = @import("weights.zig");
const ck = @import("../../core/checkpoint_metal.zig");

const RmsArgs = extern struct { width: u32, eps: f32 };
const Rope1dArgs = extern struct { rows: u32, heads: u32, head_dim: u32, row_offset: u32, theta: f32 };
const Rope2dArgs = extern struct { rows: u32, frame_rows: u32, gw: u32, heads: u32, head_dim: u32, theta: f32 };
const Rope3dArgs = extern struct { rows: u32, mh: u32, mw: u32, heads: u32, head_dim: u32, theta: f32 };
const UnfoldArgs = extern struct { frames: u32, mh: u32, mw: u32, dim: u32 };
const AmaxArgs = extern struct { rows: u32, dim: u32 };
const MatvecArgs = extern struct { rows: u32, n: u32, k: u32, ldy: u32 };

pub const matvec_max_rows: usize = 32;

pub const Kernels = struct {
    embed: mtl.Pipeline,
    rms_norm: mtl.Pipeline,
    layer_norm: mtl.Pipeline,
    rope_1d: mtl.Pipeline,
    rope_2d: mtl.Pipeline,
    rope_3d: mtl.Pipeline,
    swiglu_pipe: mtl.Pipeline,
    gelu_exact: mtl.Pipeline,
    add_residual: mtl.Pipeline,
    add_bias: mtl.Pipeline,
    unfold_2x2: mtl.Pipeline,
    amax_pool: mtl.Pipeline,
    matvecs: [6]mtl.Pipeline,
    gemm_pipe: mtl.Pipeline,
    attn_causal: mtl.Pipeline,
    attn_bidir: mtl.Pipeline,

    pub fn load(gpa: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, text_heads: u32, vision_heads: u32) !Kernels {
        if (!contracts.available(device)) return error.UnsupportedGpu;
        try frags.check(device, queue, gpa);

        const ops_lib = try mtl.Library.fromSource(device, contracts.opsSource(), .{
            .language = mtl.CompileOptions.mlx().language,
            .math_functions = .precise,
        });
        defer ops_lib.deinit();

        const gemm_src = try contracts.gemmSource(device, gpa);
        defer gpa.free(gemm_src);
        const gemm_lib = try mtl.Library.fromSource(device, gemm_src, mtl.CompileOptions.mlx());
        defer gemm_lib.deinit();

        const causal_src = try contracts.attnSourceFor(device, gpa, true, text_heads);
        defer gpa.free(causal_src);
        const causal_lib = try mtl.Library.fromSource(device, causal_src, mtl.CompileOptions.mlx());
        defer causal_lib.deinit();

        const bidir_src = try contracts.attnSourceFor(device, gpa, false, vision_heads);
        defer gpa.free(bidir_src);
        const bidir_lib = try mtl.Library.fromSource(device, bidir_src, mtl.CompileOptions.mlx());
        defer bidir_lib.deinit();

        const mv_names = [6][:0]const u8{
            "mc_matvec_1", "mc_matvec_2",  "mc_matvec_4",
            "mc_matvec_8", "mc_matvec_16", "mc_matvec_32",
        };
        var matvecs: [6]mtl.Pipeline = undefined;
        for (mv_names, 0..) |name, idx| {
            matvecs[idx] = try mtl.Pipeline.init(device, ops_lib, name, false);
        }

        return .{
            .embed = try mtl.Pipeline.init(device, ops_lib, "mc_embed_rows", false),
            .rms_norm = try mtl.Pipeline.init(device, ops_lib, "mc_rms_norm", false),
            .layer_norm = try mtl.Pipeline.init(device, ops_lib, "mc_layer_norm", false),
            .rope_1d = try mtl.Pipeline.init(device, ops_lib, "mc_rope_1d_interleaved", false),
            .rope_2d = try mtl.Pipeline.init(device, ops_lib, "mc_rope_2d_interleaved", false),
            .rope_3d = try mtl.Pipeline.init(device, ops_lib, "mc_rope_3d_rotate_half", false),
            .swiglu_pipe = try mtl.Pipeline.init(device, ops_lib, "mc_swiglu", false),
            .gelu_exact = try mtl.Pipeline.init(device, ops_lib, "mc_gelu_exact", false),
            .add_residual = try mtl.Pipeline.init(device, ops_lib, "mc_add_residual", false),
            .add_bias = try mtl.Pipeline.init(device, ops_lib, "mc_add_bias", false),
            .unfold_2x2 = try mtl.Pipeline.init(device, ops_lib, "mc_unfold_2x2", false),
            .amax_pool = try mtl.Pipeline.init(device, ops_lib, "mc_amax_pool", false),
            .matvecs = matvecs,
            .gemm_pipe = try mtl.Pipeline.init(device, gemm_lib, contracts.gemm_name, false),
            .attn_causal = try mtl.Pipeline.init(device, causal_lib, contracts.attn_causal_name, false),
            .attn_bidir = try mtl.Pipeline.init(device, bidir_lib, contracts.attn_bidir_name, false),
        };
    }

    pub fn deinit(k: *Kernels) void {
        for (&k.matvecs) |*pipe| pipe.deinit();
        inline for (.{
            &k.embed,       &k.rms_norm,    &k.layer_norm,   &k.rope_1d,  &k.rope_2d,    &k.rope_3d,
            &k.swiglu_pipe, &k.gelu_exact,  &k.add_residual, &k.add_bias, &k.unfold_2x2, &k.amax_pool,
            &k.gemm_pipe,   &k.attn_causal, &k.attn_bidir,
        }) |pipe| pipe.deinit();
    }

    pub fn embedRows(k: *const Kernels, e: mtl.ComputeEncoder, table: ck.Tensor, ids: mtl.Buffer, out: mtl.Buffer, rows: usize, dim: usize) void {
        const d_u32: u32 = @intCast(dim);
        e.setPipeline(k.embed);
        e.setBuffer(table.buffer, table.offset, 0);
        e.setBuffer(ids, 0, 1);
        e.setBuffer(out, 0, 2);
        e.setBytes(std.mem.asBytes(&d_u32), 3);
        e.dispatchThreads(mtl.Size.of(dim, rows, 1), mtl.Size.of(64, 4, 1));
    }

    pub fn rmsNormTo(k: *const Kernels, e: mtl.ComputeEncoder, x: mtl.Buffer, x_off: usize, w: ck.Tensor, y: mtl.Buffer, y_off: usize, rows: usize, width: usize, eps: f32) void {
        const args: RmsArgs = .{ .width = @intCast(width), .eps = eps };
        e.setPipeline(k.rms_norm);
        e.setBuffer(x, x_off, 0);
        e.setBuffer(w.buffer, w.offset, 1);
        e.setBuffer(y, y_off, 2);
        e.setBytes(std.mem.asBytes(&args), 3);
        e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn rmsNorm(k: *const Kernels, e: mtl.ComputeEncoder, x: mtl.Buffer, x_off: usize, w: ck.Tensor, y: mtl.Buffer, rows: usize, width: usize, eps: f32) void {
        k.rmsNormTo(e, x, x_off, w, y, 0, rows, width, eps);
    }

    pub fn layerNorm(k: *const Kernels, e: mtl.ComputeEncoder, x: mtl.Buffer, w: ck.Tensor, b: ck.Tensor, y: mtl.Buffer, rows: usize, width: usize, eps: f32) void {
        const args: RmsArgs = .{ .width = @intCast(width), .eps = eps };
        e.setPipeline(k.layer_norm);
        e.setBuffer(x, 0, 0);
        e.setBuffer(w.buffer, w.offset, 1);
        e.setBuffer(b.buffer, b.offset, 2);
        e.setBuffer(y, 0, 3);
        e.setBytes(std.mem.asBytes(&args), 4);
        e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn gemm(k: *const Kernels, e: mtl.ComputeEncoder, d: wts.Dense, in: mtl.Buffer, out: mtl.Buffer, out_off: usize, rows: usize) void {
        if (rows > 0 and rows <= matvec_max_rows and (d.k & 7) == 0) {
            const idx: usize = if (rows <= 1) 0 else if (rows <= 2) 1 else if (rows <= 4) 2 else if (rows <= 8) 3 else if (rows <= 16) 4 else 5;
            const args: MatvecArgs = .{ .rows = @intCast(rows), .n = @intCast(d.n), .k = @intCast(d.k), .ldy = @intCast(d.n) };
            e.setPipeline(k.matvecs[idx]);
            e.setBuffer(in, 0, 0);
            e.setBuffer(d.buf, d.off, 1);
            e.setBytes(std.mem.asBytes(&args), 2);
            e.setBuffer(out, out_off, 3);
            e.dispatchGroups(mtl.Size.of((d.n + 7) / 8, 1, 1), mtl.Size.of(32, 8, 1));
            return;
        }
        const tn = (d.n + 127) / 128;
        const tm = (rows + 63) / 64;
        var params: [16]i32 = @splat(0);
        const vals = [_]usize{ rows, d.n, d.k, d.k, d.k, d.n, tn, tm, 0, d.k / 256, 0, 0, 0, 0, 0 };
        for (vals, 0..) |v, idx| params[idx] = @intCast(v);
        e.setPipeline(k.gemm_pipe);
        e.setBuffer(in, 0, 0);
        e.setBuffer(d.buf, d.off, 1);
        e.setBytes(std.mem.asBytes(&params), 2);
        e.setBuffer(out, out_off, 3);
        e.dispatchGroups(mtl.Size.of(tn, tm, 1), mtl.Size.of(32, 4, 2));
    }

    pub fn addBias(k: *const Kernels, e: mtl.ComputeEncoder, y: mtl.Buffer, b: ck.Tensor, rows: usize, width: usize) void {
        const w_u32: u32 = @intCast(width);
        e.setPipeline(k.add_bias);
        e.setBuffer(y, 0, 0);
        e.setBuffer(b.buffer, b.offset, 1);
        e.setBytes(std.mem.asBytes(&w_u32), 2);
        e.dispatchThreads(mtl.Size.of(width, rows, 1), mtl.Size.of(64, 4, 1));
    }

    pub fn linearBias(k: *const Kernels, e: mtl.ComputeEncoder, lb: wts.LinearBias, in: mtl.Buffer, out: mtl.Buffer, rows: usize) void {
        k.gemm(e, lb.weight, in, out, 0, rows);
        e.barrier();
        k.addBias(e, out, lb.bias, rows, lb.weight.n);
    }

    pub fn rope1dAt(k: *const Kernels, e: mtl.ComputeEncoder, qk: mtl.Buffer, byte_off: usize, rows: usize, heads: u32, theta: f32) void {
        const args: Rope1dArgs = .{ .rows = @intCast(rows), .heads = heads, .head_dim = contracts.head_dim, .row_offset = 0, .theta = theta };
        e.setPipeline(k.rope_1d);
        e.setBuffer(qk, byte_off, 0);
        e.setBytes(std.mem.asBytes(&args), 1);
        e.dispatchThreads(mtl.Size.of(contracts.head_dim / 2, heads, rows), mtl.Size.of(64, 4, 1));
    }

    pub fn rope1d(k: *const Kernels, e: mtl.ComputeEncoder, qk: mtl.Buffer, rows: usize, heads: u32, theta: f32) void {
        k.rope1dAt(e, qk, 0, rows, heads, theta);
    }

    pub fn rope2d(k: *const Kernels, e: mtl.ComputeEncoder, qk: mtl.Buffer, rows: usize, frame_rows: usize, gw: u32, heads: u32, theta: f32) void {
        const args: Rope2dArgs = .{ .rows = @intCast(rows), .frame_rows = @intCast(frame_rows), .gw = gw, .heads = heads, .head_dim = contracts.head_dim, .theta = theta };
        e.setPipeline(k.rope_2d);
        e.setBuffer(qk, 0, 0);
        e.setBytes(std.mem.asBytes(&args), 1);
        e.dispatchThreads(mtl.Size.of(contracts.head_dim / 2, heads, rows), mtl.Size.of(64, 4, 1));
    }

    pub fn rope3d(k: *const Kernels, e: mtl.ComputeEncoder, qk: mtl.Buffer, rows: usize, mh: u32, mw: u32, heads: u32, theta: f32) void {
        const args: Rope3dArgs = .{ .rows = @intCast(rows), .mh = mh, .mw = mw, .heads = heads, .head_dim = contracts.head_dim, .theta = theta };
        e.setPipeline(k.rope_3d);
        e.setBuffer(qk, 0, 0);
        e.setBytes(std.mem.asBytes(&args), 1);
        e.dispatchThreads(mtl.Size.of(contracts.head_dim / 2, heads, rows), mtl.Size.of(64, 4, 1));
    }

    pub fn attnAt(k: *const Kernels, e: mtl.ComputeEncoder, causal: bool, q: mtl.Buffer, kv_k: mtl.Buffer, v: mtl.Buffer, out: mtl.Buffer, byte_off: usize, rows: usize, heads: usize, batches: usize) void {
        const r_i: i32 = @intCast(rows);
        e.setPipeline(if (causal) k.attn_causal else k.attn_bidir);
        e.setBuffer(q, byte_off, 0);
        e.setBuffer(kv_k, byte_off, 1);
        e.setBuffer(v, byte_off, 2);
        e.setBuffer(out, byte_off, 3);
        e.setBytes(std.mem.asBytes(&r_i), 4);
        e.dispatchGroups(mtl.Size.of((rows + 31) / 32, heads, batches), mtl.Size.of(32, 2, 1));
    }

    pub fn attn(k: *const Kernels, e: mtl.ComputeEncoder, causal: bool, q: mtl.Buffer, kv_k: mtl.Buffer, v: mtl.Buffer, out: mtl.Buffer, rows: usize, heads: usize) void {
        k.attnAt(e, causal, q, kv_k, v, out, 0, rows, heads, 1);
    }

    pub fn swiglu(k: *const Kernels, e: mtl.ComputeEncoder, gate: mtl.Buffer, up: mtl.Buffer, out: mtl.Buffer, count: usize) void {
        const c_u32: u32 = @intCast(count);
        e.setPipeline(k.swiglu_pipe);
        e.setBuffer(gate, 0, 0);
        e.setBuffer(up, 0, 1);
        e.setBuffer(out, 0, 2);
        e.setBytes(std.mem.asBytes(&c_u32), 3);
        e.dispatchThreads(mtl.Size.of(count, 1, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn geluExact(k: *const Kernels, e: mtl.ComputeEncoder, x: mtl.Buffer, count: usize) void {
        const c_u32: u32 = @intCast(count);
        e.setPipeline(k.gelu_exact);
        e.setBuffer(x, 0, 0);
        e.setBytes(std.mem.asBytes(&c_u32), 1);
        e.dispatchThreads(mtl.Size.of(count, 1, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn addResidual(k: *const Kernels, e: mtl.ComputeEncoder, x: mtl.Buffer, x_off: usize, y: mtl.Buffer, count: usize) void {
        const c_u32: u32 = @intCast(count);
        e.setPipeline(k.add_residual);
        e.setBuffer(x, x_off, 0);
        e.setBuffer(y, 0, 1);
        e.setBytes(std.mem.asBytes(&c_u32), 2);
        e.dispatchThreads(mtl.Size.of(count, 1, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn unfold2x2(k: *const Kernels, e: mtl.ComputeEncoder, in: mtl.Buffer, out: mtl.Buffer, frames: u32, mh: u32, mw: u32, dim: u32) void {
        const args: UnfoldArgs = .{ .frames = frames, .mh = mh, .mw = mw, .dim = dim };
        e.setPipeline(k.unfold_2x2);
        e.setBuffer(in, 0, 0);
        e.setBuffer(out, 0, 1);
        e.setBytes(std.mem.asBytes(&args), 2);
        e.dispatchThreads(mtl.Size.of(4 * dim, frames * mh * mw, 1), mtl.Size.of(64, 4, 1));
    }

    pub fn amaxPool(k: *const Kernels, e: mtl.ComputeEncoder, x: mtl.Buffer, out: mtl.Buffer, rows: usize, dim: usize) void {
        const args: AmaxArgs = .{ .rows = @intCast(rows), .dim = @intCast(dim) };
        e.setPipeline(k.amax_pool);
        e.setBuffer(x, 0, 0);
        e.setBuffer(out, 0, 1);
        e.setBytes(std.mem.asBytes(&args), 2);
        e.dispatchThreads(mtl.Size.of(dim, 1, 1), mtl.Size.of(128, 1, 1));
    }
};
