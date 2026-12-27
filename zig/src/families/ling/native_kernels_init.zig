//! Pipeline compilation and teardown for lossless Ling Metal kernels (Metal 3 default, gated Metal 4 NAX).
const std = @import("std");
const mtl = @import("metal");
const sources = @import("ling_sources");
const types = @import("native_kernels_types.zig");
const exl3_mod = @import("native_exl3.zig");
const fitq2_exec = @import("native_fitq2_exec.zig");

pub const Bf16NaxPipes = struct {
    gemm: mtl.Pipeline,
    gemm_sn: mtl.Pipeline,
    gemm_f32: mtl.Pipeline,
    gu_swiglu: mtl.Pipeline,

    pub fn load(device: mtl.Device, metal4_kernels: bool) ?Bf16NaxPipes {
        return loadAll(device, metal4_kernels) catch null;
    }

    fn loadAll(device: mtl.Device, metal4_kernels: bool) !Bf16NaxPipes {
        if (!metal4_kernels or !device.tensorUnits()) return error.NaxUnsupported;
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const lib = try mtl.Library.fromSourceNoLog(device, sources.bf16_nax, mtl.CompileOptions.mlx());
        defer lib.deinit();
        const gemm = try mtl.Pipeline.initOptional(device, lib, "tf_ling_bf16_nax_gemm", false);
        errdefer gemm.deinit();
        const gemm_sn = try mtl.Pipeline.initOptional(device, lib, "tf_ling_bf16_nax_gemm_sn", false);
        errdefer gemm_sn.deinit();
        const gemm_f32 = try mtl.Pipeline.initOptional(device, lib, "tf_ling_bf16_nax_gemm_f32", false);
        errdefer gemm_f32.deinit();
        const gu_swiglu = try mtl.Pipeline.initOptional(device, lib, "tf_ling_bf16_nax_gu_swiglu", false);
        return .{
            .gemm = gemm,
            .gemm_sn = gemm_sn,
            .gemm_f32 = gemm_f32,
            .gu_swiglu = gu_swiglu,
        };
    }

    pub fn deinit(b: *Bf16NaxPipes) void {
        b.gu_swiglu.deinit();
        b.gemm_f32.deinit();
        b.gemm_sn.deinit();
        b.gemm.deinit();
    }
};

fn compileKimiUnit(a: std.mem.Allocator, device: mtl.Device, unit: []const u8) !mtl.Library {
    const text = try sources.withKimiCommon(a, unit);
    defer a.free(text);
    return mtl.Library.fromSource(device, text, mtl.CompileOptions.mlx());
}

/// Tracks all mandatory and optional initKernels pipelines (84-slot ceiling).
const PipeTracker = struct {
    pipes: [84]mtl.Pipeline = undefined,
    len: usize = 0,

    fn init(self: *@This(), device: mtl.Device, lib: mtl.Library, name: []const u8) !mtl.Pipeline {
        const p = try mtl.Pipeline.init(device, lib, name, false);
        std.debug.assert(self.len < self.pipes.len);
        self.pipes[self.len] = p;
        self.len += 1;
        return p;
    }

    fn initOpt(self: *@This(), device: mtl.Device, lib: mtl.Library, name: []const u8) ?mtl.Pipeline {
        const p = mtl.Pipeline.initOptional(device, lib, name, false) catch return null;
        std.debug.assert(self.len < self.pipes.len);
        self.pipes[self.len] = p;
        self.len += 1;
        return p;
    }

    fn deinitAll(self: *@This()) void {
        var i = self.len;
        while (i > 0) {
            i -= 1;
            self.pipes[i].deinit();
        }
    }
};

pub fn initKernels(comptime Kernels: type, a: std.mem.Allocator, device: mtl.Device, metal4_kernels: bool) !Kernels {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const use_m4 = metal4_kernels and device.tensorUnits();
    // TF_METAL_FP8_NAX41 is read before any library is built, so a malformed value is refused with nothing to free.
    const use_nax41 = (try @import("sys").metal_fp8_nax41.read()) and use_m4;
    var k: Kernels = undefined;
    var tracked: PipeTracker = .{};
    errdefer tracked.deinitAll();

    const lib_dense = try compileKimiUnit(a, device, sources.kimi_dense);
    defer lib_dense.deinit();
    k.interleave = try tracked.init(device, lib_dense, "k3_interleave");
    for (types.row_blocks, 0..) |rb, i| {
        var buf: [32]u8 = undefined;
        k.rows_bf16[i] = try tracked.init(device, lib_dense, try std.fmt.bufPrint(&buf, "k3_rows_bf16_r{d}", .{rb}));
        k.rows_f32[i] = try tracked.init(device, lib_dense, try std.fmt.bufPrint(&buf, "k3_rows_f32_r{d}", .{rb}));
    }

    const lib_norms = try compileKimiUnit(a, device, sources.kimi_norms);
    defer lib_norms.deinit();
    k.rms_norm = try tracked.init(device, lib_norms, "k3_rms_norm");
    k.add2 = try tracked.init(device, lib_norms, "k3_add2");
    k.embed = try tracked.init(device, lib_norms, "k3_embed");
    k.argmax = try tracked.init(device, lib_norms, "k3_argmax");

    const lib_kda = try compileKimiUnit(a, device, sources.ling_kda);
    defer lib_kda.deinit();
    k.kda = try tracked.init(device, lib_kda, "k3_kda");
    k.kda_prefill_prep = try tracked.init(device, lib_kda, "k3_kda_prefill_prep");
    k.kda_prefill_scan = try tracked.init(device, lib_kda, "k3_kda_prefill_scan");
    k.kda_prefill_onorm = try tracked.init(device, lib_kda, "k3_kda_prefill_onorm");
    k.kda_vsplit2_scan = try tracked.init(device, lib_kda, "k3_kda_vsplit2_scan");
    k.kda_dec_onorm = try tracked.init(device, lib_kda, "k3_kda_decode_onorm");

    const lib_bikda = try mtl.Library.fromSource(device, sources.bikda, mtl.CompileOptions.mlx());
    defer lib_bikda.deinit();
    k.bikda = try tracked.init(device, lib_bikda, "tf_ling_bikda");
    k.llada3_shortlist = try tracked.init(device, lib_bikda, "tf_ling_llada3_shortlist");

    const lib_mla = try compileKimiUnit(a, device, sources.kimi_mla);
    defer lib_mla.deinit();
    k.mla_cache = try tracked.init(device, lib_mla, "k3_mla_cache");
    k.mla_qlat = try tracked.init(device, lib_mla, "k3_mla_qlat");
    k.mla_attend = try tracked.init(device, lib_mla, "k3_mla_attend");
    k.mla_merge = try tracked.init(device, lib_mla, "k3_mla_merge");
    k.mla_uv = try tracked.init(device, lib_mla, "k3_mla_uv");

    const lib_lmla = try mtl.Library.fromSource(device, sources.mla, mtl.CompileOptions.mlx());
    defer lib_lmla.deinit();
    k.mla_rope_cache = try tracked.init(device, lib_lmla, "tf_ling_mla_rope_cache");
    k.mla_rope_q = try tracked.init(device, lib_lmla, "tf_ling_mla_rope_q");
    k.mla_gate_expand = try tracked.init(device, lib_lmla, "tf_ling_mla_gate_expand");

    const lib_route = try mtl.Library.fromSource(device, sources.route, mtl.CompileOptions.mlx());
    defer lib_route.deinit();
    k.ling_route = try tracked.init(device, lib_route, "tf_ling_route");

    const lib_ops = try mtl.Library.fromSource(device, sources.ops, mtl.CompileOptions.mlx());
    defer lib_ops.deinit();
    k.swiglu = try tracked.init(device, lib_ops, "tf_ling_swiglu");
    k.mask_vocab = try tracked.init(device, lib_ops, "tf_ling_mask_vocab");
    k.fp8_dequant = try tracked.init(device, lib_ops, "tf_ling_fp8_dequant");
    k.bf16_moe_gu = try tracked.init(device, lib_ops, "tf_ling_bf16_moe_gu");
    k.bf16_moe_down_combine = try tracked.init(device, lib_ops, "tf_ling_bf16_moe_down_combine");
    k.exl3 = try exl3_mod.Pipes.init(device, lib_ops, metal4_kernels);
    errdefer k.exl3.deinit();
    k.fitq2 = try fitq2_exec.Pipes.init(device, metal4_kernels);
    errdefer k.fitq2.deinit();

    const lib_csa = try mtl.Library.fromSource(device, sources.csa_indexer, mtl.CompileOptions.mlx());
    defer lib_csa.deinit();
    k.csa_update_keys = try tracked.init(device, lib_csa, "tf_ling_csa_update_keys");
    k.csa_rope_q = try tracked.init(device, lib_csa, "tf_ling_csa_rope_q");
    k.csa_score = try tracked.init(device, lib_csa, "tf_ling_csa_score");
    k.csa_topk = try tracked.init(device, lib_csa, "tf_ling_csa_topk");
    k.mla_sparse_attend = try tracked.init(device, lib_csa, "tf_ling_mla_sparse_attend");
    k.csa_window = .{
        .scores = try tracked.init(device, lib_csa, "tf_ling_csa_key_scores"),
        .weights = try tracked.init(device, lib_csa, "tf_ling_csa_key_weights"),
        .sums = try tracked.init(device, lib_csa, "tf_ling_csa_key_sums"),
    };

    const lib_fp8 = try mtl.Library.fromSource(device, sources.moe_fp8_nax, mtl.CompileOptions.mlx());
    defer lib_fp8.deinit();
    k.fp8_moe_gu = try tracked.init(device, lib_fp8, "tf_ling_fp8_moe_gu");
    k.fp8_moe_down = try tracked.init(device, lib_fp8, "tf_ling_fp8_moe_down");
    k.fp8_moe_down_f32 = try tracked.init(device, lib_fp8, "tf_ling_fp8_moe_down_f32");
    k.fp8_ep_merge = try tracked.init(device, lib_fp8, "tf_ling_fp8_ep_merge");
    k.fp8_moe_plan = try tracked.init(device, lib_fp8, "tf_ling_fp8_moe_plan");
    k.fp8_moe_reduce = try tracked.init(device, lib_fp8, "tf_ling_fp8_moe_reduce");
    k.fp8_moe_reduce_f32 = try tracked.init(device, lib_fp8, "tf_ling_fp8_moe_reduce_f32");
    k.fp8_moe_gu_nax = if (use_m4) tracked.initOpt(device, lib_fp8, "tf_ling_fp8_moe_gu_nax") else null;
    k.fp8_moe_down_nax = if (use_m4) tracked.initOpt(device, lib_fp8, "tf_ling_fp8_moe_down_nax") else null;
    k.fp8_moe_gu_nax41 = if (use_nax41) tracked.initOpt(device, lib_fp8, "tf_ling_fp8_moe_gu_nax41") else null;
    k.fp8_moe_down_nax41 = if (use_nax41) tracked.initOpt(device, lib_fp8, "tf_ling_fp8_moe_down_nax41") else null;

    const lib_proj = try mtl.Library.fromSource(device, sources.bf16_proj, mtl.CompileOptions.mlx());
    defer lib_proj.deinit();
    k.add_rms_norm = try tracked.init(device, lib_proj, "tf_ling_add_rms_norm");
    const suffixes = [5][]const u8{ "r1", "r2", "r4", "r8", "r16" };
    for (suffixes, 0..) |suf, i| {
        var nbuf: [48]u8 = undefined;
        k.bf16_gemv[i] = try tracked.init(device, lib_proj, try std.fmt.bufPrint(&nbuf, "tf_ling_bf16_gemv_{s}", .{suf}));
        k.bf16_ksplit[i] = try tracked.init(device, lib_proj, try std.fmt.bufPrint(&nbuf, "tf_ling_bf16_ksplit_{s}", .{suf}));
        k.bf16_gemv_f32[i] = try tracked.init(device, lib_proj, try std.fmt.bufPrint(&nbuf, "tf_ling_bf16_gemv_f32_{s}", .{suf}));
        k.bf16_ksplit_f32[i] = try tracked.init(device, lib_proj, try std.fmt.bufPrint(&nbuf, "tf_ling_bf16_ksplit_f32_{s}", .{suf}));
    }

    k.bf16_nax = Bf16NaxPipes.load(device, metal4_kernels);
    k.bf16_moe_gu_nax = null;
    k.bf16_moe_down_nax = null;
    k.mla_qlat_nax = null;
    k.sample_full = null;
    if (mtl.Library.fromSourceNoLog(device, sources.nemotron_sample, mtl.CompileOptions.mlx())) |lib_samp| {
        defer lib_samp.deinit();
        k.sample_full = mtl.Pipeline.initOptional(device, lib_samp, "tf_sample_full", false) catch null;
    } else |_| {}
    if (use_m4) {
        if (mtl.Library.fromSourceNoLog(device, sources.mla_nax_proj, mtl.CompileOptions.mlx())) |lib_mr| {
            defer lib_mr.deinit();
            k.mla_qlat_nax = mtl.Pipeline.initOptional(device, lib_mr, "tf_ling_mla_qlat_nax", false) catch null;
        } else |_| {}
        if (mtl.Library.fromSourceNoLog(device, sources.moe_bf16_nax, mtl.CompileOptions.mlx())) |lib_bm| {
            defer lib_bm.deinit();
            k.bf16_moe_gu_nax = tracked.initOpt(device, lib_bm, "tf_ling_bf16_moe_gu_nax");
            k.bf16_moe_down_nax = tracked.initOpt(device, lib_bm, "tf_ling_bf16_moe_down_nax");
        } else |_| {}
    }
    return k;
}

pub fn deinitKernels(k: anytype) void {
    if (k.bf16_moe_down_nax) |*p| p.deinit();
    if (k.bf16_moe_gu_nax) |*p| p.deinit();
    if (k.fp8_moe_down_nax41) |*p| p.deinit();
    if (k.fp8_moe_gu_nax41) |*p| p.deinit();
    k.fitq2.deinit();
    k.exl3.deinit();
    if (k.fp8_moe_down_nax) |*p| p.deinit();
    if (k.fp8_moe_gu_nax) |*p| p.deinit();
    if (k.sample_full) |*p| p.deinit();
    if (k.mla_qlat_nax) |*p| p.deinit();
    if (k.bf16_nax) |*b| b.deinit();
    for (&k.rows_bf16) |*p| p.deinit();
    for (&k.rows_f32) |*p| p.deinit();
    for (&k.bf16_gemv) |*p| p.deinit();
    for (&k.bf16_ksplit) |*p| p.deinit();
    for (&k.bf16_gemv_f32) |*p| p.deinit();
    for (&k.bf16_ksplit_f32) |*p| p.deinit();
    inline for (.{
        "interleave",        "rms_norm",         "add2",                  "embed",
        "argmax",            "kda",              "kda_prefill_prep",      "kda_prefill_scan",
        "kda_prefill_onorm", "kda_vsplit2_scan", "kda_dec_onorm",         "bikda",
        "llada3_shortlist",  "mla_cache",        "mla_qlat",              "mla_attend",
        "mla_merge",         "mla_uv",           "mla_rope_cache",        "mla_rope_q",
        "mla_gate_expand",   "ling_route",       "swiglu",                "mask_vocab",
        "fp8_dequant",       "bf16_moe_gu",      "bf16_moe_down_combine", "csa_update_keys",
        "csa_rope_q",        "csa_score",        "csa_topk",              "mla_sparse_attend",
        "fp8_moe_gu",        "fp8_moe_down",     "fp8_moe_down_f32",      "fp8_ep_merge",
        "fp8_moe_plan",      "fp8_moe_reduce",   "fp8_moe_reduce_f32",    "add_rms_norm",
        "csa_window",
    }) |f| @field(k, f).deinit();
}
