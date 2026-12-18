//! Metal 4 NAX EXL3 MoE and BF16 pipeline bundles for Ling native kernels.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("ling_sources");

pub const NaxPipes = struct {
    bucket: mtl.Pipeline,
    gu: [6][5]mtl.Pipeline,
    down: [6][5]mtl.Pipeline,
    gu_fused: ?[6][2]mtl.Pipeline = null,
    gu_mul1_sk4: ?[3]mtl.Pipeline = null,
    gu_p32_k64: [6]?mtl.Pipeline = @splat(null),
    dn_p32_k64: [6]?mtl.Pipeline = @splat(null),
    gu_p64_8sg: [6]?mtl.Pipeline = @splat(null),
    dn_p64_8sg: [6]?mtl.Pipeline = @splat(null),

    pub fn load(device: mtl.Device) ?NaxPipes {
        if (!device.tensorUnits()) return null;
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const lib = mtl.Library.fromSourceNoLog(device, sources.nax, mtl.CompileOptions.mlx()) catch return null;
        defer lib.deinit();
        const gu_names = [6][5][]const u8{
            .{ "qwen4_moe_exl3_nax_gu_m1_mcg", "qwen4_moe_exl3_nax_gu_m8_mcg", "qwen4_moe_exl3_nax_gu_m16_mcg", "qwen4_moe_exl3_nax_gu_p32_mcg", "qwen4_moe_exl3_nax_gu_p64_mcg" },
            .{ "qwen4_moe_exl3_nax_gu_m1_mul1", "qwen4_moe_exl3_nax_gu_m8_mul1", "qwen4_moe_exl3_nax_gu_m16_mul1", "qwen4_moe_exl3_nax_gu_p32_mul1", "qwen4_moe_exl3_nax_gu_p64_mul1" },
            .{ "qwen4_moe_exl3_nax_gu_m1_mul1_8bpw", "qwen4_moe_exl3_nax_gu_m8_mul1_8bpw", "qwen4_moe_exl3_nax_gu_m16_mul1_8bpw", "qwen4_moe_exl3_nax_gu_p32_mul1_8bpw", "qwen4_moe_exl3_nax_gu_p64_mul1_8bpw" },
            .{ "qwen4_moe_exl3_nax_gu_m1_mul1_5bpw", "qwen4_moe_exl3_nax_gu_m8_mul1_5bpw", "qwen4_moe_exl3_nax_gu_m16_mul1_5bpw", "qwen4_moe_exl3_nax_gu_p32_mul1_5bpw", "qwen4_moe_exl3_nax_gu_p64_mul1_5bpw" },
            .{ "qwen4_moe_exl3_nax_gu_m1_mul1_3bpw", "qwen4_moe_exl3_nax_gu_m8_mul1_3bpw", "qwen4_moe_exl3_nax_gu_m16_mul1_3bpw", "qwen4_moe_exl3_nax_gu_p32_mul1_3bpw", "qwen4_moe_exl3_nax_gu_p64_mul1_3bpw" },
            .{ "qwen4_moe_exl3_nax_gu_m1_mcg_3bpw", "qwen4_moe_exl3_nax_gu_m8_mcg_3bpw", "qwen4_moe_exl3_nax_gu_m16_mcg_3bpw", "qwen4_moe_exl3_nax_gu_p32_mcg_3bpw", "qwen4_moe_exl3_nax_gu_p64_mcg_3bpw" },
        };
        const dn_names = [6][5][]const u8{
            .{ "qwen4_moe_exl3_nax_down_m1_mcg", "qwen4_moe_exl3_nax_down_m8_mcg", "qwen4_moe_exl3_nax_down_m16_mcg", "qwen4_moe_exl3_nax_down_p32_mcg", "qwen4_moe_exl3_nax_down_p64_mcg" },
            .{ "qwen4_moe_exl3_nax_down_m1_mul1", "qwen4_moe_exl3_nax_down_m8_mul1", "qwen4_moe_exl3_nax_down_m16_mul1", "qwen4_moe_exl3_nax_down_p32_mul1", "qwen4_moe_exl3_nax_down_p64_mul1" },
            .{ "qwen4_moe_exl3_nax_down_m1_mul1_8bpw", "qwen4_moe_exl3_nax_down_m8_mul1_8bpw", "qwen4_moe_exl3_nax_down_m16_mul1_8bpw", "qwen4_moe_exl3_nax_down_p32_mul1_8bpw", "qwen4_moe_exl3_nax_down_p64_mul1_8bpw" },
            .{ "qwen4_moe_exl3_nax_down_m1_mul1_5bpw", "qwen4_moe_exl3_nax_down_m8_mul1_5bpw", "qwen4_moe_exl3_nax_down_m16_mul1_5bpw", "qwen4_moe_exl3_nax_down_p32_mul1_5bpw", "qwen4_moe_exl3_nax_down_p64_mul1_5bpw" },
            .{ "qwen4_moe_exl3_nax_down_m1_mul1_3bpw", "qwen4_moe_exl3_nax_down_m8_mul1_3bpw", "qwen4_moe_exl3_nax_down_m16_mul1_3bpw", "qwen4_moe_exl3_nax_down_p32_mul1_3bpw", "qwen4_moe_exl3_nax_down_p64_mul1_3bpw" },
            .{ "qwen4_moe_exl3_nax_down_m1_mcg_3bpw", "qwen4_moe_exl3_nax_down_m8_mcg_3bpw", "qwen4_moe_exl3_nax_down_m16_mcg_3bpw", "qwen4_moe_exl3_nax_down_p32_mcg_3bpw", "qwen4_moe_exl3_nax_down_p64_mcg_3bpw" },
        };
        const gf_names = [6][2][]const u8{
            .{ "qwen4_moe_exl3_nax_gu_p32_mcg_fused", "qwen4_moe_exl3_nax_gu_p64_mcg_fused" },
            .{ "qwen4_moe_exl3_nax_gu_p32_mul1_fused", "qwen4_moe_exl3_nax_gu_p64_mul1_fused" },
            .{ "qwen4_moe_exl3_nax_gu_p32_mul1_8bpw_fused", "qwen4_moe_exl3_nax_gu_p64_mul1_8bpw_fused" },
            .{ "qwen4_moe_exl3_nax_gu_p32_mul1_5bpw_fused", "qwen4_moe_exl3_nax_gu_p64_mul1_5bpw_fused" },
            .{ "qwen4_moe_exl3_nax_gu_p32_mul1_3bpw_fused", "qwen4_moe_exl3_nax_gu_p64_mul1_3bpw_fused" },
            .{ "qwen4_moe_exl3_nax_gu_p32_mcg_3bpw_fused", "qwen4_moe_exl3_nax_gu_p64_mcg_3bpw_fused" },
        };
        var out: NaxPipes = undefined;
        out.gu_fused = null;
        out.gu_mul1_sk4 = null;
        out.gu_p32_k64 = @splat(null);
        out.dn_p32_k64 = @splat(null);
        out.gu_p64_8sg = @splat(null);
        out.dn_p64_8sg = @splat(null);
        out.bucket = mtl.Pipeline.initOptional(device, lib, "qwen4_moe_exl3_bucket", false) catch return null;
        errdefer out.bucket.deinit();
        if (out.bucket.maxThreads() < 256) return null;
        var loaded: usize = 0;
        errdefer for (0..loaded) |i| if (i < 30) out.gu[i / 5][i % 5].deinit() else out.down[(i - 30) / 5][(i - 30) % 5].deinit();
        for (0..60) |i| {
            const name = if (i < 30) gu_names[i / 5][i % 5] else dn_names[(i - 30) / 5][(i - 30) % 5];
            const pipe = mtl.Pipeline.initOptional(device, lib, name, false) catch return null;
            if (i < 30) out.gu[i / 5][i % 5] = pipe else out.down[(i - 30) / 5][(i - 30) % 5] = pipe;
            loaded += 1;
            const need_256 = (i < 30 and (i % 5) < 3);
            if (pipe.maxThreads() < (if (need_256) @as(usize, 256) else 128)) return null;
        }
        // Optional fast 3/4bpw mcg/mul1 SK=4 decode & K=64 8-SG pipelined prefill kernels.
        {
            const sk4_names = [3][]const u8{
                "qwen4_moe_exl3_nax_gu_m1_mul1_sk4",
                "qwen4_moe_exl3_nax_gu_m8_mul1_sk4",
                "qwen4_moe_exl3_nax_gu_m16_mul1_sk4",
            };
            var sk4: [3]mtl.Pipeline = undefined;
            var lsk: usize = 0;
            for (sk4_names, 0..) |nm, idx| {
                sk4[idx] = mtl.Pipeline.initOptional(device, lib, nm, false) catch break;
                lsk += 1;
                if (sk4[idx].maxThreads() < 128) break;
            } else {
                out.gu_mul1_sk4 = sk4;
            }
            if (out.gu_mul1_sk4 == null) for (0..lsk) |idx| sk4[idx].deinit();
            inline for (.{
                .{ "qwen4_moe_exl3_nax_gu_p32_mcg_k64", "gu_p32_k64", 0 },
                .{ "qwen4_moe_exl3_nax_down_p32_mcg_k64", "dn_p32_k64", 0 },
                .{ "qwen4_moe_exl3_nax_gu_p64_mcg_8sg", "gu_p64_8sg", 0 },
                .{ "qwen4_moe_exl3_nax_down_p64_mcg_8sg", "dn_p64_8sg", 0 },
                .{ "qwen4_moe_exl3_nax_gu_p32_mul1_k64", "gu_p32_k64", 1 },
                .{ "qwen4_moe_exl3_nax_down_p32_mul1_k64", "dn_p32_k64", 1 },
                .{ "qwen4_moe_exl3_nax_gu_p64_mul1_8sg", "gu_p64_8sg", 1 },
                .{ "qwen4_moe_exl3_nax_down_p64_mul1_8sg", "dn_p64_8sg", 1 },
                .{ "qwen4_moe_exl3_nax_gu_p32_mul1_3bpw_k64", "gu_p32_k64", 4 },
                .{ "qwen4_moe_exl3_nax_down_p32_mul1_3bpw_k64", "dn_p32_k64", 4 },
                .{ "qwen4_moe_exl3_nax_gu_p64_mul1_3bpw_8sg", "gu_p64_8sg", 4 },
                .{ "qwen4_moe_exl3_nax_down_p64_mul1_3bpw_8sg", "dn_p64_8sg", 4 },
                .{ "qwen4_moe_exl3_nax_gu_p32_mcg_3bpw_k64", "gu_p32_k64", 5 },
                .{ "qwen4_moe_exl3_nax_down_p32_mcg_3bpw_k64", "dn_p32_k64", 5 },
                .{ "qwen4_moe_exl3_nax_gu_p64_mcg_3bpw_8sg", "gu_p64_8sg", 5 },
                .{ "qwen4_moe_exl3_nax_down_p64_mcg_3bpw_8sg", "dn_p64_8sg", 5 },
            }) |entry| {
                if (mtl.Pipeline.initOptional(device, lib, entry[0], false)) |p| {
                    if (p.maxThreads() >= 256) @field(out, entry[1])[entry[2]] = p else {
                        var tmp = p;
                        tmp.deinit();
                    }
                } else |_| {}
            }
        }
        var gf: [6][2]mtl.Pipeline = undefined;
        var lgf: usize = 0;
        for (0..12) |i| {
            gf[i / 2][i % 2] = mtl.Pipeline.initOptional(device, lib, gf_names[i / 2][i % 2], false) catch break;
            lgf += 1;
            if (gf[i / 2][i % 2].maxThreads() < 128) break;
        } else {
            out.gu_fused = gf;
            return out;
        }
        for (0..lgf) |i| gf[i / 2][i % 2].deinit();
        return out;
    }

    pub fn deinit(n: *NaxPipes) void {
        for (0..6) |c| {
            if (n.dn_p64_8sg[c]) |*p| p.deinit();
            if (n.gu_p64_8sg[c]) |*p| p.deinit();
            if (n.dn_p32_k64[c]) |*p| p.deinit();
            if (n.gu_p32_k64[c]) |*p| p.deinit();
        }
        if (n.gu_mul1_sk4) |*s| for (0..3) |i| s[i].deinit();
        if (n.gu_fused) |*f| for (0..6) |c| for (0..2) |m| f[c][m].deinit();
        for (0..6) |c| for (0..5) |m| {
            n.down[c][m].deinit();
            n.gu[c][m].deinit();
        };
        n.bucket.deinit();
    }
};

pub const Bf16NaxPipes = struct {
    gemm: mtl.Pipeline,
    gemm_sn: mtl.Pipeline,
    gemm_f32: mtl.Pipeline,
    gu_swiglu: mtl.Pipeline,
    bf16_ks4: ?mtl.Pipeline = null,
    bf16_ks4_f32: ?mtl.Pipeline = null,
    q8_ks4: ?mtl.Pipeline = null,
    q4_ks4: ?mtl.Pipeline = null,
    q4g64_ks4: ?mtl.Pipeline = null,
    q4g64_ks8: ?mtl.Pipeline = null,
    q4g64_gu_nax: ?mtl.Pipeline = null,
    q4g64_gu_nax_ks8: ?mtl.Pipeline = null,

    pub fn load(device: mtl.Device) ?Bf16NaxPipes {
        if (!device.tensorUnits()) return null;
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const lib = mtl.Library.fromSourceNoLog(device, sources.bf16_nax, mtl.CompileOptions.mlx()) catch return null;
        defer lib.deinit();
        const gemm = mtl.Pipeline.initOptional(device, lib, "tf_ling_bf16_nax_gemm", false) catch return null;
        errdefer gemm.deinit();
        const gemm_sn = mtl.Pipeline.initOptional(device, lib, "tf_ling_bf16_nax_gemm_sn", false) catch return null;
        errdefer gemm_sn.deinit();
        const gemm_f32 = mtl.Pipeline.initOptional(device, lib, "tf_ling_bf16_nax_gemm_f32", false) catch return null;
        errdefer gemm_f32.deinit();
        const gu_swiglu = mtl.Pipeline.initOptional(device, lib, "tf_ling_bf16_nax_gu_swiglu", false) catch return null;
        return .{
            .gemm = gemm,
            .gemm_sn = gemm_sn,
            .gemm_f32 = gemm_f32,
            .gu_swiglu = gu_swiglu,
            .bf16_ks4 = mtl.Pipeline.initOptional(device, lib, "tf_ling_bf16_nax_ks4", false) catch null,
            .bf16_ks4_f32 = mtl.Pipeline.initOptional(device, lib, "tf_ling_bf16_nax_ks4_f32", false) catch null,
            .q8_ks4 = mtl.Pipeline.initOptional(device, lib, "tf_ling_q8_nax_ks4", false) catch null,
            .q4_ks4 = mtl.Pipeline.initOptional(device, lib, "tf_ling_q4_nax_ks4", false) catch null,
            .q4g64_ks4 = mtl.Pipeline.initOptional(device, lib, "tf_ling_q4g64_nax_ks4", false) catch null,
            .q4g64_ks8 = mtl.Pipeline.initOptional(device, lib, "tf_ling_q4g64_nax_ks8", false) catch null,
            .q4g64_gu_nax = mtl.Pipeline.initOptional(device, lib, "tf_ling_q4g64_nax_ks4_gu_swiglu", false) catch null,
            .q4g64_gu_nax_ks8 = mtl.Pipeline.initOptional(device, lib, "tf_ling_q4g64_nax_ks8_gu_swiglu", false) catch null,
        };
    }

    pub fn deinit(b: *Bf16NaxPipes) void {
        if (b.q4g64_gu_nax_ks8) |*p| p.deinit();
        if (b.q4g64_gu_nax) |*p| p.deinit();
        if (b.q4g64_ks8) |*p| p.deinit();
        if (b.q4g64_ks4) |*p| p.deinit();
        if (b.q4_ks4) |*p| p.deinit();
        if (b.q8_ks4) |*p| p.deinit();
        if (b.bf16_ks4_f32) |*p| p.deinit();
        if (b.bf16_ks4) |*p| p.deinit();
        b.gu_swiglu.deinit();
        b.gemm_f32.deinit();
        b.gemm_sn.deinit();
        b.gemm.deinit();
    }
};
