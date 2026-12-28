//! Loader for the FITQ CUDA modules, function tables, occupancy grids, and opt-in shared memory.
const std = @import("std");
const abi = @import("abi.zig");
const Driver = @import("driver.zig").Driver;
const Module = @import("module.zig").Module;
const kernels = @import("kernels.zig");
const host = @import("fitq_plan.zig");
const fuse = @import("fitq_fuse.zig");
const p5 = @import("fitq_p5.zig");
const fitq = @import("fitq.zig");

const Kernels = fitq.Kernels;
const Code = host.Code;
const codes = std.enums.values(Code);
const fq10s = [_]Code{ .t3p5, .t4, .t5, .t6, .fq2, .fq2p5, .fq3, .fq6, .fq5p5 };

/// Loads the five embedded FITQ images (owned: call unload), resolves all kernels, and configures opt-in smem.
pub fn load(d: *const Driver) !Kernels {
    @setEvalBranchQuota(200_000);
    if (!kernels.available) return error.BuiltWithoutKernels;
    var k: Kernels = undefined;
    k.load_mod = try Module.load(d, kernels.fitq_load);
    errdefer k.load_mod.unload();
    k.rot_mod = try Module.load(d, kernels.fitq_rot);
    errdefer k.rot_mod.unload();
    k.dec_mod = try Module.load(d, kernels.fitq_dec);
    errdefer k.dec_mod.unload();
    k.pre_mod = try Module.load(d, kernels.fitq_pre);
    errdefer k.pre_mod.unload();
    var dev: abi.Device = 0;
    try d.check(d.api.cuCtxGetDevice(&dev), "cuCtxGetDevice");
    var sms: c_int = 0;
    try d.check(d.api.cuDeviceGetAttribute(&sms, .multiprocessor_count, dev), "cuDeviceGetAttribute");
    k.sms = @intCast(@max(sms, 1));
    var optin: c_int = 0;
    try d.check(d.api.cuDeviceGetAttribute(&optin, .max_shared_memory_per_block_optin, dev), "cuDeviceGetAttribute");
    k.smem_optin = @intCast(@max(optin, 0));
    k.fused = try fuse.Fused.load(d, k.smem_optin);
    errdefer k.fused.unload();
    k.repack_fn = try k.load_mod.function("tf_fitq_repack");
    k.repack_v2_fn = try k.load_mod.function("tf_fitq_repack_v2");
    k.repack_u8_fn = try k.load_mod.function("tf_fitq_repack_u8");
    k.srow_f32_to_f16_fn = try k.load_mod.function("tf_fitq_srow_f32_to_f16");
    k.rows_fn = try k.load_mod.function("tf_fitq_rows");
    k.f32_to_bf16_fn = try k.load_mod.function("tf_fitq_f32_to_bf16");
    inline for (codes, 0..) |c, ci| {
        k.qplane_fns[ci] = try k.load_mod.function("tf_fitq_qplane_" ++ @tagName(c));
        inline for (.{ 1, 2, 4, 8, 16 }, 0..) |ntx, t| {
            inline for (.{ "", "_sums" }, 0..) |suffix, v| {
                const f = try k.dec_mod.function(std.fmt.comptimePrint("tf_fitq_dec_{s}_{d}{s}", .{ @tagName(c), ntx, suffix }));
                if (fitq.decShared(ntx) > 48 * 1024) try f.allowDynamicShared(fitq.decShared(ntx));
                k.dec_fns[ci][t][v] = f;
                k.dec_grid[ci][t][v] = k.sms * @max(try f.occupancy(fitq.dec_threads, fitq.decShared(ntx)), 1);
                if (ntx <= 2) {
                    const nf = try k.dec_mod.function(std.fmt.comptimePrint("tf_fitq_dec_narrow_{s}_{d}{s}", .{ @tagName(c), ntx, suffix }));
                    if (fitq.narrowShared(ntx) > 48 * 1024) try nf.allowDynamicShared(fitq.narrowShared(ntx));
                    if (try nf.occupancy(32 * host.narrow_warps, fitq.narrowShared(ntx)) < 1) return error.FitqShape;
                    k.narrow_fns[ci][t][v] = nf;
                }
            }
        }
        inline for (.{ "", "_sums" }, 0..) |suffix, v| {
            const f = try k.dec_mod.function("tf_fitq_dec_" ++ @tagName(c) ++ "_8p" ++ suffix);
            if (host.onceReadShared(c) > 48 * 1024) try f.allowDynamicShared(host.onceReadShared(c));
            k.dec64_fns[ci][v] = f;
            k.dec64_grid[ci][v] = k.sms * @max(try f.occupancy(fitq.dec_threads, host.onceReadShared(c)), 1);
        }
        inline for (.{ "", "_sums" }, 0..) |suffix, v| {
            const f = try k.dec_mod.function("tf_fitq_dec_" ++ @tagName(c) ++ "_16k" ++ suffix);
            const sh = fitq.decShared(16);
            if (sh > 48 * 1024) try f.allowDynamicShared(sh);
            k.sk_fns[ci][v] = f;
            k.sk_grid[ci][v] = k.sms * @max(try f.occupancy(fitq.dec_threads, sh), 1);
        }
        {
            const sh = fitq.decShared(2);
            const f = try k.dec_mod.function("tf_fitq_dec_table_" ++ @tagName(c));
            if (sh > 48 * 1024) try f.allowDynamicShared(sh);
            k.table_fns[ci] = f;
            k.table_grid[ci] = k.sms * @max(try f.occupancy(fitq.dec_threads, sh), 1);
        }
        inline for (.{ "", "_sums" }, 0..) |suffix, v| {
            const f = try k.pre_mod.function(std.fmt.comptimePrint("tf_fitq_pre_{s}{s}", .{ @tagName(c), suffix }));
            if (k.promptFits()) try f.allowDynamicShared(fitq.prompt_shared);
            k.pre_fns[ci][v] = f;
            const f1 = try k.pre_mod.function(std.fmt.comptimePrint("tf_fitq_pre1_{s}{s}", .{ @tagName(c), suffix }));
            if (k.promptFits()) try f1.allowDynamicShared(host.prompt_once_shared);
            k.once_fns[ci][v] = f1;
            const f8 = try k.pre_mod.function(std.fmt.comptimePrint("tf_fitq_pre8_{s}{s}", .{ @tagName(c), suffix }));
            if (k.promptCompactFits()) try f8.allowDynamicShared(host.prompt_compact_shared);
            k.compact_fns[ci][v] = f8;
        }
        k.item_fns[ci] = try k.pre_mod.function("tf_fitq_pre2_" ++ @tagName(c));
        if (host.itemFits(k.smem_optin)) try k.item_fns[ci].allowDynamicShared(host.prompt_item_shared);
        k.quarter_fns[ci] = try k.pre_mod.function("tf_fitq_pre4_" ++ @tagName(c));
        try k.quarter_fns[ci].allowDynamicShared(host.prompt_quarter_shared);
    }
    k.pre_mix2_fn = try k.pre_mod.function("tf_fitq_pre2_mix");
    if (host.itemFits(k.smem_optin)) try k.pre_mix2_fn.allowDynamicShared(host.prompt_item_shared);
    inline for (.{ "", "_sums" }, 0..) |suffix, v| {
        const fp8 = try k.dec_mod.function("tf_fitq_dec_plain8_p3_2" ++ suffix);
        k.plain8_p3_fns[v] = fp8;
        k.plain8_p3_grid[v] = k.sms * @max(try fp8.occupancy(fitq.dec_threads, fitq.decShared(2)), 1);
        inline for (.{ "t3p5", "t4", "t5" }, 0..) |nm, pi| {
            const fp3 = try k.dec_mod.function("tf_fitq_dec_" ++ nm ++ "_p3_1" ++ suffix);
            k.dec_p3_fns[pi][v] = fp3;
            k.dec_p3_grid[pi][v] = k.sms * @max(try fp3.occupancy(fitq.dec_threads, fitq.decShared(1)), 1);
        }
    }
    inline for (fq10s, 0..) |c, fi| {
        inline for (.{ "", "_sums" }, 0..) |suffix, v| {
            const f = try k.dec_mod.function("tf_fitq_dec_" ++ @tagName(c) ++ "_4v" ++ suffix);
            k.dec4_fns[fi][v] = f;
            k.dec4_grid[fi][v] = k.sms * @max(try f.occupancy(fitq.dec_threads, fitq.decShared(1)), 1);
        }
        inline for (.{ 1, 2 }, 0..) |ntx, t| {
            inline for (.{ "", "_sums" }, 0..) |suffix, v| {
                const f = try k.dec_mod.function(std.fmt.comptimePrint("tf_fitq_dec_{s}_p_{d}{s}", .{ @tagName(c), ntx, suffix }));
                k.fq10p_fns[fi][t][v] = f;
                k.fq10p_grid[fi][t][v] = k.sms * @max(try f.occupancy(fitq.dec_threads, fitq.decShared(ntx)), 1);
            }
        }
    }
    inline for (.{ "t3p5", "t4" }, 0..) |nm, bi| {
        inline for (.{ "", "_sums" }, 0..) |suffix, v| {
            const f = try k.dec_mod.function("tf_fitq_dec_" ++ nm ++ "_8v" ++ suffix);
            k.dec8_fns[bi][v] = f;
            k.dec8_grid[bi][v] = k.sms * @max(try f.occupancy(fitq.dec_threads, fitq.decShared(1)), 1);
        }
    }
    inline for (fitq.wn_codes, 0..) |c, wi| {
        const f = try k.dec_mod.function("tf_fitq_dec_narrow_wn_" ++ @tagName(c) ++ "_1");
        k.wn_fns[wi] = f;
        k.wn_grid[wi] = k.sms * @max(try f.occupancy(fitq.dec_threads, fitq.wnShared(1)), 1);
    }
    k.rot_static_max = 0;
    inline for (0..fitq.rot_blocks) |b| {
        const bs = 1 << b;
        const es = if (bs == 8192) .{16} else if (bs == 4096) .{ 32, 128 } else if (bs == 2048) .{ 8, 16, 64, 128 } else .{ 8, 16, 128 };
        k.rot_fns[b] = .{ null, null, null, null };
        inline for (es) |e| {
            const f = try k.rot_mod.function(std.fmt.comptimePrint("tf_fitq_rot_{d}_{d}", .{ bs, e }));
            const static_smem: u32 = @intCast(@max(try f.attribute(.shared_size_bytes), 0));
            k.rot_static_max = @max(k.rot_static_max, static_smem);
            const most = @min(host.rotShared(host.rotWidest(e, bs), bs, e), k.smem_optin -| static_smem);
            if (most + static_smem > 48 * 1024) try f.allowDynamicShared(most);
            k.rot_fns[b][fitq.rotSlot(e)] = f;
        }
    }
    inline for (.{ 512, 2048 }, 0..) |bs, i| {
        k.rot_spread_fns[i] = try k.rot_mod.function(std.fmt.comptimePrint("tf_fitq_rot_spread_{d}_8", .{bs}));
    }
    k.rot_multi_256_fn = try k.rot_mod.function("tf_fitq_rot_multi_256_8");
    k.p5k = try p5.Kernels.load(d, k.dec_mod, k.pre_mod, k.rot_mod, k.sms, k.smem_optin);
    return k;
}
