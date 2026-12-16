//! sampling.cu's launches in their own optional fatbin (`dsv41_sampling`): nucleus statistics and packed rows.

const std = @import("std");
const cuda = @import("cuda");

const Blob = struct {
    pub const bytes align(16) = @embedFile("dsv41_fatbin_dsv41_sampling").*;
};
const image: []const u8 = &Blob.bytes;

/// The build embedded the kernel (-Dnvcc, or -Dfatbins with dsv41_sampling.fatbin).
pub const available = image.len > 0;

pub const Functions = struct {
    module: cuda.Module,
    stats_fn: cuda.Function,
    pack_fn: cuda.Function,
    /// the split statistics (every SM; null in a fatbin built before them: `stats` then runs one CTA a row)
    split: ?Split = null,
    /// why `split` is null: the symbol that did not resolve, and the driver's error
    split_missing: ?struct { symbol: [:0]const u8, err: anyerror } = null,
    /// GPU keyed Gumbel-Max and GPU nucleus choose (optional; null in older fatbins)
    gpu_pick: ?GpuPick = null,
    /// Native CUDA DSpark chain kernel (optional; null in older fatbins)
    draft_chain_fn: ?cuda.Function = null,
    /// Wide-search / narrow-sampling native CUDA DSpark chain kernel (0044)
    draft_chain_search_fn: ?cuda.Function = null,
    /// Graphed two-rank full-vocab keyed Markov-Gumbel chain kernels (0048/0049 FULL3/FULL5)
    full_chain: ?FullChain = null,
    /// Analytic short-prefix K=64 draft nucleus kernels inside graphed FULL passes (0055/0056)
    full_nuc: ?FullNuc = null,
    /// Fast batched parallel GPU nucleus kernels (single combined RoCE allGather, FP32 SFU expf sum)
    nuc_fast: ?NucFast = null,
    /// Tier-2 exact GPU nucleus certification (Global Top-3 Keyed Gumbel + exact FP64 prefix mass)
    nuc_top3: ?NucTop3 = null,
    /// Exact Maximal Coupling (Leviathan 2023) GPU verification kernels
    emc: ?EmcFns = null,

    pub const FullChain = struct {
        top2_chunk: cuda.Function,
        top2_fin: cuda.Function,
        top2_merge: cuda.Function,
        conf_finalize: cuda.Function,
    };

    pub const FullNuc = struct {
        nuc_chunk: cuda.Function,
        nuc_fin: cuda.Function,
        nuc_merge: cuda.Function,
    };

    pub const ds_nuc_k: usize = 64;
    pub const ds_nuc_record_bytes: usize = 560;
    pub const ds_nuc_record_f64: usize = 70;
    pub const ds_nuc_max_chunks: usize = 32;

    pub const FullSlotParam = extern struct {
        seed: u64 = 0,
        temp: f64 = 1.0,
        top_p: f64 = 1.0,
        sampled: i32 = 0,
        _pad: i32 = 0,
    };

    pub const EmcFns = struct {
        stats_max: cuda.Function,
        stats_sum: cuda.Function,
        stats_fin: cuda.Function,
        gumbel_chunk: cuda.Function,
        nucleus_choose_packed: cuda.Function,
    };

    pub const emc_draft_salt: u64 = 0xA5A5A5A55A5A5A5A;
    pub const emc_acc_salt: u64 = 0x517CC1B727220A95;
    pub const emc_res_salt: u64 = 0x94D049BB133111EB;

    pub const EmcProposal = extern struct {
        draft_tok: i32 = -1,
        keep: i32 = 0,
        q_chosen: f64 = 0.0,
        ids: [128]i32 = @splat(0),
        probs: [128]f64 = @splat(0.0),
    };

    var emc_cached: i8 = -1;
    pub fn emcEnabled() bool {
        if (emc_cached >= 0) return emc_cached == 1;
        const raw = std.c.getenv("TF_DSV41_EMC") orelse {
            emc_cached = 0;
            return false;
        };
        const s = std.mem.span(raw);
        if (s.len == 0) {
            emc_cached = 0;
            return false;
        }
        const on = std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true") or std.mem.eql(u8, s, "on");
        emc_cached = if (on) 1 else 0;
        return on;
    }

    pub const NucTop3 = struct {
        top3_chunk: cuda.Function,
        top3_fin: cuda.Function,
        top3_merge: cuda.Function,
        mass_chunk: cuda.Function,
        mass_fin: cuda.Function,
        certify: cuda.Function,
    };

    pub const NucFast = struct {
        top_part: cuda.Function,
        top_merge: cuda.Function,
        stats_sum: cuda.Function,
        stats_fin_pack: cuda.Function,
        choose_packed: cuda.Function,
        top_part_bf16: ?cuda.Function = null,
        top_merge_bf16: ?cuda.Function = null,
    };

    /// Shared packed-row stride in f32 words: compact BF16+u16 uses k+4 (272 B at k=64); legacy uses 2*k+4 (528 B at k=64).
    pub fn nucRowStride(k: usize, compact: bool) usize {
        return if (compact) k + 4 else 2 * k + 4;
    }

    pub const Split = struct { max: cuda.Function, sum: cuda.Function, fin: cuda.Function };
    pub const GpuPick = struct {
        max_fin: cuda.Function,
        max_merge: cuda.Function,
        gumbel_chunk: cuda.Function,
        gumbel_fin: cuda.Function,
        gumbel_merge: cuda.Function,
        nucleus_choose: cuda.Function,
    };

    pub const GumbelRowParam = extern struct {
        seed: u64,
        pos: u64,
        temp: f64,
        min_p: f64,
    };

    pub const NucleusRowParam = extern struct {
        seed: u64,
        pos: u64,
        temp: f64,
        top_p: f64,
        min_p: f64,
        count: i32,
        pad_: i32 = 0,
    };

    pub const DraftChainSlot = extern struct {
        seed: u64,
        pos0: u64,
        anchor: i32,
        top_k: i32,
        sampled: i32,
        _pad: i32 = 0,
        temp: f64,
        top_p: f64,
        min_p: f64,
    };

    comptime {
        std.debug.assert(@sizeOf(GumbelRowParam) == 32);
        std.debug.assert(@sizeOf(NucleusRowParam) == 48);
        std.debug.assert(@sizeOf(DraftChainSlot) == 56);
        std.debug.assert(@sizeOf(FullSlotParam) == 32);
        std.debug.assert(@sizeOf(EmcProposal) == 1552);
    }

    /// Columns a CTA of the split statistics covers (64,640 a rank: 32 chunks a row).
    pub const chunk: usize = 2048;

    pub fn load(d: *const cuda.Driver) !Functions {
        if (!available) return error.SamplingKernelNotBuilt;
        var m = try cuda.Module.load(d, image);
        errdefer m.unload();
        var f: Functions = .{
            .module = m,
            .stats_fn = try m.function("_ZN14dsv41_sampling12stats_kernelEPKfxidPd"),
            .pack_fn = try m.function("_ZN14dsv41_sampling11pack_kernelEPKfPKxiiPf"),
        };
        var fs: [3]cuda.Function = undefined;
        for (split_syms, &fs) |sym, *x| x.* = m.function(sym) catch |e| {
            f.split_missing = .{ .symbol = sym, .err = e };
            return f;
        };
        f.split = .{ .max = fs[0], .sum = fs[1], .fin = fs[2] };
        var gs: [6]cuda.Function = undefined;
        var gp_ok = true;
        for (gpu_pick_syms, &gs) |sym, *x| {
            x.* = m.function(sym) catch {
                gp_ok = false;
                break;
            };
        }
        if (gp_ok) f.gpu_pick = .{
            .max_fin = gs[0],
            .max_merge = gs[1],
            .gumbel_chunk = gs[2],
            .gumbel_fin = gs[3],
            .gumbel_merge = gs[4],
            .nucleus_choose = gs[5],
        };
        f.draft_chain_fn = m.function("dsv41_draft_chain") catch null;
        f.draft_chain_search_fn = m.function("dsv41_draft_chain_search") catch null;
        var fcs: [4]cuda.Function = undefined;
        var fc_ok = true;
        for (full_chain_syms, &fcs) |sym, *x| {
            x.* = m.function(sym) catch {
                fc_ok = false;
                break;
            };
        }
        if (fc_ok) f.full_chain = .{
            .top2_chunk = fcs[0],
            .top2_fin = fcs[1],
            .top2_merge = fcs[2],
            .conf_finalize = fcs[3],
        };
        var fns_nuc: [3]cuda.Function = undefined;
        var fn_ok = true;
        for (full_nuc_syms, &fns_nuc) |sym, *x| {
            x.* = m.function(sym) catch {
                fn_ok = false;
                break;
            };
        }
        if (fn_ok) f.full_nuc = .{
            .nuc_chunk = fns_nuc[0],
            .nuc_fin = fns_nuc[1],
            .nuc_merge = fns_nuc[2],
        };
        var nfs: [5]cuda.Function = undefined;
        var nf_ok = true;
        for (nuc_fast_syms, &nfs) |sym, *x| {
            x.* = m.function(sym) catch {
                nf_ok = false;
                break;
            };
        }
        if (nf_ok) f.nuc_fast = .{
            .top_part = nfs[0],
            .top_merge = nfs[1],
            .stats_sum = nfs[2],
            .stats_fin_pack = nfs[3],
            .choose_packed = nfs[4],
            .top_part_bf16 = m.function("dsv41_sampling_nuc_top_part_bf16") catch null,
            .top_merge_bf16 = m.function("dsv41_sampling_nuc_top_merge_bf16") catch null,
        };
        var t3s: [6]cuda.Function = undefined;
        var t3_ok = true;
        for (nuc_top3_syms, &t3s) |sym, *x| {
            x.* = m.function(sym) catch {
                t3_ok = false;
                break;
            };
        }
        if (t3_ok) f.nuc_top3 = .{
            .top3_chunk = t3s[0],
            .top3_fin = t3s[1],
            .top3_merge = t3s[2],
            .mass_chunk = t3s[3],
            .mass_fin = t3s[4],
            .certify = t3s[5],
        };
        var emcs: [5]cuda.Function = undefined;
        var emc_ok = true;
        for (emc_syms, &emcs) |sym, *x| {
            x.* = m.function(sym) catch {
                emc_ok = false;
                break;
            };
        }
        if (emc_ok) f.emc = .{
            .stats_max = emcs[0],
            .stats_sum = emcs[1],
            .stats_fin = emcs[2],
            .gumbel_chunk = emcs[3],
            .nucleus_choose_packed = emcs[4],
        };
        return f;
    }

    const full_chain_syms = [4][:0]const u8{
        "dsv41_ds_gumbel_top2_chunk",
        "dsv41_ds_gumbel_top2_fin",
        "dsv41_ds_gumbel_top2_merge",
        "dsv41_ds_conf_finalize",
    };

    const full_nuc_syms = [3][:0]const u8{
        "dsv41_ds_nuc64_chunk",
        "dsv41_ds_nuc64_fin",
        "dsv41_ds_nuc64_merge_v2",
    };

    const emc_syms = [5][:0]const u8{
        "dsv41_sampling_emc_stats_max",
        "dsv41_sampling_emc_stats_sum",
        "dsv41_sampling_emc_stats_fin",
        "dsv41_sampling_emc_gumbel_chunk",
        "dsv41_sampling_emc_nucleus_choose_packed",
    };

    const nuc_top3_syms = [6][:0]const u8{
        "dsv41_sampling_top3_chunk",
        "dsv41_sampling_top3_fin",
        "dsv41_sampling_top3_merge",
        "dsv41_sampling_top3_mass_chunk",
        "dsv41_sampling_top3_mass_fin",
        "dsv41_sampling_top3_certify",
    };

    const nuc_fast_syms = [5][:0]const u8{
        "dsv41_sampling_nuc_top_part",
        "dsv41_sampling_nuc_top_merge",
        "dsv41_sampling_stats_sum_fast",
        "dsv41_sampling_stats_fin_pack",
        "dsv41_sampling_nucleus_choose_packed",
    };

    const split_syms = [3][:0]const u8{ "dsv41_sampling_stats_max", "dsv41_sampling_stats_sum", "dsv41_sampling_stats_fin" };
    const gpu_pick_syms = [6][:0]const u8{
        "dsv41_sampling_max_fin",
        "dsv41_sampling_max_merge",
        "dsv41_sampling_gumbel_chunk",
        "dsv41_sampling_gumbel_fin",
        "dsv41_sampling_gumbel_merge",
        "dsv41_sampling_nucleus_choose",
    };

    pub fn gumbelPartBytes(rows: usize, C: usize) usize {
        const chunks = std.math.divCeil(usize, C, chunk) catch unreachable;
        return 16 * rows * chunks;
    }

    pub fn maxLocal(f: *const Functions, s: cuda.Stream, lg: u64, ld: usize, rows: usize, C: usize, pmax: u64, out: u64) !void {
        const sp = f.split orelse return error.NoSplit;
        const gp = f.gpu_pick orelse return error.NoGpuPick;
        const chunks = std.math.divCeil(usize, C, chunk) catch unreachable;
        {
            var args: cuda.Args = .{};
            args.add(lg);
            args.add(@as(i64, @intCast(ld)));
            args.add(@as(c_int, @intCast(C)));
            args.add(@as(c_int, @intCast(chunk)));
            args.add(pmax);
            try cuda.launch.launch(sp.max, .{ .grid = .{ .x = @intCast(chunks), .y = @intCast(rows), .z = 1 }, .block = .{ .x = 256, .y = 1, .z = 1 } }, s, &args);
        }
        var args: cuda.Args = .{};
        args.add(pmax);
        args.add(@as(c_int, @intCast(chunks)));
        args.add(out);
        try cuda.launch.launch(gp.max_fin, .{ .grid = .{ .x = @intCast(rows), .y = 1, .z = 1 }, .block = .{ .x = 32, .y = 1, .z = 1 } }, s, &args);
    }

    pub fn maxMerge(f: *const Functions, s: cuda.Stream, gmax: u64, W: usize, rows: usize, out: u64) !void {
        const gp = f.gpu_pick orelse return error.NoGpuPick;
        var args: cuda.Args = .{};
        args.add(gmax);
        args.add(@as(c_int, @intCast(W)));
        args.add(@as(c_int, @intCast(rows)));
        args.add(out);
        try cuda.launch.launch(gp.max_merge, .{ .grid = .{ .x = @intCast(rows), .y = 1, .z = 1 }, .block = .{ .x = 32, .y = 1, .z = 1 } }, s, &args);
    }

    pub fn gumbelLocal(f: *const Functions, s: cuda.Stream, lg: u64, ld: usize, rows: usize, C: usize, id0: u32, params: u64, global_max: u64, part: u64, out: u64) !void {
        const gp = f.gpu_pick orelse return error.NoGpuPick;
        if (rows < 1 or C < 1) return error.Shape;
        const chunks = std.math.divCeil(usize, C, chunk) catch unreachable;
        {
            var args: cuda.Args = .{};
            args.add(lg);
            args.add(@as(i64, @intCast(ld)));
            args.add(@as(c_int, @intCast(C)));
            args.add(@as(c_int, @intCast(chunk)));
            args.add(@as(c_int, @intCast(id0)));
            args.add(params);
            args.add(global_max);
            args.add(part);
            try cuda.launch.launch(gp.gumbel_chunk, .{ .grid = .{ .x = @intCast(chunks), .y = @intCast(rows), .z = 1 }, .block = .{ .x = 256, .y = 1, .z = 1 } }, s, &args);
        }
        var args: cuda.Args = .{};
        args.add(part);
        args.add(@as(c_int, @intCast(chunks)));
        args.add(out);
        try cuda.launch.launch(gp.gumbel_fin, .{ .grid = .{ .x = @intCast(rows), .y = 1, .z = 1 }, .block = .{ .x = 32, .y = 1, .z = 1 } }, s, &args);
    }

    pub fn gumbelMerge(f: *const Functions, s: cuda.Stream, gathered: u64, W: usize, rows: usize, out: u64) !void {
        const gp = f.gpu_pick orelse return error.NoGpuPick;
        var args: cuda.Args = .{};
        args.add(gathered);
        args.add(@as(c_int, @intCast(W)));
        args.add(@as(c_int, @intCast(rows)));
        args.add(out);
        try cuda.launch.launch(gp.gumbel_merge, .{ .grid = .{ .x = @intCast(rows), .y = 1, .z = 1 }, .block = .{ .x = 32, .y = 1, .z = 1 } }, s, &args);
    }

    pub fn nucleusChoose(f: *const Functions, s: cuda.Stream, gathered: u64, stats_dev: u64, W: usize, n: usize, k: usize, params: u64, out_dev: u64, out_status: u64) !void {
        const gp = f.gpu_pick orelse return error.NoGpuPick;
        var args: cuda.Args = .{};
        args.add(gathered);
        args.add(stats_dev);
        args.add(@as(c_int, @intCast(W)));
        args.add(@as(c_int, @intCast(n)));
        args.add(@as(c_int, @intCast(k)));
        args.add(params);
        args.add(out_dev);
        args.add(out_status);
        try cuda.launch.launch(gp.nucleus_choose, .{ .grid = .{ .x = @intCast(n), .y = 1, .z = 1 }, .block = .{ .x = 256, .y = 1, .z = 1 } }, s, &args);
    }

    /// Fast batched parallel top-k + FP32-SFU stats packed into `out` [n, nucRowStride(k, compact)] for 1 single RoCE allGather.
    pub fn nucleusLocalPacked(f: *const Functions, s: cuda.Stream, lg: u64, ld: usize, n: usize, C: usize, k: usize, id0: u32, params: u64, part_keys: u64, psum: u64, out: u64, compact: bool) !void {
        const nf = f.nuc_fast orelse return error.NoNucFast;
        if (n < 1 or C < 1 or k < 1 or k > 128) return error.Shape;
        const parts: usize = 8;
        const row_stride: usize = nucRowStride(k, compact);
        const chunks = std.math.divCeil(usize, C, chunk) catch unreachable;
        if (compact) {
            const tp_bf16 = nf.top_part_bf16 orelse return error.NoNucFast;
            const tm_bf16 = nf.top_merge_bf16 orelse return error.NoNucFast;
            {
                var args: cuda.Args = .{};
                args.add(lg);
                args.add(@as(i64, @intCast(ld)));
                args.add(@as(c_int, @intCast(C)));
                args.add(@as(c_int, @intCast(k)));
                args.add(@as(c_int, @intCast(parts)));
                args.add(part_keys);
                try cuda.launch.launch(tp_bf16, .{ .grid = .{ .x = @intCast(parts), .y = @intCast(n), .z = 1 }, .block = .{ .x = 256, .y = 1, .z = 1 } }, s, &args);
            }
            {
                var args: cuda.Args = .{};
                args.add(lg);
                args.add(@as(i64, @intCast(ld)));
                args.add(@as(c_int, @intCast(C)));
                args.add(@as(c_int, @intCast(k)));
                args.add(@as(c_int, @intCast(parts)));
                args.add(part_keys);
                args.add(out);
                args.add(@as(c_int, @intCast(row_stride)));
                try cuda.launch.launch(tm_bf16, .{ .grid = .{ .x = @intCast(n), .y = 1, .z = 1 }, .block = .{ .x = 512, .y = 1, .z = 1 } }, s, &args);
            }
        } else {
            {
                var args: cuda.Args = .{};
                args.add(lg);
                args.add(@as(i64, @intCast(ld)));
                args.add(@as(c_int, @intCast(C)));
                args.add(@as(c_int, @intCast(k)));
                args.add(@as(c_int, @intCast(parts)));
                args.add(part_keys);
                try cuda.launch.launch(nf.top_part, .{ .grid = .{ .x = @intCast(parts), .y = @intCast(n), .z = 1 }, .block = .{ .x = 256, .y = 1, .z = 1 } }, s, &args);
            }
            {
                var args: cuda.Args = .{};
                args.add(lg);
                args.add(@as(i64, @intCast(ld)));
                args.add(@as(c_int, @intCast(C)));
                args.add(@as(c_int, @intCast(k)));
                args.add(@as(c_int, @intCast(id0)));
                args.add(@as(c_int, @intCast(parts)));
                args.add(part_keys);
                args.add(out);
                args.add(@as(c_int, @intCast(row_stride)));
                try cuda.launch.launch(nf.top_merge, .{ .grid = .{ .x = @intCast(n), .y = 1, .z = 1 }, .block = .{ .x = 512, .y = 1, .z = 1 } }, s, &args);
            }
        }
        {
            var args: cuda.Args = .{};
            args.add(lg);
            args.add(@as(i64, @intCast(ld)));
            args.add(@as(c_int, @intCast(C)));
            args.add(@as(c_int, @intCast(chunk)));
            args.add(out);
            args.add(@as(c_int, @intCast(row_stride)));
            args.add(params);
            args.add(psum);
            args.add(@as(c_int, @intFromBool(compact)));
            try cuda.launch.launch(nf.stats_sum, .{ .grid = .{ .x = @intCast(chunks), .y = @intCast(n), .z = 1 }, .block = .{ .x = 256, .y = 1, .z = 1 } }, s, &args);
        }
        var args: cuda.Args = .{};
        args.add(psum);
        args.add(@as(c_int, @intCast(chunks)));
        args.add(out);
        args.add(@as(c_int, @intCast(k)));
        args.add(@as(c_int, @intCast(row_stride)));
        args.add(@as(c_int, @intFromBool(compact)));
        try cuda.launch.launch(nf.stats_fin_pack, .{ .grid = .{ .x = @intCast(n), .y = 1, .z = 1 }, .block = .{ .x = 32, .y = 1, .z = 1 } }, s, &args);
    }

    pub fn nucleusChoosePacked(f: *const Functions, s: cuda.Stream, gathered: u64, W: usize, n: usize, k: usize, params: u64, out_dev: u64, out_status: u64, compact: bool, lo1: u32) !void {
        const nf = f.nuc_fast orelse return error.NoNucFast;
        const row_stride: usize = nucRowStride(k, compact);
        var args: cuda.Args = .{};
        args.add(gathered);
        args.add(@as(c_int, @intCast(W)));
        args.add(@as(c_int, @intCast(n)));
        args.add(@as(c_int, @intCast(k)));
        args.add(@as(c_int, @intCast(row_stride)));
        args.add(params);
        args.add(out_dev);
        args.add(out_status);
        args.add(@as(c_int, @intFromBool(compact)));
        args.add(@as(c_int, @intCast(lo1)));
        try cuda.launch.launch(nf.choose_packed, .{ .grid = .{ .x = @intCast(n), .y = 1, .z = 1 }, .block = .{ .x = 256, .y = 1, .z = 1 } }, s, &args);
    }

    pub fn top3Local(f: *const Functions, s: cuda.Stream, lg: u64, ld: usize, C: usize, id0: u32, params: u64, gathered: u64, W: usize, n: usize, k: usize, row_idx: u64, n_fail: usize, part3: u64, out3: u64, compact: bool) !void {
        const t3 = f.nuc_top3 orelse return error.NoNucTop3;
        const chunks = std.math.divCeil(usize, C, chunk) catch unreachable;
        const row_stride: usize = nucRowStride(k, compact);
        {
            var args: cuda.Args = .{};
            args.add(lg);
            args.add(@as(i64, @intCast(ld)));
            args.add(@as(c_int, @intCast(C)));
            args.add(@as(c_int, @intCast(chunk)));
            args.add(@as(c_int, @intCast(id0)));
            args.add(params);
            args.add(gathered);
            args.add(@as(c_int, @intCast(W)));
            args.add(@as(c_int, @intCast(n)));
            args.add(@as(c_int, @intCast(k)));
            args.add(@as(c_int, @intCast(row_stride)));
            args.add(row_idx);
            args.add(@as(c_int, @intCast(n_fail)));
            args.add(part3);
            args.add(@as(c_int, @intFromBool(compact)));
            try cuda.launch.launch(t3.top3_chunk, .{ .grid = .{ .x = @intCast(chunks), .y = @intCast(n_fail), .z = 1 }, .block = .{ .x = 256, .y = 1, .z = 1 } }, s, &args);
        }
        var args: cuda.Args = .{};
        args.add(part3);
        args.add(@as(c_int, @intCast(chunks)));
        args.add(@as(c_int, @intCast(n_fail)));
        args.add(out3);
        try cuda.launch.launch(t3.top3_fin, .{ .grid = .{ .x = @intCast(n_fail), .y = 1, .z = 1 }, .block = .{ .x = 32, .y = 1, .z = 1 } }, s, &args);
    }

    pub fn top3Merge(f: *const Functions, s: cuda.Stream, gathered3: u64, W: usize, n_fail: usize, global_top3: u64) !void {
        const t3 = f.nuc_top3 orelse return error.NoNucTop3;
        var args: cuda.Args = .{};
        args.add(gathered3);
        args.add(@as(c_int, @intCast(W)));
        args.add(@as(c_int, @intCast(n_fail)));
        args.add(global_top3);
        try cuda.launch.launch(t3.top3_merge, .{ .grid = .{ .x = @intCast(n_fail), .y = 1, .z = 1 }, .block = .{ .x = 32, .y = 1, .z = 1 } }, s, &args);
    }

    pub fn top3MassLocal(f: *const Functions, s: cuda.Stream, lg: u64, ld: usize, C: usize, id0: u32, params: u64, gathered: u64, W: usize, n: usize, k: usize, row_idx: u64, n_fail: usize, global_top3: u64, part4: u64, local4: u64, compact: bool) !void {
        const t3 = f.nuc_top3 orelse return error.NoNucTop3;
        const chunks = std.math.divCeil(usize, C, chunk) catch unreachable;
        const row_stride: usize = nucRowStride(k, compact);
        {
            var args: cuda.Args = .{};
            args.add(lg);
            args.add(@as(i64, @intCast(ld)));
            args.add(@as(c_int, @intCast(C)));
            args.add(@as(c_int, @intCast(chunk)));
            args.add(@as(c_int, @intCast(id0)));
            args.add(params);
            args.add(gathered);
            args.add(@as(c_int, @intCast(W)));
            args.add(@as(c_int, @intCast(n)));
            args.add(@as(c_int, @intCast(k)));
            args.add(@as(c_int, @intCast(row_stride)));
            args.add(row_idx);
            args.add(@as(c_int, @intCast(n_fail)));
            args.add(global_top3);
            args.add(part4);
            args.add(@as(c_int, @intFromBool(compact)));
            try cuda.launch.launch(t3.mass_chunk, .{ .grid = .{ .x = @intCast(chunks), .y = @intCast(n_fail), .z = 1 }, .block = .{ .x = 256, .y = 1, .z = 1 } }, s, &args);
        }
        var args: cuda.Args = .{};
        args.add(part4);
        args.add(@as(c_int, @intCast(chunks)));
        args.add(@as(c_int, @intCast(n_fail)));
        args.add(local4);
        try cuda.launch.launch(t3.mass_fin, .{ .grid = .{ .x = @intCast(n_fail), .y = 1, .z = 1 }, .block = .{ .x = 32, .y = 1, .z = 1 } }, s, &args);
    }

    pub fn top3Certify(f: *const Functions, s: cuda.Stream, gathered4: u64, global_top3: u64, W: usize, n_fail: usize, row_idx: u64, params: u64, out_dev: u64, out_status: u64) !void {
        const t3 = f.nuc_top3 orelse return error.NoNucTop3;
        var args: cuda.Args = .{};
        args.add(gathered4);
        args.add(global_top3);
        args.add(@as(c_int, @intCast(W)));
        args.add(@as(c_int, @intCast(n_fail)));
        args.add(row_idx);
        args.add(params);
        args.add(out_dev);
        args.add(out_status);
        try cuda.launch.launch(t3.certify, .{ .grid = .{ .x = @intCast(n_fail), .y = 1, .z = 1 }, .block = .{ .x = 32, .y = 1, .z = 1 } }, s, &args);
    }

    pub fn emcStatsLocal(f: *const Functions, s: cuda.Stream, lg: u64, ld: usize, rows: usize, C: usize, id0: u32, params: u64, emc_dev: u64, pmax: u64, psum: u64, local3: u64) !void {
        const ef = f.emc orelse return error.NoEmc;
        const chunks = std.math.divCeil(usize, C, chunk) catch unreachable;
        {
            var args: cuda.Args = .{};
            args.add(lg);
            args.add(@as(i64, @intCast(ld)));
            args.add(@as(c_int, @intCast(C)));
            args.add(@as(c_int, @intCast(chunk)));
            args.add(pmax);
            try cuda.launch.launch(ef.stats_max, .{ .grid = .{ .x = @intCast(chunks), .y = @intCast(rows), .z = 1 }, .block = .{ .x = 256, .y = 1, .z = 1 } }, s, &args);
        }
        {
            var args: cuda.Args = .{};
            args.add(lg);
            args.add(@as(i64, @intCast(ld)));
            args.add(@as(c_int, @intCast(C)));
            args.add(@as(c_int, @intCast(chunk)));
            args.add(params);
            args.add(pmax);
            args.add(psum);
            try cuda.launch.launch(ef.stats_sum, .{ .grid = .{ .x = @intCast(chunks), .y = @intCast(rows), .z = 1 }, .block = .{ .x = 256, .y = 1, .z = 1 } }, s, &args);
        }
        var args: cuda.Args = .{};
        args.add(lg);
        args.add(@as(i64, @intCast(ld)));
        args.add(@as(c_int, @intCast(C)));
        args.add(@as(c_int, @intCast(id0)));
        args.add(pmax);
        args.add(psum);
        args.add(@as(c_int, @intCast(chunks)));
        args.add(emc_dev);
        args.add(local3);
        try cuda.launch.launch(ef.stats_fin, .{ .grid = .{ .x = @intCast(rows), .y = 1, .z = 1 }, .block = .{ .x = 32, .y = 1, .z = 1 } }, s, &args);
    }

    pub fn emcGumbelLocal(f: *const Functions, s: cuda.Stream, lg: u64, ld: usize, rows: usize, C: usize, id0: u32, params: u64, gathered3: u64, W: usize, emc_dev: u64, part: u64, out: u64) !void {
        const ef = f.emc orelse return error.NoEmc;
        const gp = f.gpu_pick orelse return error.NoGpuPick;
        const chunks = std.math.divCeil(usize, C, chunk) catch unreachable;
        {
            var args: cuda.Args = .{};
            args.add(lg);
            args.add(@as(i64, @intCast(ld)));
            args.add(@as(c_int, @intCast(C)));
            args.add(@as(c_int, @intCast(chunk)));
            args.add(@as(c_int, @intCast(id0)));
            args.add(params);
            args.add(gathered3);
            args.add(@as(c_int, @intCast(W)));
            args.add(@as(c_int, @intCast(rows)));
            args.add(emc_dev);
            args.add(part);
            try cuda.launch.launch(ef.gumbel_chunk, .{ .grid = .{ .x = @intCast(chunks), .y = @intCast(rows), .z = 1 }, .block = .{ .x = 256, .y = 1, .z = 1 } }, s, &args);
        }
        var args: cuda.Args = .{};
        args.add(part);
        args.add(@as(c_int, @intCast(chunks)));
        args.add(out);
        try cuda.launch.launch(gp.gumbel_fin, .{ .grid = .{ .x = @intCast(rows), .y = 1, .z = 1 }, .block = .{ .x = 32, .y = 1, .z = 1 } }, s, &args);
    }

    pub fn emcNucleusChoosePacked(f: *const Functions, s: cuda.Stream, gathered: u64, W: usize, n: usize, k: usize, params: u64, emc_dev: u64, out_dev: u64, out_status: u64, compact: bool, lo1: u32) !void {
        const ef = f.emc orelse return error.NoEmc;
        const row_stride: usize = nucRowStride(k, compact);
        var args: cuda.Args = .{};
        args.add(gathered);
        args.add(@as(c_int, @intCast(W)));
        args.add(@as(c_int, @intCast(n)));
        args.add(@as(c_int, @intCast(k)));
        args.add(@as(c_int, @intCast(row_stride)));
        args.add(params);
        args.add(emc_dev);
        args.add(out_dev);
        args.add(out_status);
        args.add(@as(c_int, @intFromBool(compact)));
        args.add(@as(c_int, @intCast(lo1)));
        try cuda.launch.launch(ef.nucleus_choose_packed, .{ .grid = .{ .x = @intCast(n), .y = 1, .z = 1 }, .block = .{ .x = 256, .y = 1, .z = 1 } }, s, &args);
    }

    pub fn draftChain(f: *const Functions, s: cuda.Stream, gathered: u64, W: usize, k: usize, n: usize, group: usize, S: usize, w1: u64, w2: u64, hid: u64, cw: u64, D: usize, R: usize, has_conf: bool, slots_dev: u64, out_draft: u64, out_conf: u64, out_margin: u64, alpha: f32, beta: f32, out_emc: u64) !void {
        const dc = f.draft_chain_fn orelse return error.NoDraftChain;
        var args: cuda.Args = .{};
        args.add(gathered);
        args.add(@as(c_int, @intCast(W)));
        args.add(@as(c_int, @intCast(k)));
        args.add(@as(c_int, @intCast(n)));
        args.add(@as(c_int, @intCast(group)));
        args.add(@as(c_int, @intCast(S)));
        args.add(w1);
        args.add(w2);
        args.add(hid);
        args.add(cw);
        args.add(@as(c_int, @intCast(D)));
        args.add(@as(c_int, @intCast(R)));
        args.add(@as(c_int, @intFromBool(has_conf)));
        args.add(slots_dev);
        args.add(out_draft);
        args.add(out_conf);
        args.add(out_margin);
        args.add(alpha);
        args.add(beta);
        args.add(out_emc);
        try cuda.launch.launch(dc, .{ .grid = .{ .x = @intCast(S), .y = 1, .z = 1 }, .block = .{ .x = 128, .y = 1, .z = 1 } }, s, &args);
    }

    pub fn draftChainSearch(f: *const Functions, s: cuda.Stream, gathered: u64, tail_gathered: u64, W: usize, k: usize, k_tail: usize, n: usize, group: usize, S: usize, w1: u64, w2: u64, hid: u64, cw: u64, D: usize, R: usize, has_conf: bool, slots_dev: u64, out_draft: u64, out_conf: u64, out_margin: u64, alpha: f32, beta: f32) !void {
        const dc = f.draft_chain_search_fn orelse return error.NoDraftChain;
        var args: cuda.Args = .{};
        args.add(gathered);
        args.add(tail_gathered);
        args.add(@as(c_int, @intCast(W)));
        args.add(@as(c_int, @intCast(k)));
        args.add(@as(c_int, @intCast(k_tail)));
        args.add(@as(c_int, @intCast(n)));
        args.add(@as(c_int, @intCast(group)));
        args.add(@as(c_int, @intCast(S)));
        args.add(w1);
        args.add(w2);
        args.add(hid);
        args.add(cw);
        args.add(@as(c_int, @intCast(D)));
        args.add(@as(c_int, @intCast(R)));
        args.add(@as(c_int, @intFromBool(has_conf)));
        args.add(slots_dev);
        args.add(out_draft);
        args.add(out_conf);
        args.add(out_margin);
        args.add(alpha);
        args.add(beta);
        try cuda.launch.launch(dc, .{ .grid = .{ .x = @intCast(S), .y = 1, .z = 1 }, .block = .{ .x = 256, .y = 1, .z = 1 } }, s, &args);
    }

    pub fn dsGumbelTop2Local(f: *const Functions, s: cuda.Stream, scores: u64, V: usize, chunk_sz: usize, id0: u32, S: usize, width: usize, step_i: usize, row_pos: u64, sparams: u64, part: u64, out: u64) !void {
        const fc = f.full_chain orelse return error.NoFullChain;
        const chunks = std.math.divCeil(usize, V, chunk_sz) catch unreachable;
        {
            var args: cuda.Args = .{};
            args.add(scores);
            args.add(@as(c_int, @intCast(V)));
            args.add(@as(c_int, @intCast(chunk_sz)));
            args.add(@as(c_int, @intCast(id0)));
            args.add(@as(c_int, @intCast(width)));
            args.add(@as(c_int, @intCast(step_i)));
            args.add(row_pos);
            args.add(sparams);
            args.add(part);
            try cuda.launch.launch(fc.top2_chunk, .{ .grid = .{ .x = @intCast(chunks), .y = @intCast(S), .z = 1 }, .block = .{ .x = 256, .y = 1, .z = 1 } }, s, &args);
        }
        var args: cuda.Args = .{};
        args.add(part);
        args.add(@as(c_int, @intCast(chunks)));
        args.add(@as(c_int, @intCast(S)));
        args.add(out);
        try cuda.launch.launch(fc.top2_fin, .{ .grid = .{ .x = @intCast(S), .y = 1, .z = 1 }, .block = .{ .x = 32, .y = 1, .z = 1 } }, s, &args);
    }

    pub fn dsGumbelTop2Merge(f: *const Functions, s: cuda.Stream, gathered: u64, W: usize, S: usize, width: usize, step_i: usize, sparams: u64, out_tok: u64, out_margin: u64) !void {
        const fc = f.full_chain orelse return error.NoFullChain;
        var args: cuda.Args = .{};
        args.add(gathered);
        args.add(@as(c_int, @intCast(W)));
        args.add(@as(c_int, @intCast(S)));
        args.add(@as(c_int, @intCast(width)));
        args.add(@as(c_int, @intCast(step_i)));
        args.add(sparams);
        args.add(out_tok);
        args.add(out_margin);
        try cuda.launch.launch(fc.top2_merge, .{ .grid = .{ .x = 1, .y = 1, .z = 1 }, .block = .{ .x = 32, .y = 1, .z = 1 } }, s, &args);
    }

    pub fn dsNuc64Local(f: *const Functions, s: cuda.Stream, scores: u64, V: usize, chunk_sz: usize, id0: u32, S: usize, width: usize, step_i: usize, row_pos: u64, sparams: u64, part: u64, out: u64) !void {
        const fn_nuc = f.full_nuc orelse return error.NoFullNuc;
        const chunks = std.math.divCeil(usize, V, chunk_sz) catch unreachable;
        if (chunks == 0 or chunks > ds_nuc_max_chunks) return error.Shape;
        {
            var args: cuda.Args = .{};
            args.add(scores);
            args.add(@as(c_int, @intCast(V)));
            args.add(@as(c_int, @intCast(chunk_sz)));
            args.add(@as(c_int, @intCast(id0)));
            args.add(@as(c_int, @intCast(width)));
            args.add(@as(c_int, @intCast(step_i)));
            args.add(row_pos);
            args.add(sparams);
            args.add(part);
            try cuda.launch.launch(fn_nuc.nuc_chunk, .{ .grid = .{ .x = @intCast(chunks), .y = @intCast(S), .z = 1 }, .block = .{ .x = 256, .y = 1, .z = 1 } }, s, &args);
        }
        var args: cuda.Args = .{};
        args.add(part);
        args.add(@as(c_int, @intCast(chunks)));
        args.add(@as(c_int, @intCast(S)));
        args.add(sparams);
        args.add(out);
        try cuda.launch.launch(fn_nuc.nuc_fin, .{ .grid = .{ .x = @intCast(S), .y = 1, .z = 1 }, .block = .{ .x = 512, .y = 1, .z = 1 } }, s, &args);
    }

    pub fn dsNuc64Merge(f: *const Functions, s: cuda.Stream, gathered: u64, W: usize, S: usize, width: usize, step_i: usize, row_pos: u64, sparams: u64, gamma: f64, out_tok: u64, out_margin: u64) !void {
        const fn_nuc = f.full_nuc orelse return error.NoFullNuc;
        var args: cuda.Args = .{};
        args.add(gathered);
        args.add(@as(c_int, @intCast(W)));
        args.add(@as(c_int, @intCast(S)));
        args.add(@as(c_int, @intCast(width)));
        args.add(@as(c_int, @intCast(step_i)));
        args.add(row_pos);
        args.add(sparams);
        args.add(gamma);
        args.add(out_tok);
        args.add(out_margin);
        try cuda.launch.launch(fn_nuc.nuc_merge, .{ .grid = .{ .x = @intCast(S), .y = 1, .z = 1 }, .block = .{ .x = 128, .y = 1, .z = 1 } }, s, &args);
    }

    pub fn dsConfFinalize(f: *const Functions, s: cuda.Stream, hid: u64, cw: u64, w1: u64, row_ids: u64, out_tok: u64, D: usize, R_mk: usize, S: usize, width: usize, logit_width: usize, emit_j: usize, vocab: usize, out_conf: u64) !void {
        const fc = f.full_chain orelse return error.NoFullChain;
        const ej: usize = if (emit_j > 0 and emit_j <= width) emit_j else width;
        var args: cuda.Args = .{};
        args.add(hid);
        args.add(cw);
        args.add(w1);
        args.add(row_ids);
        args.add(out_tok);
        args.add(@as(c_int, @intCast(D)));
        args.add(@as(c_int, @intCast(R_mk)));
        args.add(@as(c_int, @intCast(S)));
        args.add(@as(c_int, @intCast(width)));
        args.add(@as(c_int, @intCast(logit_width)));
        args.add(@as(c_int, @intCast(ej)));
        args.add(@as(c_int, @intCast(vocab)));
        args.add(out_conf);
        try cuda.launch.launch(fc.conf_finalize, .{ .grid = .{ .x = @intCast(S * ej), .y = 1, .z = 1 }, .block = .{ .x = 256, .y = 1, .z = 1 } }, s, &args);
    }

    /// Bytes of device scratch `statsSplit` needs for `rows` rows of C columns.
    pub fn splitScratch(rows: usize, C: usize) usize {
        const chunks = std.math.divCeil(usize, C, chunk) catch unreachable;
        return std.mem.alignForward(usize, 4 * rows * chunks, 8) + 8 * rows * chunks;
    }

    /// `stats` over every SM (sum in chunk order); `work` holds `splitScratch(rows, C)` bytes; error.NoSplit without.
    pub fn statsSplit(f: *const Functions, s: cuda.Stream, lg: u64, ld: usize, rows: usize, C: usize, t: f64, work: u64, out: u64) !void {
        const sp = f.split orelse return error.NoSplit;
        if (rows < 1 or C < 1 or !(t > 0)) return error.Shape;
        const chunks = std.math.divCeil(usize, C, chunk) catch unreachable;
        const pmax = work;
        const psum = work + std.mem.alignForward(usize, 4 * rows * chunks, 8);
        const grid: cuda.launch.Dim3 = .{ .x = @intCast(chunks), .y = @intCast(rows), .z = 1 };
        const block: cuda.launch.Dim3 = .{ .x = 256, .y = 1, .z = 1 };
        {
            var args: cuda.Args = .{};
            args.add(lg);
            args.add(@as(i64, @intCast(ld)));
            args.add(@as(c_int, @intCast(C)));
            args.add(@as(c_int, @intCast(chunk)));
            args.add(pmax);
            try cuda.launch.launch(sp.max, .{ .grid = grid, .block = block }, s, &args);
        }
        {
            var args: cuda.Args = .{};
            args.add(lg);
            args.add(@as(i64, @intCast(ld)));
            args.add(@as(c_int, @intCast(C)));
            args.add(@as(c_int, @intCast(chunk)));
            args.add(t);
            args.add(pmax);
            args.add(psum);
            try cuda.launch.launch(sp.sum, .{ .grid = grid, .block = block }, s, &args);
        }
        var args: cuda.Args = .{};
        args.add(pmax);
        args.add(psum);
        args.add(@as(c_int, @intCast(chunks)));
        args.add(out);
        try cuda.launch.launch(sp.fin, .{ .grid = .{ .x = @intCast(rows), .y = 1, .z = 1 }, .block = .{ .x = 32, .y = 1, .z = 1 } }, s, &args);
    }

    pub fn unload(f: *Functions) void {
        f.module.unload();
    }

    /// nucleus.row_stats: float64 [rows, 2] at `out`, each row's (max, sum exp(v / t - max / t)) over its C columns.
    pub fn stats(f: *const Functions, s: cuda.Stream, lg: u64, ld: usize, rows: usize, C: usize, t: f64, out: u64) !void {
        if (rows < 1 or C < 1 or !(t > 0)) return error.Shape;
        var args: cuda.Args = .{};
        args.add(lg);
        args.add(@as(i64, @intCast(ld)));
        args.add(@as(c_int, @intCast(C)));
        args.add(t);
        args.add(out);
        try cuda.launch.launch(f.stats_fn, .{ .grid = .{ .x = @intCast(rows), .y = 1, .z = 1 }, .block = .{ .x = 1024, .y = 1, .z = 1 } }, s, &args);
    }

    /// cand_gather's packed rows: fp32 [rows, 2k] at `out` from topk_keys' vals fp32 / cols int64 [rows, k].
    pub fn pack(f: *const Functions, s: cuda.Stream, vals: u64, cols: u64, rows: usize, k: usize, id0: u32, out: u64) !void {
        if (rows < 1 or k < 1) return error.Shape;
        var args: cuda.Args = .{};
        args.add(vals);
        args.add(cols);
        args.add(@as(c_int, @intCast(k)));
        args.add(@as(c_int, @intCast(id0)));
        args.add(out);
        try cuda.launch.launch(f.pack_fn, .{ .grid = .{ .x = @intCast(rows), .y = 1, .z = 1 }, .block = .{ .x = 256, .y = 1, .z = 1 } }, s, &args);
    }
};
