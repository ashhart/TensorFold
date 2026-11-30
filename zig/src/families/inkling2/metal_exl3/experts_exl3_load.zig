//! EXL3 routed expert store initialization and checkpoint descriptor packing.
const std = @import("std");
const mtl = @import("metal");
const src = @import("inkling2_exl3_metal");
const ck = @import("../../../core/checkpoint_metal.zig");
const exl3 = @import("../../../core/exl3_projection.zig");
const config = @import("../config.zig");
const plan = @import("experts_plan.zig");
const load_sort_mod = @import("experts_exl3_load_sort.zig");
pub const cb_w7_mod = @import("experts_exl3_cb_w7.zig");
pub const small_m_mod = @import("experts_exl3_small_m.zig");
const prefill_2d_mod = @import("experts_exl3_prefill_2d.zig");
const prefill_slc_mod = @import("experts_exl3_prefill_slc.zig");
pub const View = exl3.View;
const base = @import("experts_exl3.zig");
const env_mod = @import("experts_exl3_env.zig");
const uload = @import("experts_exl3_units_load.zig");
const Store = base.Store;
const LoadOptions = base.LoadOptions;
const max_width = base.max_width;
const max_experts = base.max_experts;
const max_topk = base.max_topk;
const proj_names = base.proj_names;
const default_group_cap = base.default_group_cap;
const prefill_min_rows = base.prefill_min_rows;
const combine_threads = base.combine_threads;
const Units = uload.Units;
const UnitsFlags = uload.UnitsFlags;
const loadUnits = uload.loadUnits;
const loadPreM5Units = uload.loadPreM5Units;
const matrix = env_mod.matrix;
const collect = env_mod.collect;
const reserve = env_mod.reserve;
const sameBytes = env_mod.sameBytes;
const SharedSu = env_mod.SharedSu;
const monoMs = env_mod.monoMs;
const fastSource = env_mod.fastSource;
const loadFormat = env_mod.loadFormat;
const loadPrefillW6Gen = env_mod.loadPrefillW6Gen;
const loadPrefillW6 = env_mod.loadPrefillW6;

pub fn load(gpa: std.mem.Allocator, device: mtl.Device, cp: *const ck.Checkpoint, c: *const config.Config, max_rows: u32) !Store {
    return loadWith(gpa, device, cp, c, max_rows, .{});
}

pub fn loadWith(gpa: std.mem.Allocator, d: mtl.Device, cp: *const ck.Checkpoint, c: *const config.Config, max_rows: u32, options: LoadOptions) !Store {
    const t = &c.text;
    if (t.layers == 0 or t.layers > config.max_layers or max_rows == 0 or
        t.hidden == 0 or t.hidden > max_width or t.hidden % 128 != 0 or
        t.expert_inter == 0 or t.expert_inter > max_width or t.expert_inter % 128 != 0 or
        t.experts == 0 or t.experts > max_experts or t.topk == 0 or t.topk > @min(t.experts, max_topk) or
        !std.math.isFinite(t.gate_cap) or t.gate_cap < 0 or !std.math.isFinite(t.up_cap) or t.up_cap < 0)
        return error.ExpertGeometry;
    const prof = options.profile;
    const pairs = try std.math.mul(u32, max_rows, t.topk);
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const count = t.layers * 3 * t.experts;
    const descriptors = try d.buffer(count * @sizeOf(exl3.ExpertDescriptor), mtl.ResourceOptions.shared);
    errdefer descriptors.deinit();
    var bufs: std.ArrayList(mtl.Buffer) = .empty;
    defer bufs.deinit(gpa);
    const table = descriptors.slice(exl3.ExpertDescriptor, count);
    var written: usize = 0;
    const hoist = try gpa.alloc(?SharedSu, t.layers);
    errdefer gpa.free(hoist);
    const formats = try gpa.alloc(u8, t.layers * 3);
    errdefer gpa.free(formats);
    const want_hoist = options.rot_hoist orelse prof.exl3_rot_hoist;
    const want_rot_row = options.rot_row orelse prof.exl3_rot_row;
    var hoisted_layers: usize = 0;
    for (0..t.layers) |i| {
        var shared: [2]?View = .{ null, null };
        var shared_ok = want_hoist;
        var shared_signs = false;
        for (proj_names, 0..) |pname, p| {
            const k: usize = if (p == 2) t.expert_inter else t.hidden;
            const n: usize = if (p == 2) t.hidden else t.expert_inter;
            for (0..t.experts) |e| {
                const m = try matrix(cp, a, i, e, pname, k, n);
                if (p < 2 and shared_ok) {
                    const signs = m.suh_format == .packed_signs;
                    const bytes = k * 2 / (if (signs) @as(usize, 16) else 1);
                    if (shared[p]) |first| {
                        if (signs != shared_signs or !sameBytes(first, m.suh, bytes)) shared_ok = false;
                    } else if (p == 1 and signs != shared_signs) {
                        shared_ok = false;
                    } else {
                        shared[p] = m.suh;
                        shared_signs = signs;
                    }
                }
                table[written] = try exl3.descriptor(m);
                const halves: u8 = @intCast(table[written].halves);
                if (e == 0) formats[i * 3 + p] = halves else if (formats[i * 3 + p] != halves) {
                    formats[i * 3 + p] = 0;
                }
                written += 1;
                try collect(&bufs, m.trellis.buffer, gpa);
                try collect(&bufs, m.suh.buffer, gpa);
                try collect(&bufs, m.svh.buffer, gpa);
                if (m.bias) |b| try collect(&bufs, b.buffer, gpa);
            }
        }
        hoist[i] = if (shared_ok and shared[0] != null and shared[1] != null) .{ .gate = shared[0].?, .up = shared[1].?, .signs = shared_signs } else null;
        if (hoist[i] != null) hoisted_layers += 1;
    }
    std.debug.assert(written == count);
    if (want_hoist) std.log.info("exl3 rotate hoist: {d} of {d} layers share their gate and up input scales", .{ hoisted_layers, t.layers });
    var proj = try exl3.Pipelines.load(d);
    errdefer proj.deinit();
    const fused_epi = prof.exl3_epi;
    const want_fuse_swiglu_rot = options.fuse_swiglu_rot orelse prof.exl3_fuse_swiglu_rot;
    const want_v3: u32 = options.units_v3 orelse @intFromBool(prof.units_v3);
    const want_cb_batch = options.decode_cb_batch orelse prof.decode_cb_batch;
    const want_small_m = options.small_m orelse prof.exl3_decode_small_m;
    const want_par_reduce = prof.par_reduce;
    var units: ?Units = null;
    errdefer if (units) |*u| u.deinit();
    if (d.tensorUnits()) {
        var units_source: []const u8 = options.units_source orelse src.experts_exl3_units;
        var prefixed: ?[]u8 = null;
        defer if (prefixed) |p| gpa.free(p);
        if (prof.units_const_cb) {
            const first = table[0].codebook;
            const same = for (table) |x| {
                if (x.codebook != first) break false;
            } else true;
            if (same and first < 3) {
                prefixed = try std.fmt.allocPrint(gpa, "#define TF_INK_UNITS_CODEBOOK {d}u\n{s}", .{ first, units_source });
                units_source = prefixed.?;
                std.log.info("exl3 units: codebook {d} computed in registers", .{first});
            }
        }
        const cap: u32 = @min(@max(max_rows, default_group_cap), plan.group_cap);
        const k2 = options.k2_fast orelse prof.k2_fast;
        const k3 = options.k3_fast orelse prof.k3_fast;
        const want_prefill_epi_fast = options.prefill_epi_fast orelse prof.exl3_prefill_epi_fast;
        const uflags = UnitsFlags{
            .v3 = want_v3,
            .small_m = want_small_m,
            .cb_batch = want_cb_batch,
            .fuse_swiglu_rot = want_fuse_swiglu_rot,
            .prefill_epi_fast = want_prefill_epi_fast,
        };
        if (want_par_reduce or k2 or k3 or want_v3 != 0 or want_small_m or want_fuse_swiglu_rot or want_prefill_epi_fast) {
            const fast = try fastSource(gpa, want_par_reduce, k2, k3, false, false, 0, want_fuse_swiglu_rot, want_prefill_epi_fast, want_v3 != 0, want_small_m, units_source);
            defer gpa.free(fast);
            units = try loadUnits(d, fast, t.experts, cap, uflags);
        } else units = try loadUnits(d, units_source, t.experts, cap, uflags);
        const k4 = options.k4_fast orelse prof.k4_fast;
        const k6 = options.k6_fast orelse prof.k6_fast;
        const want_w6 = options.prefill_w6 orelse prof.exl3_prefill_w6;
        const want_group_par = options.prefill_group_par orelse prof.exl3_prefill_group_par;
        if (want_group_par and want_w6) {
            units.?.load_sort = try load_sort_mod.Pipelines.load(d);
            units.?.group_par = true;
            std.log.info("exl3 units: 32-TG parallel group + natural-order compact enabled", .{});
        }
        const want_2d = want_w6 and fused_epi and want_fuse_swiglu_rot and (t.expert_inter % prefill_2d_mod.gu_tile_width == 0) and (t.hidden % prefill_2d_mod.down_tile_width == 0);
        if (want_w6) {
            const w6_gen = try plan.prefillW6Source(gpa, 0, false, units_source);
            defer gpa.free(w6_gen);
            const gen = try loadPrefillW6Gen(d, w6_gen);
            units.?.prefill_w6 = gen.kernel;
            units.?.compact_w6 = gen.compact;
            if (units.?.meta_w3 == null) units.?.meta_w3 = try d.buffer(exl3.units_w3_meta_words * @sizeOf(u32), mtl.ResourceOptions.shared);
            std.log.info("exl3 units: prefill W6 trellis-prefetched 8KB-TG 0-ULP NAX kernel compiled over {d} rows", .{prefill_min_rows});
        }
        if (want_2d) {
            const p2d_gen = try prefill_2d_mod.prefill2dSource(gpa, 0, units_source);
            defer gpa.free(p2d_gen);
            const gen2d = try prefill_2d_mod.loadPrefill2dGen(d, p2d_gen);
            units.?.prefill_2d = gen2d.pair;
            units.?.compact_2d = gen2d.compact;
            units.?.meta_2d = try d.buffer(prefill_2d_mod.meta_words * @sizeOf(u32), mtl.ResourceOptions.shared);
            const epi_src = try prefill_2d_mod.epiVec4Source(gpa, units_source);
            defer gpa.free(epi_src);
            units.?.epi_vec4 = try prefill_2d_mod.loadEpiVec4(d, epi_src);
            units.?.sorted_io = try prefill_2d_mod.SortedIo.load(d, @as(usize, max_rows) * t.topk);
            std.log.info("exl3 units: 2D-tiled M=128 (N=64 gate/up, N=32 down) 8-SG 8KB-TG sorted-IO exact 8-slice NAX prefill + vec4 FP32 epilogues compiled over {d} rows", .{prefill_min_rows});
            if (options.units_source == null and prefill_slc_mod.supportsGeometry(t.hidden, t.expert_inter, t.experts, t.topk, max_rows)) {
                const slc_src = try prefill_slc_mod.slcSource(gpa, 0, units_source);
                defer gpa.free(slc_src);
                units.?.prefill_slc = try prefill_slc_mod.PrefillSlc.load(d, slc_src);
                std.log.info("exl3 units: hybrid SLC 8x8 hot-expert M=64 NAX + overlapped cold M=128 EXL3 prefill compiled over {d} rows", .{prefill_slc_mod.min_rows});
            }
        }
        if (options.units_per_halves orelse prof.units_per_halves) {
            const u = &units.?;
            const t0 = monoMs();
            var made: usize = 0;
            var mixed: usize = 0;
            for (formats) |h| {
                if (h == 0) mixed += 1;
                if (h == 0 or u.per_halves[h] != null) continue;
                const one = try fastSource(gpa, want_par_reduce, k2 and h == 4, k3 and h == 6, k4 and h == 8, k6 and h == 6, h, false, false, want_v3 != 0, want_small_m, units_source);
                defer gpa.free(one);
                u.per_halves[h] = try loadFormat(d, one, want_v3, want_small_m);
                if (want_w6) {
                    const w6_h = try plan.prefillW6Source(gpa, h, false, units_source);
                    defer gpa.free(w6_h);
                    u.prefill_w6_halves[h] = try loadPrefillW6(d, w6_h);
                }
                if (want_2d) {
                    const p2d_h = try prefill_2d_mod.prefill2dSource(gpa, h, units_source);
                    defer gpa.free(p2d_h);
                    u.prefill_2d_halves[h] = try prefill_2d_mod.loadPrefill2d(d, p2d_h);
                }
                if (u.prefill_slc) |*ps| {
                    const slc_h = try prefill_slc_mod.slcSource(gpa, h, units_source);
                    defer gpa.free(slc_h);
                    ps.deq_halves[h] = try prefill_slc_mod.loadDeqHalves(d, slc_h);
                }
                made += 1;
            }
            std.log.info("exl3 units: per-halves compiled kernels for {d} expert formats in {d} ms; {d} of {d} launches mix formats and keep the general kernels", .{ made, monoMs() - t0, mixed, formats.len });
        }
    } else if (options.units_source == null) {
        var hdr = std.ArrayList(u8).empty;
        defer hdr.deinit(gpa);
        var const_cb = false;
        if (prof.units_const_cb) {
            const first = table[0].codebook;
            const same = for (table) |x| {
                if (x.codebook != first) break false;
            } else true;
            if (same and first < 3) {
                var cb_buf: [64]u8 = undefined;
                try hdr.appendSlice(gpa, try std.fmt.bufPrint(&cb_buf, "#define TF_INK_UNITS_CODEBOOK {d}u\n", .{first}));
                const_cb = true;
            }
        }
        const pm5_epi_zero = true;
        const pm5_v3_gu = true;
        if (want_fuse_swiglu_rot) try hdr.appendSlice(gpa, "#define TF_INK_EXL3_FUSE_SWIGLU_ROT 1\n");
        if (pm5_epi_zero) try hdr.appendSlice(gpa, "#define TF_INK_EXL3_EPI_ZERO 1\n");
        try hdr.appendSlice(gpa, src.experts_exl3_pre_m5);
        const cap: u32 = @min(@max(max_rows, default_group_cap), plan.group_cap);
        const pm5_flags = UnitsFlags{
            .v3_gu = pm5_v3_gu,
            .cb_batch = want_cb_batch,
            .fuse_swiglu_rot = want_fuse_swiglu_rot,
            .epi_zero = pm5_epi_zero,
        };
        units = try loadPreM5Units(d, hdr.items, t.experts, cap, pm5_flags);
        std.log.info("exl3 pre-M5: Metal 3 simdgroup_matrix grouped EXL3 active (128 thr, 6.2KB TG, const_cb={}, v3_gu={}, epi_zero={})", .{ const_cb, units.?.v3_gu != null, units.?.swiglu_rot_zero != null });
    }
    var compile = mtl.CompileOptions.mlx();
    compile.math_functions = .precise;
    const lib = try mtl.Library.fromSource(d, options.source, compile);
    defer lib.deinit();
    const combine = try mtl.Pipeline.init(d, lib, "inkling2_exp_combine", false);
    errdefer combine.deinit();
    const swiglu = try mtl.Pipeline.init(d, lib, "inkling2_exp_swiglu", false);
    errdefer swiglu.deinit();
    if (combine.maxThreads() < combine_threads or combine.simdWidth() != 32 or swiglu.maxThreads() < combine_threads)
        return error.ExpertLaunchLimit;
    const inter: usize = t.expert_inter;
    const hidden: usize = t.hidden;
    var cursor: usize = 0;
    const gate_y = reserve(&cursor, @as(usize, pairs) * inter * 2);
    const up_y = reserve(&cursor, @as(usize, pairs) * inter * 2);
    const act = reserve(&cursor, @as(usize, pairs) * inter * 2);
    const down_y = reserve(&cursor, @as(usize, pairs) * hidden * 2);
    // The fused gate/up epilogue needs a second gu sums plane so up's sums don't clobber gate's.
    const exl3_need = @max(try exl3.scratchBytes(hidden, inter, pairs) + @as(usize, pairs) * inter * 4, try exl3.scratchBytes(inter, hidden, pairs));
    const exl3_off = reserve(&cursor, exl3_need);
    // Separate up rotate-in plane for hoisted gate/up passes.
    const up_x_pairs: usize = if (want_hoist) pairs else 0;
    const up_x = if (up_x_pairs > 0) reserve(&cursor, (up_x_pairs * hidden * 2 + 15) & ~@as(usize, 15)) else 0;
    // When inter <= hidden, fused down_x reuses exl3_off ahead of sums_g; wider inter gets a disjoint plane.
    const down_x = if (want_fuse_swiglu_rot and inter > hidden) reserve(&cursor, (@as(usize, pairs) * inter * 2 + 15) & ~@as(usize, 15)) else exl3_off;
    if (cursor > d.maxBufferLength()) return error.ExpertScratchTooLarge;
    const scratch = try d.buffer(cursor, if (options.shared_scratch) mtl.ResourceOptions.shared else mtl.ResourceOptions.private);
    errdefer scratch.deinit();
    const weight_bufs = try bufs.toOwnedSlice(gpa);
    errdefer gpa.free(weight_bufs);
    const pre_m5_epi = !d.tensorUnits() and units != null and units.?.swiglu_rot_zero != null;
    const pre_m5_gu = !d.tensorUnits() and units != null and units.?.v3_gu != null;
    return .{
        .allocator = gpa,
        .descriptors = descriptors,
        .proj = proj,
        .combine = combine,
        .swiglu = swiglu,
        .scratch = scratch,
        .planes = .{ gate_y, up_y, act, down_y, exl3_off },
        .weight_bufs = weight_bufs,
        .units = units,
        .fused_epi = fused_epi,
        .hoist = hoist,
        .formats = formats,
        .up_x = up_x,
        .down_x = down_x,
        .fuse_swiglu_rot = want_fuse_swiglu_rot,
        .epi_zero = pre_m5_epi,
        .units_v3 = if (pre_m5_gu) 2 else want_v3,
        .units_v3_gu = pre_m5_gu,
        .rot_row = want_rot_row,
        .gu_par = options.gu_par orelse prof.exl3_gu_par,
        .hidden = t.hidden,
        .inter = t.expert_inter,
        .experts = t.experts,
        .topk = t.topk,
        .max_rows = max_rows,
        .layers = t.layers,
        .gate_cap = t.gate_cap,
        .up_cap = t.up_cap,
    };
}
