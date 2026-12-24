//! Host unit tests for NemoChonk Metal multi-stream facts, slot tracking, and linear chain draft planning.
const std = @import("std");
const lanes = @import("lanes");
const backend = @import("backend.zig");
const backend_prefill = @import("backend_prefill.zig");
const backend_tree = @import("backend_tree.zig");
const weights = @import("weights.zig");
const config = @import("config.zig");
const layer = @import("layer.zig");

const t = std.testing;

test "nemochonk metal facts cap shared batch_rows to logits_rows_max and disable shared trees" {
    const nano_mtp = backend.Metal.modelFacts(3072, 8, 32, true);
    try t.expectEqual(@as(u32, backend.window), nano_mtp.batch_rows);
    try t.expectEqual(@as(u32, 8), nano_mtp.max_streams);
    try t.expectEqual(backend.window, nano_mtp.exact_width);
    try t.expect(!nano_mtp.shared_trees);
    try t.expect(nano_mtp.mtp);

    const flash_mtp = backend.Metal.modelFacts(4096, 4, 32, true);
    try t.expectEqual(@as(u32, backend.window), flash_mtp.batch_rows);
    try t.expect(!flash_mtp.shared_trees);

    const flash_exl3_mtp = backend.Metal.modelFactsEx(5632, 1, 32, true, true);
    try t.expectEqual(@as(f64, 1.28), flash_exl3_mtp.mtp_step_ms);
    try t.expect(flash_exl3_mtp.window_costs[0].ms < flash_mtp.window_costs[0].ms);
    try t.expect(flash_exl3_mtp.lane_costs[flash_exl3_mtp.lane_costs.len - 1].ms < flash_mtp.lane_costs[flash_mtp.lane_costs.len - 1].ms);

    const plain = backend.Metal.modelFacts(3072, 8, 32, false);
    try t.expectEqual(@as(u32, backend.window), plain.batch_rows);
    try t.expect(!plain.shared_trees);
    try t.expect(!plain.mtp);
}

test "nemochonk metal draftPlan uses linear beam_w0=1 in multi-stream and keeps dynamic tree solo" {
    const shared = backend_tree.draftPlan(6, 100, true);
    try t.expectEqual(@as(u32, 15), shared.max_nodes);
    try t.expectEqual(@as(u8, 4), shared.max_depth);
    try t.expectEqual(@as(u32, 1), shared.beam_w0);
    try t.expectEqual(@as(u32, 1), shared.beam_w);
    try t.expectEqual(@as(u32, 4), shared.cb1_levels);
    try t.expect(!shared.use_cost_prune);
    try t.expect(shared.chain_only);

    const tight_room = backend_tree.draftPlan(4, 2, true);
    try t.expectEqual(@as(u32, 15), tight_room.max_nodes);
    try t.expectEqual(@as(u8, 2), tight_room.max_depth);
    try t.expectEqual(@as(u32, 1), tight_room.beam_w0);
    try t.expect(tight_room.chain_only);

    const zero = backend_tree.draftPlan(0, 100, true);
    try t.expectEqual(@as(u32, 0), zero.max_nodes);

    const solo = backend_tree.draftPlan(6, 100, false);
    try t.expectEqual(@as(u32, 15), solo.max_nodes);
    try t.expectEqual(@as(u8, 7), solo.max_depth);
    try t.expectEqual(@as(u32, 6), solo.beam_w0);
    try t.expectEqual(@as(u32, 4), solo.beam_w);
    try t.expect(solo.use_cost_prune);
}

test "nemochonk metal activeSlots counts live streams independently of request batch length" {
    var slots: [4]backend.Slot = @splat(.{});
    try t.expectEqual(@as(u32, 0), backend.Metal.activeSlots(&slots));
    var s1: lanes.Stream = undefined;
    var s2: lanes.Stream = undefined;
    slots[0].stream = &s1;
    try t.expectEqual(@as(u32, 1), backend.Metal.activeSlots(&slots));
    slots[3].stream = &s2;
    try t.expectEqual(@as(u32, 2), backend.Metal.activeSlots(&slots));
    slots[0].stream = null;
    try t.expectEqual(@as(u32, 1), backend.Metal.activeSlots(&slots));
}

test "nemochonk metal backend entry points analyze cleanly" {
    _ = &backend.Metal.facts;
    _ = &backend_prefill.flushKept;
    _ = &backend.Metal.backend;
    _ = &backend_tree.draft;
    _ = &backend_tree.growSioqLinearChain;
    _ = &backend_tree.verifyTree;
}

test "nemochonk mapped-expert NAX dispatches stay within 128-thread kernel limit" {
    const src = @embedFile("layer_moe.zig");
    try t.expect(std.mem.indexOf(u8, src, "dispatchIndirect(sc.xp_ind, 32, mtl.Size.of(128, 1, 1))") != null);
    try t.expect(std.mem.indexOf(u8, src, "dispatchIndirect(sc.xp_ind, 48, mtl.Size.of(128, 1, 1))") != null);
    try t.expect(std.mem.indexOf(u8, src, "dispatchIndirect(sc.xp_ind, 32, mtl.Size.of(256, 1, 1))") == null);
    try t.expect(std.mem.indexOf(u8, src, "dispatchIndirect(sc.xp_ind, 48, mtl.Size.of(256, 1, 1))") == null);
}

fn parseScratchArrayCap(body: []const u8, sym: []const u8) !u32 {
    const needle = try std.fmt.allocPrint(t.allocator, "{s}[", .{sym});
    defer t.allocator.free(needle);
    const start = (std.mem.indexOf(u8, body, needle) orelse return error.MissingScratchDecl) + needle.len;
    const end = std.mem.indexOfScalarPos(u8, body, start, ']') orelse return error.MissingScratchDecl;
    return std.fmt.parseInt(u32, body[start..end], 10);
}

fn maxVisitsPerThread(hidden: u32, threads: u32) u32 {
    const d8 = hidden / 8;
    var worst: u32 = 0;
    for (0..threads) |tid| {
        var visits: u32 = 0;
        var idx: u32 = @intCast(tid);
        while (idx < d8) : (idx += threads) visits += 1;
        if (visits > worst) worst = visits;
    }
    return worst;
}

test "nemochonk metal validateWideResidualWidth accepts supported widths and rejects unsupported ones" {
    for ([_]u32{ 3072, 4096, 5632, 8192 }) |hidden| {
        try weights.validateWideResidualWidth(hidden);
    }
    for ([_]u32{ 0, 4104, 8200, 8448 }) |hidden| {
        try t.expectError(error.UnsupportedWideResidualWidth, weights.validateWideResidualWidth(hidden));
    }
}

test "nemochonk fast wide-residual Metal scratch fits every admitted width under 256-thread stride" {
    const msl = @embedFile("nemochonk_wide_res_fast");
    const host = @embedFile("kernels.zig");
    try t.expect(std.mem.indexOf(u8, host, "e.setPipeline(k.wide_read_norm_fast);") != null);
    try t.expect(std.mem.indexOf(u8, host, "e.setPipeline(k.wide_write_read_fast);") != null);

    const fns = [_][]const u8{
        "[[kernel, max_total_threads_per_threadgroup(256)]] void nc_wide_read_norm_fast(",
        "[[kernel, max_total_threads_per_threadgroup(256)]] void nc_wide_write_read_fast(",
    };
    const next_fn = "struct NcTapReadoutArgs";
    const end_all = std.mem.indexOf(u8, msl, next_fn) orelse return error.MissingKernelBoundary;

    for (fns, 0..) |marker, fi| {
        const start = std.mem.indexOf(u8, msl, marker) orelse return error.MissingKernelSymbol;
        const stop = if (fi + 1 < fns.len)
            std.mem.indexOf(u8, msl, fns[fi + 1]) orelse return error.MissingKernelBoundary
        else
            end_all;
        const body = msl[start..stop];
        const first_loop = std.mem.indexOf(u8, body, "for (uint d8 = t; d8 < D8; d8 += 256u)") orelse return error.MissingStrideLoop;
        try t.expect(std.mem.indexOfPos(u8, body, first_loop + 1, "for (uint d8 = t; d8 < D8; d8 += 256u)") != null);

        for ([_][]const u8{ "m1a", "m1b", "m2a", "m2b" }) |arr| {
            const cap = try parseScratchArrayCap(body, arr);
            for ([_]u32{ 3072, 4096, 5632, 8192 }) |hidden| {
                const need = maxVisitsPerThread(hidden, 256);
                try t.expect(need <= cap);
            }
        }
    }
}

test "nemochonk GDP fast decode dispatches forward config args and avoid bounded dec8" {
    const src = @embedFile("layer.zig");
    const fn_start = std.mem.indexOf(u8, src, "pub fn runGdp(") orelse return error.MissingRunGdp;
    const fn_end = std.mem.indexOfPos(u8, src, fn_start, "pub fn encodeDsaProj(") orelse return error.MissingNextFn;
    const body = src[fn_start..fn_end];
    try t.expect(std.mem.indexOf(u8, body, "selectGdpDecodePath(") != null);
    try t.expect(std.mem.indexOf(u8, body, "k.gdpDecFast(e, sc.ref(\"qkvg\"), sc.ref(\"gdp_y\"), sc.ref(\"gseg\"), sc.nseg, x.st.gdpState(gdp_idx), gdpWeightsOf(g), gdpDecArgs(c, x.st.limits.log_rows), false);") != null);

    const conc_src = @embedFile("layer_concurrent.zig");
    try t.expect(std.mem.indexOf(u8, conc_src, "gdp_decay_lower_bound == -12.0") == null);
    try t.expect(std.mem.indexOf(u8, conc_src, "layer.gdpDecArgs(c, x.st.limits.log_rows)") != null);
}

test "nemochonk selectGdpDecodePath disables Nano dec8 for Flash-422B and bounded decay" {
    const nano = config.Config{};
    const nano_r1 = layer.selectGdpDecodePath(&nano, false, true, 1, 1, true);
    try t.expect(nano_r1.use_dec8 and !nano_r1.wv_y);
    const nano_r6 = layer.selectGdpDecodePath(&nano, false, true, 1, 6, true);
    try t.expect(nano_r6.use_dec8 and nano_r6.wv_y);
    const nano_multi = layer.selectGdpDecodePath(&nano, false, true, 2, 8, true);
    try t.expect(!nano_multi.use_dec8 and !nano_multi.wv_y);
    const nano_tree = layer.selectGdpDecodePath(&nano, true, true, 1, 6, true);
    try t.expect(!nano_tree.use_dec8 and !nano_tree.wv_y);
    const nano_uncommitted = layer.selectGdpDecodePath(&nano, false, false, 1, 6, true);
    try t.expect(!nano_uncommitted.use_dec8 and !nano_uncommitted.wv_y);
    const nano_no_lbf11 = layer.selectGdpDecodePath(&nano, false, true, 1, 6, false);
    try t.expect(!nano_no_lbf11.use_dec8 and !nano_no_lbf11.wv_y);
    const nano_r17 = layer.selectGdpDecodePath(&nano, false, true, 1, 17, true);
    try t.expect(!nano_r17.use_dec8 and !nano_r17.wv_y);

    const flash = config.Config{ .gdp_heads = 40, .gdp_decay_lower_bound = -20.0 };
    for ([_]u32{ 1, 2, 5, 6, 16 }) |rows| {
        const p = layer.selectGdpDecodePath(&flash, false, true, 1, rows, true);
        try t.expect(!p.use_dec8 and !p.wv_y);
    }

    const unbounded_40 = config.Config{ .gdp_heads = 40, .gdp_decay_lower_bound = -1e30 };
    const unb40 = layer.selectGdpDecodePath(&unbounded_40, false, true, 1, 6, true);
    try t.expect(!unb40.use_dec8 and !unb40.wv_y);

    for ([_]f32{ -20.0, -12.0 }) |bound| {
        const bounded_24 = config.Config{ .gdp_heads = 24, .gdp_decay_lower_bound = bound };
        const bp = layer.selectGdpDecodePath(&bounded_24, false, true, 1, 6, true);
        try t.expect(!bp.use_dec8 and !bp.wv_y);
    }

    const ga = layer.gdpDecArgs(&flash, 8);
    try t.expectEqual(@as(u32, 8), ga.log_rows);
    try t.expectEqual(flash.norm_eps, ga.eps);
    try t.expectEqual(@as(u32, 40), ga.h_num);
    try t.expectEqual(@as(f32, -20.0), ga.decay_lower_bound);
}

test "nemochonk metal sioq MTP supports linear MTP-3 default and opt-in parallel Tree-MTP" {
    const sioq_tree = backend.Metal.modelFactsFull(3072, 4, 32, true, true, true);
    try t.expect(sioq_tree.mtp);
    try t.expect(sioq_tree.speculate);
    try t.expect(sioq_tree.plain_guard);
    try t.expect(!sioq_tree.head_trees);
    try t.expect(!sioq_tree.shared_trees);
    try t.expectEqual(@as(u32, 15), sioq_tree.drafts);

    const sioq_lin = backend.Metal.modelFactsFull(3072, 4, 32, true, true, false);
    try t.expect(sioq_lin.mtp);
    try t.expect(sioq_lin.speculate);
    try t.expect(sioq_lin.plain_guard);
    try t.expect(!sioq_lin.head_trees);
    try t.expect(!sioq_lin.shared_trees);
    try t.expectEqual(@as(u32, backend_tree.sioq_max_drafts), sioq_lin.drafts);
    try t.expectEqual(@as(u32, 3), sioq_lin.drafts);

    const flash_sioq_tree = backend.Metal.modelFactsFull(4096, 4, 32, true, true, true);
    try t.expectEqual(@as(u32, 15), flash_sioq_tree.drafts);
    try t.expect(flash_sioq_tree.plain_guard);

    const sioq_default = backend.Metal.modelFactsFull(3072, 4, 32, true, true, false);
    try t.expect(sioq_default.plain_guard);
    try t.expectEqual(@as(u32, 3), sioq_default.drafts);

    const bf16_mtp = backend.Metal.modelFactsEx(3072, 4, 32, true, false);
    try t.expect(!bf16_mtp.plain_guard);
    try t.expectEqual(@as(u32, 15), bf16_mtp.drafts);

    try t.expect(!backend_tree.usesLinearMtp(true, true));
    try t.expect(backend_tree.usesLinearMtp(true, false));
    try t.expect(!backend_tree.usesLinearMtp(false, true));
    try t.expect(!backend_tree.usesLinearMtp(false, false));
    try t.expectEqual(@as(u32, 3), backend_tree.sioqDraftDepth(15, 100));
    try t.expectEqual(@as(u32, 3), backend_tree.sioqDraftDepth(3, 100));
    try t.expectEqual(@as(u32, 2), backend_tree.sioqDraftDepth(3, 2));
    try t.expectEqual(@as(u32, 0), backend_tree.sioqDraftDepth(3, 0));
    try t.expectEqual(@as(u32, 0), backend_tree.sioqDraftDepth(0, 100));

    const sioq_k = @import("sioq.zig");
    const dummy_mat = sioq_k.SioqMat{
        .kind = .hi6_lut64,
        .use_rot = true,
        .rot_seed_right = 1,
        .n = 262144,
        .k = 3072,
        .codes = undefined,
        .scales = undefined,
    };
    try t.expectEqual(@as(u32, 49152), sioq_k.sliceRows(dummy_mat, 49152).n);
    try t.expectEqual(@as(u32, 262144), sioq_k.sliceRows(dummy_mat, 300000).n);
}
