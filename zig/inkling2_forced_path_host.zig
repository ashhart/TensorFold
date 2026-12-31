//! Portable forced-path planning and recording checks; recording never claims kernel execution.
const std = @import("std");
const generated = @import("forced_path_switches");
const mtl = @import("metal");
const lanes = @import("lanes");
const environment = @import("sys").environment;
const cfg = @import("src/families/inkling2/config.zig");
const layer_plan = @import("src/families/inkling2/plan.zig");
const ap = @import("src/families/inkling2/metal/attention_plan.zig");
const cuda_attn = @import("src/families/inkling2/kernels.zig");
const hip_attn = @import("src/families/inkling2/hip_attention.zig");
const exl3_pack = @import("src/families/inkling2/exl3_pack.zig");
const vision_gemm = @import("src/families/inkling2/metal/vision_gemm.zig");
const experts = @import("src/families/inkling2/metal/experts.zig");
const exl3_proj = @import("core").exl3_projection;
const dense = @import("src/families/inkling2/metal/dense.zig");
const fwd = @import("src/families/inkling2/metal/forward.zig");
const router_plan = @import("inkling2_loop_plan");
const backend = @import("src/families/inkling2/metal/backend.zig");
const tree = @import("inkling2_tree_plan");
const sample = @import("src/families/inkling2/metal/sample.zig");
const glue = @import("inkling2_glue_plan");
const ck = @import("src/core/checkpoint_metal.zig");
const mv = @import("src/core/bf16_matvec.zig");
const t = std.testing;

fn isInkling(sw: generated.Switch) bool {
    return sw.family == .inkling2;
}

fn each(sw: generated.Switch, comptime check: fn (?[]const u8) anyerror!void) !void {
    try check(sw.default);
    for (sw.alternatives) |alternative| try check(alternative.value);
}

fn attentionPath(value: ?[]const u8) !void {
    const v = value orelse return error.MissingFamilyValue;
    const global_rows = ap.Rows{ .rows = 1, .heads = 24, .kv_heads = 8, .last_pos = 16 * ap.global_chunk };
    const global = ap.Layer.global(global_rows.last_pos + 1);
    const global_stride = ap.slotsFor(global, global_rows.last_pos + 1);
    const split_slots: usize = @as(usize, global_rows.rows) * global_rows.heads * global_stride * ap.subs;
    const launch = if (std.mem.eql(u8, v, "decode"))
        try ap.attend(.{ .rows = 1, .last_pos = 8 }, ap.Layer.sliding(1024, 1), 6, 0)
    else if (std.mem.eql(u8, v, "decode_gqa"))
        try ap.attend(global_rows, global, global_stride, split_slots)
    else if (std.mem.eql(u8, v, "prompt"))
        try ap.attend(.{ .rows = 128, .last_pos = 128 }, ap.Layer.global(256), 1, 0)
    else if (std.mem.eql(u8, v, "sliding_prompt"))
        try ap.attend(.{ .rows = 2, .last_pos = 9 }, ap.Layer.sliding(1024, 2), 6, 0)
    else
        return error.UnknownAttentionPath;
    try t.expectEqualStrings(v, @tagName(launch.path));
    try t.expect(launch.grid[0] > 0 and launch.threads > 0 and launch.merge_grid[0] > 0);
}

fn attentionSegments(value: ?[]const u8) !void {
    const v = value orelse return error.MissingFamilyValue;
    const specs = [_]ap.BatchedSegSpec{
        .{ .rows = 1, .last_pos = 8, .layer = ap.Layer.sliding(1024, 1), .is_tree = false },
        .{ .rows = 1, .last_pos = 10, .layer = ap.Layer.sliding(1024, 1), .is_tree = false },
    };
    if (std.mem.eql(u8, v, "ordinary")) {
        try t.expect(ap.planBatched(&specs, 8, 8, 16, 0) == null);
    } else if (std.mem.eql(u8, v, "batched")) {
        const launch = ap.planBatched(&specs, 24, 8, 16, 0) orelse return error.MissingBatchedLaunch;
        try t.expectEqual(@as(u32, 2), launch.total_rows);
        try t.expectEqual([3]u32{ 16, 1, 1 }, launch.grid);
    } else if (std.mem.eql(u8, v, "tree")) {
        const rows = ap.Rows{ .rows = 3, .last_pos = 70 };
        const launch = try ap.attendTree(rows, ap.Layer.global(128), 1, 64);
        try t.expect(launch.global and launch.prefix_grid[0] == 1 and launch.tail_grid[0] == 3);
    } else return error.UnknownAttentionSegmentPath;
}

fn cudaPartials(value: ?[]const u8) !void {
    const v = value orelse return error.MissingFamilyValue;
    const want_split = std.mem.eql(u8, v, "split");
    if (!want_split and !std.mem.eql(u8, v, "unsplit")) return error.UnknownCudaPartialPath;
    const cr = cuda_attn.Rows{ .rows = 1, .heads = 24, .kv_heads = 4, .pos = 0, .seg_of = 0, .segs = 0, .tiles = 0, .n_tiles = 1, .last_pos = 1_048_575 };
    const hr = hip_attn.Rows{ .rows = 1, .heads = 24, .kv_heads = 4, .pos = 0, .seg_of = 0, .segs = 0, .tiles = 0, .n_tiles = 1, .last_pos = 1_048_575, .streams = 1 };
    const all = @as(usize, cr.rows) * cr.heads * 64 * cuda_attn.subs;
    const slots = if (want_split) all else all - 1;
    try t.expectEqual(want_split, cuda_attn.split(cr, 64, slots));
    try t.expectEqual(want_split, hip_attn.split(hr, 64, slots));
}

const Record = struct {
    launches: [4]Launch = undefined,
    count: usize = 0,
    current: Launch = .{},
    const Launch = struct {
        pipeline: u32 = 0,
        args: fwd.DenseArgs = .{ .rows = 0, .n = 0, .k = 0, .ldy = 0 },
        groups: mtl.Size = mtl.Size.of(0, 0, 0),
        threads: mtl.Size = mtl.Size.of(0, 0, 0),
    };
    pub fn setPipeline(r: *Record, pipe: u32) void {
        r.current.pipeline = pipe;
    }
    pub fn setBuffer(r: *Record, _: mtl.Buffer, _: usize, _: usize) void {
        _ = r;
    }
    pub fn setValue(r: *Record, value: anytype, slot: usize) void {
        std.debug.assert(slot == 2);
        r.current.args = .{ .rows = value.rows, .n = value.n, .k = value.k, .ldy = value.ldy };
    }
    pub fn dispatchGroups(r: *Record, groups: mtl.Size, threads: mtl.Size) void {
        r.current.groups = groups;
        r.current.threads = threads;
        r.launches[r.count] = r.current;
        r.count += 1;
        r.current = .{};
    }
};

fn dummyBuffer() mtl.Buffer {
    return .{ .id = @ptrFromInt(0x1000) };
}

fn denseDispatch(value: ?[]const u8) !void {
    const v = value orelse return error.MissingFamilyValue;
    const weight = ck.Tensor{ .buffer = dummyBuffer(), .offset = 0, .bytes = 16 * 256 * 2, .dtype = .bf16, .shape = .{ 16, 256, 1, 1, 1 }, .rank = 2 };
    const FakeModel = struct { dense: [6]u32 = .{ 1, 2, 4, 8, 16, 32 }, dense_multi: [3]u32 = .{ 201, 202, 203 }, matvec_outputs: mv.Count = .one };
    if (std.mem.startsWith(u8, v, "matvec")) {
        const rows = std.fmt.parseUnsigned(usize, v["matvec".len..], 10) catch return error.BadDenseAlternative;
        const expected = fwd.denseStep(rows);
        const model = FakeModel{};
        var rec = Record{};
        fwd.encodeDense(*Record, &model, &rec, weight, .{ .buf = dummyBuffer() }, .{ .buf = dummyBuffer() }, rows);
        try t.expectEqual(@as(usize, 1), rec.count);
        try t.expectEqual(expected.rows, rec.launches[0].args.rows);
        try t.expectEqual(model.dense[expected.variant], rec.launches[0].pipeline);
        try t.expectEqual(@as(usize, 2), rec.launches[0].groups.width);
    } else if (std.mem.eql(u8, v, "mma")) {
        const call = dense.Call{ .rows = dense.min_rows, .n = 16, .k = 256, .ldy = 16 };
        try t.expect(dense.Mma.valid(call) and dense.Mma.serves(call));
        try t.expect(!dense.Mma.serves(.{ .rows = dense.min_rows - 1, .n = 16, .k = 256, .ldy = 16 }));
    } else if (std.mem.eql(u8, v, "tiled")) {
        const call = dense.Call{ .rows = dense.tiled_min_rows, .n = 16, .k = 256, .ldy = 16 };
        var rec = Record{};
        dense.Tiled.encodeLaunch(*Record, @as(u32, 99), &rec, .{ .buf = dummyBuffer() }, .{ .buf = dummyBuffer() }, .{ .buf = dummyBuffer() }, call);
        try t.expectEqual(@as(usize, 1), rec.count);
        try t.expectEqual(@as(u32, 99), rec.launches[0].pipeline);
        try t.expectEqual(dense.Tiled.grid(call), rec.launches[0].groups);
        try t.expectEqual(@as(usize, dense.tiled_threads), rec.launches[0].threads.width);
    } else return error.UnknownDensePath;
}

fn routerPath(value: ?[]const u8) !void {
    const v = value orelse return error.MissingFamilyValue;
    if (std.mem.eql(u8, v, "fused")) {
        try t.expect(!router_plan.splitRows(1));
    } else if (std.mem.eql(u8, v, "split")) {
        try t.expect(router_plan.splitRows(2) and router_plan.splitRows(257));
    } else return error.UnknownRouterPath;
}

fn text(layers: u32, loop: ?cfg.Loop) cfg.Text {
    return .{
        .hidden = 2304,
        .layers = layers,
        .vocab = 1024,
        .unpadded_vocab = 1000,
        .local = .{ .q = 24, .kv = 8, .dim = 128 },
        .global = .{ .q = 24, .kv = 8, .dim = 128 },
        .window = 1024,
        .d_rel = 16,
        .rel_extent = 1024,
        .log_floor = 8192,
        .log_alpha = 0.1,
        .eps = 1e-6,
        .qk_clip = 22.627416997969522,
        .rel_clip = 8,
        .block = 6,
        .experts = 128,
        .topk = 8,
        .expert_inter = 1152,
        .route_scale = 8,
        .gate_cap = 4,
        .up_cap = 25,
        .logit_cap = 30,
        .max_context = 4096,
        .loop = loop,
    };
}

fn fusionPath(value: ?[]const u8) !void {
    const v = value orelse return error.MissingFamilyValue;
    const source = text(2, null);
    const precs = [_]layer_plan.Precision{ .nvfp4, .nvfp4 };
    const plan = try layer_plan.build(&source, &precs);
    if (std.mem.eql(u8, v, "separate")) {
        const visit = plan.visit(0);
        try t.expect(!fwd.canPreFuse(visit) and !fwd.canPreFuseNorm(&plan, visit));
    } else if (std.mem.eql(u8, v, "fused_ar")) {
        const looped = text(8, .{ .core_start = 6, .core_end = 8, .passes = 2, .gate_rank = 64 });
        const all_precs = [_]layer_plan.Precision{ .nvfp4, .nvfp4, .nvfp4, .nvfp4, .nvfp4, .nvfp4, .nvfp4, .nvfp4 };
        const p = try layer_plan.build(&looped, &all_precs);
        const visit = p.visit(9);
        try t.expect(visit.hasMessages() and fwd.canPreFuse(visit) and !fwd.canPreFuseNorm(&p, visit));
    } else if (std.mem.eql(u8, v, "fused_ar_norm")) {
        const visit = plan.visit(1);
        try t.expect(fwd.canPreFuse(visit) and fwd.canPreFuseNorm(&plan, visit));
    } else return error.UnknownFusionPath;
}

fn expertPrecision(value: ?[]const u8) !void {
    const v = value orelse return error.MissingFamilyValue;
    const chosen = std.meta.stringToEnum(layer_plan.Precision, v) orelse return error.UnknownExpertPrecision;
    const source = text(2, null);
    const precs = [_]layer_plan.Precision{ chosen, chosen };
    const plan = try layer_plan.build(&source, &precs);
    try t.expectEqual(@as(u32, 2), plan.n);
    for (plan.layers[0..plan.n]) |layer| try t.expectEqual(chosen, layer.precision);
}

fn gpuTokens(value: ?[]const u8) !void {
    const v = value orelse return error.MissingFamilyValue;
    const want = if (std.mem.eql(u8, v, "true")) true else if (std.mem.eql(u8, v, "false")) false else return error.UnknownGpuTokenOption;
    var metal: backend.Metal = undefined;
    metal.options = .{ .capacity = 16, .budget = 0, .gpu_tokens = want };
    metal.prepared = false;
    metal.drafter = null;
    metal.timed = 0;
    metal.shared_timed = 0;
    try t.expectEqual(want, metal.facts().gpu_tokens);
}

fn drawMode(value: ?[]const u8) !void {
    const v = value orelse return error.MissingFamilyValue;
    const out: sample.Ref = .{ .buf = dummyBuffer() };
    const draw: sample.Draw = if (std.mem.eql(u8, v, "greedy"))
        .{ .how = .greedy, .out = out }
    else blk: {
        const sampling: lanes.Sampling = .{ .seed = 7, .temperature = 1, .top_k = if (std.mem.eql(u8, v, "topk")) 64 else if (std.mem.eql(u8, v, "rule_1024")) 65 else 0 };
        break :blk .{ .how = .{ .sampled = .{ .sampling = sampling, .position = 3 } }, .out = out };
    };
    const mode = std.meta.stringToEnum(sample.DrawMode, v) orelse return error.UnknownDrawMode;
    try t.expectEqual(mode, sample.drawMode(draw, 200_058));
}

fn modelFamily(value: ?[]const u8) !void {
    const v = value orelse return error.MissingFamilyValue;
    const small_header = @embedFile("src/families/inkling2/fixtures/config.json");
    const modelopt = "\"quant_method\": \"modelopt\",\n    \"quant_algo\": \"NVFP4\"";
    const exl3_header = "\"quant_method\": \"exl3\", \"format\": \"kortexa-inkling2-exl3-v1\"";
    try t.expectEqual(@as(usize, 1), std.mem.count(u8, small_header, modelopt));
    const json = if (std.mem.eql(u8, v, "small"))
        try std.mem.replaceOwned(u8, t.allocator, small_header, modelopt, exl3_header)
    else if (std.mem.eql(u8, v, "mini_loop"))
        try t.allocator.dupe(u8, @embedFile("src/families/inkling2/fixtures/mini_config.json"))
    else
        return error.UnknownModelFamily;
    defer t.allocator.free(json);
    var why: cfg.Why = .{};
    const parsed = try cfg.parse(t.allocator, json, &why);
    if (std.mem.eql(u8, v, "small")) {
        try t.expect(parsed.text.loop == null and parsed.quant == .exl3_kortexa_v1);
    } else {
        try t.expect(parsed.text.loop != null and parsed.quant == .modelopt_nvfp4);
    }
}
fn convolutionHistory(value: ?[]const u8) !void {
    const v = value orelse return error.MissingFamilyValue;
    const chain = [_]i32{ -1, 0, 1, 2 };
    const branched = [_]i32{ -1, 0, 0 };
    var depths: [4]u32 = undefined;
    var src: [16]u32 = undefined;
    if (std.mem.eql(u8, v, "commit_fused")) {
        try t.expectEqual([3]u32{ 3, 4, 5 }, tree.convHistorySrc(&.{ 0, 1, 2 }));
    } else if (std.mem.eql(u8, v, "post_conv_static")) {
        try tree.validateParents(&chain, &depths);
        try t.expect(tree.isChain(&chain));
        tree.buildConvSrc(&chain, &src);
    } else if (std.mem.eql(u8, v, "tree_replay")) {
        try tree.validateParents(&branched, depths[0..branched.len]);
        try t.expect(!tree.isChain(&branched));
        var short_src: [12]u32 = undefined;
        tree.buildConvSrc(&branched, &short_src);
        var paths: [3 * tree.window_rows]u32 = undefined;
        tree.buildTreePaths(&branched, depths[0..branched.len], &paths);
    } else if (std.mem.eql(u8, v, "batched_segments")) {
        try tree.validateParents(&chain, &depths);
        tree.buildConvSrc(&chain, &src);
        try tree.validateKeepPath(chain.len, &chain, &.{ 0, 1, 2 });
    } else return error.UnknownConvolutionHistory;
}

fn smallLayout(value: ?[]const u8) !void {
    const v = value orelse return error.MissingFamilyValue;
    _ = std.meta.stringToEnum(exl3_pack.Layout, v) orelse return error.UnknownSmallLayout;
}

fn q4Environment(value: ?[]const u8) !void {
    const enabled = try environment.value(bool, "TF_INKLING2_DRAFT_HEAD_Q4", value, false);
    try t.expectEqual(value != null and std.mem.eql(u8, value.?, "1"), enabled);
}
fn batchReset(value: ?[]const u8) !void {
    const enabled = try environment.value(bool, "TF_INKLING2_BATCH_RESET", value, true);
    try t.expectEqual(value == null or !std.mem.eql(u8, value.?, "0"), enabled);
}
fn slidingV2(value: ?[]const u8) !void {
    const mode = try environment.value(u32, "TF_INKLING2_SLIDING_V2", value, 0);
    const want: u32 = if (value) |raw| try std.fmt.parseUnsigned(u32, raw, 10) else 0;
    try t.expectEqual(want, mode);
}
fn kvSpliceEnvironment(value: ?[]const u8) !void {
    const enabled = try environment.value(bool, "TF_INK2_KV_SPLICE", value, false);
    try t.expectEqual(value != null and std.mem.eql(u8, value.?, "1"), enabled);
}
fn kvSpliceZeroEnvironment(value: ?[]const u8) !void {
    const enabled = try environment.value(bool, "TF_INK2_KV_SPLICE_ZERO", value, false);
    try t.expectEqual(value != null and std.mem.eql(u8, value.?, "1"), enabled);
}
fn metal4Environment(value: ?[]const u8) !void {
    const enabled = try environment.value(bool, "TF_METAL4", value, true);
    try t.expectEqual(value == null or !std.mem.eql(u8, value.?, "0"), enabled);
}
fn metalFp8Nax41Environment(value: ?[]const u8) !void {
    const enabled = try @import("sys").metal_fp8_nax41.enabled(value);
    try t.expectEqual(value != null and std.mem.eql(u8, value.?, "1"), enabled);
}

fn exl3Rows(value: ?[]const u8) !void {
    const v = value orelse return error.MissingFamilyValue;
    const count: usize = if (std.mem.eql(u8, v, "rows1x2")) 2 else if (std.mem.eql(u8, v, "rows1x4")) 4 else if (std.mem.eql(u8, v, "rows1x8")) 8 else if (std.mem.eql(u8, v, "rows2x8")) 16 else return error.UnknownExl3Rows;
    try t.expectEqual(@as(usize, 4), exl3_proj.row_groups.len);
    const index = exl3_proj.rowsGroup(count);
    var symbol: [32]u8 = undefined;
    var expected: [48]u8 = undefined;
    try t.expectEqualStrings(try std.fmt.bufPrint(&expected, "tf_exl3_matmul_{s}", .{v}), exl3_proj.row_groups[index].name(&symbol));
    var pipelines: exl3_proj.Pipelines = undefined;
    pipelines.rows = @as([exl3_proj.row_groups.len]mtl.Pipeline, @splat(.{ .id = @ptrFromInt(0x1000) }));
    pipelines.gpu_cores = 40;
    try t.expect(pipelines.takesRows(2304, count));
}

fn runHost(sw: generated.Switch) !void {
    if (std.mem.eql(u8, sw.host, "attention-path")) return each(sw, attentionPath);
    if (std.mem.eql(u8, sw.host, "attention-segments")) return each(sw, attentionSegments);
    if (std.mem.eql(u8, sw.host, "cuda-attention-partials")) return each(sw, cudaPartials);
    if (std.mem.eql(u8, sw.host, "dense-dispatch")) return each(sw, denseDispatch);
    if (std.mem.eql(u8, sw.host, "router-plan")) return each(sw, routerPath);
    if (std.mem.eql(u8, sw.host, "fusion-plan")) return each(sw, fusionPath);
    if (std.mem.eql(u8, sw.host, "expert-plan")) return each(sw, expertPrecision);
    if (std.mem.eql(u8, sw.host, "exl3-row-plan")) return each(sw, exl3Rows);
    if (std.mem.eql(u8, sw.host, "gpu-token-facts")) return each(sw, gpuTokens);
    if (std.mem.eql(u8, sw.host, "draw-mode")) return each(sw, drawMode);
    if (std.mem.eql(u8, sw.host, "model-config")) return each(sw, modelFamily);
    if (std.mem.eql(u8, sw.host, "small-layout")) return each(sw, smallLayout);
    if (std.mem.eql(u8, sw.host, "convolution-history")) return each(sw, convolutionHistory);
    if (std.mem.eql(u8, sw.host, "q4-env-parser")) return each(sw, q4Environment);
    if (std.mem.eql(u8, sw.host, "batch-reset")) return each(sw, batchReset);
    if (std.mem.eql(u8, sw.host, "sliding-v2")) return each(sw, slidingV2);
    if (std.mem.eql(u8, sw.host, "kv-splice-env-parser")) return each(sw, kvSpliceEnvironment);
    if (std.mem.eql(u8, sw.host, "kv-splice-zero-env-parser")) return each(sw, kvSpliceZeroEnvironment);
    if (std.mem.eql(u8, sw.host, "metal4-env-parser")) return each(sw, metal4Environment);
    if (std.mem.eql(u8, sw.host, "metal-fp8-nax41-env-parser")) return each(sw, metalFp8Nax41Environment);
    return error.UnknownHostCoverage;
}

fn accountDeviceOnly(sw: generated.Switch) !void {
    const names = [_][]const u8{
        "INKLING2_METAL_DENSE_MMA",
        "INKLING2_EXPERT_OPERATION",
        "INKLING2_EXPERT_KERNEL",
        "INKLING2_CONVOLUTION_STATE",
        "INKLING2_DRAW_BACKEND",
        "INKLING2_DRAFTER_KIND",
        "INKLING2_VISION_GEMM_KIND",
        "INKLING2_VISION_TILE_LAYOUT",
        "INKLING2_VISION_SMALL_ROWS",
        "TF_INK2_GPU_TOKENS",
        "TF_INKLING2_COMMIT_VISITS",
        "TF_INKLING2_PREFILL_CHUNKS",
        "TF_INKLING2_RELBIAS",
        "TF_INK2_PREFILL_1024",
        "TF_INKLING2_FEWER_LAUNCHES",
        "TF_INKLING2_METAL_SERIAL",
        "TF_INKLING2_UNIT_SUMS",
        "TF_INK_AUTO_DRAFTER",
        "TF_INK_DF2_FLOOR",
        "TF_INK_DF2_GUMBEL_ALPHA",
        "TF_INK_DF2_GUMBEL_COUPLE",
        "TF_INK_DF2_TREE",
        "TF_INK_DF2_TREE_BUDGET",
        "TF_INK_DF2_TREE_SLOPE",
        "TF_INK_DRAFT_FLOOR",
        "TF_INK_DRAFT_MAX_LANES",
        "TF_INK_FAST_PROFILE",
        "TF_INK_PROMPT_ROWS",
        "TF_INK_SHARED_DRAFTS",
    };
    for (names) |name| if (std.mem.eql(u8, name, sw.name)) {
        try t.expect(sw.alternatives.len > 0);
        return;
    };
    return error.UnaccountedDeviceOnlySelector;
}
fn expectEnumRows(comptime E: type, sw: generated.Switch) !void {
    for (sw.alternatives) |alternative| {
        const v = alternative.value orelse return error.NullEnumAlternative;
        _ = std.meta.stringToEnum(E, v) orelse return error.UnknownEnumAlternative;
    }
    inline for (std.enums.values(E)) |value| {
        const name = @tagName(value);
        var found = std.mem.eql(u8, sw.default orelse return error.NullEnumDefault, name);
        for (sw.alternatives) |alternative| found = found or std.mem.eql(u8, alternative.value.?, name);
        if (!found) return error.MissingEnumAlternative;
    }
}

test "every generated Inkling selector and alternative is covered or explicitly device-only" {
    var host_count: usize = 0;
    var device_count: usize = 0;
    var seen: [generated.switches.len][]const u8 = undefined;
    var inkling_count: usize = 0;
    for (generated.switches) |sw| if (isInkling(sw)) {
        for (seen[0..inkling_count]) |old| if (std.mem.eql(u8, old, sw.name)) return error.DuplicateInklingSelector;
        seen[inkling_count] = sw.name;
        inkling_count += 1;
        if (std.mem.eql(u8, sw.name, "INKLING2_ATTENTION_PATH")) try expectEnumRows(ap.Path, sw);
        if (std.mem.eql(u8, sw.name, "INKLING2_EXPERT_PRECISION")) try expectEnumRows(layer_plan.Precision, sw);
        if (std.mem.eql(u8, sw.name, "INKLING2_EXPERT_KERNEL")) try expectEnumRows(experts.Operation, sw);
        if (std.mem.eql(u8, sw.name, "INKLING2_DRAW_MODE")) try expectEnumRows(sample.DrawMode, sw);
        if (std.mem.eql(u8, sw.name, "INKLING2_SMALL_LAYOUT")) try expectEnumRows(exl3_pack.Layout, sw);
        if (std.mem.eql(u8, sw.name, "INKLING2_VISION_GEMM_KIND")) try expectEnumRows(vision_gemm.Kind, sw);
        if (std.mem.eql(u8, sw.host, "device-only")) {
            try accountDeviceOnly(sw);
            device_count += 1;
        } else {
            try runHost(sw);
            host_count += 1;
        }
    };
    try t.expectEqual(@as(usize, 49), inkling_count);
    try t.expectEqual(@as(usize, 20), host_count);
    try t.expectEqual(@as(usize, 29), device_count);
}

test "production host EXL3 layout inspection covers both checkpoint alternatives" {
    _ = @import("src/families/inkling2/exl3_pack_test.zig");
}

const LayerOutput = struct {
    ids: [glue.top_k]u32,
    weights: [glue.top_k]f64,
    combined: [16]f64,
};

fn expectLayerOutputEqual(want: *const LayerOutput, got: *const LayerOutput) !void {
    if (!std.mem.eql(u32, &want.ids, &got.ids) or
        !std.mem.eql(f64, &want.weights, &got.weights) or
        !std.mem.eql(f64, &want.combined, &got.combined)) return error.UnequalLayerOutput;
}

fn layerOutput(x: []const f32, matrix: []const f32, bias: []const f32, picked: []const f32) LayerOutput {
    const route = glue.route(x, matrix, bias);
    var out: LayerOutput = .{ .ids = route.ids, .weights = route.weights, .combined = undefined };
    var narrow: [glue.top_k]f32 = undefined;
    for (route.weights, 0..) |weight, i| narrow[i] = @floatCast(weight);
    for (&out.combined, 0..) |*value, d| value.* = glue.combine(picked, &narrow, out.combined.len, d);
    return out;
}

test "seeded two-layer plan and random-weight router outputs compare exactly" {
    const a = t.allocator;
    const source = text(2, null);
    const precs = [_]layer_plan.Precision{ .nvfp4, .nvfp4 };
    const plan = try layer_plan.build(&source, &precs);
    try t.expectEqual(@as(u32, 2), plan.n_visits);
    const x = try a.alloc(f32, glue.hidden);
    defer a.free(x);
    const matrix = try a.alloc(f32, glue.expert_count * glue.hidden);
    defer a.free(matrix);
    const bias = try a.alloc(f32, glue.expert_count);
    defer a.free(bias);
    const picked = try a.alloc(f32, glue.top_k * 16);
    defer a.free(picked);
    var prng = std.Random.DefaultPrng.init(0x3211_2026);
    const rng = prng.random();
    for (matrix) |*weight| weight.* = rng.float(f32) * 0.04 - 0.02;
    for (bias) |*weight| weight.* = rng.float(f32) * 0.1 - 0.05;
    for (picked) |*weight| weight.* = rng.float(f32) - 0.5;
    for (0..2) |layer| {
        for (x, 0..) |*value, d| value.* = rng.float(f32) - 0.5 + @as(f32, @floatFromInt(layer * 31 + d % 7)) * 0.001;
        const first = layerOutput(x, matrix, bias, picked);
        const second = layerOutput(x, matrix, bias, picked);
        try expectLayerOutputEqual(&first, &second);
        try t.expectEqual(@as(u32, @intCast(layer)), plan.visit(@intCast(layer)).layer);
    }
}

test "planted unequal random-weight-derived output makes the comparator fail" {
    const source = text(2, null);
    try t.expect(source.layers >= 2);
    var x: [glue.hidden]f32 = undefined;
    var matrix: [glue.expert_count * glue.hidden]f32 = undefined;
    var bias: [glue.expert_count]f32 = undefined;
    var picked: [glue.top_k * 16]f32 = undefined;
    var prng = std.Random.DefaultPrng.init(0xbad5_eed);
    const rng = prng.random();
    for (&x) |*v| v.* = rng.float(f32) - 0.5;
    for (&matrix) |*v| v.* = rng.float(f32) * 0.04 - 0.02;
    for (&bias) |*v| v.* = rng.float(f32) * 0.1 - 0.05;
    for (&picked) |*v| v.* = rng.float(f32) - 0.5;
    const good = layerOutput(&x, &matrix, &bias, &picked);
    var planted = good;
    planted.combined[3] += 1;
    try t.expectError(error.UnequalLayerOutput, expectLayerOutputEqual(&good, &planted));
}

test "batched reset opt-in keeps the production scalar outputs and launch metadata" {
    _ = @import("src/inkling2_reset_production_host_test.zig");
}
