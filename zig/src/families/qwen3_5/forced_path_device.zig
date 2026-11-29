//! Execute one Qwen family selector through its real device model and kernels.
const std = @import("std");
const generated = @import("forced_path_switches");
const cuda = @import("cuda");
const qeng = @import("cuda_engine.zig");
const mt2 = @import("cuda_mt2.zig");
const recurrent = @import("cuda_recurrent.zig");
const affine4 = cuda.affine4_kernels;
const mtl = @import("metal");
const q27model = @import("../qwen27/model.zig");
const q27round = @import("../qwen27/decode_round.zig");
const q27session = @import("../qwen27/session.zig");
const q27join = @import("../qwen27/attention_join.zig");
const q27simd = @import("../qwen27/simd_attention.zig");
const q27ane = @import("../qwen27/ane_mlp.zig");
const q35v = @import("qwen35_vulkan");
const q35s = @import("qwen35_shaders");
const vk = @import("vulkan");
const q35vf = q35v.forward;
const configured_backend = std.meta.stringToEnum(generated.Backend, @import("forced_path_backend").name) orelse unreachable;

pub const Outcome = struct { ids: []u32, dispatch: []u8 };

fn promptIds(gpa: std.mem.Allocator, text: []const u8, count: usize, vocab: u32) ![]u32 {
    if (text.len == 0 or count == 0 or vocab < 3) return error.InvalidPrompt;
    const ids = try gpa.alloc(u32, count);
    for (ids, 0..) |*id, i| id.* = 1 + @as(u32, @intCast((@as(usize, text[i % text.len]) + i * 17) % (vocab - 1)));
    return ids;
}

fn bf16Argmax(values: []const u16) !u32 {
    var best: f32 = -std.math.inf(f32);
    var pick: u32 = 0;
    for (values, 0..) |bits, i| {
        const value: f32 = @bitCast(@as(u32, bits) << 16);
        if (!std.math.isFinite(value)) return error.NonFiniteLogits;
        if (value > best) {
            best = value;
            pick = @intCast(i);
        }
    }
    return pick;
}

fn outcome(gpa: std.mem.Allocator, ids: []u32, dispatch: []const u8) !Outcome {
    errdefer gpa.free(ids);
    return .{ .ids = ids, .dispatch = try gpa.dupe(u8, dispatch) };
}

fn cudaFill(e: *qeng.Engine, cache: *qeng.Cache, ids: []const u32, count: usize) !void {
    var rows: [qeng.max_rows]u32 = undefined;
    var done: usize = 0;
    while (done < count) {
        const n = @min(rows.len, count - done);
        for (rows[0..n], done..) |*id, i| id.* = ids[i % ids.len];
        try e.forward(&.{.{ .cache = cache, .rows = n }}, rows[0..n], .last);
        done += n;
    }
}

fn cudaGenerate(gpa: std.mem.Allocator, e: *qeng.Engine, cache: *qeng.Cache, max_new: usize) ![]u32 {
    const ids = try gpa.alloc(u32, max_new);
    errdefer gpa.free(ids);
    for (ids, 0..) |*id, step| {
        id.* = try bf16Argmax(e.rowLogits(0));
        if (step + 1 < max_new) try e.forward(&.{.{ .cache = cache, .rows = 1 }}, &.{id.*}, .logits);
    }
    return ids;
}

fn runCuda(gpa: std.mem.Allocator, io: std.Io, name: []const u8, value: []const u8, checkpoint: []const u8, prompt: []const u8, max_new: usize) !Outcome {
    var driver = try cuda.Driver.open();
    defer driver.close();
    var ctx = try cuda.Context.init(&driver, 0);
    defer ctx.deinit();
    const is_mt2 = std.mem.eql(u8, name, "QWEN35_CUDA_MT2_DECODE_SHAPE");
    const e = try qeng.Engine.init(gpa, io, &ctx, checkpoint, true, null, qeng.max_rows, null);
    defer e.deinit();
    const prompt_ids = try promptIds(gpa, prompt, 16, @intCast(e.g.vocab));
    defer gpa.free(prompt_ids);
    var cached: usize = 0;
    var dispatch: []const u8 = "qwen35.cuda.decode";
    if (is_mt2) {
        if (!mt2.qualifies(e.g) or !e.kv8) return error.Mt2RequiresDense27Fp8;
        const enabled = std.mem.eql(u8, value, "mt2");
        if (!enabled and !std.mem.eql(u8, value, "tile")) return error.UnknownCudaValue;
        e.mt2.enabled = enabled;
        cached = if (enabled) 8192 else 0;
        dispatch = if (enabled) "tf_q35_attn_rows8_mt2_whole" else "tf_q35_attn_rows8";
    } else if (std.mem.eql(u8, name, "QWEN35_CUDA_MLP128_PANEL")) {
        const enabled = std.mem.eql(u8, value, "mlp128");
        if (!enabled and !std.mem.eql(u8, value, "group64")) return error.UnknownCudaValue;
        if (!affine4.mlp128Shape(1, e.g.intermediate, e.g.hidden, 1)) return error.Mlp128GeometryUnavailable;
        e.affine.mlp128 = enabled;
        dispatch = if (enabled) "tf_qmm_group.group_kernel<128,1>" else "tf_qmm_group.group_kernel<64>";
    } else if (std.mem.eql(u8, name, "QWEN35_CUDA_GROUP_PROJ_CLUSTERS")) {
        const grouped = std.mem.eql(u8, value, "grouped_sm90");
        if (!grouped and !std.mem.eql(u8, value, "separate")) return error.UnknownCudaValue;
        const kernels = if (e.mo) |*m| m else return error.ModelOptCheckpointRequired;
        kernels.group = if (grouped) try cuda.qmmf_group.Group.load(&kernels.lane) else null;
        if (grouped and !kernels.lane.clusters) return error.GroupedProjectionRequiresClusters;
        dispatch = if (grouped) "tf_qmmf_group_*_c" else "qmmf.matmulOut.separate";
    } else if (std.mem.eql(u8, name, "QWEN35_CUDA_RECURRENT_GEOMETRY")) {
        const dense = std.mem.eql(u8, value, "dense27");
        if (!dense and !std.mem.eql(u8, value, "generic")) return error.UnknownCudaValue;
        if (recurrent.enabled(e) != dense) return error.RecurrentGeometryMismatch;
        dispatch = if (dense) "cuda_recurrent.Workspace.dense27" else "cuda_recurrent.overlay.generic";
    } else return error.UnsupportedCudaFamilySelector;
    const cap = cached + prompt_ids.len + max_new + 2;
    var cache = try qeng.Cache.init(gpa, e, cap);
    defer cache.deinit(gpa);
    if (cached != 0) try cudaFill(e, &cache, prompt_ids, cached);
    try e.forward(&.{.{ .cache = &cache, .rows = prompt_ids.len }}, prompt_ids, .logits);
    const ids = try cudaGenerate(gpa, e, &cache, max_new);
    return outcome(gpa, ids, dispatch);
}

fn metalGenerate(gpa: std.mem.Allocator, runner: *q27round.Runner, ids: []const u32, max_new: usize) ![]u32 {
    const s: q27session.Session = .{ .runner = runner };
    try s.prefill(ids, 128);
    const out = try gpa.alloc(u32, max_new);
    errdefer gpa.free(out);
    for (out, 0..) |*id, step| {
        id.* = try s.greedy();
        if (step + 1 < max_new) try s.step(id.*);
    }
    return out;
}

fn metalJoin(gpa: std.mem.Allocator, runner: *q27round.Runner, value: []const u8) ![]const u8 {
    const joined = std.mem.eql(u8, value, "pre_m5_group_le_8");
    if (!joined and !std.mem.eql(u8, value, "m5_or_tensor_units")) return error.UnknownMetalValue;
    if (runner.attention.join) |pipes| {
        for (pipes) |pipe| pipe.deinit();
        runner.attention.join = null;
    }
    if (joined) {
        if (runner.model.device.tensorUnits() or runner.geometry.group() > 8) return error.JoinGeometryUnavailable;
        const text = try q27simd.joined(gpa, false, false, runner.geometry.group(), runner.geometry.kv_heads, false);
        defer gpa.free(text);
        const library = try mtl.Library.fromSource(runner.model.device, text, mtl.CompileOptions.mlx());
        defer library.deinit();
        runner.attention.join = try q27join.pipelines(runner.model.device, library);
    }
    return if (joined) "q27_attn_pack_b+q27_attn_tail+q27_attn_merge" else "q27_attn_pack+q27_attn_tail.generic";
}

fn runMetal(gpa: std.mem.Allocator, io: std.Io, name: []const u8, value: []const u8, checkpoint: []const u8, prompt: []const u8, max_new: usize) !Outcome {
    const wants_ane = std.mem.eql(u8, name, "QWEN27_METAL_ANE_DENSE_SINGLE_RANK") and std.mem.eql(u8, value, "single_rank_dense");
    const model = try q27model.Model.loadDeferred(gpa, io, checkpoint, 128);
    defer model.deinit();
    if (wants_ane) {
        model.ane = try q27ane.Share.init(gpa, model.device, model.queue, &model.checkpoint, model.config, 3072, 1);
    } else if (std.mem.eql(u8, name, "QWEN27_METAL_ANE_DENSE_SINGLE_RANK") and !std.mem.eql(u8, value, "not_single_rank")) return error.UnknownMetalValue;
    model.share_pending = false;
    model.checkpoint.closeFiles();
    const ids = try promptIds(gpa, prompt, 128, @intCast(model.config.vocab));
    defer gpa.free(ids);
    var runner = try q27round.Runner.init(gpa, model, 1, @intCast(ids.len + max_new + 2));
    defer runner.deinit();
    var dispatch: []const u8 = "qwen27.metal.decode";
    if (std.mem.eql(u8, name, "QWEN27_METAL_JOIN_GEOMETRY")) {
        dispatch = try metalJoin(gpa, &runner, value);
        if (runner.attention.join != null) {
            try (q27session.Session{ .runner = &runner }).decodeChunk(ids[0..2], true);
            try runner.reset(0);
        }
    } else if (std.mem.eql(u8, name, "QWEN27_METAL_FLAT_GDN_SHAPE")) {
        const flat = std.mem.eql(u8, value, "flat_128x128_taps4");
        if (!flat and !std.mem.eql(u8, value, "generic")) return error.UnknownMetalValue;
        if (flat and (model.config.dk != 128 or model.config.dv != 128 or model.config.conv_kernel != 4)) return error.FlatGdnGeometryUnavailable;
        q27round.setFlatGlue(flat);
        dispatch = if (flat) "tf_delta_gdn_pre_vectors+tf_delta_gdn_post_sums" else "tf_delta_gdn_pre+tf_delta_gdn_post";
    } else if (std.mem.eql(u8, name, "QWEN27_METAL_ANE_DENSE_SINGLE_RANK")) {
        dispatch = if (wants_ane) "ane_mlp.Share(prompt128)+q27_mlp_rows" else "q27_mlp_rows.gpu_only";
    } else return error.UnsupportedMetalFamilySelector;
    const generated_ids = try metalGenerate(gpa, &runner, ids, max_new);
    return outcome(gpa, generated_ids, dispatch);
}

fn shaderBundle() q35v.engine.ShaderBundle {
    return .{
        .ops = .{ .qmm_bf16 = &q35s.qmm_bf16, .qmm_q4_vec4 = &q35s.qmm_q4_vec4, .qmm_f32 = &q35s.qmm_f32, .qmm_q4_tile = &q35s.qmm_q4_tile, .qmm_q4_tile_rows = &q35s.qmm_q4_tile_rows, .qmm_q4_tile_f32 = &q35s.qmm_q4_tile_f32, .dequant_bf16 = &q35s.dequant_bf16, .gather_u32 = &q35s.gather_u32, .gather_u16 = &q35s.gather_u16, .cast_bf16_f32 = &q35s.cast_bf16_f32, .cast_f32_bf16 = &q35s.cast_f32_bf16, .copy_u32 = &q35s.copy_u32, .copy_u16 = &q35s.copy_u16, .copy_f32_bf16 = &q35s.copy_f32_bf16 },
        .norm = .{ .norm_bf16 = &q35s.norm_bf16, .add_bf16 = &q35s.add_bf16, .add_preserve_bf16 = &q35s.add_preserve_bf16, .swiglu_bf16 = &q35s.swiglu_bf16, .norm_f32 = &q35s.norm_f32, .norm_f32_in = &q35s.norm_f32_in, .norm_bf16_in = &q35s.norm_bf16_in, .add_f32 = &q35s.add_f32, .add_wide_bf16 = &q35s.add_wide_bf16, .add_bf16_f32 = &q35s.add_bf16_f32, .swiglu_f32 = &q35s.swiglu_f32 },
        .attention = .{ .rope_bf16 = &q35s.rope_bf16, .sdpa_rows_bf16 = &q35s.sdpa_rows_bf16, .gate_bf16 = &q35s.gate_bf16, .rope_f32 = &q35s.rope_f32, .rope_f32_kcache = &q35s.rope_f32_kcache, .sdpa_rows_f32q = &q35s.sdpa_rows_f32q, .gate_f32 = &q35s.gate_f32 },
        .gdn = .{ .conv_dw1d_bf16 = &q35s.conv_dw1d_bf16, .gdn_conv_decode_bf16 = &q35s.gdn_conv_decode_bf16, .gdn_split_bf16 = &q35s.gdn_split_bf16, .prefill_recur_bf16 = &q35s.prefill_recur_bf16, .gated_delta_decode_bf16 = &q35s.gated_delta_decode_bf16, .fast_norm_gated_bf16 = &q35s.fast_norm_gated_bf16, .copy_u16 = &q35s.copy_u16, .conv_dw1d_f32 = &q35s.conv_dw1d_f32, .gdn_split_f32 = &q35s.gdn_split_f32, .prefill_recur_f32 = &q35s.prefill_recur_f32, .fast_norm_gated_f32 = &q35s.fast_norm_gated_f32, .copy_u32 = &q35s.gdn_copy_u32 },
        .greedy = .{ .finite_logits = &q35s.finite_logits, .argreduce_chunk = &q35s.argreduce_chunk, .argreduce_combine = &q35s.argreduce_combine },
    };
}

fn vulkanGenerate(e: *q35v.engine.Engine, prompt: []const u32, expected: []const u32, sequential: bool, teacher: bool, out: []u32) !void {
    if (sequential) {
        for (prompt) |id| try e.prefill(&.{id});
    } else try e.prefill(prompt);
    for (out, 0..) |*id, step| {
        id.* = try e.draw();
        if (step + 1 < out.len) try e.decode(if (teacher) expected[step] else id.*);
    }
}

fn vulkanProject(e: *q35v.engine.Engine, tiled: bool) !void {
    const q = if (tiled) blk: {
        const quant = e.model.layers[0].linear.qkv;
        if (!quant.tiled) return error.ProjectTiledUnavailable;
        break :blk quant;
    } else e.model.embed;
    const pinned = q35v.config;
    const mark = e.arena.mark();
    defer e.arena.reset(mark) catch {};
    const out = try e.arena.alloc(.f32, q.n);
    const x = try e.x.slice(0, pinned.hidden);
    const values = try e.gpa.alloc(f32, pinned.hidden);
    defer e.gpa.free(values);
    for (values, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 31)) - 15)) / 64;
    try vk.orExit(vk.upload(e.cmds, x.buffer.*, x.byte_offset, e.staging, std.mem.sliceAsBytes(values), e.timeout_ns));
    if (tiled) try vk.orExit(vk.ops_q4.projectTiled(&e.ops, e.cmds, out, x, q.w, q.scales, q.biases, q.k, e.timeout_ns)) else try vk.orExit(vk.ops_q4.project(&e.ops, e.cmds, out, x, q.w, q.scales, q.biases, q.k, &e.arena, e.timeout_ns));
}

fn runVulkan(gpa: std.mem.Allocator, io: std.Io, name: []const u8, value: []const u8, checkpoint: []const u8, prompt: []const u8, max_new: usize) !Outcome {
    const e = try q35v.engine.Engine.init(gpa, io, shaderBundle(), checkpoint, 256, 10_000 * std.time.ns_per_ms);
    defer e.deinit();
    const prompt_ids = try promptIds(gpa, prompt, 32 + max_new, q35v.config.vocab);
    defer gpa.free(prompt_ids);
    const teacher = std.mem.eql(u8, name, "QWEN35_VULKAN_ORACLE_MODE") and std.mem.eql(u8, value, "teacher-forced");
    const sequential = std.mem.eql(u8, name, "QWEN35_VULKAN_PREFILL_MODE") and std.mem.eql(u8, value, "sequential-prefill");
    var dispatch: []const u8 = "vulkan.greedy.argreduce";
    if (std.mem.eql(u8, name, "QWEN35_VULKAN_ACT_KIND")) {
        if (std.mem.eql(u8, value, "f32")) {
            if (q35vf.actKind(0) != .f32) return error.ActKindMismatch;
            dispatch = "vulkan.actKind[0]=f32+project/norm/gdn";
        } else if (std.mem.eql(u8, value, "bf16")) {
            if (q35vf.actKind(4) != .bf16) return error.ActKindMismatch;
            dispatch = "vulkan.actKind[4]=bf16+project/norm/gdn";
        } else return error.UnknownVulkanValue;
    } else if (std.mem.eql(u8, name, "QWEN35_VULKAN_PROJECT_TILED")) {
        const tiled = std.mem.eql(u8, value, "projectTiled");
        if (!tiled and !std.mem.eql(u8, value, "project")) return error.UnknownVulkanValue;
        try vulkanProject(e, tiled);
        dispatch = if (tiled) "vk.ops_q4.projectTiled(qmm_q4_tile)" else "vk.ops_q4.project(qmm_q4_vec4)";
    } else if (std.mem.eql(u8, name, "QWEN35_VULKAN_PREFILL_MODE")) {
        if (!sequential and !std.mem.eql(u8, value, "whole")) return error.UnknownVulkanValue;
        dispatch = if (sequential) "vulkan.prefill(rowwise)+decode.argreduce" else "vulkan.prefill(chunk32)+decode.argreduce";
    } else if (std.mem.eql(u8, name, "QWEN35_VULKAN_ORACLE_MODE")) {
        if (!teacher and !std.mem.eql(u8, value, "greedy")) return error.UnknownVulkanValue;
        dispatch = if (teacher) "vulkan.reset+teacher_forced.draw" else "vulkan.greedy.free_running";
    } else return error.UnsupportedVulkanFamilySelector;
    const first = try gpa.alloc(u32, max_new);
    errdefer gpa.free(first);
    try vulkanGenerate(e, prompt_ids[0..32], prompt_ids[32..], sequential, teacher, first);
    var ids = first;
    if (teacher) {
        try e.reset();
        ids = try gpa.alloc(u32, max_new);
        errdefer gpa.free(ids);
        try vulkanGenerate(e, prompt_ids[0..32], prompt_ids[32..], sequential, true, ids);
        if (!std.mem.eql(u32, first, ids)) return error.TeacherForcedNonDeterministic;
        gpa.free(first);
    }
    return outcome(gpa, ids, dispatch);
}

pub fn run(gpa: std.mem.Allocator, io: std.Io, selected_backend: generated.Backend, name: []const u8, value: ?[]const u8, checkpoint: []const u8, prompt: []const u8, max_new: usize) !Outcome {
    const raw = value orelse return error.NullFamilyValue;
    if (selected_backend != configured_backend) return error.WrongBackendDeviceBinary;
    return switch (configured_backend) {
        .cuda => runCuda(gpa, io, name, raw, checkpoint, prompt, max_new),
        .metal => runMetal(gpa, io, name, raw, checkpoint, prompt, max_new),
        .vulkan => runVulkan(gpa, io, name, raw, checkpoint, prompt, max_new),
        else => error.BackendHasNoQwenFamilyExecution,
    };
}
