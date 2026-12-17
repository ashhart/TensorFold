//! Execute one Qwen family selector through its real device model and kernels.
const std = @import("std");
const generated = @import("forced_path_switches");
const cuda = @import("cuda");
const qeng = @import("cuda_engine.zig");
const mt2 = @import("cuda_mt2.zig");
const recurrent = @import("cuda_recurrent.zig");
const affine4 = cuda.affine4_kernels;
const q35v = @import("qwen35_vulkan");
const q35s = @import("qwen35_shaders");
const vk = @import("vulkan");
const configured_backend = std.meta.stringToEnum(generated.Backend, @import("forced_path_backend").name) orelse unreachable;

const probe = @import("forced_path_vulkan.zig");
pub const Outcome = probe.Outcome;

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

fn cudaW2(gpa: std.mem.Allocator, e: *qeng.Engine, cache: *qeng.Cache, prompt: []const u32, max_new: usize) !Outcome {
    const ids = try gpa.alloc(u32, max_new);
    errdefer gpa.free(ids);
    var hash = std.crypto.hash.sha2.Sha256.init(.{});
    var previous = prompt[0];
    for (ids, 0..) |*id, step| {
        var window: [8]u32 = undefined;
        for (&window, 0..) |*token, i| token.* = if (i == 0) previous else prompt[(step + i) % prompt.len];
        const selected = @import("cuda_shapes.zig").useW2(e.mt2.w2, e.kv8, false, 8, 1, cache.paged != null, false, cache.len);
        if (cache.paged != null or selected != e.mt2.w2) return error.W2ShapeWasNotSelected;
        try e.forward(&.{.{ .cache = cache, .rows = 8 }}, &window, .logits);
        for (0..8) |row| hash.update(std.mem.sliceAsBytes(e.rowLogits(row)));
        id.* = try bf16Argmax(e.rowLogits(0));
        try cache.keep(e, &.{0});
        previous = id.*;
    }
    var digest: [32]u8 = undefined;
    hash.final(&digest);
    return .{ .ids = ids, .dispatch = try gpa.dupe(u8, if (e.mt2.w2) "native rows8 W2 whole,139264 cached" else "native rows8 ordinary whole,139264 cached"), .witness = std.fmt.bytesToHex(digest, .lower) };
}

fn runCuda(gpa: std.mem.Allocator, io: std.Io, name: []const u8, value: []const u8, checkpoint: []const u8, prompt: []const u8, max_new: usize) !Outcome {
    var driver = try cuda.Driver.open();
    defer driver.close();
    var ctx = try cuda.Context.init(&driver, 0);
    defer ctx.deinit();
    const is_mt2 = std.mem.eql(u8, name, "QWEN35_CUDA_MT2_DECODE_SHAPE");
    const is_w2 = std.mem.eql(u8, name, "TF_QWEN_DECODE_W2");
    const is_recurrent = std.mem.eql(u8, name, "QWEN35_CUDA_RECURRENT_GEOMETRY");
    const e = try qeng.Engine.init(gpa, io, &ctx, checkpoint, true, null, qeng.max_rows, null);
    defer e.deinit();
    const prompt_ids = try promptIds(gpa, prompt, 16, @intCast(e.g.vocab));
    defer gpa.free(prompt_ids);
    var cached: usize = 0;
    var dispatch: []const u8 = "qwen35.cuda.decode";
    if (is_w2) {
        if (!mt2.qualifies(e.g) or !e.kv8 or try ctx.capability() < 120) return error.W2RequiresDense27Fp8Sm120;
        if (!std.mem.eql(u8, value, "0") and !std.mem.eql(u8, value, "1")) return error.UnknownCudaValue;
        e.mt2.enabled = false;
        e.mt2.w2 = std.mem.eql(u8, value, "1");
        cached = 139264;
    } else if (is_mt2) {
        if (!mt2.qualifies(e.g) or !e.kv8) return error.Mt2RequiresDense27Fp8;
        const enabled = std.mem.eql(u8, value, "mt2");
        if (!enabled and !std.mem.eql(u8, value, "tile")) return error.UnknownCudaValue;
        e.mt2.enabled = enabled;
        e.mt2.w2 = false;
        cached = 8192;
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
        if (!recurrent.enabled(e)) return error.Dense27CheckpointRequired;
        dispatch = if (dense) "cuda_recurrent.Workspace.dense27" else "cuda_recurrent.overlay.generic";
    } else return error.UnsupportedCudaFamilySelector;
    const cap = cached + prompt_ids.len + max_new + 16;
    var cache = try qeng.Cache.init(gpa, e, cap);
    defer cache.deinit(gpa);
    if (is_recurrent and std.mem.eql(u8, value, "generic")) {
        if (cache.log_lease != null or cache.before_lease != null) return error.RecurrentCacheAlreadyUsed;
        const layout = @import("cuda_cache.zig").overlay(e);
        var block = try cuda.DeviceBuffer.alloc(e.d, layout.bytes);
        errdefer block.free();
        try block.fill8(0, e.stream.handle);
        try e.stream.synchronize();
        cache.owner.?.cap -= cache.scratch;
        cache.scratch = 0;
        cache.owner = null;
        cache.block = block;
        cache.log = .{ .d = e.d, .ptr = block.ptr, .len = e.g.logBytes(qeng.most_window), .borrowed = true };
        cache.before = .{ .d = e.d, .ptr = block.ptr + layout.before_at, .len = e.g.stateBytes(), .borrowed = true };
    }
    if (cached != 0) try cudaFill(e, &cache, prompt_ids, cached);
    if (is_w2) return cudaW2(gpa, e, &cache, prompt_ids, max_new);
    try e.forward(&.{.{ .cache = &cache, .rows = prompt_ids.len }}, prompt_ids, .logits);
    const ids = try cudaGenerate(gpa, e, &cache, max_new);
    return outcome(gpa, ids, dispatch);
}

fn shaderBundle() q35v.engine.ShaderBundle {
    return .{
        .ops = .{ .qmm_bf16 = &q35s.qmm_bf16, .qmm_q4_vec4 = &q35s.qmm_q4_vec4, .qmm_f32 = &q35s.qmm_f32, .qmm_q4_tile = &q35s.qmm_q4_tile, .qmm_q4_tile_rows = &q35s.qmm_q4_tile_rows, .qmm_q4_tile_f32 = &q35s.qmm_q4_tile_f32, .dequant_bf16 = &q35s.dequant_bf16, .gather_u32 = &q35s.gather_u32, .gather_u16 = &q35s.gather_u16, .cast_bf16_f32 = &q35s.cast_bf16_f32, .cast_f32_bf16 = &q35s.cast_f32_bf16, .copy_u32 = &q35s.copy_u32, .copy_u16 = &q35s.copy_u16, .copy_f32_bf16 = &q35s.copy_f32_bf16 },
        .norm = .{ .norm_bf16 = &q35s.norm_bf16, .norm_bf16_sg = &q35s.norm_bf16_sg, .add_bf16 = &q35s.add_bf16, .add_preserve_bf16 = &q35s.add_preserve_bf16, .swiglu_bf16 = &q35s.swiglu_bf16, .norm_f32 = &q35s.norm_f32, .norm_f32_sg = &q35s.norm_f32_sg, .norm_f32_in = &q35s.norm_f32_in, .norm_f32_in_sg = &q35s.norm_f32_in_sg, .norm_bf16_in = &q35s.norm_bf16_in, .norm_bf16_in_sg = &q35s.norm_bf16_in_sg, .add_f32 = &q35s.add_f32, .add_wide_bf16 = &q35s.add_wide_bf16, .add_bf16_f32 = &q35s.add_bf16_f32, .swiglu_f32 = &q35s.swiglu_f32 },
        .attention = .{ .rope_bf16 = &q35s.rope_bf16, .sdpa_rows_bf16 = &q35s.sdpa_rows_bf16, .gate_bf16 = &q35s.gate_bf16, .rope_f32 = &q35s.rope_f32, .rope_f32_kcache = &q35s.rope_f32_kcache, .sdpa_rows_f32q = &q35s.sdpa_rows_f32q, .gate_f32 = &q35s.gate_f32 },
        .gdn = .{ .conv_dw1d_bf16 = &q35s.conv_dw1d_bf16, .gdn_conv_decode_bf16 = &q35s.gdn_conv_decode_bf16, .gdn_split_bf16 = &q35s.gdn_split_bf16, .gdn_split_bf16_sg = vk.gdn.fold.bundleSplit(&q35s.gdn_split_bf16_sg, vk.gdn.fold.splitOptInProcess()), .prefill_recur_bf16 = &q35s.prefill_recur_bf16, .gated_delta_decode_bf16 = &q35s.gated_delta_decode_bf16, .fast_norm_gated_bf16 = &q35s.fast_norm_gated_bf16, .fast_norm_gated_bf16_sg = &q35s.fast_norm_gated_bf16_sg, .fast_norm_gated_f32_sg = &q35s.fast_norm_gated_f32_sg, .copy_u16 = &q35s.copy_u16, .conv_dw1d_f32 = &q35s.conv_dw1d_f32, .gdn_split_f32 = &q35s.gdn_split_f32, .gdn_split_f32_sg = vk.gdn.fold.bundleSplit(&q35s.gdn_split_f32_sg, vk.gdn.fold.splitOptInProcess()), .prefill_recur_f32 = &q35s.prefill_recur_f32, .fast_norm_gated_f32 = &q35s.fast_norm_gated_f32, .copy_u32 = &q35s.gdn_copy_u32 },
        .greedy = .{ .finite_logits = &q35s.finite_logits, .finite_logits_sg = vk.greedy.bundleScan(&q35s.finite_logits_sg, vk.greedy.scanOptInProcess()), .argreduce_chunk = &q35s.argreduce_chunk, .argreduce_chunk_sg = vk.greedy.bundleScan(&q35s.argreduce_chunk_sg, vk.greedy.argreduceOptInProcess()), .argreduce_combine = &q35s.argreduce_combine, .argreduce_combine_sg = vk.greedy.bundleScan(&q35s.argreduce_combine_sg, vk.greedy.argreduceOptInProcess()) },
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

fn runVulkan(gpa: std.mem.Allocator, io: std.Io, name: []const u8, value: []const u8, checkpoint: []const u8, prompt: []const u8, max_new: usize) !Outcome {
    const e = try q35v.engine.Engine.init(gpa, io, shaderBundle(), checkpoint, 256, 10_000 * std.time.ns_per_ms);
    defer e.deinit();
    const prompt_ids = try promptIds(gpa, prompt, 32 + max_new, q35v.config.vocab);
    defer gpa.free(prompt_ids);
    const teacher = std.mem.eql(u8, name, "QWEN35_VULKAN_ORACLE_MODE") and std.mem.eql(u8, value, "teacher-forced");
    const sequential = std.mem.eql(u8, name, "QWEN35_VULKAN_PREFILL_MODE") and std.mem.eql(u8, value, "sequential-prefill");
    var dispatch: []const u8 = "vulkan.greedy.argreduce";
    if (std.mem.eql(u8, name, "QWEN35_VULKAN_ACT_KIND")) {
        const kind: vk.tensor.Kind = if (std.mem.eql(u8, value, "f32")) .f32 else if (std.mem.eql(u8, value, "bf16")) .bf16 else return error.UnknownVulkanValue;
        return probe.project(gpa, e, kind, false, prompt, max_new);
    } else if (std.mem.eql(u8, name, "QWEN35_VULKAN_PROJECT_TILED")) {
        const tiled = std.mem.eql(u8, value, "projectTiled");
        if (!tiled and !std.mem.eql(u8, value, "project")) return error.UnknownVulkanValue;
        return probe.project(gpa, e, .bf16, tiled, prompt, max_new);
    } else if (std.mem.eql(u8, name, "QWEN35_VULKAN_PREFILL_MODE")) {
        if (!sequential and !std.mem.eql(u8, value, "whole")) return error.UnknownVulkanValue;
        dispatch = if (sequential) "vulkan.prefill(rowwise)+decode.argreduce" else "vulkan.prefill(chunk32)+decode.argreduce";
    } else if (std.mem.eql(u8, name, "QWEN35_VULKAN_ORACLE_MODE")) {
        if (!teacher and !std.mem.eql(u8, value, "greedy")) return error.UnknownVulkanValue;
        dispatch = if (teacher) "vulkan.reset+teacher_forced.draw" else "vulkan.greedy.free_running";
    } else return error.UnsupportedVulkanFamilySelector;
    const first = try gpa.alloc(u32, max_new);
    errdefer gpa.free(first);
    try vulkanGenerate(e, prompt_ids[0..32], prompt_ids[32..], sequential, false, first);
    var ids = first;
    if (teacher) {
        try e.reset();
        ids = try gpa.alloc(u32, max_new);
        errdefer gpa.free(ids);
        try vulkanGenerate(e, prompt_ids[0..32], first, sequential, true, ids);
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
        .metal => error.MetalFamilyUsesItsOwnRunner,
        .vulkan => runVulkan(gpa, io, name, raw, checkpoint, prompt, max_new),
        else => error.BackendHasNoQwenFamilyExecution,
    };
}
