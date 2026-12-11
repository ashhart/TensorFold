//! Qwen27 Metal selector arms owned by their family; the test root selects the backend.
const std = @import("std");
const generated = @import("forced_path_switches");
const mtl = @import("metal");
const q27model = @import("model.zig");
const q27round = @import("decode_round.zig");
const q27session = @import("session.zig");
const q27join = @import("attention_join.zig");
const q27simd = @import("simd_attention.zig");
const q27ane = @import("ane_mlp.zig");
pub const Outcome = struct { ids: []u32, dispatch: []u8 };
fn promptIds(gpa: std.mem.Allocator, text: []const u8, count: usize, vocab: u32) ![]u32 {
    if (text.len == 0 or count == 0 or vocab < 3) return error.InvalidPrompt;
    const ids = try gpa.alloc(u32, count);
    for (ids, 0..) |*id, i| id.* = 1 + @as(u32, @intCast((@as(usize, text[i % text.len]) + i * 17) % (vocab - 1)));
    return ids;
}

fn outcome(gpa: std.mem.Allocator, ids: []u32, dispatch: []const u8) !Outcome {
    errdefer gpa.free(ids);
    return .{ .ids = ids, .dispatch = try gpa.dupe(u8, dispatch) };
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

pub fn run(gpa: std.mem.Allocator, io: std.Io, selected_backend: generated.Backend, name: []const u8, value: ?[]const u8, checkpoint: []const u8, prompt: []const u8, max_new: usize) !Outcome {
    if (selected_backend != .metal) return error.WrongBackendDeviceBinary;
    return runMetal(gpa, io, name, value orelse return error.NullFamilyValue, checkpoint, prompt, max_new);
}
