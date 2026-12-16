//! A scalar host oracle on synthetic weights (no checkpoint tensors, no Metal) for Base and Instruct configs.
const std = @import("std");
const config = @import("config.zig");
const layer_plan = @import("plan.zig");
const loop_model = @import("loop_model.zig");

pub const base_eos = @import("base_eos.zig");
pub const base_eos_token = base_eos.base_eos_token;
pub const instruct_eos_token = base_eos.instruct_eos_token;
pub const visionAdmissionRefusal = base_eos.visionAdmissionRefusal;
pub const shouldStopOnToken = base_eos.shouldStopOnToken;

pub const ForwardFaults = struct {
    override_passes: ?u32 = null,
    override_logit_cap: ?f32 = null,
};

pub const ContractResult = struct {
    visit_count: u32,
    hidden: []f32,
    logits: []f32,
    argmax_token: u32,

    pub fn deinit(self: *ContractResult, a: std.mem.Allocator) void {
        a.free(self.hidden);
        a.free(self.logits);
    }
};

fn detWeight(seed: u64) f64 {
    var z = seed +% 0x9e3779b97f4a7c15;
    z = (z ^ (z >> 30)) *% 0xbf58476d1ce4e5b9;
    z = (z ^ (z >> 27)) *% 0x94d049bb133111eb;
    z = z ^ (z >> 31);
    const centered: i32 = @as(i32, @intCast(z & 0xFFFF)) - 32768;
    return loop_model.bf16(@as(f64, @floatFromInt(centered)) / 32768.0 * 0.25);
}

/// A scalar recurrence over synthetic weights, driven by the config's visits and caps; not the Metal forward.
pub fn evalSharedForwardContract(
    a: std.mem.Allocator,
    c: *const config.Config,
    token_id: u32,
    width: usize,
    vocab_slice: usize,
    faults: ForwardFaults,
) !ContractResult {
    var prec: [config.max_layers]layer_plan.Precision = undefined;
    for (0..c.text.layers) |i| prec[i] = if (i < 20) .nvfp4 else .mxfp8;
    var text = c.text;
    if (faults.override_passes) |p| {
        if (text.loop) |*lp| lp.passes = p;
    }
    const wp = try layer_plan.build(&text, prec[0..text.layers]);

    const state = try a.alloc(f64, width);
    defer a.free(state);
    const normed = try a.alloc(f64, width);
    defer a.free(normed);
    const scratch = try a.alloc(f64, width);
    defer a.free(scratch);
    const norm_w = try a.alloc(f64, width);
    defer a.free(norm_w);

    for (0..width) |j| {
        state[j] = detWeight(@as(u64, token_id) * 1009 + j);
        norm_w[j] = loop_model.bf16(0.9 + 0.1 * detWeight(5000 + j));
    }
    try loop_model.weightedRms(state, norm_w, text.eps, normed, scratch);
    @memcpy(state, normed);

    for (0..wp.n_visits) |v_idx| {
        const v = wp.visits[v_idx];
        const pass_u64: u64 = v.pass;
        const layer_u64: u64 = v.layer;
        const is_core = v.pass > 0;
        const global_bias: f64 = if (wp.at(v.layer).kind == .global) 0.125 else 0.0625;
        for (0..width) |j| {
            norm_w[j] = loop_model.bf16(0.95 + 0.05 * detWeight(layer_u64 * 7919 + j));
        }
        try loop_model.weightedRms(state, norm_w, text.eps, normed, scratch);

        const gate_scale: f64 = if (is_core) 1.0 / @as(f64, @floatFromInt(text.loop.?.gate_rank)) else 0.0;
        for (0..width) |j| {
            const attn_delta = detWeight(layer_u64 * 13001 + j * 17 + 3) * normed[j] + global_bias * normed[(j + 1) % width];
            const route_w = detWeight(layer_u64 * 21011 + j) * @as(f64, text.route_scale);
            const gate_val = std.math.tanh(route_w / @as(f64, text.gate_cap)) * @as(f64, text.gate_cap);
            const up_val = std.math.tanh(normed[j] / @as(f64, text.up_cap)) * @as(f64, text.up_cap);
            const ctrl = if (is_core) gate_scale * @as(f64, @floatFromInt(pass_u64 + 1)) * normed[j] else 0.0;
            state[j] = loop_model.bf16(state[j] + 0.02 * (attn_delta + 0.05 * gate_val * up_val + ctrl));
        }
    }

    for (0..width) |j| norm_w[j] = loop_model.bf16(1.0 + 0.05 * detWeight(99000 + j));
    try loop_model.weightedRms(state, norm_w, text.eps, normed, scratch);

    const hidden_out = try a.alloc(f32, width);
    errdefer a.free(hidden_out);
    for (0..width) |j| hidden_out[j] = @floatCast(normed[j]);

    const cap: f32 = faults.override_logit_cap orelse text.logit_cap;
    const logits = try a.alloc(f32, vocab_slice);
    errdefer a.free(logits);
    var best_idx: u32 = 0;
    var best_val: f32 = -std.math.inf(f32);
    for (0..vocab_slice) |row| {
        var acc: f32 = 0.0;
        for (0..width) |j| {
            const w_f32: f32 = @floatCast(detWeight(150000 + @as(u64, row) * 257 + j));
            acc += hidden_out[j] * w_f32;
        }
        const capped = std.math.tanh(acc / cap) * cap;
        logits[row] = capped;
        if (row == 0 or capped > best_val) {
            best_val = capped;
            best_idx = @intCast(row);
        }
    }

    return .{
        .visit_count = wp.n_visits,
        .hidden = hidden_out,
        .logits = logits,
        .argmax_token = best_idx,
    };
}
