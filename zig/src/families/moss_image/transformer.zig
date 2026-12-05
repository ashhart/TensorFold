//! MOSS-Image transformer schedule shared across CUDA and Metal bindings without touching buffers or devices.
const std = @import("std");
const cfg = @import("config.zig");
const host = @import("host.zig");

const H = cfg.hidden;
const F = cfg.ffn;

pub const Timing = struct { wall: f64, gpu: f64, host: f64 };
pub const Modulated = struct { scale: host.Vector, shift: host.Vector };

pub const Slot = enum {
    x,
    xn,
    qr,
    kr,
    vr,
    att,
    y,
    ug,
    ug_gate,
    ug_pair,
    s,
    lat,
    vel,
    ctx,
};

pub const Weight = union(enum) {
    block_q: usize,
    block_k: usize,
    block_v: usize,
    block_o: usize,
    block_up_gate: usize,
    block_down: usize,
    final_out,
};

pub const BiasedWeight = union(enum) {
    text_in,
    video_in,
    text_qkv: usize,
    text_proj: usize,
    text_up: usize,
    text_gate: usize,
    text_down: usize,
};

pub const NormWeight = union(enum) {
    block_norm1: usize,
    block_norm2: usize,
    text_norm1: usize,
    text_norm2: usize,
    final_norm,
};

pub fn validatePrompt(embeds_len: usize, max_text: usize) !usize {
    if (embeds_len == 0 or embeds_len % cfg.context != 0) return error.PromptRows;
    const T = embeds_len / cfg.context;
    if (T > max_text) return error.PromptTooLong;
    return T;
}

pub fn validateForward(R: usize, latents_len: usize, velocity_len: usize, skip: ?usize) !void {
    if (latents_len != R * cfg.channels or velocity_len != latents_len) return error.LatentRows;
    if (skip) |s| if (s >= cfg.layers) return error.BadSkipLayer;
}

pub fn validateSteps(
    R: usize,
    prompt_rows: usize,
    latents_len: usize,
    velocity_len: usize,
    skip: ?usize,
    inputs_len: usize,
    rows_len: usize,
) !usize {
    try validateForward(R, latents_len, velocity_len, skip);
    const N = R + prompt_rows;
    const kept: usize = cfg.layers - @as(usize, @intFromBool(skip != null));
    if (inputs_len != (kept + 1) * N * H or rows_len != inputs_len) return error.StreamRows;
    return kept;
}

/// One joint block over the image and prompt rows (`rows` in all), under the shared modulation.
pub fn block(b: anytype, layer: usize, rows: usize) !void {
    try b.norm(.{ .block_norm1 = layer }, rows, .{ .scale = .scale_a, .shift = .shift_a });
    try b.linear(.xn, .{ .block_q = layer }, .qr, rows, H, H);
    try b.linear(.xn, .{ .block_k = layer }, .kr, rows, H, H);
    try b.linear(.xn, .{ .block_v = layer }, .vr, rows, H, H);
    try b.jointAttend(layer, rows);
    try b.linear(.att, .{ .block_o = layer }, .y, rows, H, H);
    try b.gateAdd(rows, .gate_a);
    try b.norm(.{ .block_norm2 = layer }, rows, .{ .scale = .scale_f, .shift = .shift_f });
    try b.linear(.xn, .{ .block_up_gate = layer }, .ug, rows, 2 * F, H);
    try b.situ(.ug, .ug_pair, rows, 2 * F);
    try b.linear(.s, .{ .block_down = layer }, .y, rows, H, F);
    try b.gateAdd(rows, .gate_f);
}

/// One refiner block over the prompt's `rows` rows: plain norms and residuals, biased projections.
pub fn textBlock(b: anytype, layer: usize, rows: usize) !void {
    try b.norm(.{ .text_norm1 = layer }, rows, null);
    try b.linearBias(.xn, .{ .text_qkv = layer }, .ug, rows, 3 * H, H);
    try b.textAttend(layer, rows);
    try b.linearBias(.att, .{ .text_proj = layer }, .y, rows, H, H);
    try b.gateAdd(rows, .ones);
    try b.norm(.{ .text_norm2 = layer }, rows, null);
    try b.linearBias(.xn, .{ .text_up = layer }, .ug, rows, F, H);
    try b.linearBias(.xn, .{ .text_gate = layer }, .ug_gate, rows, F, H);
    try b.situ(.ug, .ug_gate, rows, F);
    try b.linearBias(.s, .{ .text_down = layer }, .y, rows, H, F);
    try b.gateAdd(rows, .ones);
}

pub fn promptPass(b: anytype, T: usize) !void {
    try b.linearBias(.ctx, .text_in, .x, T, H, cfg.context);
    for (0..cfg.text_layers) |i| try textBlock(b, i, T);
}

pub fn finalPass(b: anytype, R: usize) !void {
    try b.norm(.final_norm, R, .{ .scale = .scale_out, .shift = .shift_out });
    try b.linear(.xn, .final_out, .vel, R, cfg.channels, H);
}

pub fn forwardPass(b: anytype, R: usize, N: usize, skip: ?usize) !void {
    try b.linearBias(.lat, .video_in, .x, R, H, cfg.channels);
    for (0..cfg.layers) |i| if (skip != i) try block(b, i, N);
    try finalPass(b, R);
}

/// Each kept block run alone from `inputs`, recording `x` after step 0 and each block into `rows_out`.
pub fn stepsPass(b: anytype, R: usize, N: usize, skip: ?usize, inputs: []const u16, rows_out: []u16) !void {
    const kept: usize = cfg.layers - @as(usize, @intFromBool(skip != null));
    try b.beginStep();
    try b.linearBias(.lat, .video_in, .x, R, H, cfg.channels);
    try b.endStep();
    try b.saveStream(rows_out[0 .. N * H]);
    var k: usize = 0;
    for (0..cfg.layers) |i| if (skip != i) {
        try b.loadStream(inputs[k * N * H ..][0 .. N * H]);
        try b.beginStep();
        try block(b, i, N);
        try b.endStep();
        k += 1;
        try b.saveStream(rows_out[k * N * H ..][0 .. N * H]);
    };
    try b.loadStream(inputs[kept * N * H ..][0 .. N * H]);
    try b.beginStep();
    try finalPass(b, R);
    try b.endStep();
}
