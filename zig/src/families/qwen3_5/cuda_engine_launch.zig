//! The engine's launch wrappers: the arena, scratch, plain and dependent launches, embed, argmax and norm.
const std = @import("std");
const cuda = @import("cuda");
const Round = @import("cuda_round.zig");
const scratch_memory = @import("cuda_scratch.zig");
const modelopt = @import("cuda_modelopt.zig");
const Engine = @import("cuda_engine.zig").Engine;
const aligned = scratch_memory.aligned;
const argmaxSlices = scratch_memory.argmaxSlices;
const params_at = Round.params_at;
const caches = @import("cuda_cache.zig");

/// A stream's device bytes at a `cap`-token window: recurrences, convolution tails, keys and values, taps, log.
pub fn streamBytes(e: *const Engine, cap: usize) usize {
    return e.streamBytesWithTaps(cap, e.n_taps);
}

/// The same allocation plan for a tap count known before `setTaps` mutates the engine.
pub fn streamBytesWithTaps(e: *const Engine, cap: usize, taps: usize) usize {
    return e.g.stateBytes() + caches.scratchBytes(e) + e.g.kvBytes(cap, e.kv8) + e.tapRows() * taps * e.g.hidden * 2 + caches.pendBytes(e.g);
}

/// A stream's tap ring: tapRows() rows of the tapped layers' residuals.
pub fn tapBytes(e: *const Engine) usize {
    return e.tapRows() * e.n_taps * e.g.hidden * 2;
}

/// The next `bytes` of the arena, 256-byte aligned.
pub fn alloc(e: *Engine, bytes: usize) !u64 {
    const at = aligned(e.arena_at);
    if (at + bytes > e.arena.len) return error.ArenaExhausted;
    e.arena_at = at + bytes;
    return e.arena.ptr + at;
}
pub fn scratch(e: *Engine, rows: usize, mode: scratch_memory.Mode) !usize {
    return scratch_memory.scratch(e, rows, mode);
}
pub fn ensureScratch(e: *Engine, rows: usize) !void {
    return scratch_memory.ensureScratch(e, rows);
}
pub fn run(e: *Engine, f: cuda.Function, grid: [3]usize, block: [3]usize, args: anytype) !void {
    if (@import("cuda_launch_trace.zig").active) |t| return t.note(.{ .launch = if (f.handle) |h| @intFromPtr(h) else 0 });
    var a: cuda.Args = .{};
    inline for (args) |v| a.add(v);
    const cfg: cuda.Config = .{ .grid = .{ .x = @intCast(grid[0]), .y = @intCast(grid[1]), .z = @intCast(grid[2]) }, .block = .{ .x = @intCast(block[0]), .y = @intCast(block[1]), .z = @intCast(block[2]) } };
    try cuda.launch.launch(f, cfg, e.stream, &a);
}

/// Glue with a qwen_pdl::enter() prologue runs dependent; FP8 RoPE has no prologue and stays plain.
pub fn runPdl(e: *Engine, f: cuda.Function, grid: [3]usize, block: [3]usize, args: anytype) !void {
    if (@import("cuda_launch_trace.zig").active) |t| return t.note(.{ .launch = if (f.handle) |h| @intFromPtr(h) else 0 });
    var a: cuda.Args = .{};
    inline for (args) |v| a.add(v);
    const base: cuda.Config = .{ .grid = .{ .x = @intCast(grid[0]), .y = @intCast(grid[1]), .z = @intCast(grid[2]) }, .block = .{ .x = @intCast(block[0]), .y = @intCast(block[1]), .z = @intCast(block[2]) } };
    const unsafe_rope8 = !@import("cuda_pdl.zig").rope8Safe(e.kv8, f, e.fp8.rope);
    const cfg = @import("cuda_pdl.zig").config(base, @import("cuda_pdl.zig").on() and !unsafe_rope8);
    try cuda.launch.launch(f, cfg, e.stream, &a);
}
pub fn promptAttention(e: *Engine, layer: usize, from: usize, end: usize) !void {
    if (@import("cuda_launch_trace.zig").active) |t| return t.note(.attn);
    return @import("cuda_prompt.zig").runFrom(e, layer, from, end);
}

/// Token rows of the embedding into `out` (rows, hidden) bf16, at the width its words are served.
pub fn embed(e: *Engine, ids: u64, out: u64, rows: usize, params: u64) !void {
    if (e.kit) |kit| return kit.b16.embedRows(e.stream, ids, e.embed_w, out, rows, e.g.hidden, params);
    if (e.g.tfq3 and e.embed_bits == 16) return e.tfq3.?.b16.embedRows(e.stream, ids, e.embed_w, out, rows, e.g.hidden, params);
    if (e.g.fitq and e.embed_bits == 16) return e.fitq.?.b16.embedRows(e.stream, ids, e.embed_w, out, rows, e.g.hidden, params);
    if (e.g.tfq5 and e.embed_bits == 16) return e.tfq5.?.b16.embedRows(e.stream, ids, e.embed_w, out, rows, e.g.hidden, params);
    if (e.embed_bits == 16) return modelopt.embed(e, ids, out, rows); // bf16 rows; padding rows' ids are zeroed
    const f = if (e.embed_bits == 8) e.fns.embed8 else e.fns.embed;
    try e.run(f, .{ rows, 1, 1 }, .{ 256, 1, 1 }, .{ ids, e.embed_w, e.embed_s, e.embed_b, out, @as(c_int, @intCast(e.g.hidden)), params });
}
/// Logits rows first..first + n's greedy tokens into toks: the highest logit, ties to the lower id.
pub fn argmax(e: *Engine, first: usize, n: usize, toks: u64) !void {
    if (n == 0) return;
    const slices = argmaxSlices(e.g.vocab);
    const pv = e.amax;
    const pi = e.amax + n * slices * 4;
    try e.run(e.fns.argmax_slices, .{ slices, n, 1 }, .{ 256, 1, 1 }, .{ e.logits + first * e.g.vocab * 2, @as(c_int, @intCast(e.g.vocab)), pv, pi });
    try e.run(e.fns.argmax_merge, .{ n, 1, 1 }, .{ 32, 1, 1 }, .{ pv, pi, @as(c_int, @intCast(slices)), toks + first * 4 });
}
pub fn norm(e: *Engine, residual: bool, w: u64, rows: usize) !void {
    if (@import("cuda_launch_trace.zig").active) |t| return t.note(.norm);
    try e.runPdl(if (e.g.bf16) e.fns.norm_shift else e.fns.norm, .{ rows, 1, 1 }, .{ 256, 1, 1 }, .{ e.h, if (residual) e.r else @as(u64, 0), w, e.x, e.g.eps, @as(c_int, @intCast(e.g.hidden)), e.tables.ptr + params_at, @import("cuda_lever7.zig").groupSums(e, false, rows) });
}
