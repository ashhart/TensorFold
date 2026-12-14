//! Disaggregated CUDA stage forward helpers: boundary transfer, layer-20 KV capture, and CED replay boundary read.
const std = @import("std");
const cuda = @import("cuda");
const block_stage = @import("block_stage.zig");
const stage = @import("stage_range.zig");
const stage_cache = @import("stage_cache.zig");

pub const StageBuffers = struct {
    residual_in: []const u16 = &.{},
    premix_in: []const u32 = &.{},
    residual_out: []u16,
    premix_out: []u32,
};

pub const FrontOutput = struct {
    residual: []u16,
    premix: []u32,
    candidates: ?[]i32 = null,
};

pub fn checkStageBuffers(f: anytype, ids: []const u32, row: StageBuffers) !void {
    const rank = f.stage_rank orelse return error.WrongModelRange;
    if (ids.len == 0 or ids.len > f.planned_rows or ids.len > stage.max_window) return error.BadWindow;
    const words = ids.len * 20480;
    const coefficients = ids.len * 4;
    if (row.residual_out.len != words or row.premix_out.len != coefficients) return error.BadStageBuffers;
    if (rank == .spark_a) {
        if (row.residual_in.len != 0 or row.premix_in.len != 0) return error.BadStageBuffers;
    } else if (row.residual_in.len != words or row.premix_in.len != coefficients) return error.BadStageBuffers;
}

pub fn checkFrontOutput(f: anytype, ids: []const u32, out: FrontOutput) !void {
    if (!f.front_stage) return error.WrongModelRange;
    if (ids.len == 0 or ids.len > f.planned_rows or ids.len > stage.max_window) return error.BadWindow;
    if (out.residual.len != ids.len * 20480 or out.premix.len != ids.len * 4) return error.BadStageBuffers;
    if (out.candidates) |c| if (c.len != ids.len * f.cfg.candidate_blocks) return error.BadStageBuffers;
}

/// Capture this window before keeping it or reusing the slot on the next window.
pub fn stageCache(f: anytype, pool: []stage_cache.PoolRow, keys: []stage_cache.KeyRow) !void {
    if (f.stage_rank != .spark_b and !f.front_stage) return error.WrongModelRange;
    const pending = f.slot.pending orelse return error.BadWindow;
    if (pool.len != pending.n or keys.len != pending.n) return error.BadStageCacheShape;
    return stage_cache.capture(f.gpa, f.kv orelse return error.StageNeedsPagedKv, pending.start, pool, keys);
}

/// Capture an arbitrary committed or pending span of layer-20 KV + index rows (e.g. after CED prefill).
pub fn frontCache(f: anytype, first: u64, pool: []stage_cache.PoolRow, keys: []stage_cache.KeyRow) !void {
    if (!f.front_stage) return error.WrongModelRange;
    return stage_cache.capture(f.gpa, f.kv orelse return error.StageNeedsPagedKv, first, pool, keys);
}

/// Download the layer-32 boundary (and optional layer-20 candidates) left by finishPrompt() CED decoder replay.
pub fn frontReplayOutput(f: anytype, rows: u32, out: FrontOutput) !void {
    if (!f.front_stage) return error.WrongModelRange;
    if (rows == 0 or rows > stage.max_window) return error.BadWindow;
    if (out.residual.len != @as(usize, rows) * 20480 or out.premix.len != @as(usize, rows) * 4) return error.BadStageBuffers;
    if (out.candidates) |c| if (c.len != @as(usize, rows) * f.cfg.candidate_blocks) return error.BadStageBuffers;
    try f.runner.stream.synchronize();
    const x0 = f.runner.addressOf("w.x0") orelse return error.Unbound;
    const c1 = f.runner.addressOf("w.c1.pre") orelse return error.Unbound;
    try cuda.memory.download(f.runner.d, x0, std.mem.sliceAsBytes(out.residual));
    try cuda.memory.download(f.runner.d, c1, std.mem.sliceAsBytes(out.premix));
    if (out.candidates) |c| {
        const cand = f.runner.addressOf("w.cand") orelse return error.Unbound;
        try cuda.memory.download(f.runner.d, cand, std.mem.sliceAsBytes(c));
    }
}

pub fn downloadGraphedFront(f: anytype, fo: FrontOutput) !void {
    const g = f.graphed.?;
    const b = g.front_boundary orelse return error.WrongModelRange;
    try f.runner.stream.synchronize();
    try cuda.memory.download(f.runner.d, try f.runner.tensorAddr(b.residual), std.mem.sliceAsBytes(fo.residual));
    try cuda.memory.download(f.runner.d, try f.runner.tensorAddr(b.premix), std.mem.sliceAsBytes(fo.premix));
    if (fo.candidates) |c| {
        const ct = g.front_candidates orelse return error.WrongModelRange;
        try cuda.memory.download(f.runner.d, try f.runner.tensorAddr(ct), std.mem.sliceAsBytes(c));
    }
}

pub fn uploadStageInput(f: anytype, p: block_stage.StageWindow, row: StageBuffers) !void {
    if (p.input) |input| {
        try f.upload(try f.runner.tensorAddr(input.residual), std.mem.sliceAsBytes(row.residual_in));
        try f.upload(try f.runner.tensorAddr(input.premix), std.mem.sliceAsBytes(row.premix_in));
    }
}

pub fn downloadStageOutput(f: anytype, p: block_stage.StageWindow, row: ?StageBuffers, front_out: ?FrontOutput) !void {
    if (row) |r| {
        try f.runner.stream.synchronize();
        try cuda.memory.download(f.runner.d, try f.runner.tensorAddr(p.output.residual), std.mem.sliceAsBytes(r.residual_out));
        try cuda.memory.download(f.runner.d, try f.runner.tensorAddr(p.output.premix), std.mem.sliceAsBytes(r.premix_out));
    } else if (front_out) |fo| {
        try f.runner.stream.synchronize();
        try cuda.memory.download(f.runner.d, try f.runner.tensorAddr(p.output.residual), std.mem.sliceAsBytes(fo.residual));
        try cuda.memory.download(f.runner.d, try f.runner.tensorAddr(p.output.premix), std.mem.sliceAsBytes(fo.premix));
        if (fo.candidates) |c| {
            const ct = p.candidates orelse return error.WrongModelRange;
            try cuda.memory.download(f.runner.d, try f.runner.tensorAddr(ct), std.mem.sliceAsBytes(c));
        }
    }
}
