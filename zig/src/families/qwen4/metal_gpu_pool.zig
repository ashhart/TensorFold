//! The bounded expert caches' admission, loading and idle calls; those that take `g` are metal_gpu.zig's methods.
const std = @import("std");
const admission = @import("native_admission.zig");
const cfg = @import("config.zig");
const nvfp4 = @import("metal_nvfp4_pool.zig");
const Reader = @import("reader.zig").Reader;

pub fn suspendExl3Lru(g: anytype) !void {
    if (comptime @FieldType(@TypeOf(g.*), "exl3") == ?void) return;
    const v = if (g.exl3) |*x| x else return;
    if (!v.isStreaming()) return;
    try g.backend.drain();
    try v.suspendCache(g.backend);
}
pub fn resumeExl3Lru(g: anytype) !void {
    if (comptime @FieldType(@TypeOf(g.*), "exl3") == ?void) return;
    const v = if (g.exl3) |*x| x else return;
    if (!v.isStreaming()) return;
    try g.backend.drain();
    try v.resumeCache(g.backend.device, g.backend);
}

/// The pool holds only the checkpoint's own NVFP4 experts, routed once a layer: other experts beside it are refused.
pub fn expertPoolAlone(io: std.Io, dir: []const u8, other_experts: bool, cascade: bool, p: *cfg.Problem) !void {
    if (cascade) return p.reject("expert_cache_bytes: hc_cascade routes outside the NVFP4 expert pool");
    if (other_experts or @import("moe_quant.zig").hasPack(io, dir)) return p.reject("expert_cache_bytes: this folder serves packed experts, which have no byte limit");
}
/// maxInt(u64): what the budget leaves and a `longest` buffer holds, or one pass's experts for a named refusal.
pub fn resolveLimit(c: *const cfg.Config, base: u64, longest: u64, o: admission.Options, embedding: @import("input_embedding.zig").Bytes, p: *cfg.Problem) !u64 {
    if (o.expert_cache_bytes != std.math.maxInt(u64)) return o.expert_cache_bytes;
    const slack = try @import("metal_exl3_lru_layout.zig").budgetSlack(c, .metal, base, o, embedding, p);
    const rows = try admission.maxBatchRows(o);
    return @max(@min(slack, try nvfp4.most(c, rows, longest)), try nvfp4.least(c, rows));
}
/// The pool's limit, or 0 where it stays out: no option set, or no NVFP4 experts of the checkpoint's own.
pub fn expertPoolLimit(reader: *const Reader, c: *const cfg.Config, io: std.Io, dir: []const u8, other_experts: bool, cascade: bool, base: u64, longest: u64, o: admission.Options, embedding: @import("input_embedding.zig").Bytes, p: *cfg.Problem) !u64 {
    if (o.expert_cache_bytes == 0 or !nvfp4.matches(reader)) return 0;
    try expertPoolAlone(io, dir, other_experts, cascade, p);
    const limit = try resolveLimit(c, base, longest, o, embedding, p);
    try nvfp4.fits(c, try admission.maxBatchRows(o), limit, longest, p);
    return limit;
}
pub fn expertPoolBytes(c: *const cfg.Config, rows: usize, limit: u64, p: *cfg.Problem) !usize {
    return nvfp4.bytes(c, rows, limit, p);
}
pub fn loadExpertPool(g: anytype, a: std.mem.Allocator, reader: *Reader, rows: usize, limit: u64, p: *cfg.Problem) !void {
    const Pool = @typeInfo(@FieldType(@TypeOf(g.*), "nvfp4_pool")).optional.child;
    g.nvfp4_pool = if (Pool == void) return error.Qwen4RoutedLayer else try Pool.load(a, reader, g, rows, limit, p);
}
