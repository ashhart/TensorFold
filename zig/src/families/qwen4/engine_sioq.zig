//! SiOQ v0.9.8 planning and load-path helpers for Qwen4 Engine.open.
const std = @import("std");
const cfg = @import("config.zig");
const admission = @import("native_admission.zig");

pub fn totalBytes(
    c: *const cfg.Config,
    o: admission.Options,
    bytes: u64,
    expert_bytes: usize,
    sioq_hi_idx: anytype,
    use_sioq_pop25: bool,
) !usize {
    const sioq_hi_bytes: usize = if (sioq_hi_idx) |idx| @intCast(idx.file_bytes) else 0;
    if (sioq_hi_idx != null and sioq_hi_idx.?.is_unified and use_sioq_pop25) {
        const moe_scratch = try @import("metal_sioq_pop25_moe.zig").scratchBytes(c, try admission.maxBatchRows(o));
        return std.math.add(usize, try std.math.add(usize, @intCast(bytes), sioq_hi_bytes), moe_scratch);
    }
    return std.math.add(usize, try std.math.add(usize, @intCast(bytes), expert_bytes), sioq_hi_bytes);
}

pub fn logReplaced(sioq_hi_idx: anytype) void {
    if (sioq_hi_idx) |idx| {
        std.log.info("qwen4: zero-copy SiOQ Family H replaced {d} dense matrices ({d:.2} GiB mmap, 0 B BF16 duplicate VRAM)", .{
            idx.by_stem.count(),
            @as(f64, @floatFromInt(idx.file_bytes)) / (1024.0 * 1024.0 * 1024.0),
        });
    }
}

pub fn usesPop25(comptime G: type, a: std.mem.Allocator, io: std.Io, dir: []const u8, c: *const cfg.Config, fitq_marked: bool, use_exl3: bool) bool {
    return if (@hasDecl(G, "usesSioqPop25")) !fitq_marked and !use_exl3 and c.experts > 0 and G.usesSioqPop25(a, io, dir) else false;
}

pub fn usesHi(comptime G: type, a: std.mem.Allocator, io: std.Io, dir: []const u8, use_exl3: bool) bool {
    return if (@hasDecl(G, "usesSioqHi")) !use_exl3 and G.usesSioqHi(a, io, dir) else false;
}

pub fn usesCuda(comptime G: type, a: std.mem.Allocator, io: std.Io, dir: []const u8, reader: anytype, use_exl3: bool) bool {
    return if (@hasDecl(G, "usesSioq")) !use_exl3 and reader.isSioq() and G.usesSioq(a, io, dir) else false;
}

pub fn loadHi(comptime G: type, gpu: *G, a: std.mem.Allocator, dir: []const u8, rows: usize, p: *cfg.Problem, active: bool, use_fitq: bool) !void {
    if (active and !use_fitq) {
        if (@hasDecl(G, "loadSioqHi")) try gpu.loadSioqHi(a, dir, rows, p);
    }
}

pub fn loadMoe(comptime G: type, e: anytype, a: std.mem.Allocator, io: std.Io, dir: []const u8, use_fitq: bool, use_cuda_sioq: bool, use_exl3: bool, effective_cache_bytes: u64, use_sioq_pop25: bool, use_tfp6: bool, units: anytype, use_safetensors_moe: bool, use_bf16_moe: bool, bytes: u64, o: admission.Options, p: *cfg.Problem) !void {
    if (use_fitq and @hasDecl(G, "loadFitq")) {
        try e.gpu.loadFitq(a, &e.reader, e.plan.rows, p);
    } else if (use_cuda_sioq) {
        if (@hasDecl(G, "loadSioq")) try e.gpu.loadSioq(a, &e.reader.sioq.?, e.plan.rows, p);
    } else if (use_exl3) {
        if (effective_cache_bytes > 0 and @hasDecl(G, "loadExl3Budgeted")) {
            try e.gpu.loadExl3Budgeted(a, &e.reader, &e.weights.matrices, e.plan.rows, effective_cache_bytes, p);
        } else if (@hasDecl(G, "loadExl3")) {
            try e.gpu.loadExl3(a, &e.reader, &e.weights.matrices, e.plan.rows, p);
        } else return error.Qwen4RoutedLayer;
        if (!e.reader.isSioq()) @import("load_cache.zig").release(&e.reader.checkpoint, &e.model);
    } else if (e.c.experts > 0) {
        if (use_sioq_pop25) {
            if (!@hasDecl(G, "loadSioqPop25")) return error.Qwen4RoutedLayer;
            try e.gpu.loadSioqPop25(a, dir, e.plan.rows, p);
        } else if (use_tfp6) {
            if (!@hasDecl(G, "loadTfp6")) return error.Qwen4RoutedLayer;
            try e.gpu.loadTfp6(a, io, dir, e.plan.rows, @intCast(e.plan.weights - bytes), p);
        } else if (units.*) |*s| {
            if (!@hasDecl(G, "loadExlr8")) return error.Qwen4RoutedLayer;
            try e.gpu.loadExlr8(a, s);
        } else if (use_safetensors_moe) {
            if (!@hasDecl(G, "loadSafetensorsMoe")) return error.Qwen4RoutedLayer;
            try e.gpu.loadSafetensorsMoe(a, &e.reader, e.plan.rows, o.decision_only, p);
            if (G.kind == .cuda and !e.reader.isSioq()) @import("load_cache.zig").release(&e.reader.checkpoint, &e.model);
        } else if (use_bf16_moe) {
            if (!@hasDecl(G, "loadBf16Moe")) return error.Qwen4RoutedLayer;
            try e.gpu.loadBf16Moe(a, &e.reader, p);
        } else if (@hasDecl(G, "loadExperts")) {
            try e.gpu.loadExperts(a, io, dir, e.plan.rows, p);
        } else return error.Qwen4RoutedLayer;
    }
}
