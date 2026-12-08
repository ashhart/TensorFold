//! The CUDA engines whose own family module opens them, before the registration table is consulted.
const std = @import("std");
const api = @import("engine_api");
const refusals = @import("cuda_refusal.zig");
const Allocator = std.mem.Allocator;

/// `opened`: a family outside the table answered (null: refused, `problem` set); `not_mine`: the table decides.
pub const Answer = union(enum) { not_mine, opened: ?api.Opened };

/// Whether `o` routes to the Qwen4 CUDA engine (dense Qwen4 or a TFQ/EXL3/EXLR8 qwen4_exp pack).
pub fn isQwen4(a: Allocator, io: std.Io, o: api.Open) bool {
    const qwen4 = @import("qwen4").family;
    const tfp6 = std.mem.eql(u8, o.model_type, "qwen4_exp") and qwen4.cuda_tfq6_pack.marked(io, o.dir);
    return std.mem.eql(u8, o.model_type, "qwen4") or std.mem.eql(u8, o.model_type, "qwen4_text") or
        tfp6 or qwen4.exl3_checkpoint.matches(a, io, o.dir, o.model_type) or qwen4.moe_quant.matches(a, io, o.dir, o.model_type) or qwen4.exlr8_release.matches(io, o.dir, o.model_type);
}

/// Whether `special` opens `o` outside the CUDA registry table (so registry default-spill must not apply).
pub fn isSpecial(a: Allocator, io: std.Io, o: api.Open) bool {
    return std.mem.eql(u8, o.model_type, "fish_omni") or std.mem.eql(u8, o.model_type, "zonos3") or
        isQwen4(a, io, o) or std.mem.eql(u8, o.model_type, @import("lfm2.zig").family.model_type);
}

/// Drama's, ZONOS3's, Qwen4's and LFM2's own engines, by the model type each serves.
pub fn special(a: Allocator, gpa: Allocator, io: std.Io, o: api.Open, problem: *[]const u8) !Answer {
    if (std.mem.eql(u8, o.model_type, "fish_omni")) return .{ .opened = try @import("drama_open.zig").open(a, gpa, io, o, problem) };
    if (std.mem.eql(u8, o.model_type, "zonos3")) return .{ .opened = try @import("zonos_open.zig").open(a, gpa, io, o, problem) };
    if (isQwen4(gpa, io, o))
        return .{ .opened = try @import("qwen4_cuda.zig").open(a, gpa, io, o, problem) };
    const lfm2 = @import("lfm2.zig");
    if (!std.mem.eql(u8, o.model_type, lfm2.family.model_type)) return .not_mine;
    if (refusals.lfm2(o)) |why| {
        problem.* = why;
        return .{ .opened = null };
    }
    return .{ .opened = try lfm2.open(a, gpa, io, o, problem) };
}

/// A family that names its `ranks` (--tp) opens only at them; another family of its model_type takes the rest.
pub fn ranked(comptime F: type, o: api.Open) bool {
    return !@hasDecl(F, "ranks") or o.tp == F.ranks;
}

test "a family that names its ranks opens only at them; one that names none at any" {
    const Two = struct {
        pub const ranks: u32 = 2;
    };
    const Any = struct {};
    try std.testing.expect(ranked(Two, .{ .dir = "d", .model_type = "m", .tp = 2 }));
    try std.testing.expect(!ranked(Two, .{ .dir = "d", .model_type = "m" }));
    try std.testing.expect(ranked(Any, .{ .dir = "d", .model_type = "m", .tp = 2 }));
    try std.testing.expect(ranked(Any, .{ .dir = "d", .model_type = "m" }));
}

/// Whether `model_type` is one of the families above, which `special` opens before the registration table decides.
pub fn specialType(model_type: []const u8) bool {
    const lfm2 = @import("lfm2.zig");
    return std.mem.eql(u8, model_type, "fish_omni") or std.mem.eql(u8, model_type, "zonos3") or
        std.mem.eql(u8, model_type, "qwen4") or std.mem.eql(u8, model_type, "qwen4_text") or
        std.mem.eql(u8, model_type, lfm2.family.model_type);
}

test "isSpecial claims qwen4_exp TFQ6 and EXLR8 packs without claiming plain qwen4_exp" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", std.testing.allocator);
    defer std.testing.allocator.free(dir);
    try std.testing.expect(!isSpecial(std.testing.allocator, io, .{ .dir = dir, .model_type = "qwen4_exp" }));
    try tmp.dir.writeFile(io, .{ .sub_path = "moe_L00.tffp6", .data = "x" });
    try std.testing.expect(isSpecial(std.testing.allocator, io, .{ .dir = dir, .model_type = "qwen4_exp" }));
    try tmp.dir.deleteFile(io, "moe_L00.tffp6");
    try std.testing.expect(!isSpecial(std.testing.allocator, io, .{ .dir = dir, .model_type = "qwen4_exp" }));
    try tmp.dir.createDirPath(io, "dense");
    try tmp.dir.writeFile(io, .{ .sub_path = "dense/exlr8-vocab.safetensors", .data = "x" });
    try std.testing.expect(isSpecial(std.testing.allocator, io, .{ .dir = dir, .model_type = "qwen4_exp" }));
}
