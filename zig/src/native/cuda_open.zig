//! The CUDA engines whose own family module opens them, before the registration table is consulted.
const std = @import("std");
const api = @import("engine_api");
const refusals = @import("cuda_refusal.zig");
const Allocator = std.mem.Allocator;

/// `opened`: a family outside the table answered (null: refused, `problem` set); `not_mine`: the table decides.
pub const Answer = union(enum) { not_mine, opened: ?api.Opened };

/// Drama's, ZONOS3's, Qwen4's and LFM2's own engines, by the model type each serves.
pub fn special(a: Allocator, gpa: Allocator, io: std.Io, o: api.Open, problem: *[]const u8) !Answer {
    if (std.mem.eql(u8, o.model_type, "fish_omni")) return .{ .opened = try @import("drama_open.zig").open(a, gpa, io, o, problem) };
    if (std.mem.eql(u8, o.model_type, "zonos3")) return .{ .opened = try @import("zonos_open.zig").open(a, gpa, io, o, problem) };
    if (std.mem.eql(u8, o.model_type, "qwen4") or std.mem.eql(u8, o.model_type, "qwen4_text")) return .{ .opened = try @import("qwen4_cuda.zig").open(a, gpa, io, o, problem) };
    const lfm2 = @import("lfm2.zig");
    if (!std.mem.eql(u8, o.model_type, lfm2.family.model_type)) return .not_mine;
    if (refusals.lfm2(o)) |why| {
        problem.* = why;
        return .{ .opened = null };
    }
    return .{ .opened = try lfm2.open(a, gpa, io, o, problem) };
}

/// True when `o.model_type` is Flash Next (`qwen4_exp`/`qwen4_moe`) and `config.json` names Qwen4-35B-A3B (`hidden_size == 2048`).
pub fn isFlashNext35b(a: Allocator, io: std.Io, model_type: []const u8, dir: []const u8) bool {
    if (!std.mem.eql(u8, model_type, "qwen4_exp") and !std.mem.eql(u8, model_type, "qwen4_moe")) return false;
    const path = std.fs.path.join(a, &.{ dir, "config.json" }) catch return false;
    defer a.free(path);
    const bytes = std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(1 << 24)) catch return false;
    defer a.free(bytes);
    const parsed = std.json.parseFromSlice(std.json.Value, a, bytes, .{}) catch return false;
    defer parsed.deinit();
    if (parsed.value != .object) return false;
    const root = parsed.value.object;
    const text = if (root.get("text_config")) |v| (if (v == .object) v.object else root) else root;
    const h = text.get("hidden_size") orelse return false;
    return h == .integer and h.integer == 2048;
}
