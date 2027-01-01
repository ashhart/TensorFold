//! The common EXL3 prompt path, after @BobClawblaw's #976 design and MiaAI-Lab's transposed kernels.
const std = @import("std");
const builtin = @import("builtin");
const ex = @import("exl3_experts.zig");
const launch = @import("launch.zig");
const grouped = @import("grouped.zig");
const Module = @import("module.zig").Module;
const Function = @import("module.zig").Function;
const Stream = @import("stream.zig").Stream;
const fitq = @import("exl3.zig").fitq;

pub const tile = 64;
pub const mul1_tile = 32;
pub const Scratch = struct { xg: u64, xu: u64, xd: u64, rows: usize, slots: usize };
/// A group's verified half-bit width: its own field, else uniform_k2; 0 when unverified or the two disagree.
fn verified(group: u32, uniform: u32) u32 {
    if (group == 0) return uniform;
    return if (uniform == 0 or uniform == group) group else 0;
}
/// The verified widths of gate/up and of down (0: unverified); the prompt kernels take 6 (3 bits) and 8 (4 bits).
pub fn widths(l: ex.Layer) struct { gu: u32, d: u32 } {
    return .{ .gu = verified(l.uniform_k2_gu, l.uniform_k2), .d = verified(l.uniform_k2_d, l.uniform_k2) };
}
fn built(k2: u32) bool {
    return k2 == 6 or k2 == 8;
}
/// The mixed kernels' widths (Kernels.gateup_m and down_m): 2, 3 and 4 bits, a bit each in mixed_built.
const mixed_widths = [_]u5{ 4, 6, 8 };
const mixed_built: u32 = 1 << 4 | 1 << 6 | 1 << 8;
/// A projection's widths a launch each (mixed: Layer.mixed_gu or mixed_d) when not one verified width.
fn builtMixed(mask: u32) bool {
    return mask != 0 and mask & ~mixed_built == 0;
}
/// FITQ's layers: checked tables, 2 bits and 2.5, one input rotation for gate and up, unclamped bf16 activations.
fn fitqBuilt(l: ex.Layer, gu: u32, d: u32) bool {
    const checked = if (l.fitq) |t| t.fits(l, gu, d) else false;
    return checked and gu == fitq + 4 and d == fitq + 5 and l.shared_input and l.act_mode == 0 and !(l.limit > 0 and l.limit < std.math.inf(f32));
}
pub fn eligible(l: ex.Layer) bool {
    const w = widths(l);
    if (l.fitq != null and @min(w.gu, w.d) <= fitq) return false;
    if (@max(l.uniform_k2, l.uniform_k2_gu, l.uniform_k2_d) >= fitq and (l.codebook != .mul1 or l.mixed_gu | l.mixed_d != 0 or !fitqBuilt(l, w.gu, w.d))) return false;
    const gu = built(w.gu) or builtMixed(l.mixed_gu);
    const d = built(w.d) or builtMixed(l.mixed_d);
    const cb_ok = (l.codebook == .mcg and gu and d) or (l.codebook == .mul1 and ((w.gu == 8 and w.d == 8) or fitqBuilt(l, w.gu, w.d)));
    return cb_ok and l.gu_stride == 0 and l.dims > 0 and l.width > 0 and l.dims % 256 == 0 and l.width % 128 == 0 and (l.act_mode == 0 or l.act_mode == 1);
}
fn mul(a: usize, b: usize) !usize {
    return std.math.mul(usize, a, b) catch error.Exl3Shape;
}
fn add(a: usize, b: usize) !usize {
    return std.math.add(usize, a, b) catch error.Exl3Shape;
}
fn aligned(n: usize) !usize {
    return (try add(n, 255)) / 256 * 256;
}
fn sizes(l: ex.Layer, rows: usize, slots: usize) ![3]usize {
    if (!eligible(l) or rows == 0 or slots == 0 or slots > 32 or l.experts == 0 or l.experts > grouped.max_experts) return error.Exl3Shape;
    const pairs = try mul(rows, slots);
    if (pairs > std.math.maxInt(i32) or l.dims > std.math.maxInt(i32) or l.width > std.math.maxInt(i32)) return error.Exl3Shape;
    const rotated = try aligned(try mul(try mul(if (l.shared_input) rows else pairs, l.dims), 2));
    return .{ rotated, if (l.shared_input) 0 else rotated, try aligned(try mul(try mul(pairs, l.width), 2)) };
}
pub fn bytes(l: ex.Layer, rows: usize, slots: usize) !usize {
    const ns = try sizes(l, rows, slots);
    var sum: usize = 0;
    for (ns) |n| sum = try add(sum, n);
    return sum;
}
pub fn scratch(base: u64, l: ex.Layer, rows: usize, slots: usize) !Scratch {
    const ns = try sizes(l, rows, slots);
    const total = try bytes(l, rows, slots);
    _ = std.math.add(u64, base, total) catch return error.Exl3Shape;
    return .{ .xg = base, .xu = if (l.shared_input) base else base + ns[0], .xd = base + ns[0] + ns[1], .rows = rows, .slots = slots };
}
fn go(f: Function, s: Stream, grid: [3]usize, threads: u32, pdl: bool, values: anytype) !void {
    var args: launch.Args = .{};
    inline for (values) |v| args.add(v);
    try launch.launch(f, .{ .grid = .{ .x = @intCast(grid[0]), .y = @intCast(grid[1]), .z = @intCast(grid[2]) }, .block = .{ .x = threads }, .pdl = pdl }, s, &args);
}
fn i(n: usize) i32 {
    return @intCast(n);
}
pub const Kernels = struct {
    rotate: Function,
    rot_in_fused: ?Function = null,
    gateup: Function, // 4-bit mcg gate and up
    down: Function, // 4-bit mcg down
    gateup_mul1: ?Function = null, // 4-bit mul1 gate and up
    down_mul1: ?Function = null, // 4-bit mul1 down
    fitq: ?[3]Function = null, // FITQ's rotation, 2-bit gate and up, and 2.5-bit down
    gateup_k6: Function, // 3-bit gate and up, gateup's arguments
    down_k6: Function, // 3-bit down, down's arguments
    gateup_m: [3]Function, // mixed widths at 2, 3 and 4 bits: gateup's arguments, then the per-expert widths
    down_m: [3]Function,
    pub fn resolve(mod: Module) !Kernels {
        return .{
            .rotate = try mod.function("tf_exl3_prompt_rotate"),
            .rot_in_fused = try mod.function("tf_exl3_experts_rot_in_fused"),
            .gateup = try mod.function("tf_exl3_prompt_gu"),
            .down = try mod.function("tf_exl3_prompt_down"),
            .gateup_mul1 = try mod.function("tf_exl3_prompt_gu_mul1"),
            .down_mul1 = try mod.function("tf_exl3_prompt_down_mul1"),
            .fitq = .{ try mod.function("tf_exl3_prompt_rotate_fitq"), try mod.function("tf_exl3_prompt_gu_fitq"), try mod.function("tf_exl3_prompt_down_fitq") },
            .gateup_k6 = try mod.function("tf_exl3_prompt_gu_k6"),
            .down_k6 = try mod.function("tf_exl3_prompt_down_k6"),
            .gateup_m = .{ try mod.function("tf_exl3_prompt_gu_m4"), try mod.function("tf_exl3_prompt_gu_m6"), try mod.function("tf_exl3_prompt_gu_m8") },
            .down_m = .{ try mod.function("tf_exl3_prompt_down_m4"), try mod.function("tf_exl3_prompt_down_m6"), try mod.function("tf_exl3_prompt_down_m8") },
        };
    }
    /// `skip` is the shared expert's id, equal to the routed count; its output slot stays owned by the caller.
    pub fn run(k: Kernels, e: *const ex.Experts, router: grouped.Router, s: Stream, layer: ex.Layer, x: u64, stride: usize, picks: u64, rows: usize, sc: Scratch, p: grouped.Plan, y: u64, skip: ?usize) !void {
        const l = ex.bound(layer);
        if (!eligible(l) or rows == 0 or rows > sc.rows or stride < l.dims or stride > std.math.maxInt(i32)) return error.Exl3Shape;
        _ = try bytes(l, rows, sc.slots);
        if (skip) |id| if (id != l.experts or l.experts == grouped.max_experts) return error.Exl3Shape;
        const count = l.experts + @intFromBool(skip != null);
        const skip_id: i32 = if (skip) |id| i(id) else -1;
        const pairs = rows * sc.slots;
        const w = widths(l);
        const row_tile: usize = if (l.codebook == .mul1) mul1_tile else tile;
        const use_pdl = if (builtin.is_test) false else e.pdl;
        try router.route(s, picks, pairs, count, row_tile, p);
        if (l.shared_input) {
            try go(if (w.gu > fitq) k.fitq.?[0] else k.rotate, s, .{ rows, l.dims / 128, 1 }, 32, use_pdl, .{ x, i(stride), l.suh_g, sc.xg, i(l.dims) });
        } else if (l.dims % 1024 == 0 and stride % 4 == 0 and k.rot_in_fused != null) {
            var args: launch.Args = .{};
            inline for (.{ x, i(stride), @as(i32, @backingInt(ex.DType.bf16)), picks, l.suh_g, l.suh_u, sc.xg, sc.xu, i(l.dims), i(sc.slots), i(l.experts) }) |v| args.add(v);
            try launch.launch(k.rot_in_fused.?, .{ .grid = .{ .x = @intCast(pairs), .y = @intCast(l.dims / 1024), .z = 1 }, .block = .{ .x = 256 }, .pdl = use_pdl }, s, &args);
        } else {
            var args: launch.Args = .{};
            inline for (.{ x, i(stride), @as(i32, @backingInt(ex.DType.bf16)), picks, l.suh_g, l.suh_u, sc.xg, sc.xu, i(l.dims), i(sc.slots), i(l.experts) }) |v| args.add(v);
            try launch.launch(e.rot_in, .{ .grid = .{ .x = @intCast(pairs), .y = @intCast(l.dims / 128), .z = 2 }, .block = .{ .x = 32 }, .pdl = use_pdl }, s, &args);
        }
        const items = grouped.maxItems(pairs, count, row_tile);
        const gu = .{ sc.xg, sc.xu, l.gate, l.up, p.items, p.counts, p.members, l.svh_g, l.svh_u, l.suh_d, sc.xd, i(l.dims), i(l.width), i(if (l.shared_input) sc.slots else 1), l.limit, l.act_mode, skip_id };
        if (w.gu > fitq) {
            try go(k.fitq.?[1], s, .{ l.width / 128, items, 1 }, 256, use_pdl, gu ++ .{ l.gate_k2, l.up_k2 });
        } else if (l.codebook == .mul1) {
            try go(k.gateup_mul1.?, s, .{ l.width / 128, items, 1 }, 256, use_pdl, gu);
        } else if (built(w.gu)) {
            try go(if (w.gu == 6) k.gateup_k6 else k.gateup, s, .{ l.width / 128, items, 1 }, 256, use_pdl, gu);
        } else for (k.gateup_m, mixed_widths) |f, k2| { // a launch a width the layer has
            if (l.mixed_gu & @as(u32, 1) << k2 != 0) try go(f, s, .{ l.width / 128, items, 1 }, 256, use_pdl, gu ++ .{l.gate_k2});
        }
        const dn = .{ sc.xd, l.down, p.items, p.counts, p.members, l.svh_d, y, i(l.width), i(l.dims), skip_id };
        if (w.d > fitq) {
            try go(k.fitq.?[2], s, .{ l.dims / 256, items, 1 }, 256, use_pdl, dn ++ .{l.down_k2});
        } else if (l.codebook == .mul1) {
            try go(k.down_mul1.?, s, .{ l.dims / 256, items, 1 }, 256, use_pdl, dn);
        } else if (built(w.d)) {
            try go(if (w.d == 6) k.down_k6 else k.down, s, .{ l.dims / 256, items, 1 }, 256, use_pdl, dn);
        } else for (k.down_m, mixed_widths) |f, k2| {
            if (l.mixed_d & @as(u32, 1) << k2 != 0) try go(f, s, .{ l.dims / 256, items, 1 }, 256, use_pdl, dn ++ .{l.down_k2});
        }
    }
};

test "per-projection widths: the group fields, else uniform_k2, and a disagreement unverified" {
    var l: ex.Layer = .{ .gate = 0, .up = 0, .down = 0, .gate_k2 = 0, .up_k2 = 0, .down_k2 = 0, .suh_g = 0, .suh_u = 0, .svh_g = 0, .svh_u = 0, .suh_d = 0, .svh_d = 0, .experts = 9, .dims = 512, .width = 256, .codebook = .mcg, .uniform_k2 = 8 };
    try std.testing.expectEqual(@as(u32, 8), widths(l).gu);
    try std.testing.expectEqual(@as(u32, 8), widths(l).d);
    l.uniform_k2 = 0;
    l.uniform_k2_gu = 6;
    l.uniform_k2_d = 8;
    try std.testing.expectEqual(@as(u32, 6), widths(l).gu);
    try std.testing.expectEqual(@as(u32, 8), widths(l).d);
    try std.testing.expect(eligible(l));
    l.uniform_k2_d = 0;
    try std.testing.expectEqual(@as(u32, 0), widths(l).d);
    try std.testing.expect(!eligible(l));
    l.uniform_k2 = 8;
    l.uniform_k2_d = 0;
    try std.testing.expectEqual(@as(u32, 0), widths(l).gu); // gate/up 6 against every projection 8: unverified
    try std.testing.expect(!eligible(l));
    l.uniform_k2_gu = 8;
    try std.testing.expect(eligible(l));
}

test "mixed widths: 2, 3 and 4 bits an expert take a launch a width; a 5-bit expert or no mask does not" {
    var l: ex.Layer = .{ .gate = 0, .up = 0, .down = 0, .gate_k2 = 0, .up_k2 = 0, .down_k2 = 0, .suh_g = 0, .suh_u = 0, .svh_g = 0, .svh_u = 0, .suh_d = 0, .svh_d = 0, .experts = 9, .dims = 512, .width = 256, .codebook = .mcg };
    try std.testing.expect(!eligible(l));
    l.mixed_gu = 1 << 4 | 1 << 6;
    l.mixed_d = 1 << 4 | 1 << 6 | 1 << 8;
    try std.testing.expect(eligible(l));
    l.mixed_d |= 1 << 10;
    try std.testing.expect(!eligible(l));
    l.mixed_d = 0;
    l.uniform_k2_d = 6;
    try std.testing.expect(eligible(l)); // mixed gate and up, one verified down width
}

test "mul1 prompt eligibility admits uniform 4-bit and FITQ 2/2.5-bit layers and rejects other widths, mixed masks and 3inst" {
    var l: ex.Layer = .{ .gate = 0, .up = 0, .down = 0, .gate_k2 = 0, .up_k2 = 0, .down_k2 = 0, .suh_g = 0, .suh_u = 0, .svh_g = 0, .svh_u = 0, .suh_d = 0, .svh_d = 0, .experts = 9, .dims = 512, .width = 256, .codebook = .mul1, .uniform_k2 = 8 };
    try std.testing.expect(eligible(l));
    l.act_mode = 1;
    try std.testing.expect(eligible(l));
    l.act_mode = 2;
    try std.testing.expect(!eligible(l));
    l.act_mode = 0;
    l.uniform_k2 = 6;
    try std.testing.expect(!eligible(l));
    l.uniform_k2 = 0;
    l.uniform_k2_gu = 8;
    l.uniform_k2_d = 8;
    try std.testing.expect(eligible(l));
    l.uniform_k2_d = 6;
    try std.testing.expect(!eligible(l));
    l.uniform_k2_gu = fitq + 4; // FITQ: 2-bit gate and up sharing one rotation, 2.5-bit down
    l.uniform_k2_d = fitq + 5;
    try std.testing.expect(!eligible(l));
    l.shared_input = true;
    try std.testing.expect(!eligible(l)); // its tables unchecked
    l.fitq = try @import("fitq2_launch_test.zig").testTables(&l);
    try std.testing.expect(eligible(l));
    l.uniform_k2_d = fitq + 8;
    l.fitq = try @import("fitq2_launch_test.zig").testTables(&l);
    try std.testing.expect(!eligible(l));
    l.shared_input = false;
    l.uniform_k2_gu = 0;
    l.uniform_k2_d = 0;
    l.mixed_gu = 1 << 8;
    l.mixed_d = 1 << 8;
    try std.testing.expect(!eligible(l));
    l.mixed_gu = 0;
    l.mixed_d = 0;
    l.uniform_k2 = 8;
    l.codebook = .inst3;
    try std.testing.expect(!eligible(l));
}
