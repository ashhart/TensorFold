//! The prompt selector must preserve per-window picks and weights byte for byte on the same inputs.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const bits = @import("metal_glm_bits.zig");
const rig_ = @import("rig.zig");
const contract = @import("contract");
const c = contract.spec;
const g = contract.gates;
const route = tf.moe_route;
const E = 256;
const TOP = 8;
pub const Case = struct {
    control: bool,
    new: mtl.Pipeline,
    old: mtl.Pipeline,
    pub fn init(s: *bits.Suite, control: bool) !Case {
        const source = try route.source(s.a, .{ .hidden = 6144, .experts = E, .topk = TOP });
        defer s.a.free(source);
        const lib = try mtl.Library.fromSource(s.device, source, mtl.CompileOptions.mlx());
        defer lib.deinit();
        const new = try mtl.Pipeline.init(s.device, lib, route.prompt_select_name, false);
        errdefer new.deinit();
        return .{ .control = control, .new = new, .old = try mtl.Pipeline.init(s.device, lib, route.names[1], false) };
    }
    pub fn deinit(x: *Case) void {
        x.new.deinit();
        x.old.deinit();
    }
    pub fn name(control: bool) []const u8 {
        return if (control) "control: glm dsa prompt route shifted picks" else "glm dsa prompt route exact windows";
    }
    pub fn spec(x: *const Case) c.Spec {
        return bits.spec(name(x.control), "tf_route_select over each window of 16 rows", "Picks and F32 weights equal the predecessor, including ties and exceptional logits", &.{ .{ .rows = 1, .n = E, .k = 0 }, .{ .rows = 16, .n = E, .k = 0 }, .{ .rows = 17, .n = E, .k = 0 }, .{ .rows = 127, .n = E, .k = 0 }, .{ .rows = 128, .n = E, .k = 0 }, .{ .rows = 129, .n = E, .k = 0 }, .{ .rows = 4096, .n = E, .k = 0 } }, "Selection uses the predecessor's identical sigmoid, ordering and weight arithmetic");
    }
    pub fn layout(_: *const Case, s: c.Shape) ?bits.Layout {
        if (s.rows == 0 or s.rows > 4096 or s.n != E or s.k != 0) return null;
        var l: bits.Layout = .{};
        _ = l.add(.input, s.rows * E * 4, .f32);
        _ = l.add(.input, E * 4, .f32);
        _ = l.add(.output, s.rows * TOP * 4, .int);
        _ = l.add(.output, s.rows * TOP * 4, .f32);
        for ([_]usize{ 16 * TOP * 4, 16 * TOP * 16 * 4, 16, 16 * TOP * 4, 16 * TOP * 4, 16, 16 }) |n| _ = l.add(.scratch, n, .int);
        return l;
    }
    pub fn fill(_: *const Case, s: c.Shape, f: g.Fill, seed: u64, data: [][]u8) !void {
        var rng = std.Random.DefaultPrng.init(seed);
        const random = rng.random();
        for (std.mem.bytesAsSlice(f32, data[0]), 0..) |*v, i| v.* = if (f == .nonfinite and i % E == 0) std.math.nan(f32) else @as(f32, @floatFromInt(random.intRangeAtMost(i8, -8, 8))) / 4;
        for (std.mem.bytesAsSlice(f32, data[1]), 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 4)) / 32;
        _ = s;
    }
    pub fn encode(x: *const Case, e: mtl.ComputeEncoder, r: []const rig_.Ref, s: c.Shape, new: bool) void {
        if (new) {
            var picks = r[2];
            if (x.control) picks.off += 4;
            route.selectPrompt(e, x.new, r[0], r[1], 2.5, @intCast(s.rows), picks, r[3]);
        } else {
            var row: usize = 0;
            while (row < s.rows) : (row += 16) {
                const take = @min(16, s.rows - row);
                var logits = r[0];
                logits.off += row * E * 4;
                var picks = r[2];
                picks.off += row * TOP * 4;
                var weights = r[3];
                weights.off += row * TOP * 4;
                route.select(e, x.old, logits, r[1], 2.5, @intCast(take), .{ 0, E }, route.Outputs(rig_.Ref){ .pick = picks, .wts = weights, .ids = r[4], .members = r[5], .count = r[6], .mine = r[7], .theirs = r[8], .counts = r[9], .word = r[10] });
                e.barrier();
            }
        }
    }
};
pub fn collect(s: *bits.Suite, only: ?[]const u8) !void {
    for ([_]bool{ false, true }) |control| if (s.wanted(only, Case.name(control))) try s.add(Case, try Case.init(s, control));
}
