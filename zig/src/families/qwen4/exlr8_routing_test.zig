//! Compare routed core-decoded units with plain host MoE traversal, preserving every BF16 graph boundary.
const std = @import("std");
const ex = @import("core").exlr8;
const pack = @import("exlr8_pack.zig");
const Synthetic = @import("exlr8_test.zig").Synthetic;
const t = std.testing;
const a = t.allocator;
extern fn qwen4_exlr8_jobs_host([*]const pack.Descriptor, [*]const i32, [*]pack.Job, [*]pack.Job, [*]u32, [*]u32, [*]u32, u32) void;
extern fn qwen4_exlr8_route_host([*]const u16, [*]i32, [*]u16, u32) void;
extern fn qwen4_exlr8_plain_host([*]const f32, [*]const i32, [*]const u16, [*]u16, u32, u32) void;
extern fn qwen4_exlr8_selected_host([*]const f32, [*]const i32, [*]const u16, [*]u16, u32, u32) void;
const Dual = struct {
    experts: usize = 2,
    s: [2]Synthetic,
    pub fn half(s: *const Dual, _: usize, e: usize, p: ex.experts.Proj, u: usize) ex.experts.Half {
        return s.s[e].h[@backingInt(p)][u];
    }
    pub fn signs(s: *const Dual, _: usize) struct { input: []const i8, output: []const i8 } {
        return .{ .input = s.s[0].input, .output = s.s[0].output };
    }
};
test "Qwen4 EXLR8 experts: decoded mixed-width routed MoE equals plain host MoE at 1, 4 and 128 rows" {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const mem = arena.allocator();
    const s: Dual = .{ .s = .{ try Synthetic.init(mem, .pmcgx), try Synthetic.init(mem, .mul1) } };
    var weights_pack = try pack.Layer.init(a, &s, 0);
    defer weights_pack.deinit(a);
    const matrix = try mem.alloc(f32, 2 * 3 * 2048 * 512);
    for (0..2) |e| for (0..3) |p| for (0..4) |u| {
        const h = s.s[e].h[p][u];
        const decoded = try mem.alloc(f32, 2048 * 128);
        try ex.experts.decodeUnit(a, .{ .trellis = h }, decoded);
        const target = matrix[(e * 3 + p) * 2048 * 512 ..][0 .. 2048 * 512];
        if (p == 2) {
            for (0..2048) |r| @memcpy(target[r * 512 + u * 128 ..][0..128], decoded[r * 128 ..][0..128]);
        } else @memcpy(target[u * 128 * 2048 ..][0 .. 128 * 2048], decoded);
    };
    var descriptors: [256]pack.Descriptor = undefined;
    for (&descriptors, 0..) |*d, e| d.* = weights_pack.descriptors[e % 2];
    var caught = false;
    for ([_]usize{ 1, 4, 128 }) |rows| {
        var start: usize = 0;
        while (start < rows) : (start += @min(16, rows - start)) {
            const n: usize = @min(16, rows - start);
            const slots = n * 8;
            const ids = try mem.alloc(i32, slots);
            const weights = try mem.alloc(u16, slots);
            const logits = try mem.alloc(u16, n * 256);
            for (logits, 0..) |*v, i| {
                const row = i / 256 + start;
                const f: @TypeOf(@as(f32, 0)) = if (row % 4 == 0) 0 else @as(f32, @floatFromInt(@as(i32, @intCast((i * 73 + row * 13) % 97)) - 48)) / 8;
                v.* = @truncate(@as(u32, @bitCast(f)) >> 16);
            }
            qwen4_exlr8_route_host(logits.ptr, ids.ptr, weights.ptr, @intCast(n));
            const Ranked = struct {
                id: i32,
                v: f32,
                fn before(_: void, x: @This(), y: @This()) bool {
                    return x.v > y.v or (x.v == y.v and x.id < y.id);
                }
            };
            for (0..n) |r| {
                var ranked: [256]Ranked = undefined;
                for (&ranked, 0..) |*v, i| v.* = .{ .id = @intCast(i), .v = @bitCast(@as(u32, logits[r * 256 + i]) << 16) };
                std.mem.sort(Ranked, &ranked, {}, Ranked.before);
                for (0..8) |i| try t.expectEqual(ranked[i].id, ids[r * 8 + i]);
            }
            const gu = try mem.alloc(pack.Job, slots * 8);
            const down = try mem.alloc(pack.Job, slots * 16);
            const members = try mem.alloc(u32, slots * 2);
            const suh = try mem.alloc(u32, slots);
            const sv = try mem.alloc(u32, slots);
            qwen4_exlr8_jobs_host(&descriptors, ids.ptr, gu.ptr, down.ptr, members.ptr, suh.ptr, sv.ptr, @intCast(slots));
            const selected = try mem.alloc(i32, slots);
            for (selected, 0..) |*v, i| {
                v.* = if (gu[i * 8].base == weights_pack.descriptors[0].gu[0].base) 0 else 1;
                try t.expectEqual(@as(i32, @intCast(@mod(ids[i], 2))), v.*);
                try t.expectEqual(@as(u32, @intCast((i << 16) | i)), members[slots + i]);
            }
            const want = try mem.alloc(u16, n * 2048);
            const got = try mem.alloc(u16, want.len);
            qwen4_exlr8_plain_host(matrix.ptr, ids.ptr, weights.ptr, want.ptr, @intCast(n), @intCast(start));
            qwen4_exlr8_selected_host(matrix.ptr, selected.ptr, weights.ptr, got.ptr, @intCast(n), @intCast(start));
            try t.expectEqualSlices(u16, want, got);
            if (rows == 1) {
                selected[0] = 1 - selected[0];
                qwen4_exlr8_selected_host(matrix.ptr, selected.ptr, weights.ptr, got.ptr, @intCast(n), 0);
                caught = !std.mem.eql(u16, want, got);
            }
        }
    }
    try t.expect(caught);
}
