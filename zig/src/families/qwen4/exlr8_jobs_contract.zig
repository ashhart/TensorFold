//! Integer selector contracts: exact templates, members and side-scale offsets at the serving window boundaries.
const std = @import("std");
const core = @import("core");
const pack = @import("exlr8_pack.zig");
pub const Job = pack.Job;
pub const Control = enum { production, wrong_selector };
pub const served = [_]core.contract.spec.Shape{ .{ .rows = 1, .n = 256, .k = 8 }, .{ .rows = 4, .n = 256, .k = 8 }, .{ .rows = 128, .n = 256, .k = 8 } };
pub const Fixture = struct {
    rows: usize,
    descriptors: []pack.Descriptor,
    picks: []i32,
    expected: []u8,
    lengths: [5]usize,
    pub fn init(a: std.mem.Allocator, rows: usize, seed: u64) !Fixture {
        const slots = rows * 8;
        const descriptors = try a.alloc(pack.Descriptor, 256);
        const picks = try a.alloc(i32, slots + 1);
        for (descriptors, 0..) |*d, e| {
            d.suh = @intCast(e * 512 + 17);
            d.sv = @intCast(e * 16 + 23);
            for (&d.gu, 0..) |*j, i| j.* = .{ .k = @intCast(0x80000000 + e * 16 + i), .blocks = 16, .base = @intCast(e * 192 + i * 16), .in_scale = @intCast(e * 144 + i), .out_scale = @intCast(0xffff0000 + i), .out_sign = 0xffffffff, .out_block = @intCast(e), .x_col = 0, .y_col = @intCast(i % 4 * 128) };
            for (&d.down, 0..) |*j, i| j.* = .{ .k = @intCast(e * 17 + 6), .blocks = 4, .base = @intCast(e * 192 + 128 + i * 4), .raw = 1, .y_col = @intCast(i * 128) };
        }
        for (picks, 0..) |*id, i| id.* = @intCast((i * 31 + seed % 256) % 256);
        const lengths: [5]usize = .{ slots * 8 * @sizeOf(pack.Job), slots * 16 * @sizeOf(pack.Job), slots * 2 * 4, slots * 4, slots * 4 };
        const gu = try a.alloc(pack.Job, slots * 8);
        const down = try a.alloc(pack.Job, slots * 16);
        const members = try a.alloc(u32, slots * 2);
        const suh = try a.alloc(u32, slots);
        const sv = try a.alloc(u32, slots);
        var start: usize = 0;
        while (start < rows) : (start += @min(16, rows - start)) {
            const n: usize = @min(16, rows - start);
            const at = start * 8;
            const count = n * 8;
            try pack.jobs(descriptors, picks[at..][0..count], n, gu[at * 8 ..][0 .. count * 8], down[at * 16 ..][0 .. count * 16], members[at * 2 ..][0 .. count * 2], suh[at..][0..count], sv[at..][0..count]);
        }
        const expected = try std.mem.concat(a, u8, &.{ std.mem.sliceAsBytes(gu), std.mem.sliceAsBytes(down), std.mem.sliceAsBytes(members), std.mem.sliceAsBytes(suh), std.mem.sliceAsBytes(sv) });
        return .{ .rows = rows, .descriptors = descriptors, .picks = picks, .expected = expected, .lengths = lengths };
    }
};
pub fn Case(comptime ct: type, comptime B: type) type {
    return struct {
        const Self = @This();
        const g = ct.gates;
        const c = ct.spec;
        a: std.mem.Allocator,
        rig: B.Rig,
        backend: B,
        control: Control = .production,
        arena: ?std.heap.ArenaAllocator = null,
        f: Fixture = undefined,
        label: [96]u8 = undefined,
        pub fn deinit(s: *Self) void {
            s.rig.deinit();
            if (s.arena) |*arena| arena.deinit();
        }
        fn depth(_: c.Shape) usize {
            return 0;
        }
        const vt = g.hooks(Self);
        pub fn kernel(s: *Self) g.Kernel {
            return .{ .ctx = s, .vt = &vt, .control = if (s.control == .production) null else .shapes, .spec = .{ .name = std.fmt.bufPrint(&s.label, "{s} Qwen4 EXLR8 jobs {t}", .{ B.name, s.control }) catch unreachable, .accum = .none, .depth = depth, .out = .raw, .nan = .{ .stated = "Integer template copies have no floating classes or sums; every output byte is exact" }, .served = &served, .tiles = .{ .{}, .{}, .{} } } };
        }
        pub fn prepare(s: *Self, shape: c.Shape, _: g.Fill, seed: u64) !bool {
            if (shape.rows == 0 or shape.rows > 128 or shape.n != 256 or shape.k != 8) return false;
            s.rig.reset();
            if (s.arena) |*arena| arena.deinit();
            s.arena = .init(s.a);
            s.f = try Fixture.init(s.arena.?.allocator(), shape.rows, seed);
            try s.backend.bind(&s.rig, s.f);
            return true;
        }
        pub fn run(s: *Self) !void {
            const before = try s.a.dupe(u8, try s.rig.inputBytes());
            defer s.a.free(before);
            for (0..5) |_| {
                try s.backend.launch(&s.rig, s.f, s.control);
                if (!try s.rig.intact()) return error.Qwen4Exlr8SelectorGuard;
                if (!std.mem.eql(u8, before, try s.rig.inputBytes())) return error.Qwen4Exlr8SelectorChangedInput;
                if (s.control == .production and !std.mem.eql(u8, s.f.expected, try s.rig.outputBytes())) return error.Qwen4Exlr8SelectorMismatch;
            }
        }
        pub fn count(s: *Self) usize {
            return s.f.expected.len;
        }
        pub fn reference(s: *Self, want: []f64, mag: []f64) !void {
            for (s.f.expected, want) |byte, *v| v.* = @floatFromInt(byte);
            @memset(mag, 0);
        }
        pub fn check(s: *Self, _: g.Gate) !?[]const u8 {
            if (!try s.rig.intact()) return "selector wrote outside a guarded payload";
            if (!std.mem.eql(u8, s.f.expected, try s.rig.outputBytes())) return "selected templates, row members or scale offsets differ";
            return null;
        }
    };
}
