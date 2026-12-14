//! The ANE share's pack and merge as registered contract cases over a backend's buffers and launches.
const std = @import("std");
pub const math = @import("ane_contract_math.zig");
const m = math;

/// The shapes a case serves: a partial last slice first (129), three slices (300), whole, one short and one row.
pub const served_rows = [_]usize{ 129, 300, 128, 127, 1 };

/// A backend gives `Rig`, `bind`, `launch`, `act` (pf_act on [rows][C] bf16) and `deinit`.
pub fn Case(comptime contract: type, comptime B: type) type {
    const c = contract.spec;
    const g = contract.gates;
    return struct {
        const Self = @This();
        a: std.mem.Allocator,
        rig: B.Rig,
        backend: B,
        variant: m.Variant,
        control: m.Control = .production,
        label: [160]u8 = undefined,
        served: [served_rows.len]c.Shape = undefined,
        arena: ?std.heap.ArenaAllocator = null,
        f: m.Fixture = undefined,

        pub fn deinit(s: *Self) void {
            s.rig.deinit();
            s.backend.deinit();
            if (s.arena) |*arena| arena.deinit();
        }
        fn depth(_: c.Shape) usize {
            return 0;
        }
        /// The pack's outputs are H x 128 planes (k 1); the merge's are LD-wide ACT rows of which it owns C (k).
        fn dims(v: m.Variant) [2]usize {
            return if (v.kind == .pack) .{ v.geometry.hidden, 1 } else .{ v.geometry.shared, v.geometry.columns };
        }
        pub fn kernel(s: *Self) g.Kernel {
            const v = s.variant;
            const d = dims(v);
            for (&s.served, served_rows) |*x, rows| x.* = .{ .rows = rows, .n = d[0], .k = d[1] };
            return .{ .ctx = s, .vt = &vt, .control = switch (s.control) {
                .production => null,
                .nan => .nonfinite,
                .input => .repeat,
                .tail => .shapes,
            }, .spec = .{
                .name = m.label(&s.label, v, s.control),
                .accum = .none,
                .depth = depth,
                .out = if (v.kind == .pack) .f16 else .bf16,
                .replaces = if (v.identical) m.replaced_text else null,
                .tiles = .{ .{ .size = m.width }, .{}, .{} },
                .served = &s.served,
                .sums = .{ .why = if (v.kind == .pack) "no sums: one bf16-to-fp16 conversion or a zero pad an output" else "no sums: silu of one gate times one up an output, bf16 twice" },
            } };
        }
        const vt = g.hooks(Self);
        pub fn prepare(s: *Self, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
            const d = dims(s.variant);
            if (shape.rows == 0 or shape.rows > m.max_rows or shape.n != d[0] or shape.k != d[1]) return false;
            s.rig.reset();
            if (s.arena) |*arena| arena.deinit();
            s.arena = .init(s.a);
            s.f = try m.Fixture.init(s.arena.?.allocator(), s.variant, shape.rows, fill == .nonfinite, seed);
            try s.backend.bind(&s.rig, s.f);
            return true;
        }
        pub fn count(s: *Self) usize {
            return s.f.count();
        }
        pub fn run(s: *Self) !void {
            try s.backend.launch(&s.rig, s.f, s.control);
        }
        pub fn reference(s: *Self, want: []f64, mag: []f64) !void {
            s.f.reference(want, mag);
        }
        pub fn bounds(s: *Self, want: []const f64, _: []const f64, allow: []f64) !void {
            s.f.allowance(want, allow);
        }
        /// pf_act run by the backend on the same bf16 operands, placed where the merge writes them.
        pub fn replaced(s: *Self) ![]const u8 {
            const a = s.arena.?.allocator();
            const n = s.f.rows * s.variant.geometry.columns;
            const buf = try a.alloc(u16, 3 * n + s.f.count());
            s.f.actInputs(buf[0..n], buf[n .. 2 * n]);
            try s.backend.act(&s.rig, buf[0..n], buf[n .. 2 * n], buf[2 * n .. 3 * n]);
            s.f.image(buf[2 * n .. 3 * n], buf[3 * n ..]);
            return std.mem.sliceAsBytes(buf[3 * n ..]);
        }
    };
}
