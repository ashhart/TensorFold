//! Both backend runners require every new lookup and activation specialization to equal the ordered host bits.
const std = @import("std");
const data = @import("exlr8_contract_data.zig");
const bf = @import("bf16_round");
pub const Kind = data.Kind;
pub const Data = data.Data;
pub fn Context(comptime contract: type, comptime Backend: type) type {
    return struct {
        const Self = @This();
        const c = contract.spec;
        const g = contract.gates;
        const vtable = g.hooks(Self);
        const max_rows = if (@hasDecl(Backend, "max_rows")) Backend.max_rows else 128;
        const shape_count = if (max_rows == 512) 4 else 3;
        rig: Backend,
        kind: Kind,
        name: []const u8,
        control: bool = false,
        fixture: ?Data = null,
        shapes: [shape_count]c.Shape,
        pub fn init(rig: Backend, kind: Kind, name: []const u8, control: bool) Self {
            var shapes: [shape_count]c.Shape = undefined;
            const row_counts: []const usize = if (max_rows == 512) &.{ 1, 17, 128, 512 } else &.{ 1, 17, 128 };
            for (&shapes, row_counts) |*s, r| s.* = .{ .rows = r, .n = Data.width(kind), .k = if (kind == .lookup) 128 else if (kind == .inputs) 256 else 1 };
            return .{ .rig = rig, .kind = kind, .name = name, .control = control, .shapes = shapes };
        }
        fn depth(s: c.Shape) usize {
            return if (s.k == 256) 10 else s.k + 8;
        }
        pub fn kernel(s: *Self) g.Kernel {
            return .{ .ctx = s, .vt = &vtable, .control = if (s.control) .shapes else null, .spec = .{
                .name = s.name,
                .accum = if (s.kind == .lookup or s.kind == .inputs) .f32 else .none,
                .depth = depth,
                .ops = 8,
                .mids = if (s.kind == .inputs) 6 else if (s.kind == .geglu) 7 else 0,
                .out = if (s.kind == .lookup) .f32 else .bf16,
                .replaces = "EXLR8 core reconstruction and trained Gemma host steps",
                .served = &s.shapes,
                .sums = .{ .f16 = if (s.kind == .inputs) 20 else 4, .bf16 = if (s.kind == .inputs) 0 else 4, .exact = s.kind == .inputs, .why = "FP32 decoding is checked bitwise; BF16 norm scale cancels as in the existing per-layer contract" },
            } };
        }
        pub fn prepare(s: *Self, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
            if (shape.rows == 0 or shape.rows > max_rows or shape.n != Data.width(s.kind) or shape.k != s.shapes[0].k) return false;
            s.rig.reset();
            if (s.fixture) |*f| f.deinit();
            s.fixture = null;
            s.fixture = try Data.init(s.rig.a, s.kind, shape.rows, seed, fill == .nonfinite, fill == .stress);
            try s.rig.prepare(&s.fixture.?);
            return true;
        }
        pub fn run(s: *Self) !void {
            try s.rig.run(&s.fixture.?, s.control);
        }
        pub fn count(s: *Self) usize {
            return s.fixture.?.expected.len;
        }
        pub fn reference(s: *Self, want: []f64, mag: []f64) !void {
            const d = s.fixture.?;
            if (s.kind == .lookup) {
                for (want, mag, 0..) |*v, *m, i| {
                    var terms: [128]f64 = undefined;
                    try d.terms(i, &terms);
                    v.* = 0;
                    m.* = 0;
                    for (terms) |t| {
                        v.* += t;
                        m.* += @abs(t);
                    }
                    if (!std.math.isFinite(d.expected[i])) v.* = d.expected[i];
                }
            } else if (s.kind == .inputs) try s.points(null, .sequential, want, mag) else {
                const round = bf.bf16;
                for (want, mag, 0..) |*v, *m, i| {
                    if (s.kind == .embed) v.* = round(@as(f64, bf.value(d.p[d.ids[i / 2560] * 2560 + i % 2560])) * @as(f64, Data.embedScale())) else {
                        const x = @as(f64, bf.value(d.p[i]));
                        const cube = round(x * x * x);
                        const inner = round(x + round(round(0.044715) * cube));
                        const th = round(std.math.tanh(round(round(0.7978845608028654) * inner)));
                        const gelu = round(round(0.5 * x) * round(1 + th));
                        v.* = round(gelu * @as(f64, bf.value(d.extra[(i / 256) * 10752 + 41 * 256 + i % 256])));
                    }
                    m.* = @abs(v.*);
                }
            }
        }
        fn points(s: *Self, acc: ?c.Accum, order: g.Order, out: []f64, mag: ?[]f64) !void {
            const d = s.fixture.?;
            const round = bf.bf16;
            for (0..d.rows * 42) |part| {
                var x: [256]f64 = undefined;
                var terms: [256]f64 = undefined;
                for (&x, &terms, d.p[part * 256 ..][0..256]) |*v, *t, p| {
                    v.* = round(@as(f64, bf.value(p)) * Data.projectionScale());
                    t.* = v.* * v.*;
                }
                var sum: f64 = 0;
                for (terms) |t| sum += t;
                if (acc) |kind| sum = contract.rows.sumIn(kind, order, &terms);
                const inv = 1.0 / @sqrt(sum / 256 + @as(f64, @as(f32, 1e-6)));
                for (x, 0..) |v, i| {
                    const at = part * 256 + i;
                    const y = round(round(v * inv));
                    const token = round(@as(f64, d.t[at]) * Data.tokenScale());
                    out[at] = round(round(y + token) * Data.mixScale());
                    if (mag) |m| m[at] = (@abs(y) + @abs(token)) * Data.mixScale();
                }
            }
        }
        pub fn simulate(s: *Self, acc: c.Accum, order: g.Order, out: []f64) !void {
            if (s.kind == .inputs) return s.points(acc, order, out, null);
            for (out, 0..) |*v, i| {
                var terms: [128]f64 = undefined;
                try s.fixture.?.terms(i, &terms);
                v.* = contract.rows.sumIn(acc, order, &terms);
            }
        }
        pub fn replaced(s: *Self) ![]const u8 {
            return s.rig.baseline(&s.fixture.?);
        }
        pub fn deinit(s: *Self) void {
            s.rig.deinit();
            if (s.fixture) |*f| f.deinit();
        }
    };
}
