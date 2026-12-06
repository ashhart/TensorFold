//! LoopCD's contract registrations on the host: fn_loop_cd emulated on the CPU against the gates, its faults shown red.
const std = @import("std");
const core = @import("core");
const ref = @import("contract_flashnext_loop_ref.zig");

const c = core.contract.spec;
const g = core.contract.gates;
const kinds = [_]ref.Kind{ .cd, .cd_group, .cd_plain };

fn bf(h: u16) f32 {
    return c.fromBf16(h);
}

/// fn_loop_cd on the CPU: a thread's strided chain of squares, the 256 partials in order, the two scales, h * scale.
fn kernel(m: []u16, rf: []const u16, rows: usize, groups: usize, cols: usize, omega: f32, rms: bool) void {
    for (0..rows) |x| for (0..groups) |y| {
        const at = x * groups * cols + y * cols;
        var scale: f32 = 1;
        if (rms) {
            var sm: [256]f32 = @splat(0);
            var sh: [256]f32 = @splat(0);
            for (0..cols) |d| {
                const mv = bf(m[at + d]);
                const hv = mv + omega * (mv - bf(rf[at + d]));
                sm[d % 256] += mv * mv;
                sh[d % 256] += hv * hv;
            }
            var tm: f32 = 0;
            var th: f32 = 0;
            for (sm, sh) |p, q| {
                tm += p;
                th += q;
            }
            const n: f32 = @floatFromInt(cols);
            scale = @sqrt(tm / n + ref.eps) / @sqrt(th / n + ref.eps);
        }
        for (0..cols) |d| {
            const mv = bf(m[at + d]);
            const hv = mv + omega * (mv - bf(rf[at + d]));
            m[at + d] = c.toBf16(if (rms) hv * scale else hv);
        }
    };
}

const Case = struct {
    arena: std.heap.ArenaAllocator,
    host: ref.Host = .{},
    kind: ref.Kind,
    fault: ref.Fault,
    shape: c.Shape,
    out: []u16 = &.{},
    want: []f64 = &.{},
    allow: []f64 = &.{},

    fn init(kind: ref.Kind, fault: ref.Fault, shape: c.Shape, fill: g.Fill, seed: u64) !Case {
        var x: Case = .{ .arena = .init(std.testing.allocator), .kind = kind, .fault = fault, .shape = shape };
        const a = x.arena.allocator();
        try x.host.build(a, kind, shape, fill, seed);
        x.out = try a.dupe(u16, x.host.b16[0].items);
        x.run();
        const n = ref.count(kind, shape);
        x.want = try a.alloc(f64, n);
        const mag = try a.alloc(f64, n);
        try x.host.reference(a, kind, shape, x.want, mag);
        x.allow = try a.alloc(f64, n);
        const sp = ref.spec(kind, .none);
        for (x.allow, x.want, mag, x.host.extra.items) |*l, w, m, e| l.* = (if (fill == .stress) c.boundExact(sp, w) else c.bound(sp, shape, w, m)) + e;
        return x;
    }

    fn deinit(x: *Case) void {
        x.arena.deinit();
    }

    /// One launch of the kernel, or of the fault, over the case's rows as `out` holds them.
    fn run(x: *Case) void {
        const s = x.shape;
        const a = x.arena.allocator();
        const rf = if (x.fault == .ref_is_m) a.dupe(u16, x.out) catch unreachable else x.host.b16[1].items;
        const cols = if (x.fault == .short_h) s.k - 1 else s.k;
        kernel(x.out, rf, s.rows, s.n, cols, x.host.omega, x.kind != .cd_plain);
    }

    /// The worst |got - want| over its allowance, a non-finite where float64 is finite counting as infinite.
    fn worst(x: *const Case) f64 {
        var most: f64 = 0;
        for (x.out, x.want, x.allow) |o, w, l| {
            const v: f64 = bf(o);
            most = @max(most, if (v == w) 0 else if (std.math.isFinite(v) or !std.math.isFinite(w)) @abs(v - w) / l else std.math.inf(f64));
        }
        return most;
    }
};

test "fn_loop_cd's fp32 arithmetic stays within the gate 3 bound at every served shape and edge" {
    for (kinds) |kind| {
        const list = try c.shapes(std.testing.allocator, ref.spec(kind, .none));
        defer std.testing.allocator.free(list);
        try std.testing.expect(list.len >= 3 and (kind == .cd_plain or list.len > 3));
        for (list, 0..) |shape, i| {
            try std.testing.expect(ref.admits(kind, shape));
            var x = try Case.init(kind, .none, shape, .random, 7 + i);
            defer x.deinit();
            try std.testing.expect(x.worst() <= 1);
        }
    }
}

test "fn_loop_cd's NaN and infinity classes equal float64's, the planted values leaving finite outputs too" {
    for (kinds) |kind| {
        var shape = ref.spec(kind, .none).served[0];
        shape.rows = 5;
        var x = try Case.init(kind, .none, shape, .nonfinite, 3);
        defer x.deinit();
        var planted: usize = 0;
        for (x.out, x.want) |o, w| {
            try std.testing.expectEqual(c.classOf(w), c.classOf(bf(o)));
            if (c.classOf(w) != .finite) planted += 1;
        }
        try std.testing.expect(planted > 0 and planted < x.want.len);
    }
}

test "fn_loop_cd's stress fill keeps fp32 sums exact in any order, and fp16 sums leave the bound" {
    for ([_]ref.Kind{ .cd, .cd_group }) |kind| {
        const sp = ref.spec(kind, .none);
        var shape = sp.served[0];
        shape.rows = 4;
        var x = try Case.init(kind, .none, shape, .stress, 5);
        defer x.deinit();
        try std.testing.expect(x.worst() <= 1);
        const a = x.arena.allocator();
        const got = try a.alloc(f64, x.want.len);
        for ([_]g.Order{ .sequential, .pairwise, .strided }) |order| {
            for ([_]c.Accum{ .f32, .f16 }) |acc| {
                try x.host.simulate(a, kind, shape, acc, order, got);
                var most: f64 = 0;
                for (got, x.want, x.allow) |v, w, l| most = @max(most, if (v == w) 0 else if (std.math.isFinite(v)) @abs(v - w) / l else std.math.inf(f64));
                try std.testing.expect(if (acc == .f32) most <= 1 else most > 1);
            }
        }
    }
}

test "fn_loop_cd's planted faults go red: the reference and the width at gate 3, the stale rows at gate 2" {
    for ([_]ref.Fault{ .ref_is_m, .short_h }) |fault| {
        try std.testing.expectEqual(@as(?g.Gate, .shapes), ref.controlGate(fault));
        for (ref.spec(.cd, .none).served) |shape| {
            var x = try Case.init(.cd, fault, shape, .random, 11);
            defer x.deinit();
            try std.testing.expect(x.worst() > 1);
        }
    }
    try std.testing.expectEqual(@as(?g.Gate, .repeat), ref.controlGate(.stale_m));
    var x = try Case.init(.cd, .none, ref.spec(.cd, .none).served[1], .random, 13);
    defer x.deinit();
    const first = try x.arena.allocator().dupe(u16, x.out);
    x.run();
    try std.testing.expect(!std.mem.eql(u16, first, x.out));
}
