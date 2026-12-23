//! Clef-2 BF16 projections, routing and expert reduction against scalar references at the model's rounding boundaries.
const std = @import("std");
const M = @import("metal");
const contract = @import("contract");
const g = contract.gates;
const c = contract.spec;
const rig_ = @import("rig.zig");
const R = rig_.Ref;
const Op = enum { head, linear, expert_gate, expert_down, act, ranks, route, experts };
pub const ops = [_][]const u8{ "clef_head", "clef_linear", "clef_expert_gate", "clef_expert_down", "clef_act", "clef_ranks", "clef_route", "clef_experts" };

fn shape(rows: usize, n: usize, k: usize) c.Shape {
    return .{ .rows = rows, .n = n, .k = k };
}

// A tile may be the suffix of a longer record. Keep the plan independent of the kernel being checked.
const Plan = struct { s: c.Shape, record: usize, chunk: usize, mode: u32 };
const head = [_]Plan{
    .{ .s = shape(5, 1024, 1024), .record = 5, .chunk = 1024, .mode = 0 },
    .{ .s = shape(12, 1024, 1024), .record = 12, .chunk = 1024, .mode = 0 },
    .{ .s = shape(1, 2048, 4608), .record = 1, .chunk = 16, .mode = 10 },
    .{ .s = shape(3, 1, 1024), .record = 3, .chunk = 14, .mode = 12 },
    .{ .s = shape(2, 1024, 4096), .record = 2, .chunk = 512, .mode = 3 },
    .{ .s = shape(2, 4096, 1024), .record = 18, .chunk = 128, .mode = 4 },
    .{ .s = shape(20, 3456, 1152), .record = 20, .chunk = 192, .mode = 2 },
    .{ .s = shape(20, 1152, 4304), .record = 20, .chunk = 1, .mode = 7 },
    .{ .s = shape(36, 1152, 4304), .record = 36, .chunk = 1, .mode = 8 },
};
const linear = [_]Plan{
    .{ .s = shape(2, 256, 2048), .record = 2, .chunk = 256, .mode = 1 },
    .{ .s = shape(5, 256, 2048), .record = 5, .chunk = 256, .mode = 3 },
    .{ .s = shape(1, 4, 8192), .record = 1, .chunk = 29, .mode = 12 },
    .{ .s = shape(1, 512, 2048), .record = 1, .chunk = 32, .mode = 10 },
    .{ .s = shape(2, 1, 2048), .record = 1266, .chunk = 256, .mode = 13 },
    .{ .s = shape(2, 4, 8192), .record = 770, .chunk = 1216, .mode = 4 },
    .{ .s = shape(3, 256, 8192), .record = 131, .chunk = 4, .mode = 5 },
    .{ .s = shape(4, 32, 2048), .record = 132, .chunk = 8, .mode = 6 },
    .{ .s = shape(6, 256, 2048), .record = 326, .chunk = 1, .mode = 9 },
};

fn planShapes(comptime plans: []const Plan) [plans.len]c.Shape {
    var shapes: [plans.len]c.Shape = undefined;
    for (plans, &shapes) |p, *s| s.* = p.s;
    return shapes;
}

fn expertShapes(n: usize, k: usize) [7]c.Shape {
    var shapes: [7]c.Shape = undefined;
    for ([_]usize{ 5, 1, 2, 3, 4, 6, 7 }, &shapes) |r, *s| s.* = shape(r, n * 8, k);
    return shapes;
}

const heads = planShapes(&head);
const linears = planShapes(&linear);
const gates = expertShapes(512, 2048);
const downs = expertShapes(2048, 512);

const act_shapes = [_]c.Shape{ shape(5, 512, 1), shape(1, 4, 1), shape(64, 256, 1) };
const ranks_shapes = [_]c.Shape{ shape(5, 8, 0), shape(1, 8, 0), shape(8192, 8, 0) };
const route_shapes = [_]c.Shape{ shape(5, 8, 256), shape(1, 8, 256), shape(64, 8, 256) };
const experts_shapes = [_]c.Shape{ shape(5, 2048, 8), shape(1, 2048, 8), shape(64, 2048, 8) };
fn served(op: Op) []const c.Shape {
    return switch (op) {
        .head => &heads,
        .linear => &linears,
        .expert_gate => &gates,
        .expert_down => &downs,
        .act => &act_shapes,
        .ranks => &ranks_shapes,
        .route => &route_shapes,
        .experts => &experts_shapes,
    };
}

fn depth(s: c.Shape) usize {
    return s.k;
}

fn u(n: usize) u32 {
    return @intCast(n);
}

fn bits(x: f64) u16 {
    return c.toBf16(@floatCast(x));
}

fn bf(x: f64) f64 {
    return c.fromBf16(bits(x));
}

fn slice(comptime T: type, ref: R, len: usize) []T {
    return @as([*]T, @ptrCast(@alignCast(ref.buf.contents() + ref.off)))[0..len];
}

fn val(ref: R, i: usize) f64 {
    return c.fromBf16(slice(u16, ref, i + 1)[i]);
}

fn invalid(i: usize) f64 {
    return switch (i) {
        0 => std.math.nan(f64),
        1 => std.math.inf(f64),
        else => -std.math.inf(f64),
    };
}

fn activate(kind: u32, x: f64, up: f64) f64 {
    const a = if (kind == 2) x else x / 4;
    const gate = bf((if (kind == 1) 1 else a) / (1 + @exp(-a)));
    return bf(gate * (if (kind == 2) up else if (kind == 1) @as(f64, 2) else 1));
}

pub const Probe = struct {
    rig: rig_.Rig,
    pipe: M.Pipeline,
    op: Op,
    bad: bool,
    s: c.Shape = undefined,
    plan: Plan = undefined,
    x: R = undefined,
    w: R = undefined,
    bias: R = undefined,
    gate: R = undefined,
    picks: R = undefined,
    ranks: R = undefined,
    out: R = undefined,
    start: usize = 0,
    seed: u64 = undefined,

    pub fn init(a: std.mem.Allocator, device: M.Device, queue: M.Queue, pipe: M.Pipeline, op: usize, bad: bool) Probe {
        return .{ .rig = .{ .a = a, .device = device, .queue = queue }, .pipe = pipe, .op = @fromBackingInt(@intCast(op)), .bad = bad };
    }

    pub fn deinit(p: *Probe) void {
        p.rig.deinit();
    }

    const vt = g.hooks(Probe);
    const numeric = blk: {
        var hooks = vt;
        hooks.check = null;
        break :blk hooks;
    };

    pub fn kernel(p: *Probe) g.Kernel {
        const ranks = p.op == .ranks;
        const pointwise = p.op == .act or ranks;
        return .{ .ctx = p, .vt = if (ranks or p.op == .route) &vt else &numeric, .control = if (p.bad) .shapes else null, .spec = .{
            .name = ops[@backingInt(p.op)],
            .accum = if (pointwise) .none else .f32,
            .depth = depth,
            .out = if (ranks) .raw else if (p.op == .experts) .f32 else .bf16,
            .nan = if (ranks) .{ .stated = "integer IDs include both endpoints and repeat in token order" } else if (p.op == .route) .{ .stated = "invalid rows select 0 through 7 with NaN weights, other rows remain valid" } else .propagate,
            .served = served(p.op),
            .sums = if (pointwise) .{ .f16 = 0, .bf16 = 0, .why = "integer ranks or pointwise activation" } else .{},
        } };
    }

    pub fn count(p: *Probe) usize {
        return if (p.op == .ranks) 256 + 8 * p.s.rows else p.s.rows * p.s.n;
    }

    fn input(p: *Probe, comptime T: type, n: usize) !R {
        const data = try p.rig.a.alloc(u8, n * @sizeOf(T));
        defer p.rig.a.free(data);
        @memset(data, 0);
        return p.rig.input(data);
    }

    fn sample(p: *Probe) f64 {
        p.seed = p.seed *% 6364136223846793005 +% 1;
        return (@as(f64, @floatFromInt(p.seed >> 59)) - 16) / 16;
    }

    fn random(p: *Probe, n: usize) !R {
        const ref = try p.input(u16, n);
        for (slice(u16, ref, n)) |*x| x.* = bits(p.sample());
        return ref;
    }

    fn assignment(p: *Probe, rows: usize, all: bool) !void {
        p.picks = try p.input(u32, rows * 8);
        p.ranks = if (all) try p.rig.scratch(p.count() * 4) else try p.input(u32, 256 + rows * 8);
        const r = slice(u32, p.ranks, 256 + rows * 8);
        @memset(r, 0);
        for (slice(u32, p.picks, rows * 8), 0..) |*id, j| {
            id.* = if (all) switch (j % 8) {
                0 => 0,
                1 => 255,
                else => u(1 + (j * 37 + p.seed % 254) % 254),
            } else u((j * 3 + j / 8) % 8);
            r[256 + j] = r[id.*];
            r[id.*] += 1;
        }
    }

    fn matrix(p: *Probe, fill: g.Fill) !void {
        const s = p.s;
        const is_expert = p.op == .expert_down or p.op == .expert_gate;
        const nx = if (p.op == .expert_down) s.rows * 8 else s.rows;
        const nw = if (p.op == .expert_gate) s.n * 2 else s.n;
        if (is_expert) {
            const record = ([_]usize{ 0, 1, 17, 20, 22, 5, 33, 65 })[s.rows];
            p.start = record - s.rows;
            try p.assignment(record, false);
            p.plan = .{ .s = s, .record = record, .chunk = s.k, .mode = 0 };
        } else {
            const plans: []const Plan = if (p.op == .linear) &linear else &head;
            for (plans) |plan| {
                if (plan.s.n == s.n and plan.s.k == s.k and plan.s.rows == s.rows) {
                    p.plan = plan;
                    break;
                }
            } else return error.NoPlan;
            if (p.op == .head) p.bias = if (fill == .stress) try p.input(u16, s.n) else try p.random(s.n);
        }
        p.x = try p.input(u16, nx * s.k);
        p.w = try p.input(u16, nw * s.k);
        const x = slice(u16, p.x, nx * s.k);
        const w = slice(u16, p.w, nw * s.k);
        for (0..nx) |i| {
            const row = x[i * s.k ..][0..s.k];
            if (fill == .stress) {
                @memcpy(row[0..3], &[_]u16{ bits(4096), bits(1), bits(-4096) });
            } else {
                for (row[0..32]) |*a| a.* = bits(p.sample() / 4);
                for (0..s.k / 64) |j| row[j * 64 + 63] = bits(p.sample() / 4);
                row[s.k - 1] = bits(p.sample() / 4);
                if (fill == .nonfinite and i < 3) row[0] = bits(invalid(i));
            }
        }
        if (fill == .stress) {
            @memset(w, bits(1));
        } else {
            for (w) |*a| a.* = bits(p.sample());
            w[0] = 0;
            if (nw > 1) w[s.k] = bits(1);
            if (nw > 2) w[2 * s.k] = bits(-1);
            if (fill != .random or is_expert) return;
            if (p.op == .head and p.plan.mode == 0 and s.rows == 12) {
                // Keep the large positive tile alongside two 16-wide cancellation and subnormal witnesses.
                @memset(x[0 .. 10 * s.k], 0);
                @memset(x[15..32], bits(255.0 / 128.0));
                w[15] = bits(1);
                @memset(w[16..32], bits(255.0 / 128.0));
                @memset(w[s.k .. 2 * s.k], bits(1));
                slice(u16, p.bias, s.n)[1] = 0;
                @memcpy(x[s.k..][0..3], &[_]u16{ bits(1), bits(-1), 0x3080 });
                x[2 * s.k] = 0x0001;
                // Halfway cases round to the even neighbor in both directions.
                x[3 * s.k] = 0x3f80;
                x[4 * s.k] = 0x3f81;
                x[3 * s.k + 1] = bits(0x1p-8);
                x[4 * s.k + 1] = bits(0x1p-8);
                // A normal difference can become subnormal, survive the next tile or cancel back to zero.
                @memcpy(x[5 * s.k ..][0..2], &[_]u16{ 0x0081, 0x8080 });
                x[6 * s.k] = 0x8001;
                x[6 * s.k + 16] = 0x8001;
                x[7 * s.k] = 0x0001;
                x[7 * s.k + 16] = 0x8001;
                // Test the tie below 2^-102 and the first BF16 offset that leaves -2^-126.
                @memcpy(x[8 * s.k ..][0..3], &[_]u16{ 0x8040, bits(0x1p-102), bits(-0x1p-102) });
                @memcpy(x[9 * s.k ..][0..3], &[_]u16{ 0x8041, bits(0x1p-102), bits(-0x1p-102) });
            }
            if (p.plan.mode == 1 or p.plan.mode == 3 or p.plan.mode == 4) {
                // A BF16 store between chunks loses the residual before the second chunk cancels the one.
                @memset(w[0..s.k], bits(1));
                if (p.op == .head) slice(u16, p.bias, s.n)[0] = 0;
                @memset(x[0..s.k], 0);
                x[0] = bits(1);
                x[1] = bits(0x1p-9);
                x[p.plan.chunk] = bits(-1);
            }
        }
    }

    fn router(p: *Probe, fill: g.Fill) !void {
        p.x = try p.input(u16, p.s.rows * 256);
        p.picks = try p.rig.output(p.count() * 4);
        const logits = slice(u16, p.x, p.s.rows * 256);
        for (0..p.s.rows) |row| {
            const x = logits[row * 256 ..][0..256];
            const steps = [_]f64{ 0.125, 0.25, 0.5, 0.75, 1, 1.25 };
            const step = if (fill == .stress) 0.3125 else steps[(row + p.seed % steps.len) % steps.len];
            @memset(x, bits(if (fill == .stress) -128 else -12));
            for (0..8) |j| {
                const index = if (fill == .stress) j else (row * 17 + j * 53 + p.seed % 256) % 256;
                x[index] = bits(-@as(f64, @floatFromInt(j)) * step);
            }
            if (row == 0 and fill == .random) @memset(x, 0);
            if (row < 3 and fill == .nonfinite) {
                x[255 - 73 * row] = bits(invalid(row));
                // The usual poison already reads as NaN, which is the expected result on this row.
                @memset(slice(u16, p.out, p.count())[row * 8 ..][0..8], 0);
            }
        }
    }

    fn mix(p: *Probe, fill: g.Fill) !void {
        const n = p.count();
        p.x = try p.random(n * 8);
        p.w = try p.input(u16, p.s.rows * 8);
        p.bias = try p.random(n);
        p.gate = try p.random(p.s.rows);
        const x = slice(u16, p.x, n * 8);
        const w = slice(u16, p.w, p.s.rows * 8);
        for (w, 0..) |*a, i| a.* = bits(@as(f64, @floatFromInt(8 - i % 8)) / 36);
        if (fill == .stress) {
            @memset(w, bits(0.125));
            @memset(slice(u16, p.bias, n), 0);
            for (x, 0..) |*a, i| a.* = bits(switch (i / 2048 % 8) {
                0 => 32768,
                1 => 8,
                2 => -32768,
                else => 0,
            });
        }
        if (fill == .nonfinite) for (0..3) |j| {
            x[j] = bits(invalid(j));
            slice(u16, p.gate, p.s.rows)[j + 1] = bits(invalid(j));
        };
    }

    pub fn prepare(p: *Probe, s: c.Shape, fill: g.Fill, seed: u64) !bool {
        p.rig.reset();
        p.s = s;
        p.seed = seed;
        const n = p.count();
        p.out = try p.rig.output(n * @as(usize, if (p.op == .ranks or p.op == .experts) 4 else 2));
        switch (p.op) {
            .ranks => try p.assignment(s.rows, true),
            .route => try p.router(fill),
            .experts => try p.mix(fill),
            .act => {
                p.x = try p.random(n);
                p.w = try p.random(n);
                if (fill == .nonfinite) for (0..3) |i| {
                    slice(u16, p.x, n)[i] = bits(invalid(i));
                    slice(u16, p.w, n)[i + 3] = bits(invalid(i));
                };
            },
            else => try p.matrix(fill),
        }
        return true;
    }

    fn kind(p: *Probe) u32 {
        return switch (p.s.n) {
            4 => 1,
            512 => 2,
            else => 0,
        };
    }

    pub fn run(p: *Probe) !void {
        const pass = p.rig.begin();
        const e = pass.e;
        const s = p.s;
        e.setPipeline(p.pipe);
        const views: []const R = switch (p.op) {
            .head => &.{ p.x, p.w, p.bias, p.out },
            .linear, .act => &.{ p.x, p.w, p.out },
            .expert_gate, .expert_down => &.{ p.x, p.w, p.out, p.picks, p.ranks },
            .experts => &.{ p.x, p.w, p.bias, p.gate, p.out },
            .route => &.{ p.x, p.picks, p.out },
            .ranks => &.{ p.picks, p.out },
        };
        for (views, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
        var width = p.count();
        var height: usize = 1;
        switch (p.op) {
            .head, .linear => {
                const start = u(p.plan.record - s.rows);
                if (p.op == .head)
                    e.setValue([5]u32{ u(s.k), u(s.n), start, u(p.plan.chunk), p.plan.mode }, 4)
                else
                    e.setValue([6]u32{ u(s.k), u(s.n), 0, u(p.plan.chunk), p.plan.mode, start }, 3);
                width = s.n;
                height = s.rows;
            },
            .expert_gate, .expert_down => {
                e.setValue(u(p.start), 5);
                width = s.n / 8;
                height = s.rows * 8;
            },
            .ranks => {
                width = 256;
                e.setValue(u(s.rows), 2);
            },
            .route => e.setValue([6]u32{ 256, 8, u(s.rows), u(s.rows * 256), u(width), u(width) }, 3),
            .act => e.setValue(p.kind(), 3),
            .experts => {},
        }
        // Controls omit the last grid column or the last router group, leaving its output poisoned.
        const missing = @as(usize, @intFromBool(p.bad));
        if (p.op == .route)
            e.dispatchGroups(M.Size.of(s.rows - missing, 1, 1), M.Size.of(32, 1, 1))
        else
            e.dispatchThreads(M.Size.of(width - missing, height, 1), M.Size.of(@min(128, width), 1, 1));
        e.barrier();
        try p.rig.finish(pass);
    }

    fn dot(p: *Probe, row: usize, col: usize, bias: f64) f64 {
        const k = p.s.k;
        const x = slice(u16, p.x, (row + 1) * k)[row * k ..];
        const w = slice(u16, p.w, (col + 1) * k)[col * k ..];
        var total: f32 = 0;
        for (x, w) |a, b| total = @mulAdd(f32, c.fromBf16(a), c.fromBf16(b), total);
        return bf(total + @as(f32, @floatCast(bias)));
    }

    fn expert(p: *Probe, i: usize) f64 {
        const width = p.s.n / 8;
        const pair = i / width;
        const id = slice(u32, p.picks, p.plan.record * 8)[p.start * 8 + pair];
        if (p.op == .expert_down) return p.dot(pair, id * 2048 + i % width, 0);
        const col = id * 1024 + i % width;
        return activate(2, p.dot(pair / 8, col, 0), p.dot(pair / 8, col + 512, 0));
    }

    fn weighted(p: *Probe, i: usize, acc: c.Accum, order: g.Order) f64 {
        const row = i / 2048;
        var terms: [8]f64 = undefined;
        for (&terms, 0..) |*t, j| {
            const slot = row * 8 + j;
            t.* = bf(val(p.x, slot * 2048 + i % 2048) * val(p.w, slot));
        }
        const shared = bf(bf(1 / (1 + @exp(-val(p.gate, row)))) * val(p.bias, i));
        return bf(contract.rows.sumIn(acc, order, &terms)) + shared;
    }

    fn route(p: *Probe, row: usize, acc: c.Accum, order: g.Order, out: []f64) [8]u32 {
        var logits: [256]f64 = undefined;
        var ids = [8]u32{ 0, 1, 2, 3, 4, 5, 6, 7 };
        for (&logits, 0..) |*x, i| {
            x.* = val(p.x, row * 256 + i);
            if (!std.math.isFinite(x.*)) {
                @memset(out, std.math.nan(f64));
                return ids;
            }
        }
        var probs: [256]f64 = undefined;
        const high = std.mem.max(f64, &logits);
        for (&probs, logits) |*x, l| x.* = @exp(l - high);
        const total = contract.rows.sumIn(acc, order, &probs);
        if (high == std.mem.min(f64, &logits)) {
            // CUDA's padded bitonic network swaps equal keys. This permutation is fixed for eight tied IDs.
            ids = .{ 7, 6, 4, 5, 1, 0, 2, 3 };
        } else {
            for (&ids) |*id| {
                id.* = u(std.mem.indexOfMax(f64, &logits));
                logits[id.*] = -std.math.inf(f64);
            }
        }
        var weights: [8]f64 = undefined;
        for (&weights, ids) |*w, id| w.* = probs[id] / total;
        const norm = contract.rows.sumIn(acc, order, &weights);
        for (out, weights) |*o, w| o.* = bf(w / norm);
        return ids;
    }

    pub fn check(p: *Probe, _: c.Gate) !?[]const u8 {
        if (p.op == .ranks) {
            const n = p.count() * 4;
            return if (std.mem.eql(u8, p.rig.bytes(p.ranks, n), p.rig.bytes(p.out, n))) null else "wrong count or expert prefix";
        }
        const picks = slice(u32, p.picks, p.count());
        for (0..p.s.rows) |row| {
            var weights: [8]f64 = undefined;
            const ids = p.route(row, .none, .sequential, &weights);
            for (ids, weights, row * 8..) |id, w, i| {
                if (id != picks[i]) return "wrong expert or CUDA tie order";
                const got = val(p.out, i);
                if (got != w and !(std.math.isNan(w) and std.math.isNan(got))) return "wrong normalized BF16 weight";
            }
        }
        return null;
    }

    pub fn reference(p: *Probe, want: []f64, mag: []f64) !void {
        const s = p.s;
        if (p.op == .route) {
            for (0..s.rows) |row| _ = p.route(row, .none, .sequential, want[row * 8 ..][0..8]);
        } else for (want, 0..) |*o, i| {
            o.* = switch (p.op) {
                .linear, .head => p.dot(i / s.n, i % s.n, if (p.op == .head) val(p.bias, i % s.n) else 0),
                .expert_gate, .expert_down => p.expert(i),
                .experts => p.weighted(i, .none, .sequential),
                .act => activate(p.kind(), val(p.x, i), val(p.w, i)),
                .ranks => @floatFromInt(slice(u32, p.ranks, p.count())[i]),
                .route => unreachable,
            };
        }
        for (mag, want) |*m, x| m.* = @abs(x);
    }

    // All ordinary dot products fit exactly in FP32 on this dyadic grid. Match the explicit BF16 boundaries exactly.
    pub fn bounds(_: *Probe, _: []const f64, _: []const f64, allow: []f64) !void {
        @memset(allow, 0);
    }

    pub fn simulate(p: *Probe, acc: c.Accum, order: g.Order, out: []f64) !void {
        if (p.op == .route) {
            for (0..p.s.rows) |row| _ = p.route(row, acc, order, out[row * 8 ..][0..8]);
            return;
        }
        if (p.op == .experts) {
            for (out, 0..) |*o, i| o.* = p.weighted(i, acc, order);
            return;
        }
        // Every row and column of the cancellation fixture has the same products, including the up projection.
        var terms: [8192]f64 = undefined;
        const t = terms[0..p.s.k];
        for (t, 0..) |*a, i| a.* = val(p.x, i) * val(p.w, i);
        const v = bf(contract.rows.sumIn(acc, order, t));
        @memset(out, if (p.op == .expert_gate) activate(2, v, v) else v);
    }
};
