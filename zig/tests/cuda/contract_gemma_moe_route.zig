//! Router selection and the fused one-row plan: all output classes and all plan fields are checked.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const ct = core.contract;
const c = ct.spec;
const g = ct.gates;
const cat = ct.gemma_moe;
const Rig = @import("contract_rig.zig").Rig;
pub const Fault = enum { none, short, sanitize, alternate };
pub const Case = struct {
    rig: Rig,
    f: cuda.Function,
    fault: Fault = .none,
    weights: bool = false,
    arena: ?std.heap.ArenaAllocator = null,
    shape: c.Shape = undefined,
    scores: []f64 = &.{},
    scales: []f64 = &.{},
    dev: [3]u64 = undefined,
    out: [5]u64 = undefined,
    runs: usize = 0,
    fill: g.Fill = .random,
    const vt = g.hooks(Case);
    pub fn deinit(x: *Case) void {
        if (x.arena) |*a| a.deinit();
        x.rig.deinit();
    }
    pub fn kernel(x: *Case) g.Kernel {
        var s = cat.spec(.topk);
        if (!x.weights) {
            s.accum = .none;
            s.out = .raw;
        }
        s.name = if (x.weights) "tf_gemma4_router_topk weights" else switch (x.fault) {
            .none => s.name,
            .short => "control: Gemma topk publishes K-1 slots",
            .sanitize => "control: Gemma topk drops nonfinite scores",
            .alternate => "control: Gemma topk alternates score bindings",
        };
        return .{ .spec = s, .ctx = x, .vt = &vt, .control = switch (x.fault) {
            .none => null,
            .short => .shapes,
            .sanitize => .nonfinite,
            .alternate => .repeat,
        } };
    }
    pub fn prepare(x: *Case, s: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (s.rows == 0 or s.n != 128 or s.k != 8) return false;
        x.rig.reset();
        if (x.arena) |*a| a.deinit();
        x.arena = .init(x.rig.gpu.gpa);
        const a = x.arena.?.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        x.scores = try a.alloc(f64, s.rows * s.n);
        x.scales = try a.alloc(f64, s.n);
        x.shape = s;
        x.runs = 0;
        x.fill = fill;
        for (x.scores, 0..) |*v, i| v.* = if (i / s.n % 2 == 0) 0 else @as(f64, @floatFromInt(prng.random().uintLessThan(u32, 17))) - 8;
        for (x.scales, 0..) |*v, i| v.* = 0.5 + @as(f64, @floatFromInt(i % 5)) / 4;
        if (fill == .nonfinite) {
            x.scores[0] = std.math.nan(f64);
            x.scores[s.n + 127] = std.math.inf(f64);
            @memset(x.scores[2 * s.n ..][0..s.n], -std.math.inf(f64));
            x.scores[3 * s.n] = std.math.inf(f64);
            x.scores[3 * s.n + 1] = -std.math.inf(f64);
        }
        const bits = try a.alloc(u16, x.scores.len);
        for (bits, x.scores) |*b, v| b.* = c.toBf16(@floatCast(v));
        x.dev[0] = try x.rig.input(std.mem.sliceAsBytes(bits));
        if (x.fault == .sanitize) {
            for (bits) |*b| {
                if (!std.math.isFinite(c.fromBf16(b.*))) b.* = c.toBf16(0);
            }
        } else {
            @memset(bits, c.toBf16(0));
            for (0..s.rows) |r| bits[r * 128 + 127] = c.toBf16(8);
        }
        x.dev[2] = try x.rig.input(std.mem.sliceAsBytes(bits));
        const scale_bits = try a.alloc(u16, s.n);
        for (scale_bits, x.scales) |*b, v| b.* = c.toBf16(@floatCast(v));
        x.dev[1] = try x.rig.input(std.mem.sliceAsBytes(scale_bits));
        x.out[0] = if (x.weights) try x.rig.scratch(s.rows * 8 * 4) else try x.rig.output(s.rows * 8 * 4);
        x.out[1] = try x.rig.output(s.rows * 8 * 4);
        x.out[2..].* = @splat(0);
        if (s.rows == 1) for ([_]usize{ 32, 96, 8 }, 2..) |len, i| {
            x.out[i] = if (x.weights) try x.rig.scratch(len) else try x.rig.output(len);
        };
        return true;
    }
    pub fn run(x: *Case) !void {
        var args: cuda.Args = .{};
        args.add(if (x.fault == .sanitize or (x.fault == .alternate and x.runs % 2 == 1)) x.dev[2] else x.dev[0]);
        args.add(x.dev[1]);
        for (x.out) |p| args.add(p);
        for ([_]usize{ x.shape.rows, 128, if (x.fault == .short) 7 else 8 }) |v| args.add(@as(c_int, @intCast(v)));
        try cuda.launch.launch(x.f, .{ .grid = .{ .x = @intCast((x.shape.rows + 3) / 4) }, .block = .{ .x = 128 } }, x.rig.s, &args);
        try x.rig.s.synchronize();
        x.runs += 1;
    }
    pub fn count(x: *Case) usize {
        if (x.weights) return x.shape.rows * 8;
        return x.shape.rows * 64 + (if (x.shape.rows == 1) @as(usize, 136) else 0);
    }
    pub fn reference(x: *Case, want: []f64, mag: []f64) !void {
        if (!x.weights) {
            @memset(want, 0);
            @memset(mag, 0);
            return;
        }
        const a = x.arena.?.allocator();
        for (0..x.shape.rows) |r| {
            var ids: [8]i32 = undefined;
            try cat.ref.route(a, x.scores[r * 128 ..][0..128], x.scales, &ids, want[r * 8 ..][0..8]);
        }
        for (want, mag) |w, *m| m.* = @abs(w);
    }
    pub fn simulate(x: *Case, acc: c.Accum, order: g.Order, out: []f64) !void {
        const a = x.arena.?.allocator();
        for (0..x.shape.rows) |r| {
            const scores = x.scores[r * 128 ..][0..128];
            var mx: f64 = -std.math.inf(f64);
            for (scores) |v| mx = @max(mx, v);
            var p: [128]f64 = undefined;
            for (&p, scores) |*v, s| v.* = @exp(s - mx);
            const total = cat.ref.sum(&p, acc, order);
            for (&p) |*v| v.* /= total;
            var ids: [8]i32 = undefined;
            var exact: [8]f64 = undefined;
            try cat.ref.route(a, scores, x.scales, &ids, &exact);
            var selected: [8]f64 = undefined;
            for (&selected, ids) |*v, id| v.* = p[@intCast(id)];
            const top_sum = cat.ref.sum(&selected, acc, order);
            for (out[r * 8 ..][0..8], selected, ids) |*v, prob, id| v.* = prob / top_sum * x.scales[@intCast(id)];
        }
    }
    pub fn check(x: *Case, _: g.Gate) !?[]const u8 {
        const a = x.arena.?.allocator();
        const rows = x.shape.rows;
        const raw = try a.alloc(u8, rows * 64 + (if (rows == 1) @as(usize, 136) else 0));
        var offset: usize = 0;
        const lengths = [_]usize{ rows * 32, rows * 32, 32, 96, 8 };
        for (x.out, lengths) |ptr, len| {
            if (ptr == 0) break;
            @memcpy(raw[offset..][0..len], try x.rig.bytes(ptr, len));
            offset += len;
        }
        for (0..rows) |r| {
            const scores = x.scores[r * 128 ..][0..128];
            var invalid = false;
            var finite = false;
            for (scores) |v| {
                if (std.math.isNan(v) or v == std.math.inf(f64)) invalid = true;
                if (std.math.isFinite(v)) finite = true;
            }
            invalid = invalid or !finite;
            var ids: [8]i32 = undefined;
            var weights: [8]f64 = undefined;
            if (!invalid) try cat.ref.route(a, scores, x.scales, &ids, &weights);
            var seen: [128]bool = @splat(false);
            for (0..8) |i| {
                const id = std.mem.readInt(i32, raw[(r * 8 + i) * 4 ..][0..4], .little);
                if (id < 0 or id >= 128 or seen[@intCast(id)]) return "router IDs are not distinct and in range";
                seen[@intCast(id)] = true;
                const wt: f32 = @bitCast(std.mem.readInt(u32, raw[rows * 32 + (r * 8 + i) * 4 ..][0..4], .little));
                if (invalid) {
                    if (!std.math.isNan(wt)) return "invalid softmax did not retain NaN weights";
                } else {
                    if (id != ids[i]) return "router violates finite ranking or lowest-ID tie rule";
                    if (!(@abs(wt - weights[i]) <= 0x1p-17 * @abs(weights[i]) + 0x1p-126)) return "router scaled weight leaves FP64 softmax bound";
                }
                if (rows == 1) {
                    const at = 64;
                    if (std.mem.readInt(i32, raw[at + i * 4 ..][0..4], .little) != i) return "fused plan member differs from its slot";
                    const item = at + 32 + i * 12;
                    if (std.mem.readInt(i32, raw[item..][0..4], .little) != id or std.mem.readInt(i32, raw[item + 4 ..][0..4], .little) != i or std.mem.readInt(i32, raw[item + 8 ..][0..4], .little) != 1) return "fused plan expert, offset or count mismatch";
                }
            }
        }
        if (rows == 1) for (0..2) |i| if (std.mem.readInt(i32, raw[192 + 4 * i ..][0..4], .little) != 8) return "fused plan counts differ from K";
        return null;
    }
};
