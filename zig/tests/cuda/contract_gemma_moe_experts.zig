//! All six expert entry points: serving packs/plans, independent affine FP64, and row-invariance equality.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const ct = core.contract;
const c = ct.spec;
const g = ct.gates;
const cat = ct.gemma_moe;
const Affine = ct.affine.Affine;
const bf = core.bf16_round.bf16;
const Rig = @import("contract_rig.zig").Rig;
const experts = 8;
const slots = 8;
pub const Case = struct {
    rig: Rig,
    kind: cat.Kind,
    f: cuda.Function,
    baseline: cuda.Function,
    pack: cuda.Function,
    fault: bool = false,
    aff: std.ArrayList(Affine) = .empty,
    shape: c.Shape = undefined,
    plan: cuda.grouped.Plan = undefined,
    items: usize = 0,
    xd: u64 = 0,
    wd: u64 = 0,
    out: u64 = 0,
    base: u64 = 0,
    allow: []f64 = &.{},
    pub fn deinit(x: *Case) void {
        x.drop();
        x.aff.deinit(x.rig.gpu.gpa);
        x.rig.deinit();
    }
    fn drop(x: *Case) void {
        for (x.aff.items) |f| f.deinit();
        x.aff.clearRetainingCapacity();
        x.rig.gpu.gpa.free(x.allow);
        x.allow = &.{};
        x.rig.reset();
    }
    fn tile(x: *Case) usize {
        return if (x.kind == .pre_up or x.kind == .pre_down) 64 else 16;
    }
    pub fn kernel(x: *Case) g.Kernel {
        var s = cat.spec(x.kind);
        if (x.kind != .up_w1 and x.kind != .down_w1) s.replaces = "Gemma MoE one-warp expert on identical table_dev inputs and routing plan";
        if (x.fault) s.name = cat.controlName(x.kind);
        return .{ .spec = s, .ctx = x, .vt = &vt, .control = if (x.fault) .shapes else null };
    }
    const vt = g.hooks(Case);
    pub fn prepare(x: *Case, s: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (s.rows == 0 or s.n == 0 or s.n % 32 != 0 or s.k == 0 or s.k % 64 != 0) return false;
        x.drop();
        x.shape = s;
        const a = x.rig.gpu.gpa;
        const up = cat.up(x.kind);
        const matrices: usize = if (up) 2 else 1;
        var afs = s;
        afs.rows *= if (up) @as(usize, 1) else slots;
        for (0..experts * matrices) |i| {
            const f = try Affine.init(a, afs, 4, 64);
            x.aff.append(a, f) catch |err| {
                f.deinit();
                return err;
            };
            try f.fill(fill, seed + i);
            if (i != 0) @memcpy(f.x, x.aff.items[0].x);
        }
        x.xd = try x.rig.input(std.mem.sliceAsBytes(x.aff.items[0].x));
        const len = matrices * cuda.experts.Affine4Experts.bytes(experts, s.n, s.k);
        const table_dev = try x.rig.scratch(len);
        for (0..matrices) |m| {
            const words = try a.alloc(u32, experts * s.n * s.k / 8);
            defer a.free(words);
            const scales = try a.alloc(u16, experts * s.n * s.k / 64);
            defer a.free(scales);
            const biases = try a.alloc(u16, scales.len);
            defer a.free(biases);
            for (0..experts) |e| {
                const f = x.aff.items[m * experts + e];
                f.words(words[e * s.n * s.k / 8 ..][0 .. s.n * s.k / 8]);
                @memcpy(scales[e * f.scales.len ..][0..f.scales.len], f.scales);
                @memcpy(biases[e * f.biases.len ..][0..f.biases.len], f.biases);
            }
            var args: cuda.Args = .{};
            for ([_]u64{ try x.rig.input(std.mem.sliceAsBytes(words)), try x.rig.input(std.mem.sliceAsBytes(scales)), try x.rig.input(std.mem.sliceAsBytes(biases)), table_dev }) |p| args.add(p);
            for ([_]usize{ s.n, s.k / 8, s.k / 64, s.n / 32, matrices, m }) |v| args.add(@as(c_int, @intCast(v)));
            try cuda.launch.launch(x.pack, .{ .grid = .{ .x = @intCast(s.k / 64), .y = @intCast(s.n / 32), .z = experts }, .block = .{ .x = 288 } }, x.rig.s, &args);
        }
        x.wd = try x.rig.input(try x.rig.bytes(table_dev, len));
        const pairs = s.rows * slots;
        const members = try a.alloc(i32, pairs);
        defer a.free(members);
        const items = try a.alloc(i32, experts * ((s.rows + x.tile() - 1) / x.tile()) * 3);
        defer a.free(items);
        var at: usize = 0;
        var it: usize = 0;
        for (0..experts) |e| {
            // Permute the expert assignment and reverse member order; no identity-plan shortcut.
            const slot = (e * 3 + 1) % slots;
            for (0..s.rows) |r| members[at + r] = @intCast((s.rows - 1 - r) * slots + slot);
            var r: usize = 0;
            while (r < s.rows) : (r += x.tile()) {
                items[3 * it] = @intCast(e);
                items[3 * it + 1] = @intCast(at + r);
                items[3 * it + 2] = @intCast(@min(x.tile(), s.rows - r));
                it += 1;
            }
            at += s.rows;
        }
        const counts = [2]i32{ @intCast(it), @intCast(it) };
        x.items = it;
        x.plan = .{ .members = try x.rig.input(std.mem.sliceAsBytes(members)), .items = try x.rig.input(std.mem.sliceAsBytes(items)), .counts = try x.rig.input(std.mem.asBytes(&counts)), .rank = 0, .hist = 0 };
        x.out = try x.rig.output(x.count() * 2);
        x.base = try x.rig.scratch(x.count() * 2);
        return true;
    }
    fn launch(x: *Case, f: cuda.Function, kind: cat.Kind, out: u64, fault: bool) !void {
        const s = x.shape;
        const kg = s.k / 64 - @intFromBool(fault);
        var a: cuda.Args = .{};
        a.add(x.xd);
        a.add(@as(c_int, @intCast(s.k)));
        a.add(@as(c_int, if (cat.up(kind)) slots else 0));
        a.add(x.wd);
        for ([_]usize{ kg, s.n / 32 }) |v| a.add(@as(c_int, @intCast(v)));
        for ([_]u64{ x.plan.items, x.plan.counts, x.plan.members, out }) |p| a.add(p);
        a.add(@as(c_int, @intCast(s.n)));
        const warps = cat.threads(kind) / 32;
        const grid = if (kind == .pre_up or kind == .pre_down) x.items * ((s.n / 32 + (if (cat.up(kind)) @as(usize, 1) else 3)) / (if (cat.up(kind)) @as(usize, 2) else 4)) else (x.items * (s.n / 32) + warps - 1) / warps;
        try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(grid) }, .block = .{ .x = cat.threads(kind) }, .shared = cat.shared(kind) }, x.rig.s, &a);
        try x.rig.s.synchronize();
    }
    pub fn run(x: *Case) !void {
        try x.launch(x.f, x.kind, x.out, x.fault);
    }
    pub fn replaced(x: *Case) ![]const u8 {
        // A prompt item may contain 64 pairs; split it into 16-pair items before the decode oracle.
        const a = x.rig.gpu.gpa;
        const raw = try a.dupe(u8, try x.rig.bytes(x.plan.items, x.items * 12));
        defer a.free(raw);
        var list: std.ArrayList(i32) = .empty;
        defer list.deinit(a);
        for (0..x.items) |i| {
            const old = std.mem.bytesAsSlice(i32, raw)[3 * i ..][0..3];
            var first = old[1];
            var left = old[2];
            while (left > 0) {
                const n = @min(left, 16);
                try list.appendSlice(a, &.{ old[0], first, n });
                first += n;
                left -= n;
            }
        }
        const old_plan = x.plan;
        const old_items = x.items;
        defer {
            x.plan = old_plan;
            x.items = old_items;
        }
        x.items = list.items.len / 3;
        const counts = [2]i32{ @intCast(x.items), @intCast(x.items) };
        // Oracle allocations are scratch: equality hooks must leave the repeat gate's inputs unchanged.
        const ip = try x.rig.scratch(list.items.len * 4);
        const cp = try x.rig.scratch(8);
        try (cuda.DeviceBuffer{ .d = x.rig.gpu.d, .ptr = ip, .len = list.items.len * 4 }).upload(0, std.mem.sliceAsBytes(list.items));
        try (cuda.DeviceBuffer{ .d = x.rig.gpu.d, .ptr = cp, .len = 8 }).upload(0, std.mem.asBytes(&counts));
        x.plan.items = ip;
        x.plan.counts = cp;
        try x.launch(x.baseline, if (cat.up(x.kind)) .up_w1 else .down_w1, x.base, false);
        return x.rig.bytes(x.base, x.count() * 2);
    }
    pub fn count(x: *Case) usize {
        return x.shape.rows * slots * x.shape.n;
    }
    pub fn reference(x: *Case, want: []f64, mag: []f64) !void {
        const a = x.rig.gpu.gpa;
        a.free(x.allow);
        x.allow = try a.alloc(f64, want.len);
        const up = cat.up(x.kind);
        for (0..x.shape.rows * slots) |p| {
            const slot = p % slots;
            const e = ((slot + slots - 1) * 3) % experts;
            const row = if (up) p / slots else p;
            for (0..x.shape.n) |j| {
                const v = x.aff.items[e].one(row, j);
                const at = p * x.shape.n + j;
                if (!up) {
                    want[at] = v[0];
                    mag[at] = v[1];
                    x.allow[at] = c.bound(cat.spec(x.kind), x.shape, v[0], v[1]);
                    continue;
                }
                const u = x.aff.items[experts + e].one(row, j);
                const gate = bf(v[0]);
                const value = bf(u[0]);
                want[at] = core.act_ref.geglu(gate, value, 0);
                mag[at] = @abs(want[at]);
                // Dot error plus one full BF16 ulp at an intermediate rounding boundary; gelu' <= 1.14.
                const dot = c.gamma(@floatFromInt(x.shape.k + 32), 0x1p-24);
                const dg = dot * v[1] + 0x1p-7 * @abs(gate);
                const du = dot * u[1] + 0x1p-7 * @abs(value);
                x.allow[at] = 1.2 * @abs(value) * dg + (@abs(gate) + dg) * du + 0x1p-5 * @abs(want[at]) + 0x1p-126;
            }
        }
    }
    pub fn bounds(x: *Case, _: []const f64, _: []const f64, out: []f64) !void {
        @memcpy(out, x.allow);
    }
    pub fn simulate(x: *Case, acc: c.Accum, order: g.Order, out: []f64) !void {
        const a = x.rig.gpu.gpa;
        const n = x.shape.n;
        const up = cat.up(x.kind);
        const tmp = try a.alloc(f64, x.aff.items[0].outputs());
        defer a.free(tmp);
        const second = try a.alloc(f64, tmp.len);
        defer a.free(second);
        for (0..experts) |e| {
            try x.aff.items[e].simulate(acc, order, tmp);
            if (up) try x.aff.items[experts + e].simulate(acc, order, second);
            const slot = (e * 3 + 1) % slots;
            for (0..x.shape.rows) |r| for (0..n) |j| {
                const i = (if (up) r else r * slots + slot) * n + j;
                out[(r * slots + slot) * n + j] = if (up) core.act_ref.geglu(bf(tmp[i]), bf(second[i]), 0) else tmp[i];
            };
        }
    }
};
