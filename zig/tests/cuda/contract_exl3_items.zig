//! Compare item projections with the grouped splits and the original slot epilogue.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const ref = @import("contract_exl3_grouped_ref.zig");
const c = core.contract.spec;
const g = core.contract.gates;
const Rig = @import("contract_rig.zig").Rig;

const gate = [_]c.Shape{
    .{ .rows = 16, .n = 128, .k = 256 },
    .{ .rows = 17, .n = 256, .k = 512 },
    .{ .rows = 16, .n = 512, .k = 2048 },
};
const down_shapes = [_]c.Shape{
    .{ .rows = 16, .n = 256, .k = 128 },
    .{ .rows = 17, .n = 512, .k = 256 },
    .{ .rows = 16, .n = 2048, .k = 512 },
};

fn depth(s: c.Shape) usize {
    return s.k / 16 + 16 + 4 + 4 + 7;
}

pub const Items = struct {
    rig: Rig,
    mod: cuda.Module,
    sum_parts: cuda.Function,
    down: bool,
    short: bool,
    fix: ?ref.Fixture = null,
    args: cuda.Args = .{},
    ids: u64 = 0,
    scales: u64 = 0,
    out: u64 = 0,
    old: u64 = 0,
    tmp: u64 = 0,
    used: usize = 0,

    pub fn deinit(self: *Items) void {
        if (self.fix) |*f| f.deinit();
        self.fix = null;
        self.rig.deinit();
    }

    pub fn kernel(self: *Items) g.Kernel {
        var spec = ref.spec(.mul1, .none);
        spec.name = if (self.down)
            (if (self.short) "control: tf_exl3_down_items_2 misses last item" else "cuda exl3 tf_exl3_down_items_2")
        else
            (if (self.short) "control: tf_exl3_gateup_fold_2 misses last item" else "cuda exl3 tf_exl3_gateup_fold_2");
        spec.served = if (self.down) &down_shapes else &gate;
        spec.replaces = if (self.down) "tf_exl3_grouped_2 + tf_exl3_down_combine" else "tf_exl3_grouped_2 + ordered split sum";
        spec.depth = depth;
        return .{ .spec = spec, .ctx = self, .vt = &vt, .control = if (self.short) .shapes else null };
    }
    const vt = g.hooks(Items);

    pub fn prepare(self: *Items, s: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (!ref.Fixture.valid(s) or (!self.down and s.k % 256 != 0)) return false;
        self.deinit();
        const a = self.rig.gpu.gpa;
        self.fix = try ref.Fixture.init(a, .mul1, s, fill, seed);
        const f = &self.fix.?;
        f.sk = 1; // reference the whole dot after folding
        // Constant trellises keep the Hadamard DC term coherent. Vary the BF16 rounding residual across pairs.
        if (fill == .stress) {
            for (f.trellis) |t| @memset(t, 0);
            for (f.x, 0..) |*x, i| {
                const m: f16 = @floatFromInt(1 + (i / s.k) % 32);
                x.* = @bitCast(m * 256);
            }
        }
        const p = f.pairs();
        const members = try a.alloc(i32, p);
        defer a.free(members);
        const plan = try a.alloc([3]i32, p);
        defer a.free(plan);
        var tp: [ref.experts]u64 = undefined;
        var widths: [ref.experts]i32 = undefined;
        var pos: usize = 0;
        self.used = 0;
        for (&tp, &widths, f.trellis, ref.halves(.mul1), 0..) |*ptr, *k2, t, h, e| {
            ptr.* = try self.rig.input(std.mem.sliceAsBytes(t));
            k2.* = h;
            var start = pos;
            for (f.pick, 0..) |id, j| if (id == e) {
                members[pos] = @intCast(j);
                pos += 1;
            };
            while (start < pos) : (start += 16) {
                plan[self.used] = .{ @intCast(e), @intCast(start), @intCast(@min(16, pos - start)) };
                self.used += 1;
            }
        }
        const used = [1]i32{@intCast(self.used)};
        const x = try self.rig.input(std.mem.sliceAsBytes(f.x));
        const w = try self.rig.input(std.mem.sliceAsBytes(&tp));
        const h = try self.rig.input(std.mem.sliceAsBytes(&widths));
        self.args = .{};
        for ([_]u64{ x, x, w, w, h, h }) |v| self.args.add(v);
        self.args.add(try self.rig.input(std.mem.sliceAsBytes(plan[0..self.used])));
        self.args.add(try self.rig.input(std.mem.sliceAsBytes(&used)));
        self.args.add(try self.rig.input(std.mem.sliceAsBytes(members)));
        self.ids = try self.rig.input(std.mem.sliceAsBytes(f.pick));
        const scales = try a.alloc(f16, ref.experts * s.n);
        defer a.free(scales);
        @memset(scales, 1);
        self.scales = try self.rig.input(std.mem.sliceAsBytes(scales));
        self.out = try self.rig.output(self.count() * 4);
        self.old = try self.rig.scratch(self.count() * 4);
        self.tmp = try self.rig.scratch(self.count() * 4 * self.splits());
        return true;
    }

    fn splits(self: *Items) usize {
        return if (self.down) 1 else 4;
    }

    fn launch(self: *Items, base: bool) !void {
        const f = &self.fix.?;
        const s = f.shape;
        var args = self.args;
        args.add(if (base) self.tmp else self.out);
        for ([_]usize{ s.k, s.n, f.pairs(), self.splits(), 16, ref.slots, self.used, 1, 0, 1, ref.experts }) |v| args.add(@as(i32, @intCast(v)));
        const symbol: [:0]const u8 = if (base) "tf_exl3_grouped_2" else if (self.down) "tf_exl3_down_items_2" else "tf_exl3_gateup_fold_2";
        if (!base) {
            if (self.down) {
                args.add(self.scales);
                args.add(self.out);
            } else args.add(@as(i64, 0));
        }
        const n = self.used - @as(usize, @intFromBool(!base and self.short));
        try cuda.launch.launch(try self.mod.function(symbol), .{ .grid = .{ .x = @intCast(n), .y = @intCast(s.n / 128), .z = if (base) @intCast(self.splits()) else 1 }, .block = .{ .x = 128 } }, self.rig.s, &args);
    }

    pub fn run(self: *Items) !void {
        try self.launch(false);
        try self.rig.s.synchronize();
    }

    pub fn replaced(self: *Items) ![]const u8 {
        try self.launch(true);
        const f = &self.fix.?;
        if (self.down) {
            var args: cuda.Args = .{};
            for ([_]u64{ self.tmp, self.ids, self.scales, self.old, 0, 0 }) |v| args.add(v);
            for ([_]usize{ f.pairs(), f.shape.n, 1, ref.experts, ref.slots }) |v| args.add(@as(i32, @intCast(v)));
            try cuda.launch.launch(try self.mod.function("tf_exl3_down_combine"), .{ .grid = .{ .x = @intCast(f.shape.rows), .y = @intCast(f.shape.n / 128) }, .block = .{ .x = 32 * ref.slots } }, self.rig.s, &args);
            return self.rig.bytes(self.old, self.count() * 4);
        }
        // Sum the four original partials on device to retain CUDA's nonfinite bit patterns.
        var sum: cuda.Args = .{};
        sum.add(self.tmp);
        sum.add(@as(i32, 4));
        sum.add(@as(i32, @intCast(f.pairs())));
        sum.add(@as(i32, @intCast(f.shape.n)));
        sum.add(self.old);
        sum.add(@as(i32, @intCast(f.shape.n)));
        sum.add(@as(i32, 0));
        try cuda.launch.launch(self.sum_parts, .{ .grid = .{ .x = @intCast((self.count() + 255) / 256) }, .block = .{ .x = 256 } }, self.rig.s, &sum);
        return self.rig.bytes(self.old, self.count() * 4);
    }

    pub fn check(self: *Items, _: g.Gate) !?[]const u8 {
        const got = try self.rig.outputBytes();
        if (!std.mem.eql(u8, got, try self.replaced())) return "nonfinite bytes differ";
        for (0..self.count()) |i| if (!std.math.isFinite(c.read(.f32, got, i))) return null;
        return "nonfinite inputs did not reach any output";
    }

    pub fn count(self: *Items) usize {
        return self.fix.?.outputs();
    }

    fn transform(v: []f64, magnitude: bool) void {
        var step: usize = 1;
        while (step < 128) : (step *= 2) {
            for (0..v.len) |i| if (i & step == 0) {
                const a = v[i];
                const b = v[i + step];
                v[i] = a + b;
                v[i + step] = if (magnitude) a + b else a - b;
            };
        }
        for (v) |*x| x.* *= 0.08838834764831845;
    }

    pub fn reference(self: *Items, want: []f64, mag: []f64) !void {
        try self.fix.?.reference(want, mag);
        if (self.down) {
            transform(want, false);
            transform(mag, true);
        }
    }

    pub fn simulate(self: *Items, acc: c.Accum, order: g.Order, out: []f64) !void {
        try self.fix.?.simulate(acc, order, out);
        if (self.down) transform(out, false);
    }
};
