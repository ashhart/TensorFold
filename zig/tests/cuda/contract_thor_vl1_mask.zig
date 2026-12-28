//! Thor (sm_110) speculative dead-row MoE pick mask contract with planted failing controls.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const vl1 = @import("thor_vl1_mask");
const check = @import("check.zig");
const Rig = @import("contract_rig.zig").Rig;
const c = core.contract.spec;
const g = core.contract.gates;

const rule = "mask dead rows to (-1, +0.0f) across [0..top_k) while preserving live and trailing bits verbatim";

const fatbin = struct {
    pub const bytes align(16) = @embedFile("fatbin_thor_vl1_mask").*;
};

const shapes = [_]c.Shape{
    .{ .rows = 8, .n = 8, .k = 9 },
    .{ .rows = 40, .n = 8, .k = 9 },
    .{ .rows = 192, .n = 8, .k = 9 },
    .{ .rows = 320, .n = 8, .k = 8 },
};
const control_shapes = [_]c.Shape{shapes[0]};

const nan_live: f32 = @bitCast(@as(u32, 0x7fc1_2345));
const nan_dead: f32 = @bitCast(@as(u32, 0x7fc2_3456));
const nan_trail_live: f32 = @bitCast(@as(u32, 0x7fc3_4567));
const nan_trail_dead: f32 = @bitCast(@as(u32, 0x7fc4_5678));
const pos_inf: f32 = std.math.inf(f32);
const neg_inf: f32 = -std.math.inf(f32);
const neg_zero: f32 = -0.0;

const Mode = enum { real, dead_unmasked, corrupt_preserved };

fn noSums(_: c.Shape) usize {
    return 0;
}

const Case = struct {
    rig: Rig,
    f: cuda.Function,
    mode: Mode,
    shape: c.Shape = shapes[0],
    picks_dev: u64 = 0,
    wts_dev: u64 = 0,
    alive_dev: u64 = 0,
    want_picks: std.ArrayList(i32) = .empty,
    want_wts: std.ArrayList(f32) = .empty,

    fn kernel(self: *Case) g.Kernel {
        const name = switch (self.mode) {
            .real => "cuda Thor VL1 dead-row MoE pick mask",
            .dead_unmasked => "control: Thor VL1 mask with one dead row left unmasked",
            .corrupt_preserved => "control: Thor VL1 mask corrupting preserved exceptional weights",
        };
        const ctrl: ?g.Gate = switch (self.mode) {
            .real => null,
            .dead_unmasked => .shapes,
            .corrupt_preserved => .nonfinite,
        };
        return .{
            .spec = .{
                .name = name,
                .accum = .none,
                .depth = noSums,
                .out = .raw,
                .nan = .{ .stated = rule },
                .served = if (self.mode == .real) &shapes else &control_shapes,
            },
            .ctx = self,
            .vt = &vt,
            .control = ctrl,
        };
    }

    const vt = g.hooks(Case);

    pub fn prepare(self: *Case, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        self.rig.reset();
        self.shape = shape;
        const rows = shape.rows;
        const top_k = shape.n;
        const slots = shape.k;
        const total = rows * slots;
        const a = self.rig.gpu.gpa;

        const picks = try a.alloc(i32, total);
        defer a.free(picks);
        const wts = try a.alloc(f32, total);
        defer a.free(wts);
        const alive = try a.alloc(u8, rows);
        defer a.free(alive);

        var prng = std.Random.DefaultPrng.init(seed ^ @as(u64, rows));
        const rng = prng.random();
        for (0..rows) |r| {
            alive[r] = if (r <= 1) 1 else if (r == 2 and rows > 4) 1 else if (r >= rows - 2) 0 else (rng.int(u8) & 1);
            for (0..slots) |s| {
                picks[r * slots + s] = @intCast((r * 13 + s * 7) % 256);
                wts[r * slots + s] = @as(f32, @floatFromInt(s + 1)) * 0.125;
            }
        }
        if (fill == .nonfinite) {
            // Plant NaN payloads, +Inf, -Inf, and -0.0 across live routed, dead routed, and trailing slots.
            if (rows < 4 or top_k < 4 or slots <= top_k) return error.InvalidShape;
            wts[0 * slots + 0] = nan_live;
            wts[0 * slots + 1] = pos_inf;
            wts[0 * slots + 2] = neg_inf;
            wts[0 * slots + 3] = neg_zero;
            wts[(rows - 1) * slots + 0] = nan_dead;
            wts[(rows - 1) * slots + 1] = pos_inf;
            wts[(rows - 1) * slots + 2] = neg_inf;
            wts[(rows - 1) * slots + 3] = neg_zero;
            wts[0 * slots + top_k] = nan_trail_live;
            wts[1 * slots + top_k] = neg_zero;
            if (rows > 4) wts[2 * slots + top_k] = neg_inf;
            wts[(rows - 2) * slots + top_k] = pos_inf;
            wts[(rows - 1) * slots + top_k] = nan_trail_dead;
        }

        try self.want_picks.resize(a, total);
        try self.want_wts.resize(a, total);
        @memcpy(self.want_picks.items, picks);
        @memcpy(self.want_wts.items, wts);
        try vl1.referenceMaskPicks(self.want_picks.items, self.want_wts.items, alive, rows, top_k, slots);

        switch (self.mode) {
            .real => {},
            .dead_unmasked => alive[rows - 1] = 1,
            .corrupt_preserved => {
                wts[0 * slots + 0] = 0.0;
                wts[0 * slots + top_k] = 0.0;
                wts[1 * slots + top_k] = 0.0;
                if (std.mem.eql(u8, std.mem.sliceAsBytes(wts), std.mem.sliceAsBytes(self.want_wts.items))) {
                    return error.IneffectiveControl;
                }
            },
        }

        self.picks_dev = try self.rig.output(total * @sizeOf(i32));
        self.wts_dev = try self.rig.output(total * @sizeOf(f32));
        try (cuda.DeviceBuffer{ .d = self.rig.gpu.d, .ptr = self.picks_dev, .len = total * @sizeOf(i32) }).upload(0, std.mem.sliceAsBytes(picks));
        try (cuda.DeviceBuffer{ .d = self.rig.gpu.d, .ptr = self.wts_dev, .len = total * @sizeOf(f32) }).upload(0, std.mem.sliceAsBytes(wts));
        self.alive_dev = try self.rig.input(alive);
        return true;
    }

    pub fn run(self: *Case) !void {
        var args: cuda.Args = .{};
        args.add(self.picks_dev);
        args.add(self.wts_dev);
        args.add(self.alive_dev);
        args.add(@as(c_int, @intCast(self.shape.rows)));
        args.add(@as(c_int, @intCast(self.shape.n)));
        args.add(@as(c_int, @intCast(self.shape.k)));
        const blocks = try vl1.gridBlocks(self.shape.rows, self.shape.n);
        try cuda.launch.launch(
            self.f,
            .{ .grid = .{ .x = blocks, .y = 1, .z = 1 }, .block = .{ .x = vl1.threads } },
            self.rig.s,
            &args,
        );
        try self.rig.s.synchronize();
    }

    pub fn check(self: *Case, at: g.Gate) !?[]const u8 {
        const a = self.rig.gpu.gpa;
        const rows = self.shape.rows;
        const top_k = self.shape.n;
        const slots = self.shape.k;
        const total = rows * slots;
        const got_picks = try a.alloc(i32, total);
        defer a.free(got_picks);
        const got_wts = try a.alloc(f32, total);
        defer a.free(got_wts);
        try (cuda.DeviceBuffer{ .d = self.rig.gpu.d, .ptr = self.picks_dev, .len = total * @sizeOf(i32) }).download(0, std.mem.sliceAsBytes(got_picks));
        try (cuda.DeviceBuffer{ .d = self.rig.gpu.d, .ptr = self.wts_dev, .len = total * @sizeOf(f32) }).download(0, std.mem.sliceAsBytes(got_wts));
        if (!std.mem.eql(i32, got_picks, self.want_picks.items)) return rule;
        if (!std.mem.eql(u8, std.mem.sliceAsBytes(got_wts), std.mem.sliceAsBytes(self.want_wts.items))) return rule;
        if (at == .nonfinite) {
            for (0..4) |s| if (@as(u32, @bitCast(got_wts[(rows - 1) * slots + s])) != 0) return rule;
            if (@as(u32, @bitCast(got_wts[0 * slots + 0])) != @as(u32, @bitCast(nan_live))) return rule;
            if (@as(u32, @bitCast(got_wts[0 * slots + 3])) != @as(u32, @bitCast(neg_zero))) return rule;
            if (@as(u32, @bitCast(got_wts[0 * slots + top_k])) != @as(u32, @bitCast(nan_trail_live))) return rule;
            if (@as(u32, @bitCast(got_wts[1 * slots + top_k])) != @as(u32, @bitCast(neg_zero))) return rule;
            if (@as(u32, @bitCast(got_wts[(rows - 1) * slots + top_k])) != @as(u32, @bitCast(nan_trail_dead))) return rule;
        }
        return null;
    }

    pub fn count(self: *Case) usize {
        return self.shape.rows * self.shape.k * @sizeOf(i32);
    }

    pub fn reference(_: *Case, _: []f64, _: []f64) !void {}

    fn deinit(self: *Case) void {
        const a = self.rig.gpu.gpa;
        self.want_picks.deinit(a);
        self.want_wts.deinit(a);
        self.rig.deinit();
    }
};

pub fn run(gpu: check.Gpu) !void {
    if (try gpu.d.currentCapability() != vl1.capability) return;
    if (fatbin.bytes.len == 0) return;
    var stream = try cuda.Stream.init(gpu.d, false);
    defer stream.deinit();
    var mod = try cuda.Module.load(gpu.d, &fatbin.bytes);
    defer mod.unload();
    const f = try mod.function(vl1.symbol);
    var real: Case = .{ .rig = .{ .gpu = gpu, .s = stream }, .f = f, .mode = .real };
    defer real.deinit();
    var ctl_dead: Case = .{ .rig = .{ .gpu = gpu, .s = stream }, .f = f, .mode = .dead_unmasked };
    defer ctl_dead.deinit();
    var ctl_exc: Case = .{ .rig = .{ .gpu = gpu, .s = stream }, .f = f, .mode = .corrupt_preserved };
    defer ctl_exc.deinit();
    var tally: g.Tally = .{};
    try g.runAll(gpu.gpa, &.{ real.kernel(), ctl_dead.kernel(), ctl_exc.kernel() }, 0x7631, &tally);
    std.debug.print("SUMMARY thor_vl1_mask: {d} pass, {d} fail; {d} controls red, {d} missed\n", .{
        tally.passed, tally.failed, tally.caught, tally.missed,
    });
    try check.expect(tally.problems() == 0, "Thor VL1 dead-row mask contract: {d} failures", .{tally.problems()});
}
