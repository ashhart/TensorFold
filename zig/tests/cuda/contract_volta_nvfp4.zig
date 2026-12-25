//! Volta (sm_70) NVFP4 expert contract: row1 and FACT tiles replace nvfp4_expert_kernel bit for bit.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const check = @import("check.zig");
const rig_ = @import("contract_rig.zig");

const contract = core.contract;
const c = contract.spec;
const g = contract.gates;
const fx = cuda.experts.Nvfp4Experts;
const grouped = cuda.grouped;

pub const Kind = enum { row1_up, row1_down, fact_up, fact_down, ctl_row1_up, ctl_row1_down, ctl_fact_up, ctl_fact_down };

const experts = 4;
const slots = 2;
const rule = "as the decode form it replaces gives them: NaN and infinite global scales, a NaN block scale, NaN and infinite inputs";
const why = "a bf16 sum that collapses moves the output by about itself, and the epilogue's three bf16 roundings already allow 3 u of it: at most 1 / (3 u) = 85x is provable";

fn isDown(kind: Kind) bool {
    return kind == .row1_down or kind == .fact_down or kind == .ctl_row1_down or kind == .ctl_fact_down;
}

fn isFact(kind: Kind) bool {
    return kind == .fact_up or kind == .fact_down or kind == .ctl_fact_up or kind == .ctl_fact_down;
}

fn isControl(kind: Kind) bool {
    return kind == .ctl_row1_up or kind == .ctl_row1_down or kind == .ctl_fact_up or kind == .ctl_fact_down;
}

/// Each 16-input block's mma (16 products) and its fma into the running sum, blocks in ascending K.
fn depth(s: c.Shape) usize {
    return s.k / 16 + 16;
}

const up_served = [_]c.Shape{
    .{ .rows = 1, .n = 512, .k = 2048 },
    .{ .rows = 4, .n = 512, .k = 2048 },
    .{ .rows = 8, .n = 512, .k = 2048 },
    .{ .rows = 16, .n = 512, .k = 2048 },
    .{ .rows = 1, .n = 640, .k = 2560 },
    .{ .rows = 4, .n = 640, .k = 2560 },
    .{ .rows = 16, .n = 640, .k = 2560 },
};

const down_served = [_]c.Shape{
    .{ .rows = 1, .n = 2048, .k = 512 },
    .{ .rows = 4, .n = 2048, .k = 512 },
    .{ .rows = 8, .n = 2048, .k = 512 },
    .{ .rows = 16, .n = 2048, .k = 512 },
    .{ .rows = 1, .n = 2560, .k = 640 },
    .{ .rows = 4, .n = 2560, .k = 640 },
    .{ .rows = 16, .n = 2560, .k = 640 },
};

const fact_up_served = [_]c.Shape{
    .{ .rows = 1, .n = 512, .k = 2048 },
    .{ .rows = 32, .n = 512, .k = 2048 },
    .{ .rows = 65, .n = 512, .k = 2048 },
    .{ .rows = 1, .n = 640, .k = 2560 },
    .{ .rows = 65, .n = 640, .k = 2560 },
};

const fact_down_served = [_]c.Shape{
    .{ .rows = 1, .n = 2048, .k = 512 },
    .{ .rows = 32, .n = 2048, .k = 512 },
    .{ .rows = 65, .n = 2048, .k = 512 },
    .{ .rows = 1, .n = 2560, .k = 640 },
    .{ .rows = 65, .n = 2560, .k = 640 },
};

pub fn spec(kind: Kind) c.Spec {
    const unit = [3]c.Tile{ .{ .size = 16 / slots }, .{ .size = 32, .step = 32, .min = 32 }, .{ .size = 32, .step = 32, .min = 32 } };
    const fact_up_tiles = [3]c.Tile{ .{ .size = 64 / slots }, .{ .size = 128, .step = 32, .min = 32 }, .{ .size = 64, .step = 32, .min = 32 } };
    const fact_down_tiles = [3]c.Tile{ .{ .size = 64 / slots }, .{ .size = 256, .step = 32, .min = 32 }, .{ .size = 64, .step = 32, .min = 32 } };
    return switch (kind) {
        .row1_up => .{ .name = "volta nvfp4 experts small-item gate-up tf_nvfp4_sm70_row1_up", .accum = .f32, .depth = depth, .ops = 1, .mids = 3, .out = .bf16, .replaces = "nvfp4_expert_kernel<2, 2, 4>", .nan = .{ .stated = rule }, .tiles = unit, .served = &up_served, .sums = .{ .bf16 = 30, .why = why } },
        .row1_down => .{ .name = "volta nvfp4 experts small-item down tf_nvfp4_sm70_row1_down", .accum = .f32, .depth = depth, .ops = 1, .out = .f32, .replaces = "nvfp4_expert_kernel<1, 0, 4>", .nan = .{ .stated = rule }, .tiles = unit, .served = &down_served },
        .fact_up => .{ .name = "volta nvfp4 experts prompt gate-up tf_nvfp4_fact_swiglu", .accum = .f32, .depth = depth, .ops = 1, .mids = 3, .out = .bf16, .replaces = "nvfp4_expert_kernel<2, 2, 4>", .nan = .{ .stated = rule }, .tiles = fact_up_tiles, .served = &fact_up_served, .sums = .{ .bf16 = 30, .why = why } },
        .fact_down => .{ .name = "volta nvfp4 experts prompt down tf_nvfp4_fact_down_f32", .accum = .f32, .depth = depth, .ops = 1, .out = .f32, .replaces = "nvfp4_expert_kernel<1, 0, 4>", .nan = .{ .stated = rule }, .tiles = fact_down_tiles, .served = &fact_down_served },
        .ctl_row1_up => .{ .name = "control: volta tf_nvfp4_sm70_row1_up truncating multi-row items to cnt=1", .accum = .f32, .depth = depth, .ops = 1, .mids = 3, .out = .bf16, .replaces = "nvfp4_expert_kernel<2, 2, 4>", .nan = .{ .stated = rule }, .tiles = unit, .served = up_served[2..3] },
        .ctl_row1_down => .{ .name = "control: volta tf_nvfp4_sm70_row1_down truncating multi-row items to cnt=1", .accum = .f32, .depth = depth, .ops = 1, .out = .f32, .replaces = "nvfp4_expert_kernel<1, 0, 4>", .nan = .{ .stated = rule }, .tiles = unit, .served = down_served[2..3] },
        .ctl_fact_up => .{ .name = "control: volta tf_nvfp4_fact_swiglu truncating prompt items to cnt<=16", .accum = .f32, .depth = depth, .ops = 1, .mids = 3, .out = .bf16, .replaces = "nvfp4_expert_kernel<2, 2, 4>", .nan = .{ .stated = rule }, .tiles = fact_up_tiles, .served = fact_up_served[2..3] },
        .ctl_fact_down => .{ .name = "control: volta tf_nvfp4_fact_down_f32 truncating prompt items to cnt<=16", .accum = .f32, .depth = depth, .ops = 1, .out = .f32, .replaces = "nvfp4_expert_kernel<1, 0, 4>", .nan = .{ .stated = rule }, .tiles = fact_down_tiles, .served = fact_down_served[2..3] },
    };
}

pub const Row1 = struct {
    rig: rig_.Rig,
    kind: Kind,
    k: *const fx,
    router: grouped.Router,
    shape: c.Shape = undefined,
    x: []u16 = &.{},
    codes: []u8 = &.{},
    scales: []u8 = &.{},
    globals: [experts * 2]f32 = undefined,
    picks: []i32 = &.{},
    allow_extra: []f64 = &.{},
    wd: u64 = 0,
    sd: u64 = 0,
    xd: u64 = 0,
    plan: grouped.Plan = undefined,
    cut_plan: grouped.Plan = undefined,
    wide: grouped.Plan = undefined,
    cut_wide: grouped.Plan = undefined,
    out: u64 = 0,
    base: u64 = 0,
    msg: [160]u8 = undefined,

    const vt = g.hooks(Row1);

    pub fn kernel(self: *Row1) g.Kernel {
        return .{ .spec = spec(self.kind), .ctx = self, .vt = &vt, .control = if (isControl(self.kind)) .shapes else null };
    }

    pub fn deinit(self: *Row1) void {
        self.free();
        self.rig.deinit();
    }

    fn free(self: *Row1) void {
        const a = self.rig.gpu.gpa;
        a.free(self.x);
        a.free(self.codes);
        a.free(self.scales);
        a.free(self.picks);
        a.free(self.allow_extra);
        self.x = &.{};
        self.codes = &.{};
        self.scales = &.{};
        self.picks = &.{};
        self.allow_extra = &.{};
    }

    fn parts(self: *const Row1) usize {
        return if (isDown(self.kind)) 1 else 2;
    }

    fn pairs(self: *const Row1) usize {
        return self.shape.rows * slots;
    }

    fn xRows(self: *const Row1) usize {
        return if (!isDown(self.kind)) self.shape.rows else self.pairs();
    }

    fn row(self: *const Row1, pair: usize) usize {
        return if (!isDown(self.kind)) pair / slots else pair;
    }

    fn codesOf(self: *const Row1, e: usize, part: usize) []u8 {
        const per = self.shape.n * self.shape.k / 2;
        return self.codes[(e * self.parts() + part) * per ..][0..per];
    }

    fn scalesOf(self: *const Row1, e: usize, part: usize) []u8 {
        const per = self.shape.n * self.shape.k / 16;
        return self.scales[(e * self.parts() + part) * per ..][0..per];
    }

    fn route(self: *Row1, ids: u64, tile_size: usize, zeros: []const u8) !grouped.Plan {
        const blocks = (self.pairs() + 1023) / 1024;
        const p: grouped.Plan = .{
            .members = try self.rig.input(zeros[0 .. self.pairs() * 4]),
            .items = try self.rig.input(zeros[0 .. grouped.maxItems(self.pairs(), experts, tile_size) * 12]),
            .counts = try self.rig.input(zeros[0..8]),
            .rank = try self.rig.scratch(self.pairs() * 4),
            .hist = try self.rig.scratch(blocks * experts * 4),
        };
        try self.router.route(self.rig.s, ids, self.pairs(), experts, tile_size, p);
        return p;
    }

    pub fn prepare(self: *Row1, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n == 0 or shape.n % 32 != 0 or shape.k == 0 or shape.k % 32 != 0) return false;
        self.free();
        self.rig.reset();
        self.shape = shape;
        const a = self.rig.gpu.gpa;
        const n = shape.n;
        const k = shape.k;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        self.x = try a.alloc(u16, self.xRows() * k);
        self.codes = try a.alloc(u8, experts * self.parts() * n * k / 2);
        self.scales = try a.alloc(u8, experts * self.parts() * n * k / 16);
        self.picks = try a.alloc(i32, self.pairs());
        self.allow_extra = try a.alloc(f64, self.count());
        rng.bytes(self.codes);
        for (self.scales) |*s| s.* = 0x20 + rng.uintLessThan(u8, 0x28);
        for (&self.globals) |*v| v.* = 0.005 + rng.float(f32) * 0.03;
        for (self.x) |*v| v.* = c.toBf16((rng.float(f32) - 0.5) * 2);
        for (self.picks, 0..) |*p, i| p.* = @intCast(if (i < experts) i else rng.uintLessThan(usize, experts));
        switch (fill) {
            .random => {},
            .nonfinite => {
                self.globals[1 * self.parts()] = std.math.nan(f32);
                self.globals[2 * self.parts()] = std.math.inf(f32);
                self.scales[0] = 0x7f;
                self.x[(self.xRows() - 1) * k] = c.toBf16(std.math.nan(f32));
                if (self.xRows() > 1) self.x[(self.xRows() - 2) * k + 1] = c.toBf16(std.math.inf(f32));
            },
            .stress => self.stress(rng),
        }
        self.xd = try self.rig.input(std.mem.sliceAsBytes(self.x));
        const per = fx.bytes(1, n, k, self.parts()) / 4;
        const words = try a.alloc(u32, experts * per);
        defer a.free(words);
        for (0..experts) |e| {
            const o = words[e * per ..][0..per];
            if (self.parts() == 2) fx.packGateUp(o, .{ self.codesOf(e, 0), self.scalesOf(e, 0) }, .{ self.codesOf(e, 1), self.scalesOf(e, 1) }, n, k) else fx.packOne(o, self.codesOf(e, 0), self.scalesOf(e, 0), n, k);
        }
        self.wd = try self.rig.input(std.mem.sliceAsBytes(words));
        self.sd = try self.rig.input(std.mem.sliceAsBytes(self.globals[0 .. experts * self.parts()]));
        const ids = try self.rig.input(std.mem.sliceAsBytes(self.picks));
        const pt_wide = cuda.experts.promptTile(.nvfp4);
        const max_it = grouped.maxItems(self.pairs(), experts, 16);
        const max_wide = grouped.maxItems(self.pairs(), experts, pt_wide);
        const zeros = try a.alloc(u8, @max(self.pairs() * 4, max_it * 12, max_wide * 12, 8));
        defer a.free(zeros);
        @memset(zeros, 0);
        self.plan = try self.route(ids, 16, zeros);
        self.wide = if (isFact(self.kind)) try self.route(ids, pt_wide, zeros) else self.plan;
        try self.rig.s.synchronize();
        self.cut_plan = self.plan;
        self.cut_wide = self.wide;
        if (isControl(self.kind)) {
            const src_plan = if (isFact(self.kind)) self.wide else self.plan;
            const src_max = if (isFact(self.kind)) max_wide else max_it;
            const cap_cnt: i32 = if (isFact(self.kind)) 16 else 1;
            var counts: [2]i32 = undefined;
            @memcpy(std.mem.asBytes(&counts), try self.rig.bytes(src_plan.counts, 8));
            const n_it: usize = @intCast(@max(counts[0], 0));
            const buf = try a.alloc(i32, src_max * 3);
            defer a.free(buf);
            @memcpy(std.mem.sliceAsBytes(buf), try self.rig.bytes(src_plan.items, src_max * 12));
            for (0..@min(n_it, src_max)) |it| buf[3 * it + 2] = @min(buf[3 * it + 2], cap_cnt);
            const cut_items = try self.rig.input(std.mem.sliceAsBytes(buf));
            if (isFact(self.kind)) self.cut_wide.items = cut_items else self.cut_plan.items = cut_items;
        }
        self.out = try self.rig.output(self.outBytes());
        self.base = try self.rig.scratch(self.outBytes());
        return true;
    }

    fn stress(self: *Row1, rng: std.Random) void {
        const k = self.shape.k;
        @memset(self.scales, 0x38);
        @memset(&self.globals, 1);
        for (0..self.xRows()) |r| for (0..k / 2) |i| {
            const v: f32 = @floatFromInt(128 + rng.uintLessThan(u32, 128));
            self.x[r * k + i] = c.toBf16(v);
            self.x[r * k + k / 2 + i] = c.toBf16(if (i == 0) v - 1 else v);
        };
        for (0..experts * self.parts() * self.shape.n) |j| for (0..k / 2) |i| {
            const v: u8 = if (rng.boolean()) 6 else 7;
            put(self.codes[j * k / 2 ..], i, v);
            put(self.codes[j * k / 2 ..], k / 2 + i, v | 8);
        };
    }

    fn put(codes: []u8, i: usize, v: u8) void {
        const b = &codes[i / 2];
        b.* = if (i % 2 == 0) (b.* & 0xf0) | v else (b.* & 0x0f) | v << 4;
    }

    fn weight(self: *const Row1, e: usize, part: usize, j: usize, i: usize) f64 {
        const k = self.shape.k;
        const b = self.codesOf(e, part)[j * k / 2 + i / 2];
        const nib: u4 = @truncate(if (i % 2 == 0) b & 0xf else b >> 4);
        return core.quant.nvfp4.e2m1(nib) * core.quant.fp8.e4m3(self.scalesOf(e, part)[j * k / 16 + i / 16]);
    }

    fn terms(self: *const Row1, p: usize, part: usize, j: usize, t: []f64) void {
        const e: usize = @intCast(self.picks[p]);
        const xr = self.x[self.row(p) * self.shape.k ..][0..self.shape.k];
        for (t, 0..) |*o, i| o.* = @as(f64, c.fromBf16(xr[i])) * self.weight(e, part, j, i);
    }

    fn outBytes(self: *const Row1) usize {
        return self.count() * c.size(spec(self.kind).out);
    }

    pub fn count(self: *const Row1) usize {
        return self.pairs() * self.shape.n;
    }

    fn layer(self: *const Row1) cuda.experts.Layer {
        const up = !isDown(self.kind);
        return .{ .format = .nvfp4, .up = self.wd, .down = self.wd, .up_scale = self.sd, .down_scale = self.sd, .width = if (up) self.shape.n else self.shape.k, .dims = if (up) self.shape.k else self.shape.n, .experts = experts };
    }

    fn launch(self: *Row1, candidate: bool, out: u64) !void {
        const up = !isDown(self.kind);
        const in: cuda.experts.Rows = .{ .x = self.xd, .stride = self.shape.k, .slots = if (up) slots else 0 };
        const epi: cuda.experts.Epi = if (up) .up else .down_f32;
        const items = grouped.maxItems(self.pairs(), experts, 16);
        if (candidate and isFact(self.kind)) {
            const wide_items = grouped.maxItems(self.pairs(), experts, cuda.experts.promptTile(.nvfp4));
            try self.k.runFact(self.rig.s, epi, in, self.layer(), self.cut_wide, out, wide_items, -1);
        } else if (candidate) {
            try cuda.experts_waves.runRow1(self.k, self.rig.s, epi, in, self.layer(), self.cut_plan, out, items, -1);
        } else {
            try self.k.run(self.rig.s, epi, in, self.layer(), self.plan, out, items, -1);
        }
        try self.rig.s.synchronize();
    }

    pub fn run(self: *Row1) !void {
        try self.launch(true, self.out);
    }

    pub fn replaced(self: *Row1) ![]const u8 {
        try self.launch(false, self.base);
        return self.rig.bytes(self.base, self.outBytes());
    }

    pub fn check(self: *Row1, _: g.Gate) !?[]const u8 {
        const a = self.rig.gpu.gpa;
        const got = try a.dupe(u8, try self.rig.outputBytes());
        defer a.free(got);
        const want = try self.replaced();
        if (std.mem.indexOfDiff(u8, got, want)) |at| return try std.fmt.bufPrint(&self.msg, "byte {d} of {d} differs from {s}'s", .{ at, got.len, spec(self.kind).replaces.? });
        const out = spec(self.kind).out;
        for (0..got.len / c.size(out)) |i| if (c.classOf(c.read(out, got, i)) != .finite) return null;
        return try std.fmt.bufPrint(&self.msg, "no output is non-finite: the planted values prove nothing", .{});
    }

    fn silu(v: f64) f64 {
        return v / (1 + @exp(-v));
    }

    fn epilogue(self: *const Row1, p: usize, s0: f64, s1: f64) f64 {
        const e: usize = @intCast(self.picks[p]);
        if (isDown(self.kind)) return s0 * self.globals[e];
        const gv = c.fromBf16(c.toBf16(@floatCast(s0 * self.globals[e * 2])));
        const uv = c.fromBf16(c.toBf16(@floatCast(s1 * self.globals[e * 2 + 1])));
        return c.fromBf16(c.toBf16(@floatCast(silu(gv)))) * uv;
    }

    pub fn reference(self: *Row1, want: []f64, mag: []f64) !void {
        const a = self.rig.gpu.gpa;
        const t = try a.alloc(f64, self.shape.k);
        defer a.free(t);
        const n = self.shape.n;
        for (0..self.pairs()) |p| for (0..n) |j| {
            const e: usize = @intCast(self.picks[p]);
            const o = p * n + j;
            var sum = [2]f64{ 0, 0 };
            var abs = [2]f64{ 0, 0 };
            for (0..self.parts()) |part| {
                self.terms(p, part, j, t);
                for (t) |v| {
                    sum[part] += v;
                    abs[part] += @abs(v);
                }
            }
            if (isDown(self.kind)) {
                const gl = self.globals[e];
                want[o] = sum[0] * gl;
                mag[o] = @abs(gl) * abs[0];
                self.allow_extra[o] = 0;
                continue;
            }
            const gs = sum[0] * self.globals[e * 2];
            const us = sum[1] * self.globals[e * 2 + 1];
            want[o] = silu(gs) * us;
            mag[o] = 1.1 * @abs(us) * @abs(self.globals[e * 2]) * abs[0] + @abs(silu(gs)) * @abs(self.globals[e * 2 + 1]) * abs[1];
            self.allow_extra[o] = 0x1p-8 * (1.1 * @abs(gs) * @abs(us) + 2 * @abs(silu(gs)) * @abs(us)) * 1.01;
        };
    }

    pub fn bounds(self: *Row1, _: []const f64, _: []const f64, allow: []f64) !void {
        for (allow, self.allow_extra) |*l, x| l.* += x;
    }

    pub fn simulate(self: *Row1, acc: c.Accum, order: g.Order, out: []f64) !void {
        const a = self.rig.gpu.gpa;
        const t = try a.alloc(f64, self.shape.k);
        defer a.free(t);
        const n = self.shape.n;
        for (0..self.pairs()) |p| for (0..n) |j| {
            var s = [2]f64{ 0, 0 };
            for (0..self.parts()) |part| {
                self.terms(p, part, j, t);
                s[part] = contract.rows.sumIn(acc, order, t);
            }
            out[p * n + j] = self.epilogue(p, s[0], s[1]);
        };
    }
};

pub const Group = struct {
    a: std.mem.Allocator,
    exp_mod: cuda.Module,
    router: grouped.Router,
    k: fx,
    entries: [kinds.len]Row1,

    const kinds = std.enums.values(Kind);

    pub fn create(a: std.mem.Allocator, gpu: check.Gpu, stream: cuda.Stream, kernels: *std.ArrayList(g.Kernel)) !*Group {
        const self = try a.create(Group);
        errdefer a.destroy(self);
        const sms: usize = @intCast(try gpu.ctx.attribute(.multiprocessor_count));
        self.a = a;
        self.exp_mod = try cuda.Module.load(gpu.d, cuda.kernels.experts);
        errdefer self.exp_mod.unload();
        self.router = try grouped.Router.resolve(self.exp_mod);
        self.k = try fx.loadWarps(gpu.d, sms, 4);
        errdefer self.k.unload();
        try check.expect(self.k.row1.fns[0].handle != null and self.k.row1.fns[1].handle != null, "volta nvfp4 row1 symbols resolved", .{});
        for (&self.entries, kinds) |*x, kind| x.* = .{ .rig = .{ .gpu = gpu, .s = stream }, .kind = kind, .k = &self.k, .router = self.router };
        errdefer for (&self.entries) |*x| x.deinit();
        for (&self.entries) |*x| try kernels.append(a, x.kernel());
        return self;
    }

    pub fn destroy(self: *Group) void {
        for (&self.entries) |*x| x.deinit();
        self.k.unload();
        self.exp_mod.unload();
        self.a.destroy(self);
    }
};
