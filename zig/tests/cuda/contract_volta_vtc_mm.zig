//! Volta (sm_70) VTC FP16 Tensor Core contract (part 1): qmmf_vtc and nvfp4_experts_vtc, with controls.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const check = @import("check.zig");
const rig_ = @import("contract_rig.zig");

const c = core.contract.spec;
const g = core.contract.gates;
const Dense = core.contract.dense.Dense;
const q = cuda.qmmf;
const fx = cuda.experts.Nvfp4Experts;
const grouped = cuda.grouped;

fn qmmfDepth(s: c.Shape) usize {
    return s.k / 16 + s.k / 128 + 24;
}

fn expDepth(s: c.Shape) usize {
    return s.k / 16 + 16;
}

fn bf16Stress(rng: std.Random, n: usize, k: usize, out: []f32) void {
    for (0..n) |j| for (0..k / 2) |i| {
        const v: f32 = @floatFromInt(1 + rng.uintLessThan(u32, 7));
        out[j * k + i] = v;
        out[j * k + k / 2 + i] = -v;
    };
}

const QmmfKind = enum { fp4_bf16, fp4_f32, bf16_bf16, bf16_f32, ctl_fp4, ctl_bf16 };

const qmmf_served = [_]c.Shape{
    .{ .rows = 8, .n = 640, .k = 2048 },
    .{ .rows = 1, .n = 640, .k = 2048 },
    .{ .rows = 16, .n = 2048, .k = 2048 },
    .{ .rows = 64, .n = 640, .k = 2560 },
    .{ .rows = 128, .n = 320, .k = 2560 },
};

const VtcQmmf = struct {
    rig: rig_.Rig,
    lane: *const q.Lane,
    kind: QmmfKind,
    fill: g.Fill = .random,
    d: ?Dense = null,
    w: q.Weight = undefined,
    x: u64 = 0,
    out: u64 = 0,
    part: u64 = 0,
    row0: u64 = 0,
    row0_part: u64 = 0,

    const vt = g.hooks(VtcQmmf);

    fn isFp4(kind: QmmfKind) bool {
        return kind == .fp4_bf16 or kind == .fp4_f32 or kind == .ctl_fp4;
    }

    fn isF32(kind: QmmfKind) bool {
        return kind == .fp4_f32 or kind == .bf16_f32;
    }

    fn isControl(kind: QmmfKind) bool {
        return kind == .ctl_fp4 or kind == .ctl_bf16;
    }

    pub fn deinit(self: *VtcQmmf) void {
        if (self.d) |d| d.deinit();
        self.d = null;
        self.rig.deinit();
    }

    pub fn kernel(self: *VtcQmmf) g.Kernel {
        const name = switch (self.kind) {
            .fp4_bf16 => "volta vtc qmmf_vtc NVFP4 (bf16 out, row-invariant)",
            .fp4_f32 => "volta vtc qmmf_vtc NVFP4 (fp32 out, row-invariant)",
            .bf16_bf16 => "volta vtc qmmf_vtc BF16 (bf16 out, row-invariant)",
            .bf16_f32 => "volta vtc qmmf_vtc BF16 (fp32 out, row-invariant)",
            .ctl_fp4 => "control: volta vtc qmmf_vtc NVFP4 scaled 1.5x",
            .ctl_bf16 => "control: volta vtc qmmf_vtc BF16 scaled 1.5x",
        };
        const out_t: c.Elem = if (isF32(self.kind)) .f32 else .bf16;
        const served: []const c.Shape = if (isControl(self.kind)) qmmf_served[0..2] else &qmmf_served;
        return .{
            .ctx = self,
            .vt = &vt,
            .control = if (isControl(self.kind)) .shapes else null,
            .spec = .{
                .name = name,
                .accum = .f32,
                .depth = qmmfDepth,
                .ops = 1,
                .out = out_t,
                .tiles = .{ .{ .size = 16 }, .{ .size = 64 }, .{ .size = 64, .step = 64, .min = 64 } },
                .served = served,
            },
        };
    }

    pub fn prepare(self: *VtcQmmf, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (self.d) |d| d.deinit();
        self.d = null;
        self.rig.reset();
        self.fill = fill;
        if (shape.rows == 0 or shape.n == 0 or shape.k < 512 or shape.k % 64 != 0) return false;
        const a = self.rig.gpu.gpa;
        const d = try Dense.init(a, shape, 1);
        self.d = d;
        const step: f32 = if (isFp4(self.kind)) 32 else 16;
        d.fillX(fill, seed, step);
        var prng = std.Random.DefaultPrng.init(seed ^ 0x70c0);
        const rng = prng.random();
        if (isFp4(self.kind)) {
            const codes = try a.alloc(u8, shape.n * shape.k / 2);
            defer a.free(codes);
            const scales = try a.alloc(u8, shape.n * (shape.k / 16));
            defer a.free(scales);
            for (codes) |*v| v.* = rng.int(u8);
            if (fill == .stress) {
                for (codes) |*v| {
                    v.* &= 0x77;
                    if ((v.* & 7) == 0) v.* |= 1;
                    if ((v.* & 0x70) == 0) v.* |= 0x10;
                }
                for (0..shape.n) |n| for (shape.k / 2..shape.k) |k| {
                    const from = n * shape.k + k - shape.k / 2;
                    const nib = ((codes[from / 2] >> @as(u3, @intCast((from & 1) * 4))) & 15) | 8;
                    const at = n * shape.k + k;
                    if (k % 2 == 0) codes[at / 2] = nib else codes[at / 2] |= nib << 4;
                };
            }
            for (scales) |*v| v.* = if (fill == .stress) 0x38 else 0x20 + rng.uintLessThan(u8, 0x28);
            const global: f32 = if (fill == .stress or isF32(self.kind) or isControl(self.kind)) 1.0 else 0.015625;
            for (0..shape.n) |n| for (0..shape.k) |k| {
                const at = n * shape.k + k;
                const nib = (codes[at / 2] >> @as(u3, @intCast((at & 1) * 4))) & 15;
                d.w[at] = core.quant.nvfp4.e2m1(nib) * core.quant.fp8.e4m3(scales[n * (shape.k / 16) + k / 16]) * global;
            };
            const npad = cuda.nvfp4.padded(shape.n);
            const words = try a.alloc(u32, npad * shape.k / 8);
            defer a.free(words);
            const ps = try a.alloc(u8, npad * (shape.k / 16));
            defer a.free(ps);
            cuda.nvfp4.packWords(words, codes, shape.n, shape.k);
            cuda.nvfp4.packScales(ps, scales, shape.n, shape.k);
            self.w = cuda.nvfp4.weight(try self.rig.input(std.mem.sliceAsBytes(words)), try self.rig.input(ps), global, shape.n, shape.k);
        } else {
            const vals = try a.alloc(f32, shape.n * shape.k);
            defer a.free(vals);
            if (fill == .stress) bf16Stress(rng, shape.n, shape.k, vals) else for (vals) |*v| {
                v.* = rng.float(f32) * 4 - 2;
            }
            const bits = try a.alloc(u16, vals.len);
            defer a.free(bits);
            for (bits, vals, d.w) |*b, v, *w| {
                b.* = c.toBf16(v);
                w.* = c.fromBf16(b.*);
            }
            const npad = (shape.n + 127) / 128 * 128;
            const tiled = try a.alloc(u16, npad * shape.k);
            defer a.free(tiled);
            q.packBf16(tiled, bits, shape.n, shape.k);
            self.w = cuda.modelopt.bf16Weight(try self.rig.input(std.mem.sliceAsBytes(tiled)), shape.n, shape.k);
        }
        const elem: usize = if (isF32(self.kind)) 4 else 2;
        self.x = try self.rig.input(std.mem.sliceAsBytes(d.x));
        self.out = try self.rig.output(d.outputs() * elem);
        const pb = self.lane.partBytes(shape.rows, self.w);
        self.part = if (pb == 0) 0 else try self.rig.scratch(pb);
        self.row0 = if (shape.rows > 1 and fill == .random and !isControl(self.kind)) try self.rig.scratch(shape.n * elem) else 0;
        const pb1 = if (self.row0 != 0) self.lane.partBytes(1, self.w) else 0;
        self.row0_part = if (pb1 == 0) 0 else try self.rig.scratch(pb1);
        return true;
    }

    pub fn run(self: *VtcQmmf) !void {
        const s = self.d.?.shape;
        var w = self.w;
        if (isControl(self.kind)) w.scale *= 1.5;
        const fmt: q.Out = if (isF32(self.kind)) .f32 else .bf16;
        try self.lane.matmulOut(self.rig.s, self.x, s.k, s.rows, w, self.out, fmt, self.part);
        try self.rig.s.synchronize();
        // Verify batch/tile invariance: row 0 at M>1 matches M=1 byte for byte.
        if (self.row0 != 0) {
            const elem: usize = if (isF32(self.kind)) 4 else 2;
            const row_bytes = s.n * elem;
            try self.lane.matmulOut(self.rig.s, self.x, s.k, 1, w, self.row0, fmt, self.row0_part);
            try self.rig.s.synchronize();
            const got_all = try self.rig.outputBytes();
            const got_one = try self.rig.bytes(self.row0, row_bytes);
            try check.expect(std.mem.eql(u8, got_all[0..row_bytes], got_one), "qmmf_vtc M={d} row 0 differs from M=1", .{s.rows});
        }
    }

    pub fn count(self: *const VtcQmmf) usize {
        return self.d.?.outputs();
    }

    pub fn reference(self: *VtcQmmf, want: []f64, mag: []f64) !void {
        try self.d.?.reference(want, mag);
    }

    pub fn bounds(self: *VtcQmmf, _: []const f64, mag: []const f64, allow: []f64) !void {
        if (self.fill == .random) {
            for (allow, mag) |*l, m| l.* += 0x1p-11 * m;
        }
    }

    pub fn simulate(self: *VtcQmmf, acc: c.Accum, order: g.Order, out: []f64) !void {
        try self.d.?.simulate(acc, order, out);
    }
};

const ExpKind = enum { row1_up, row1_down, fact_up, fact_down, ctl_row1_up, ctl_fact_down };

const experts_n = 4;
const slots = 2;
const exp_why = "bf16 SwiGLU epilogue allows 3 u of rounding; FP32 accumulators still beat bf16 by >= 30x";

const row1_up_served = [_]c.Shape{ .{ .rows = 4, .n = 512, .k = 2048 }, .{ .rows = 1, .n = 512, .k = 2048 }, .{ .rows = 8, .n = 640, .k = 2560 } };
const row1_dn_served = [_]c.Shape{ .{ .rows = 4, .n = 2048, .k = 512 }, .{ .rows = 1, .n = 2048, .k = 512 }, .{ .rows = 8, .n = 2560, .k = 640 } };
const fact_up_served = [_]c.Shape{ .{ .rows = 32, .n = 512, .k = 2048 }, .{ .rows = 64, .n = 640, .k = 2560 } };
const fact_dn_served = [_]c.Shape{ .{ .rows = 32, .n = 2048, .k = 512 }, .{ .rows = 64, .n = 2560, .k = 640 } };

fn silu(x: f64) f64 {
    return x / (1 + @exp(-x));
}

const VtcExperts = struct {
    rig: rig_.Rig,
    k: *const fx,
    router: grouped.Router,
    kind: ExpKind,
    fill: g.Fill = .random,
    shape: c.Shape = undefined,
    x: []u16 = &.{},
    codes: []u8 = &.{},
    scales: []u8 = &.{},
    globals: [experts_n * 2]f32 = undefined,
    picks: []i32 = &.{},
    allow_extra: []f64 = &.{},
    wd: u64 = 0,
    sd: u64 = 0,
    xd: u64 = 0,
    plan: grouped.Plan = undefined,
    cut_plan: grouped.Plan = undefined,
    out: u64 = 0,

    const vt = g.hooks(VtcExperts);

    fn isDown(kind: ExpKind) bool {
        return kind == .row1_down or kind == .fact_down or kind == .ctl_fact_down;
    }

    fn isFact(kind: ExpKind) bool {
        return kind == .fact_up or kind == .fact_down or kind == .ctl_fact_down;
    }

    fn isControl(kind: ExpKind) bool {
        return kind == .ctl_row1_up or kind == .ctl_fact_down;
    }

    fn parts(self: *const VtcExperts) usize {
        return if (isDown(self.kind)) 1 else 2;
    }

    fn pairs(self: *const VtcExperts) usize {
        return self.shape.rows * slots;
    }

    fn xRows(self: *const VtcExperts) usize {
        return if (isDown(self.kind)) self.pairs() else self.shape.rows;
    }

    fn rowOf(self: *const VtcExperts, pair: usize) usize {
        return if (isDown(self.kind)) pair else pair / slots;
    }

    fn codesOf(self: *const VtcExperts, e: usize, part: usize) []u8 {
        const per = self.shape.n * self.shape.k / 2;
        return self.codes[(e * self.parts() + part) * per ..][0..per];
    }

    fn scalesOf(self: *const VtcExperts, e: usize, part: usize) []u8 {
        const per = self.shape.n * self.shape.k / 16;
        return self.scales[(e * self.parts() + part) * per ..][0..per];
    }

    pub fn deinit(self: *VtcExperts) void {
        self.free();
        self.rig.deinit();
    }

    fn free(self: *VtcExperts) void {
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

    pub fn kernel(self: *VtcExperts) g.Kernel {
        const unit = [3]c.Tile{ .{ .size = 8 }, .{ .size = 32, .step = 32, .min = 32 }, .{ .size = 32, .step = 32, .min = 32 } };
        const s: c.Spec = switch (self.kind) {
            .row1_up => .{ .name = "volta vtc nvfp4_experts_vtc row1_up", .accum = .f32, .depth = expDepth, .ops = 1, .mids = 3, .out = .bf16, .tiles = unit, .served = &row1_up_served, .sums = .{ .bf16 = 30, .why = exp_why } },
            .row1_down => .{ .name = "volta vtc nvfp4_experts_vtc row1_down", .accum = .f32, .depth = expDepth, .ops = 1, .out = .f32, .tiles = unit, .served = &row1_dn_served },
            .fact_up => .{ .name = "volta vtc nvfp4_experts_vtc fact_swiglu", .accum = .f32, .depth = expDepth, .ops = 1, .mids = 3, .out = .bf16, .tiles = unit, .served = &fact_up_served, .sums = .{ .bf16 = 30, .why = exp_why } },
            .fact_down => .{ .name = "volta vtc nvfp4_experts_vtc fact_down_f32", .accum = .f32, .depth = expDepth, .ops = 1, .out = .f32, .tiles = unit, .served = &fact_dn_served },
            .ctl_row1_up => .{ .name = "control: volta vtc row1_up truncating multi-row items to cnt=1", .accum = .f32, .depth = expDepth, .ops = 1, .mids = 3, .out = .bf16, .tiles = unit, .served = row1_up_served[2..3] },
            .ctl_fact_down => .{ .name = "control: volta vtc fact_down_f32 scaled 1.5x", .accum = .f32, .depth = expDepth, .ops = 1, .out = .f32, .tiles = unit, .served = fact_dn_served[0..1] },
        };
        return .{ .spec = s, .ctx = self, .vt = &vt, .control = if (isControl(self.kind)) .shapes else null };
    }

    pub fn count(self: *const VtcExperts) usize {
        return self.pairs() * self.shape.n;
    }

    fn route(self: *VtcExperts, ids: u64, zeros: []const u8, pt: usize) !grouped.Plan {
        const blocks = (self.pairs() + 1023) / 1024;
        const p: grouped.Plan = .{
            .members = try self.rig.input(zeros[0 .. self.pairs() * 4]),
            .items = try self.rig.input(zeros[0 .. grouped.maxItems(self.pairs(), experts_n, pt) * 12]),
            .counts = try self.rig.input(zeros[0..8]),
            .rank = try self.rig.scratch(self.pairs() * 4),
            .hist = try self.rig.scratch(blocks * experts_n * 4),
        };
        try self.router.route(self.rig.s, ids, self.pairs(), experts_n, pt, p);
        return p;
    }

    fn fillStress(self: *VtcExperts, rng: std.Random) void {
        const k = self.shape.k;
        @memset(self.scales, 0x38);
        @memset(&self.globals, 1.0);
        for (0..self.xRows()) |r| for (0..k / 2) |i| {
            const v: f32 = @floatFromInt(128 + rng.uintLessThan(u32, 128));
            self.x[r * k + i] = c.toBf16(v);
            self.x[r * k + k / 2 + i] = c.toBf16(if (i == 0) v - 1 else v);
        };
        for (0..experts_n * self.parts() * self.shape.n) |j| for (0..k / 2) |i| {
            const v: u8 = if (rng.boolean()) 6 else 7;
            const c0 = &self.codes[j * (k / 2) + i / 2];
            c0.* = if (i % 2 == 0) (c0.* & 0xf0) | v else (c0.* & 0x0f) | (v << 4);
            const c1 = &self.codes[j * (k / 2) + (k / 2 + i) / 2];
            const nv = v | 8;
            c1.* = if ((k / 2 + i) % 2 == 0) (c1.* & 0xf0) | nv else (c1.* & 0x0f) | (nv << 4);
        };
    }

    pub fn prepare(self: *VtcExperts, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n == 0 or shape.n % 32 != 0 or shape.k == 0 or shape.k % 32 != 0) return false;
        self.free();
        self.rig.reset();
        self.fill = fill;
        self.shape = shape;
        const a = self.rig.gpu.gpa;
        const n = shape.n;
        const k = shape.k;
        var prng = std.Random.DefaultPrng.init(seed ^ 0x70e1);
        const rng = prng.random();
        self.x = try a.alloc(u16, self.xRows() * k);
        self.codes = try a.alloc(u8, experts_n * self.parts() * n * k / 2);
        self.scales = try a.alloc(u8, experts_n * self.parts() * n * k / 16);
        self.picks = try a.alloc(i32, self.pairs());
        self.allow_extra = try a.alloc(f64, self.count());
        rng.bytes(self.codes);
        for (self.scales) |*s| s.* = 0x20 + rng.uintLessThan(u8, 0x28);
        for (&self.globals) |*v| v.* = 0.005 + rng.float(f32) * 0.03;
        for (self.x) |*v| v.* = c.toBf16((rng.float(f32) - 0.5) * 2);
        for (self.picks, 0..) |*p, i| p.* = @intCast(if (i < experts_n) i else rng.uintLessThan(usize, experts_n));
        switch (fill) {
            .random => {},
            .nonfinite => {
                self.globals[1 * self.parts()] = std.math.nan(f32);
                self.globals[2 * self.parts()] = std.math.inf(f32);
                self.scales[0] = 0x7f;
                self.x[(self.xRows() - 1) * k] = c.toBf16(std.math.nan(f32));
                if (self.xRows() > 1) self.x[(self.xRows() - 2) * k + 1] = c.toBf16(std.math.inf(f32));
            },
            .stress => self.fillStress(rng),
        }
        self.xd = try self.rig.input(std.mem.sliceAsBytes(self.x));
        const per = fx.bytes(1, n, k, self.parts()) / 4;
        const words = try a.alloc(u32, experts_n * per);
        defer a.free(words);
        for (0..experts_n) |e| {
            const o = words[e * per ..][0..per];
            if (self.parts() == 2) fx.packGateUp(o, .{ self.codesOf(e, 0), self.scalesOf(e, 0) }, .{ self.codesOf(e, 1), self.scalesOf(e, 1) }, n, k) else fx.packOne(o, self.codesOf(e, 0), self.scalesOf(e, 0), n, k);
        }
        self.wd = try self.rig.input(std.mem.sliceAsBytes(words));
        var dev_globals = self.globals;
        if (self.kind == .ctl_fact_down) for (&dev_globals) |*v| {
            v.* *= 1.5;
        };
        self.sd = try self.rig.input(std.mem.sliceAsBytes(dev_globals[0 .. experts_n * self.parts()]));
        const ids = try self.rig.input(std.mem.sliceAsBytes(self.picks));
        const pt: usize = if (isFact(self.kind)) 64 else 16;
        const zlen = @max(self.pairs() * 4, grouped.maxItems(self.pairs(), experts_n, pt) * 12);
        const zeros = try a.alloc(u8, zlen);
        defer a.free(zeros);
        @memset(zeros, 0);
        self.plan = try self.route(ids, zeros, pt);
        self.cut_plan = self.plan;
        if (self.kind == .ctl_row1_up) {
            try self.rig.s.synchronize();
            var counts: [2]i32 = undefined;
            @memcpy(std.mem.asBytes(&counts), try self.rig.bytes(self.plan.counts, 8));
            const n_it: usize = @intCast(@max(counts[0], 0));
            const max_it = grouped.maxItems(self.pairs(), experts_n, pt);
            const buf = try a.alloc(i32, max_it * 3);
            defer a.free(buf);
            @memcpy(std.mem.sliceAsBytes(buf), try self.rig.bytes(self.plan.items, max_it * 12));
            for (0..@min(n_it, max_it)) |it| buf[3 * it + 2] = @min(buf[3 * it + 2], 1);
            self.cut_plan.items = try self.rig.input(std.mem.sliceAsBytes(buf));
        }
        self.out = try self.rig.output(self.count() * @as(usize, if (isDown(self.kind)) 4 else 2));
        return true;
    }

    pub fn run(self: *VtcExperts) !void {
        const down = isDown(self.kind);
        const epi: cuda.experts.Epi = if (down) .down_f32 else .up;
        const l: cuda.experts.Layer = .{
            .format = .nvfp4,
            .up = if (down) 0 else self.wd,
            .up_scale = if (down) 0 else self.sd,
            .down = if (down) self.wd else 0,
            .down_scale = if (down) self.sd else 0,
            .width = if (down) self.shape.k else self.shape.n,
            .dims = if (down) self.shape.n else self.shape.k,
            .experts = experts_n,
        };
        const in: cuda.experts.Rows = .{ .x = self.xd, .stride = self.shape.k, .slots = if (down) 0 else slots };
        if (isFact(self.kind)) {
            try self.k.runFact(self.rig.s, epi, in, l, self.plan, self.out, grouped.maxItems(self.pairs(), experts_n, 64), -1);
        } else {
            const p = if (self.kind == .ctl_row1_up) self.cut_plan else self.plan;
            try cuda.experts_waves.runRow1(self.k, self.rig.s, epi, in, l, p, self.out, grouped.maxItems(self.pairs(), experts_n, 16), -1);
        }
        try self.rig.s.synchronize();
    }

    fn terms(self: *const VtcExperts, pair: usize, part: usize, col: usize, out: []f64) void {
        const e: usize = @intCast(self.picks[pair]);
        const k = self.shape.k;
        const r = self.rowOf(pair);
        const cd = self.codesOf(e, part);
        const sc = self.scalesOf(e, part);
        for (0..k) |i| {
            const at = col * k + i;
            const nib = (cd[at / 2] >> @as(u3, @intCast((at & 1) * 4))) & 15;
            const w = core.quant.nvfp4.e2m1(nib) * core.quant.fp8.e4m3(sc[col * (k / 16) + i / 16]);
            out[i] = c.fromBf16(self.x[r * k + i]) * w;
        }
    }

    pub fn reference(self: *VtcExperts, want: []f64, mag: []f64) !void {
        const a = self.rig.gpu.gpa;
        const t = try a.alloc(f64, self.shape.k);
        defer a.free(t);
        const n = self.shape.n;
        @memset(self.allow_extra, 0);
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
                want[o] = sum[0] * self.globals[e];
                mag[o] = @abs(self.globals[e]) * abs[0];
                if (self.fill == .random) self.allow_extra[o] = 0x1p-11 * mag[o];
            } else {
                const gs = sum[0] * self.globals[e * 2];
                const us = sum[1] * self.globals[e * 2 + 1];
                want[o] = silu(gs) * us;
                mag[o] = 1.1 * @abs(us) * @abs(self.globals[e * 2]) * abs[0] + @abs(silu(gs)) * @abs(self.globals[e * 2 + 1]) * abs[1];
                self.allow_extra[o] = 0x1p-8 * (1.1 * @abs(gs) * @abs(us) + 2 * @abs(silu(gs)) * @abs(us)) * 1.01 + if (self.fill == .random) 0x1p-11 * mag[o] else 0;
            }
        };
    }

    pub fn bounds(self: *VtcExperts, _: []const f64, _: []const f64, allow: []f64) !void {
        for (allow, self.allow_extra) |*l, x| l.* += x;
    }

    pub fn simulate(self: *VtcExperts, acc: c.Accum, order: g.Order, out: []f64) !void {
        const a = self.rig.gpu.gpa;
        const t = try a.alloc(f64, self.shape.k);
        defer a.free(t);
        const n = self.shape.n;
        for (0..self.pairs()) |p| for (0..n) |j| {
            const e: usize = @intCast(self.picks[p]);
            var s = [2]f64{ 0, 0 };
            for (0..self.parts()) |part| {
                self.terms(p, part, j, t);
                s[part] = core.contract.rows.sumIn(acc, order, t);
            }
            out[p * n + j] = if (isDown(self.kind)) s[0] * self.globals[e] else silu(s[0] * self.globals[e * 2]) * (s[1] * self.globals[e * 2 + 1]);
        };
    }
};

pub const Group = struct {
    a: std.mem.Allocator,
    lane: q.Lane,
    exp_mod: cuda.Module,
    router: grouped.Router,
    experts: fx,
    qmms: [qmmf_kinds.len]VtcQmmf,
    exps: [exp_kinds.len]VtcExperts,

    const qmmf_kinds = std.enums.values(QmmfKind);
    const exp_kinds = std.enums.values(ExpKind);

    pub fn create(a: std.mem.Allocator, gpu: check.Gpu, stream: cuda.Stream, kernels: *std.ArrayList(g.Kernel)) !*Group {
        const self = try a.create(Group);
        errdefer a.destroy(self);
        const sms: usize = @intCast(try gpu.ctx.attribute(.multiprocessor_count));
        self.a = a;
        self.lane = try q.Lane.loadImage(gpu.d, 7, cuda.kernels.qmmf_vtc);
        errdefer self.lane.unload();
        self.exp_mod = try cuda.Module.load(gpu.d, cuda.kernels.experts);
        errdefer self.exp_mod.unload();
        self.router = try grouped.Router.resolve(self.exp_mod);
        self.experts = try fx.loadWarpsImage(gpu.d, sms, 4, cuda.kernels.nvfp4_experts_vtc);
        errdefer self.experts.unload();
        for (&self.qmms, qmmf_kinds) |*x, kind| x.* = .{ .rig = .{ .gpu = gpu, .s = stream }, .lane = &self.lane, .kind = kind };
        for (&self.exps, exp_kinds) |*x, kind| x.* = .{ .rig = .{ .gpu = gpu, .s = stream }, .k = &self.experts, .router = self.router, .kind = kind };
        errdefer {
            for (&self.qmms) |*x| x.deinit();
            for (&self.exps) |*x| x.deinit();
        }
        for (&self.qmms) |*x| try kernels.append(a, x.kernel());
        for (&self.exps) |*x| try kernels.append(a, x.kernel());
        return self;
    }

    pub fn destroy(self: *Group) void {
        for (&self.qmms) |*x| x.deinit();
        for (&self.exps) |*x| x.deinit();
        self.experts.unload();
        self.exp_mod.unload();
        self.lane.unload();
        self.a.destroy(self);
    }
};
