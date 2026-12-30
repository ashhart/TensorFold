//! Thor (sm_110a) QSA tcgen05 block-score and Top-512 radix-select contracts with planted failing controls.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const qsa = @import("thor_qsa_select");
const check = @import("check.zig");
const Rig = @import("contract_rig.zig").Rig;
const c = core.contract.spec;
const g = core.contract.gates;

const score_rule = "match FP64 4-head ReLU block scores within fp32 depth-128 tolerance, retain NaN, and skip dense rows";
const select_rule = "match Top-512 block set, ascending output order, lowest-ID tie-break, and tail tokens bit for bit";

const scores_fatbin = struct {
    pub const bytes align(16) = @embedFile("fatbin_thor_scores").*;
};

const select_fatbin = struct {
    pub const bytes align(16) = @embedFile("fatbin_thor_select").*;
};

const score_shapes = [_]c.Shape{
    .{ .rows = 64, .n = 640, .k = 0 },
    .{ .rows = 65, .n = 1024, .k = 1 },
    .{ .rows = 64, .n = 1024, .k = 2 },
};
const score_control_shapes = [_]c.Shape{score_shapes[0]};

const select_shapes = [_]c.Shape{
    .{ .rows = 4, .n = 768, .k = 0 },
    .{ .rows = 4, .n = 1600, .k = 1 },
    .{ .rows = 4, .n = 2048, .k = 2 },
    .{ .rows = 4, .n = 6144, .k = 3 },
    .{ .rows = 4, .n = 10240, .k = 4 },
    .{ .rows = 2, .n = 10240, .k = 5 },
};
const select_control_shapes = [_]c.Shape{select_shapes[0]};

fn noSums(_: c.Shape) usize {
    return 0;
}

fn scoreDepth(_: c.Shape) usize {
    return qsa.index_dim;
}

const score_bound_spec: c.Spec = .{
    .name = "thor_qsa_scores_bound",
    .accum = .f32,
    .depth = scoreDepth,
    .out = .f32,
    .ops = 6,
    .served = &score_shapes,
};

fn randBf16(rng: std.Random, exact: bool) u16 {
    if (exact) {
        const vals = [_]u16{ 0x0000, 0x3f80, 0xbf80, 0x4000, 0xc000, 0x3f00, 0xbf00 };
        return vals[rng.int(usize) % vals.len];
    }
    const f: f32 = (rng.float(f32) - 0.5) * 4.0;
    return c.toBf16(f);
}

const ScoresCase = struct {
    rig: Rig,
    enc: qsa.TensorMapEncode,
    f: cuda.Function,
    planted: bool,
    shape: c.Shape = score_shapes[0],
    exact_inputs: bool = false,
    pos0: i32 = 2560,
    iq_dev: u64 = 0,
    pooled_dev: u64 = 0,
    pos_dev: u64 = 0,
    out_dev: u64 = 0,
    want: std.ArrayList(f64) = .empty,
    mag: std.ArrayList(f64) = .empty,

    fn kernel(self: *ScoresCase) g.Kernel {
        return .{
            .spec = .{
                .name = if (self.planted) "control: Thor QSA scores with one corrupted query element" else "cuda Thor tcgen05 QSA scores",
                .accum = .none,
                .depth = noSums,
                .out = .raw,
                .nan = .{ .stated = score_rule },
                .served = if (self.planted) &score_control_shapes else &score_shapes,
            },
            .ctx = self,
            .vt = &vt,
            .control = if (self.planted) .shapes else null,
        };
    }

    const vt = g.hooks(ScoresCase);

    pub fn prepare(self: *ScoresCase, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        self.rig.reset();
        self.shape = shape;
        const rows = shape.rows;
        const nb = shape.n;
        const a = self.rig.gpu.gpa;
        self.pos0 = if (shape.k == 1) 2044 else if (shape.k == 0) 2560 else 4096;
        const exact = (shape.k == 0 and fill == .random);
        self.exact_inputs = exact;

        const iq = try a.alloc(u16, rows * qsa.index_heads * qsa.index_dim);
        defer a.free(iq);
        const pooled = try a.alloc(u16, nb * qsa.index_dim);
        defer a.free(pooled);
        var prng = std.Random.DefaultPrng.init(seed ^ @as(u64, shape.k));
        const rng = prng.random();
        for (iq) |*v| v.* = randBf16(rng, exact);
        for (pooled) |*v| v.* = randBf16(rng, exact);
        if (fill == .nonfinite) iq[4 * qsa.index_heads * qsa.index_dim] = 0x7fc0;

        try self.want.resize(a, rows * nb);
        try self.mag.resize(a, rows * nb);
        @memset(self.want.items, 0);
        @memset(self.mag.items, 0);
        try qsa.referenceScoresF64(iq, pooled, self.pos0, rows, nb, self.want.items, self.mag.items);
        if (self.planted) iq[0] ^= 0x8000;

        const pos_buf = [1]i32{self.pos0};
        self.iq_dev = try self.rig.input(std.mem.sliceAsBytes(iq));
        self.pooled_dev = try self.rig.input(std.mem.sliceAsBytes(pooled));
        self.pos_dev = try self.rig.input(std.mem.sliceAsBytes(&pos_buf));
        self.out_dev = try self.rig.output(rows * nb * @sizeOf(f32));
        return true;
    }

    pub fn run(self: *ScoresCase) !void {
        const rows = self.shape.rows;
        const nb = self.shape.n;
        const mq = try qsa.encodeBf16RowsMap(self.enc, self.iq_dev, rows * qsa.index_heads, qsa.scores_rows_cta * 4);
        const mk = try qsa.encodeBf16RowsMap(self.enc, self.pooled_dev, nb, qsa.scores_block_step);
        const chunk = qsa.scoreChunkBlocks(rows, nb, 20);
        var args: cuda.Args = .{};
        args.add(self.pos_dev);
        args.add(self.out_dev);
        args.add(@as(c_int, @intCast(nb)));
        args.add(@as(c_int, @intCast(rows)));
        args.add(@as(c_int, @intCast(chunk)));
        args.add(mq);
        args.add(mk);
        const cfg: cuda.Config = .{
            .grid = .{
                .x = @intCast((rows + qsa.scores_rows_cta - 1) / qsa.scores_rows_cta),
                .y = @intCast((nb + chunk - 1) / chunk),
                .z = 1,
            },
            .block = .{ .x = qsa.scores_threads },
            .shared = qsa.scores_smem,
        };
        try cuda.launch.launch(self.f, cfg, self.rig.s, &args);
        try self.rig.s.synchronize();
    }

    pub fn check(self: *ScoresCase, _: g.Gate) !?[]const u8 {
        const a = self.rig.gpu.gpa;
        const rows = self.shape.rows;
        const nb = self.shape.n;
        const got = try a.alloc(f32, rows * nb);
        defer a.free(got);
        try (cuda.DeviceBuffer{
            .d = self.rig.gpu.d,
            .ptr = self.out_dev,
            .len = rows * nb * @sizeOf(f32),
        }).download(0, std.mem.sliceAsBytes(got));

        for (0..rows) |r| {
            const span: i64 = @as(i64, self.pos0) + @as(i64, @intCast(r)) + 1;
            const complete: usize = if (span > 0) @intCast(span >> 2) else 0;
            for (0..nb) |b| {
                const idx = r * nb + b;
                if (complete <= qsa.top_blocks or b >= complete) {
                    if (@as(u32, @bitCast(got[idx])) != 0xffff_ffff) return score_rule;
                    continue;
                }
                const want = self.want.items[idx];
                if (std.math.isNan(want)) {
                    if (!std.math.isNan(got[idx])) return score_rule;
                    continue;
                }
                if (!std.math.isFinite(got[idx])) return score_rule;
                const tol = if (self.exact_inputs)
                    c.boundExact(score_bound_spec, want)
                else
                    c.bound(score_bound_spec, self.shape, want, self.mag.items[idx]);
                if (@abs(@as(f64, got[idx]) - want) > tol) return score_rule;
            }
        }
        return null;
    }

    pub fn count(self: *ScoresCase) usize {
        return self.shape.rows * self.shape.n * @sizeOf(f32);
    }

    pub fn reference(_: *ScoresCase, _: []f64, _: []f64) !void {}

    fn deinit(self: *ScoresCase) void {
        const a = self.rig.gpu.gpa;
        self.want.deinit(a);
        self.mag.deinit(a);
        self.rig.deinit();
    }
};

const SelectCase = struct {
    rig: Rig,
    fns: [4]cuda.Function,
    planted: bool,
    shape: c.Shape = select_shapes[0],
    tier_idx: usize = 0,
    compact: bool = true,
    idw: i32 = -513,
    pos0: i32 = 0,
    sc_dev: u64 = 0,
    pos_dev: u64 = 0,
    ids_dev: u64 = 0,
    nkr_dev: u64 = 0,
    spr_dev: u64 = 0,
    want_ids: std.ArrayList(i32) = .empty,
    want_nkr: std.ArrayList(i32) = .empty,
    want_spr: std.ArrayList(i32) = .empty,
    want_written: std.ArrayList(usize) = .empty,

    fn kernel(self: *SelectCase) g.Kernel {
        return .{
            .spec = .{
                .name = if (self.planted) "control: Thor QSA Top-512 select with corrupted tie-break score" else "cuda Thor QSA Top-512 radix select",
                .accum = .none,
                .depth = noSums,
                .out = .raw,
                .nan = .{ .stated = select_rule },
                .served = if (self.planted) &select_control_shapes else &select_shapes,
            },
            .ctx = self,
            .vt = &vt,
            .control = if (self.planted) .shapes else null,
        };
    }

    const vt = g.hooks(SelectCase);

    pub fn prepare(self: *SelectCase, shape: c.Shape, _: g.Fill, seed: u64) !bool {
        self.rig.reset();
        self.shape = shape;
        const rows = shape.rows;
        const nb = shape.n;
        const a = self.rig.gpu.gpa;
        self.compact = (shape.k % 2 == 0);
        const stride: usize = if (self.compact) (qsa.top_blocks + 1) else (qsa.top_blocks * qsa.block_ratio + qsa.block_ratio);
        self.idw = if (self.compact) -@as(i32, @intCast(stride)) else @as(i32, @intCast(stride));
        self.tier_idx = switch (shape.k) {
            0, 1 => 0,
            2 => 1,
            3 => 2,
            else => 3,
        };
        self.pos0 = @intCast(nb * qsa.block_ratio - rows);

        const scores = try a.alloc(f32, rows * nb);
        defer a.free(scores);
        var prng = std.Random.DefaultPrng.init(seed ^ (@as(u64, shape.k) * 0x9e37));
        const rng = prng.random();
        for (0..rows) |r| {
            const row = scores[r * nb .. (r + 1) * nb];
            for (row, 0..) |*v, i| {
                v.* = switch (shape.k) {
                    0 => if (rng.float(f32) < 0.08) @abs(rng.float(f32) * 8.0) else if (i % 19 == 0) @bitCast(@as(u32, 1 + @as(u32, @intCast(i % 64)))) else 0.0,
                    1 => if (i % 7 == 0) -0.0 else if (i % 5 == 0) 0.0 else (rng.float(f32) - 0.5) * 10.0,
                    2 => if (i % 3 == 0) 2.5 else if (i % 2 == 0) 1.5 else 0.0,
                    3 => if (i < 500) 100.0 + @as(f32, @floatFromInt(i)) else if (i < 512) 2.0 + @as(f32, @floatFromInt(i - 500)) * 0.02 else -10.0,
                    4 => (rng.float(f32) - 0.25) * 12.0,
                    else => if (r == 0) (if (i < 100) 3.0 else 0.0) else if (i < 3000) 1.25 else -4.0,
                };
            }
        }

        try self.want_ids.resize(a, rows * stride);
        try self.want_nkr.resize(a, rows);
        try self.want_spr.resize(a, rows);
        try self.want_written.resize(a, rows);
        @memset(self.want_ids.items, -1);
        for (0..rows) |r| {
            const end_pos: usize = @intCast(@as(i64, self.pos0) + @as(i64, @intCast(r)) + 1);
            const res = try qsa.referenceSelectRow(
                a,
                scores[r * nb .. (r + 1) * nb],
                end_pos,
                qsa.top_blocks,
                qsa.block_ratio,
                self.compact,
                self.want_ids.items[r * stride .. (r + 1) * stride],
            );
            self.want_nkr.items[r] = res.nkr;
            self.want_spr.items[r] = res.spr;
            self.want_written.items[r] = res.written;
        }
        if (self.planted) scores[nb - 1] = 1.0e9;

        const pos_buf = [1]i32{self.pos0};
        self.sc_dev = try self.rig.input(std.mem.sliceAsBytes(scores));
        self.pos_dev = try self.rig.input(std.mem.sliceAsBytes(&pos_buf));
        self.ids_dev = try self.rig.output(rows * stride * @sizeOf(i32));
        self.nkr_dev = try self.rig.output(rows * @sizeOf(i32));
        self.spr_dev = try self.rig.output(rows * @sizeOf(i32));
        return true;
    }

    pub fn run(self: *SelectCase) !void {
        var args: cuda.Args = .{};
        args.add(self.sc_dev);
        args.add(self.pos_dev);
        args.add(self.ids_dev);
        args.add(self.nkr_dev);
        args.add(self.spr_dev);
        args.add(@as(c_int, @intCast(self.shape.n)));
        args.add(@as(c_int, self.idw));
        args.add(@as(c_int, @intCast(qsa.top_blocks)));
        args.add(@as(c_int, @intCast(qsa.block_ratio)));
        const threads: u32 = if (self.tier_idx == 3) qsa.select_stream_threads else qsa.select_reg_threads;
        try cuda.launch.launch(
            self.fns[self.tier_idx],
            .{ .grid = .{ .x = @intCast(self.shape.rows), .y = 1, .z = 1 }, .block = .{ .x = threads } },
            self.rig.s,
            &args,
        );
        try self.rig.s.synchronize();
    }

    pub fn check(self: *SelectCase, _: g.Gate) !?[]const u8 {
        const a = self.rig.gpu.gpa;
        const rows = self.shape.rows;
        const stride: usize = @intCast(if (self.idw < 0) -self.idw else self.idw);
        const got_ids = try a.alloc(i32, rows * stride);
        defer a.free(got_ids);
        const got_nkr = try a.alloc(i32, rows);
        defer a.free(got_nkr);
        const got_spr = try a.alloc(i32, rows);
        defer a.free(got_spr);
        try (cuda.DeviceBuffer{ .d = self.rig.gpu.d, .ptr = self.ids_dev, .len = got_ids.len * @sizeOf(i32) }).download(0, std.mem.sliceAsBytes(got_ids));
        try (cuda.DeviceBuffer{ .d = self.rig.gpu.d, .ptr = self.nkr_dev, .len = got_nkr.len * @sizeOf(i32) }).download(0, std.mem.sliceAsBytes(got_nkr));
        try (cuda.DeviceBuffer{ .d = self.rig.gpu.d, .ptr = self.spr_dev, .len = got_spr.len * @sizeOf(i32) }).download(0, std.mem.sliceAsBytes(got_spr));
        if (!std.mem.eql(i32, got_nkr, self.want_nkr.items)) return select_rule;
        if (!std.mem.eql(i32, got_spr, self.want_spr.items)) return select_rule;
        for (0..rows) |r| {
            const n = self.want_written.items[r];
            const off = r * stride;
            if (!std.mem.eql(i32, got_ids[off .. off + n], self.want_ids.items[off .. off + n])) return select_rule;
        }
        return null;
    }

    pub fn count(self: *SelectCase) usize {
        return self.want_ids.items.len * @sizeOf(i32);
    }

    pub fn reference(_: *SelectCase, _: []f64, _: []f64) !void {}

    fn deinit(self: *SelectCase) void {
        const a = self.rig.gpu.gpa;
        self.want_ids.deinit(a);
        self.want_nkr.deinit(a);
        self.want_spr.deinit(a);
        self.want_written.deinit(a);
        self.rig.deinit();
    }
};

pub fn run(gpu: check.Gpu) !void {
    if (try gpu.d.currentCapability() != qsa.capability) return;
    if (scores_fatbin.bytes.len == 0 or select_fatbin.bytes.len == 0) return;
    var lib = gpu.d.lib;
    const enc = lib.lookup(qsa.TensorMapEncode, "cuTensorMapEncodeTiled") orelse return error.MissingSymbol;
    var stream = try cuda.Stream.init(gpu.d, false);
    defer stream.deinit();
    var scores_mod = try cuda.Module.load(gpu.d, &scores_fatbin.bytes);
    defer scores_mod.unload();
    const scores_fn = try scores_mod.function(qsa.scores_symbol);
    try scores_fn.allowDynamicShared(qsa.scores_smem);
    var select_mod = try cuda.Module.load(gpu.d, &select_fatbin.bytes);
    defer select_mod.unload();
    const sel_fns = [4]cuda.Function{
        try select_mod.function(qsa.select_k4_symbol),
        try select_mod.function(qsa.select_k16_symbol),
        try select_mod.function(qsa.select_k32_symbol),
        try select_mod.function(qsa.select_stream_symbol),
    };
    var sc_real: ScoresCase = .{ .rig = .{ .gpu = gpu, .s = stream }, .enc = enc, .f = scores_fn, .planted = false };
    defer sc_real.deinit();
    var sc_ctl: ScoresCase = .{ .rig = .{ .gpu = gpu, .s = stream }, .enc = enc, .f = scores_fn, .planted = true };
    defer sc_ctl.deinit();
    var sel_real: SelectCase = .{ .rig = .{ .gpu = gpu, .s = stream }, .fns = sel_fns, .planted = false };
    defer sel_real.deinit();
    var sel_ctl: SelectCase = .{ .rig = .{ .gpu = gpu, .s = stream }, .fns = sel_fns, .planted = true };
    defer sel_ctl.deinit();
    var tally: g.Tally = .{};
    try g.runAll(gpu.gpa, &.{ sc_real.kernel(), sc_ctl.kernel(), sel_real.kernel(), sel_ctl.kernel() }, 0x7433, &tally);
    std.debug.print("SUMMARY thor_qsa_select: {d} pass, {d} fail; {d} controls red, {d} missed\n", .{
        tally.passed, tally.failed, tally.caught, tally.missed,
    });
    try check.expect(tally.problems() == 0, "Thor QSA scores/select contract: {d} failures", .{tally.problems()});
}
