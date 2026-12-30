//! Thor (sm_110a) QSA tcgen05 block-score and Top-512 radix-select contracts with planted failing controls.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const qsa = @import("thor_qsa_select");
const check = @import("check.zig");
const Rig = @import("contract_rig.zig").Rig;
const c = core.contract.spec;
const g = core.contract.gates;
const sumIn = core.contract.rows.sumIn;

const score_rule = "match FP64 4-head ReLU scores (0-ULP exact bits on exact rows, finite depth-132 bound otherwise); keep poison intact";
const select_rule = "match Top-512 block set, ascending output order, lowest-ID tie-break, nonfinite order, and dense skip";

const scores_fatbin = struct {
    pub const bytes align(16) = @embedFile("fatbin_thor_scores").*;
};

const select_fatbin = struct {
    pub const bytes align(16) = @embedFile("fatbin_thor_select").*;
};

const score_shapes = [_]c.Shape{
    .{ .rows = 64, .n = 768, .k = qsa.index_dim },
    .{ .rows = 65, .n = 640, .k = qsa.index_dim },
    .{ .rows = 64, .n = 1152, .k = qsa.index_dim },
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

const ScoresMode = enum { real, ctl_shapes, ctl_sums };

fn noSums(_: c.Shape) usize {
    return 0;
}

fn scoreDepth(_: c.Shape) usize {
    return qsa.index_dim + qsa.index_heads;
}

fn scorePos0(shape: c.Shape, fill: g.Fill) i32 {
    if (fill == .stress) return @intCast(shape.n * qsa.block_ratio - 1);
    if (shape.n <= 640) return 2044;
    if (shape.n <= 768) return 2560;
    return 4096;
}

fn scoreSms(shape: c.Shape) usize {
    // sms=1 on 64x768 reaches 6 steps/CTA (TMEM double-buffer + 4-stage K reuse); sms=2 on 64x1152 cycles 2 CTAs.
    if (shape.n == 768) return 1;
    if (shape.n == 1152) return 2;
    return 20;
}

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
    mode: ScoresMode,
    shape: c.Shape = score_shapes[0],
    exact_inputs: bool = false,
    pos0: i32 = 2560,
    iq_dev: u64 = 0,
    pooled_dev: u64 = 0,
    pos_dev: u64 = 0,
    out_dev: u64 = 0,
    iq_host: std.ArrayList(u16) = .empty,
    pooled_host: std.ArrayList(u16) = .empty,
    want: std.ArrayList(f64) = .empty,
    mag: std.ArrayList(f64) = .empty,

    fn spec(self: *const ScoresCase) c.Spec {
        const name = switch (self.mode) {
            .real => "cuda Thor tcgen05 QSA scores",
            .ctl_shapes => "control: Thor QSA scores with one corrupted query element",
            .ctl_sums => "control: Thor QSA scores with narrow-sum cancellation drop",
        };
        return .{
            .name = name,
            .accum = .f32,
            .depth = scoreDepth,
            .ops = 1,
            .out = .f32,
            .nan = .{ .stated = score_rule },
            .served = if (self.mode == .real) &score_shapes else &score_control_shapes,
        };
    }

    fn kernel(self: *ScoresCase) g.Kernel {
        const ctrl: ?g.Gate = switch (self.mode) {
            .real => null,
            .ctl_shapes => .shapes,
            .ctl_sums => .sums,
        };
        return .{ .spec = self.spec(), .ctx = self, .vt = &vt, .control = ctrl };
    }

    const vt = g.hooks(ScoresCase);

    pub fn prepare(self: *ScoresCase, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n == 0 or shape.k != qsa.index_dim) return false;
        self.rig.reset();
        self.shape = shape;
        const rows = shape.rows;
        const nb = shape.n;
        const a = self.rig.gpu.gpa;
        self.pos0 = scorePos0(shape, fill);
        const max_complete = try qsa.maxCompletedBlocks(self.pos0, rows);
        if (max_complete > nb) return error.InvalidShape;
        const exact = (fill == .stress) or (shape.n == 768 and fill == .random);
        self.exact_inputs = exact;

        try self.iq_host.resize(a, rows * qsa.index_heads * qsa.index_dim);
        try self.pooled_host.resize(a, nb * qsa.index_dim);
        const iq = self.iq_host.items;
        const pooled = self.pooled_host.items;
        var prng = std.Random.DefaultPrng.init(seed ^ @as(u64, nb));
        const rng = prng.random();
        if (fill == .stress) {
            // FP32 cancellation: +8 + 16*8192 - 16*8192 = 8/head; FP16 overflows, BF16 erases +8.
            @memset(iq, 0);
            @memset(pooled, 0);
            for (0..rows) |r| for (0..qsa.index_heads) |h| {
                const row_q = iq[(r * qsa.index_heads + h) * qsa.index_dim ..];
                for (0..8) |d| row_q[d] = 0x3f80;
                for (16..32) |d| row_q[d] = 0x4280;
                for (32..48) |d| row_q[d] = 0xc280;
            };
            for (0..nb) |b| {
                const row_k = pooled[b * qsa.index_dim ..];
                for (0..8) |d| row_k[d] = 0x3f80;
                for (16..48) |d| row_k[d] = 0x4300;
            }
        } else if (fill == .nonfinite) {
            if (rows < 5) return error.InvalidShape;
            @memset(pooled, 0x3f80);
            @memset(iq, 0x3f80);
            // Row 0: finite; row 1: qNaN; row 2: +Inf; row 3: -Inf (ReLU->0); row 4: +Inf + (-Inf) = NaN.
            iq[1 * qsa.index_heads * qsa.index_dim] = 0x7fc0;
            iq[2 * qsa.index_heads * qsa.index_dim] = 0x7f80;
            iq[3 * qsa.index_heads * qsa.index_dim] = 0xff80;
            iq[4 * qsa.index_heads * qsa.index_dim] = 0x7f80;
            iq[4 * qsa.index_heads * qsa.index_dim + 1] = 0xff80;
            for (5..rows) |r| for (0..qsa.index_heads * qsa.index_dim) |j| {
                iq[r * qsa.index_heads * qsa.index_dim + j] = randBf16(rng, false);
            };
        } else {
            for (iq) |*v| v.* = randBf16(rng, exact);
            for (pooled) |*v| v.* = randBf16(rng, exact);
        }

        try self.want.resize(a, rows * nb);
        try self.mag.resize(a, rows * nb);
        @memset(self.want.items, 0);
        @memset(self.mag.items, 0);
        try qsa.referenceScoresF64(iq, pooled, self.pos0, rows, nb, self.want.items, self.mag.items);

        const upload_iq = try a.dupe(u16, iq);
        defer a.free(upload_iq);
        switch (self.mode) {
            .real => {},
            .ctl_shapes => {
                // Guarantee row 0 head 0 produces a visibly altered positive ReLU score on device.
                for (0..qsa.index_dim) |d| upload_iq[d] = if (upload_iq[d] == 0x4200) 0xc200 else 0x4200;
            },
            .ctl_sums => {
                // Drop the low-order +1 terms swallowed by narrow accumulators under +/-131072 cancellation.
                for (0..rows) |r| for (0..qsa.index_heads) |h| {
                    const row_q = upload_iq[(r * qsa.index_heads + h) * qsa.index_dim ..];
                    for (0..8) |d| row_q[d] = 0;
                };
            },
        }

        const pos_buf = [1]i32{self.pos0};
        self.iq_dev = try self.rig.input(std.mem.sliceAsBytes(upload_iq));
        self.pooled_dev = try self.rig.input(std.mem.sliceAsBytes(pooled));
        self.pos_dev = try self.rig.input(std.mem.sliceAsBytes(&pos_buf));
        self.out_dev = try self.rig.output(rows * nb * @sizeOf(f32));
        try (cuda.DeviceBuffer{
            .d = self.rig.gpu.d,
            .ptr = self.out_dev,
            .len = rows * nb * @sizeOf(f32),
        }).fill32(qsa.score_poison_bits, self.rig.s.handle);
        try self.rig.s.synchronize();
        return true;
    }

    pub fn run(self: *ScoresCase) !void {
        const rows = self.shape.rows;
        const nb = self.shape.n;
        const mq = try qsa.encodeBf16RowsMap(self.enc, self.iq_dev, rows * qsa.index_heads, qsa.scores_rows_cta * 4);
        const mk = try qsa.encodeBf16RowsMap(self.enc, self.pooled_dev, nb, qsa.scores_block_step);
        const launch = try qsa.scoreLaunch(self.pos0, rows, nb, scoreSms(self.shape));
        var args: cuda.Args = .{};
        args.add(self.pos_dev);
        args.add(self.out_dev);
        args.add(@as(c_int, @intCast(nb)));
        args.add(@as(c_int, @intCast(rows)));
        args.add(@as(c_int, launch.chunk_blocks));
        args.add(mq);
        args.add(mk);
        const cfg: cuda.Config = .{
            .grid = .{ .x = launch.grid_x, .y = launch.grid_y, .z = 1 },
            .block = .{ .x = qsa.scores_threads },
            .shared = qsa.scores_smem,
        };
        try cuda.launch.launch(self.f, cfg, self.rig.s, &args);
        try self.rig.s.synchronize();
    }

    pub fn check(self: *ScoresCase, at: g.Gate) !?[]const u8 {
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

        const sp = self.spec();
        var seen_nan: usize = 0;
        var seen_pos_inf: usize = 0;
        var seen_finite: usize = 0;
        for (0..rows) |r| {
            const span: i64 = @as(i64, self.pos0) + @as(i64, @intCast(r)) + 1;
            const complete: usize = if (span > 0) @intCast(span >> 2) else 0;
            const exact_row = self.exact_inputs or (at == .nonfinite and r < 5);
            for (0..nb) |b| {
                const idx = r * nb + b;
                const got_bits: u32 = @bitCast(got[idx]);
                if (complete <= qsa.top_blocks or b >= complete) {
                    if (got_bits != qsa.score_poison_bits) return score_rule;
                    continue;
                }
                if (got_bits == qsa.score_poison_bits) return score_rule;
                const want = self.want.items[idx];
                const wc = c.classOf(want);
                switch (wc) {
                    .nan => seen_nan += 1,
                    .pos_inf => seen_pos_inf += 1,
                    .neg_inf => {},
                    .finite => seen_finite += 1,
                }
                const ok = if (exact_row)
                    qsa.scoreMatchesExact(got[idx], want)
                else if (wc != .finite)
                    qsa.scoreMatches(got[idx], want, 0.0)
                else blk: {
                    const mag_val = self.mag.items[idx];
                    if (!std.math.isFinite(mag_val) or mag_val < 0.0) break :blk false;
                    const tol = c.bound(sp, self.shape, want, mag_val);
                    break :blk qsa.scoreMatches(got[idx], want, tol);
                };
                if (!ok) return score_rule;
            }
        }
        if (at == .nonfinite and (seen_nan == 0 or seen_pos_inf == 0 or seen_finite == 0)) return score_rule;
        return null;
    }

    pub fn count(self: *ScoresCase) usize {
        return self.shape.rows * self.shape.n;
    }

    pub fn reference(self: *ScoresCase, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
        try qsa.referenceScoresF64(self.iq_host.items, self.pooled_host.items, self.pos0, self.shape.rows, self.shape.n, want, mag);
    }

    pub fn simulate(self: *ScoresCase, acc: c.Accum, order: g.Order, out: []f64) !void {
        const rows = self.shape.rows;
        const nb = self.shape.n;
        @memset(out, 0);
        var dots: [qsa.index_dim]f64 = undefined;
        var hterms: [qsa.index_heads]f64 = undefined;
        for (0..rows) |r| {
            const span: i64 = @as(i64, self.pos0) + @as(i64, @intCast(r)) + 1;
            const complete: usize = if (span > 0) @intCast(span >> 2) else 0;
            if (complete <= qsa.top_blocks) continue;
            for (0..complete) |b| {
                const k_row = self.pooled_host.items[b * qsa.index_dim .. (b + 1) * qsa.index_dim];
                for (0..qsa.index_heads) |h| {
                    const q_row = self.iq_host.items[(r * qsa.index_heads + h) * qsa.index_dim ..][0..qsa.index_dim];
                    for (0..qsa.index_dim) |d| {
                        dots[d] = @as(f64, qsa.bf16ToF32(q_row[d])) * @as(f64, qsa.bf16ToF32(k_row[d]));
                    }
                    const dot = sumIn(acc, order, &dots);
                    hterms[h] = if (dot <= 0.0) 0.0 else dot;
                }
                const total = sumIn(acc, order, &hterms);
                const scaled: f32 = @floatCast(total * @as(f64, qsa.inv_sqrt_dim));
                out[r * nb + b] = scaled;
            }
        }
    }

    fn deinit(self: *ScoresCase) void {
        const a = self.rig.gpu.gpa;
        self.iq_host.deinit(a);
        self.pooled_host.deinit(a);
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
                .name = if (self.planted) "control: Thor QSA Top-512 select with promoted unselected block" else "cuda Thor QSA Top-512 radix select",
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

    pub fn prepare(self: *SelectCase, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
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
        // Gate 1 uses pos0=2050: row 0 is dense (512 blocks), rows 1..4 are sparse (513) with trailing blocks.
        self.pos0 = if (fill == .nonfinite) 2050 else @intCast(nb * qsa.block_ratio - rows);
        _ = try qsa.selectLaunch(self.pos0, rows, nb);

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
        if (fill == .nonfinite) {
            const pos_nan: f32 = @bitCast(@as(u32, 0x7fc1_0001));
            const neg_nan: f32 = @bitCast(@as(u32, 0xffc1_0002));
            const pinf: f32 = std.math.inf(f32);
            const ninf: f32 = -std.math.inf(f32);
            for (0..rows) |r| {
                const row = scores[r * nb .. (r + 1) * nb];
                // Completed/dense prefix nonfinites and signed zeros.
                row[0] = pos_nan;
                row[1] = pinf;
                row[2] = ninf;
                row[3] = neg_nan;
                row[4] = -0.0;
                row[5] = 0.0;
                // Unscored trailing region nonfinites must never enter selection.
                if (nb > 520) {
                    row[513] = pos_nan;
                    row[514] = pinf;
                    row[nb - 1] = pos_nan;
                }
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
        if (self.planted) {
            // Mutate a completed, unselected block in row 0 and prove the oracle output changes before upload.
            const end_pos0: usize = @intCast(@as(i64, self.pos0) + 1);
            const complete0 = end_pos0 / qsa.block_ratio;
            const chosen0 = self.want_ids.items[0..qsa.top_blocks];
            var victim: ?usize = null;
            for (0..complete0) |b| {
                if (std.mem.indexOfScalar(i32, chosen0, @intCast(b)) == null) {
                    victim = b;
                    break;
                }
            }
            const idx = victim orelse return error.IneffectiveControl;
            scores[idx] = std.math.inf(f32);
            const verify_ids = try a.alloc(i32, stride);
            defer a.free(verify_ids);
            @memset(verify_ids, -1);
            const check_res = try qsa.referenceSelectRow(a, scores[0..nb], end_pos0, qsa.top_blocks, qsa.block_ratio, self.compact, verify_ids);
            if (std.mem.eql(i32, verify_ids[0..check_res.written], self.want_ids.items[0..self.want_written.items[0]])) {
                return error.IneffectiveControl;
            }
        }

        const pos_buf = [1]i32{self.pos0};
        self.sc_dev = try self.rig.input(std.mem.sliceAsBytes(scores));
        self.pos_dev = try self.rig.input(std.mem.sliceAsBytes(&pos_buf));
        self.ids_dev = try self.rig.output(rows * stride * @sizeOf(i32));
        self.nkr_dev = try self.rig.output(rows * @sizeOf(i32));
        self.spr_dev = try self.rig.output(rows * @sizeOf(i32));
        return true;
    }

    pub fn run(self: *SelectCase) !void {
        const launch = try qsa.selectLaunch(self.pos0, self.shape.rows, self.shape.n);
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
            .{ .grid = .{ .x = launch.grid_x, .y = 1, .z = 1 }, .block = .{ .x = threads } },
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
            if (n == 0) {
                for (got_ids[off .. off + stride]) |v| if (v != -1) return select_rule;
            } else if (!std.mem.eql(i32, got_ids[off .. off + n], self.want_ids.items[off .. off + n])) {
                return select_rule;
            }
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
    var sc_real: ScoresCase = .{ .rig = .{ .gpu = gpu, .s = stream }, .enc = enc, .f = scores_fn, .mode = .real };
    defer sc_real.deinit();
    var sc_ctl_shapes: ScoresCase = .{ .rig = .{ .gpu = gpu, .s = stream }, .enc = enc, .f = scores_fn, .mode = .ctl_shapes };
    defer sc_ctl_shapes.deinit();
    var sc_ctl_sums: ScoresCase = .{ .rig = .{ .gpu = gpu, .s = stream }, .enc = enc, .f = scores_fn, .mode = .ctl_sums };
    defer sc_ctl_sums.deinit();
    var sel_real: SelectCase = .{ .rig = .{ .gpu = gpu, .s = stream }, .fns = sel_fns, .planted = false };
    defer sel_real.deinit();
    var sel_ctl: SelectCase = .{ .rig = .{ .gpu = gpu, .s = stream }, .fns = sel_fns, .planted = true };
    defer sel_ctl.deinit();
    var tally: g.Tally = .{};
    try g.runAll(gpu.gpa, &.{
        sc_real.kernel(),
        sc_ctl_shapes.kernel(),
        sc_ctl_sums.kernel(),
        sel_real.kernel(),
        sel_ctl.kernel(),
    }, 0x7433, &tally);
    std.debug.print("SUMMARY thor_qsa_select: {d} pass, {d} fail; {d} controls red, {d} missed\n", .{
        tally.passed, tally.failed, tally.caught, tally.missed,
    });
    try check.expect(tally.problems() == 0, "Thor QSA scores/select contract: {d} failures", .{tally.problems()});
}
