//! Ling-3.3-flash BailingCSAIndexer CUDA kernels (ling_csa.cuh) under contract gates 1-4 and planted controls.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const options = @import("contract_options");
const check = @import("check.zig");
const rig_ = @import("contract_rig.zig");
const ref = @import("contract_ling_csa_ref.zig");

const c = core.contract.spec;
const g = core.contract.gates;
const idx_dim = ref.idx_dim;
const csa_ratio = ref.csa_ratio;

fn depth128(_: c.Shape) usize {
    return idx_dim;
}

fn depthScore(s: c.Shape) usize {
    return idx_dim + s.k;
}

fn depthNone(_: c.Shape) usize {
    return 0;
}

const update_shapes = [_]c.Shape{
    .{ .rows = 2, .n = idx_dim, .k = idx_dim },
    .{ .rows = 10, .n = idx_dim, .k = idx_dim },
};
const score_shapes = [_]c.Shape{
    .{ .rows = 1, .n = 33, .k = 4 },
    .{ .rows = 4, .n = 65, .k = 32 },
    .{ .rows = 2, .n = 130, .k = 64 },
};
const topk_shapes = [_]c.Shape{
    .{ .rows = 2, .n = 40, .k = 16 },
    .{ .rows = 2, .n = 12, .k = 16 },
    .{ .rows = 3, .n = 300, .k = 64 },
    .{ .rows = 2, .n = 600, .k = 512 },
};

pub const UpdateKeys = struct {
    rig: rig_.Rig,
    f: cuda.Function,
    control: bool = false,
    use_mrope: bool = false,
    shape: c.Shape = undefined,
    fill: g.Fill = .random,
    layernorm: bool = true,
    weighted: bool = true,
    rope_base: c_int = 0,
    eps: f32 = 1e-6,
    frame_end: c_int = 0,
    mrope_delta: c_int = 0,
    hw_n: c_int = 0,
    wk: []u16 = &.{},
    wkg: []u16 = &.{},
    ape: []f32 = &.{},
    kn_w: []f32 = &.{},
    kn_b: []f32 = &.{},
    inv_freq: []f32 = &.{},
    pos3_host: []i32 = &.{},
    rope_mag: []f64 = &.{},
    in: [7]u64 = @splat(0),
    pos3_dev: u64 = 0,
    raw_k: u64 = 0,
    raw_g: u64 = 0,
    out: u64 = 0,

    const vt = g.hooks(UpdateKeys);

    pub fn deinit(self: *UpdateKeys) void {
        self.free();
        self.rig.deinit();
    }

    fn free(self: *UpdateKeys) void {
        const a = self.rig.gpu.gpa;
        inline for (.{ "wk", "wkg", "ape", "kn_w", "kn_b", "inv_freq", "pos3_host", "rope_mag" }) |field| {
            a.free(@field(self, field));
            @field(self, field) = &.{};
        }
    }

    pub fn kernel(self: *UpdateKeys) g.Kernel {
        const name = if (self.control)
            "control: cuda ling ling_glue tf_ling_csa_update_keys fp16 mean sum"
        else if (self.use_mrope)
            "cuda ling ling_glue tf_ling_csa_update_keys (3D M-RoPE)"
        else
            "cuda ling ling_glue tf_ling_csa_update_keys";
        return .{
            .spec = .{
                .name = name,
                .accum = .f32,
                .depth = depth128,
                .ops = 8,
                .out = .bf16,
                .tiles = .{ .{ .size = 8, .step = 1, .min = 1 }, .{}, .{} },
                .served = &update_shapes,
                .sums = .{ .f16 = 100, .bf16 = 100, .why = "128-channel LayerNorm mean cancellation requires FP32 reduction" },
            },
            .ctx = self,
            .vt = &vt,
            .control = if (self.control) .sums else null,
        };
    }

    pub fn prepare(self: *UpdateKeys, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n != idx_dim or shape.k != idx_dim) return false;
        self.free();
        self.rig.reset();
        self.shape = shape;
        self.fill = fill;
        const a = self.rig.gpu.gpa;
        const blocks = shape.rows;
        const tok_rows = blocks * csa_ratio;
        self.wk = try a.alloc(u16, tok_rows * idx_dim);
        self.wkg = try a.alloc(u16, tok_rows * idx_dim);
        self.ape = try a.alloc(f32, csa_ratio * idx_dim);
        self.kn_w = try a.alloc(f32, idx_dim);
        self.kn_b = try a.alloc(f32, idx_dim);
        self.inv_freq = try a.alloc(f32, 32);
        self.rope_mag = try a.alloc(f64, blocks * idx_dim);
        if (fill == .stress) {
            self.layernorm = true;
            self.weighted = false;
            self.rope_base = 0;
            self.eps = 0.0;
            @memset(self.wkg, 0);
            @memset(self.ape, 0.0);
            @memset(self.kn_w, 1.0);
            self.kn_w[65] = 65536.0;
            @memset(self.kn_b, 0.0);
            @memset(self.inv_freq, 0.0);
            for (0..tok_rows) |r| {
                const row = self.wk[r * idx_dim ..][0..idx_dim];
                @memset(row, 0);
                row[0] = c.toBf16(16384.0);
                for (1..65) |d| row[d] = c.toBf16(0.0625);
                row[127] = c.toBf16(-16384.0);
            }
        } else {
            var prng = std.Random.DefaultPrng.init(seed);
            const rng = prng.random();
            self.layernorm = if (fill == .nonfinite) false else (seed & 1) == 0;
            self.weighted = if (fill == .nonfinite) false else (seed & 2) == 0;
            self.rope_base = if (fill == .nonfinite) 0 else @intCast((seed % 5) * 4);
            self.eps = 1e-6;
            for (self.wk) |*v| v.* = c.toBf16(rng.float(f32) * 2 - 1);
            for (self.wkg) |*v| v.* = c.toBf16(rng.float(f32) * 2 - 1);
            for (self.ape) |*v| v.* = rng.float(f32) - 0.5;
            for (self.kn_w) |*v| v.* = 0.5 + rng.float(f32);
            for (self.kn_b) |*v| v.* = rng.float(f32) * 0.5 - 0.25;
            for (self.inv_freq, 0..) |*v, pi| v.* = @floatCast(std.math.pow(f64, 10000.0, -@as(f64, @floatFromInt(2 * pi)) / 64.0));
            if (fill == .nonfinite and blocks >= 4) {
                self.wk[0] = c.toBf16(std.math.nan(f32));
                self.wk[4 * idx_dim] = c.toBf16(std.math.inf(f32));
                self.wk[8 * idx_dim] = c.toBf16(-std.math.inf(f32));
            }
        }
        const pos0 = [_]c_int{0};
        self.in[0] = try self.rig.input(std.mem.sliceAsBytes(self.wk));
        self.in[1] = try self.rig.input(std.mem.sliceAsBytes(self.wkg));
        self.in[2] = try self.rig.input(std.mem.sliceAsBytes(self.ape));
        self.in[3] = try self.rig.input(std.mem.sliceAsBytes(self.kn_w));
        self.in[4] = try self.rig.input(std.mem.sliceAsBytes(self.kn_b));
        self.in[5] = try self.rig.input(std.mem.sliceAsBytes(self.inv_freq));
        self.in[6] = try self.rig.input(std.mem.sliceAsBytes(&pos0));
        if (self.use_mrope) {
            const img = @import("lanes").stream.Image{ .pixels = &.{}, .gh = 4, .gw = 6, .tokens = 6, .at = 1 };
            self.pos3_host = try a.alloc(i32, 7 * 3);
            var delta: i32 = 0;
            @import("ling_cuda").vision.Images.buildPos3(&.{img}, 2, true, self.pos3_host, &delta);
            self.pos3_dev = try self.rig.input(std.mem.sliceAsBytes(self.pos3_host));
            self.frame_end = 7;
            self.mrope_delta = delta;
            self.hw_n = 20;
        } else {
            self.pos3_dev = 0;
            self.frame_end = 0;
            self.mrope_delta = 0;
            self.hw_n = 0;
        }
        self.raw_k = try self.rig.scratch(8 * csa_ratio * idx_dim * 2);
        self.raw_g = try self.rig.scratch(8 * csa_ratio * idx_dim * 2);
        self.out = try self.rig.output(blocks * idx_dim * 2);
        return true;
    }

    pub fn run(self: *UpdateKeys) !void {
        var a: cuda.Args = .{};
        for (self.in) |p| a.add(p);
        inline for (.{ self.raw_k, self.raw_g, self.out }) |p| a.add(p);
        const tok_rows: c_int = @intCast(self.shape.rows * csa_ratio);
        inline for (.{ tok_rows, @as(c_int, @intCast(self.shape.rows)), @as(c_int, csa_ratio), self.rope_base, @as(c_int, @intFromBool(self.layernorm)), @as(c_int, @intFromBool(self.weighted)) }) |v| a.add(v);
        a.add(self.eps);
        a.add(self.pos3_dev);
        inline for (.{ self.frame_end, self.mrope_delta, self.hw_n }) |v| a.add(v);
        try cuda.launch.launch(self.f, .{ .grid = .{ .x = 1 }, .block = .{ .x = 128 } }, self.rig.s, &a);
        try self.rig.s.synchronize();
    }

    pub fn count(self: *UpdateKeys) usize {
        return self.shape.rows * idx_dim;
    }

    pub fn reference(self: *UpdateKeys, want: []f64, mag: []f64) !void {
        const p3: ?[]const i32 = if (self.use_mrope) self.pos3_host else null;
        for (0..self.shape.rows) |blk| {
            ref.evalUpdateBlock(self.wk, self.wkg, self.ape, self.kn_w, self.kn_b, self.inv_freq, blk, self.rope_base, self.layernorm, self.weighted, self.eps, p3, @intCast(self.frame_end), self.mrope_delta, @intCast(self.hw_n), null, .sequential, want[blk * idx_dim ..][0..idx_dim], self.rope_mag[blk * idx_dim ..][0..idx_dim], mag[blk * idx_dim ..][0..idx_dim]);
        }
    }

    pub fn bounds(self: *UpdateKeys, want: []const f64, _: []const f64, allow: []f64) !void {
        if (self.fill == .stress) return;
        for (allow, want, self.rope_mag) |*l, w, rm| {
            const extra = 0x1p-6 * (rm + @abs(w)) + 1e-5;
            if (std.math.isFinite(extra)) l.* = @max(l.*, extra);
        }
    }

    pub fn simulate(self: *UpdateKeys, acc: c.Accum, order: g.Order, out: []f64) !void {
        const p3: ?[]const i32 = if (self.use_mrope) self.pos3_host else null;
        for (0..self.shape.rows) |blk| {
            ref.evalUpdateBlock(self.wk, self.wkg, self.ape, self.kn_w, self.kn_b, self.inv_freq, blk, self.rope_base, self.layernorm, self.weighted, self.eps, p3, @intCast(self.frame_end), self.mrope_delta, @intCast(self.hw_n), acc, order, out[blk * idx_dim ..][0..idx_dim], self.rope_mag[blk * idx_dim ..][0..idx_dim], null);
        }
    }
};

pub const Score = struct {
    rig: rig_.Rig,
    f: cuda.Function,
    control: bool = false,
    shape: c.Shape = undefined,
    budget: usize = 16,
    q: []u16 = &.{},
    w: []u16 = &.{},
    kc: []u16 = &.{},
    in: [4]u64 = @splat(0),
    out: u64 = 0,

    const vt = g.hooks(Score);

    pub fn deinit(self: *Score) void {
        self.free();
        self.rig.deinit();
    }

    fn free(self: *Score) void {
        const a = self.rig.gpu.gpa;
        inline for (.{ "q", "w", "kc" }) |field| {
            a.free(@field(self, field));
            @field(self, field) = &.{};
        }
    }

    pub fn kernel(self: *Score) g.Kernel {
        const name = if (self.control)
            "control: cuda ling ling_glue tf_ling_csa_score fp16 dot sum"
        else
            "cuda ling ling_glue tf_ling_csa_score";
        return .{
            .spec = .{
                .name = name,
                .accum = .f32,
                .depth = depthScore,
                .ops = 2,
                .out = .f32,
                .nan = .{ .stated = "ReLU gate (dot > 0) skips NaN dots; NaN/+Inf/-Inf in w_idx propagate when dot > 0" },
                .tiles = .{ .{ .size = 1, .step = 1, .min = 1 }, .{ .size = 4, .step = 1, .min = 17 }, .{} },
                .served = &score_shapes,
                .sums = .{ .f16 = 100, .bf16 = 100, .why = "128-dim dot cancellation is exact in FP32 and misses by >1e6x in FP16/BF16" },
            },
            .ctx = self,
            .vt = &vt,
            .control = if (self.control) .sums else null,
        };
    }

    pub fn prepare(self: *Score, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n <= self.budget or shape.k == 0 or shape.k > 64) return false;
        self.free();
        self.rig.reset();
        self.shape = shape;
        const a = self.rig.gpu.gpa;
        const rows = shape.rows;
        const blks = shape.n;
        const heads = shape.k;
        self.q = try a.alloc(u16, rows * heads * idx_dim);
        self.w = try a.alloc(u16, rows * heads);
        self.kc = try a.alloc(u16, blks * idx_dim);
        if (fill == .stress) {
            @memset(self.kc, c.toBf16(1.0));
            @memset(self.w, c.toBf16(1.0));
            for (0..rows * heads) |rh| {
                const qrow = self.q[rh * idx_dim ..][0..idx_dim];
                @memset(qrow, 0);
                qrow[0] = c.toBf16(16384.0);
                for (1..65) |d| qrow[d] = c.toBf16(0.0625);
                qrow[127] = c.toBf16(-16384.0);
            }
        } else {
            var prng = std.Random.DefaultPrng.init(seed);
            const rng = prng.random();
            for (self.q) |*v| v.* = c.toBf16(rng.float(f32) * 2 - 1);
            for (self.w) |*v| v.* = c.toBf16(rng.float(f32) * 2 - 1);
            for (self.kc) |*v| v.* = c.toBf16(rng.float(f32) * 2 - 1);
            if (fill == .nonfinite and rows >= 4) {
                for (0..3) |r| @memset(self.q[(r * heads) * idx_dim ..][0..idx_dim], c.toBf16(1.0));
                @memset(self.kc, c.toBf16(1.0));
                self.w[0] = c.toBf16(std.math.nan(f32));
                self.w[heads] = c.toBf16(std.math.inf(f32));
                self.w[2 * heads] = c.toBf16(-std.math.inf(f32));
            }
        }
        const pos0 = [_]c_int{@intCast(blks * csa_ratio - 1)};
        self.in[0] = try self.rig.input(std.mem.sliceAsBytes(self.q));
        self.in[1] = try self.rig.input(std.mem.sliceAsBytes(self.w));
        self.in[2] = try self.rig.input(std.mem.sliceAsBytes(self.kc));
        self.in[3] = try self.rig.input(std.mem.sliceAsBytes(&pos0));
        self.out = try self.rig.output(rows * blks * 4);
        return true;
    }

    pub fn run(self: *Score) !void {
        var a: cuda.Args = .{};
        for (self.in) |p| a.add(p);
        a.add(self.out);
        inline for (.{ self.shape.rows, self.shape.k, csa_ratio, self.budget, self.shape.n, self.shape.n }) |v| a.add(@as(c_int, @intCast(v)));
        const gx: u32 = @intCast((self.shape.n + 3) / 4);
        try cuda.launch.launch(self.f, .{ .grid = .{ .x = gx, .y = @intCast(self.shape.rows) }, .block = .{ .x = 128 } }, self.rig.s, &a);
        try self.rig.s.synchronize();
    }

    pub fn count(self: *Score) usize {
        return self.shape.rows * self.shape.n;
    }

    pub fn reference(self: *Score, want: []f64, mag: []f64) !void {
        for (0..self.shape.rows) |r| for (0..self.shape.n) |blk| {
            const res = ref.evalScore(self.q, self.w, self.kc, r, blk, self.shape.k, null, .sequential);
            want[r * self.shape.n + blk] = res.val;
            mag[r * self.shape.n + blk] = res.mag;
        };
    }

    pub fn simulate(self: *Score, acc: c.Accum, order: g.Order, out: []f64) !void {
        for (0..self.shape.rows) |r| for (0..self.shape.n) |blk| {
            out[r * self.shape.n + blk] = ref.evalScore(self.q, self.w, self.kc, r, blk, self.shape.k, acc, order).val;
        };
    }
};

pub const TopkExpand = struct {
    rig: rig_.Rig,
    f: cuda.Function,
    control: bool = false,
    shape: c.Shape = undefined,
    tok_w: usize = 0,
    pos0: usize = 0,
    scores: []f32 = &.{},
    want_tokens: []i32 = &.{},
    want_counts: []i32 = &.{},
    in: [2]u64 = @splat(0),
    out_tok: u64 = 0,
    out_cnt: u64 = 0,

    const vt = g.hooks(TopkExpand);

    pub fn deinit(self: *TopkExpand) void {
        self.free();
        self.rig.deinit();
    }

    fn free(self: *TopkExpand) void {
        const a = self.rig.gpu.gpa;
        inline for (.{ "scores", "want_tokens", "want_counts" }) |field| {
            a.free(@field(self, field));
            @field(self, field) = &.{};
        }
    }

    pub fn kernel(self: *TopkExpand) g.Kernel {
        const name = if (self.control)
            "control: cuda ling ling_glue tf_ling_csa_topk_expand high-index tie"
        else
            "cuda ling ling_glue tf_ling_csa_topk_expand";
        return .{
            .spec = .{
                .name = name,
                .accum = .none,
                .depth = depthNone,
                .out = .raw,
                .nan = .{ .stated = "NaN scores map to key 0 below -Inf; +Inf ranks first; ties break by lowest block index" },
                .tiles = .{ .{ .size = 1, .step = 1, .min = 1 }, .{}, .{} },
                .served = &topk_shapes,
            },
            .ctx = self,
            .vt = &vt,
            .control = if (self.control) .shapes else null,
        };
    }

    pub fn prepare(self: *TopkExpand, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n == 0 or shape.k == 0 or shape.k > 512) return false;
        self.free();
        self.rig.reset();
        self.shape = shape;
        const a = self.rig.gpu.gpa;
        const rows = shape.rows;
        const max_blks = shape.n;
        const budget = shape.k;
        self.tok_w = budget * csa_ratio + csa_ratio - 1;
        self.pos0 = max_blks * csa_ratio + (if (max_blks > budget) @as(usize, 0) else 1);
        self.scores = try a.alloc(f32, rows * max_blks);
        self.want_tokens = try a.alloc(i32, rows * self.tok_w);
        self.want_counts = try a.alloc(i32, rows);
        @memset(self.want_tokens, 0);

        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        for (self.scores) |*v| v.* = rng.float(f32) * 2 - 1;
        if (max_blks > budget and max_blks >= budget + 8) {
            for (0..rows) |r| {
                const sc = self.scores[r * max_blks ..][0..max_blks];
                for (sc, 0..) |*v, b| v.* = -10.0 - @as(f32, @floatFromInt(b)) * 0.001;
                for (0..budget - 3) |b| sc[b] = 10.0 + @as(f32, @floatFromInt(b)) * 0.01;
                for (0..8) |t| sc[budget - 3 + t] = 0.5;
            }
        }
        if (fill == .nonfinite and max_blks > budget) {
            const sc = self.scores[0..max_blks];
            sc[0] = std.math.nan(f32);
            sc[1] = -std.math.inf(f32);
            sc[2] = std.math.inf(f32);
            sc[3] = -0.0;
            sc[4] = 0.0;
            sc[5] = std.math.nan(f32);
        }
        try ref.computeTopkRef(a, self.scores, rows, max_blks, budget, self.pos0, self.tok_w, self.want_tokens, self.want_counts);
        const pos_arr = [_]c_int{@intCast(self.pos0)};
        self.in[0] = try self.rig.input(std.mem.sliceAsBytes(self.scores));
        self.in[1] = try self.rig.input(std.mem.sliceAsBytes(&pos_arr));
        self.out_tok = try self.rig.output(rows * self.tok_w * 4);
        self.out_cnt = try self.rig.output(rows * 4);
        return true;
    }

    pub fn run(self: *TopkExpand) !void {
        var a: cuda.Args = .{};
        inline for (.{ self.in[0], self.in[1], self.out_tok, self.out_cnt }) |p| a.add(p);
        inline for (.{ self.shape.rows, csa_ratio, self.shape.k, self.shape.n, self.tok_w, self.shape.n }) |v| a.add(@as(c_int, @intCast(v)));
        try cuda.launch.launch(self.f, .{ .grid = .{ .x = @intCast(self.shape.rows) }, .block = .{ .x = 256 } }, self.rig.s, &a);
        try self.rig.s.synchronize();
    }

    pub fn count(self: *TopkExpand) usize {
        return self.shape.rows * self.tok_w * 4 + self.shape.rows * 4;
    }

    pub fn reference(self: *TopkExpand, want: []f64, mag: []f64) !void {
        _ = self;
        @memset(want, 0.0);
        @memset(mag, 0.0);
    }

    pub fn check(self: *TopkExpand, _: g.Gate) !?[]const u8 {
        const out = try self.rig.outputBytes();
        const tok_bytes = self.shape.rows * self.tok_w * 4;
        for (0..self.shape.rows) |r| {
            const got_cnt = std.mem.readInt(i32, out[tok_bytes + r * 4 ..][0..4], .little);
            if (got_cnt != self.want_counts[r]) return "csa topk count mismatch";
            const n: usize = @intCast(self.want_counts[r]);
            for (0..n) |i| {
                const got_t = std.mem.readInt(i32, out[(r * self.tok_w + i) * 4 ..][0..4], .little);
                if (got_t != self.want_tokens[r * self.tok_w + i]) return "csa topk token index mismatch";
            }
        }
        return null;
    }
};

pub const Set = struct {
    ctl: cuda.Module,
    upd: [3]UpdateKeys = undefined,
    sc: [2]Score = undefined,
    tk: [2]TopkExpand = undefined,

    pub fn init(gpu: check.Gpu, s: cuda.Stream, lg: cuda.Module, a: std.mem.Allocator, list: *std.ArrayList(g.Kernel)) !Set {
        if (!options.controls) return error.BuiltWithoutControls;
        var ctl = try cuda.Module.load(gpu.d, &@import("contract_control_image.zig").controls);
        errdefer ctl.unload();
        const rig: rig_.Rig = .{ .gpu = gpu, .s = s };
        var out: Set = .{ .ctl = ctl };
        out.upd[0] = .{ .rig = rig, .f = try lg.function("tf_ling_csa_update_keys") };
        out.upd[1] = .{ .rig = rig, .f = try lg.function("tf_ling_csa_update_keys"), .use_mrope = true };
        out.upd[2] = .{ .rig = rig, .f = try ctl.function("tf_ctl_ling_csa_update_keys_f16_sum"), .control = true };
        out.sc[0] = .{ .rig = rig, .f = try lg.function("tf_ling_csa_score") };
        out.sc[1] = .{ .rig = rig, .f = try ctl.function("tf_ctl_ling_csa_score_f16_sum"), .control = true };
        out.tk[0] = .{ .rig = rig, .f = try lg.function("tf_ling_csa_topk_expand") };
        out.tk[1] = .{ .rig = rig, .f = try ctl.function("tf_ctl_ling_csa_topk_expand_bad_tie"), .control = true };
        _ = a;
        _ = list;
        return out;
    }

    pub fn append(self: *Set, a: std.mem.Allocator, list: *std.ArrayList(g.Kernel)) !void {
        for (&self.upd) |*x| try list.append(a, x.kernel());
        for (&self.sc) |*x| try list.append(a, x.kernel());
        for (&self.tk) |*x| try list.append(a, x.kernel());
    }

    pub fn deinit(self: *Set) void {
        for (&self.upd) |*x| x.deinit();
        for (&self.sc) |*x| x.deinit();
        for (&self.tk) |*x| x.deinit();
        self.ctl.unload();
    }
};
