//! CUDA contract for TF_FLASHNEXT_HEAD_SCREEN: fn_head_* and tf_affine4_screen* parity vs BF16 head.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const flash = @import("flashnext");
const check_ = @import("check.zig");
const rig_ = @import("contract_rig.zig");
const xsnorm_k = @import("contract_flashnext_head_xsnorm.zig");

const c = core.contract.spec;
const g = core.contract.gates;
const hs_fn = flash.head_screen.NS(flash.shapes.flashnext);
const hs_q4 = flash.head_screen.NS(flash.shapes.qwen4_moe);
const GemvPart = extern struct { w: u64, scales: u64, biases: u64, out: u64, n: c_int, npad: c_int, sk: c_int, tiles: c_int };

pub const Fns = struct {
    hc: cuda.Module,
    affine8: cuda.Module,
    affine_prefill: cuda.Module,
    affine4_pack: cuda.Module,
    an: cuda.qlinear.AffineNKernels,
    qmmf_lane: cuda.qmmf.Lane,
    packn: cuda.Function,
    screen: [4]cuda.Function,
    blocks: [4]usize,
    rescore_grid: usize,
    xs_norm: cuda.Function,
    seed_mask64: cuda.Function,
    cert_mask64: cuda.Function,
    compact_mask64: cuda.Function,
    rescore: [3]cuda.Function,
    unpack_best: cuda.Function,
    row_best: cuda.Function,

    pub fn load(gpu: check_.Gpu, mtp: cuda.Module) !Fns {
        var f: Fns = undefined;
        const kk = cuda.kernels;
        f.hc = try cuda.Module.load(gpu.d, kk.flashnext_hc);
        errdefer f.hc.unload();
        f.affine8 = try cuda.Module.load(gpu.d, kk.affine8);
        errdefer f.affine8.unload();
        f.affine_prefill = try cuda.Module.load(gpu.d, kk.affine_prefill);
        errdefer f.affine_prefill.unload();
        f.affine4_pack = try cuda.Module.load(gpu.d, kk.affine4_pack);
        errdefer f.affine4_pack.unload();
        const cap = try gpu.ctx.capability();
        const sms: usize = @intCast(@max(try gpu.ctx.attribute(.multiprocessor_count), 1));
        f.an = try cuda.qlinear.AffineNKernels.resolve(gpu.d, f.affine8, f.affine_prefill, f.affine4_pack, @intCast(sms), cap == 121);
        errdefer f.an.deinit();
        f.qmmf_lane = try cuda.qmmf.Lane.load(gpu.d, @intCast(cap / 10));
        errdefer f.qmmf_lane.unload();
        f.packn = try f.affine8.function("tf_affinen_pack");
        const s_names = [_][:0]const u8{ "tf_affine4_screen16", "tf_affine4_screen32", "tf_affine4_screen64", "tf_affine4_screen128" };
        const s_smem = [_]u32{ hs_fn.screen16_smem, hs_fn.screen32_smem, hs_fn.screen64_smem, hs_fn.screen128_smem };
        const s_thr = [_]u32{ 128, 128, 128, 256 };
        for (s_names, s_smem, s_thr, 0..) |nm, sm, thr, i| {
            f.screen[i] = try f.affine8.function(nm);
            try f.screen[i].allowDynamicShared(sm);
            f.blocks[i] = @max(1, try f.screen[i].occupancy(thr, sm)) * sms;
        }
        f.rescore_grid = sms * 4;
        f.xs_norm = try f.hc.function("fn_head_xs_norm");
        f.seed_mask64 = try f.hc.function("fn_head_seed_mask64");
        f.cert_mask64 = try f.hc.function("fn_head_cert_mask64");
        f.compact_mask64 = try f.hc.function("fn_head_compact_mask64");
        const r_names = [_][:0]const u8{ "fn_head_rescore16_best", "fn_head_rescore32_best", "fn_head_rescore64_best" };
        const r_smem = [_]u32{ hs_fn.rescore16_shared, hs_fn.rescore32_shared, hs_fn.rescore64_shared };
        for (r_names, r_smem, 0..) |nm, sm, i| {
            f.rescore[i] = try f.hc.function(nm);
            try f.rescore[i].allowDynamicShared(sm);
        }
        f.unpack_best = try f.hc.function("fn_head_unpack_best");
        f.row_best = try mtp.function("fn_row_best");
        return f;
    }

    pub fn unload(f: *Fns) void {
        f.qmmf_lane.unload();
        f.an.deinit();
        f.affine4_pack.unload();
        f.affine_prefill.unload();
        f.affine8.unload();
        f.hc.unload();
    }
};

fn go(f: cuda.Function, s: cuda.Stream, grid: [3]usize, threads: u32, shared: u32, ptrs: []const u64, ints: []const usize) !void {
    var a: cuda.Args = .{};
    for (ptrs) |x| a.add(x);
    for (ints) |x| a.add(@as(c_int, @intCast(x)));
    const cfg: cuda.Config = .{ .grid = .{ .x = @intCast(grid[0]), .y = @intCast(grid[1]), .z = @intCast(grid[2]) }, .block = .{ .x = threads }, .shared = shared };
    try cuda.launch.launch(f, cfg, s, &a);
}

pub const Mode = enum { parity_seams, engaged_pruning, ties_and_rescue, weakened_bound_control };

const seam_shapes = [_]c.Shape{
    .{ .rows = 16, .n = 256, .k = 2560 },
    .{ .rows = 1, .n = 63, .k = 2048 },
    .{ .rows = 15, .n = 191, .k = 2560 },
    .{ .rows = 17, .n = 257, .k = 2560 },
    .{ .rows = 32, .n = 511, .k = 2048 },
    .{ .rows = 33, .n = 513, .k = 2560 },
    .{ .rows = 64, .n = 1024, .k = 2560 },
    .{ .rows = 65, .n = 1023, .k = 2560 },
    .{ .rows = 129, .n = 257, .k = 2048 },
};

const prune_shapes = [_]c.Shape{
    .{ .rows = 16, .n = 2048, .k = 2560 },
    .{ .rows = 32, .n = 2048, .k = 2560 },
    .{ .rows = 64, .n = 2048, .k = 2560 },
    .{ .rows = 65, .n = 2048, .k = 2560 },
};

const tie_shapes = [_]c.Shape{
    .{ .rows = 16, .n = 512, .k = 2560 },
    .{ .rows = 33, .n = 513, .k = 2048 },
    .{ .rows = 64, .n = 1024, .k = 2560 },
};

fn noSums(_: c.Shape) usize {
    return 0;
}

pub const HeadScreen = struct {
    rig: rig_.Rig,
    f: *const Fns,
    mode: Mode,
    arena: std.heap.ArenaAllocator,
    rows: usize = 0,
    v: usize = 0,
    k: usize = 0,
    nb: usize = 0,
    npad: usize = 0,
    x_dev: u64 = 0,
    bf16_w: cuda.qmmf.Weight = undefined,
    q4: cuda.qlinear.AffineN = undefined,
    err_norm_dev: u64 = 0,
    xs_dev: u64 = 0,
    bmax_dev: u64 = 0,
    ubmax_dev: u64 = 0,
    xnorm_dev: u64 = 0,
    seed_blk_dev: u64 = 0,
    mark_dev: u64 = 0,
    uni_dev: u64 = 0,
    umask_dev: u64 = 0,
    ucount_dev: u64 = 0,
    best_u64_dev: u64 = 0,
    out_dev: u64 = 0,
    ref_logits_dev: u64 = 0,
    ref_best_dev: u64 = 0,
    row_nonfinite: []bool = &.{},
    decoy_blk: u32 = 0,
    rescue_row: ?usize = null,
    msg: [240]u8 = undefined,

    pub fn init(gpu: check_.Gpu, s: cuda.Stream, f: *const Fns, mode: Mode) HeadScreen {
        return .{ .rig = .{ .gpu = gpu, .s = s }, .f = f, .mode = mode, .arena = .init(gpu.gpa) };
    }

    pub fn deinit(self: *HeadScreen) void {
        self.arena.deinit();
        self.rig.deinit();
    }

    const vt = g.hooks(HeadScreen);

    pub fn kernel(self: *HeadScreen) g.Kernel {
        return .{ .spec = .{
            .name = switch (self.mode) {
                .parity_seams => "cuda flashnext fn_head_* screen/rescore parity vs BF16 head (seams, ties, nonfinite)",
                .engaged_pruning => "cuda flashnext fn_head_* engaged pruning parity vs BF16 head",
                .ties_and_rescue => "cuda flashnext fn_head_* exact ties and shadow-underestimated winner rescue vs BF16 head",
                .weakened_bound_control => "control: fn_head_* weakened err_norm bound drops true BF16 winner",
            },
            .accum = .none,
            .depth = noSums,
            .out = .raw,
            .nan = .{ .stated = "nonfinite rows trigger full-block fallback and unpack (NaN, NaN, -1, 0); finite rows match ordinary BF16 head (max, col)" },
            .tiles = .{ .{}, .{}, .{} },
            .served = switch (self.mode) {
                .parity_seams => &seam_shapes,
                .engaged_pruning => &prune_shapes,
                .ties_and_rescue, .weakened_bound_control => &tie_shapes,
            },
        }, .ctx = self, .vt = &vt, .control = if (self.mode == .weakened_bound_control) .shapes else null };
    }

    fn quantizeRow(row_bytes: []const u8, k: usize, words: []u32, scales: []u16, biases: []u16) !f32 {
        return switch (k) {
            2560 => hs_fn.narrowRow(row_bytes, hs_fn.bits, words, scales, biases),
            2048 => hs_q4.narrowRow(row_bytes, hs_q4.bits, words, scales, biases),
            else => error.UnexpectedTensor,
        };
    }

    fn dequantCode(words: []const u32, scales: []const u16, biases: []const u16, idx: usize) f32 {
        const g_idx = idx / 64;
        const bit = idx * 4;
        const code: u32 = (words[bit / 32] >> @intCast(bit % 32)) & 0xf;
        const sc = c.fromBf16(scales[g_idx]);
        const bi = c.fromBf16(biases[g_idx]);
        return @floatCast(sc * @as(f64, @floatFromInt(code)) + bi);
    }

    pub fn prepare(self: *HeadScreen, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        self.rig.reset();
        _ = self.arena.reset(.retain_capacity);
        if (shape.rows == 0 or shape.rows > 129 or shape.n == 0 or (shape.k != 2048 and shape.k != 2560)) return false;
        const a = self.arena.allocator();
        self.rows = shape.rows;
        self.v = shape.n;
        self.k = shape.k;
        self.nb = (self.v + 63) / 64;
        self.npad = self.nb * 64;
        self.rescue_row = null;
        const kw = self.k * 4 / 32;
        const kg = self.k / 64;
        var prng = std.Random.DefaultPrng.init(seed ^ 0x68656164);
        const rng = prng.random();

        const x_u16 = try a.alloc(u16, self.rows * self.k);
        const w_u16 = try a.alloc(u16, self.v * self.k);
        self.row_nonfinite = try a.alloc(bool, self.rows);
        @memset(self.row_nonfinite, false);

        for (x_u16) |*e| e.* = c.toBf16((rng.float(f32) * 2.0 - 1.0) * 0.25);
        for (w_u16) |*e| e.* = c.toBf16((rng.float(f32) * 2.0 - 1.0) * 0.25);

        if (self.mode == .engaged_pruning) {
            for (0..self.rows) |r| {
                const win_col = ((r * 131 + 17) % self.nb) * 64 + (r * 7) % 64;
                if (win_col < self.v) {
                    for (0..self.k) |j| {
                        const sgn: f32 = if (rng.boolean()) 0.5 else -0.5;
                        x_u16[r * self.k + j] = c.toBf16(sgn);
                        w_u16[win_col * self.k + j] = c.toBf16(sgn * 0.5);
                    }
                }
            }
        }

        if (self.v >= 128 and (self.mode == .parity_seams or self.mode == .ties_and_rescue or self.mode == .weakened_bound_control)) {
            const col_lo: usize = 7;
            const col_hi: usize = self.v - 1;
            // Exact cross-block tie (col_lo < col_hi) and intra-block tie (col_lo + 1).
            for (0..self.k) |j| {
                const wv = c.toBf16(if ((j & 3) == 0) 0.75 else -0.25);
                w_u16[col_lo * self.k + j] = wv;
                w_u16[(col_lo + 1) * self.k + j] = wv;
                w_u16[col_hi * self.k + j] = wv;
            }
            if (self.rows > 1) {
                for (0..self.k) |j| x_u16[1 * self.k + j] = c.toBf16(if ((j & 3) == 0) 0.5 else -0.125);
            }
            if (self.rows > 2) @memset(x_u16[2 * self.k ..][0..self.k], 0x8000);
        }

        const lay = cuda.qlinear.AffineN.layout(self.v, self.k, 4);
        const words = try a.alloc(u32, self.v * kw);
        const scales = try a.alloc(u16, self.v * kg);
        const biases = try a.alloc(u16, self.v * kg);
        const err_norms = try a.alloc(f32, lay.npad);
        @memset(err_norms, 0);

        // Shadow-underestimated true winner: 4-bit residual pushes exact BF16 winner above exact-coded decoy.
        if (self.nb >= 4 and fill != .nonfinite and (self.mode == .ties_and_rescue or self.mode == .weakened_bound_control)) {
            const r_res: usize = 0;
            const b_true: usize = 1;
            const b_decoy: usize = self.nb - 2;
            const col_true = b_true * 64 + 5;
            const col_decoy = b_decoy * 64 + 3;
            self.decoy_blk = @intCast(b_decoy);
            self.rescue_row = r_res;
            for (0..kg) |grp| {
                const base = col_true * self.k + grp * 64;
                w_u16[base + 0] = c.toBf16(0.0);
                w_u16[base + 1] = c.toBf16(16.0);
                for (2..64) |i| w_u16[base + i] = c.toBf16(1.5);
            }
            var tmp_w: [2560 * 4 / 32]u32 = undefined;
            var tmp_s: [2560 / 64]u16 = undefined;
            var tmp_b: [2560 / 64]u16 = undefined;
            _ = try quantizeRow(std.mem.sliceAsBytes(w_u16[col_true * self.k ..][0..self.k]), self.k, tmp_w[0..kw], tmp_s[0..kg], tmp_b[0..kg]);
            var exact_dot: f64 = 0;
            var q4_dot: f64 = 0;
            var x_l1: f64 = 0;
            for (0..self.k) |j| {
                const wf = c.fromBf16(w_u16[col_true * self.k + j]);
                const qf: f64 = dequantCode(tmp_w[0..kw], tmp_s[0..kg], tmp_b[0..kg], j);
                const xv: f32 = if (wf >= qf) 0.25 else -0.25;
                x_u16[r_res * self.k + j] = c.toBf16(xv);
                const xf = c.fromBf16(x_u16[r_res * self.k + j]);
                exact_dot += wf * xf;
                q4_dot += qf * xf;
                x_l1 += @abs(xf);
            }
            // Calibrate exact 2-level decoy midpoint between q4_dot and exact_dot without touching tie columns.
            const target_mid: f32 = @floatCast(q4_dot + 0.55 * (exact_dot - q4_dot));
            const w_dec: f32 = @floatCast(@as(f64, target_mid) / x_l1);
            for (0..self.k) |j| {
                const sgn: f32 = if (c.fromBf16(x_u16[r_res * self.k + j]) >= 0) 1.0 else -1.0;
                w_u16[col_decoy * self.k + j] = c.toBf16(w_dec * sgn);
            }
        }

        if (fill == .nonfinite) {
            x_u16[0 * self.k + 5] = 0x7fc1;
            self.row_nonfinite[0] = true;
            if (self.rows > 2) {
                x_u16[2 * self.k + 11] = 0x7f80;
                self.row_nonfinite[2] = true;
            }
            if (self.rows > 4) {
                x_u16[4 * self.k + 19] = 0xff80;
                self.row_nonfinite[4] = true;
            }
        }

        for (0..self.v) |col| {
            const bnd = try quantizeRow(
                std.mem.sliceAsBytes(w_u16[col * self.k ..][0..self.k]),
                self.k,
                words[col * kw ..][0..kw],
                scales[col * kg ..][0..kg],
                biases[col * kg ..][0..kg],
            );
            err_norms[col] = if (self.mode == .weakened_bound_control) 0.0 else bnd;
        }

        const tiled_bf16 = try a.alloc(u16, cuda.nvfp4.padded(self.v) * self.k);
        cuda.qmmf.packBf16(tiled_bf16, w_u16, self.v, self.k);
        const w_bf16_dev = try self.rig.input(std.mem.sliceAsBytes(tiled_bf16));
        self.bf16_w = try cuda.qmmf.pinned(cuda.modelopt.bf16Weight(w_bf16_dev, self.v, self.k), 1);

        const raw_w = try self.rig.input(std.mem.sliceAsBytes(words));
        const raw_s = try self.rig.input(std.mem.sliceAsBytes(scales));
        const raw_b = try self.rig.input(std.mem.sliceAsBytes(biases));
        const q_w = try self.rig.scratch(lay.words);
        const q_s = try self.rig.scratch(lay.scales);
        const q_b = try self.rig.scratch(lay.scales);
        self.q4 = .{ .w = q_w, .s = q_s, .b = q_b, .n = self.v, .k = self.k, .npad = lay.npad, .bits = 4 };
        const total: u64 = @as(u64, lay.npad / 64) * kg * 128 * 4;
        var pa: cuda.Args = .{};
        pa.add(raw_w);
        for ([_]usize{ 4, self.v, kw, kg }) |val| pa.add(@as(c_int, @intCast(val)));
        pa.add(q_w);
        pa.add(@as(c_longlong, @intCast(total)));
        try cuda.launch.launch(self.f.packn, .{ .grid = .{ .x = @intCast((total + 255) / 256) }, .block = .{ .x = 256 } }, self.rig.s, &pa);
        try self.f.an.packTable(self.rig.s, raw_s, self.v, self.k, lay.npad, q_s);
        try self.f.an.packTable(self.rig.s, raw_b, self.v, self.k, lay.npad, q_b);
        try self.rig.s.synchronize();

        self.x_dev = try self.rig.input(std.mem.sliceAsBytes(x_u16));
        self.err_norm_dev = try self.rig.input(std.mem.sliceAsBytes(err_norms));
        self.xs_dev = try self.rig.scratch(hs_fn.screen_chunk * kg * 4);
        self.bmax_dev = try self.rig.scratch(hs_fn.screen_chunk * self.nb * 4);
        self.ubmax_dev = try self.rig.scratch(hs_fn.screen_chunk * self.nb * 4);
        self.xnorm_dev = try self.rig.scratch(hs_fn.screen_chunk * 4);
        self.seed_blk_dev = try self.rig.scratch(hs_fn.chunk * 4);
        self.mark_dev = try self.rig.scratch(self.nb * 8);
        self.uni_dev = try self.rig.scratch(self.nb * 4);
        self.umask_dev = try self.rig.scratch(self.nb * 8);
        self.ucount_dev = try self.rig.scratch(4);
        self.best_u64_dev = try self.rig.scratch(hs_fn.chunk * 8);
        self.ref_logits_dev = try self.rig.scratch(self.rows * self.v * 2);
        self.ref_best_dev = try self.rig.scratch(self.rows * 16);
        self.out_dev = try self.rig.output(self.rows * 16);
        return true;
    }

    pub fn run(self: *HeadScreen) !void {
        const s_smem = [_]u32{ hs_fn.screen16_smem, hs_fn.screen32_smem, hs_fn.screen64_smem, hs_fn.screen128_smem };
        const r_smem = [_]u32{ hs_fn.rescore16_shared, hs_fn.rescore32_shared, hs_fn.rescore64_shared };
        var r0: usize = 0;
        while (r0 < self.rows) : (r0 += hs_fn.screen_chunk) {
            const m: usize = @min(hs_fn.screen_chunk, self.rows - r0);
            const x = self.x_dev + r0 * self.k * 2;
            const out = self.out_dev + r0 * 16;
            const tier: u2 = if (m <= 16) 0 else if (m <= 32) 1 else if (m <= 64) 2 else 3;
            try go(self.f.xs_norm, self.rig.s, .{ m, 1, 1 }, 256, 0, &.{ x, self.xs_dev, self.xnorm_dev }, &.{self.k});
            const part: GemvPart = .{ .w = self.q4.w, .scales = self.q4.s, .biases = self.q4.b, .out = 0, .n = @intCast(self.v), .npad = @intCast(self.q4.npad), .sk = 1, .tiles = @intCast(self.nb) };
            var ga: cuda.Args = .{};
            ga.add(x);
            ga.add(self.xs_dev);
            ga.add(part);
            for ([_]usize{ m, self.k, self.k }) |val| ga.add(@as(c_int, @intCast(val)));
            ga.add(self.err_norm_dev);
            ga.add(self.xnorm_dev);
            ga.add(self.bmax_dev);
            ga.add(self.ubmax_dev);
            const gblk = @min(self.nb, self.f.blocks[tier]);
            try cuda.launch.launch(self.f.screen[tier], .{ .grid = .{ .x = @intCast(gblk) }, .block = .{ .x = if (tier == 3) 256 else 128 }, .shared = s_smem[tier] }, self.rig.s, &ga);
            var sub: usize = 0;
            while (sub < m) : (sub += hs_fn.chunk) {
                const sm: usize = @min(hs_fn.chunk, m - sub);
                const stier: u2 = if (sm <= 16) 0 else if (sm <= 32) 1 else 2;
                const x_sub = x + sub * self.k * 2;
                const bmax_sub = self.bmax_dev + sub * self.nb * 4;
                const ubmax_sub = self.ubmax_dev + sub * self.nb * 4;
                const xnorm_sub = self.xnorm_dev + sub * 4;
                const best_sub = out + sub * 16;
                try go(self.f.seed_mask64, self.rig.s, .{ sm, 1, 1 }, 1024, 0, &.{ bmax_sub, self.mark_dev, self.seed_blk_dev }, &.{self.nb});
                try go(self.f.compact_mask64, self.rig.s, .{ 1, 1, 1 }, 1024, 0, &.{ self.mark_dev, self.uni_dev, self.umask_dev, self.ucount_dev, self.best_u64_dev }, &.{self.nb});
                try go(self.f.rescore[stier], self.rig.s, .{ @min(self.nb, sm), 2, 1 }, 128, r_smem[stier], &.{ x_sub, self.bf16_w.codes, self.uni_dev, self.umask_dev, self.ucount_dev, self.best_u64_dev }, &.{ sm, self.v, self.k });
                try go(self.f.cert_mask64, self.rig.s, .{ sm, 1, 1 }, 1024, 0, &.{ ubmax_sub, self.seed_blk_dev, self.best_u64_dev, xnorm_sub, self.mark_dev }, &.{self.nb});
                try go(self.f.compact_mask64, self.rig.s, .{ 1, 1, 1 }, 1024, 0, &.{ self.mark_dev, self.uni_dev, self.umask_dev, self.ucount_dev, 0 }, &.{self.nb});
                try go(self.f.rescore[stier], self.rig.s, .{ @min(self.nb, self.f.rescore_grid), 2, 1 }, 128, r_smem[stier], &.{ x_sub, self.bf16_w.codes, self.uni_dev, self.umask_dev, self.ucount_dev, self.best_u64_dev }, &.{ sm, self.v, self.k });
                try go(self.f.unpack_best, self.rig.s, .{ 1, 1, 1 }, 64, 0, &.{ self.best_u64_dev, best_sub }, &.{sm});
            }
        }
        try self.rig.s.synchronize();
    }

    pub fn count(self: *const HeadScreen) usize {
        return self.rows * 4;
    }

    pub fn reference(_: *HeadScreen, _: []f64, _: []f64) !void {}

    pub fn check(self: *HeadScreen, at: g.Gate) !?[]const u8 {
        const a = self.rig.gpu.gpa;
        const actual = try a.dupe(u8, try self.rig.outputBytes());
        defer a.free(actual);
        const ucount_bytes = try self.rig.bytes(self.ucount_dev, 4);
        const stage2_ucount = std.mem.readInt(u32, ucount_bytes[0..4], .little);
        if (at == .shapes and self.mode == .engaged_pruning and self.rows <= hs_fn.chunk and stage2_ucount >= self.nb / 2) {
            return try std.fmt.bufPrint(&self.msg, "pruning did not engage: stage2 ucount={d} of NB={d}", .{ stage2_ucount, self.nb });
        }
        if (at == .nonfinite and self.rows <= hs_fn.chunk and self.nb > 1 and stage2_ucount < self.nb - 1) {
            return try std.fmt.bufPrint(&self.msg, "nonfinite fallback did not rescore all non-seed blocks: ucount={d} vs NB-1={d}", .{ stage2_ucount, self.nb - 1 });
        }
        if (at == .shapes and self.rescue_row != null and self.rows <= hs_fn.chunk) {
            const sb = try self.rig.bytes(self.seed_blk_dev, 4);
            const seed0 = std.mem.readInt(u32, sb[0..4], .little);
            if (seed0 != self.decoy_blk) {
                return try std.fmt.bufPrint(&self.msg, "rescue fixture vacuous: seed_blk[0]={d} != decoy {d}", .{ seed0, self.decoy_blk });
            }
        }
        // Run ordinary BF16 head (qmmf BF16 lane + fn_row_best) as exact device baseline.
        try self.f.qmmf_lane.matmulOut(self.rig.s, self.x_dev, self.k, self.rows, self.bf16_w, self.ref_logits_dev, .bf16, 0);
        var ra: cuda.Args = .{};
        ra.add(self.ref_logits_dev);
        ra.add(@as(c_int, @intCast(self.v)));
        ra.add(@as(c_longlong, @intCast(self.v)));
        ra.add(self.ref_best_dev);
        try cuda.launch.launch(self.f.row_best, .{ .grid = .{ .x = @intCast(self.rows) }, .block = .{ .x = 1024 } }, self.rig.s, &ra);
        const ref_bytes = try a.dupe(u8, try self.rig.bytes(self.ref_best_dev, self.rows * 16));
        defer a.free(ref_bytes);

        var saw_nf: usize = 0;
        for (0..self.rows) |r| {
            const got = actual[r * 16 ..][0..16];
            const base = ref_bytes[r * 16 ..][0..16];
            const g0: f32 = @bitCast(std.mem.readInt(u32, got[0..4], .little));
            const g1: f32 = @bitCast(std.mem.readInt(u32, got[4..8], .little));
            const gcol: i32 = @bitCast(std.mem.readInt(u32, got[8..12], .little));
            const g3 = std.mem.readInt(u32, got[12..16], .little);
            const b0: f32 = @bitCast(std.mem.readInt(u32, base[0..4], .little));
            const blse: f32 = @bitCast(std.mem.readInt(u32, base[4..8], .little));
            const bcol: i32 = @bitCast(std.mem.readInt(u32, base[8..12], .little));
            if (g3 != 0) return "fn_head_unpack_best did not zero slot 3";
            if (!std.math.isFinite(blse) or self.row_nonfinite[r]) {
                saw_nf += 1;
                if (!std.math.isNan(g0) or !std.math.isNan(g1) or gcol != -1) {
                    return try std.fmt.bufPrint(&self.msg, "nonfinite row {d} unpacked ({e:.3}, {e:.3}, {d}) instead of (NaN, NaN, -1)", .{ r, g0, g1, gcol });
                }
                continue;
            }
            if (std.mem.readInt(u32, got[0..4], .little) != std.mem.readInt(u32, got[4..8], .little)) {
                return try std.fmt.bufPrint(&self.msg, "row {d} unpack slots 0 and 1 differ", .{r});
            }
            const norm_b0: f32 = if (b0 == 0.0) 0.0 else b0;
            if (@as(u32, @bitCast(g0)) != @as(u32, @bitCast(norm_b0)) or gcol != bcol) {
                return try std.fmt.bufPrint(&self.msg, "row {d} mismatch: screen=({e:.5}, col {d}) vs BF16 head=({e:.5}, col {d})", .{ r, g0, gcol, norm_b0, bcol });
            }
        }
        if (at == .nonfinite and (saw_nf == 0 or saw_nf == self.rows)) {
            return try std.fmt.bufPrint(&self.msg, "nonfinite rows={d}/{d}: vacuous", .{ saw_nf, self.rows });
        }
        return null;
    }
};

pub const Set = struct {
    a: std.mem.Allocator,
    fns: Fns,
    xs_norm: xsnorm_k.XsNorm,
    cases: [4]HeadScreen,

    pub fn init(gpu: check_.Gpu, s: cuda.Stream, a: std.mem.Allocator, mtp: cuda.Module, kernels: *std.ArrayList(g.Kernel)) !*Set {
        const self = try a.create(Set);
        errdefer a.destroy(self);
        self.a = a;
        self.fns = try Fns.load(gpu, mtp);
        errdefer self.fns.unload();
        self.xs_norm = .{ .rig = .{ .gpu = gpu, .s = s }, .f = self.fns.xs_norm };
        errdefer self.xs_norm.deinit();
        try kernels.append(a, self.xs_norm.kernel());
        const modes = [_]Mode{ .parity_seams, .engaged_pruning, .ties_and_rescue, .weakened_bound_control };
        var made: usize = 0;
        errdefer for (self.cases[0..made]) |*item| item.deinit();
        for (&self.cases, modes) |*item, mode| {
            item.* = .init(gpu, s, &self.fns, mode);
            made += 1;
            try kernels.append(a, item.kernel());
        }
        return self;
    }

    pub fn deinit(self: *Set) void {
        for (&self.cases) |*item| item.deinit();
        self.xs_norm.deinit();
        self.fns.unload();
        self.a.destroy(self);
    }
};
