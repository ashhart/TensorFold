//! The MXFP8 x MXFP4 grouped prompt kernels: down and fused down against float64, SwiGLU up against down's own sums.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const ref = @import("ck_mxf8_ref.zig");
const dense = @import("contract_ck_mxf8_dense.zig");
const Rig = @import("contract_rig.zig").Rig;
const contract = core.contract;
const c = contract.spec;
const g = contract.gates;
const mx = cuda.w4a8.ck_mxf8;

/// Down to fp32 over every column, down to bf16 from column 64 on, the fused down and combine, SwiGLU up.
pub const Kind = enum { down, window, fused, up };
/// A planted control: expert 0's alpha doubled, sums in bf16, or the routing weights dropped.
pub const Fault = enum { none, alpha, narrow, weight };

const experts = 4;
const slots = 4; // pairs a token row
const tile = 128; // pairs a plan item: the kernels' 128-row tile
const cg_cols = 256;

fn depth(s: c.Shape) usize {
    return s.k / 32 + 32;
}

fn fusedDepth(s: c.Shape) usize {
    return depth(s) + slots;
}

fn noSums(_: c.Shape) usize {
    return 0;
}

const down_served = [_]c.Shape{ .{ .rows = 129, .n = 1024, .k = 1344 }, .{ .rows = 1, .n = 64, .k = 64 }, .{ .rows = 300, .n = 1024, .k = 1344 }, .{ .rows = 64, .n = 4096, .k = 2688 } };
const fused_served = [_]c.Shape{ .{ .rows = 129, .n = 1024, .k = 1344 }, .{ .rows = 33, .n = 320, .k = 640 }, .{ .rows = 1, .n = 64, .k = 64 } };
const up_served = [_]c.Shape{ .{ .rows = 129, .n = 1344, .k = 1024 }, .{ .rows = 300, .n = 1344, .k = 1024 }, .{ .rows = 17, .n = 64, .k = 64 }, .{ .rows = 64, .n = 2688, .k = 4096 } };
const up_rule = "a 32-block with a nonfinite SwiGLU value takes scale 255 and NaN codes; others within half an E4M3 step and a bf16 silu step";

pub fn spec(kind: Kind, fault: Fault) c.Spec {
    const tiles = [3]c.Tile{ .{ .size = tile / slots }, .{ .size = 128, .step = 64, .min = 64 }, .{ .size = 256, .step = 64, .min = 64 } };
    var s: c.Spec = switch (kind) {
        .down => .{ .name = "cuda ck_experts tf_ck_mxf8_down_prompt (fp32, every column)", .accum = .f32, .depth = depth, .ops = 1, .out = .f32, .tiles = tiles, .served = &down_served },
        .window => .{ .name = "cuda ck_experts tf_ck_mxf8_down_prompt (bf16, columns from 64)", .accum = .f32, .depth = depth, .ops = 1, .out = .bf16, .tiles = tiles, .served = &down_served },
        .fused => .{ .name = "cuda ck_experts tf_ck_mxf8_down_fused_prompt (fp32, ascending-expert combine)", .accum = .f32, .depth = fusedDepth, .ops = 2, .out = .f32, .tiles = tiles, .served = &fused_served },
        .up => .{ .name = "cuda ck_experts tf_ck_mxf8_up_swiglu_prompt (MXFP8 rows out)", .accum = .none, .depth = noSums, .out = .raw, .nan = .{ .stated = up_rule }, .tiles = tiles, .served = &up_served },
    };
    s.name = switch (fault) {
        .none => s.name,
        .alpha => "cuda ck_experts CONTROL MXFP8 down with expert 0 at twice its alpha",
        .narrow => "cuda ck_experts CONTROL MXFP8 down summing in bf16",
        .weight => if (kind == .up) "cuda ck_experts CONTROL MXFP8 SwiGLU up without its routing weights" else "cuda ck_experts CONTROL MXFP8 fused down without its routing weights",
    };
    return s;
}

pub const Experts = struct {
    rig: Rig,
    k: *const mx.Kernels,
    kind: Kind,
    fault: Fault = .none,
    arena: std.heap.ArenaAllocator,
    shape: c.Shape = undefined,
    x: []u8 = &.{}, // MXFP8 rows: a token's for up, a pair's otherwise
    nib: []u8 = &.{}, // e2m1 nibbles [experts][wrows][k]; up's rows alternate 64 gate, 64 up
    sf: []u8 = &.{}, // UE8M0 [experts][wrows][k/32]
    alpha: [2 * experts]f32 = undefined, // down: one an expert; up: (gate, up) an expert
    weights: []f32 = &.{},
    picks: []i32 = &.{},
    limit: f32 = 0,
    xd: u64 = 0,
    layer: cuda.ck.Layer = undefined,
    plan: cuda.grouped.Plan = undefined,
    picks_d: u64 = 0,
    weights_d: u64 = 0,
    out: u64 = 0,
    dout: u64 = 0,
    done: u64 = 0,
    halves: [2]u64 = .{ 0, 0 }, // up: the gate alphas and the up alphas, each [experts]
    msg: [200]u8 = undefined,

    pub fn deinit(self: *Experts) void {
        self.rig.deinit();
        self.arena.deinit();
    }

    pub fn kernel(self: *Experts) g.Kernel {
        return .{ .spec = spec(self.kind, self.fault), .ctx = self, .vt = &vt, .control = switch (self.fault) {
            .none => null,
            .narrow => .sums,
            else => .shapes,
        } };
    }

    const vt = g.hooks(Experts);

    fn pairs(self: *const Experts) usize {
        return self.shape.rows * slots;
    }

    fn xRows(self: *const Experts) usize {
        return if (self.kind == .up) self.shape.rows else self.pairs();
    }

    fn wRows(self: *const Experts) usize {
        return if (self.kind == .up) 2 * self.shape.n else self.shape.n;
    }

    fn col0(self: *const Experts) usize {
        return if (self.kind == .window and self.shape.n >= 128) 64 else 0;
    }

    fn cols(self: *const Experts) usize {
        return self.shape.n - self.col0();
    }

    fn capacity(self: *const Experts) usize {
        return cuda.grouped.maxItems(self.pairs(), experts, tile);
    }

    pub fn prepare(self: *Experts, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n == 0 or shape.n % 64 != 0 or shape.k == 0 or shape.k % 64 != 0) return false;
        self.rig.reset();
        _ = self.arena.reset(.retain_capacity);
        self.shape = shape;
        const a = self.arena.allocator();
        const k = shape.k;
        var prng = std.Random.DefaultPrng.init(seed);
        const r = prng.random();
        const bf = try a.alloc(u16, self.xRows() * k);
        for (bf, 0..) |*h, i| h.* = c.toBf16(if (fill == .stress) @floatFromInt(8 + i % 8) else r.float(f32) * 2 - 1);
        self.x = try a.alloc(u8, mx.rowsBytes(self.xRows(), k));
        ref.quantRows(bf, k, self.xRows(), k, self.x);
        self.nib = try a.alloc(u8, experts * self.wRows() * k);
        self.sf = try a.alloc(u8, experts * self.wRows() * (k / 32));
        for (self.nib) |*v| v.* = r.uintLessThan(u8, 16);
        for (self.sf) |*v| v.* = 124 + r.uintLessThan(u8, 6);
        for (&self.alpha) |*v| v.* = 0.25 + r.float(f32);
        self.picks = try a.alloc(i32, self.pairs());
        for (self.picks, 0..) |*p, i| p.* = @intCast(if (i < experts) i else r.uintLessThan(usize, experts));
        self.weights = try a.alloc(f32, self.pairs());
        for (self.weights) |*w| w.* = 0.25 + r.float(f32) * 0.5;
        self.limit = if (fill == .random) 7 else 0;
        if (fill == .stress) self.stress();
        if (fill == .nonfinite) {
            self.x[0] = 0x7f;
            self.alpha[1] = std.math.nan(f32);
            self.alpha[if (self.kind == .up) 5 else 2] = std.math.inf(f32);
            if (self.kind != .up) self.alpha[3] = -std.math.inf(f32);
        }
        return self.upload();
    }

    /// Gate 4: e4m3 integers 128 to 240, e2m1 4 and 6 negated in each row's second half, scales, alphas, weights 1.
    fn stress(self: *Experts) void {
        const k = self.shape.k;
        const n = self.xRows();
        for (0..n) |row| for (0..k / 2) |i| {
            self.x[row * k + k / 2 + i] = if (i < 8) self.x[row * k + i] - 1 else self.x[row * k + i];
        };
        @memset(self.x[n * k ..], 127);
        for (0..experts * self.wRows()) |row| for (0..k / 2) |i| {
            const v: u8 = 6 + @as(u8, @intCast((row + i) % 2));
            self.nib[row * k + i] = v;
            self.nib[row * k + k / 2 + i] = v | 8;
        };
        @memset(self.sf, 127);
        @memset(&self.alpha, 1);
        @memset(self.weights, 1);
    }

    fn upload(self: *Experts) !bool {
        const a = self.arena.allocator();
        const k = self.shape.k;
        self.xd = try self.rig.input(self.x);
        const words = try a.alloc(u32, experts * self.wRows() * k / 8);
        const scales = try a.alloc(u8, self.sf.len);
        ref.packMxf4(self.nib, self.sf, experts, self.wRows(), k, words, scales);
        const w = try self.rig.input(std.mem.sliceAsBytes(words));
        const ws = try self.rig.input(scales);
        var run_alpha = self.alpha;
        if (self.fault == .alpha) run_alpha[0] *= 2;
        const ad = try self.rig.input(std.mem.sliceAsBytes(&run_alpha));
        self.layer = .{ .up = w, .up_s = ws, .down = w, .down_s = ws, .up_alpha = ad, .down_alpha = ad, .up_act = 1, .down_act = 1, .experts = experts, .width = if (self.kind == .up) self.shape.n else k, .dims = if (self.kind == .up) k else self.shape.n };
        const p = try ref.plan(a, self.picks, experts, tile);
        const items = try a.alloc(i32, 3 * self.capacity());
        @memset(items, 0);
        @memcpy(items[0..p.items.len], p.items);
        self.plan = .{ .items = try self.rig.input(std.mem.sliceAsBytes(items)), .counts = try self.rig.input(std.mem.sliceAsBytes(&p.counts)), .members = try self.rig.input(std.mem.sliceAsBytes(p.members)), .rank = 0, .hist = 0 };
        self.picks_d = try self.rig.input(std.mem.sliceAsBytes(self.picks));
        const run_weights = try a.dupe(f32, self.weights);
        if (self.fault == .weight) @memset(run_weights, 1);
        self.weights_d = try self.rig.input(std.mem.sliceAsBytes(run_weights));
        if (self.kind == .up) {
            var gate: [experts]f32 = undefined;
            var up: [experts]f32 = undefined;
            for (0..experts) |e| {
                gate[e] = self.alpha[2 * e];
                up[e] = self.alpha[2 * e + 1];
            }
            self.halves = .{ try self.rig.input(std.mem.sliceAsBytes(&gate)), try self.rig.input(std.mem.sliceAsBytes(&up)) };
        }
        if (self.kind == .fused) {
            self.dout = try self.rig.scratch(mx.colGroupDoutBytes(self.pairs(), self.shape.n, cg_cols));
            self.done = try self.rig.scratch(mx.colGroupCount(self.shape.n, cg_cols) * 4);
        }
        self.out = try self.rig.output(self.outBytes());
        return true;
    }

    fn outBytes(self: *const Experts) usize {
        return switch (self.kind) {
            .down => self.pairs() * self.shape.n * 4,
            .window => self.pairs() * self.cols() * 2,
            .fused => self.shape.rows * self.shape.n * 4,
            .up => mx.rowsBytes(self.pairs(), self.shape.n),
        };
    }

    pub fn run(self: *Experts) !void {
        const s = self.rig.s;
        const cap = self.capacity();
        switch (self.kind) {
            .down => try self.k.promptDown(s, self.layer, self.xd, self.pairs(), self.plan, 0, self.shape.n, self.shape.n, true, self.out, cap),
            .window => try self.k.promptDown(s, self.layer, self.xd, self.pairs(), self.plan, self.col0(), self.cols(), self.cols(), false, self.out, cap),
            .fused => try self.k.promptDownFused(s, self.layer, self.xd, self.pairs(), cg_cols, self.shape.rows, slots, self.picks_d, self.weights_d, self.plan, self.dout, self.done, true, self.out, cap),
            .up => try self.k.promptUp(s, self.layer, self.xd, self.shape.rows, slots, self.weights_d, self.plan, self.pairs(), self.out, cap, self.limit),
        }
        try s.synchronize();
        if (self.fault == .narrow) try self.narrow();
    }

    /// The control's outputs: every sum replayed in bf16, then stored as the kernel stores.
    fn narrow(self: *Experts) !void {
        const a = self.arena.allocator();
        const vals = try a.alloc(f64, self.count());
        try self.simulate(.bf16, .sequential, vals);
        const out = spec(self.kind, .none).out;
        const bytes = try a.alloc(u8, vals.len * c.size(out));
        for (vals, 0..) |v, i| switch (out) {
            .f32 => std.mem.writeInt(u32, bytes[i * 4 ..][0..4], @bitCast(@as(f32, @floatCast(v))), .little),
            else => std.mem.writeInt(u16, bytes[i * 2 ..][0..2], c.toBf16(@floatCast(v)), .little),
        };
        try dense.put(&self.rig, self.out, bytes);
    }

    pub fn count(self: *Experts) usize {
        return switch (self.kind) {
            .down => self.pairs() * self.shape.n,
            .window => self.pairs() * self.cols(),
            .fused => self.shape.rows * self.shape.n,
            .up => self.outBytes(),
        };
    }

    /// Pair p's products with weight row `row` of its expert, in input order.
    fn terms(self: *const Experts, p: usize, row: usize, t: []f64) void {
        const k = self.shape.k;
        const xr = if (self.kind == .up) p / slots else p;
        const wr = @as(usize, @intCast(self.picks[p])) * self.wRows() + row;
        const xs = self.x[self.xRows() * k ..];
        for (t, 0..) |*o, i| {
            const w = core.quant.nvfp4.e2m1(self.nib[wr * k + i]) * std.math.ldexp(@as(f64, 1), @as(i32, self.sf[wr * (k / 32) + i / 32]) - 127);
            o.* = ref.value(self.x[xr * k + i], xs[xr * (k / 32) + i / 32]) * w;
        }
    }

    /// Output i's pairs (one, or a token's `slots` for fused) and the weight row it reads.
    fn sumsOf(self: *Experts, acc: ?c.Accum, order: g.Order, want: []f64, mag: []f64) !void {
        const t = try self.arena.allocator().alloc(f64, self.shape.k);
        const width = if (self.kind == .window) self.cols() else self.shape.n;
        for (want, 0..) |*w, i| {
            const first = if (self.kind == .fused) (i / width) * slots else i / width;
            const many: usize = if (self.kind == .fused) slots else 1;
            w.* = 0;
            if (mag.len > 0) mag[i] = 0;
            for (first..first + many) |p| {
                self.terms(p, self.col0() + i % width, t);
                const e: usize = @intCast(self.picks[p]);
                const scale = self.alpha[e] * (if (self.kind == .fused) self.weights[p] else 1);
                var sum: f64 = 0;
                var abs: f64 = 0;
                if (acc) |acc_| {
                    sum = contract.rows.sumIn(acc_, order, t);
                } else for (t) |v| {
                    sum += v;
                    abs += @abs(v);
                }
                w.* += sum * scale;
                if (mag.len > 0) mag[i] += abs * @abs(scale);
            }
        }
    }

    pub fn reference(self: *Experts, want: []f64, mag: []f64) !void {
        if (self.kind == .up) {
            @memset(want, 0);
            @memset(mag, 0);
            return;
        }
        return self.sumsOf(null, .sequential, want, mag);
    }

    pub fn simulate(self: *Experts, acc: c.Accum, order: g.Order, out: []f64) !void {
        return self.sumsOf(acc, order, out, &.{});
    }

    /// up's fp32 gate and up sums: tf_ck_mxf8_down_prompt over the 2n interleaved rows, once at each half's alpha.
    fn upSums(self: *Experts) ![2][]f32 {
        const n2 = 2 * self.shape.n;
        const a = self.arena.allocator();
        var got: [2][]f32 = undefined;
        for (self.halves, &got) |alpha, *host| {
            var tmp = try cuda.DeviceBuffer.alloc(self.rig.gpu.d, self.pairs() * n2 * 4);
            defer tmp.free();
            var b: cuda.Args = .{};
            b.add(self.xd);
            b.add(self.xd + self.shape.rows * self.shape.k);
            b.add(@as(i32, slots));
            for ([_]u64{ self.layer.up, self.layer.up_s, alpha }) |v| b.add(v);
            for ([_]usize{ self.shape.k, n2, 0, n2, n2 }) |v| b.add(@as(i32, @intCast(v)));
            b.add(@as(i32, 1));
            for ([_]u64{ self.plan.items, self.plan.counts, self.plan.members, tmp.ptr }) |v| b.add(v);
            const grid = self.capacity() * ((n2 / 64 + 1) / 2);
            try cuda.launch.launch(self.k.down.?, .{ .grid = .{ .x = @intCast(grid) }, .block = .{ .x = 256 } }, self.rig.s, &b);
            try self.rig.s.synchronize();
            host.* = try a.alloc(f32, self.pairs() * n2);
            try tmp.download(0, std.mem.sliceAsBytes(host.*));
        }
        return got;
    }

    /// up's rule on each 32-block of each pair row, from the fp32 sums down gives for the same rows and weights.
    pub fn check(self: *Experts, at: g.Gate) !?[]const u8 {
        const n = self.shape.n;
        const got = try self.arena.allocator().dupe(u8, try self.rig.outputBytes());
        const sums = try self.upSums();
        var poisoned: usize = 0;
        for (0..self.pairs()) |p| for (0..n / 32) |b| {
            var y: [32]f32 = undefined;
            var amax: f32 = 0;
            for (&y, 0..) |*v, i| {
                const j = b * 32 + i;
                const gate = sums[0][p * 2 * n + (j / 64) * 128 + j % 64];
                const up = sums[1][p * 2 * n + (j / 64) * 128 + 64 + j % 64];
                v.* = ref.swiglu(gate, up, self.limit) * self.weights[p];
                amax = ref.maxNan(amax, @abs(v.*));
            }
            const sf = got[self.pairs() * n + p * (n / 32) + b];
            const codes = got[p * n + b * 32 ..][0..32];
            if (!std.math.isFinite(amax)) {
                poisoned += 1;
                if (sf != 255) return try std.fmt.bufPrint(&self.msg, "pair {d} block {d}: a nonfinite SwiGLU value but scale byte {d}", .{ p, b, sf });
                for (codes) |code| if (!ref.isNanCode(code)) return "a nonfinite block holds a finite code";
                continue;
            }
            const range = ref.scaleRange(amax);
            if (sf < range[0] or sf > range[1]) return try std.fmt.bufPrint(&self.msg, "pair {d} block {d}: scale byte {d}, the block maximum allows {d} to {d}", .{ p, b, sf, range[0], range[1] });
            for (y, codes, 0..) |v, code, i| {
                const d = ref.value(code, sf);
                if (!(@abs(d - v) <= ref.mxf8Allow(v, sf))) return try std.fmt.bufPrint(&self.msg, "pair {d} column {d}: {e:.6} where SwiGLU of down's sums gives {e:.6}", .{ p, b * 32 + i, d, v });
            }
        };
        if (at == .nonfinite and (poisoned == 0 or poisoned == self.pairs() * (n / 32))) return "the planted values poison no block or every block: no proof";
        return null;
    }
};

/// Each kind and its controls over one resolved set of kernels.
pub const Group = struct {
    cases: [8]Experts,

    pub fn create(a: std.mem.Allocator, gpu: @import("check.zig").Gpu, s: cuda.Stream, k: *const mx.Kernels, kernels: *std.ArrayList(g.Kernel)) !*Group {
        const self = try a.create(Group);
        const forms = [8]struct { Kind, Fault }{ .{ .down, .none }, .{ .window, .none }, .{ .fused, .none }, .{ .up, .none }, .{ .down, .alpha }, .{ .down, .narrow }, .{ .fused, .weight }, .{ .up, .weight } };
        for (&self.cases, forms) |*x, f| x.* = .{ .rig = .{ .gpu = gpu, .s = s }, .k = k, .kind = f[0], .fault = f[1], .arena = .init(a) };
        for (&self.cases) |*x| try kernels.append(a, x.kernel());
        return self;
    }

    pub fn destroy(self: *Group, a: std.mem.Allocator) void {
        for (&self.cases) |*x| x.deinit();
        a.destroy(self);
    }
};
