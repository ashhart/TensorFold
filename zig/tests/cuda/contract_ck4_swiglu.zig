//! tf_ck4_up_swiglu_nvfp4_prompt: NVFP4 rows of SwiGLU over tf_ck4_down_f32_prompt's sums on the same weights.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const ref = @import("ck_mxf8_ref.zig");
const Rig = @import("contract_rig.zig").Rig;
const c = core.contract.spec;
const g = core.contract.gates;
const fp8 = core.quant.fp8;
const Ck = cuda.ck.Ck;
const mx = cuda.w4a8.ck_mxf8;

const experts = 4;
const slots = 4;
const tile = 128;
const act: f32 = 0.375; // down's input scale: the epilogue quantizes under 1 / act

fn noSums(_: c.Shape) usize {
    return 0;
}

const served = [_]c.Shape{ .{ .rows = 129, .n = 1344, .k = 1024 }, .{ .rows = 300, .n = 1344, .k = 1024 }, .{ .rows = 1, .n = 64, .k = 64 }, .{ .rows = 64, .n = 2688, .k = 4096 } };
const rule = "a 16-block with a NaN takes a NaN scale; with an infinity, scale 448 and code 6 at it; others within half an E2M1 step";

/// Half the gap from an E2M1 magnitude to its neighbours, wider side (6 also takes what saturates).
fn halfGap(m: f64) f64 {
    return if (m < 2) 0.25 else if (m < 4) 0.5 else 1.0;
}

/// The e4m3 block scale the epilogue rounds g * amax / 6 to, as block_scale computes it in fp32.
fn scaleCode(amax: f32, gs: f32) u8 {
    return ref.e4m3Byte(gs * (amax * (1.0 / 6.0)));
}

pub const Swiglu = struct {
    rig: Rig,
    ck: *const Ck,
    k: *const mx.Kernels,
    swap: bool = false, // the control: gate and up alphas exchanged in the launch
    arena: std.heap.ArenaAllocator,
    shape: c.Shape = undefined,
    alpha: [2 * experts]f32 = undefined,
    picks: []i32 = &.{},
    limit: f32 = 0,
    xd: u64 = 0,
    layer: cuda.ck.Layer = undefined,
    plan: cuda.grouped.Plan = undefined,
    halves: [2]u64 = .{ 0, 0 },
    out: u64 = 0,
    msg: [200]u8 = undefined,

    pub fn deinit(self: *Swiglu) void {
        self.rig.deinit();
        self.arena.deinit();
    }

    pub fn kernel(self: *Swiglu) g.Kernel {
        return .{ .spec = .{
            .name = if (self.swap) "cuda ck_experts CONTROL NVFP4 SwiGLU up with gate and up alphas exchanged" else "cuda ck_experts tf_ck4_up_swiglu_nvfp4_prompt (NVFP4 rows out)",
            .accum = .none,
            .depth = noSums,
            .out = .raw,
            .nan = .{ .stated = rule },
            .tiles = .{ .{ .size = tile / slots }, .{ .size = 128, .step = 64, .min = 64 }, .{ .size = 256, .step = 64, .min = 64 } },
            .served = &served,
        }, .ctx = self, .vt = &vt, .control = if (self.swap) .shapes else null };
    }

    const vt = g.hooks(Swiglu);

    fn pairs(self: *const Swiglu) usize {
        return self.shape.rows * slots;
    }

    fn capacity(self: *const Swiglu) usize {
        return cuda.grouped.maxItems(self.pairs(), experts, tile);
    }

    pub fn prepare(self: *Swiglu, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n == 0 or shape.n % 64 != 0 or shape.k == 0 or shape.k % 64 != 0) return false;
        self.rig.reset();
        _ = self.arena.reset(.retain_capacity);
        self.shape = shape;
        const a = self.arena.allocator();
        const n2 = 2 * shape.n;
        const k = shape.k;
        var prng = std.Random.DefaultPrng.init(seed);
        const r = prng.random();
        const x = try a.alloc(u8, cuda.ck.rowsBytes(shape.rows, k));
        r.bytes(x[0 .. shape.rows * k / 2]);
        for (x[shape.rows * k / 2 ..]) |*v| v.* = 0x20 + r.uintLessThan(u8, 0x28);
        const w = try a.alloc(u8, experts * n2 * k / 2);
        const ws = try a.alloc(u8, experts * n2 * k / 16);
        r.bytes(w);
        for (ws) |*v| v.* = 0x20 + r.uintLessThan(u8, 0x28);
        for (&self.alpha) |*v| v.* = 0.005 + r.float(f32) * 0.03;
        self.limit = if (fill == .random) 7 else 0;
        if (fill == .nonfinite) {
            self.alpha[2] = std.math.nan(f32); // expert 1's gate
            self.alpha[5] = std.math.inf(f32); // expert 2's up
            ws[0] = 0x7f;
        }
        self.picks = try a.alloc(i32, self.pairs());
        for (self.picks, 0..) |*p, i| p.* = @intCast(if (i < experts) i else r.uintLessThan(usize, experts));
        self.xd = try self.rig.input(x);
        const packed_bytes = Ck.packedBytes(experts, n2, k);
        const zeros = try a.alloc(u8, packed_bytes[0] + packed_bytes[1]);
        @memset(zeros, 0);
        const words = try self.rig.input(zeros[0..packed_bytes[0]]);
        const tiles = try self.rig.input(zeros[packed_bytes[0]..]);
        const src = [2]u64{ try self.rig.scratch(w.len), try self.rig.scratch(ws.len) };
        for (src, [2][]const u8{ w, ws }) |p, h| try (cuda.DeviceBuffer{ .d = self.rig.gpu.d, .ptr = p, .len = h.len, .borrowed = true }).upload(0, h);
        try self.ck.pack(self.rig.s, src[0], src[1], experts, n2, k, 0, k, words, tiles);
        try self.rig.s.synchronize();
        var run_alpha = self.alpha;
        if (self.swap) for (0..experts) |e| std.mem.swap(f32, &run_alpha[2 * e], &run_alpha[2 * e + 1]);
        const ad = try self.rig.input(std.mem.sliceAsBytes(&run_alpha));
        self.layer = .{ .up = words, .up_s = tiles, .down = words, .down_s = tiles, .up_alpha = ad, .down_alpha = ad, .up_act = 1, .down_act = act, .experts = experts, .width = shape.n, .dims = k };
        var gate: [experts]f32 = undefined;
        var up: [experts]f32 = undefined;
        for (0..experts) |e| {
            gate[e] = self.alpha[2 * e];
            up[e] = self.alpha[2 * e + 1];
        }
        self.halves = .{ try self.rig.input(std.mem.sliceAsBytes(&gate)), try self.rig.input(std.mem.sliceAsBytes(&up)) };
        const p = try ref.plan(a, self.picks, experts, tile);
        const items = try a.alloc(i32, 3 * self.capacity());
        @memset(items, 0);
        @memcpy(items[0..p.items.len], p.items);
        self.plan = .{ .items = try self.rig.input(std.mem.sliceAsBytes(items)), .counts = try self.rig.input(std.mem.sliceAsBytes(&p.counts)), .members = try self.rig.input(std.mem.sliceAsBytes(p.members)), .rank = 0, .hist = 0 };
        self.out = try self.rig.output(cuda.ck.rowsBytes(self.pairs(), shape.n));
        return true;
    }

    pub fn run(self: *Swiglu) !void {
        try self.k.promptUpSwiglu(self.rig.s, self.layer, self.xd, self.shape.rows, slots, self.plan, self.pairs(), self.out, self.capacity(), self.limit);
        try self.rig.s.synchronize();
    }

    pub fn count(self: *Swiglu) usize {
        return cuda.ck.rowsBytes(self.pairs(), self.shape.n);
    }

    pub fn reference(_: *Swiglu, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }

    /// The gate and up sums: tf_ck4_down_f32_prompt over the 2n interleaved rows, once at each half's alphas.
    fn sums(self: *Swiglu) ![2][]f32 {
        const n2 = 2 * self.shape.n;
        const k = self.shape.k;
        var got: [2][]f32 = undefined;
        for (self.halves, &got) |alpha, *host| {
            var tmp = try cuda.DeviceBuffer.alloc(self.rig.gpu.d, self.pairs() * n2 * 4);
            defer tmp.free();
            var b: cuda.Args = .{};
            b.add(self.xd);
            b.add(self.xd + self.shape.rows * k / 2);
            b.add(@as(i32, slots));
            for ([_]u64{ self.layer.up, self.layer.up_s, alpha }) |v| b.add(v);
            b.add(@as(i32, @intCast(k)));
            b.add(@as(i32, @intCast(n2)));
            for ([_]u64{ self.plan.items, self.plan.counts, self.plan.members, tmp.ptr }) |v| b.add(v);
            const grid = self.capacity() * (n2 / 128);
            try cuda.launch.launch(self.ck.prompt_fns[1], .{ .grid = .{ .x = @intCast(grid) }, .block = .{ .x = 256 } }, self.rig.s, &b);
            try self.rig.s.synchronize();
            host.* = try self.arena.allocator().alloc(f32, self.pairs() * n2);
            try tmp.download(0, std.mem.sliceAsBytes(host.*));
        }
        return got;
    }

    /// The stated rule on every 16-block of every pair row.
    pub fn check(self: *Swiglu, at: g.Gate) !?[]const u8 {
        const n = self.shape.n;
        const gs = cuda.ck.inverse(act);
        const got = try self.arena.allocator().dupe(u8, try self.rig.outputBytes());
        const s = try self.sums();
        var poisoned: usize = 0;
        for (0..self.pairs()) |p| for (0..n / 16) |b| {
            var f: [16]f32 = undefined;
            var amax: f32 = 0;
            var nan = false;
            for (&f, 0..) |*v, i| {
                const j = b * 16 + i;
                v.* = ref.bf(ref.swiglu(s[0][p * 2 * n + (j / 64) * 128 + j % 64], s[1][p * 2 * n + (j / 64) * 128 + 64 + j % 64], self.limit));
                nan = nan or std.math.isNan(v.*);
                amax = ref.maxNan(amax, @abs(v.*));
            }
            const sf = got[self.pairs() * n / 2 + p * (n / 16) + b];
            if (nan) {
                poisoned += 1;
                if (!ref.isNanCode(sf)) return try std.fmt.bufPrint(&self.msg, "pair {d} block {d}: a NaN SwiGLU value but scale {x:0>2}", .{ p, b, sf });
                continue;
            }
            if (std.math.isInf(amax)) {
                poisoned += 1;
                if (sf != 0x7e) return try std.fmt.bufPrint(&self.msg, "pair {d} block {d}: an infinite SwiGLU value but scale {x:0>2}", .{ p, b, sf });
            } else {
                const lo = scaleCode(amax * (1 - 0x1p-6), gs);
                const hi = scaleCode(amax * (1 + 0x1p-6), gs);
                if (sf < lo or sf > hi) return try std.fmt.bufPrint(&self.msg, "pair {d} block {d}: scale {x:0>2}, the block maximum allows {x:0>2} to {x:0>2}", .{ p, b, sf, lo, hi });
            }
            const step = fp8.e4m3(sf) / gs;
            for (f, 0..) |v, i| {
                const j = b * 16 + i;
                const byte = got[p * (n / 2) + j / 2];
                const nib: u8 = if (j % 2 == 0) byte & 15 else byte >> 4;
                if (std.math.isInf(v)) {
                    if (nib != (if (v > 0) @as(u8, 7) else 15)) return "an infinite SwiGLU value is not the saturated code";
                    continue;
                }
                const m = core.quant.nvfp4.e2m1(nib & 7);
                const d = core.quant.nvfp4.e2m1(nib) * step;
                const allow = halfGap(m) * step + @abs(v) * 0x1p-6 + if (step == 0) @as(f64, 0x1p-8) / gs else 0;
                if (!(@abs(d - v) <= allow)) return try std.fmt.bufPrint(&self.msg, "pair {d} column {d}: {e:.6} where SwiGLU of the fp32 sums gives {e:.6}", .{ p, j, d, v });
            }
        };
        if (at == .nonfinite and (poisoned == 0 or poisoned == self.pairs() * (n / 16))) return "the planted values poison no block or every block: no proof";
        return null;
    }
};

/// The registration and its control.
pub const Group = struct {
    cases: [2]Swiglu,

    pub fn create(a: std.mem.Allocator, gpu: @import("check.zig").Gpu, s: cuda.Stream, ck: *const Ck, k: *const mx.Kernels, kernels: *std.ArrayList(g.Kernel)) !*Group {
        const self = try a.create(Group);
        for (&self.cases, [_]bool{ false, true }) |*x, swap| x.* = .{ .rig = .{ .gpu = gpu, .s = s }, .ck = ck, .k = k, .swap = swap, .arena = .init(a) };
        for (&self.cases) |*x| try kernels.append(a, x.kernel());
        return self;
    }

    pub fn destroy(self: *Group, a: std.mem.Allocator) void {
        for (&self.cases) |*x| x.deinit();
        a.destroy(self);
    }
};
