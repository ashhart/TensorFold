//! Clef-2's fast-tier MX expert GEMMs on SM121: 256-row tiles, BF16 rows out or (gated) SwiGLU written as MXFP8.
const std = @import("std");
const cuda = @import("cuda");
const gpu_check = @import("check.zig");
const contract = @import("core").contract;
const c = contract.spec;
const g = contract.gates;
const common = @import("contract_clef_common.zig");
const mx = @import("contract_clef_mx8.zig");

/// Each m16n8k32 MMA adds 32 products in the hardware's order (up to 31 roundings), then one rounding per K/32 step.
fn depth(s: c.Shape) usize {
    return s.k / 32 + 31;
}

/// Shape<256, W4>::SMEM: three stages of 256 A and 128 B rows (80 bytes a row, 48 for MXFP4) and two scale slots.
fn smem(w4: bool) u32 {
    return 3 * (256 * 80 + 128 * @as(u32, if (w4) 48 else 80)) + 2 * (256 + 128) * 4;
}

fn silu(x: f64) f64 {
    return x / (1 + @exp(-x));
}

const experts = [3]usize{ 3, 0, 9 };

pub const Case = struct {
    pub const Which = enum { gemm, gemm_gated, gemm_w4, gemm_gated_w4 };
    rig: common.Rig,
    arena: std.heap.ArenaAllocator,
    which: Which,
    control: bool,
    f: cuda.Function,
    rows: usize = 0,
    n: usize = 0,
    k: usize = 0,
    sources: usize = 0,
    tiles: usize = 0,
    token: []i32 = &.{},
    expert: []usize = &.{},
    a: []f64 = &.{},
    w: [3][]f64 = .{ &.{}, &.{}, &.{} },
    // Gated, per output: float64's gate and up sums and their terms' magnitudes, kept for the bound.
    gate: []f64 = &.{},
    up: []f64 = &.{},
    mag_g: []f64 = &.{},
    mag_u: []f64 = &.{},
    in: [6]u64 = @splat(0),
    ntiles: u64 = 0,
    out: [3]u64 = @splat(0),

    pub fn init(gpu: gpu_check.Gpu, s: cuda.Stream, module: cuda.Module, which: Which, control: bool) !Case {
        const symbol = switch (which) {
            inline else => |op| contract.registry.clefSymbol("mx8." ++ @tagName(op)),
        };
        const f = try module.function(symbol);
        try f.allowDynamicShared(smem(which == .gemm_w4 or which == .gemm_gated_w4));
        return .{ .rig = .{ .gpu = gpu, .s = s }, .arena = .init(gpu.gpa), .f = f, .which = which, .control = control };
    }

    pub fn deinit(self: *Case) void {
        self.rig.deinit();
        self.arena.deinit();
    }

    fn gated(self: *const Case) bool {
        return self.which == .gemm_gated or self.which == .gemm_gated_w4;
    }

    fn w4(self: *const Case) bool {
        return self.which == .gemm_w4 or self.which == .gemm_gated_w4;
    }

    fn spec(self: *const Case) c.Spec {
        const name: []const u8 = switch (self.which) {
            inline else => |op| if (self.control) "control clef_cuda mx8." ++ @tagName(op) ++ " one column tile short" else "clef_cuda mx8." ++ @tagName(op),
        };
        // Down K 512 -> N 2048, up K 2048 -> 1024 gate/up rows; rows: one expert 1-300, then 256, then a third.
        return .{
            .name = name,
            .accum = .f32,
            .depth = depth,
            // Gated: the SwiGLU's expf, add, divide and multiply.
            .ops = if (self.gated()) 8 else 0,
            .out = if (self.gated()) .f32 else .bf16,
            // E4M3 and UE8M0 hold no infinity: gate 1 plants their NaN codes (and MXFP4's, through its scales).
            .nan = .propagate,
            .tiles = .{ .{ .size = 256 }, .{}, .{} },
            .served = if (self.gated()) &.{ .{ .rows = 1, .n = 1024, .k = 2048 }, .{ .rows = 17, .n = 1024, .k = 2048 }, .{ .rows = 300, .n = 1024, .k = 2048 }, .{ .rows = 573, .n = 1024, .k = 2048 } } else &.{ .{ .rows = 1, .n = 2048, .k = 512 }, .{ .rows = 17, .n = 2048, .k = 512 }, .{ .rows = 300, .n = 2048, .k = 512 }, .{ .rows = 573, .n = 2048, .k = 512 } },
            // A BF16 sum can cancel a mirrored projection to 0, which E4M3's 2^-4 steps leave only 16x off the bound.
            .sums = if (self.gated()) .{ .bf16 = 15, .why = "the MXFP8 output's E4M3 rounding" } else .{},
        };
    }

    const vt = common.hooks(Case);
    pub fn kernel(self: *Case) g.Kernel {
        return .{ .spec = self.spec(), .ctx = self, .vt = &vt, .control = if (self.control) .shapes else null };
    }

    /// BF16 rows of N, or (gated) the MXFP8 activations decoded: code times its block's scale.
    pub fn count(self: *Case) usize {
        return self.rows * (if (self.gated()) self.n / 2 else self.n);
    }

    pub fn prepare(self: *Case, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        const served = self.spec().served[0];
        if (shape.rows == 0 or shape.rows > 4096 or shape.n != served.n or shape.k != served.k) return false;
        self.rig.reset();
        _ = self.arena.reset(.free_all);
        const a = self.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const rows = shape.rows;
        const n = shape.n;
        const k = shape.k;
        self.rows = rows;
        self.n = n;
        self.k = k;
        // Rows by expert, in order, and their 256-row tiles.
        var counts: [3]usize = undefined;
        counts[0] = @min(rows, 300);
        counts[1] = @min(rows - counts[0], 256);
        counts[2] = rows - counts[0] - counts[1];
        var list: std.ArrayList([4]i32) = .empty;
        self.expert = try a.alloc(usize, rows);
        var start: usize = 0;
        for (counts, 0..) |count_, slot| {
            var i: usize = 0;
            while (i < count_) : (i += 256) try list.append(a, .{ @intCast(experts[slot]), @intCast(start + i), @intCast(@min(256, count_ - i)), 0 });
            @memset(self.expert[start..][0..count_], slot);
            start += count_;
        }
        self.tiles = list.items.len;
        // Gated rows gather their tokens (with repeats); the down projection reads its rows in place.
        self.sources = if (self.gated()) @max(1, (rows + 1) / 2) else rows;
        self.token = try a.alloc(i32, if (self.gated()) rows else 0);
        for (self.token, 0..) |*t, p| t.* = @intCast((p * 7 + 3) % self.sources);
        // MXFP8 activations, row-major with K/32 scale bytes a row.
        const kb = k / 32;
        const acodes = try a.alloc(u8, self.sources * k);
        const ascales = try a.alloc(u8, self.sources * kb);
        // Weights for every expert id up to the largest used, tile by tile.
        const count_e = 10;
        const wbytes = n * k / @as(usize, if (self.w4()) 2 else 1);
        const wcodes = try a.alloc(u8, count_e * wbytes);
        const wscales = try a.alloc(u8, count_e * n * kb);
        @memset(wcodes, 0);
        @memset(wscales, 127);
        for (acodes) |*v| v.* = finite(rng);
        for (ascales) |*v| v.* = 120 + rng.uintLessThan(u8, 15);
        const codes = try a.alloc(u8, 3 * n * k);
        const scales = try a.alloc(u8, 3 * n * kb);
        for (codes) |*v| v.* = if (self.w4()) rng.int(u4) else finite(rng);
        for (scales) |*v| v.* = 120 + rng.uintLessThan(u8, 15);
        if (fill == .stress) self.stress(acodes, ascales, codes, scales);
        if (fill == .nonfinite) {
            acodes[5] = 0x7f;
            ascales[(self.sources - 1) * kb + 1] = 0xff;
            if (self.w4()) scales[5 * kb + 2] = 0xff else codes[3 * k + 7] = 0xff;
        }
        // Decoded operands for float64, and the weights in their tiles.
        self.a = try a.alloc(f64, self.sources * k);
        for (self.a, acodes, 0..) |*v, code, i| v.* = mx.e4m3(code) * mx.ue8m0(ascales[i / 32]);
        for (&self.w, 0..) |*w, slot| {
            w.* = try a.alloc(f64, n * k);
            const e = experts[slot];
            for (w.*, 0..) |*v, i| {
                const row = i / k;
                const col = i % k;
                const code = codes[slot * n * k + i];
                const s = scales[slot * n * kb + i / 32];
                v.* = (if (self.w4()) mx.e2m1(code) else mx.e4m3(code)) * mx.ue8m0(s);
                wscales[e * n * kb + mx.tileScale(row, col, k)] = s;
                if (self.w4()) {
                    const at, const shift = mx.tileValue4(row, col, k);
                    wcodes[e * wbytes + at] |= code << shift;
                } else wcodes[e * wbytes + mx.tileValue(row, col, k)] = code;
            }
        }
        self.in = .{
            try self.rig.input(acodes),
            try self.rig.input(ascales),
            if (self.gated()) try self.rig.input(std.mem.sliceAsBytes(self.token)) else 0,
            try self.rig.input(wcodes),
            try self.rig.input(wscales),
            try self.rig.input(std.mem.sliceAsBytes(list.items)),
        };
        const ntiles: i32 = @intCast(self.tiles);
        self.ntiles = try self.rig.input(std.mem.asBytes(&ntiles));
        self.out = @splat(0);
        if (self.gated()) {
            self.out[0] = try self.rig.output(rows * n / 2 * 4);
            self.out[1] = try self.rig.output(rows * n / 2);
            self.out[2] = try self.rig.output(rows * n / 64);
        } else self.out[0] = try self.rig.output(rows * n * 2);
        return true;
    }

    fn finite(rng: std.Random) u8 {
        while (true) {
            const v = rng.int(u8);
            if (v & 0x7f != 0x7f) return v;
        }
    }

    /// Gate 4: integer products; a rotated, negated second half makes each sum 32x its first weight (gate: positive).
    fn stress(self: *Case, acodes: []u8, ascales: []u8, codes: []u8, scales: []u8) void {
        const k = self.k;
        const half = k / 2;
        const log2k: u8 = @intCast(std.math.log2_int(usize, k));
        @memset(ascales, 127);
        @memset(scales, if (self.w4()) 141 - log2k else 134 - log2k);
        for (acodes, 0..) |*v, i| {
            const col = if (i % k < half) i % k else (i % k - half + 1) % half;
            v.* = 0x78 + @as(u8, @intCast((i / k * 3 + col * 5) % 6 + 1));
            if (i % k == k - 1) v.* -= 1;
        }
        for (codes, 0..) |*v, i| {
            const col = if (i % k < half) i % k else (i % k - half + 1) % half;
            const m: u8 = @intCast((i / k * 7 + col * 3) % 4);
            v.* = if (self.w4()) 4 + m else 0x78 + 2 * m;
            const gate = self.gated() and i / k % self.n % 2 == 0;
            if (i % k >= half and !gate) v.* |= if (self.w4()) 8 else 0x80;
        }
    }

    pub fn run(self: *Case) !void {
        const r = &self.rig;
        var args: cuda.Args = .{};
        const matrix = extern struct { values: u64, scales: u64 }{ .values = self.in[3], .scales = self.in[4] };
        const n: i32 = @intCast(self.n);
        const k: i32 = @intCast(self.k);
        if (self.gated()) {
            inline for (.{ self.in[0], self.in[1], self.in[2], matrix, self.in[5], self.ntiles, n, k, self.out[1], self.out[2], @as(u64, 0) }) |v| args.add(v);
        } else {
            inline for (.{ self.in[0], self.in[1], @as(u64, 0), matrix, self.in[5], self.ntiles, n, k, @as(u64, 0), @as(u64, 0), self.out[0] }) |v| args.add(v);
        }
        // Two spare grid rows read the tile count and leave.
        const columns = self.n / 128 - @intFromBool(self.control);
        try cuda.launch.launch(self.f, .{ .grid = .{ .x = @intCast(columns), .y = @intCast(self.tiles + 2) }, .block = .{ .x = 256 }, .shared = smem(self.w4()) }, r.s, &args);
        try r.s.synchronize();
        if (self.gated()) {
            const a = r.gpu.gpa;
            const codes = try a.dupe(u8, try r.bytes(self.out[1], self.rows * self.n / 2));
            defer a.free(codes);
            const scales = try r.bytes(self.out[2], self.rows * self.n / 64);
            const view = try a.alloc(f32, codes.len);
            defer a.free(view);
            for (view, codes, 0..) |*v, code, i| v.* = @floatCast(mx.e4m3(code) * mx.ue8m0(scales[i / 32]));
            try (cuda.DeviceBuffer{ .d = r.gpu.d, .ptr = self.out[0], .len = view.len * 4 }).upload(0, std.mem.sliceAsBytes(view));
        }
    }

    /// One row's dot with one weight row: its float64 sum, the magnitude of its terms, or its sum in `acc`.
    fn dot(self: *const Case, row: usize, wrow: usize, acc: c.Accum, order: g.Order, mag: ?*f64) f64 {
        const src = if (self.gated()) @as(usize, @intCast(self.token[row])) else row;
        const x = self.a[src * self.k ..][0..self.k];
        const w = self.w[self.expert[row]][wrow * self.k ..][0..self.k];
        if (acc == .none) {
            var s: f64 = 0;
            var m: f64 = 0;
            for (x, w) |p, q| {
                s += p * q;
                m += @abs(p * q);
            }
            if (mag) |out| out.* = m;
            return s;
        }
        var terms: [2048]f64 = undefined;
        for (terms[0..self.k], x, w) |*t, p, q| t.* = p * q;
        return contract.rows.sumIn(acc, order, terms[0..self.k]);
    }

    /// Gated outputs pair weight rows 2j (gate) and 2j + 1 (up): silu(gate) up.
    fn value(self: *const Case, i: usize, acc: c.Accum, order: g.Order) f64 {
        if (!self.gated()) return self.dot(i / self.n, i % self.n, acc, order, null);
        const width = self.n / 2;
        return silu(self.dot(i / width, 2 * (i % width), acc, order, null)) * self.dot(i / width, 2 * (i % width) + 1, acc, order, null);
    }

    pub fn reference(self: *Case, want: []f64, mag: []f64) !void {
        if (!self.gated()) {
            for (want, mag, 0..) |*w, *m, i| w.* = self.dot(i / self.n, i % self.n, .none, .sequential, m);
            return;
        }
        const a = self.arena.allocator();
        for ([_]*[]f64{ &self.gate, &self.up, &self.mag_g, &self.mag_u }) |p| p.* = try a.alloc(f64, want.len);
        const width = self.n / 2;
        for (want, mag, 0..) |*w, *m, i| {
            self.gate[i] = self.dot(i / width, 2 * (i % width), .none, .sequential, &self.mag_g[i]);
            self.up[i] = self.dot(i / width, 2 * (i % width) + 1, .none, .sequential, &self.mag_u[i]);
            w.* = silu(self.gate[i]) * self.up[i];
            m.* = 0;
        }
    }

    pub fn simulate(self: *Case, acc: c.Accum, order: g.Order, out: []f64) !void {
        for (out, 0..) |*v, i| v.* = self.value(i, acc, order);
    }

    /// Gated: the E4M3 rounding at the larger of the block scales float64's amax allows, and the SwiGLU's FP32 ops.
    pub fn bounds(self: *Case, want: []const f64, _: []const f64, allow: []f64) !void {
        if (!self.gated()) return;
        for (0..want.len / 32) |b| {
            const block = want[b * 32 ..][0..32];
            const s = blockScale(block, 0) + 1;
            for (block, allow[b * 32 ..][0..32]) |w, *l| l.* = quantum(w, s) + 8 * 0x1p-24 * @abs(w);
        }
    }

    /// The UE8M0 byte the kernel's rule gives a block whose amax moved by up to `slack`.
    fn blockScale(block: []const f64, slack: f64) u8 {
        var amax: f64 = 0;
        for (block) |v| if (!std.math.isNan(v)) {
            amax = @max(amax, @abs(v));
        };
        return mx.scaleByte(@floatCast(amax + slack), 448, 1);
    }

    /// Half an E4M3 step at scale byte s around |v|: 2^-4 of a normal value, 2^-10 of the scale below 2^-6.
    fn quantum(v: f64, s: u8) f64 {
        return 0x1p-4 * @abs(v) + 0x1p-10 * mx.ue8m0(s);
    }

    pub fn check(self: *Case, gate: g.Gate) !?[]const u8 {
        const total = self.count();
        const want = try self.arena.allocator().alloc(f64, total);
        const mag = try self.arena.allocator().alloc(f64, total);
        try self.reference(want, mag);
        const out = try self.rig.outputBytes();
        const elem = self.spec().out;
        if (gate == .nonfinite) {
            var planted: usize = 0;
            for (want, 0..) |w, i| {
                if (c.classOf(w) != .finite) planted += 1;
                if (c.classOf(c.read(elem, out, i)) != c.classOf(w)) return "output class differs from float64";
            }
            return if (planted == 0 or planted == total) "the planted NaN codes reach no output, or every output" else null;
        }
        const shape: c.Shape = .{ .rows = self.rows, .n = self.n, .k = self.k };
        if (!self.gated()) {
            for (want, mag, 0..) |w, m, i| if (!(@abs(c.read(.bf16, out, i) - w) <= c.bound(self.spec(), shape, w, m))) return "output leaves its float64 bound";
            return null;
        }
        // Each 32-output block: its scale from a near-float64 amax, each value within E4M3 rounding of float64 SwiGLU.
        const scales = out[total * 4 + total ..];
        const unit = c.gamma(@floatFromInt(depth(shape)), 0x1p-24);
        const err = try self.arena.allocator().alloc(f64, 32);
        for (0..total / 32) |b| {
            const block = want[b * 32 ..][0..32];
            var slack: f64 = 0;
            for (block, err, b * 32..) |w, *e, i| {
                // silu's slope is at most 1.1 in magnitude.
                const eg = unit * self.mag_g[i];
                const eu = unit * self.mag_u[i];
                e.* = 1.1 * eg * (@abs(self.up[i]) + eu) + @abs(silu(self.gate[i])) * eu + 8 * 0x1p-24 * @abs(w);
                slack = @max(slack, e.*);
            }
            const s = scales[b];
            if (s != blockScale(block, -slack) and s != blockScale(block, slack) and s != blockScale(block, 0)) return "wrong MXFP8 block scale";
            for (block, err, b * 32..) |w, e, i| if (!(@abs(c.read(.f32, out, i) - w) <= quantum(@abs(w) + e, s) + e)) return "decoded activation leaves its bound";
        }
        return null;
    }
};
