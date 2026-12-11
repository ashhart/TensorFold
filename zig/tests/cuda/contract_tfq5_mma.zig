//! The opt-in TFQ5 MMA MoE kernels at BM 16, 32 and 64 against float64 with fp16-rounded rotated inputs, two controls
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const check = @import("check.zig");
const rig_ = @import("contract_rig.zig");

const contract = core.contract;
const c = contract.spec;
const g = contract.gates;
const tf5 = cuda.tfq5;
const fmt = cuda.tfq3_format.tfq5;
const prompt = cuda.tfq5_prompt;

const experts: u32 = 3;
const top_k: u32 = 2;
const stride: u32 = 3; // two routed picks and one skipped slot a row
const flags: u32 = 6; // bf16 x, fp32 ey and activations, as Flash Next runs them
/// Each expert's gate, up and down rates: all eight between them.
const rates = [experts][3]u32{ .{ 10, 4, 7 }, .{ 3, 9, 5 }, .{ 6, 8, 10 } };
const why = "K sums of decoded fp16 weights and fp16-rounded rotated inputs: fp32 is not exact on them, so gate 4 proves fp16's miss alone";
const gu_rule = "a NaN or infinite x value makes every activation of its row's pairs non-finite; other pairs stay finite";
const down_rule = "a NaN or infinite activation makes every output of its pair non-finite; other pairs stay finite";

pub const Op = enum { gu, down };

/// The K sums (8 MMA steps of 16 a block, then each block's scale), both FWHT-128s and the epilogue.
fn depth(s: c.Shape) usize {
    return s.k + 48;
}

fn name(op: Op, tile: prompt.Tile, dropped: bool) []const u8 {
    if (dropped) return if (op == .gu) "control: cuda flashnext tfq5 mma gate / up BM=16, one item short" else "control: cuda flashnext tfq5 mma down BM=16, one item short";
    const how = " (opt-in TF_FLASHNEXT_TFQ5_MMA; FP16 inputs, FP32 sums)";
    return switch (op) {
        .gu => switch (tile) {
            inline else => |t| "cuda flashnext tfq5 mma gate / up tf_tfq5_moe_gu_mma" ++ std.fmt.comptimePrint("{d}", .{@backingInt(t)}) ++ " + tf_tfq5_moe_finish_grouped" ++ how,
        },
        .down => switch (tile) {
            inline else => |t| "cuda flashnext tfq5 mma down tf_tfq5_moe_down_mma" ++ std.fmt.comptimePrint("{d}", .{@backingInt(t)}) ++ how,
        },
    };
}

/// shape.rows token rows, shape.n outputs and shape.k inputs a pair; Qwen4-35B-A3B's experts are 512 by 2,048.
pub fn spec(op: Op, tile: prompt.Tile, dropped: bool) c.Spec {
    const gu = &[_]c.Shape{ .{ .rows = 1, .n = 512, .k = 2048 }, .{ .rows = 17, .n = 512, .k = 2048 }, .{ .rows = 65, .n = 512, .k = 2048 }, .{ .rows = 300, .n = 512, .k = 2048 } };
    const dn = &[_]c.Shape{ .{ .rows = 1, .n = 2048, .k = 512 }, .{ .rows = 17, .n = 2048, .k = 512 }, .{ .rows = 65, .n = 2048, .k = 512 }, .{ .rows = 300, .n = 2048, .k = 512 } };
    const edge: c.Tile = .{ .size = 128, .step = 128, .min = 128 };
    return .{
        .name = name(op, tile, dropped),
        .accum = .f32,
        .depth = depth,
        .ops = 32,
        .out = .f32,
        .nan = .{ .stated = if (op == .gu) gu_rule else down_rule },
        .tiles = .{ .{ .size = @backingInt(tile), .step = 1, .min = 1 }, edge, edge },
        .served = if (op == .gu) gu else dn,
        .sums = .{ .f16 = 4, .bf16 = 0, .exact = false, .why = why },
    };
}

fn half(v: f32) u16 {
    return @bitCast(@as(f16, @floatCast(v)));
}

fn f(v: u16) f64 {
    return @floatCast(@as(f16, @bitCast(v)));
}

/// One MMA launch pair on a host-built plan; float64 outputs of the same expert math for gates 1, 3 and 4.
pub const Mma = struct {
    rig: rig_.Rig,
    op: Op,
    tile: prompt.Tile,
    dropped: bool,
    fns: prompt.Grouped,
    tables: *const tf5.UploadedTables,
    shape: c.Shape = undefined,
    items: u32 = 0,
    metas: [experts]fmt.ExpertMeta = undefined,
    words: []u32 = &.{},
    scales: []u16 = &.{},
    su_sv: []u16 = &.{},
    x: []f32 = &.{}, // gate / up: each row's bf16 values; down: each pair's fp32 activations
    pick: []i32 = &.{},
    dev: [9]u64 = @splat(0), // words, scales, su_sv, metas, x, picks, items, counts, members
    out: u64 = 0,
    base: u64 = 0,
    sums: u64 = 0,
    msg: [160]u8 = undefined,

    pub fn deinit(self: *Mma) void {
        self.free();
        self.rig.deinit();
    }

    fn free(self: *Mma) void {
        const a = self.rig.gpu.gpa;
        a.free(self.words);
        a.free(self.scales);
        a.free(self.su_sv);
        a.free(self.x);
        a.free(self.pick);
        self.words = &.{};
        self.scales = &.{};
        self.su_sv = &.{};
        self.x = &.{};
        self.pick = &.{};
    }

    const vt = g.hooks(Mma);

    pub fn kernel(self: *Mma) g.Kernel {
        return .{ .spec = spec(self.op, self.tile, self.dropped), .ctx = self, .vt = &vt, .control = if (self.dropped) .shapes else null };
    }

    fn dims(self: *Mma) u32 {
        return @intCast(if (self.op == .gu) self.shape.k else self.shape.n);
    }

    fn inter(self: *Mma) u32 {
        return @intCast(if (self.op == .gu) self.shape.n else self.shape.k);
    }

    /// Three experts at mixed rates and su/sv layouts; stress: one weight, unit scales and signs, one input a block.
    pub fn prepare(self: *Mma, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n == 0 or shape.k == 0 or shape.n % 128 != 0 or shape.k % 128 != 0 or shape.k > 8192) return false;
        self.free();
        self.rig.reset();
        self.shape = shape;
        const a = self.rig.gpu.gpa;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const stress = fill == .stress;
        const d = self.dims();
        const n = self.inter();
        var words: u64 = 0;
        const block: u32 = @intCast(fmt.matScales(n, d));
        const vec: u32 = 3 * (d + n);
        for (&self.metas, rates, 0..) |*m, r, e| {
            m.* = std.mem.zeroes(fmt.ExpertMeta);
            m.gate_rate_x2 = r[0];
            m.up_rate_x2 = r[1];
            m.down_rate_x2 = r[2];
            m.gate_word_off = words;
            words += try fmt.tensorU32Words(n, d, r[0]);
            m.up_word_off = words;
            words += try fmt.tensorU32Words(n, d, r[1]);
            m.down_word_off = words;
            words += try fmt.tensorU32Words(d, n, r[2]);
            const sc: u32 = @intCast(e * 3 * block);
            m.gate_sc_off = sc;
            m.up_sc_off = sc + block;
            m.down_sc_off = sc + 2 * block;
            const v: u32 = @intCast(e * vec);
            m.gate_su_off = v;
            m.gate_sv_off = v + d;
            m.up_su_off = if (e == 1) v else v + d + n;
            m.up_sv_off = v + 2 * d + n;
            m.down_su_off = v + 2 * d + 2 * n;
            m.down_sv_off = v + 2 * d + 3 * n;
            m.flags = if (e == 2) 0x2A else 0x3F;
        }
        self.words = try a.alloc(u32, @intCast(words));
        if (stress) @memset(self.words, 0xffff_ffff) else for (self.words) |*v| v.* = rng.int(u32);
        self.scales = try a.alloc(u16, experts * 3 * block);
        for (self.scales) |*v| v.* = if (stress) 0x3c00 else half(0.01 + rng.float(f32) * 0.2);
        self.su_sv = try a.alloc(u16, experts * vec);
        for (self.su_sv) |*v| v.* = if (stress or rng.boolean()) 0x3c00 else 0xbc00;
        self.pick = try a.alloc(i32, shape.rows * stride);
        for (0..shape.rows) |r| {
            const first = rng.uintLessThan(u32, experts);
            self.pick[r * stride] = @intCast(first);
            self.pick[r * stride + 1] = @intCast((first + 1 + rng.uintLessThan(u32, experts - 1)) % experts);
            self.pick[r * stride + 2] = experts;
        }
        // the router's plan at the MMA tile: experts in id order, each one's pairs in pair order, cut into items
        var items: std.ArrayList(i32) = .empty;
        defer items.deinit(a);
        var members: std.ArrayList(i32) = .empty;
        defer members.deinit(a);
        for (0..experts) |e| {
            var held: usize = 0;
            for (self.pick, 0..) |p, at| if (p == e) {
                if (held % @backingInt(self.tile) == 0) try items.appendSlice(a, &.{ @intCast(e), @intCast(members.items.len), 0 });
                try members.append(a, @intCast(at));
                items.items[items.items.len - 1] += 1;
                held += 1;
            };
        }
        self.items = @intCast(items.items.len / 3);
        const counts = [1]i32{@intCast(self.items - @intFromBool(self.dropped))};
        // gate / up reads a token's bf16 row, down a routed pair's fp32 activations [row * top_k + slot]
        const gu = self.op == .gu;
        const x_len = if (gu) shape.rows * shape.k else shape.rows * top_k * shape.k;
        self.x = try a.alloc(f32, x_len);
        for (self.x, 0..) |*v, i| v.* = if (stress) (if (i % 128 == 0) 46336 else 0) else rng.float(f32) * 2 - 1;
        if (fill == .nonfinite) {
            self.x[3] = std.math.nan(f32);
            if (x_len > shape.k + 5) self.x[shape.k + 5] = std.math.inf(f32);
            if (x_len > 2 * shape.k + 9) self.x[2 * shape.k + 9] = -std.math.inf(f32);
        }
        const xb = try a.alloc(u16, if (gu) x_len else 0);
        defer a.free(xb);
        if (gu) for (xb, self.x) |*o, *v| {
            o.* = c.toBf16(v.*);
            v.* = @floatCast(c.fromBf16(o.*));
        };
        const rig = &self.rig;
        self.dev = .{ try rig.input(std.mem.sliceAsBytes(self.words)), try rig.input(std.mem.sliceAsBytes(self.scales)), try rig.input(std.mem.sliceAsBytes(self.su_sv)), try rig.input(std.mem.asBytes(&self.metas)), try rig.input(if (gu) std.mem.sliceAsBytes(xb) else std.mem.sliceAsBytes(self.x)), try rig.input(std.mem.sliceAsBytes(self.pick)), try rig.input(std.mem.sliceAsBytes(items.items)), try rig.input(std.mem.sliceAsBytes(&counts)), try rig.input(std.mem.sliceAsBytes(members.items)) };
        self.out = try rig.output(self.count() * 4);
        self.base = try rig.scratch(shape.rows * stride * @as(usize, d) * 4);
        self.sums = try rig.scratch(shape.rows * top_k * 2 * @as(usize, n) * 4);
        return true;
    }

    /// Every routed pair's outputs: gate / up act [row * top_k + slot][inter], down ey [row * top_k + slot][dims].
    pub fn count(self: *Mma) usize {
        return self.shape.rows * top_k * self.shape.n;
    }

    /// prompt.launch's MMA kernels on one chunk: gate / up sums then the grouped finish into act, or down into ey.
    pub fn run(self: *Mma) !void {
        const s = self.shape;
        const dv = self.dev;
        const lut = self.tables.lutFp16Ptr();
        const at = std.math.log2(@backingInt(self.tile)) - 4;
        var a: cuda.Args = .{};
        if (self.op == .gu) {
            inline for (.{ dv[0], dv[1], dv[2], dv[3], lut, dv[4], dv[6], dv[7], dv[8], self.sums }) |v| a.add(v);
            inline for (.{ self.dims(), self.inter(), experts, top_k, stride, self.dims(), flags }) |v| a.add(v);
            try cuda.launch.launch(self.fns.gu_mma[at], .{ .grid = .{ .x = @intCast(s.n / 128 * 2), .y = self.items + 2 }, .block = .{ .x = 256 } }, self.rig.s, &a);
            var b: cuda.Args = .{};
            inline for (.{ dv[2], dv[3], dv[5], self.sums, self.out, self.base }) |v| b.add(v);
            inline for (.{ self.dims(), self.inter(), experts, top_k, stride, stride, @backingInt(fmt.MoeActMode.swiglu_plain) }) |v| b.add(v);
            inline for (.{ @as(f32, 0), @as(f32, 0), flags }) |v| b.add(v);
            try cuda.launch.launch(self.fns.finish, .{ .grid = .{ .x = @intCast(s.n / 128), .y = @intCast(s.rows * top_k) }, .block = .{ .x = 32 } }, self.rig.s, &b);
        } else {
            inline for (.{ dv[0], dv[1], dv[2], dv[3], lut, dv[4], dv[6], dv[7], dv[8], self.out }) |v| a.add(v);
            inline for (.{ self.dims(), self.inter(), experts, top_k, stride, top_k, flags }) |v| a.add(v);
            try cuda.launch.launch(self.fns.down_mma[at], .{ .grid = .{ .x = @intCast(s.n / 128), .y = self.items + 2 }, .block = .{ .x = 256 } }, self.rig.s, &a);
        }
        try self.rig.s.synchronize();
    }

    /// One projection's decoded fp16 weights `[n, k]`, block scales applied, from main's TFQ5 tile layout.
    fn weights(self: *Mma, off: u64, sc_off: u32, rate: u32, wq: []f64) !void {
        const n = self.shape.n;
        const k = self.shape.k;
        const rp = try fmt.rateParams(rate);
        const pw = fmt.buildCanonicalPwV5();
        var tile: [256]u16 = undefined;
        for (0..n / 128) |br| for (0..k / 128) |bc| {
            const sc = f(self.scales[sc_off + br * (k / 128) + bc]);
            for (0..8) |tc8| for (0..8) |tr8| {
                const at: usize = @intCast(off + (br * (k / 128) + bc) * rp.block128_words + (8 * tc8 + tr8) * rp.tile_words);
                try fmt.decodeTileFp16Bits(self.words[at..][0..rp.tile_words], rate, &pw.lut_fp16, &tile);
                for (0..16) |r| for (0..16) |q| {
                    wq[(br * 128 + tr8 * 16 + r) * k + bc * 128 + tc8 * 16 + q] = f(tile[r * 16 + q]) * sc;
                };
            };
        };
    }

    /// su * x, FWHT-128 a block, each value rounded to fp16 as the kernel stages it for the MMA.
    fn rotate(self: *Mma, src: []const f32, su: u32, has_su: bool, xr: []f64) void {
        for (0..self.shape.k / 128) |b| {
            const v: *[128]f64 = xr[b * 128 ..][0..128];
            for (v, 0..) |*e, q| e.* = @as(f64, src[b * 128 + q]) * (if (has_su) f(self.su_sv[su + b * 128 + q]) else 1);
            fmt.fwht128(v);
            for (v) |*e| e.* = @floatCast(@as(f16, @floatCast(e.*)));
        }
    }

    /// y = sv * FWHT(W xr) a block, its terms' magnitude, sums in `acc` when given.
    fn project(self: *Mma, wq: []const f64, xr: []const f64, sv: u32, has_sv: bool, y: []f64, m: []f64, acc: ?c.Accum, order: g.Order) void {
        const n = self.shape.n;
        const k = self.shape.k;
        var t: [8192]f64 = undefined;
        for (0..n) |j| {
            var abs: f64 = 0;
            for (0..k) |q| {
                t[q] = wq[j * k + q] * xr[q];
                abs += @abs(t[q]);
            }
            y[j] = if (acc) |ac| contract.rows.sumIn(ac, order, t[0..k]) else blk: {
                var sum: f64 = 0;
                for (t[0..k]) |e| sum += e;
                break :blk sum;
            };
            m[j] = abs;
        }
        for (0..n / 128) |b| {
            fmt.fwht128(y[b * 128 ..][0..128]);
            var s: f64 = 0;
            for (m[b * 128 ..][0..128]) |e| s += e;
            for (b * 128..b * 128 + 128) |j| {
                const sign = if (has_sv) f(self.su_sv[sv + j]) else 1;
                m[j] = @abs(sign) * s / @sqrt(128.0);
                y[j] *= sign;
            }
        }
    }

    fn outputs(self: *Mma, want: []f64, mag: ?[]f64, acc: ?c.Accum, order: g.Order) !void {
        const a = self.rig.gpu.gpa;
        const n = self.shape.n;
        const k = self.shape.k;
        const buf = try a.alloc(f64, 2 * n * k + 2 * k + 4 * n);
        defer a.free(buf);
        const w0 = buf[0 .. n * k];
        const w1 = buf[n * k .. 2 * n * k];
        const xg = buf[2 * n * k ..][0..k];
        const xu = buf[2 * n * k + k ..][0..k];
        const at = 2 * n * k + 2 * k;
        const gy = buf[at..][0..n];
        const uy = buf[at + n ..][0..n];
        const gm = buf[at + 2 * n ..][0..n];
        const um = buf[at + 3 * n ..][0..n];
        for (0..experts) |e| {
            const m = self.metas[e];
            const fl = m.flags;
            if (self.op == .gu) {
                try self.weights(m.gate_word_off, m.gate_sc_off, m.gate_rate_x2, w0);
                try self.weights(m.up_word_off, m.up_sc_off, m.up_rate_x2, w1);
            } else try self.weights(m.down_word_off, m.down_sc_off, m.down_rate_x2, w0);
            for (0..self.shape.rows) |r| for (0..top_k) |s| {
                if (self.pick[r * stride + s] != @as(i32, @intCast(e))) continue;
                const o = (r * top_k + s) * n;
                if (self.op == .down) {
                    self.rotate(self.x[(r * top_k + s) * k ..][0..k], m.down_su_off, fl & 16 != 0, xg);
                    self.project(w0, xg, m.down_sv_off, fl & 32 != 0, want[o..][0..n], if (mag) |mm| mm[o..][0..n] else gm, acc, order);
                    continue;
                }
                const row = self.x[r * k ..][0..k];
                self.rotate(row, m.gate_su_off, fl & 1 != 0, xg);
                self.rotate(row, m.up_su_off, fl & 4 != 0, xu);
                self.project(w0, xg, m.gate_sv_off, fl & 2 != 0, gy, gm, acc, order);
                self.project(w1, xu, m.up_sv_off, fl & 8 != 0, uy, um, acc, order);
                for (0..n) |j| {
                    const sig = 1.0 / (1.0 + @exp(-gy[j]));
                    want[o + j] = gy[j] * sig * uy[j];
                    if (mag) |mm| mm[o + j] = @abs(sig * (1.0 + gy[j] * (1.0 - sig)) * uy[j]) * gm[j] + @abs(gy[j] * sig) * um[j];
                }
            };
        }
    }

    pub fn reference(self: *Mma, want: []f64, mag: []f64) !void {
        return self.outputs(want, mag, null, .sequential);
    }

    pub fn simulate(self: *Mma, acc: c.Accum, order: g.Order, out: []f64) !void {
        return self.outputs(out, null, acc, order);
    }

    /// Gate 1's stated rule (non-finite input, non-finite pair) and gate 3's bound, which an own check replaces.
    pub fn check(self: *Mma, at: g.Gate) !?[]const u8 {
        if (at == .shapes) return self.near();
        if (at != .nonfinite) return null;
        const got = try self.rig.outputBytes();
        const n = self.shape.n;
        const k = self.shape.k;
        var planted: usize = 0;
        for (0..self.shape.rows * top_k) |slot| {
            const src = if (self.op == .gu) self.x[(slot / top_k) * k ..][0..k] else self.x[slot * k ..][0..k];
            var bad = false;
            for (src) |v| bad = bad or !std.math.isFinite(v);
            planted += @intFromBool(bad);
            for (0..n) |j| {
                const fin = c.classOf(c.read(.f32, got, slot * n + j)) == .finite;
                if (fin == bad) return try std.fmt.bufPrint(&self.msg, "pair {d} output {d}: {s} where its input is {s}", .{ slot, j, if (fin) "finite" else "non-finite", if (bad) "non-finite" else "finite" });
            }
        }
        if (planted == 0) return "no pair has a non-finite input: the planted values prove nothing";
        return null;
    }

    /// Every output within the spec's float64 bound of the reference at the prepared shape.
    fn near(self: *Mma) !?[]const u8 {
        const a = self.rig.gpu.gpa;
        const n = self.count();
        const want = try a.alloc(f64, 2 * n);
        defer a.free(want);
        @memset(want, 0);
        try self.reference(want[0..n], want[n..]);
        const got = try self.rig.outputBytes();
        const sp = spec(self.op, self.tile, self.dropped);
        for (want[0..n], want[n..], 0..) |w, m, i| {
            const v = c.read(.f32, got, i);
            const q = if (v == w) 0 else @abs(v - w) / c.bound(sp, self.shape, w, m);
            if (!(q <= 1)) return try std.fmt.bufPrint(&self.msg, "output {d} is {e:.6} where float64 gives {e:.6}: {d:.2} of its bound", .{ i, v, w, q });
        }
        return null;
    }
};

/// Gate / up and down at each BM, then each launched one item short at BM=16 as its planted control.
pub const Set = struct {
    a: std.mem.Allocator,
    mod: cuda.Module,
    tables: tf5.UploadedTables,
    tests: [8]Mma,

    pub fn init(gpu: check.Gpu, s: cuda.Stream, a: std.mem.Allocator, list: *std.ArrayList(g.Kernel)) !*Set {
        const self = try a.create(Set);
        errdefer a.destroy(self);
        self.a = a;
        self.mod = try cuda.Module.load(gpu.d, cuda.kernels.tfq5);
        errdefer self.mod.unload();
        self.tables = try tf5.uploadCanonicalTables(gpu.d);
        errdefer self.tables.deinit();
        const fns = try prompt.Grouped.init(self.mod);
        const tiles = [4]prompt.Tile{ .m16, .m32, .m64, .m16 };
        for (&self.tests, 0..) |*t, i| t.* = .{ .rig = .{ .gpu = gpu, .s = s }, .op = if (i % 2 == 0) .gu else .down, .tile = tiles[i / 2], .dropped = i >= 6, .fns = fns, .tables = &self.tables };
        errdefer for (&self.tests) |*t| t.deinit();
        for (&self.tests) |*t| try list.append(a, t.kernel());
        return self;
    }

    pub fn deinit(self: *Set) void {
        for (&self.tests) |*t| t.deinit();
        self.tables.deinit();
        self.mod.unload();
        self.a.destroy(self);
    }
};
