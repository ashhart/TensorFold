//! Clef-2's fast-tier MX quantizers (MXFP8, MXFP4 weights), the device tile plan and the atomic row positions.
const std = @import("std");
const cuda = @import("cuda");
const gpu_check = @import("check.zig");
const contract = @import("core").contract;
const c = contract.spec;
const g = contract.gates;
const common = @import("contract_clef_common.zig");

/// E4M3 code to value: bias 7, three mantissa bits, no infinities, 0x7f and 0xff NaN.
pub fn e4m3(code: u8) f64 {
    const mag = code & 0x7f;
    if (mag == 0x7f) return std.math.nan(f64);
    const m: f64 = @floatFromInt(mag & 7);
    const e: i32 = mag >> 3;
    const v = if (e == 0) m * 0x1p-9 else std.math.ldexp(1 + m / 8, e - 7);
    return if (code & 0x80 != 0) -v else v;
}

/// E2M1 code to value: 0, 0.5, 1, 1.5, 2, 3, 4, 6 and their negatives.
pub fn e2m1(code: u8) f64 {
    const values = [8]f64{ 0, 0.5, 1, 1.5, 2, 3, 4, 6 };
    const v = values[code & 7];
    return if (code & 8 != 0) -v else v;
}

/// A UE8M0 scale byte: 2^(b - 127), 0xff NaN.
pub fn ue8m0(b: u8) f64 {
    return if (b == 0xff) std.math.nan(f64) else std.math.ldexp(@as(f64, 1), @as(i32, b) - 127);
}

/// The positive finite codes' values, in code order (which is value order).
fn table(comptime n: u8, comptime dec: fn (u8) f64) [n]f64 {
    @setEvalBranchQuota(100_000);
    var t: [n]f64 = undefined;
    for (&t, 0..) |*v, i| v.* = dec(@intCast(i));
    return t;
}
const e4m3s = table(0x7f, e4m3);
const e2m1s = table(8, e2m1);

/// Round to nearest even onto `t`'s codes, saturating at the last.
fn nearest(a: f64, t: []const f64) u8 {
    const top = t.len - 1;
    if (a >= t[top]) return @intCast(top);
    var lo: usize = 0;
    var hi: usize = top;
    while (hi - lo > 1) {
        const mid = (lo + hi) / 2;
        if (t[mid] <= a) lo = mid else hi = mid;
    }
    const below = a - t[lo];
    const above = t[lo + 1] - a;
    if (below < above or (below == above and lo % 2 == 0)) return @intCast(lo);
    return @intCast(lo + 1);
}

/// cvt.rn.satfinite to E4M3: NaN stays NaN, a magnitude past 448 (an infinity too) becomes 448, the sign is kept.
pub fn toE4m3(v: f32) u8 {
    const sign: u8 = if (std.math.signbit(v)) 0x80 else 0;
    if (std.math.isNan(v)) return sign | 0x7f;
    return sign | nearest(@abs(@as(f64, v)), &e4m3s);
}

/// cvt.rn.satfinite to E2M1: a magnitude past 6 becomes 6, the sign is kept.
pub fn toE2m1(v: f32) u8 {
    const sign: u8 = if (std.math.signbit(v)) 8 else 0;
    return sign | nearest(@abs(@as(f64, v)), &e2m1s);
}

/// UE8M0 byte of the least power of two >= amax / top, in [least, 254]; 0 for a zero amax, 2^0 for an infinite one.
pub fn scaleByte(amax: f32, top: f32, least: i32) u8 {
    if (!(amax > 0)) return 0;
    if (std.math.isInf(amax)) return @intCast(@max(least, 127));
    const fr = std.math.frexp(amax / top);
    const e = fr.exponent - @intFromBool(fr.significand == 0.5);
    return @intCast(std.math.clamp(e + 127, least, 254));
}

/// The block amax as fmaxf finds it: a NaN is left out.
pub fn amaxOf(xs: []const f32) f32 {
    var m: f32 = 0;
    for (xs) |x| if (!std.math.isNan(x)) {
        m = @max(m, @abs(x));
    };
    return m;
}

/// A value times 2^(127 - scale), as the quantizers' FP32 product with exp2f.
pub fn scaled(x: f32, b: u8) f32 {
    return x * std.math.ldexp(@as(f32, 1), 127 - @as(i32, b));
}

/// Weight tiles: values [N/128][K/64][128][64], scale bytes [N/128][K/128][128][4] (moe_mx8.cuh).
pub fn tileValue(row: usize, k: usize, kk: usize) usize {
    return ((row / 128 * (kk / 64) + k / 64) * 128 + row % 128) * 64 + k % 64;
}

pub fn tileScale(row: usize, k: usize, kk: usize) usize {
    return ((row / 128 * (kk / 128) + k / 128) * 128 + row % 128) * 4 + k % 128 / 32;
}

/// MXFP4 tiles: [N/128][K/64][128][32] bytes, word t of a 32-input run holds inputs 4t..4t+3 and 16+4t..16+4t+3.
pub fn tileValue4(row: usize, k: usize, kk: usize) struct { usize, u3 } {
    const q = k % 32;
    const nib = q % 4 + @as(usize, if (q >= 16) 4 else 0);
    return .{ ((row / 128 * (kk / 64) + k / 64) * 128 + row % 128) * 32 + k % 64 / 32 * 16 + q % 16 / 4 * 4 + nib / 2, @intCast(4 * (nib % 2)) };
}

fn readInt(bytes: []const u8, i: usize) i32 {
    return std.mem.readInt(i32, bytes[4 * i ..][0..4], .little);
}

fn label(comptime which: Case.Which) []const u8 {
    return switch (which) {
        .quantize => "clef_cuda mx8.quantize activations",
        .quantize_up => "clef_cuda mx8.quantize up weights",
        .quantize_down => "clef_cuda mx8.quantize down weights",
        .plan => "clef_cuda mx8.plan",
        .positions => "clef_cuda mx8.positions",
        .quantize4_up => "clef_cuda mx8.quantize4 up weights",
        .quantize4_down => "clef_cuda mx8.quantize4 down weights",
    };
}

pub const Case = struct {
    pub const Which = enum { quantize, quantize_up, quantize_down, plan, positions, quantize4_up, quantize4_down };
    rig: common.Rig,
    arena: std.heap.ArenaAllocator,
    which: Which,
    control: bool,
    f: cuda.Function,
    rows: usize = 0,
    width: usize = 0,
    concentrated: bool = false,
    fill: g.Fill = .random,
    src: []f32 = &.{},
    counts: []i32 = &.{},
    ids: []i32 = &.{},
    offsets: []i32 = &.{},
    pairs: usize = 0,
    /// The experts plan lists tiles for (a token split rank's own); n = 3 shapes plan experts 64 to 127.
    lo: i32 = 0,
    hi: i32 = 256,
    in: [2]u64 = .{ 0, 0 },
    out: [4]u64 = .{ 0, 0, 0, 0 },
    state: [3]u64 = .{ 0, 0, 0 },

    pub fn init(gpu: gpu_check.Gpu, s: cuda.Stream, module: cuda.Module, which: Which, control: bool) !Case {
        const r = contract.registry;
        const symbol = switch (which) {
            .quantize, .quantize_up, .quantize_down => r.clefSymbol("mx8.quantize"),
            .quantize4_up, .quantize4_down => r.clefSymbol("mx8.quantize4"),
            .plan => r.clefSymbol("mx8.plan"),
            .positions => r.clefSymbol("mx8.positions"),
        };
        return .{ .rig = .{ .gpu = gpu, .s = s }, .arena = .init(gpu.gpa), .f = try module.function(symbol), .which = which, .control = control };
    }

    pub fn deinit(self: *Case) void {
        self.rig.deinit();
        self.arena.deinit();
    }

    fn quantizes(self: *const Case) bool {
        return self.which != .plan and self.which != .positions;
    }

    fn four(self: *const Case) bool {
        return self.which == .quantize4_up or self.which == .quantize4_down;
    }

    fn tiled(self: *const Case) bool {
        return self.quantizes() and self.which != .quantize;
    }

    fn padded(self: *const Case) usize {
        return if (self.tiled()) (self.rows + 127) / 128 * 128 else self.rows;
    }

    fn interleave(self: *const Case) bool {
        return self.which == .quantize_up or self.which == .quantize4_up;
    }

    fn spec(self: *const Case) c.Spec {
        const name: []const u8 = switch (self.which) {
            inline else => |w| if (!self.control) comptime label(w) else "control " ++ comptime label(w) ++ switch (w) {
                .plan => " reads counts one expert late",
                else => " short launch",
            },
        };
        const quantize = "per 32-input block, the least power of two at or above amax / 448 (UE8M0 1 to 254, amax by fmaxf, so " ++
            "a NaN is left out), values rounded to nearest even E4M3 and saturated to 448; a NaN stays E4M3 NaN, an infinity " ++
            "becomes +-448, and frexpf(inf) gives its block the scale 2^0";
        const quantize4 = "per 32-input block, of the powers of two at or above amax / 6 (UE8M0 2 to 254) and the one below, " ++
            "the one whose E2M1 values (round to nearest even, saturated to 6) leave the smaller squared error (ties to the " ++
            "larger); a block holding a NaN or an infinity has no squared error below infinity, so it stores zero codes under " ++
            "the scale of its finite amax (2^0 when the amax is infinite)";
        return .{
            .name = name,
            .accum = .none,
            .depth = zero,
            .out = .raw,
            .nan = .{ .stated = switch (self.which) {
                .quantize, .quantize_up, .quantize_down => quantize,
                .quantize4_up, .quantize4_down => quantize4,
                .plan => "integer plan only; a count total that differs from the pair count raises the error flag",
                .positions => "integer placement only; rejected pairs (ID -1) take no row, and the order of rows within an " ++
                    "expert varies run to run, so each run is compared as each pair's token through its row and each " ++
                    "expert's rows as a set",
            } },
            .tiles = switch (self.which) {
                .quantize => .{ .{ .size = 1 }, .{}, .{} },
                .plan, .positions => .{ .{ .size = 32 }, .{}, .{} },
                else => .{ .{ .size = 128, .step = 128, .min = 128 }, .{}, .{} },
            },
            .served = switch (self.which) {
                .quantize => &.{ .{ .rows = 5, .n = 2048, .k = 1 }, .{ .rows = 33, .n = 2048, .k = 1 }, .{ .rows = 8192, .n = 2048, .k = 1 } },
                .quantize_up, .quantize4_up => &.{.{ .rows = 1024, .n = 2048, .k = 1 }},
                .quantize_down, .quantize4_down => &.{.{ .rows = 2048, .n = 512, .k = 1 }},
                // n = 2 sends every pair to one expert; n = 3 lists tiles for experts 64 to 127 only.
                .plan => &.{ .{ .rows = 5, .n = 1, .k = 1 }, .{ .rows = 33, .n = 1, .k = 1 }, .{ .rows = 8192, .n = 1, .k = 1 }, .{ .rows = 8192, .n = 2, .k = 1 }, .{ .rows = 33, .n = 3, .k = 1 }, .{ .rows = 8192, .n = 3, .k = 1 } },
                .positions => &.{ .{ .rows = 5, .n = 1, .k = 1 }, .{ .rows = 33, .n = 1, .k = 1 }, .{ .rows = 8192, .n = 1, .k = 1 }, .{ .rows = 8192, .n = 2, .k = 1 } },
            },
        };
    }

    fn zero(_: c.Shape) usize {
        return 0;
    }

    const vt = common.hooks(Case);
    pub fn kernel(self: *Case) g.Kernel {
        return .{ .spec = self.spec(), .ctx = self, .vt = &vt, .control = if (self.control) .shapes else null };
    }

    pub fn count(self: *Case) usize {
        return self.rows * self.width;
    }

    pub fn prepare(self: *Case, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        const served = self.spec().served[0];
        if (shape.rows == 0 or shape.rows > 8192) return false;
        if (self.quantizes() and shape.n != served.n) return false;
        self.rig.reset();
        _ = self.arena.reset(.free_all);
        self.rows = shape.rows;
        self.width = shape.n;
        self.concentrated = !self.quantizes() and shape.n == 2;
        const ranged = self.which == .plan and shape.n == 3;
        self.lo = if (ranged) 64 else 0;
        self.hi = if (ranged) 128 else 256;
        self.fill = fill;
        var prng = std.Random.DefaultPrng.init(seed);
        if (self.quantizes()) try self.prepareQuantize(prng.random()) else try self.preparePairs(seed % 251);
        return true;
    }

    /// BF16 sources a block at a time: zero blocks, BF16's extreme exponents, and blocks spread over 2^-8 to 2^8.
    fn prepareQuantize(self: *Case, rng: std.Random) !void {
        const a = self.arena.allocator();
        const n = self.rows * self.width;
        const bits = try a.alloc(u16, n);
        self.src = try a.alloc(f32, n);
        for (bits, 0..) |*b, i| {
            const exp: i32 = switch (i / 32 % 13) {
                0 => -200,
                1 => -126,
                2 => 100,
                else => @as(i32, @intCast(i / 32 % 17)) - 8,
            };
            b.* = if (exp == -200) 0 else c.toBf16(std.math.ldexp(2 * rng.float(f32) - 1, exp));
        }
        if (self.fill == .nonfinite) {
            bits[0] = 0x7fc0;
            bits[32 + 3] = 0x7f80;
            bits[64 + 9] = 0xff80;
            bits[96 + 1] = 0x7f80;
            bits[96 + 30] = 0xff80;
        }
        for (self.src, bits) |*v, b| v.* = c.fromBf16(b);
        self.in[0] = try self.rig.input(std.mem.sliceAsBytes(bits));
        // Weight tiles hold 128 rows: a part tile keeps the rest of its bytes unwritten.
        const whole = self.padded() * self.width;
        self.out[0] = try self.rig.output(if (self.four()) whole / 2 else whole);
        self.out[1] = try self.rig.output(whole / 32);
    }

    /// Plan counts at each tile edge (0, 1, 255-257, 512, 513 rows), the rest spread; positions: 8 distinct experts.
    fn preparePairs(self: *Case, salt: usize) !void {
        const a = self.arena.allocator();
        self.pairs = self.rows * 8;
        self.counts = try a.alloc(i32, 256);
        self.offsets = try a.alloc(i32, 256);
        @memset(self.counts, 0);
        if (self.which == .plan) {
            if (self.concentrated) self.counts[77] = @intCast(self.pairs) else {
                var left = self.pairs;
                for ([_]usize{ 1, 255, 256, 257, 512, 513 }, 1..) |v, e| if (v <= left) {
                    self.counts[e] = @intCast(v);
                    left -= v;
                };
                var e: usize = 7;
                while (left > 0) : (e = if (e == 255) 7 else e + 1) if (e % 5 != 0) {
                    const take = @min(left, 1 + (e * 37 + salt) % 97);
                    self.counts[e] += @intCast(take);
                    left -= take;
                };
            }
        } else {
            self.ids = try a.alloc(i32, self.pairs);
            for (self.ids, 0..) |*id, i| {
                id.* = if (self.concentrated) 77 else @intCast(((i / 8 * 5 + i % 8 * 31 + salt) % 120) * 2);
                if (self.fill == .nonfinite and i % 8 == 3 and i / 8 % 2 == 1) id.* = -1;
                if (id.* >= 0) self.counts[@intCast(id.*)] += 1;
            }
        }
        var total: i32 = 0;
        for (self.offsets, self.counts) |*o, n| {
            o.* = total;
            total += n;
        }
        const tiles = (self.pairs + 255) / 256 + 256;
        if (self.which == .plan) {
            self.in[0] = try self.rig.input(std.mem.sliceAsBytes(self.counts));
            self.out = .{ try self.rig.output(256 * 4), try self.rig.output(tiles * 16), try self.rig.output(4), try self.rig.output(4) };
            self.width = 1;
        } else {
            self.in = .{ try self.rig.input(std.mem.sliceAsBytes(self.ids)), try self.rig.input(std.mem.sliceAsBytes(self.offsets)) };
            self.state = .{ try self.rig.scratch(256 * 4), try self.rig.scratch(self.pairs * 4), try self.rig.scratch(self.pairs * 4) };
            self.out[0] = try self.rig.output((2 * self.pairs + 256) * 4);
            self.width = 1;
        }
    }

    pub fn run(self: *Case) !void {
        const r = &self.rig;
        const short: usize = @intFromBool(self.control);
        switch (self.which) {
            .plan => {
                try r.zero(self.out[3], 4);
                // The plan's error flag: the nonfinite gate's pair count is one more than the counts hold.
                const pairs: i32 = @intCast(self.pairs + @intFromBool(self.fill == .nonfinite));
                try common.launch(r, self.f, 1, 1, 256, .{ self.in[0] + 4 * short, self.out[0], self.out[1], self.out[2], pairs, self.out[3], self.lo, self.hi });
            },
            .positions => {
                try r.zero(self.state[0], 256 * 4);
                for (self.state[1..]) |p| try (cuda.DeviceBuffer{ .d = r.gpu.d, .ptr = p, .len = self.pairs * 4 }).fill8(0xff, r.s.handle);
                const blocks = (self.pairs + 255) / 256;
                try common.launch(r, self.f, @max(1, blocks - short), 1, 256, .{ self.in[0], self.in[1], self.state[0], self.state[1], self.state[2], @as(i32, @intCast(self.pairs)) });
                const seen = try self.view();
                try (cuda.DeviceBuffer{ .d = r.gpu.d, .ptr = self.out[0], .len = seen.len * 4 }).upload(0, std.mem.sliceAsBytes(seen));
            },
            else => {
                const warps = self.rows * (self.width / 32);
                const blocks = (warps + 7) / 8 - short;
                const k: i32 = @intCast(self.width);
                const rows: i32 = @intCast(self.rows);
                const inter: u8 = @intFromBool(self.interleave());
                if (self.four()) try common.launch(r, self.f, blocks, 1, 256, .{ self.in[0], self.out[0], self.out[1], rows, k, inter }) else try common.launch(r, self.f, blocks, 1, 256, .{ self.in[0], self.out[0], self.out[1], rows, k, inter, @as(u8, @intFromBool(self.tiled())) });
            },
        }
    }

    /// Placement reduced to what no order changes: each pair's token via its row, each fill, each expert's tokens.
    fn view(self: *Case) ![]i32 {
        const v = try self.arena.allocator().alloc(i32, 2 * self.pairs + 256);
        const a = self.rig.gpu.gpa;
        const fill = try a.dupe(u8, try self.rig.bytes(self.state[0], 256 * 4));
        defer a.free(fill);
        const position = try a.dupe(u8, try self.rig.bytes(self.state[1], self.pairs * 4));
        defer a.free(position);
        const token = try self.rig.bytes(self.state[2], self.pairs * 4);
        for (0..self.pairs) |i| {
            const p = readInt(position, i);
            v[i] = if (p >= 0 and p < self.pairs) readInt(token, @intCast(p)) else p;
        }
        for (0..256) |e| v[self.pairs + e] = readInt(fill, e);
        const rows = v[self.pairs + 256 ..];
        for (rows, 0..) |*t, p| t.* = readInt(token, p);
        for (self.offsets, self.counts) |o, n| std.mem.sort(i32, rows[@intCast(o)..][0..@intCast(n)], {}, std.sort.asc(i32));
        return v;
    }

    pub fn reference(_: *Case, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }

    pub fn check(self: *Case, _: g.Gate) !?[]const u8 {
        return switch (self.which) {
            .plan => self.planned(try self.rig.outputBytes()),
            .positions => try self.placed(),
            else => self.quantized(try self.rig.outputBytes()),
        };
    }

    fn planned(self: *Case, out: []const u8) ?[]const u8 {
        const tiles = out[256 * 4 ..][0 .. ((self.pairs + 255) / 256 + 256) * 16];
        const tail = out[256 * 4 + tiles.len ..];
        var n: usize = 0;
        for (self.counts, self.offsets, 0..) |rows, start, e| {
            if (readInt(out, e) != start) return "wrong expert offset";
            if (@as(i32, @intCast(e)) < self.lo or @as(i32, @intCast(e)) >= self.hi) continue;
            var i: i32 = 0;
            while (i * 256 < rows) : (i += 1) {
                const want = [4]i32{ @intCast(e), start + i * 256, @min(256, rows - i * 256), 0 };
                for (want, 0..) |w, j| if (readInt(tiles, 4 * n + j) != w) return "wrong tile list";
                n += 1;
            }
        }
        for (tiles[16 * n ..]) |b| if (b != 0xff) return "wrote past the tile list";
        if (readInt(tail, 0) != n) return "wrong tile count";
        if (readInt(tail, 1) != @intFromBool(self.fill == .nonfinite)) return "wrong error flag";
        return null;
    }

    fn placed(self: *Case) !?[]const u8 {
        const a = self.rig.gpu.gpa;
        const fill = try a.dupe(u8, try self.rig.bytes(self.state[0], 256 * 4));
        defer a.free(fill);
        const position = try a.dupe(u8, try self.rig.bytes(self.state[1], self.pairs * 4));
        defer a.free(position);
        const token = try self.rig.bytes(self.state[2], self.pairs * 4);
        const seen = try a.alloc(bool, self.pairs);
        defer a.free(seen);
        @memset(seen, false);
        for (self.ids, 0..) |id, i| {
            const p = readInt(position, i);
            if (id < 0) {
                if (p != -1) return "a rejected pair took a row";
                continue;
            }
            const e: usize = @intCast(id);
            if (p < self.offsets[e] or p >= self.offsets[e] + self.counts[e]) return "a pair's row is outside its expert's run";
            if (seen[@intCast(p)]) return "two pairs took one row";
            seen[@intCast(p)] = true;
            if (readInt(token, @intCast(p)) != i / 8) return "a row records the wrong token";
        }
        for (0..256) |e| if (readInt(fill, e) != self.counts[e]) return "wrong expert fill";
        var total: usize = 0;
        for (self.counts) |n| total += @intCast(n);
        for (total..self.pairs) |p| if (readInt(token, p) != -1) return "wrote a row past the placed pairs";
        return null;
    }

    fn quantized(self: *Case, out: []const u8) ?[]const u8 {
        const kk = self.width;
        const blocks = kk / 32;
        const whole = self.padded() * kk;
        const values = out[0..if (self.four()) whole / 2 else whole];
        const scales = out[values.len..];
        for (0..self.rows) |row| for (0..blocks) |blk| {
            const from = if (!self.interleave()) row else if (row % 2 == 1) self.rows / 2 + row / 2 else row / 2;
            const xs = self.src[from * kk + blk * 32 ..][0..32];
            const s = scales[if (self.tiled()) tileScale(row, blk * 32, kk) else row * blocks + blk];
            var codes: [32]u8 = undefined;
            for (&codes, 0..) |*code, t| {
                const col = blk * 32 + t;
                if (self.four()) {
                    const at, const shift = tileValue4(row, col, kk);
                    code.* = values[at] >> shift & 15;
                } else code.* = values[if (self.tiled()) tileValue(row, col, kk) else row * kk + col];
            }
            if (if (self.four()) fourBit(xs, s, &codes) else eight(xs, s, &codes)) |why| return why;
        };
        return null;
    }

    fn eight(xs: []const f32, s: u8, codes: []const u8) ?[]const u8 {
        if (s != scaleByte(amaxOf(xs), 448, 1)) return "wrong E4M3 block scale";
        for (xs, codes) |x, code| {
            const want = toE4m3(scaled(x, s));
            if (code != want and !(std.math.isNan(e4m3(code)) and std.math.isNan(e4m3(want)))) return "wrong E4M3 value";
        }
        return null;
    }

    /// Both candidate scales' squared errors in float64; within 2^-16 either may win (the kernel compares FP32 sums).
    fn fourBit(xs: []const f32, s: u8, codes: []const u8) ?[]const u8 {
        const top: i32 = scaleByte(amaxOf(xs), 6, 2);
        var err = [2]f64{ std.math.inf(f64), std.math.inf(f64) };
        for (&err, 0..) |*e, j| {
            const cand = top - @as(i32, @intCast(j));
            if (top == 0 or cand < 1) continue;
            var total: f64 = 0;
            for (xs) |x| {
                const d = x - e2m1(toE2m1(scaled(x, @intCast(cand)))) * ue8m0(@intCast(cand));
                total += d * d;
            }
            // Past FP32's largest value the kernel's sum is infinite too.
            if (!std.math.isNan(total) and total < 0x1p128) e.* = total;
        }
        if (std.math.isInf(err[0]) and std.math.isInf(err[1])) {
            if (s != top) return "wrong E2M1 block scale for a block with no finite error";
            for (codes) |code| if (code != 0) return "a block with no finite error stored a nonzero code";
            return null;
        }
        // FP32 squares underflow below 2^-149: errors that small are not told apart.
        const close = @abs(err[0] - err[1]) <= 0x1p-16 * @max(err[0], err[1]) + 0x1p-140;
        const best = top - @intFromBool(err[1] < err[0]);
        if (s != best and !(close and (s == top or s == top - 1))) return "wrong E2M1 block scale";
        for (xs, codes) |x, code| if (e2m1(code) != e2m1(toE2m1(scaled(x, s)))) return "wrong E2M1 value";
        return null;
    }
};
