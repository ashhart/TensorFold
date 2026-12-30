//! TF_GLM_KV4's kernels that sum, against float64 under the contract: the turns, a row's rms, its fitted scale.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const glm = @import("glm_cuda");
const rig_ = @import("contract_rig.zig");
const ref = @import("contract_glm_kvt_ref.zig");
const pages = @import("contract_glm_pages.zig");

const c = core.contract.spec;
const g = core.contract.gates;
const kvr = glm.kv_ranks;
const heads = 32; // the indexer's
const dk = ref.key;
const lw = ref.latent;

/// tf_glm_kvt_rows turns latent rows and weights; tf_glm_kvt_query ropes index queries first.
pub const Turn = struct {
    rig: rig_.Rig,
    k: *const glm.kvt.Kernels,
    query: bool,
    planted: bool = false, // rows: the second starts eight values early; queries: roped a position late
    shape: c.Shape = undefined,
    x: []f64 = &.{}, // roped already
    off: []f64 = &.{}, // what roping may lose of each output's sum
    in: u64 = 0,
    out: u64 = 0,
    pos: u64 = 0,
    inv: u64 = 0,

    const vt = g.hooks(Turn);
    const at = 5000; // the queries' first position
    const roped = 64; // of a query's dims

    fn depth(s: c.Shape) usize {
        return std.math.log2_int(usize, s.k);
    }

    pub fn kernel(self: *Turn) g.Kernel {
        const name = if (self.query) (if (self.planted) "control: GLM kvt query roped a position late" else "cuda glm tf_glm_kvt_query: index queries roped and turned") else if (self.planted) "control: GLM kvt rows eight values short of their stride" else "cuda glm tf_glm_kvt_rows: latent rows and weights turned";
        const served: []const c.Shape = if (self.query) &.{ .{ .rows = 8, .n = heads * dk, .k = dk }, .{ .rows = 1, .n = heads * dk, .k = dk }, .{ .rows = 128, .n = heads * dk, .k = dk } } else &.{ .{ .rows = 8, .n = ref.row, .k = lw }, .{ .rows = 1, .n = ref.row, .k = lw }, .{ .rows = 512, .n = lw, .k = lw } };
        return .{ .spec = .{ .name = name, .accum = .f32, .depth = depth, .ops = 2, .out = .bf16, .in_place = true, .served = served }, .ctx = self, .vt = &vt, .control = if (self.planted) .shapes else null };
    }

    pub fn deinit(self: *Turn) void {
        self.free();
        self.rig.deinit();
    }

    fn free(self: *Turn) void {
        const a = self.rig.gpu.gpa;
        a.free(self.x);
        a.free(self.off);
        self.x = &.{};
        self.off = &.{};
    }

    /// The transforms a call holds, and the values from one to the next.
    fn sets(self: *const Turn) usize {
        return if (self.query) self.shape.rows * heads else self.shape.rows;
    }
    fn stride(self: *const Turn) usize {
        return if (self.query) dk else self.shape.n;
    }

    pub fn prepare(self: *Turn, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n < shape.k) return false;
        self.free();
        self.rig.reset();
        self.shape = shape;
        const a = self.rig.gpu.gpa;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const w = self.stride();
        self.x = try a.alloc(f64, self.count());
        self.off = try a.alloc(f64, self.sets());
        @memset(self.off, 0);
        for (0..self.sets()) |i| {
            const x = self.x[i * w ..][0..w];
            for (x) |*v| v.* = if (fill == .stress) 0 else rng.floatNorm(f32);
            if (fill == .stress) ref.mirrored(rng, x[0..shape.k]);
            if (fill == .nonfinite and i < 3) x[shape.k - 1] = if (i == 0) std.math.nan(f64) else std.math.inf(f64);
            if (fill == .nonfinite and i == 2) x[shape.k - 2] = -std.math.inf(f64); // meets the other: NaN in half the outputs
        }
        const host = try a.alloc(u16, self.x.len);
        defer a.free(host);
        for (host, self.x) |*h, *v| {
            h.* = c.toBf16(@floatCast(v.*));
            v.* = c.fromBf16(h.*);
        }
        self.in = try self.rig.input(std.mem.sliceAsBytes(host));
        self.out = try self.rig.output(host.len * 2);
        if (!self.query) return true;
        const freqs: [32]f32 = if (fill == .stress) @splat(0) else cuda.mla.ropeFreqs(8e6); // stress: the rope is exact
        self.inv = try self.rig.input(std.mem.sliceAsBytes(&freqs));
        const p: i32 = at + @as(i32, @intFromBool(self.planted));
        self.pos = try self.rig.input(std.mem.asBytes(&p));
        if (fill == .stress) return true;
        for (0..self.sets()) |i| for (freqs, 0..) |f, j| {
            const pair = self.x[i * dk + 2 * j ..][0..2];
            const x0 = pair[0];
            const x1 = pair[1];
            const angle: f64 = f * @as(f32, @floatFromInt(at + i / heads)); // the fp32 product, as the kernel forms it
            pair.* = .{ x0 * @cos(angle) - x1 * @sin(angle), x1 * @cos(angle) + x0 * @sin(angle) };
            // sincosf's 2 ulp, two products and the add, in both outputs of the pair
            const lost = 16 * 0x1p-24 * (@abs(x0) + @abs(x1)) * ref.norm(dk);
            if (std.math.isFinite(lost)) self.off[i] += lost;
        };
        return true;
    }

    pub fn run(self: *Turn) !void {
        const s = self.rig.s;
        try kvr.copy(s, self.out, self.in, self.count() * 2);
        if (self.query) try self.k.turnQueries(s, self.out, self.pos, self.shape.rows, heads, roped, self.inv) else try self.k.turn(s, self.out, self.shape.n - 8 * @as(usize, @intFromBool(self.planted and self.shape.n > lw)), self.shape.rows);
        try s.synchronize();
    }

    pub fn count(self: *Turn) usize {
        return self.sets() * self.stride();
    }

    /// Outputs past the transform's are the inputs' own values.
    pub fn reference(self: *Turn, want: []f64, mag: []f64) !void {
        @memcpy(want, self.x);
        @memset(mag, 0);
        const w = self.stride();
        for (0..self.sets()) |i| {
            const x = want[i * w ..][0..self.shape.k];
            var all: f64 = 0;
            for (x) |v| all += @abs(v);
            const by: f64 = if (self.query) ref.norm(dk) else ref.norm(lw);
            var len: usize = 1;
            while (len < x.len) : (len *= 2) for (0..x.len) |j| if (j & len == 0) {
                const u = x[j];
                const v = x[j + len];
                x[j] = u + v;
                x[j + len] = u - v;
            };
            for (x, mag[i * w ..][0..x.len]) |*v, *m| {
                v.* *= by;
                m.* = if (std.math.isFinite(all)) all * by else 0;
            }
        }
    }

    pub fn bounds(self: *Turn, _: []const f64, _: []const f64, allow: []f64) !void {
        for (allow, 0..) |*l, i| l.* = if (std.math.isFinite(l.*)) l.* + self.off[i / self.stride()] * (1 + 0x1p-7) else std.math.floatMax(f64);
    }

    pub fn simulate(self: *Turn, acc: c.Accum, order: g.Order, out: []f64) !void {
        const w = self.stride();
        for (out, self.x, 0..) |*o, x, i| {
            const j = i % w;
            const from = self.x[i - j ..];
            const v = if (j >= self.shape.k) x else if (self.query) ref.signed(acc, order, dk, from[0..dk], j) else ref.signed(acc, order, lw, from[0..lw], j);
            o.* = c.fromBf16(c.toBf16(@floatCast(v)));
        }
    }
};

/// tf_glm_kvt_unit: turned rows, from a ring, over their rms.
pub const Unit = struct {
    rig: rig_.Rig,
    k: *const glm.kvt.Kernels,
    planted: bool = false, // the ring is read from a row late
    from: glm.kvt.Rows = undefined,
    sets: usize = 0,
    x: []f64 = &.{},
    tiles: u64 = 0,
    rms: u64 = 0,

    const vt = g.hooks(Unit);

    fn depth(_: c.Shape) usize {
        return 1 + lw / 128 + 7; // a square, a thread's four, the block's tree
    }

    pub fn kernel(self: *Unit) g.Kernel {
        return .{ .spec = .{ .name = if (self.planted) "control: GLM kvt unit reads its ring a row late" else "cuda glm tf_glm_kvt_unit: turned rows over their rms, a row that holds no number all zeros", .accum = .f32, .depth = depth, .ops = 4, .out = .f32, .served = &shapes }, .ctx = self, .vt = &vt, .control = if (self.planted) .shapes else null };
    }

    pub fn deinit(self: *Unit) void {
        self.rig.gpu.gpa.free(self.x);
        self.rig.deinit();
    }

    pub fn prepare(self: *Unit, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n != lw + 1 or shape.k != lw) return false;
        self.rig.reset();
        const a = self.rig.gpu.gpa;
        a.free(self.x);
        self.x = &.{};
        self.x = try a.alloc(f64, shape.rows * lw);
        self.from, self.sets = ringOf(shape.rows);
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const host = try a.alloc(u16, self.sets * self.from.ring * ref.row);
        defer a.free(host);
        for (host) |*h| h.* = c.toBf16(rng.floatNorm(f32));
        for (0..shape.rows) |b| {
            const row = host[ref.sourceRow(self.from, b) * ref.row ..][0..lw];
            const size = std.math.pow(f32, 2, @floatFromInt(b % 9));
            for (row) |*h| h.* = c.toBf16(if (fill == .stress) @floatFromInt(64 + rng.uintLessThan(u32, 64)) else if (b == 3) 0 else rng.floatNorm(f32) / size); // row 3: zeros
            if (fill == .nonfinite and b < 2) row[7] = c.toBf16(if (b == 0) std.math.nan(f32) else std.math.inf(f32));
            for (row, self.x[b * lw ..][0..lw]) |h, *v| v.* = c.fromBf16(h);
        }
        self.from.src = try self.rig.input(std.mem.sliceAsBytes(host));
        self.tiles = try self.rig.output(shape.rows * lw * 4);
        self.rms = try self.rig.output(shape.rows * 4);
        return true;
    }

    pub fn run(self: *Unit) !void {
        const x = self.from;
        const late = @intFromBool(self.planted);
        try kvr.launch(self.k.unit, self.rig.s, self.x.len / lw, 128, .{ x.src, long(x.ring), long(x.first + late), kvr.cint(x.step), kvr.cint(x.each), long(0), self.tiles, self.rms });
        try self.rig.s.synchronize();
    }

    pub fn count(self: *Unit) usize {
        return self.x.len + self.x.len / lw;
    }

    /// Each row's values over s = sqrt(their mean square), then every s; no number, or all zeros: zeros.
    fn values(self: *const Unit, acc: ?c.Accum, order: g.Order, out: []f64) void {
        const rows = self.x.len / lw;
        for (0..rows) |b| {
            const x = self.x[b * lw ..][0..lw];
            var squares: [lw]f64 = undefined;
            for (&squares, x) |*q, v| q.* = v * v;
            const s = @sqrt(pages.sumIn(acc orelse .none, if (acc == null) .sequential else order, &squares) / lw);
            const some = s > 0 and s < std.math.inf(f64);
            for (out[b * lw ..][0..lw], x) |*o, v| o.* = if (some) v / s else 0;
            out[rows * lw + b] = s;
        }
    }

    pub fn reference(self: *Unit, want: []f64, mag: []f64) !void {
        self.values(null, .sequential, want);
        for (mag, want) |*m, w| m.* = if (std.math.isFinite(w)) @abs(w) else 0;
    }

    pub fn simulate(self: *Unit, acc: c.Accum, order: g.Order, out: []f64) !void {
        self.values(acc, order, out);
        for (out) |*v| v.* = @as(f32, @floatCast(v.*));
    }
};

const shapes = [_]c.Shape{ .{ .rows = 8, .n = lw + 1, .k = lw }, .{ .rows = 1, .n = lw + 1, .k = lw }, .{ .rows = 32, .n = lw + 1, .k = lw } };

/// `rows` rows as a decode window's lie: two sets, every third row of rings of 96, wrapping; one row: a set of its own.
fn ringOf(rows: usize) struct { glm.kvt.Rows, usize } {
    const n: usize = if (rows == 1) 1 else 2;
    return .{ .{ .src = 0, .ring = 96, .first = 5090, .step = 3, .each = rows / n }, n };
}

/// tf_glm_kvt_put's fitted scale, sum x y / sum y y times the rms, over tiles x and the codes y their words hold.
pub const Fit = struct {
    rig: rig_.Rig,
    k: *const glm.kvt.Kernels,
    planted: bool = false, // the second row of tiles where the first is read
    x: []f64 = &.{},
    y: []f64 = &.{},
    rms: []f64 = &.{},
    in: [4]u64 = @splat(0),
    rows: u64 = 0,
    out: u64 = 0,

    const vt = g.hooks(Fit);

    fn depth(_: c.Shape) usize {
        return 2 * (1 + 8 + 6); // each sum's products, a thread's eight, the block's tree
    }

    pub fn kernel(self: *Fit) g.Kernel {
        return .{ .spec = .{ .name = if (self.planted) "control: GLM kvt put fits the next row's tiles" else "cuda glm tf_glm_kvt_put: the scale that fits a row's codes best", .accum = .f32, .depth = depth, .ops = 3, .out = .f32, .served = &.{ .{ .rows = 8, .n = 1, .k = lw }, .{ .rows = 1, .n = 1, .k = lw }, .{ .rows = 64, .n = 1, .k = lw } } }, .ctx = self, .vt = &vt, .control = if (self.planted) .shapes else null };
    }

    fn free(self: *Fit) void {
        inline for (.{ "x", "y", "rms" }) |f| {
            self.rig.gpu.gpa.free(@field(self, f));
            @field(self, f) = &.{};
        }
    }

    pub fn deinit(self: *Fit) void {
        self.free();
        self.rig.deinit();
    }

    pub fn prepare(self: *Fit, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n != 1 or shape.k != lw) return false;
        self.free();
        self.rig.reset();
        const a = self.rig.gpu.gpa;
        var arena = std.heap.ArenaAllocator.init(a);
        defer arena.deinit();
        const tmp = arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const n = shape.rows;
        self.x = try a.alloc(f64, n * lw);
        self.y = try a.alloc(f64, n * lw);
        self.rms = try a.alloc(f64, n);
        const words = try tmp.alloc(u8, n * 2 * ref.words * 4);
        rng.bytes(words);
        const x = try tmp.alloc(f32, (n + 1) * lw);
        for (x) |*v| v.* = rng.floatNorm(f32);
        const rms = try tmp.alloc(f32, n);
        for (rms, 0..) |*v, r| v.* = if (fill == .stress) 1 else if (fill == .nonfinite and r < 2) (if (r == 0) std.math.nan(f32) else std.math.inf(f32)) else rng.float(f32) + 0.5;
        for (0..n) |r| {
            const own = words[r * 2 * ref.words * 4 ..][0 .. 2 * ref.words * 4];
            const tiles = x[r * lw ..][0..lw];
            if (fill == .stress) @memcpy(own[own.len / 2 ..], own[0 .. own.len / 2]); // the same codes twice, and tiles that cancel over them
            for (0..2) |half| {
                var y: [ref.tile]i8 = undefined;
                try ref.codesOf(own[half * ref.words * 4 ..][0 .. ref.words * 4], &y);
                for (y, 0..) |v, i| {
                    self.y[(r * 2 + half) * ref.tile + i] = @floatFromInt(v);
                    if (fill == .stress) {
                        const by: f32 = @floatFromInt(1 + rng.uintLessThan(u32, 127));
                        tiles[half * ref.tile + i] = if (half == 1) @as(f32, if (i < 4) 1 else 0) - tiles[i] else if (v < 0) -by else by;
                    }
                }
            }
            if (fill == .nonfinite and r < 2) @memset(tiles, 0); // as tf_glm_kvt_unit leaves a row that holds no number
            for (self.x[r * lw ..][0..lw], tiles) |*v, t| v.* = t;
            self.rms[r] = rms[r];
        }
        const source = try tmp.alloc(u16, n * ref.row);
        for (source) |*h| h.* = c.toBf16(rng.floatNorm(f32));
        self.in = .{ try self.rig.input(words), try self.rig.input(std.mem.sliceAsBytes(x)), try self.rig.input(std.mem.sliceAsBytes(rms)), try self.rig.input(std.mem.sliceAsBytes(source)) };
        self.rows = try self.rig.scratch(n * ref.row_bytes);
        self.out = try self.rig.output(n * 4);
        return true;
    }

    pub fn run(self: *Fit) !void {
        const n = self.rms.len;
        const s = self.rig.s;
        try kvr.launch(self.k.put, s, n, 64, .{ self.in[0], self.in[1] + @as(u64, @intFromBool(self.planted)) * lw * 4, self.in[2], self.in[3], long(n), long(0), kvr.cint(1), kvr.cint(n), long(0), self.rows, @as(u64, 0), long(0) });
        for (0..n) |r| try kvr.copy(s, self.out + r * 4, self.rows + r * ref.row_bytes + ref.at_scale, 4);
        try s.synchronize();
    }

    pub fn count(self: *Fit) usize {
        return self.rms.len;
    }

    fn values(self: *const Fit, acc: c.Accum, order: g.Order, out: []f64, mag: ?[]f64) void {
        for (out, self.rms, 0..) |*o, rms, r| {
            var xy: [lw]f64 = undefined;
            var yy: [lw]f64 = undefined;
            var all: f64 = 0;
            for (&xy, &yy, self.x[r * lw ..][0..lw], self.y[r * lw ..][0..lw]) |*p, *q, x, y| {
                p.* = x * y;
                q.* = y * y;
                all += @abs(p.*);
            }
            const sum = pages.sumIn(acc, order, &yy);
            o.* = pages.sumIn(acc, order, &xy) / sum * rms;
            if (mag) |m| m[r] = if (std.math.isFinite(rms)) all / sum * rms else 0;
        }
    }

    pub fn reference(self: *Fit, want: []f64, mag: []f64) !void {
        self.values(.none, .sequential, want, mag);
    }

    pub fn simulate(self: *Fit, acc: c.Accum, order: g.Order, out: []f64) !void {
        self.values(acc, order, out, null);
        for (out) |*v| v.* = @as(f32, @floatCast(v.*));
    }
};

pub fn long(n: usize) i64 {
    return @intCast(n);
}
