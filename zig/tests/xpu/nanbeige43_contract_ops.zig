//! Nanbeige4.3-3B's other XPU kernels under the contract: nb_rope_store and lfm3.cl at GQ 6 (norm, attention, SwiGLU).
const std = @import("std");
const xpu = @import("xpu");
const core = @import("core");
const kit = @import("nanbeige43_contract_kit.zig");

const c = core.contract.spec;
const g = core.contract.gates;
const rows = core.contract.rows;
const Mutation = kit.Mutation;
const val = kit.val;
const u = kit.u;

const HD = 128;
const GQ = 6;

fn offset(p: ?*anyopaque, off: usize) ?*anyopaque {
    return @ptrFromInt(@intFromPtr(p) + off);
}

/// One bf16 step of |x| (the change a rounding flip of x makes).
fn ulpBf(x: f64) f64 {
    if (x == 0) return kit.floor_bf;
    return std.math.pow(f64, 2, @floor(std.math.log2(@abs(x))) - 7);
}

/// nb_rope_store at pos0 + r (rows: a pass's rows; n: q heads; k: KV heads): outputs q, then k and v as cached.
pub const Rope = struct {
    a: std.mem.Allocator,
    rig: kit.Rig,
    k: xpu.Kernel,
    m: Mutation,
    pos0: u32,
    shape: c.Shape = undefined,
    qkv: []u16 = &.{},
    inv: [HD / 2]f32 = undefined,
    bufs: [7]?*anyopaque = undefined,

    pub fn spec(pos0: u32) c.Spec {
        // a small odd pass; a decode row (48 q heads on 8); a prompt window
        const served: []const c.Shape = &.{ .{ .rows = 3, .n = 6, .k = 1 }, .{ .rows = 1, .n = 48, .k = 8 }, .{ .rows = 128, .n = 48, .k = 8 } };
        return .{ .name = if (pos0 < 100) "xpu nanbeige43 nb_rope_store (from position 5)" else "xpu nanbeige43 nb_rope_store (from position 2,000)", .accum = .none, .depth = kit.noSums, .ops = 4, .mids = 3, .out = .bf16, .served = served };
    }

    pub fn init(a: std.mem.Allocator, dev: *kit.Dev, m: Mutation, pos0: u32) !Rope {
        return .{ .a = a, .rig = .{ .a = a, .dev = dev }, .k = try dev.kernel(.nanbeige43, m, "nb_rope_store"), .m = m, .pos0 = pos0 };
    }

    pub fn deinit(t: *Rope) void {
        t.a.free(t.qkv);
        t.k.deinit();
        t.rig.deinit();
    }

    pub fn kernel(t: *Rope) g.Kernel {
        return kit.mark(.{ .spec = spec(t.pos0), .ctx = t, .vt = &vt }, t.m);
    }
    const vt = g.hooks(Rope);

    fn width(t: *const Rope) usize {
        return (t.shape.n + 2 * t.shape.k) * HD;
    }

    pub fn prepare(t: *Rope, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n == 0 or shape.k == 0) return false;
        t.rig.reset();
        t.a.free(t.qkv);
        t.shape = shape;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        t.qkv = try t.a.alloc(u16, shape.rows * t.width());
        kit.fill(rng, t.qkv, 2);
        if (fill == .nonfinite) {
            const wd = t.width();
            for (kit.planted, 0..) |v, i| t.qkv[(i * HD + 7 * i + 3) % wd] = c.toBf16(v);
            t.qkv[wd - 5] = c.toBf16(kit.planted[1]);
        }
        // HF's default frequencies at theta 1.2e8, in fp32 (the kernel takes any table)
        for (&t.inv, 0..) |*f, i| f.* = @floatCast(1.0 / std.math.pow(f64, 1.2e8, @as(f64, @floatFromInt(2 * i)) / HD));
        const r = shape.rows;
        const kvd = shape.k * HD;
        t.bufs[0] = try t.rig.input(std.mem.sliceAsBytes(t.qkv));
        t.bufs[1] = try t.rig.input(std.mem.sliceAsBytes(&t.inv));
        t.bufs[2] = try t.rig.output(r * shape.n * HD * 2);
        t.bufs[3] = try t.rig.output(r * kvd * 2);
        t.bufs[4] = try t.rig.output(r * kvd * 2);
        // the caches themselves, slots 0 .. pos0 + rows (one past): the k and v outputs are their written rows
        t.bufs[5] = try t.rig.scratch(t.slots() * kvd * 2);
        t.bufs[6] = try t.rig.scratch(t.slots() * kvd * 2);
        return true;
    }

    fn slots(t: *const Rope) usize {
        return t.pos0 + t.shape.rows + 1;
    }

    pub fn run(t: *Rope) !void {
        const s = t.shape;
        const b = t.bufs;
        try t.rig.launch(t.k, .{ u(s.n + 3 * s.k), u(s.rows), 1 }, .{ b[0], u(t.width()), b[2], b[5], b[6], b[1], u(s.n), u(s.k), t.pos0 });
        // rows pos0 .. pos0 + rows into the outputs; every other slot must still hold the scratch's zeros
        const kvd = s.k * HD * 2;
        for ([2]usize{ 5, 6 }, [2]usize{ 3, 4 }) |cache, out| {
            const all = try t.a.dupe(u8, try t.rig.bytes(b[cache], t.slots() * kvd));
            defer t.a.free(all);
            const live = all[t.pos0 * kvd ..][0 .. s.rows * kvd];
            for (all[0 .. t.pos0 * kvd]) |v| if (v != 0) return error.RopeWroteBeforeItsRows;
            for (all[(t.pos0 + s.rows) * kvd ..]) |v| if (v != 0) return error.RopeWroteAfterItsRows;
            try t.rig.put(b[out], live);
        }
    }

    pub fn count(t: *Rope) usize {
        return t.shape.rows * (t.shape.n + 2 * t.shape.k) * HD;
    }

    /// cos and sin of the kernel's fp32 angle (p x inv_freq), each rounded to bf16, at dims i and i + 64.
    fn trig(t: *const Rope, p: usize, i: usize) [2]f64 {
        const ang: f32 = @as(f32, @floatFromInt(p)) * t.inv[i % (HD / 2)];
        return .{ kit.bf(@cos(@as(f64, ang))), kit.bf(@sin(@as(f64, ang))) };
    }

    /// Output i: q rows, then k rows, then v rows (row-major, as the outputs are bound).
    fn each(t: *const Rope, want: []f64, allow: ?[]f64) void {
        const s = t.shape;
        const wd = t.width();
        const nq = s.n * HD;
        const kv = s.k * HD;
        for (0..s.rows) |r| for (0..s.n + 2 * s.k) |h| for (0..HD) |e| {
            const src = t.qkv[r * wd ..];
            const at = if (h < s.n) (r * s.n + h) * HD + e else if (h < s.n + s.k) s.rows * nq + (r * s.k + h - s.n) * HD + e else s.rows * (nq + kv) + (r * s.k + h - s.n - s.k) * HD + e;
            const x = val(src[h * HD + e]);
            if (h >= s.n + s.k) {
                want[at] = x;
                if (allow) |al| al[at] = 0;
                continue;
            }
            const i = e % (HD / 2);
            const a = val(src[h * HD + i]);
            const b = val(src[h * HD + i + HD / 2]);
            const cs = t.trig(t.pos0 + r, i);
            const p1 = if (e < HD / 2) a * cs[0] else b * cs[0];
            const p2 = if (e < HD / 2) -b * cs[1] else a * cs[1];
            want[at] = p1 + p2;
            // the two products' and the sum's bf16 roundings, and a bf16 cos or sin a rounding flip away
            if (allow) |al| al[at] = kit.ubf * (@abs(p1) + @abs(p2)) * (1 + kit.ubf) + kit.ubf * @abs(p1 + p2) + @abs(a) * ulpBf(cs[0]) + @abs(b) * ulpBf(cs[1]) + @abs(a) * ulpBf(cs[1]) + @abs(b) * ulpBf(cs[0]) + kit.floor_bf;
        };
    }

    pub fn reference(t: *Rope, want: []f64, mag: []f64) !void {
        t.each(want, null);
        for (mag, want) |*m, w| m.* = @abs(w);
    }

    pub fn bounds(t: *Rope, _: []const f64, _: []const f64, allow: []f64) !void {
        const want = try t.a.alloc(f64, allow.len);
        defer t.a.free(want);
        t.each(want, allow);
    }
};

/// lfm3_gq6's attention pair as the binding launches it: the partials, then the gated merge with a +inf gate.
pub const Attn = struct {
    a: std.mem.Allocator,
    rig: kit.Rig,
    part: xpu.Kernel,
    merge: xpu.Kernel,
    m: Mutation,
    shape: c.Shape = undefined,
    q: []u16 = &.{},
    kc: []u16 = &.{},
    vc: []u16 = &.{},
    bufs: [8]?*anyopaque = undefined,

    const chunk = 128;
    const why = "softmax weights in [0, 1] and a bf16 output: no accumulator's error survives its rounding 100x";

    fn depth(s: c.Shape) usize {
        return 14 + s.k + s.rows;
    }

    pub fn spec() c.Spec {
        // a small pass; decode rows after 300 and 2,000 positions (3 and 16 chunks); a prompt window from 0
        const served: []const c.Shape = &.{ .{ .rows = 3, .n = 6, .k = 5 }, .{ .rows = 1, .n = 48, .k = 300 }, .{ .rows = 1, .n = 48, .k = 2000 }, .{ .rows = 128, .n = 48, .k = 0 } };
        return .{ .name = "xpu nanbeige43 lfm3_gq6 lfm3_attn_partial + lfm3_attn_merge_gate (causal GQA 6, gate +inf)", .accum = .f32, .depth = depth, .ops = 8, .out = .bf16, .served = served, .sums = .{ .f16 = 0, .bf16 = 0, .exact = false, .why = why } };
    }

    pub fn init(a: std.mem.Allocator, dev: *kit.Dev, m: Mutation) !Attn {
        var p = try dev.kernel(.lfm3_gq6, m, "lfm3_attn_partial");
        errdefer p.deinit();
        return .{ .a = a, .rig = .{ .a = a, .dev = dev }, .part = p, .merge = try dev.kernel(.lfm3_gq6, m, "lfm3_attn_merge_gate"), .m = m };
    }

    pub fn deinit(t: *Attn) void {
        inline for (.{ "q", "kc", "vc" }) |f| t.a.free(@field(t, f));
        t.part.deinit();
        t.merge.deinit();
        t.rig.deinit();
    }

    pub fn kernel(t: *Attn) g.Kernel {
        return kit.mark(.{ .spec = spec(), .ctx = t, .vt = &vt }, t.m);
    }
    const vt = g.hooks(Attn);

    fn cap(t: *const Attn) usize {
        return t.shape.k + t.shape.rows + 3;
    }

    fn maxc(t: *const Attn) usize {
        return (t.cap() + chunk - 1) / chunk;
    }

    pub fn prepare(t: *Attn, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n == 0 or shape.n % GQ != 0) return false;
        t.rig.reset();
        inline for (.{ "q", "kc", "vc" }) |f| t.a.free(@field(t, f));
        t.shape = shape;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const qd = shape.n * HD;
        const kvd = shape.n / GQ * HD;
        t.q = try t.a.alloc(u16, shape.rows * qd);
        t.kc = try t.a.alloc(u16, t.cap() * kvd);
        t.vc = try t.a.alloc(u16, t.cap() * kvd);
        kit.fill(rng, t.q, 1);
        kit.fill(rng, t.kc, 1);
        kit.fill(rng, t.vc, 2);
        if (fill == .nonfinite) {
            kit.plant(t.q);
            t.vc[kvd + 9] = c.toBf16(std.math.nan(f32));
            t.kc[2 * kvd + 4] = c.toBf16(-std.math.inf(f32));
        }
        const gate = try t.a.alloc(u16, shape.rows * shape.n);
        defer t.a.free(gate);
        @memset(gate, 0x7f80);
        const parts = shape.rows * shape.n * t.maxc();
        t.bufs[0] = try t.rig.input(std.mem.sliceAsBytes(t.q));
        t.bufs[1] = try t.rig.input(std.mem.sliceAsBytes(t.kc));
        t.bufs[2] = try t.rig.input(std.mem.sliceAsBytes(t.vc));
        t.bufs[3] = try t.rig.input(std.mem.sliceAsBytes(gate));
        t.bufs[4] = try t.rig.scratch(parts * HD * 4);
        t.bufs[5] = try t.rig.scratch(parts * 4);
        t.bufs[6] = try t.rig.scratch(parts * 4);
        t.bufs[7] = try t.rig.output(shape.rows * qd * 2);
        return true;
    }

    pub fn run(t: *Attn) !void {
        const s = t.shape;
        const b = t.bufs;
        const scale: f32 = @floatCast(1.0 / @sqrt(@as(f64, HD)));
        const nch = (s.k + s.rows + chunk - 1) / chunk;
        try t.rig.launch(t.part, .{ u(s.n / GQ), u(nch), u(s.rows) }, .{ b[0], b[1], b[2], b[4], b[5], b[6], u(s.k), @as(u32, chunk), u(t.cap()), @as(u32, 0), u(s.n / GQ), u(t.maxc()), scale });
        try t.rig.launch(t.merge, .{ u(s.n), u(s.rows), 1 }, .{ b[4], b[5], b[6], b[3], b[7], u(s.k), @as(u32, chunk), @as(u32, 0), u(s.n), u(t.maxc()) });
    }

    pub fn count(t: *Attn) usize {
        return t.shape.rows * t.shape.n * HD;
    }

    const Kv = struct {
        t: *const Attn,
        kvh: usize,
        pub fn k(kv: Kv, j: usize, e: usize) f64 {
            return val(kv.t.kc[(j * kv.t.shape.n / GQ + kv.kvh) * HD + e]);
        }
        pub fn v(kv: Kv, j: usize, e: usize) f64 {
            return val(kv.t.vc[(j * kv.t.shape.n / GQ + kv.kvh) * HD + e]);
        }
    };

    fn each(t: *Attn, want: []f64, allow: ?[]f64) !void {
        const s = t.shape;
        var q: [HD]f64 = undefined;
        const scale = 1.0 / @sqrt(@as(f64, HD));
        for (0..s.rows) |r| for (0..s.n) |h| {
            for (&q, 0..) |*x, e| x.* = val(t.q[(r * s.n + h) * HD + e]);
            const keys = s.k + r + 1;
            const at = (r * s.n + h) * HD;
            try kit.attention(t.a, &q, keys, Kv{ .t = t, .kvh = h / GQ }, scale, (keys + chunk - 1) / chunk, want[at..][0..HD], if (allow) |al| al[at..][0..HD] else null);
        };
    }

    pub fn reference(t: *Attn, want: []f64, mag: []f64) !void {
        try t.each(want, null);
        for (mag, want) |*m, w| m.* = @abs(w);
    }

    pub fn bounds(t: *Attn, _: []const f64, _: []const f64, allow: []f64) !void {
        const want = try t.a.alloc(f64, allow.len);
        defer t.a.free(want);
        try t.each(want, allow);
    }

    /// The scores and the two weighted sums in `acc` and `order`, exp and the division exact.
    pub fn simulate(t: *Attn, acc: c.Accum, order: g.Order, out: []f64) !void {
        const s = t.shape;
        const scale = 1.0 / @sqrt(@as(f64, HD));
        const most = s.k + s.rows;
        const buf = try t.a.alloc(f64, @max(most, HD));
        defer t.a.free(buf);
        const p = try t.a.alloc(f64, most);
        defer t.a.free(p);
        for (0..s.rows) |r| for (0..s.n) |h| {
            const kv: Kv = .{ .t = t, .kvh = h / GQ };
            const keys = s.k + r + 1;
            var mx: f64 = -std.math.inf(f64);
            for (0..keys) |j| {
                for (buf[0..HD], 0..) |*x, e| x.* = val(t.q[(r * s.n + h) * HD + e]) * kv.k(j, e);
                p[j] = rows.sumIn(acc, order, buf[0..HD]) * scale;
                mx = @max(mx, p[j]);
            }
            for (p[0..keys]) |*x| x.* = @exp(x.* - mx);
            const l = rows.sumIn(acc, order, p[0..keys]);
            for (0..HD) |e| {
                for (buf[0..keys], 0..) |*x, j| x.* = p[j] * kv.v(j, e);
                out[(r * s.n + h) * HD + e] = rows.sumIn(acc, order, buf[0..keys]) / l;
            }
        };
    }
};

const rms_why = "a bf16 output follows the sum of squares as ss^-1/2: a bf16 sum's error is a few output ulps";

/// lfm3_gq6's RMSNorm (eps 1e-5, hidden 3,072): its 256-item row.
pub const Rms = struct {
    a: std.mem.Allocator,
    rig: kit.Rig,
    k: xpu.Kernel,
    m: Mutation,
    r: ?rows.Rows = null,
    bufs: [3]?*anyopaque = undefined,

    fn depth(s: c.Shape) usize {
        return (s.k + 255) / 256 + 4 + 16;
    }

    pub fn spec() c.Spec {
        // a decode row, a verified window, a prompt window
        return .{ .name = "xpu nanbeige43 lfm3_gq6 lfm3_rmsnorm (eps 1e-5)", .accum = .f32, .depth = depth, .ops = 8, .mids = 1, .out = .bf16, .served = &.{ .{ .rows = 1, .n = 3072, .k = 3072 }, .{ .rows = 16, .n = 3072, .k = 3072 }, .{ .rows = 128, .n = 3072, .k = 3072 } }, .sums = .{ .bf16 = 0, .why = rms_why } };
    }

    pub fn init(a: std.mem.Allocator, dev: *kit.Dev, m: Mutation) !Rms {
        return .{ .a = a, .rig = .{ .a = a, .dev = dev }, .k = try dev.kernel(.lfm3_gq6, m, "lfm3_rmsnorm"), .m = m };
    }

    pub fn deinit(t: *Rms) void {
        if (t.r) |r| r.deinit();
        t.k.deinit();
        t.rig.deinit();
    }

    pub fn kernel(t: *Rms) g.Kernel {
        return kit.mark(.{ .spec = spec(), .ctx = t, .vt = &vt }, t.m);
    }
    const vt = g.hooks(Rms);

    pub fn prepare(t: *Rms, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        // 16 values an item: whole 256-item passes up to 4,096
        if (shape.rows == 0 or shape.n != shape.k or shape.k % 256 != 0 or shape.k > 4096) return false;
        if (t.r) |r| r.deinit();
        t.r = null;
        t.rig.reset();
        var r = try rows.Rows.init(t.a, .rms, shape);
        r.eps = 1e-5;
        t.r = r;
        r.fill(fill, seed);
        t.bufs = .{ try t.rig.input(std.mem.sliceAsBytes(r.x)), try t.rig.input(std.mem.sliceAsBytes(r.w)), try t.rig.output(r.outputs() * 2) };
        return true;
    }

    pub fn run(t: *Rms) !void {
        const r = t.r.?;
        try t.rig.launch(t.k, .{ u(r.shape.rows), 1, 1 }, .{ t.bufs[0], t.bufs[1], t.bufs[2], u(r.shape.k), r.eps });
    }

    pub fn count(t: *Rms) usize {
        return t.r.?.outputs();
    }

    pub fn reference(t: *Rms, want: []f64, mag: []f64) !void {
        return t.r.?.reference(want, mag);
    }

    pub fn simulate(t: *Rms, acc: c.Accum, order: g.Order, out: []f64) !void {
        return t.r.?.simulate(acc, order, out);
    }
};

/// lfm3_gq6's SwiGLU over [gate | up] rows: bf16(bf16(silu(gate)) up), a value an item.
pub const Swiglu = struct {
    a: std.mem.Allocator,
    rig: kit.Rig,
    k: xpu.Kernel,
    m: Mutation,
    shape: c.Shape = undefined,
    gate: []u16 = &.{},
    up: []u16 = &.{},
    bufs: [3]?*anyopaque = undefined,

    pub fn spec() c.Spec {
        // an odd count, a decode row and a prompt window of the 10,752-wide MLP
        return .{ .name = "xpu nanbeige43 lfm3_gq6 lfm3_swiglu", .accum = .none, .depth = kit.noSums, .ops = 10, .mids = 1, .out = .bf16, .served = &.{ .{ .rows = 3, .n = 300, .k = 300 }, .{ .rows = 1, .n = 10752, .k = 10752 }, .{ .rows = 37, .n = 10752, .k = 10752 } } };
    }

    pub fn init(a: std.mem.Allocator, dev: *kit.Dev, m: Mutation) !Swiglu {
        return .{ .a = a, .rig = .{ .a = a, .dev = dev }, .k = try dev.kernel(.lfm3_gq6, m, "lfm3_swiglu"), .m = m };
    }

    pub fn deinit(t: *Swiglu) void {
        t.a.free(t.gate);
        t.a.free(t.up);
        t.k.deinit();
        t.rig.deinit();
    }

    pub fn kernel(t: *Swiglu) g.Kernel {
        return kit.mark(.{ .spec = spec(), .ctx = t, .vt = &vt }, t.m);
    }
    const vt = g.hooks(Swiglu);

    pub fn prepare(t: *Swiglu, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n == 0) return false;
        t.rig.reset();
        t.a.free(t.gate);
        t.a.free(t.up);
        t.shape = shape;
        const n = shape.rows * shape.n;
        t.gate = try t.a.alloc(u16, n);
        t.up = try t.a.alloc(u16, n);
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        kit.fill(rng, t.gate, 6);
        kit.fill(rng, t.up, 3);
        if (fill == .nonfinite) {
            kit.plant(t.gate);
            t.up[n / 2] = c.toBf16(std.math.nan(f32));
        }
        t.bufs = .{ try t.rig.input(std.mem.sliceAsBytes(t.gate)), try t.rig.input(std.mem.sliceAsBytes(t.up)), try t.rig.output(n * 2) };
        return true;
    }

    pub fn run(t: *Swiglu) !void {
        const n = t.shape.rows * t.shape.n;
        try t.rig.launch(t.k, .{ u((n + 63) / 64), 1, 1 }, .{ t.bufs[0], t.bufs[1], t.bufs[2], u(n) });
    }

    pub fn count(t: *Swiglu) usize {
        return t.shape.rows * t.shape.n;
    }

    pub fn reference(t: *Swiglu, want: []f64, mag: []f64) !void {
        for (want, mag, t.gate, t.up) |*w, *m, a, b| {
            const x = val(a);
            w.* = x / (1 + @exp(-x)) * val(b);
            m.* = 0;
        }
    }
};
