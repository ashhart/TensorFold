//! Entropy-coded MXFP4 and FP8 weights on Metal under gates 1-4: the row products' bits and the unpacked bytes.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const contract = @import("contract");
const rig_ = @import("rig.zig");
const fp8_ref = @import("dsv41_fp8_ref.zig");
const fp4_ref = @import("dsv41_experts_ref.zig");

const c = contract.spec;
const g = contract.gates;
const weight = tf.entropy_weight;
const ewd = tf.entropy_weight_metal;
const base = "core ewd ";

/// Activation rows, outputs, inputs. Whole releases' tensors, then the shortest strips and lanes.
const mxfp4_shapes = [_]c.Shape{
    .{ .rows = 5, .n = 64, .k = 5120 }, // DeepSeek V4.1 w1's inputs
    .{ .rows = 1, .n = 3072, .k = 3584 }, // Kimi K3 w1
    .{ .rows = 2, .n = 20, .k = 768 }, // a last strip of one block, three groups a lane and block
    .{ .rows = 1, .n = 4, .k = 256 },
};
const fp8_shapes = [_]c.Shape{
    .{ .rows = 5, .n = 64, .k = 5120 }, // DeepSeek V4.1 wkv's inputs
    .{ .rows = 1, .n = 1280, .k = 5120 }, // DeepSeek V4.1 wq_a
    .{ .rows = 2, .n = 96, .k = 8192 }, // the most inputs 8 chains take
    .{ .rows = 2, .n = 64, .k = 9728 }, // Qwen3-4B down_proj's inputs: 16 chains
    .{ .rows = 3, .n = 32, .k = 256 },
};
/// Chains a row, outputs, inputs: an unpacked tensor has no activation rows.
const plain_shapes = [_]c.Shape{
    .{ .rows = 8, .n = 64, .k = 5120 },
    .{ .rows = 8, .n = 3072, .k = 3584 }, // Kimi K3 w1
    .{ .rows = 2, .n = 2880, .k = 2880 }, // a gpt-oss expert's down
    .{ .rows = 16, .n = 66, .k = 9728 },
    .{ .rows = 32, .n = 5, .k = 1024 },
    .{ .rows = 1, .n = 32, .k = 32 },
};

fn mxfp4Depth(s: c.Shape) usize {
    return fp4_ref.depth(s.k);
}

fn none(_: c.Shape) usize {
    return 0;
}

/// The gate a planted fault must fail.
fn gate(ctl: u8) ?g.Gate {
    return switch (ctl) {
        0 => null,
        3 => .sums,
        4 => .repeat,
        else => .shapes,
    };
}

fn at(r: rig_.Ref, extra: usize) ewd.Ref {
    return .{ .buf = r.buf, .off = r.off + extra };
}

/// The coded tensor of `shape`, or null when its rows do not split into these chains and strips.
fn layout(shape: c.Shape, chains: usize) ?weight.Shape {
    const s: weight.Shape = .{ .rows = @intCast(shape.n), .groups = @intCast(shape.k / 32), .chains = @intCast(chains) };
    if (shape.k % 32 != 0) return null;
    s.check() catch return null;
    return s;
}

/// Codes as unevenly drawn as trained weights are: a strip's lanes then refill at different rounds.
fn draw(rng: std.Random, kind: weight.Kind, out: []u8) void {
    for (out) |*b| {
        const r = rng.int(u32);
        if (kind == .mxfp4) {
            const lo = (@as(u32, @ctz(r | 0x80)) + 2) & 7;
            const hi = (@as(u32, @ctz((r >> 8) | 0x80)) + 2) & 7;
            b.* = @intCast(lo | (hi << 4) | ((r >> 24) & 0x88));
            continue;
        }
        const exponent = 12 - @as(u32, @ctz(r | 0x1000));
        const usual = (exponent << 3) | ((r >> 16) & 0x87);
        const code: u8 = @truncate(if (r >> 28 == 0) r >> 16 else usual); // one in 16 is any code at all
        b.* = if ((code & 0x7F) == 0x7F) code ^ 1 else code; // NaN has no code a stream may hold
    }
}

/// The tensor's stream, starts and table on the device; the refill fault may overrun its strip, so it gets spares.
fn upload(rig: *rig_.Rig, plain: weight.Plain, ctl: u8) !ewd.Weights {
    const coded = try weight.encode(rig.a, plain);
    defer coded.deinit(rig.a);
    const s = coded.shape;
    const spare: usize = if (ctl == 1) weight.lanes * (2 + 10 * s.blocks * (s.groups / s.chains)) else 0;
    const words = try rig.a.alloc(u32, coded.words.len + spare);
    defer rig.a.free(words);
    @memset(words, 0);
    @memcpy(words[0..coded.words.len], coded.words);
    return .{
        .kind = plain.kind,
        .shape = s,
        .words = at(try rig.input(std.mem.sliceAsBytes(words)), 0),
        .starts = at(try rig.input(std.mem.sliceAsBytes(coded.starts)), 0),
        .table = at(try rig.input(std.mem.sliceAsBytes(coded.table)), 0),
    };
}

/// One launch an activation row, against the fp32 order in which the plain weights' kernels sum.
pub const Rows = struct {
    a: std.mem.Allocator,
    rig: rig_.Rig,
    kind: weight.Kind,
    ctl: u8,
    name: []const u8,
    pipes: ewd.Pipes,
    shape: c.Shape = undefined,
    fill: g.Fill = .random,
    f: ?fp8_ref.Fp8 = null,
    m: ?fp4_ref.Mats = null,
    x: []u16 = &.{}, // MXFP4's activations; FP8's are in `f`
    w: ewd.Weights = undefined,
    refs: [3]rig_.Ref = undefined, // x, y, FP8's block scales

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, kind: weight.Kind, ctl: u8, name: []const u8) !Rows {
        return .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .kind = kind, .ctl = ctl, .name = name, .pipes = try ewd.Pipes.init(a, device, ctl) };
    }

    pub fn deinit(p: *Rows) void {
        p.drop();
        p.pipes.deinit();
        p.rig.deinit();
    }

    fn drop(p: *Rows) void {
        if (p.f) |f| f.deinit();
        if (p.m) |m| m.deinit();
        p.f = null;
        p.m = null;
        p.a.free(p.x);
        p.x = &.{};
        p.rig.reset();
    }

    pub fn kernel(p: *Rows) g.Kernel {
        const spec: c.Spec = switch (p.kind) {
            .mxfp4 => .{
                .name = p.name,
                .accum = .f32,
                .depth = mxfp4Depth,
                .out = .f32,
                .tiles = .{ .{ .size = 4 }, .{ .size = 16, .step = 4, .min = 4 }, .{ .size = 1024, .step = 256, .min = 256 } },
                .served = &mxfp4_shapes,
            },
            .fp8 => .{
                .name = p.name,
                .accum = .f32,
                .depth = fp8_ref.depth,
                .out = .f32,
                .tiles = .{ .{ .size = 4 }, .{ .size = 64, .step = 32, .min = 32 }, .{ .size = 1024, .step = 256, .min = 256 } },
                .served = &fp8_shapes,
            },
        };
        return .{ .spec = spec, .ctx = p, .vt = &vt, .control = gate(p.ctl) };
    }

    const vt = g.hooks(Rows);

    pub fn prepare(p: *Rows, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        p.drop();
        if (p.kind == .fp8 and shape.n % 32 != 0) return false;
        const s = layout(shape, if (p.kind == .fp8 and shape.k > 8192) 16 else 8) orelse return false;
        ewd.check(p.kind, s) catch return false;
        p.shape = shape;
        p.fill = fill;
        var prng = std.Random.DefaultPrng.init(seed ^ 0x6577);
        const rng = prng.random();
        if (p.kind == .fp8) {
            const f = try fp8_ref.Fp8.init(p.a, shape);
            p.f = f;
            f.fill(fill, seed);
            if (fill != .stress) {
                draw(rng, .fp8, f.codes);
                f.dequant();
            }
            try p.bind(s, f.x, f.codes, f.scales);
            return true;
        }
        const m = try fp4_ref.Mats.init(p.a, 1, shape.n, shape.k);
        p.m = m;
        p.x = try p.a.alloc(u16, shape.rows * shape.k);
        if (fill == .stress) {
            m.stress(rng);
            fp4_ref.stressX(p.x, shape.rows, shape.k, false, rng);
        } else {
            m.fill(rng, false);
            draw(rng, .mxfp4, m.codes);
            fp4_ref.fillX(p.x, rng);
        }
        if (fill == .nonfinite) fp4_ref.plantNonfinite(p.x, shape.rows, shape.k);
        try p.bind(s, p.x, m.codes, m.scales);
        return true;
    }

    fn bind(p: *Rows, s: weight.Shape, x: []const u16, codes: []const u8, scales: []const u8) !void {
        p.w = try upload(&p.rig, .{ .kind = p.kind, .shape = s, .codes = codes, .scales = scales }, p.ctl);
        p.refs[0] = try p.rig.input(std.mem.sliceAsBytes(x));
        p.refs[1] = try p.rig.output(4 * p.count());
        if (p.kind == .fp8) p.refs[2] = try p.rig.input(scales);
    }

    pub fn run(p: *Rows) !void {
        const pass = p.rig.begin();
        const scales: ?ewd.Ref = if (p.kind == .fp8) at(p.refs[2], 0) else null;
        for (0..p.shape.rows) |r| {
            const x = at(p.refs[0], 2 * r * p.shape.k);
            const y = at(p.refs[1], 4 * r * p.shape.n);
            p.pipes.product(pass.e, p.w, x, scales, y) catch |err| return p.rig.cancel(pass, err);
        }
        try p.rig.finish(pass);
    }

    pub fn count(p: *Rows) usize {
        return p.shape.rows * p.shape.n;
    }

    /// Activation row `r` of an MXFP4 product in fp32.
    fn widen(p: *const Rows, r: usize, out: []f32) void {
        for (out, p.x[r * out.len ..][0..out.len]) |*v, h| v.* = c.fromBf16(h);
    }

    pub fn reference(p: *Rows, want: []f64, mag: []f64) !void {
        if (p.f) |f| return f.reference(want, mag, false);
        const m = p.m.?;
        const xv = try p.a.alloc(f32, p.shape.k);
        defer p.a.free(xv);
        for (0..p.shape.rows) |r| {
            p.widen(r, xv);
            for (0..p.shape.n) |j| {
                const d = fp4_ref.dot(m.row(0, j), m.srow(0, j), xv, null, xv.len);
                try fp4_ref.sane(d, xv.len);
                want[r * p.shape.n + j] = d.sum;
                mag[r * p.shape.n + j] = d.mag;
            }
        }
    }

    /// Every output must equal the plain weights' kernel's. Gate 4 keeps the bound its simulated sums are held to.
    pub fn bounds(p: *Rows, _: []const f64, _: []const f64, allow: []f64) !void {
        if (p.fill != .stress) @memset(allow, 0);
    }

    /// Each output as an accumulator leaves it: the closer of a flat chain and 32-term groups, as Fp8.simulate.
    pub fn simulate(p: *Rows, acc: c.Accum, order: g.Order, out: []f64) !void {
        if (p.f) |f| return f.simulate(acc, order, out);
        const m = p.m.?;
        const k = p.shape.k;
        const xv = try p.a.alloc(f32, k);
        defer p.a.free(xv);
        const t = try p.a.alloc(f64, k + k / 32);
        defer p.a.free(t);
        const groups = t[k..];
        for (0..p.shape.rows) |r| {
            p.widen(r, xv);
            for (0..p.shape.n) |j| {
                fp4_ref.terms(m.row(0, j), m.srow(0, j), xv, null, k, t[0..k]);
                var want: f64 = 0;
                for (t[0..k]) |v| want += v;
                for (groups, 0..) |*sum, i| sum.* = contract.rows.sumIn(acc, .sequential, t[32 * i ..][0..32]);
                const whole = contract.rows.sumIn(acc, order, t[0..k]);
                const grouped = contract.rows.sumIn(acc, order, groups);
                const closer = !std.math.isFinite(whole) or @abs(grouped - want) < @abs(whole - want);
                out[r * p.shape.n + j] = if (closer) grouped else whole;
            }
        }
    }
};

/// One launch that writes a tensor's bytes back, against the bytes its stream was coded from.
pub const Unpack = struct {
    a: std.mem.Allocator,
    rig: rig_.Rig,
    kind: weight.Kind,
    ctl: u8,
    name: []const u8,
    pipes: ewd.Pipes,
    plain: []u8 = &.{}, // the codes, then the scales
    w: ewd.Weights = undefined,
    codes: rig_.Ref = undefined,
    scales: ?rig_.Ref = null, // MXFP4's; FP8's are not in its stream
    msg: [200]u8 = undefined,

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, kind: weight.Kind, ctl: u8, name: []const u8) !Unpack {
        return .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .kind = kind, .ctl = ctl, .name = name, .pipes = try ewd.Pipes.init(a, device, ctl) };
    }

    pub fn deinit(p: *Unpack) void {
        p.a.free(p.plain);
        p.pipes.deinit();
        p.rig.deinit();
    }

    pub fn kernel(p: *Unpack) g.Kernel {
        const spec: c.Spec = .{ .name = p.name, .accum = .none, .depth = none, .out = .raw, .nan = .{ .stated = "every byte is the checkpoint's" }, .served = &plain_shapes };
        return .{ .spec = spec, .ctx = p, .vt = &vt, .control = gate(p.ctl) };
    }

    const vt = g.hooks(Unpack);

    pub fn prepare(p: *Unpack, shape: c.Shape, _: g.Fill, seed: u64) !bool {
        p.a.free(p.plain);
        p.plain = &.{};
        p.rig.reset();
        const s = layout(shape, shape.rows) orelse return false;
        const groups = shape.n * (shape.k / 32);
        const scales: usize = if (p.kind == .mxfp4) groups else (shape.n + 31) / 32 * (shape.k / 32);
        const codes = groups * p.kind.groupBytes();
        p.plain = try p.a.alloc(u8, codes + scales);
        var prng = std.Random.DefaultPrng.init(seed ^ 0x756e);
        const rng = prng.random();
        draw(rng, p.kind, p.plain[0..codes]);
        for (p.plain[codes..]) |*v| v.* = if (rng.uintLessThan(u8, 16) == 0) rng.uintLessThan(u8, 241) else 116 + rng.uintLessThan(u8, 4);
        p.w = try upload(&p.rig, .{ .kind = p.kind, .shape = s, .codes = p.plain[0..codes], .scales = p.plain[codes..] }, p.ctl);
        p.codes = try p.rig.output(codes);
        p.scales = if (p.kind == .mxfp4) try p.rig.output(scales) else null;
        return true;
    }

    pub fn run(p: *Unpack) !void {
        const pass = p.rig.begin();
        const scales: ?ewd.Ref = if (p.scales) |r| at(r, 0) else null;
        p.pipes.unpack(pass.e, p.w, at(p.codes, 0), scales) catch |err| return p.rig.cancel(pass, err);
        try p.rig.finish(pass);
    }

    pub fn count(p: *Unpack) usize {
        return p.plain.len;
    }

    pub fn reference(_: *Unpack, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }

    pub fn check(p: *Unpack, _: g.Gate) !?[]const u8 {
        const got = try p.rig.outputBytes();
        const i = std.mem.indexOfDiff(u8, got, p.plain[0..got.len]) orelse return null;
        return try std.fmt.bufPrint(&p.msg, "byte {d} of {d} is 0x{x} where the checkpoint has 0x{x}", .{ i, got.len, got[i], p.plain[i] });
    }
};

pub const Suite = struct {
    a: std.mem.Allocator,
    rows: std.ArrayList(*Rows) = .empty,
    plain: std.ArrayList(*Unpack) = .empty,

    const Entry = struct { kind: weight.Kind, ctl: u8 = 0, name: []const u8 };
    const products = [_]Entry{
        .{ .kind = .mxfp4, .name = base ++ "tf_ewd_mxfp4_rows" },
        .{ .kind = .fp8, .name = base ++ "tf_ewd_fp8_rows" },
        .{ .kind = .mxfp4, .ctl = 1, .name = base ++ "control: mxfp4 lanes refill from one word" },
        .{ .kind = .fp8, .ctl = 1, .name = base ++ "control: fp8 lanes refill from one word" },
        .{ .kind = .mxfp4, .ctl = 2, .name = base ++ "control: mxfp4 signs one byte off" },
        .{ .kind = .fp8, .ctl = 2, .name = base ++ "control: fp8 signs and mantissas eight codes off" },
        .{ .kind = .mxfp4, .ctl = 3, .name = base ++ "control: mxfp4 sums rounded to fp16" },
        .{ .kind = .fp8, .ctl = 3, .name = base ++ "control: fp8 sums rounded to fp16" },
        .{ .kind = .mxfp4, .ctl = 4, .name = base ++ "control: mxfp4 rows write past their output" },
        .{ .kind = .fp8, .ctl = 4, .name = base ++ "control: fp8 rows write past their output" },
    };
    const copies = [_]Entry{
        .{ .kind = .mxfp4, .name = base ++ "tf_ewd_mxfp4_unpack" },
        .{ .kind = .fp8, .name = base ++ "tf_ewd_fp8_unpack" },
        .{ .kind = .mxfp4, .ctl = 1, .name = base ++ "control: mxfp4 bytes, lanes refill from one word" },
        .{ .kind = .fp8, .ctl = 4, .name = base ++ "control: fp8 bytes past their output" },
    };

    pub fn create(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, kernels: *std.ArrayList(g.Kernel), only: ?[]const u8) !*Suite {
        const s = try a.create(Suite);
        s.* = .{ .a = a };
        errdefer s.destroy(); // a later control's failure frees the probes already registered
        for (products) |entry| if (wanted(entry, only)) try add(Rows, a, device, queue, &s.rows, kernels, entry);
        for (copies) |entry| if (wanted(entry, only)) try add(Unpack, a, device, queue, &s.plain, kernels, entry);
        return s;
    }

    fn wanted(entry: Entry, only: ?[]const u8) bool {
        return if (only) |text| std.mem.indexOf(u8, entry.name, text) != null else true;
    }

    fn add(comptime P: type, a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, probes: *std.ArrayList(*P), kernels: *std.ArrayList(g.Kernel), entry: Entry) !void {
        const p = try a.create(P);
        errdefer a.destroy(p);
        p.* = try P.init(a, device, queue, entry.kind, entry.ctl, entry.name);
        errdefer p.deinit();
        try contract.register(a, probes, kernels, p, p.kernel());
    }

    pub fn destroy(s: *Suite) void {
        for (s.rows.items) |p| {
            p.deinit();
            s.a.destroy(p);
        }
        for (s.plain.items) |p| {
            p.deinit();
            s.a.destroy(p);
        }
        s.rows.deinit(s.a);
        s.plain.deinit(s.a);
        s.a.destroy(s);
    }
};
