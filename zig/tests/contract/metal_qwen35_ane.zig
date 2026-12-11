//! Qwen3.5-2B's Neural Engine share kernels (qwen3_5/ane_share.metal) under the contract on Metal.
const std = @import("std");
const mtl = @import("metal");
const contract = @import("contract");
const sources = @import("kernel_sources");
const rig_ = @import("rig.zig");

const c = contract.spec;
const g = contract.gates;

/// The share's two kernels; a spec name's last word is its MSL symbol for launchOf.
pub const Which = enum { pack, merge };

fn noSums(_: c.Shape) usize {
    return 0;
}

pub fn name(w: Which) []const u8 {
    return switch (w) {
        .pack => "qwen35 ane pack qwen35_ane_pack",
        .merge => "qwen35 ane merge qwen35_ane_merge",
    };
}

pub fn symbol(w: Which) []const u8 {
    return switch (w) {
        .pack => "qwen35_ane_pack",
        .merge => "qwen35_ane_merge",
    };
}

/// A chunk slab's rows: the plane's width and the scratch row count the engine encodes.
const width = 128;
/// Qwen3.5-2B's hidden and intermediate sizes, the only calls the engine makes.
const hidden = 2048;
const inter = 6144;
/// The merge's fp32 roundings after its (nil) sums: exp, its +1, the divide, the product.
const merge_ops: f64 = 4;

/// Shape rows are the call's rows, n the plane height or the intermediate width, k the column split (pack: none).
pub fn spec(w: Which) c.Spec {
    return switch (w) {
        .pack => .{
            .name = name(w),
            .accum = .none,
            .depth = noSums,
            .out = .f16,
            .tiles = .{ .{ .size = width, .step = 1, .min = 1 }, .{}, .{} },
            .served = &.{.{ .rows = width, .n = hidden, .k = 1 }},
        },
        .merge => .{
            .name = name(w),
            .accum = .none,
            .depth = noSums,
            .ops = merge_ops,
            .out = .bf16,
            .tiles = .{ .{ .size = width, .step = 1, .min = 1 }, .{}, .{} },
            .served = &.{ .{ .rows = width, .n = inter, .k = 2048 }, .{ .rows = width, .n = inter, .k = 4096 }, .{ .rows = width, .n = inter, .k = 5632 } },
        },
    };
}

/// One planted fault a kernel: the pack writes only zeros, the merge drops the sigmoid.
pub const Mutation = enum {
    none,
    pack_zero,
    merge_no_sigmoid,

    pub fn name(m: Mutation) []const u8 {
        return switch (m) {
            .none => "",
            .pack_zero => "control: qwen35 ane pack writes zeros",
            .merge_no_sigmoid => "control: qwen35 ane merge multiplies gate by up without the sigmoid",
        };
    }

    /// The gate that must go red.
    pub fn gate(m: Mutation) ?g.Gate {
        return switch (m) {
            .none => null,
            else => .shapes,
        };
    }

    /// Which kernel a mutation edits; other kernels skip it.
    pub fn forWhich(m: Mutation, w: Which) bool {
        return switch (m) {
            .none => true,
            .pack_zero => w == .pack,
            .merge_no_sigmoid => w == .merge,
        };
    }

    const Edit = struct { from: []const u8, to: []const u8 };

    fn edit(m: Mutation) Edit {
        return switch (m) {
            .none => unreachable,
            .pack_zero => .{ .from = "Y[k * 128 + m] = (k < H && r < bound) ? float16_t(float(X[r * H + k])) : float16_t(0.0h);", .to = "Y[k * 128 + m] = float16_t(0.0h);" },
            .merge_no_sigmoid => .{ .from = "ACT[m * n + i] = bfloat16_t(g / (1.0f + metal::exp(-g)) * u);", .to = "ACT[m * n + i] = bfloat16_t(g * u);" },
        };
    }

    /// ane_share.metal's text for the kernel under test; a control's one edit must change it, or it proves nothing.
    pub fn text(m: Mutation, a: std.mem.Allocator) ![]const u8 {
        if (m == .none) return sources.qwen35.ane_share;
        const e = m.edit();
        if (std.mem.indexOf(u8, sources.qwen35.ane_share, e.from) == null) return error.ControlEditMissing;
        return std.mem.replaceOwned(u8, a, sources.qwen35.ane_share, e.from, e.to);
    }
};

/// Both kernels' probes; the merge reads the pack's [2C][128] plane layout and the GPU's packed tail slices.
pub const Probe = struct {
    a: std.mem.Allocator,
    rig: rig_.Rig,
    which: Which,
    p: mtl.Pipeline,
    shape: c.Shape = undefined,
    xh: []u16 = &.{},
    ph: []u16 = &.{},
    gh: []u16 = &.{},
    uh: []u16 = &.{},
    x: rig_.Ref = undefined,
    planes: rig_.Ref = undefined,
    gate: rig_.Ref = undefined,
    up: rig_.Ref = undefined,
    out: rig_.Ref = undefined,

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, w: Which, m: Mutation) !Probe {
        const text = try m.text(a);
        defer if (m != .none) a.free(text);
        return .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .which = w, .p = try rig_.pipeline(device, text, symbol(w)) };
    }

    pub fn deinit(t: *Probe) void {
        t.drop();
        t.rig.deinit();
        t.p.deinit();
    }

    fn drop(t: *Probe) void {
        for ([_]*[]u16{ &t.xh, &t.ph, &t.gh, &t.uh }) |s| {
            t.a.free(s.*);
            s.* = &.{};
        }
        t.rig.reset();
    }

    pub fn kernel(t: *Probe, m: Mutation) g.Kernel {
        var s = spec(t.which);
        if (m != .none) s.name = m.name();
        return .{ .spec = s, .ctx = t, .vt = &vt, .control = m.gate() };
    }

    const vt = g.hooks(Probe);

    /// Eighths in [-8, 8): exact in bf16 and f16, so the pack's conversion is lossless and silu's range is tame.
    fn fillWords(words: []u16, comptime half: bool, seed: u64) void {
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        for (words) |*w| {
            const v = @as(f32, @floatFromInt(rng.uintLessThan(u32, 128))) / 8 - 8;
            w.* = if (half) @bitCast(@as(f16, @floatCast(v))) else c.toBf16(v);
        }
    }

    pub fn prepare(t: *Probe, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        t.drop();
        if (shape.rows == 0 or shape.rows > width or shape.n == 0) return false;
        t.shape = shape;
        switch (t.which) {
            .pack => {
                const h = shape.n;
                t.xh = try t.a.alloc(u16, shape.rows * h);
                fillWords(t.xh, false, seed);
                if (fill == .nonfinite) {
                    const at = [_][2]usize{ .{ 0, h / 3 }, .{ 1, h / 2 }, .{ 2, h - 1 }, .{ 3, 0 }, .{ 3, h - 1 } };
                    const put = [_]u16{ 0x7fc1, 0x7f80, 0xff80, 0x7f80, 0xff80 };
                    for (at, put) |p, v| {
                        if (p[0] < shape.rows) t.xh[p[0] * h + p[1]] = v;
                    }
                }
                t.x = try t.rig.input(std.mem.sliceAsBytes(t.xh));
                t.out = try t.rig.output(h * width * 2);
            },
            .merge => {
                const cols = shape.k;
                const n = shape.n;
                if (cols == 0 or cols >= n) return false;
                const w = n - cols;
                t.ph = try t.a.alloc(u16, 2 * cols * width);
                t.gh = try t.a.alloc(u16, shape.rows * w);
                t.uh = try t.a.alloc(u16, shape.rows * w);
                fillWords(t.ph, true, seed);
                fillWords(t.gh, false, seed ^ 0x9e37);
                fillWords(t.uh, false, seed ^ 0x51ab);
                if (fill == .nonfinite) {
                    t.ph[0 * width + 0] = 0x7e01;
                    t.ph[(cols + 1) * width + 1] = 0x7c00;
                    t.ph[(cols + 2) * width + 2] = 0xfc00;
                    t.gh[0 * w + 0] = 0x7f80;
                    if (shape.rows > 1) t.uh[1 * w + 1] = 0xff80;
                    if (shape.rows > 2) t.uh[2 * w + 2] = 0x7f80;
                }
                t.planes = try t.rig.input(std.mem.sliceAsBytes(t.ph));
                t.gate = try t.rig.input(std.mem.sliceAsBytes(t.gh));
                t.up = try t.rig.input(std.mem.sliceAsBytes(t.uh));
                t.out = try t.rig.output(shape.rows * n * 2);
            },
        }
        return true;
    }

    pub fn run(t: *Probe) !void {
        const s = t.shape;
        const pass = t.rig.begin();
        const e = pass.e;
        e.setPipeline(t.p);
        switch (t.which) {
            .pack => {
                e.setBuffer(t.x.buf, t.x.off, 0);
                e.setBuffer(t.out.buf, t.out.off, 1);
                e.setValue(@as(i32, 0), 2);
                e.setValue(@as(i32, @intCast(s.rows)), 3);
                e.setValue(@as(u32, @intCast(s.n)), 4);
                e.dispatchThreads(mtl.Size.of(width, s.n, 1), mtl.Size.of(width, 1, 1));
            },
            .merge => {
                e.setBuffer(t.planes.buf, t.planes.off, 0);
                e.setBuffer(t.gate.buf, t.gate.off, 1);
                e.setBuffer(t.up.buf, t.up.off, 2);
                e.setBuffer(t.out.buf, t.out.off, 3);
                e.setValue(@as(i32, @intCast(s.k)), 4);
                e.setValue(@as(i32, @intCast(s.n)), 5);
                e.dispatchThreads(mtl.Size.of(s.n, s.rows, 1), mtl.Size.of(256, 1, 1));
            },
        }
        try t.rig.finish(pass);
    }

    pub fn count(t: *Probe) usize {
        return switch (t.which) {
            .pack => t.shape.n * width,
            .merge => t.shape.rows * t.shape.n,
        };
    }

    /// silu(g)*u in float64; the pack's reference is its f16 conversion (overflowing bf16 inputs go infinite).
    pub fn reference(t: *Probe, want: []f64, mag: []f64) !void {
        const s = t.shape;
        switch (t.which) {
            .pack => {
                const h = s.n;
                for (0..h) |k| for (0..width) |m| {
                    const v: f64 = if (m < s.rows) @floatCast(@as(f16, @floatCast(c.fromBf16(t.xh[m * h + k])))) else 0;
                    want[k * width + m] = v;
                    mag[k * width + m] = @abs(v);
                };
            },
            .merge => {
                const cols = s.k;
                const n = s.n;
                const w = n - cols;
                for (0..s.rows) |m| for (0..n) |i| {
                    var gv: f64 = undefined;
                    var uv: f64 = undefined;
                    if (i < cols) {
                        gv = @as(f16, @bitCast(t.ph[i * width + m]));
                        uv = @as(f16, @bitCast(t.ph[(cols + i) * width + m]));
                    } else {
                        const j = i - cols;
                        gv = c.fromBf16(t.gh[m * w + j]);
                        uv = c.fromBf16(t.uh[m * w + j]);
                    }
                    const v = gv / (1.0 + @exp(-gv)) * uv;
                    want[m * n + i] = v;
                    mag[m * n + i] = @abs(v);
                };
            },
        }
    }
};

/// Both kernels and their planted controls, honouring `--only` on each registration's name.
pub fn collect(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, only: ?[]const u8, kernels: *std.ArrayList(g.Kernel), probes: *std.ArrayList(*Probe)) !void {
    for ([_]Which{ .pack, .merge }) |w| {
        for ([_]Mutation{ .none, switch (w) {
            .pack => .pack_zero,
            .merge => .merge_no_sigmoid,
        } }) |m| {
            if (!m.forWhich(w)) continue;
            const label = if (m == .none) name(w) else m.name();
            if (only) |filter| if (std.mem.indexOf(u8, label, filter) == null) continue;
            const p = try a.create(Probe);
            errdefer a.destroy(p);
            p.* = try Probe.init(a, device, queue, w, m);
            errdefer p.deinit();
            try contract.register(a, probes, kernels, p, p.kernel(m));
        }
    }
}
