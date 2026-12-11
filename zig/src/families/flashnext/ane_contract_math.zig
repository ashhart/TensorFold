//! The opt-in ANE share's pack and merge as declared arithmetic: geometries, fixtures, references and planted controls.
const std = @import("std");
const shape = @import("flashnext_memory").shape;

/// Rows a slice (the share's program width); a prompt chunk runs ceil(rows / 128) slices.
pub const width = 128;
/// The prompt buffers' rows bound a chunk: 64 slices of 128.
pub const max_rows = @import("flashnext_memory").prompt.PMAX;

pub const Kind = enum(u1) { pack, merge };
/// A planted fault and the gate it must turn red: NaN flushed (1), an input written (2), the partial slice's pad (3).
pub const Control = enum(u2) { production, nan, input, tail };

/// An admitted shape: hidden H (the pack's plane height), the shared width LD (the merge's row stride), ANE columns C.
pub const Geometry = struct { name: []const u8, hidden: usize, shared: usize, columns: usize };
pub const geometries = [_]Geometry{
    .{ .name = "125B", .hidden = shape.flashnext_125b.hidden, .shared = shape.flashnext_125b.shared_width, .columns = 384 },
    .{ .name = "35B", .hidden = shape.qwen4_35b.hidden, .shared = shape.qwen4_35b.shared_width, .columns = 256 },
};

/// `identical`: the merge on bf16-exact planes, whose bytes must equal pf_act's on the same bf16 gate and up.
pub const Variant = struct { kind: Kind, geometry: Geometry, identical: bool = false };
pub const variants = blk: {
    var out: [3 * geometries.len]Variant = undefined;
    for (geometries, 0..) |geo, i| out[3 * i ..][0..3].* = .{ .{ .kind = .pack, .geometry = geo }, .{ .kind = .merge, .geometry = geo }, .{ .kind = .merge, .geometry = geo, .identical = true } };
    break :blk out;
};
pub const replaced_text = "pf_act (the stock shared-expert activation) on the same bf16 gate and up";

pub fn controlsOf(v: Variant) []const Control {
    return if (v.identical) &.{.production} else &.{ .production, .nan, .input, .tail };
}

pub fn function(kind: Kind) []const u8 {
    return if (kind == .pack) "fnext_ane_pack" else "fnext_ane_merge";
}

pub fn label(buf: []u8, v: Variant, control: Control) []const u8 {
    const g = v.geometry;
    const tail = if (v.identical) " identical inputs vs pf_act" else "";
    return std.fmt.bufPrint(buf, "{s}flashnext ane {s} {s} H{d} LD{d} C{d}{s}{s}{s}", .{ if (control == .production) "" else "control: ", function(v.kind), g.name, g.hidden, g.shared, g.columns, tail, if (control == .production) "" else " planted ", if (control == .production) "" else @tagName(control) }) catch unreachable;
}

/// n x 2^e (e in -10..10) away from fp16 subnormals: the cases assert normal-range conversions only.
fn normal(rng: std.Random, scale: f32) f32 {
    const steps = [_]f32{ 0x1p-10, 0x1p-4, 1, 0x1p4, 0x1p10 };
    const v = rng.floatNorm(f32) * scale * steps[rng.uintLessThan(usize, if (scale > 1) 3 else steps.len)];
    return if (@abs(v) < 0x1p-14) std.math.copysign(@as(f32, 0x1p-14), v) else v;
}

pub fn bfBits(v: f32) u16 {
    const u: u32 = @bitCast(v);
    if (std.math.isNan(v)) return @intCast((u >> 16) | 0x40);
    return @intCast((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}

pub fn bfValue(h: u16) f32 {
    return @bitCast(@as(u32, h) << 16);
}

/// x rounded to bf16 as the kernels' fp32-to-bfloat conversions do (nearest even).
pub fn bf(x: f64) f64 {
    return bfValue(bfBits(@floatCast(x)));
}

pub fn halfValue(h: u16) f32 {
    return @as(f16, @bitCast(h));
}

fn halfBits(v: f32) u16 {
    return @bitCast(@as(f16, @floatCast(v)));
}

/// fp32 results under 2^-126 may flush to zero on the GPU: such an endpoint widens to include zero.
fn flush(v: [2]f64) [2]f64 {
    return .{ if (@abs(v[0]) < 0x1p-126) @min(v[0], 0) else v[0], if (@abs(v[1]) < 0x1p-126) @max(v[1], 0) else v[1] };
}

/// The merge's output interval: fast exp (40 + 2|x| ulps), add, fast division (2.5 ulps), bf16, exact product, bf16.
pub fn mergeRange(g: f64, u: f64) [2]f64 {
    const e = @exp(-g);
    const ee = (40 + 2 * @abs(g)) * 0x1p-23;
    var q = [2]f64{ std.math.inf(f64), -std.math.inf(f64) };
    for ([_]f64{ (1 + e * (1 - ee)) * (1 - 0x1p-24), (1 + e * (1 + ee)) * (1 + 0x1p-24) }) |den| for ([_]f64{ 1 - 2.5 * 0x1p-23, 1 + 2.5 * 0x1p-23 }) |k| {
        q = .{ @min(q[0], g / den * k), @max(q[1], g / den * k) };
    };
    if (g < -80) q = .{ @min(q[0], 0), @max(q[1], 0) }; // fp32 exp overflows near 88.7: the quotient may be -0
    q = flush(q);
    const s = [2]f64{ bf(q[0]), bf(q[1]) };
    const p = flush(.{ @min(s[0] * u, s[1] * u) - 0x1p-149, @max(s[0] * u, s[1] * u) + 0x1p-149 });
    return .{ bf(p[0]), bf(p[1]) };
}

const Edit = struct { from: []const u8, to: []const u8 };
const pack_line = ": float16_t(0.0h);";
const merge_up = "const float u = float(bfloat16_t(PLANES[(uint(C) + i) * 128 + m]));";
fn edits(kind: Kind, control: Control) []const Edit {
    return switch (kind) {
        .pack => switch (control) {
            .production => &.{},
            .nan => &.{.{ .from = "float16_t(float(X[size_t(r) * H + k]))", .to = "float16_t(metal::isnan(float(X[size_t(r) * H + k])) ? 0.0f : float(X[size_t(r) * H + k]))" }},
            .input => &.{ .{ .from = "const device bfloat16_t* X [[buffer(0)]]", .to = "device bfloat16_t* X [[buffer(0)]]" }, .{ .from = pack_line, .to = pack_line ++ "\n  if (k < H && r < bound) X[size_t(r) * H + k] = bfloat16_t(0.0f);" } },
            .tail => &.{.{ .from = pack_line, .to = ": float16_t(1.0h);" }},
        },
        .merge => switch (control) {
            .production => &.{},
            .nan => &.{.{ .from = "const float g = float(bfloat16_t(PLANES[i * 128 + m]));", .to = "const float g = metal::isnan(float(PLANES[i * 128 + m])) ? 0.0f : float(bfloat16_t(PLANES[i * 128 + m]));" }},
            .input => &.{ .{ .from = "const device float16_t* PLANES [[buffer(0)]]", .to = "device float16_t* PLANES [[buffer(0)]]" }, .{ .from = merge_up, .to = merge_up ++ "\n  PLANES[i * 128 + m] = float16_t(0.0h);" } },
            .tail => &.{.{ .from = "if (i >= uint(C) || r >= bound) return;", .to = "if (i >= uint(C)) return;" }},
        },
    };
}

/// The shipped source with one control planted; each edit must match exactly once or the control proves nothing.
pub fn source(a: std.mem.Allocator, text: []const u8, kind: Kind, control: Control) ![]u8 {
    var out = try a.dupe(u8, text);
    errdefer a.free(out);
    for (edits(kind, control)) |e| {
        if (std.mem.count(u8, out, e.from) != 1) return error.ControlNotPlanted;
        const next = try std.mem.replaceOwned(u8, a, out, e.from, e.to);
        a.free(out);
        out = next;
    }
    return out;
}

fn once(text: []const u8, needle: []const u8) !usize {
    if (std.mem.count(u8, text, needle) != 1) return error.NoActSource;
    return std.mem.indexOf(u8, text, needle).?;
}

/// pf_act and its pf_bsilu cut from the stock prompt library, compiled alone as the identical-input baseline.
pub fn actSource(a: std.mem.Allocator, prompt: []const u8) ![]u8 {
    const silu = try once(prompt, "inline float pf_bsilu(");
    const silu_end = std.mem.indexOfScalarPos(u8, prompt, silu, '\n') orelse return error.NoActSource;
    const act = try once(prompt, "[[kernel]] void pf_act(");
    const act_end = std.mem.indexOfPos(u8, prompt, act, "\n}\n") orelse return error.NoActSource;
    return std.mem.concat(a, u8, &.{ "#include <metal_stdlib>\nusing namespace metal;\n", prompt[silu..silu_end], "\n", prompt[act .. act_end + 3] });
}

/// One call's inputs: x bf16 [rows][H] (pack); fp16 planes [slices][2C][128] and ACT's prior bf16 [slices*128][LD].
pub const Fixture = struct {
    variant: Variant,
    rows: usize,
    used: usize,
    x: []u16 = &.{},
    planes: []u16 = &.{},
    act: []u16 = &.{},

    pub fn init(a: std.mem.Allocator, v: Variant, rows: usize, nonfinite: bool, seed: u64) !Fixture {
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const geo = v.geometry;
        const c = geo.columns;
        var f: Fixture = .{ .variant = v, .rows = rows, .used = (rows + width - 1) / width };
        if (v.kind == .pack) {
            f.x = try a.alloc(u16, rows * geo.hidden);
            for (f.x) |*e| e.* = bfBits(normal(rng, 1));
            // 65280 (fp16-exact), 65536 and -65536 (past fp16's 65504: Inf), 2^-14 (fp16's least normal), -0, +0
            @memcpy(f.x[0..6], &[_]u16{ 0x477f, 0x4780, 0xc780, 0x3880, 0x8000, 0x0000 });
            if (nonfinite) @memcpy(f.x[6..9], &[_]u16{ 0x7fc0, 0x7f80, 0xff80 });
            return f;
        }
        f.planes = try a.alloc(u16, f.used * 2 * c * width);
        for (f.planes, 0..) |*e, i| {
            const val = normal(rng, if (i / width % (2 * c) < c) 4 else 2);
            e.* = halfBits(if (v.identical) bfValue(bfBits(val)) else val);
        }
        const top: u16 = if (v.identical) 0x7bf8 else 0x7bff; // 65280 (bf16-exact) or fp16's largest, 65504
        // (gate, up): top x 2^-10, -top x 1, -100 x 1, 20 x -3, 2^-14 x 2^-14
        const edges = [_][2]u16{ .{ top, 0x1400 }, .{ top | 0x8000, 0x3c00 }, .{ 0xd640, 0x3c00 }, .{ 0x4d00, 0xc200 }, .{ 0x0400, 0x0400 } };
        // NaN gate, +Inf gate, -Inf gate (NaN), Inf up, 0 x Inf (NaN), NaN up
        const bad = [_][2]u16{ .{ 0x7e00, 0x3c00 }, .{ 0x7c00, 0x3c00 }, .{ 0xfc00, 0x3c00 }, .{ 0x3c00, 0x7c00 }, .{ 0x0000, 0x7c00 }, .{ 0x3c00, 0x7e00 } };
        for (0..edges.len + bad.len) |i| if (i < edges.len or nonfinite) {
            const e = if (i < edges.len) edges[i] else bad[i - edges.len];
            f.planes[i * width] = e[0];
            f.planes[(c + i) * width] = e[1];
        };
        f.act = try a.alloc(u16, f.used * width * geo.shared);
        for (f.act, 0..) |*e, i| e.* = if (i / geo.shared < rows and i % geo.shared < c) 0xffff else bfBits(normal(rng, 1));
        return f;
    }

    pub fn count(f: Fixture) usize {
        const geo = f.variant.geometry;
        return f.used * width * (if (f.variant.kind == .pack) geo.hidden else geo.shared);
    }

    /// Row r's merge operands at column i: the fp16 gate and up rounded to bf16, as the merge reads them.
    pub fn operands(f: Fixture, r: usize, i: usize) [2]f64 {
        const c = f.variant.geometry.columns;
        const at = r / width * 2 * c * width + r % width;
        return .{ bf(halfValue(f.planes[at + i * width])), bf(halfValue(f.planes[at + (c + i) * width])) };
    }

    fn written(f: Fixture, idx: usize) ?[2]usize {
        const geo = f.variant.geometry;
        const r = idx / geo.shared;
        return if (r < f.rows and idx % geo.shared < geo.columns) .{ r, idx % geo.shared } else null;
    }

    fn expected(f: Fixture, idx: usize) f64 {
        const h = f.variant.geometry.hidden;
        if (f.variant.kind == .pack) {
            const r = idx / (h * width) * width + idx % width;
            return if (r < f.rows) @as(f16, @floatCast(bfValue(f.x[r * h + idx / width % h]))) else 0;
        }
        const at = f.written(idx) orelse return bfValue(f.act[idx]);
        const gu = f.operands(at[0], at[1]);
        return bf(bf(gu[0] / (1 + @exp(-gu[0]))) * gu[1]);
    }

    pub fn reference(f: Fixture, want: []f64, mag: []f64) void {
        for (want, mag, 0..) |*w, *m, idx| {
            w.* = f.expected(idx);
            m.* = @abs(w.*);
        }
    }

    /// The pack and every byte the merge must keep are exact; a merged value may sit anywhere in its interval.
    pub fn allowance(f: Fixture, want: []const f64, allow: []f64) void {
        for (allow, want, 0..) |*l, w, idx| {
            const at = (if (f.variant.kind == .merge) f.written(idx) else null) orelse {
                l.* = 0;
                continue;
            };
            const gu = f.operands(at[0], at[1]);
            const range = mergeRange(gu[0], gu[1]);
            l.* = @max(range[1] - w, w - range[0]);
        }
    }

    /// pf_act's operands for the identical-input baseline: bf16 gate and up [rows][C].
    pub fn actInputs(f: Fixture, gate: []u16, up: []u16) void {
        const c = f.variant.geometry.columns;
        for (0..f.rows) |r| for (0..c) |i| {
            const gu = f.operands(r, i);
            gate[r * c + i] = bfBits(@floatCast(gu[0]));
            up[r * c + i] = bfBits(@floatCast(gu[1]));
        };
    }

    /// The merge's expected ACT: its prior bytes with pf_act's [rows][C] values in columns [0, C).
    pub fn image(f: Fixture, act: []const u16, out: []u16) void {
        const geo = f.variant.geometry;
        @memcpy(out, f.act);
        for (0..f.rows) |r| @memcpy(out[r * geo.shared ..][0..geo.columns], act[r * geo.columns ..][0..geo.columns]);
    }
};
