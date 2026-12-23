//! Qwen-Image's and Ideogram 4.6's NVFP4 activation kernels (common/image_parts.cuh) against a host reference.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const check = @import("check.zig");
const images = @import("diffusion_cuda").images;

const bfr = core.bf16_round;

const rows = 200; // two 128-row scale blocks, the second partial
const rows_pad = 256; // rows 200..255: the padded tail
const width = 4096;
const n_cb = width / 64;
const q_bytes = rows_pad * width / 2;
const s_bytes = rows_pad / 128 * n_cb * 512;
/// The fused kernels' previous-step amax: below the data's, so the largest blocks clamp at 448 and saturate.
const prev_amax: f32 = 600;
const w_t_scale: f32 = 0.375;

const Family = struct { image: []const u8, quant: [:0]const u8, swiglu: [:0]const u8, threads: u32 };
const families = [_]Family{
    .{ .image = images.qwen_image_nvfp4, .quant = "tf_qi_quant_nvfp4", .swiglu = "tf_qi_swiglu_nvfp4", .threads = 128 },
    .{ .image = images.ideogram46_nvfp4, .quant = "tf_id46_quant_nvfp4", .swiglu = "tf_id46_swiglu_nvfp4", .threads = 256 },
};

/// fp32 in [2^-6, 448] to e4m3 by nearest, ties to even (all such values are normal e4m3).
fn e4m3(x: f32) u8 {
    const u: u32 = @bitCast(x);
    const r = (u +% 0x7ffff +% ((u >> 20) & 1)) >> 20; // fp32 exponent and 3 mantissa bits, the carry included
    return @intCast((((r >> 3) + 7 - 127) << 3) | (r & 7));
}

fn e4m3Value(b: u8) f32 {
    return std.math.ldexp(1 + @as(f32, @floatFromInt(b & 7)) / 8, @as(i32, b >> 3) - 7);
}

/// fp32 to e2m1 by nearest, ties to the even code, saturating at 6; the sign bit is kept.
fn e2m1(x: f32) u8 {
    const levels = [8]f32{ 0, 0.5, 1, 1.5, 2, 3, 4, 6 };
    const m = @abs(x);
    var code: u8 = 7;
    for (0..7) |i| if (m < levels[i + 1]) {
        const mid = (levels[i] + levels[i + 1]) / 2;
        code = @intCast(if (m > mid or (m == mid and i % 2 == 1)) i + 1 else i);
        break;
    };
    return code | @as(u8, @intCast((@as(u32, @bitCast(x)) >> 31) << 3));
}

const Block = struct { codes: [8]u8, scale: u8, bmax: f32 };

/// One 16-value group as the kernels quantize it: e4m3 scale of bmax / (6 t_s), codes of v / (t_s scale).
fn block(v: []const f32, t_s: f32) Block {
    var bmax: f32 = 0;
    for (v) |x| bmax = @max(bmax, @abs(x));
    const scale = e4m3(@min(@max(bmax * (1.0 / (6.0 * t_s)), 0.015625), 448.0));
    const recip: f32 = 1.0 / (t_s * e4m3Value(scale));
    var out: Block = .{ .codes = undefined, .scale = scale, .bmax = bmax };
    for (&out.codes, 0..) |*c, p| c.* = e2m1(v[2 * p] * recip) | (e2m1(v[2 * p + 1] * recip) << 4);
    return out;
}

const Want = struct { q: []u8, s: []u8, amax: f32, clamped_hi: usize, clamped_lo: usize };

/// Codes [rows_pad, width / 2] and SWIZZLE_32_4_4 scales of `v` [rows, width]; padded rows as `zero` (or v = 0).
fn want(gpa: std.mem.Allocator, v: []const f32, t_s: f32, zero_pad: bool) !Want {
    var w: Want = .{ .q = try gpa.alloc(u8, q_bytes), .s = try gpa.alloc(u8, s_bytes), .amax = 0, .clamped_hi = 0, .clamped_lo = 0 };
    const zeros: [16]f32 = @splat(0);
    for (0..rows_pad) |r| for (0..width / 16) |grp| {
        var b = block(if (r < rows) v[r * width + grp * 16 ..][0..16] else &zeros, t_s);
        if (r >= rows and zero_pad) b = .{ .codes = @splat(0), .scale = 0, .bmax = 0 };
        if (r < rows) {
            w.amax = @max(w.amax, b.bmax);
            w.clamped_hi += @intFromBool(b.scale == 0x7e);
            w.clamped_lo += @intFromBool(b.scale == 0x08);
        }
        @memcpy(w.q[r * (width / 2) + grp * 8 ..][0..8], &b.codes);
        const cb = grp / 4;
        w.s[((r >> 7) * n_cb + cb) * 512 + (r & 31) * 16 + ((r >> 5) & 3) * 4 + grp % 4] = b.scale;
    };
    return w;
}

pub fn run(gpu: check.Gpu) !void {
    if (!images.available) return error.BuiltWithoutKernels;
    const sm = try gpu.ctx.capability();
    if (sm < 120) return check.pass("image-nvfp4: skipped, sm_{d} has no sm_120a/121a image", .{sm});
    const gpa = gpu.gpa;
    // gate >= 20, so silu(gate) == gate in fp32 and v = bf16(gate * up) exactly; up spans 2^-14..2^3 per group
    var prng = std.Random.DefaultPrng.init(6939);
    const rng = prng.random();
    const gu = try gpa.alloc(u16, rows * 2 * width);
    defer gpa.free(gu);
    const xs = try gpa.alloc(u16, rows * width);
    defer gpa.free(xs);
    const v = try gpa.alloc(f32, rows * width);
    defer gpa.free(v);
    for (0..rows) |r| for (0..width / 16) |grp| {
        const e: i32 = if (grp % 16 == 5) -200 else rng.intRangeAtMost(i32, -14, 3);
        for (grp * 16..grp * 16 + 16) |c| {
            const gate = bfr.round32(20 + 40 * rng.float(f32));
            const sign: f32 = if (rng.boolean()) -1 else 1;
            const up = if (e == -200 or rng.uintLessThan(u32, 32) == 0) 0 else bfr.round32(sign * std.math.ldexp(1 + rng.float(f32), e));
            gu[r * 2 * width + c] = bfr.bits(gate);
            gu[r * 2 * width + width + c] = bfr.bits(up);
            v[r * width + c] = bfr.round32(gate * up);
            xs[r * width + c] = bfr.bits(v[r * width + c]);
        }
    };
    var s = try cuda.Stream.init(gpu.d, false);
    defer s.deinit();
    var d_gu = try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(gu));
    defer d_gu.free();
    var d_x = try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(xs));
    defer d_x.free();
    var d_q = try cuda.DeviceBuffer.alloc(gpu.d, q_bytes);
    defer d_q.free();
    var d_s = try cuda.DeviceBuffer.alloc(gpu.d, s_bytes);
    defer d_s.free();
    var d_w = try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.asBytes(&w_t_scale));
    defer d_w.free();
    var d_f = try cuda.DeviceBuffer.alloc(gpu.d, 16); // amax in, t_scale, alpha, amax out
    defer d_f.free();
    const f = d_f.ptr;
    for (families) |fam| {
        var mod = try cuda.Module.load(gpu.d, fam.image);
        defer mod.unload();
        inline for (.{ false, true }) |fused| {
            const what = if (fused) fam.swiglu else fam.quant;
            const t_s: f32 = if (fused) @max(1.25 * prev_amax / 2688.0, 1e-12) else @max(prev_amax / 2688.0, 1e-12);
            const w = try want(gpa, v, t_s, fused);
            defer gpa.free(w.q);
            defer gpa.free(w.s);
            try gpu.d.check(gpu.d.api.cuMemsetD8Async(d_q.ptr, 0xa5, q_bytes, s.handle), "memset");
            try gpu.d.check(gpu.d.api.cuMemsetD8Async(d_s.ptr, 0xa5, s_bytes, s.handle), "memset");
            try gpu.d.check(gpu.d.api.cuMemsetD32Async(f, 0xffffffff, 4, s.handle), "memset");
            try gpu.d.check(gpu.d.api.cuMemsetD32Async(f, @bitCast(prev_amax), 1, s.handle), "memset");
            if (fused) try gpu.d.check(gpu.d.api.cuMemsetD32Async(f + 12, 0, 1, s.handle), "memset");
            var a: cuda.Args = .{};
            a.add(if (fused) d_gu.ptr else d_x.ptr);
            a.add(f);
            a.add(d_w.ptr);
            a.add(d_q.ptr);
            a.add(d_s.ptr);
            if (!fused) a.add(f + 4);
            a.add(f + 8);
            a.add(f + 12);
            a.add(@as(c_int, rows));
            a.add(@as(c_int, width));
            if (!fused) a.add(@as(c_int, rows_pad));
            const cfg: cuda.launch.Config = if (fused)
                .{ .grid = .{ .x = rows_pad, .y = width / 16 / fam.threads }, .block = .{ .x = fam.threads } }
            else
                .{ .grid = .{ .x = rows_pad / 32, .y = n_cb }, .block = .{ .x = 128 } };
            try cuda.launch.launch(try mod.function(what), cfg, s, &a);
            try s.synchronize();
            const q = try check.download(gpu, d_q);
            defer gpa.free(q);
            const sc = try check.download(gpu, d_s);
            defer gpa.free(sc);
            var out: [4]u32 = undefined;
            try d_f.download(0, std.mem.sliceAsBytes(&out));
            var buf: [96]u8 = undefined;
            try check.sameBytes(try std.fmt.bufPrint(&buf, "{s} codes", .{what}), q, w.q);
            try check.sameBytes(try std.fmt.bufPrint(&buf, "{s} scales", .{what}), sc, w.s);
            try check.expect(out[2] == @as(u32, @bitCast(t_s * w_t_scale)), "{s}: alpha {x}, expected {x}", .{ what, out[2], @as(u32, @bitCast(t_s * w_t_scale)) });
            const amax_out: u32 = if (fused) @bitCast(w.amax) else 0; // the fused kernels' row amax, quant's reset
            try check.expect(out[3] == amax_out, "{s}: amax out {x}, expected {x}", .{ what, out[3], amax_out });
            if (!fused) try check.expect(out[1] == @as(u32, @bitCast(t_s)), "{s}: t_scale {x}", .{ what, out[1] });
            try check.expect(w.clamped_hi > 0 and w.clamped_lo > 0, "{s}: the data reach no clamp", .{what});
            check.pass("image-nvfp4 {s}: {d} rows (+{d} padded) x {d}: codes, swizzled scales, alpha and amax == host; {d} scales clamped at 448, {d} at 2^-6", .{ what, rows, rows_pad - rows, width, w.clamped_hi, w.clamped_lo });
        }
    }
}
