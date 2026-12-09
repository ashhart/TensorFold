//! Contract suite for Qwen4 Metal 4 DFlash2 OTF-Q8 and NAX Q6 kernels (Gates 1-4 + planted red controls).
const std = @import("std");
const mtl = @import("metal");
const ct = @import("contract");
const family = @import("qwen4").family;
const rig = @import("rig.zig");
const cases = @import("metal_qwen4_dflash2_nax_cases.zig");

const g = ct.gates;
const spec = ct.spec;
const rows_mod = ct.rows;
const nax_mod = family.metal_dflash2_nax;

const QArgs = cases.QArgs;
const ProjVariant = enum { gemv_r1, gemv_r4, gemv_r8, gemv_r4_eq, gemv_r8_eq, ksplit_r1, ksplit_r4, ksplit_r8, ksplit_r8_eq };
const ProjControl = enum { production, bad_nan, bad_inf, bad_repeat };

fn depthK(s: spec.Shape) usize {
    return s.k;
}

const gemv_r1_shapes = [_]spec.Shape{ .{ .rows = 1, .n = 64, .k = 256 }, .{ .rows = 1, .n = 128, .k = 512 } };
const gemv_r4_shapes = [_]spec.Shape{ .{ .rows = 4, .n = 64, .k = 256 }, .{ .rows = 3, .n = 128, .k = 512 } };
const gemv_r8_shapes = [_]spec.Shape{ .{ .rows = 8, .n = 64, .k = 256 }, .{ .rows = 5, .n = 128, .k = 512 } };
const eq_shapes = [_]spec.Shape{ .{ .rows = 1, .n = 64, .k = 256 }, .{ .rows = 5, .n = 70, .k = 512 }, .{ .rows = 8, .n = 96, .k = 512 } };
const ksplit_r1_shapes = [_]spec.Shape{ .{ .rows = 1, .n = 64, .k = 256 }, .{ .rows = 1, .n = 128, .k = 1024 } };
const ksplit_r4_shapes = [_]spec.Shape{ .{ .rows = 4, .n = 64, .k = 512 }, .{ .rows = 3, .n = 128, .k = 1024 } };
const ksplit_r8_shapes = [_]spec.Shape{ .{ .rows = 8, .n = 64, .k = 512 }, .{ .rows = 5, .n = 128, .k = 1024 } };

fn q8SourceFor(a: std.mem.Allocator, control: ProjControl) ![]u8 {
    const base = nax_mod.q8_source;
    return switch (control) {
        .production => a.dupe(u8, base),
        .bad_nan => cases.replaceMust(
            a,
            base,
            "  const float sc = has_nan ? NAN : (has_inf ? INFINITY : (am > 0.0f ? (am / 127.0f) : 0.0f));\n" ++
                "  const float inv = (!has_nan && !has_inf && am > 0.0f) ? (127.0f / am) : 0.0f;\n" ++
                "  const int q0 = has_nan ? 1 : (has_inf ? (isinf(w0) ? (w0 > 0.0f ? 127 : -127) : 0) : int(clamp(rint(w0 * inv), -127.0f, 127.0f)));\n" ++
                "  const int q1 = has_nan ? 1 : (has_inf ? (isinf(w1) ? (w1 > 0.0f ? 127 : -127) : 0) : int(clamp(rint(w1 * inv), -127.0f, 127.0f)));",
            "  const float sc = am > 0.0f ? (am / 127.0f) : 0.0f;\n" ++
                "  const float inv = am > 0.0f ? (127.0f / am) : 0.0f;\n" ++
                "  const int q0 = int(clamp(rint(w0 * inv), -127.0f, 127.0f));\n" ++
                "  const int q1 = int(clamp(rint(w1 * inv), -127.0f, 127.0f));",
        ),
        .bad_inf => cases.replaceMust(a, base, "return (isinf(s) && d == 0.0f && !any(w0 != 0.0f) && !any(w1 != 0.0f)) ? 0.0f : (d * s);", "return d * s;"),
        .bad_repeat => cases.replaceMust(a, base, "if (lane == 0u && r < active) Y[ulong(base_r + r) * a.ldy + a.col_off + j] = bfloat(v);", "if (lane == 0u && r < active) Y[ulong(base_r + r) * a.ldy + a.col_off + j] = bfloat(v + float(a.pad0));"),
    };
}

fn encodeLinearR1(e: mtl.ComputeEncoder, pipe: mtl.Pipeline, x_ref: rig.Ref, wq_ref: rig.Ref, sc_ref: rig.Ref, y_ref: rig.Ref, s: spec.Shape, is_ks: bool, pad0: u32) void {
    e.setPipeline(pipe);
    for (0..s.rows) |r| {
        const args: QArgs = .{ .rows = 1, .n = @intCast(s.n), .k = @intCast(s.k), .ldy = @intCast(s.n), .col_off = 0, .pad0 = pad0 };
        e.setBuffer(x_ref.buf, x_ref.off + r * s.k * 2, 0);
        e.setBuffer(wq_ref.buf, wq_ref.off, 1);
        e.setBuffer(sc_ref.buf, sc_ref.off, 2);
        e.setBuffer(y_ref.buf, y_ref.off + r * s.n * 2, 3);
        e.setBytes(std.mem.asBytes(&args), 4);
        e.dispatchGroups(.{ .width = if (is_ks) s.n else (s.n + 7) / 8, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
    }
}

const ProjCase = struct {
    a: std.mem.Allocator,
    rig: rig.Rig,
    qpipe: mtl.Pipeline,
    pipe: mtl.Pipeline,
    r1_pipe: ?mtl.Pipeline = null,
    variant: ProjVariant,
    control: ProjControl,
    shape: spec.Shape = gemv_r8_shapes[0],
    fill: g.Fill = .random,
    run_id: u32 = 0,
    x_host: std.ArrayList(u16) = .empty,
    w_host: std.ArrayList(u16) = .empty,
    in_r: [2]rig.Ref = undefined,
    scr_r: [3]rig.Ref = undefined,
    out_r: rig.Ref = undefined,

    fn deinit(c: *ProjCase) void {
        c.w_host.deinit(c.a);
        c.x_host.deinit(c.a);
        c.rig.deinit();
        if (c.r1_pipe) |p| p.deinit();
        c.pipe.deinit();
        c.qpipe.deinit();
    }
    pub fn prepare(c: *ProjCase, s: spec.Shape, fill: g.Fill, seed: u64) !bool {
        if (s.rows == 0 or s.n == 0 or s.k == 0 or (s.k & 255) != 0) return false;
        c.rig.reset();
        c.shape = s;
        c.fill = fill;
        c.run_id = 0;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        c.x_host.clearRetainingCapacity();
        c.w_host.clearRetainingCapacity();
        try c.x_host.resize(c.a, s.rows * s.k);
        try c.w_host.resize(c.a, s.n * s.k);
        for (c.x_host.items) |*v| v.* = cases.randNonZeroBf16(rng);
        for (c.w_host.items) |*v| v.* = cases.randNonZeroBf16(rng);
        if (fill == .stress) {
            const half_k = s.k / 2;
            @memset(c.w_host.items, spec.toBf16(1.0));
            for (0..s.rows) |r| for (0..half_k) |i| {
                c.x_host.items[r * s.k + i] = spec.toBf16(if (i < 32) 1.0 else 512.0);
                c.x_host.items[r * s.k + half_k + i] = spec.toBf16(if (i < 32) 0.0 else -512.0);
            };
        } else if (fill == .nonfinite) {
            const nan_b = spec.toBf16(std.math.nan(f32));
            const inf_b = spec.toBf16(std.math.inf(f32));
            c.x_host.items[0] = nan_b;
            if (s.rows > 1) c.x_host.items[1 * s.k] = spec.toBf16(1.0);
            if (s.rows > 2) c.x_host.items[2 * s.k] = spec.toBf16(-1.0);
            if (s.rows > 3) c.x_host.items[3 * s.k] = spec.toBf16(0.0);
            if (s.rows > 4) c.x_host.items[4 * s.k] = inf_b;
            if (s.n > 1) c.w_host.items[1 * s.k] = nan_b;
            if (s.n > 2) c.w_host.items[2 * s.k] = inf_b;
        }
        c.in_r[0] = try c.rig.input(std.mem.sliceAsBytes(c.x_host.items));
        c.in_r[1] = try c.rig.input(std.mem.sliceAsBytes(c.w_host.items));
        c.scr_r[0] = try c.rig.scratch(s.n * s.k);
        c.scr_r[1] = try c.rig.scratch(s.n * (s.k / 64) * 4);
        c.out_r = try c.rig.output(s.rows * s.n * 2);
        if (c.r1_pipe != null) c.scr_r[2] = try c.rig.scratch(s.rows * s.n * 2);
        return true;
    }
    pub fn run(c: *ProjCase) !void {
        const pass = c.rig.begin();
        const e = pass.e;
        const s = c.shape;
        cases.encodeQuantQ8(e, c.qpipe, c.in_r[1], c.scr_r[0], c.scr_r[1], s.n, s.k);
        e.barrier();
        const pad0 = if (c.control == .bad_repeat) c.run_id else 0;
        c.run_id +%= 1;
        switch (c.variant) {
            .gemv_r1, .ksplit_r1 => encodeLinearR1(e, c.pipe, c.in_r[0], c.scr_r[0], c.scr_r[1], c.out_r, s, c.variant == .ksplit_r1, pad0),
            else => {
                const is_ks = c.variant == .ksplit_r4 or c.variant == .ksplit_r8 or c.variant == .ksplit_r8_eq;
                const args: QArgs = .{ .rows = @intCast(s.rows), .n = @intCast(s.n), .k = @intCast(s.k), .ldy = @intCast(s.n), .col_off = 0, .pad0 = pad0 };
                e.setPipeline(c.pipe);
                e.setBuffer(c.in_r[0].buf, c.in_r[0].off, 0);
                e.setBuffer(c.scr_r[0].buf, c.scr_r[0].off, 1);
                e.setBuffer(c.scr_r[1].buf, c.scr_r[1].off, 2);
                e.setBuffer(c.out_r.buf, c.out_r.off, 3);
                e.setBytes(std.mem.asBytes(&args), 4);
                e.dispatchGroups(.{ .width = if (is_ks) s.n else (s.n + 1) / 2, .height = 1, .depth = 1 }, .{ .width = if (is_ks) 128 else 64, .height = 1, .depth = 1 });
            },
        }
        try c.rig.finish(pass);
    }
    pub fn replaced(c: *ProjCase) ![]const u8 {
        const pass = c.rig.begin();
        encodeLinearR1(pass.e, c.r1_pipe.?, c.in_r[0], c.scr_r[0], c.scr_r[1], c.scr_r[2], c.shape, c.variant == .ksplit_r8_eq, 0);
        try c.rig.finish(pass);
        return c.rig.bytes(c.scr_r[2], c.shape.rows * c.shape.n * 2);
    }
    pub fn count(c: *ProjCase) usize {
        return c.shape.rows * c.shape.n;
    }
    pub fn reference(c: *ProjCase, want: []f64, mag: []f64) !void {
        const raw = c.fill == .nonfinite;
        for (0..c.shape.rows) |r| for (0..c.shape.n) |j| {
            const d = cases.dotRowQ8(c.x_host.items[r * c.shape.k ..][0..c.shape.k], c.w_host.items[j * c.shape.k ..][0..c.shape.k], c.shape.k, raw);
            want[r * c.shape.n + j] = d.sum;
            mag[r * c.shape.n + j] = d.mag;
        };
    }
    pub fn simulate(c: *ProjCase, acc: spec.Accum, order: rows_mod.Order, out: []f64) !void {
        const k = c.shape.k;
        const terms = try c.a.alloc(f64, k);
        defer c.a.free(terms);
        for (0..c.shape.rows) |r| for (0..c.shape.n) |j| {
            var g_idx: usize = 0;
            while (g_idx * 64 < k) : (g_idx += 1) {
                var qs: [64]i8 = undefined;
                const sc64: f64 = cases.quantGroupQ8(c.w_host.items[j * k ..][0..k], g_idx, &qs);
                for (0..64) |i| terms[g_idx * 64 + i] = (@as(f64, @floatFromInt(qs[i])) * @as(f64, spec.fromBf16(c.x_host.items[r * k + g_idx * 64 + i]))) * sc64;
            }
            out[r * c.shape.n + j] = rows_mod.sumIn(acc, order, terms);
        };
    }
    fn kernel(c: *ProjCase, name: []const u8) g.Kernel {
        const vt = &struct {
            const v = g.hooks(ProjCase);
        }.v;
        const is_eq = c.r1_pipe != null;
        return .{
            .spec = .{
                .name = name,
                .accum = if (is_eq) .none else .f32,
                .depth = depthK,
                .out = .bf16,
                .replaces = if (c.variant == .gemv_r4_eq or c.variant == .gemv_r8_eq) "qwen4_df_q8_gemv_r1" else if (c.variant == .ksplit_r8_eq) "qwen4_df_q8_ksplit_r1" else null,
                .served = switch (c.variant) {
                    .gemv_r1 => &gemv_r1_shapes,
                    .gemv_r4 => &gemv_r4_shapes,
                    .gemv_r8 => &gemv_r8_shapes,
                    .gemv_r4_eq, .gemv_r8_eq, .ksplit_r8_eq => &eq_shapes,
                    .ksplit_r1 => &ksplit_r1_shapes,
                    .ksplit_r4 => &ksplit_r4_shapes,
                    .ksplit_r8 => &ksplit_r8_shapes,
                },
                .sums = .{ .f16 = 50, .bf16 = 50 },
            },
            .ctx = c,
            .vt = vt,
            .control = switch (c.control) {
                .production => null,
                .bad_nan, .bad_inf => .nonfinite,
                .bad_repeat => .repeat,
            },
        };
    }
};

pub const Suite = struct {
    a: std.mem.Allocator,
    quant_q8: ?cases.QuantQ8Case = null,
    quant_q6: ?cases.QuantQ6Case = null,
    bf16_cases: [2]cases.Bf16ToF16Case = undefined,
    bf16_made: usize = 0,
    proj_cases: [12]ProjCase = undefined,
    proj_made: usize = 0,
    head_cases: [6]cases.HeadTopkCase = undefined,
    head_made: usize = 0,

    pub fn create(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, out: *std.ArrayList(g.Kernel), only: ?[]const u8) !*Suite {
        const s = try a.create(Suite);
        s.* = .{ .a = a };
        errdefer s.destroy();
        const opts: mtl.CompileOptions = .{ .language = mtl.CompileOptions.mlx().language, .math_functions = .precise };
        if (only == null or std.mem.indexOf(u8, "metal Qwen4 dflash2_nax quant_q8 production", only.?) != null) {
            const lib = try mtl.Library.fromSource(device, nax_mod.q8_source, opts);
            defer lib.deinit();
            s.quant_q8 = .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .pipe = try mtl.Pipeline.init(device, lib, "qwen4_df_quant_q8", false) };
            try out.append(a, s.quant_q8.?.kernel("metal Qwen4 dflash2_nax quant_q8 production"));
        }
        if (only == null or std.mem.indexOf(u8, "metal Qwen4 dflash2_nax quant_q6_nax production", only.?) != null) {
            const lib = try mtl.Library.fromSource(device, nax_mod.q6_nax_source, opts);
            defer lib.deinit();
            s.quant_q6 = .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .pipe = try mtl.Pipeline.init(device, lib, "qwen4_df_quant_q6_nax", false) };
            try out.append(a, s.quant_q6.?.kernel("metal Qwen4 dflash2_nax quant_q6_nax production"));
        }
        for ([_]struct { label: []const u8, bad: bool }{
            .{ .label = "metal Qwen4 dflash2_nax bf16_to_f16 production", .bad = false },
            .{ .label = "metal Qwen4 dflash2_nax bf16_to_f16 bad_bf16_ovf", .bad = true },
        }) |item| {
            if (only) |needle| if (std.mem.indexOf(u8, item.label, needle) == null) continue;
            const src = if (item.bad) try cases.replaceMust(a, nax_mod.q6_nax_source, "if (isfinite(x) && fabs(x) > 65504.0f) return half(copysign(65504.0f, x));", "") else try a.dupe(u8, nax_mod.q6_nax_source);
            defer a.free(src);
            const lib = try mtl.Library.fromSource(device, src, opts);
            defer lib.deinit();
            const c = &s.bf16_cases[s.bf16_made];
            c.* = .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .pipe = try mtl.Pipeline.init(device, lib, "qwen4_df_bf16_to_f16", false), .bad_ovf = item.bad };
            s.bf16_made += 1;
            try out.append(a, c.kernel(item.label));
        }
        const PEntry = struct { label: []const u8, variant: ProjVariant, control: ProjControl, fn_name: []const u8, r1_name: ?[]const u8 = null };
        for ([_]PEntry{
            .{ .label = "metal Qwen4 dflash2_nax gemv_r1 production", .variant = .gemv_r1, .control = .production, .fn_name = "qwen4_df_q8_gemv_r1" },
            .{ .label = "metal Qwen4 dflash2_nax gemv_r4 production", .variant = .gemv_r4, .control = .production, .fn_name = "qwen4_df_q8_gemv_r4" },
            .{ .label = "metal Qwen4 dflash2_nax gemv_r8 production", .variant = .gemv_r8, .control = .production, .fn_name = "qwen4_df_q8_gemv_r8" },
            .{ .label = "metal Qwen4 dflash2_nax gemv_r4 eq_r1", .variant = .gemv_r4_eq, .control = .production, .fn_name = "qwen4_df_q8_gemv_r4", .r1_name = "qwen4_df_q8_gemv_r1" },
            .{ .label = "metal Qwen4 dflash2_nax gemv_r8 eq_r1", .variant = .gemv_r8_eq, .control = .production, .fn_name = "qwen4_df_q8_gemv_r8", .r1_name = "qwen4_df_q8_gemv_r1" },
            .{ .label = "metal Qwen4 dflash2_nax ksplit_r1 production", .variant = .ksplit_r1, .control = .production, .fn_name = "qwen4_df_q8_ksplit_r1" },
            .{ .label = "metal Qwen4 dflash2_nax ksplit_r4 production", .variant = .ksplit_r4, .control = .production, .fn_name = "qwen4_df_q8_ksplit_r4" },
            .{ .label = "metal Qwen4 dflash2_nax ksplit_r8 production", .variant = .ksplit_r8, .control = .production, .fn_name = "qwen4_df_q8_ksplit_r8" },
            .{ .label = "metal Qwen4 dflash2_nax ksplit_r8 eq_r1", .variant = .ksplit_r8_eq, .control = .production, .fn_name = "qwen4_df_q8_ksplit_r8", .r1_name = "qwen4_df_q8_ksplit_r1" },
            .{ .label = "metal Qwen4 dflash2_nax gemv_r8 bad_nan", .variant = .gemv_r8, .control = .bad_nan, .fn_name = "qwen4_df_q8_gemv_r8" },
            .{ .label = "metal Qwen4 dflash2_nax gemv_r8 bad_inf", .variant = .gemv_r8, .control = .bad_inf, .fn_name = "qwen4_df_q8_gemv_r8" },
            .{ .label = "metal Qwen4 dflash2_nax gemv_r8 bad_repeat", .variant = .gemv_r8, .control = .bad_repeat, .fn_name = "qwen4_df_q8_gemv_r8" },
        }) |item| {
            if (only) |needle| if (std.mem.indexOf(u8, item.label, needle) == null) continue;
            const src = try q8SourceFor(a, item.control);
            defer a.free(src);
            const lib = try mtl.Library.fromSource(device, src, opts);
            defer lib.deinit();
            const qpipe = try mtl.Pipeline.init(device, lib, "qwen4_df_quant_q8", false);
            errdefer qpipe.deinit();
            const pipe = try mtl.Pipeline.init(device, lib, item.fn_name, false);
            errdefer pipe.deinit();
            const r1_pipe = if (item.r1_name) |rn| try mtl.Pipeline.init(device, lib, rn, false) else null;
            const c = &s.proj_cases[s.proj_made];
            c.* = .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .qpipe = qpipe, .pipe = pipe, .r1_pipe = r1_pipe, .variant = item.variant, .control = item.control };
            s.proj_made += 1;
            try out.append(a, c.kernel(item.label));
        }
        const HEntry = struct { label: []const u8, mode: cases.HeadMode, control: cases.HeadControl };
        for ([_]HEntry{
            .{ .label = "metal Qwen4 dflash2_nax topk_p2 production", .mode = .p2_only, .control = .production },
            .{ .label = "metal Qwen4 dflash2_nax q8_head_topk production", .mode = .q8_head, .control = .production },
            .{ .label = "metal Qwen4 dflash2_nax q8_head_topk bad_topk_nan", .mode = .q8_head, .control = .bad_topk_nan },
            .{ .label = "metal Qwen4 dflash2_nax q8_head_topk bad_tie", .mode = .q8_head, .control = .bad_tie },
            .{ .label = "metal Qwen4 dflash2_nax q6_nax_head_topk production", .mode = .q6_nax_head, .control = .production },
            .{ .label = "metal Qwen4 dflash2_nax q6_nax_head_topk bad_nax_tie", .mode = .q6_nax_head, .control = .bad_nax_tie },
        }) |item| {
            if (item.mode == .q6_nax_head and !device.tensorUnits()) continue;
            if (only) |needle| if (std.mem.indexOf(u8, item.label, needle) == null) continue;
            const q8_src = if (item.mode == .q6_nax_head) try a.dupe(u8, nax_mod.q8_source) else try cases.headSourceFor(a, item.mode, item.control);
            defer a.free(q8_src);
            const q8_lib = try mtl.Library.fromSource(device, q8_src, opts);
            defer q8_lib.deinit();
            const p2_pipe = try mtl.Pipeline.init(device, q8_lib, "qwen4_df_topk_p2", false);
            errdefer p2_pipe.deinit();
            var qpipe: ?mtl.Pipeline = null;
            errdefer if (qpipe) |p| p.deinit();
            var bf16_pipe: ?mtl.Pipeline = null;
            errdefer if (bf16_pipe) |p| p.deinit();
            var head_pipe: ?mtl.Pipeline = null;
            if (item.mode == .q8_head) {
                qpipe = try mtl.Pipeline.init(device, q8_lib, "qwen4_df_quant_q8", false);
                head_pipe = try mtl.Pipeline.init(device, q8_lib, "qwen4_df_q8_head_topk", false);
            } else if (item.mode == .q6_nax_head) {
                const q6_src = try cases.headSourceFor(a, .q6_nax_head, item.control);
                defer a.free(q6_src);
                const q6_lib = try mtl.Library.fromSource(device, q6_src, opts);
                defer q6_lib.deinit();
                qpipe = try mtl.Pipeline.init(device, q6_lib, "qwen4_df_quant_q6_nax", false);
                bf16_pipe = try mtl.Pipeline.init(device, q6_lib, "qwen4_df_bf16_to_f16", false);
                head_pipe = try mtl.Pipeline.init(device, q6_lib, "qwen4_df_q6_nax_head_topk", false);
            }
            const c = &s.head_cases[s.head_made];
            c.* = .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .mode = item.mode, .control = item.control, .qpipe = qpipe, .bf16_pipe = bf16_pipe, .head_pipe = head_pipe, .p2_pipe = p2_pipe };
            s.head_made += 1;
            try out.append(a, c.kernel(item.label));
        }
        return s;
    }

    pub fn destroy(s: *Suite) void {
        if (s.quant_q8) |*q| q.deinit();
        if (s.quant_q6) |*q| q.deinit();
        for (s.bf16_cases[0..s.bf16_made]) |*c| c.deinit();
        for (s.proj_cases[0..s.proj_made]) |*c| c.deinit();
        for (s.head_cases[0..s.head_made]) |*c| c.deinit();
        s.a.destroy(s);
    }
};
