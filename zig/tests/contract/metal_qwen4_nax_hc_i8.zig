//! Contract suite for Qwen4 Metal 4 NAX H128-INT8 HC prefill kernels (hc32_nax_i8.metal) + planted red controls.
const std = @import("std");
const mtl = @import("metal");
const ct = @import("contract");
const family = @import("qwen4").family;
const rig = @import("rig.zig");

const g = ct.gates;
const spec = ct.spec;
const HcArgs = family.metal_hc32_prefill.Args;

const Variant = enum { boundary, writeback };
const Control = enum { production, bad_nan, bad_shapes };

const hc_shapes = [_]spec.Shape{
    .{ .rows = 64, .n = 2048, .k = 8192 },
    .{ .rows = 65, .n = 2048, .k = 8192 },
};

fn depthZero(_: spec.Shape) usize {
    return 0;
}

fn silu(x: f64) f64 {
    return x / (1.0 + @exp(-x));
}

fn sigmoid(x: f64) f64 {
    return 1.0 / (1.0 + @exp(-x));
}

fn sourceFor(a: std.mem.Allocator, control: Control) ![]u8 {
    const base = family.metal_hc32_prefill.nax_i8_source;
    return switch (control) {
        .production => a.dupe(u8, base),
        .bad_nan => blk: {
            const needle = "XS[r] = row_bad ? NAN : (rmax_all / 127.0f) * (1.0f / 128.0f);";
            if (std.mem.indexOf(u8, base, needle) == null) return error.Qwen4ContractSourceChanged;
            break :blk try std.mem.replaceOwned(u8, a, base, needle, "XS[r] = 0.0f;");
        },
        .bad_shapes => blk: {
            const needle = "*(device bfloat4*)(MIXED + out_at) = bfloat4(m);";
            if (std.mem.indexOf(u8, base, needle) == null) return error.Qwen4ContractSourceChanged;
            break :blk try std.mem.replaceOwned(u8, a, base, needle, "*(device bfloat4*)(MIXED + out_at) = bfloat4(m + 2.0f);");
        },
    };
}

const HcCase = struct {
    const pipe_names = [_][:0]const u8{
        "q4n_hpre_rinv_i8",
        "q4n_wscale_i8",
        "q4n_hdown_i8",
        "q4n_hdown_i8_inj",
        "q4n_upscale_i8",
        "q4n_act_q8",
        "q4n_hmix_i8",
    };
    a: std.mem.Allocator,
    rig: rig.Rig,
    pipes: [pipe_names.len]mtl.Pipeline,
    variant: Variant,
    control: Control,
    shape: spec.Shape = hc_shapes[0],
    fill: g.Fill = .random,
    h_host: std.ArrayList(u16) = .empty,
    br_host: std.ArrayList(u16) = .empty,
    inj_in_host: std.ArrayList(u16) = .empty,
    nw_host: std.ArrayList(f32) = .empty,
    dw_host: std.ArrayList(u16) = .empty,
    uw_host: std.ArrayList(u16) = .empty,
    iw_host: std.ArrayList(u16) = .empty,
    h_r: rig.Ref = undefined,
    br_r: rig.Ref = undefined,
    inj_in_r: rig.Ref = undefined,
    nw_r: rig.Ref = undefined,
    dw_r: rig.Ref = undefined,
    uw_r: rig.Ref = undefined,
    iw_r: rig.Ref = undefined,
    h_out_r: rig.Ref = undefined,
    mixed_r: rig.Ref = undefined,
    inj_out_r: rig.Ref = undefined,
    scr_rinv: rig.Ref = undefined,
    scr_xs: rig.Ref = undefined,
    scr_hq: rig.Ref = undefined,
    scr_wq: rig.Ref = undefined,
    scr_uq: rig.Ref = undefined,
    scr_low: rig.Ref = undefined,
    scr_aq: rig.Ref = undefined,
    scr_as: rig.Ref = undefined,

    fn deinit(c: *HcCase) void {
        inline for (.{ "iw_host", "uw_host", "dw_host", "nw_host", "inj_in_host", "br_host", "h_host" }) |f| {
            @field(c, f).deinit(c.a);
        }
        c.rig.deinit();
        for (c.pipes) |p| p.deinit();
    }

    pub fn prepare(c: *HcCase, s: spec.Shape, fill: g.Fill, seed: u64) !bool {
        if (s.rows == 0 or s.n != 2048 or s.k != 8192) return false;
        c.rig.reset();
        c.shape = s;
        c.fill = fill;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const rows = s.rows;
        const hidden: usize = 2048;
        const streams: usize = 4;
        const wide: usize = streams * hidden;
        const low: usize = 256;
        try c.h_host.resize(c.a, rows * wide);
        try c.nw_host.resize(c.a, wide);
        try c.dw_host.resize(c.a, low * wide);
        try c.uw_host.resize(c.a, wide * low);
        try c.iw_host.resize(c.a, streams * wide);
        for (c.h_host.items) |*v| v.* = spec.toBf16((rng.float(f32) * 2.0 - 1.0) * 1.5);
        for (c.nw_host.items) |*v| v.* = 0.7 + rng.float(f32) * 0.6;
        for (c.dw_host.items) |*v| v.* = spec.toBf16((rng.float(f32) * 2.0 - 1.0) * 0.15);
        for (c.uw_host.items) |*v| v.* = spec.toBf16((rng.float(f32) * 2.0 - 1.0) * 0.15);
        for (c.iw_host.items) |*v| v.* = spec.toBf16((rng.float(f32) * 2.0 - 1.0) * 0.15);
        if (c.variant == .writeback) {
            try c.br_host.resize(c.a, rows * hidden);
            try c.inj_in_host.resize(c.a, rows * streams);
            for (c.br_host.items) |*v| v.* = spec.toBf16((rng.float(f32) * 2.0 - 1.0) * 0.5);
            for (c.inj_in_host.items) |*v| v.* = spec.toBf16(0.5 + rng.float(f32));
        }
        if (fill == .nonfinite) {
            c.h_host.items[0] = spec.toBf16(std.math.nan(f32));
            if (rows > 1) c.h_host.items[wide + 17] = spec.toBf16(std.math.inf(f32));
        }
        c.h_r = try c.rig.input(std.mem.sliceAsBytes(c.h_host.items));
        c.nw_r = try c.rig.input(std.mem.sliceAsBytes(c.nw_host.items));
        c.dw_r = try c.rig.input(std.mem.sliceAsBytes(c.dw_host.items));
        c.uw_r = try c.rig.input(std.mem.sliceAsBytes(c.uw_host.items));
        c.iw_r = try c.rig.input(std.mem.sliceAsBytes(c.iw_host.items));
        if (c.variant == .writeback) {
            c.br_r = try c.rig.input(std.mem.sliceAsBytes(c.br_host.items));
            c.inj_in_r = try c.rig.input(std.mem.sliceAsBytes(c.inj_in_host.items));
            c.h_out_r = try c.rig.output(rows * wide * 2);
        }
        c.mixed_r = try c.rig.output(rows * hidden * 2);
        c.inj_out_r = try c.rig.output(rows * streams * 2);
        c.scr_rinv = try c.rig.scratch(rows * 16);
        c.scr_xs = try c.rig.scratch(rows * 4);
        c.scr_hq = try c.rig.scratch(rows * wide);
        c.scr_wq = try c.rig.scratch(6144 + 272 * wide);
        c.scr_uq = try c.rig.scratch(wide * low + wide * 4);
        c.scr_low = try c.rig.scratch(rows * low * 2);
        c.scr_aq = try c.rig.scratch(rows * low);
        c.scr_as = try c.rig.scratch(rows * 4);
        return true;
    }

    pub fn run(c: *HcCase) !void {
        const rows = c.shape.rows;
        const h_ref = if (c.variant == .writeback) blk: {
            @memcpy(c.rig.bytes(c.h_out_r, rows * 8192 * 2), std.mem.sliceAsBytes(c.h_host.items));
            break :blk c.h_out_r;
        } else c.h_r;
        const args: HcArgs = .{
            .rows = @intCast(rows),
            .streams = 4,
            .hidden = 2048,
            .low = 256,
            .inject = 4,
            .per = if (c.variant == .writeback) 1 else 0,
            .round_mid = 1,
            .eps = 1e-6,
        };
        const pass = c.rig.begin();
        const e = pass.e;
        e.setPipeline(c.pipes[0]);
        e.setBuffer(h_ref.buf, h_ref.off, 0);
        e.setBuffer(c.scr_rinv.buf, c.scr_rinv.off, 1);
        e.setBuffer(c.scr_xs.buf, c.scr_xs.off, 2);
        e.setBuffer(c.scr_hq.buf, c.scr_hq.off, 3);
        e.setBytes(std.mem.asBytes(&args), 4);
        const br = if (c.variant == .writeback) c.br_r else h_ref;
        const ji = if (c.variant == .writeback) c.inj_in_r else h_ref;
        e.setBuffer(br.buf, br.off, 5);
        e.setBuffer(ji.buf, ji.off, 6);
        e.dispatchGroups(.{ .width = rows, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        e.setPipeline(c.pipes[1]);
        e.setBuffer(c.nw_r.buf, c.nw_r.off, 0);
        e.setBuffer(c.dw_r.buf, c.dw_r.off, 1);
        e.setBuffer(c.iw_r.buf, c.iw_r.off, 2);
        e.setBuffer(c.scr_wq.buf, c.scr_wq.off, 3);
        e.setBytes(std.mem.asBytes(&args), 4);
        e.dispatchGroups(.{ .width = 272, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        e.barrier();
        e.setPipeline(c.pipes[2]);
        e.setBuffer(c.scr_hq.buf, c.scr_hq.off, 0);
        e.setBuffer(c.scr_xs.buf, c.scr_xs.off, 1);
        e.setBuffer(c.scr_low.buf, c.scr_low.off, 2);
        e.setBytes(std.mem.asBytes(&args), 3);
        e.setBuffer(c.scr_wq.buf, c.scr_wq.off, 4);
        e.dispatchGroups(.{ .width = (rows + 63) / 64, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        e.setPipeline(c.pipes[3]);
        e.setBuffer(c.scr_hq.buf, c.scr_hq.off, 0);
        e.setBuffer(c.scr_xs.buf, c.scr_xs.off, 1);
        e.setBuffer(c.inj_out_r.buf, c.inj_out_r.off, 2);
        e.setBytes(std.mem.asBytes(&args), 3);
        e.setBuffer(c.scr_wq.buf, c.scr_wq.off, 4);
        e.dispatchGroups(.{ .width = (rows + 63) / 64, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        e.setPipeline(c.pipes[4]);
        e.setBuffer(c.uw_r.buf, c.uw_r.off, 0);
        e.setBuffer(c.scr_uq.buf, c.scr_uq.off, 1);
        e.setBytes(std.mem.asBytes(&args), 2);
        e.dispatchGroups(.{ .width = 2048, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        e.barrier();
        e.setPipeline(c.pipes[5]);
        e.setBuffer(c.scr_low.buf, c.scr_low.off, 0);
        e.setBuffer(c.scr_aq.buf, c.scr_aq.off, 1);
        e.setBuffer(c.scr_as.buf, c.scr_as.off, 2);
        e.setBytes(std.mem.asBytes(&args), 3);
        e.dispatchGroups(.{ .width = (rows + 3) / 4, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        e.barrier();
        e.setPipeline(c.pipes[6]);
        e.setBuffer(c.scr_aq.buf, c.scr_aq.off, 0);
        e.setBuffer(c.scr_as.buf, c.scr_as.off, 1);
        e.setBuffer(h_ref.buf, h_ref.off, 2);
        e.setBuffer(c.mixed_r.buf, c.mixed_r.off, 3);
        e.setBytes(std.mem.asBytes(&args), 4);
        e.setBuffer(c.nw_r.buf, c.nw_r.off, 5);
        e.setBuffer(c.scr_rinv.buf, c.scr_rinv.off, 6);
        e.setBuffer(c.scr_uq.buf, c.scr_uq.off, 7);
        e.dispatchGroups(.{ .width = 32, .height = (rows + 63) / 64, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        try c.rig.finish(pass);
    }

    pub fn count(c: *HcCase) usize {
        return c.shape.rows * 2048;
    }

    pub fn reference(_: *HcCase, _: []f64, _: []f64) !void {}

    pub fn check(c: *HcCase, gate: g.Gate) !?[]const u8 {
        const rows = c.shape.rows;
        const hidden: usize = 2048;
        const streams: usize = 4;
        const wide: usize = streams * hidden;
        const low: usize = 256;
        const mix_bytes = c.rig.bytes(c.mixed_r, rows * hidden * 2);
        const inj_bytes = c.rig.bytes(c.inj_out_r, rows * streams * 2);
        if (gate == .nonfinite) {
            for (0..@min(rows, 2)) |r| {
                for (0..hidden) |d| {
                    const v = spec.fromBf16(std.mem.readInt(u16, mix_bytes[(r * hidden + d) * 2 ..][0..2], .little));
                    if (std.math.isFinite(v)) return "nonfinite H did not propagate to MIXED";
                }
                for (0..streams) |s_i| {
                    const v = spec.fromBf16(std.mem.readInt(u16, inj_bytes[(r * streams + s_i) * 2 ..][0..2], .little));
                    if (std.math.isFinite(v)) return "nonfinite H did not propagate to INJ";
                }
            }
            if (rows > 2) {
                for (0..hidden) |d| {
                    const v = spec.fromBf16(std.mem.readInt(u16, mix_bytes[(2 * hidden + d) * 2 ..][0..2], .little));
                    if (!std.math.isFinite(v)) return "clean row became nonfinite in MIXED";
                }
            }
            return null;
        }
        // Check first, middle, and last rows against exact FP64 HC reference (plus bit-exact writeback on per=1).
        const check_rows = [_]usize{ 0, rows / 2, rows - 1 };
        const h_row = try c.a.alloc(f64, wide);
        defer c.a.free(h_row);
        const norm_row = try c.a.alloc(f64, wide);
        defer c.a.free(norm_row);
        var low_row: [low]f64 = undefined;
        var sum_sq_err: f64 = 0;
        var sum_sq_ref: f64 = 0;
        var max_inj_err: f64 = 0;
        const h_out_bytes = if (c.variant == .writeback) c.rig.bytes(c.h_out_r, rows * wide * 2) else null;
        for (check_rows) |r| {
            for (0..streams) |s_i| {
                const jv: f32 = if (c.variant == .writeback) spec.fromBf16(c.inj_in_host.items[r * streams + s_i]) else 0;
                for (0..hidden) |d| {
                    const idx = s_i * hidden + d;
                    const h0 = spec.fromBf16(c.h_host.items[r * wide + idx]);
                    if (c.variant == .writeback) {
                        const bv = spec.fromBf16(c.br_host.items[r * hidden + d]);
                        const prod: f32 = spec.fromBf16(spec.toBf16(bv * jv));
                        const want_h = spec.toBf16(h0 + prod);
                        const got_h = std.mem.readInt(u16, h_out_bytes.?[(r * wide + idx) * 2 ..][0..2], .little);
                        if (got_h != want_h) return "fused writeback H bit mismatch";
                        h_row[idx] = spec.fromBf16(want_h);
                    } else {
                        h_row[idx] = h0;
                    }
                }
                var sq: f64 = 0;
                for (0..hidden) |d| sq += h_row[s_i * hidden + d] * h_row[s_i * hidden + d];
                const rinv = 1.0 / @sqrt(sq / @as(f64, hidden) + 1e-6);
                for (0..hidden) |d| norm_row[s_i * hidden + d] = h_row[s_i * hidden + d] * rinv * c.nw_host.items[s_i * hidden + d];
            }
            for (0..low) |j| {
                var acc: f64 = 0;
                const wrow = c.dw_host.items[j * wide ..][0..wide];
                for (0..wide) |k| acc += norm_row[k] * spec.fromBf16(wrow[k]);
                low_row[j] = silu(acc / @as(f64, streams));
            }
            for (0..streams) |s_i| {
                var acc: f64 = 0;
                const wrow = c.iw_host.items[s_i * wide ..][0..wide];
                for (0..wide) |k| acc += norm_row[k] * spec.fromBf16(wrow[k]);
                const want_inj = 2.0 * sigmoid(acc / @as(f64, streams));
                const got_inj = spec.fromBf16(std.mem.readInt(u16, inj_bytes[(r * streams + s_i) * 2 ..][0..2], .little));
                max_inj_err = @max(max_inj_err, @abs(got_inj - want_inj));
            }
            for (0..hidden) |d| {
                var mix: f64 = 0;
                for (0..streams) |s_i| {
                    var u_dot: f64 = 0;
                    const urow = c.uw_host.items[(s_i * hidden + d) * low ..][0..low];
                    for (0..low) |j| u_dot += low_row[j] * spec.fromBf16(urow[j]);
                    mix += sigmoid(u_dot) * norm_row[s_i * hidden + d];
                }
                const want = mix / @as(f64, streams);
                const got = spec.fromBf16(std.mem.readInt(u16, mix_bytes[(r * hidden + d) * 2 ..][0..2], .little));
                const diff = got - want;
                sum_sq_err += diff * diff;
                sum_sq_ref += want * want;
            }
        }
        const rel_l2 = @sqrt(sum_sq_err / @max(sum_sq_ref, 1e-12));
        if (!(rel_l2 < 0.03)) return "hc32_nax_i8 MIXED relative L2 exceeded 3% INT8 bound";
        if (!(max_inj_err < 0.05)) return "hc32_nax_i8 INJ max abs error exceeded 0.05 INT8 bound";
        return null;
    }

    fn kernel(c: *HcCase, name: []const u8) g.Kernel {
        const vt = &struct {
            const v = g.hooks(HcCase);
        }.v;
        return .{
            .spec = .{ .name = name, .accum = .none, .depth = depthZero, .out = .raw, .served = &hc_shapes },
            .ctx = c,
            .vt = vt,
            .control = switch (c.control) {
                .production => null,
                .bad_nan => .nonfinite,
                .bad_shapes => .shapes,
            },
        };
    }
};

pub const Suite = struct {
    a: std.mem.Allocator,
    cases: [4]HcCase = undefined,
    made: usize = 0,

    pub fn create(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, out: *std.ArrayList(g.Kernel), only: ?[]const u8) !*Suite {
        const s = try a.create(Suite);
        s.* = .{ .a = a };
        errdefer s.destroy();
        if (!device.tensorUnits()) return s;
        const Entry = struct { label: []const u8, variant: Variant, control: Control };
        const entries = [_]Entry{
            .{ .label = "metal Qwen4 nax hc32_nax_i8 boundary production", .variant = .boundary, .control = .production },
            .{ .label = "metal Qwen4 nax hc32_nax_i8 writeback production", .variant = .writeback, .control = .production },
            .{ .label = "metal Qwen4 nax hc32_nax_i8 boundary bad_nan", .variant = .boundary, .control = .bad_nan },
            .{ .label = "metal Qwen4 nax hc32_nax_i8 boundary bad_shapes", .variant = .boundary, .control = .bad_shapes },
        };
        for (entries) |item| {
            if (only) |needle| if (std.mem.indexOf(u8, item.label, needle) == null) continue;
            const src = try sourceFor(a, item.control);
            defer a.free(src);
            const lib = try mtl.Library.fromSource(device, src, mtl.CompileOptions.mlx());
            defer lib.deinit();
            var pipes: [HcCase.pipe_names.len]mtl.Pipeline = undefined;
            var built: usize = 0;
            errdefer for (pipes[0..built]) |p| p.deinit();
            for (HcCase.pipe_names, 0..) |name, i| {
                pipes[i] = try mtl.Pipeline.init(device, lib, name, false);
                built += 1;
            }
            const c = &s.cases[s.made];
            c.* = .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .pipes = pipes, .variant = item.variant, .control = item.control };
            s.made += 1;
            try out.append(a, c.kernel(item.label));
        }
        return s;
    }

    pub fn destroy(s: *Suite) void {
        for (s.cases[0..s.made]) |*c| c.deinit();
        s.a.destroy(s);
    }
};
