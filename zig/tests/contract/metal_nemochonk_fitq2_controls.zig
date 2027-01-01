//! NemoChonk FITQ 2.0 real GPU adversarial controls on the exact path.
const std = @import("std");
const metal = @import("metal");
const contract = @import("contract");
const nc = @import("nc_fitq2");
const sources = @import("nemochonk_fitq2_sources");
const common = @import("metal_nemochonk_fitq2_common.zig");
const dense = @import("metal_nemochonk_fitq2_dense.zig");
const rig_ = @import("rig.zig");

fn replaceOnce(a: std.mem.Allocator, src: []const u8, needle: []const u8, repl: []const u8) ![]u8 {
    if (std.mem.count(u8, src, needle) != 1) return error.ControlAnchorMissing;
    const out = try a.alloc(u8, std.mem.replacementSize(u8, src, needle, repl));
    _ = std.mem.replace(u8, src, needle, repl, out);
    return out;
}

fn faultedPipeline(
    a: std.mem.Allocator,
    device: metal.Device,
    unit: sources.Unit,
    needle: []const u8,
    repl: []const u8,
    name: []const u8,
) !metal.Pipeline {
    const orig = try sources.standalone(a, unit);
    defer a.free(orig);
    const mutated = try replaceOnce(a, orig, needle, repl);
    defer a.free(mutated);
    var opts = metal.CompileOptions.mlx();
    opts.language = metal.types.languageVersion(4, 0);
    opts.math_functions = .precise;
    const lib = try metal.Library.fromSource(device, mutated, opts);
    defer lib.deinit();
    return metal.Pipeline.init(device, lib, name, false);
}

const control_variant = dense.Variant{ .name = "control", .kind = .prefill, .code = 12, .rot_in = 0, .rot_out = 0 };
const store_needle =
    \\  if (out_f32 != 0u) reinterpret_cast<device float*>(Y)[idx] = v;
    \\  else reinterpret_cast<device bfloat*>(Y)[idx] = bfloat(v);
;
const store_repeat =
    \\  if (out_f32 != 0u) reinterpret_cast<device float*>(Y)[idx] = v;
    \\  else { const float prev = float(reinterpret_cast<device bfloat*>(Y)[idx]); reinterpret_cast<device bfloat*>(Y)[idx] = bfloat(v + (prev != 0.0f ? 1.0f : 0.0f)); }
;
const store_flush =
    \\  if (out_f32 != 0u) reinterpret_cast<device float*>(Y)[idx] = v;
    \\  else { float flush = v; if (!(flush == flush) || (flush - flush) != 0.0f) flush = 0.0f; reinterpret_cast<device bfloat*>(Y)[idx] = bfloat(flush); }
;
const rot_needle =
    \\  if (kb >= (k >> 7u) || r >= a.m) return;
    \\  const uint base = kb << 7u;
    \\  const ulong srow = ulong(r) * a.src_stride + a.col_off;
;
const rot_immutable =
    \\  if (kb >= (k >> 7u) || r >= a.m) return;
    \\  if (kb == 0u && r == 0u && lane == 0u) reinterpret_cast<device uchar*>(const_cast<device bfloat*>(src))[0] ^= 1u;
    \\  const uint base = kb << 7u;
    \\  const ulong srow = ulong(r) * a.src_stride + a.col_off;
;
const accum_needle = "  const uint n_s = run_s5 ? 5u : (run_s4 ? 4u : 3u);";
const accum_truncate = "  const uint n_s = 1u;";

fn prepareProbe(p: *dense.DenseProbe, fill: contract.gates.Fill) !bool {
    return p.prepare(.{ .rows = 64, .n = 64, .k = 256 }, fill, 0x0c0f7a01);
}

fn runProbe(a: std.mem.Allocator, shared: *common.Shared, fill: contract.gates.Fill) ![]u8 {
    var p = dense.DenseProbe{ .a = a, .shared = shared, .rig = .{ .a = a, .device = shared.device, .queue = shared.queue }, .v = control_variant };
    defer p.deinit();
    if (!try prepareProbe(&p, fill)) return error.ControlPrepareFailed;
    try p.run();
    return a.dupe(u8, try p.rig.outputBytes());
}

fn sameBytes(a: []const u8, b: []const u8) bool {
    return std.mem.eql(u8, a, b);
}

pub fn run(a: std.mem.Allocator, shared: *common.Shared, only: ?[]const u8) !usize {
    if (only) |needle| if (std.mem.indexOf(u8, needle, "nemochonk fitq2") == null) return 0;
    if (!shared.hasTensor()) return 0;
    var missed: usize = 0;

    {
        const pipe = try faultedPipeline(a, shared.device, .exact_nax_fast, store_needle, store_repeat, "nc_fq2e_dense_nax_i8_fq5_128x64_s5");
        defer pipe.deinit();
        var sh = shared.*;
        sh.exact.nax_i8_fq5_s5 = pipe;
        var p = dense.DenseProbe{ .a = a, .shared = &sh, .rig = .{ .a = a, .device = shared.device, .queue = shared.queue }, .v = control_variant };
        defer p.deinit();
        if (!try prepareProbe(&p, .random)) {
            missed += 1;
        } else {
            @memset(p.rig.bytes(p.out, @as(usize, p.rows) * p.n * 2), 0);
            try p.run();
            const first = try a.dupe(u8, try p.rig.outputBytes());
            defer a.free(first);
            try p.run();
            if (!sameBytes(first, try p.rig.outputBytes())) {
                std.debug.print("CONTROL nemochonk fitq2 repeat: red as planted\n", .{});
            } else {
                missed += 1;
                std.debug.print("CONTROL nemochonk fitq2 repeat: MISSED\n", .{});
            }
        }
    }
    {
        const pipe = try faultedPipeline(a, shared.device, .exact_dense, rot_needle, rot_immutable, "nc_fq2e_rot128_f32");
        defer pipe.deinit();
        var sh = shared.*;
        sh.exact.rot128_f32 = pipe;
        var p = dense.DenseProbe{ .a = a, .shared = &sh, .rig = .{ .a = a, .device = shared.device, .queue = shared.queue }, .v = control_variant };
        defer p.deinit();
        if (!try prepareProbe(&p, .random)) {
            missed += 1;
        } else {
            const before = try a.dupe(u8, try p.rig.inputBytes());
            defer a.free(before);
            try p.run();
            if (!sameBytes(before, try p.rig.inputBytes())) {
                std.debug.print("CONTROL nemochonk fitq2 immutable-input: red as planted\n", .{});
            } else {
                missed += 1;
                std.debug.print("CONTROL nemochonk fitq2 immutable-input: MISSED\n", .{});
            }
        }
    }
    {
        const pipe = try faultedPipeline(a, shared.device, .exact_dense, store_needle, store_flush, "nc_fq2e_dense_kulisch_fb");
        defer pipe.deinit();
        var sh = shared.*;
        sh.exact.dense_kulisch_fb = pipe;
        const faulted = try runProbe(a, &sh, .nonfinite);
        defer a.free(faulted);
        const baseline = try runProbe(a, shared, .nonfinite);
        defer a.free(baseline);
        if (!sameBytes(faulted, baseline)) {
            std.debug.print("CONTROL nemochonk fitq2 non-finite: red as planted\n", .{});
        } else {
            missed += 1;
            std.debug.print("CONTROL nemochonk fitq2 non-finite: MISSED\n", .{});
        }
    }
    {
        const pipe = try faultedPipeline(a, shared.device, .exact_nax_fast, accum_needle, accum_truncate, "nc_fq2e_dense_nax_i8_fq5_128x64_s5");
        defer pipe.deinit();
        var sh = shared.*;
        sh.exact.nax_i8_fq5_s5 = pipe;
        const faulted = try runProbe(a, &sh, .random);
        defer a.free(faulted);
        const baseline = try runProbe(a, shared, .random);
        defer a.free(baseline);
        if (!sameBytes(faulted, baseline)) {
            std.debug.print("CONTROL nemochonk fitq2 accumulator: red as planted\n", .{});
        } else {
            missed += 1;
            std.debug.print("CONTROL nemochonk fitq2 accumulator: MISSED\n", .{});
        }
    }
    {
        const pipe = try faultedPipeline(a, shared.device, .exact_dense, rot_needle, rot_immutable, "nc_fq2e_rot128_f32");
        defer pipe.deinit();
        var rig = rig_.Rig{ .a = a, .device = shared.device, .queue = shared.queue };
        defer rig.deinit();
        const rows: u32 = 64;
        const k: u32 = 256;
        const h_x = try dense.fillX(a, rows, k, .random, 0x0c0f7a01);
        defer a.free(h_x);
        const x = try rig.input(std.mem.sliceAsBytes(h_x));
        const y = try rig.output(@as(usize, rows) * k * 4);
        const es = try common.exactScratch(&rig);
        const before = try a.dupe(u8, try rig.inputBytes());
        defer a.free(before);
        const pass = rig.begin();
        const args = nc.kex.ExactArgs{ .m = rows, .n = 0, .k = k, .code = 12, .slices = 5, .split_k = 1, .dst_stride = k, .col_off = 0, .src_stride = k, .has_si = 1, .flags = 1 };
        pass.e.setPipeline(pipe);
        pass.e.setBuffer(x.buf, x.off, 0);
        pass.e.setBuffer(x.buf, x.off, 1);
        pass.e.setBuffer(y.buf, y.off, 2);
        pass.e.setValue(args, 3);
        pass.e.setBuffer(es.ind.buf, es.ind.off, 4);
        pass.e.dispatchGroups(metal.Size.of(((k >> 7) + 3) / 4, rows, 1), metal.Size.of(128, 1, 1));
        try rig.finish(pass);
        const after = try rig.inputBytes();
        if (!sameBytes(before, after)) {
            std.debug.print("CONTROL nemochonk fitq2 alias: red as planted\n", .{});
        } else {
            missed += 1;
            std.debug.print("CONTROL nemochonk fitq2 alias: MISSED\n", .{});
        }
    }
    if (missed == 0) std.debug.print("PASS nemochonk fitq2 adversarial controls: 5/5 red as planted\n", .{});
    return missed;
}
