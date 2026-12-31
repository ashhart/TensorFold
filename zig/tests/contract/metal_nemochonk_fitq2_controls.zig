//! NemoChonk FITQ 2.0 real GPU adversarial controls: repeat, immutable input, alias, non-finite, accumulator.
const std = @import("std");
const metal = @import("metal");
const contract = @import("contract");
const nc = @import("nc_fitq2");
const sources = @import("nemochonk_fitq2_sources");
const common = @import("metal_nemochonk_fitq2_common.zig");
const dense = @import("metal_nemochonk_fitq2_dense.zig");
const rig_ = @import("rig.zig");
const ref = @import("metal_nemochonk_fitq2_ref.zig");

const k16 = nc.k16;

fn replaceOnce(a: std.mem.Allocator, src: []const u8, needle: []const u8, repl: []const u8) ![]u8 {
    if (std.mem.count(u8, src, needle) != 1) return error.ControlAnchorMissing;
    const out = try a.alloc(u8, std.mem.replacementSize(u8, src, needle, repl));
    _ = std.mem.replace(u8, src, needle, repl, out);
    return out;
}

const Fault = enum { repeat, immutable, nonfinite, accumulator };

fn compileFault(a: std.mem.Allocator, device: metal.Device, fault: Fault) !metal.Library {
    const orig = try sources.standalone(a, .fp16_dense);
    defer a.free(orig);
    const needle_store =
        \\      if (a.out_f32 != 0u) reinterpret_cast<device float*>(Y)[di] = val;
        \\      else reinterpret_cast<device bfloat*>(Y)[di] = bfloat(val);
    ;
    const mutated = switch (fault) {
        .repeat => try replaceOnce(a, orig, needle_store,
            \\      if (a.out_f32 != 0u) reinterpret_cast<device float*>(Y)[di] = val;
            \\      else { const float prev = float(reinterpret_cast<device bfloat*>(Y)[di]); reinterpret_cast<device bfloat*>(Y)[di] = bfloat(val + (prev != 0.0f ? 1.0f : 0.0f)); }
        ),
        .nonfinite => try replaceOnce(a, orig, needle_store,
            \\      if (a.out_f32 != 0u) reinterpret_cast<device float*>(Y)[di] = val;
            \\      else { float flush = val; if (!(flush == flush) || (flush - flush) != 0.0f) flush = 0.0f; reinterpret_cast<device bfloat*>(Y)[di] = bfloat(flush); }
        ),
        .immutable => try replaceOnce(a, orig, "  if (row >= a.m) return;",
            \\  if (row >= a.m) return;
            \\  if (row == 0u && tid == 0u) reinterpret_cast<device uchar*>(const_cast<device uchar*>(src))[0] ^= 1u;
        ),
        .accumulator => try replaceOnce(a, orig, "  auto c = op.template get_destination_cooperative_tensor<decltype(tx), decltype(tw), float>();", "  auto c = op.template get_destination_cooperative_tensor<decltype(tx), decltype(tw), half>();"),
    };
    defer a.free(mutated);
    var opts = metal.CompileOptions.mlx();
    opts.language = metal.types.languageVersion(4, 0);
    opts.math_functions = .precise;
    return metal.Library.fromSource(device, mutated, opts);
}

const control_variant = dense.Variant{ .name = "control", .kind = .prefill, .code = 12, .rot_in = 0, .rot_out = 0 };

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
        const lib = try compileFault(a, shared.device, .repeat);
        defer lib.deinit();
        var fp = try k16.Fp16Pipelines.init(shared.device, lib);
        defer fp.deinit();
        var sh = shared.*;
        sh.fp16 = fp;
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
        const lib = try compileFault(a, shared.device, .immutable);
        defer lib.deinit();
        var fp = try k16.Fp16Pipelines.init(shared.device, lib);
        defer fp.deinit();
        var sh = shared.*;
        sh.fp16 = fp;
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
        const lib = try compileFault(a, shared.device, .nonfinite);
        defer lib.deinit();
        var fp = try k16.Fp16Pipelines.init(shared.device, lib);
        defer fp.deinit();
        var sh = shared.*;
        sh.fp16 = fp;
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
        const lib = try compileFault(a, shared.device, .accumulator);
        defer lib.deinit();
        var fp = try k16.Fp16Pipelines.init(shared.device, lib);
        defer fp.deinit();
        var sh = shared.*;
        sh.fp16 = fp;
        const faulted = try runProbe(a, &sh, .stress);
        defer a.free(faulted);
        const baseline = try runProbe(a, shared, .stress);
        defer a.free(baseline);
        if (!sameBytes(faulted, baseline)) {
            std.debug.print("CONTROL nemochonk fitq2 accumulator: red as planted\n", .{});
        } else {
            missed += 1;
            std.debug.print("CONTROL nemochonk fitq2 accumulator: MISSED\n", .{});
        }
    }
    {
        var rig = rig_.Rig{ .a = a, .device = shared.device, .queue = shared.queue };
        defer rig.deinit();
        const h = try a.alloc(u16, 256);
        defer a.free(h);
        for (h) |*v| v.* = ref.bf16OfF32(0.5);
        const x = try rig.input(std.mem.sliceAsBytes(h));
        const invs = try rig.scratch(4);
        const before = try a.dupe(u8, try rig.inputBytes());
        defer a.free(before);
        const pass = rig.begin();
        const args = k16.XArgs{ .m = 1, .k = 256, .src_stride = 256, .src_f32 = 0, .clamp_scale = 0.0, .pad = 0 };
        pass.e.setPipeline(shared.fp16.prep_x);
        pass.e.setBuffer(x.buf, x.off, 0);
        pass.e.setBuffer(x.buf, x.off, 1);
        pass.e.setBuffer(invs.buf, invs.off, 2);
        pass.e.setValue(args, 3);
        pass.e.dispatchGroups(metal.Size.of(1, 1, 1), metal.Size.of(256, 1, 1));
        try rig.finish(pass);
        if (!sameBytes(before, try rig.inputBytes())) {
            std.debug.print("CONTROL nemochonk fitq2 alias: red as planted\n", .{});
        } else {
            missed += 1;
            std.debug.print("CONTROL nemochonk fitq2 alias: MISSED\n", .{});
        }
    }
    if (missed == 0) std.debug.print("PASS nemochonk fitq2 adversarial controls: 5/5 red as planted\n", .{});
    return missed;
}
