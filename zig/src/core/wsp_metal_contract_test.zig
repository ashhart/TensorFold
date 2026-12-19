//! Host contract tests for Metal WSP readout_only admission, zero-overhead tap hooks, and planted controls.
const std = @import("std");
const t = std.testing;
const wsp = @import("lanes").wsp;
const wr = @import("wsp_readout.zig");
const wm = @import("wsp_metal.zig");
const wmc = @import("wsp_metal_contract.zig");
const metal_sources = @import("metal_sources");

fn bf16(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    return @truncate((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
}

test "WSP Metal contract: fail-closed admission on unsupported backends, families, geometries, and modes" {
    const a = t.allocator;
    const w_q4 = try a.alloc(f32, wm.Profile.qwen4_moe.hidden);
    defer a.free(w_q4);
    @memset(w_q4, 0.25);
    const probes_q4 = [_]wsp.Probe{.{ .weights = w_q4, .bias = 0.5 }};
    const q4_geom: wmc.Geometry = .{
        .family = .qwen4_moe,
        .backend = .metal,
        .layers = wm.Profile.qwen4_moe.layers,
        .hidden = wm.Profile.qwen4_moe.hidden,
        .max_rows = 64,
    };

    // Null readout returns null cleanly with zero work.
    try t.expectEqual(@as(?wmc.Admission, null), try wmc.admit(.{}, q4_geom));
    try t.expectError(error.WspSteeringUnsupported, wmc.admit(.{ .readout_only = false }, q4_geom));

    // Steering / non-readout_only request always refuses.
    const req_q4: wmc.Request = .{ .readout_only = true, .mode = .dot, .readout = .{ .layer = 20, .probes = &probes_q4 } };
    try t.expectError(error.WspSteeringUnsupported, wmc.admit(.{ .readout_only = false, .readout = req_q4.readout }, q4_geom));

    // Every non-Metal backend fails closed.
    for ([_]wmc.Backend{ .cuda, .vulkan, .cpu, .hip, .xpu }) |be| {
        var g = q4_geom;
        g.backend = be;
        try t.expectError(error.WspUnsupportedBackend, wmc.admit(req_q4, g));
    }

    // Unsupported family and mismatched geometry fail closed.
    var other_geom = q4_geom;
    other_geom.family = .other;
    try t.expectError(error.WspUnsupportedFamily, wmc.admit(req_q4, other_geom));

    var bad_layers = q4_geom;
    bad_layers.layers = 39;
    try t.expectError(error.WspGeometryMismatch, wmc.admit(req_q4, bad_layers));

    var bad_hidden = q4_geom;
    bad_hidden.hidden = 1024;
    try t.expectError(error.WspGeometryMismatch, wmc.admit(req_q4, bad_hidden));

    var bad_rows = q4_geom;
    bad_rows.max_rows = 0;
    try t.expectError(error.WspRowCount, wmc.admit(req_q4, bad_rows));

    // Out-of-range layer and mismatched probe width fail closed.
    try t.expectError(error.WspLayer, wmc.admit(.{ .readout = .{ .layer = 40, .probes = &probes_q4 } }, q4_geom));
    const short_w = [_]f32{ 1, 2, 3, 4 };
    const bad_probes = [_]wsp.Probe{.{ .weights = &short_w }};
    try t.expectError(error.WspProbeWidth, wmc.admit(.{ .readout = .{ .layer = 0, .probes = &bad_probes } }, q4_geom));

    // Valid Qwen4-MoE and Inkling-2-Mini profiles admit cleanly.
    const admitted_q4 = (try wmc.admit(req_q4, q4_geom)).?;
    try t.expectEqual(wmc.Family.qwen4_moe, admitted_q4.family);
    try t.expectEqual(@as(u32, 20), admitted_q4.plan.layer);

    const w_ink = try a.alloc(f32, wm.Profile.inkling2_mini.hidden);
    defer a.free(w_ink);
    @memset(w_ink, -0.125);
    const probes_ink = [_]wsp.Probe{.{ .weights = w_ink, .bias = 0 }};
    const ink_geom: wmc.Geometry = .{
        .family = .inkling2_mini,
        .backend = .metal,
        .layers = wm.Profile.inkling2_mini.layers,
        .hidden = wm.Profile.inkling2_mini.hidden,
        .max_rows = 32,
    };
    const admitted_ink = (try wmc.admit(.{ .mode = .cosine, .readout = .{ .layer = 16, .probes = &probes_ink } }, ink_geom)).?;
    try t.expectEqual(wmc.Family.inkling2_mini, admitted_ink.family);
    try t.expectEqual(wr.Mode.cosine, admitted_ink.plan.mode);
}

test "WSP Metal contract: BoundTap is zero-alloc when null or inline-sized and leaves hidden rows bit-exact" {
    const a = t.allocator;
    var failing = std.testing.FailingAllocator.init(a, .{ .fail_index = 0 });

    // Null hook allocates zero bytes and touches zero row elements.
    const raw_row = [_]u16{ bf16(1.0), bf16(-2.0), bf16(0.5), bf16(3.0) };
    const snap = raw_row;
    try t.expectEqual(@as(usize, 0), try wmc.BoundTap.tapBf16(null, 0, 0, &raw_row, 1));
    try t.expectEqualSlices(u16, &snap, &raw_row);

    // Active Inkling-2-Mini and Qwen4-MoE taps use inline stack buffer with zero heap allocations.
    for ([_]wmc.Family{ .inkling2_mini, .qwen4_moe }) |fam| {
        const prof = wmc.profileFor(fam).?;
        const w0 = try a.alloc(f32, prof.hidden);
        defer a.free(w0);
        const w1 = try a.alloc(f32, prof.hidden);
        defer a.free(w1);
        var prng = std.Random.DefaultPrng.init(if (fam == .inkling2_mini) 76981 else 76982);
        const rnd = prng.random();
        for (w0, w1) |*a0, *a1| {
            a0.* = @as(f32, @floatFromInt(rnd.intRangeAtMost(i32, -4, 4))) * 0.25;
            a1.* = @as(f32, @floatFromInt(rnd.intRangeAtMost(i32, -4, 4))) * 0.25;
        }
        const rows_n: u32 = 3;
        const rows = try a.alloc(u16, rows_n * prof.hidden);
        defer a.free(rows);
        for (rows) |*v| v.* = bf16(@as(f32, @floatFromInt(rnd.intRangeAtMost(i32, -8, 8))) * 0.125);
        const rows_before = try a.dupe(u16, rows);
        defer a.free(rows_before);

        for ([_]wr.Mode{ .dot, .cosine, .projection }) |mode| {
            const probes = [_]wsp.Probe{
                .{ .weights = w0, .bias = if (mode == .dot) 0.5 else 0 },
                .{ .weights = w1, .bias = if (mode == .dot) -0.75 else 0 },
            };
            const target_layer = prof.layers / 2;
            const admitted = (try wmc.admit(.{
                .readout_only = true,
                .mode = mode,
                .readout = .{ .layer = target_layer, .probes = &probes },
            }, .{
                .family = fam,
                .backend = .metal,
                .layers = prof.layers,
                .hidden = prof.hidden,
                .max_rows = 8,
            })).?;

            var slots: [16]wr.Reading = undefined;
            var sink = try wr.Sink.init(&slots);
            var tap = wmc.BoundTap.init(admitted, &sink, failing.allocator());

            // Untapped layer does zero work and zero allocations.
            try t.expectEqual(@as(usize, 0), try wmc.BoundTap.tapBf16(&tap, target_layer - 1, 10, rows, rows_n));
            try t.expectEqual(@as(u64, 0), tap.dispatches);

            // Oversized batch beyond admitted max_rows fails closed.
            try t.expectError(error.WspRowCount, wmc.BoundTap.tapBf16(&tap, target_layer, 10, rows, 9));

            // Tapped layer runs with zero heap allocations (FailingAllocator fail_index = 0).
            const written = try wmc.BoundTap.tapBf16(&tap, target_layer, 100, rows, rows_n);
            try t.expectEqual(@as(usize, rows_n * probes.len), written);
            try t.expectEqual(@as(u64, 1), tap.dispatches);
            try t.expectEqual(@as(u64, rows_n), tap.rows_tapped);
            try t.expectEqualSlices(u16, rows_before, rows);

            // Every reading matches the f64 core oracle within FP32 tolerance.
            for (0..rows_n) |r| {
                var ref: [2]f64 = undefined;
                try wr.readRowBf16(&admitted.plan, rows[r * prof.hidden ..][0..prof.hidden], &ref);
                for (0..probes.len) |pi| {
                    const reading = sink.get(r * probes.len + pi).?;
                    try t.expectEqual(@as(u64, 100 + r), reading.token);
                    try t.expectEqual(target_layer, reading.layer);
                    try t.expectEqual(@as(u8, @intCast(pi)), reading.probe);
                    const tol: f64 = if (mode == .dot) 1e-4 else 1e-5;
                    try t.expectApproxEqAbs(ref[pi], reading.value, tol);
                }
            }
        }
    }
}

test "WSP Metal contract: heap fallback cleans up on OOM without leaks" {
    const a = t.allocator;
    const prof = wm.Profile.qwen4_moe;
    const w = try a.alloc(f32, prof.hidden);
    defer a.free(w);
    @memset(w, 0.125);
    var probes: [wsp.max_probes]wsp.Probe = undefined;
    for (&probes) |*p| p.* = .{ .weights = w, .bias = 0 };
    const admitted = (try wmc.admit(.{
        .readout_only = true,
        .mode = .dot,
        .readout = .{ .layer = 4, .probes = &probes },
    }, .{
        .family = .qwen4_moe,
        .backend = .metal,
        .layers = prof.layers,
        .hidden = prof.hidden,
        .max_rows = 128,
    })).?;

    // 70 rows * 8 probes = 560 > inline_out_cap (512): exercises heap path and OOM refusal cleanly.
    const rows_n: u32 = 70;
    const rows = try a.alloc(u16, rows_n * prof.hidden);
    defer a.free(rows);
    @memset(rows, bf16(1.0));
    var slots: [8]wr.Reading = undefined;
    var sink = try wr.Sink.init(&slots);
    var oom = std.testing.FailingAllocator.init(a, .{ .fail_index = 0 });
    var tap_oom = wmc.BoundTap.init(admitted, &sink, oom.allocator());
    try t.expectError(error.OutOfMemory, wmc.BoundTap.tapBf16(&tap_oom, 4, 0, rows, rows_n));
    try t.expectEqual(@as(u64, 0), sink.pushed);

    var tap_ok = wmc.BoundTap.init(admitted, &sink, a);
    try t.expectEqual(@as(usize, 560), try wmc.BoundTap.tapBf16(&tap_ok, 4, 0, rows, rows_n));
    try t.expectEqual(@as(u64, 560), sink.pushed);
    try t.expectEqual(@as(u64, 552), sink.dropped());
}

test "WSP Metal contract: planted source controls hit once and fail static and runtime gates" {
    const a = t.allocator;
    const plain = metal_sources.core_wsp_readout;
    try wmc.verifyShaderSource(plain);

    const same = try wmc.applyControl(a, plain, .none);
    defer a.free(same);
    try t.expectEqualStrings(plain, same);

    for (std.enums.values(wmc.Mutation)) |m| {
        if (m == .none) continue;
        try t.expect(m.label().len > 0);
        const edited = try wmc.applyControl(a, plain, m);
        defer a.free(edited);
        try t.expect(!std.mem.eql(u8, plain, edited));
        // Re-applying the same mutation or applying to empty text fails closed.
        try t.expectError(error.ControlEditMissing, wmc.applyControl(a, edited, m));
        try t.expectError(error.ControlEditMissing, wmc.applyControl(a, "", m));
        // Static contract verifier rejects every planted mutation.
        const caught = if (wmc.verifyShaderSource(edited)) false else |_| true;
        try t.expect(caught);
    }

    // Runtime planted fault oracle proves each behavioral control diverges from clean emulateBf16.
    const width: u32 = 256;
    var w: [width]f32 = undefined;
    var row: [width]u16 = undefined;
    for (0..width) |i| {
        w[i] = if (i % 32 >= 16) 1.0 else 0.5;
        row[i] = bf16(if (i % 32 >= 16) 2.0 else 0.25);
    }
    const probes = [_]wsp.Probe{.{ .weights = &w, .bias = 1.5 }};
    const plan = try wr.Plan.init(.{ .readout_only = true, .mode = .dot, .readout = .{ .layer = 2, .probes = &probes } }, 40, width);

    var clean: [1]f32 = @splat(0);
    var faulty: [1]f32 = @splat(0);
    try t.expect(try wm.emulateBf16(&plan, 2, &row, 1, &clean, true));

    // Control 1: drop_readout_guard_bf16 executes even when readout_only = false.
    try t.expect(!(try wm.emulateBf16(&plan, 2, &row, 1, &faulty, false)));
    try t.expect(try wmc.emulateControlBf16(&plan, 2, &row, 1, &faulty, false, .drop_readout_guard_bf16));

    // Control 2: flip_dot_bias_sign diverges from clean bias + dot_sum.
    try t.expect(try wmc.emulateControlBf16(&plan, 2, &row, 1, &faulty, true, .flip_dot_bias_sign));
    try t.expect(clean[0] != faulty[0]);

    // Control 3: skip_simd_lane16 drops upper-half SIMD lane terms and diverges from clean reduction.
    try t.expect(try wmc.emulateControlBf16(&plan, 2, &row, 1, &faulty, true, .skip_simd_lane16));
    try t.expect(clean[0] != faulty[0]);
}
