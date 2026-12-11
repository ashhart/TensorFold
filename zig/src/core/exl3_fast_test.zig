//! GPU parity tests for pure Metal 3.2 EXL3 fast dense, narrow, routed (W=8 & moe128), batched, and SGMM.
const std = @import("std");
const mtl = @import("metal");
const ex = @import("exl3_projection.zig");
const fast = @import("exl3_fast.zig");
const sup = @import("exl3_fast_test_support.zig");

const MatrixFixture = sup.MatrixFixture;
const makeInput = sup.makeInput;
const maxRelErr = sup.maxRelErr;
const complete = sup.complete;

test {
    _ = fast.dispatch;
    _ = fast;
    _ = @import("exl3_fast_epilogue_test.zig");
}

test "pure Metal 3.2 fast_dense and fast_narrow match exact baseline across H={6,8,10,12}, R=1..7" {
    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    var p_ref = try ex.Pipelines.load(device);
    defer p_ref.deinit();
    var p_fast = try fast.Pipelines.load(device);
    defer p_fast.deinit();

    const k: usize = 512;
    const n: usize = 256;
    const x = try makeInput(device, 8, k + 16);
    defer x.deinit();
    const y_ref = try device.buffer(8 * (n + 8) * 4, mtl.ResourceOptions.shared);
    defer y_ref.deinit();
    const y_got = try device.buffer(8 * (n + 8) * 4, mtl.ResourceOptions.shared);
    defer y_got.deinit();
    const scratch = try device.buffer(try fast.scratchBytes(k, n, 8, 4), mtl.ResourceOptions.shared);
    defer scratch.deinit();
    const out_ids = try device.buffer(8 * 4, mtl.ResourceOptions.shared);
    defer out_ids.deinit();
    @memcpy(out_ids.slice(u32, 8), &[_]u32{ 6, 4, 2, 0, 7, 5, 3, 1 });

    for ([_]u16{ 6, 8, 10, 12 }) |halves| {
        for ([_]bool{ false, true }) |unaligned| {
            const w = try MatrixFixture.init(device, k, n, halves, .mul1, 0x1000 + halves + @as(u64, @intFromBool(unaligned)) * 99, unaligned, halves == 8);
            defer w.deinit();
            for ([_]usize{ 1, 2, 3, 4, 5, 6, 7 }) |rows| {
                const r: ex.Rows = .{
                    .count = rows,
                    .x_stride = k + 16,
                    .y_stride = n + 8,
                    .output = .f32,
                    .output_ids = if (rows == 5) .{ .buffer = out_ids } else null,
                    .output_rows = 8,
                };
                {
                    const cb = queue.commandBuffer();
                    const e = cb.compute(.concurrent);
                    try ex.encode(&p_ref, e, w.matrix, .{ .buffer = x, .offset = 32 }, .{ .buffer = y_ref }, .{ .buffer = scratch }, r);
                    try complete(cb, e);
                }
                for ([_]bool{ false, true }) |force_narrow| {
                    p_fast.narrow_n = if (force_narrow) 8192 else 0;
                    const cb = queue.commandBuffer();
                    const e = cb.compute(.concurrent);
                    try fast.encode.encodeDense(&p_fast, e, w.matrix, .{ .buffer = x, .offset = 32 }, .{ .buffer = y_got }, .{ .buffer = scratch }, r, .{ .force_narrow = force_narrow });
                    try complete(cb, e);
                    const len = if (rows == 5) 8 * (n + 8) else rows * (n + 8);
                    const err = maxRelErr(y_got.slice(f32, len), y_ref.slice(f32, len));
                    if (err > 1e-4) {
                        std.debug.print("FAIL dense H={d} rows={d} unaligned={} narrow={}: err={e}\n", .{ halves, rows, unaligned, force_narrow, err });
                        return error.FastDenseMismatch;
                    }
                }
            }
        }
    }
    std.debug.print("PASS dense fast_dense + fast_narrow (H=6,8,10,12 x R=1..7 x aligned/unaligned x splitK x scatter)\n", .{});
}

test "pure Metal 3.2 routed MoE (direct + ALL 6 indirect buckets) matches exact baseline for BOTH 16-col W=8 and moe128" {
    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    var p_ref = try ex.Pipelines.load(device);
    defer p_ref.deinit();
    var p_fast = try fast.Pipelines.load(device);
    defer p_fast.deinit();

    const k: usize = 512;
    const n: usize = 256;
    const widths = [_]u16{ 4, 4, 5, 6, 7, 8, 10, 12 };
    var mats: [8]MatrixFixture = undefined;
    for (widths, 0..) |h, i| {
        mats[i] = try MatrixFixture.init(device, k, n, h, if (i == 1) .mcg else .mul1, 0x2000 + i * 17, i == 3, (i & 1) == 1);
    }
    defer for (mats) |m| m.deinit();
    const descs = try device.buffer(8 * @sizeOf(ex.ExpertDescriptor), mtl.ResourceOptions.shared);
    defer descs.deinit();
    for (mats, 0..) |m, i| descs.slice(ex.ExpertDescriptor, 8)[i] = try ex.descriptor(m.matrix);
    const exp: ex.Experts = .{ .descriptors = .{ .buffer = descs }, .count = 8, .k = k, .n = n };

    // 1. Direct routed (8 rows < 15): both 16-col routed_narrow and moe128_direct with gather + scatter.
    {
        const routes = try device.buffer(8 * 4, mtl.ResourceOptions.shared);
        defer routes.deinit();
        @memcpy(routes.slice(u32, 8), &[_]u32{ 0, 1, 2, 3, 4, 5, 6, 7 });
        const gather = try device.buffer(8 * 4, mtl.ResourceOptions.shared);
        defer gather.deinit();
        @memcpy(gather.slice(u32, 8), &[_]u32{ 3, 2, 1, 0, 2, 3, 0, 1 });
        const scatter = try device.buffer(8 * 4, mtl.ResourceOptions.shared);
        defer scatter.deinit();
        @memcpy(scatter.slice(u32, 8), &[_]u32{ 7, 6, 5, 4, 3, 2, 1, 0 });
        const x = try makeInput(device, 4, k);
        defer x.deinit();
        const y_ref = try device.buffer(8 * n * 4, mtl.ResourceOptions.shared);
        defer y_ref.deinit();
        const y_got = try device.buffer(8 * n * 4, mtl.ResourceOptions.shared);
        defer y_got.deinit();
        const scratch = try device.buffer(try fast.scratchBytes(k, n, 8, 1), mtl.ResourceOptions.shared);
        defer scratch.deinit();
        const r: ex.Rows = .{
            .count = 8,
            .x_stride = k,
            .y_stride = n,
            .output = .f32,
            .routes = .{ .ids = .{ .buffer = routes }, .repeat = 2 },
            .input_ids = .{ .buffer = gather },
            .output_ids = .{ .buffer = scatter },
            .input_rows = 4,
            .output_rows = 8,
        };
        {
            const cb = queue.commandBuffer();
            const e = cb.compute(.concurrent);
            for (mats) |m| ex.useMatrix(e, m.matrix);
            try ex.encodeIndexed(&p_ref, e, exp, .{ .buffer = x }, .{ .buffer = y_ref }, .{ .buffer = scratch }, r);
            try complete(cb, e);
        }
        for ([_]bool{ false, true }) |use_moe128| {
            const cb = queue.commandBuffer();
            const e = cb.compute(.concurrent);
            for (mats) |m| ex.useMatrix(e, m.matrix);
            try fast.encode.encodeIndexed(&p_fast, e, exp, .{ .buffer = x }, .{ .buffer = y_got }, .{ .buffer = scratch }, r, .{ .force_moe128 = use_moe128 });
            try complete(cb, e);
            const err = maxRelErr(y_got.slice(f32, 8 * n), y_ref.slice(f32, 8 * n));
            try std.testing.expect(err < 1e-4);
            std.debug.print("PASS direct routed (moe128={}, mixed widths 4..12 + mcg + gather/scatter): maxRelErr={e}\n", .{ use_moe128, err });
        }
    }

    // 2. Indirect-bucketed MoE (24 rows, all 6 buckets) on both 16-col W=8 and moe128.
    {
        const m_rows: usize = 24;
        const r_ids = try device.buffer(m_rows * 4, mtl.ResourceOptions.shared);
        defer r_ids.deinit();
        @memcpy(r_ids.slice(u32, m_rows), &[_]u32{ 3, 2, 5, 0, 1, 4, 6, 7, 3, 2, 5, 3, 2, 5, 3, 2, 5, 3, 2, 5, 0, 4, 6, 7 });
        const sc = try device.buffer(m_rows * 4, mtl.ResourceOptions.shared);
        defer sc.deinit();
        for (sc.slice(u32, m_rows), 0..) |*v, i| v.* = @intCast(m_rows - 1 - i);
        const x2 = try makeInput(device, m_rows, k);
        defer x2.deinit();
        const y_ref = try device.buffer(m_rows * n * 4, mtl.ResourceOptions.shared);
        defer y_ref.deinit();
        const y_got = try device.buffer(m_rows * n * 4, mtl.ResourceOptions.shared);
        defer y_got.deinit();
        const scr = try device.buffer(try fast.scratchBytes(k, n, m_rows, 1), mtl.ResourceOptions.shared);
        defer scr.deinit();
        const rr: ex.Rows = .{
            .count = m_rows,
            .x_stride = k,
            .y_stride = n,
            .output = .f32,
            .routes = .{ .ids = .{ .buffer = r_ids } },
            .output_ids = .{ .buffer = sc },
            .output_rows = m_rows,
        };
        {
            const cb = queue.commandBuffer();
            const e = cb.compute(.concurrent);
            for (mats) |m| ex.useMatrix(e, m.matrix);
            try ex.encodeIndexed(&p_ref, e, exp, .{ .buffer = x2 }, .{ .buffer = y_ref }, .{ .buffer = scr }, rr);
            try complete(cb, e);
        }
        for ([_]bool{ false, true }) |use_moe128| {
            const cb = queue.commandBuffer();
            const e = cb.compute(.concurrent);
            for (mats) |m| ex.useMatrix(e, m.matrix);
            try fast.encode.encodeIndexed(&p_fast, e, exp, .{ .buffer = x2 }, .{ .buffer = y_got }, .{ .buffer = scr }, rr, .{ .force_moe128 = use_moe128 });
            try complete(cb, e);
            const err = maxRelErr(y_got.slice(f32, m_rows * n), y_ref.slice(f32, m_rows * n));
            try std.testing.expect(err < 1e-4);
            std.debug.print("PASS indirect-bucketed MoE ALL 6 buckets (moe128={}, H6 R1/R4, H5, H8, H4, other+mcg+scatter): maxRelErr={e}\n", .{ use_moe128, err });
        }
    }
}

test "pure Metal 3.2 fast_batched and sgmm_prefill (16/32/64 dense + grouped MoE) match exact baseline" {
    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    var p_ref = try ex.Pipelines.load(device);
    defer p_ref.deinit();
    var p_fast = try fast.Pipelines.load(device);
    defer p_fast.deinit();

    const k: usize = 512;
    const n: usize = 256;

    // 1. Batched multi-row (wo_a 8 groups step=8, shared_fused 2 mats step=1, R=2..6)
    {
        var mats: [8]MatrixFixture = undefined;
        for (0..8) |i| mats[i] = try MatrixFixture.init(device, k, n, if (i < 2) 12 else 8, .mul1, 0x3000 + i * 31, false, false);
        defer for (mats) |m| m.deinit();
        const descs = try device.buffer(8 * @sizeOf(ex.ExpertDescriptor), mtl.ResourceOptions.shared);
        defer descs.deinit();
        for (mats, 0..) |m, i| descs.slice(ex.ExpertDescriptor, 8)[i] = try ex.descriptor(m.matrix);
        for ([_]struct { experts: usize, step: u32 }{ .{ .experts = 8, .step = 8 }, .{ .experts = 2, .step = 1 } }) |cfg| {
            for ([_]usize{ 2, 3, 4, 5, 6 }) |total_r| {
                const count = total_r * cfg.experts;
                const routes = try device.buffer(count * 4, mtl.ResourceOptions.shared);
                defer routes.deinit();
                const rs = routes.slice(u32, count);
                if (cfg.step == 1) {
                    for (0..cfg.experts) |g| for (0..total_r) |rr| {
                        rs[g * total_r + rr] = @intCast(g);
                    };
                } else {
                    for (0..total_r) |rr| for (0..cfg.experts) |g| {
                        rs[rr * cfg.experts + g] = @intCast(g);
                    };
                }
                const x = try makeInput(device, count, k);
                defer x.deinit();
                const y_ref = try device.buffer(count * n * 4, mtl.ResourceOptions.shared);
                defer y_ref.deinit();
                const y_got = try device.buffer(count * n * 4, mtl.ResourceOptions.shared);
                defer y_got.deinit();
                const scr = try device.buffer(try fast.scratchBytes(k, n, count, 1), mtl.ResourceOptions.shared);
                defer scr.deinit();
                const exp: ex.Experts = .{ .descriptors = .{ .buffer = descs }, .count = cfg.experts, .k = k, .n = n };
                const r: ex.Rows = .{ .count = count, .x_stride = k, .y_stride = n, .output = .f32, .routes = .{ .ids = .{ .buffer = routes }, .repeat = 1 } };
                {
                    const cb = queue.commandBuffer();
                    const e = cb.compute(.concurrent);
                    for (mats[0..cfg.experts]) |m| ex.useMatrix(e, m.matrix);
                    try ex.encodeIndexed(&p_ref, e, exp, .{ .buffer = x }, .{ .buffer = y_ref }, .{ .buffer = scr }, r);
                    try complete(cb, e);
                }
                {
                    const cb = queue.commandBuffer();
                    const e = cb.compute(.concurrent);
                    for (mats[0..cfg.experts]) |m| ex.useMatrix(e, m.matrix);
                    try fast.encode.encodeBatched(&p_fast, e, exp, .{ .buffer = x }, .{ .buffer = y_got }, .{ .buffer = scr }, r, cfg.step, .{});
                    try complete(cb, e);
                }
                const err = maxRelErr(y_got.slice(f32, count * n), y_ref.slice(f32, count * n));
                try std.testing.expect(err < 1e-4);
            }
        }
        std.debug.print("PASS fast_batched (wo_a 8xR and shared_fused 2xR for R=2..6)\n", .{});
    }

    // 2. SGMM prefill 16/32/64 dense (R=9, 16, 32, 65, H=5,6,8,10,12) + grouped MoE (128 padded rows)
    {
        for ([_]u16{ 5, 6, 8, 10, 12 }) |halves| {
            const w = try MatrixFixture.init(device, k, n, halves, .mul1, 0x4000 + halves, false, false);
            defer w.deinit();
            for ([_]usize{ 9, 16, 32, 65 }) |rows| {
                const x = try makeInput(device, rows, k);
                defer x.deinit();
                const y_ref = try device.buffer(rows * n * 4, mtl.ResourceOptions.shared);
                defer y_ref.deinit();
                const y_got = try device.buffer(rows * n * 4, mtl.ResourceOptions.shared);
                defer y_got.deinit();
                const scr = try device.buffer(try fast.scratchBytes(k, n, rows, 4), mtl.ResourceOptions.shared);
                defer scr.deinit();
                const r: ex.Rows = .{ .count = rows, .x_stride = k, .y_stride = n, .output = .f32 };
                {
                    const cb = queue.commandBuffer();
                    const e = cb.compute(.concurrent);
                    try ex.encode(&p_ref, e, w.matrix, .{ .buffer = x }, .{ .buffer = y_ref }, .{ .buffer = scr }, r);
                    try complete(cb, e);
                }
                {
                    const cb = queue.commandBuffer();
                    const e = cb.compute(.concurrent);
                    try fast.encode.encodeDense(&p_fast, e, w.matrix, .{ .buffer = x }, .{ .buffer = y_got }, .{ .buffer = scr }, r, .{});
                    try complete(cb, e);
                }
                const err = maxRelErr(y_got.slice(f32, rows * n), y_ref.slice(f32, rows * n));
                try std.testing.expect(err < 1e-4);
            }
        }
        const w0 = try MatrixFixture.init(device, k, n, 6, .mul1, 0x5001, false, false);
        defer w0.deinit();
        const w1 = try MatrixFixture.init(device, k, n, 8, .mul1, 0x5002, false, false);
        defer w1.deinit();
        const descs = try device.buffer(2 * @sizeOf(ex.ExpertDescriptor), mtl.ResourceOptions.shared);
        defer descs.deinit();
        descs.slice(ex.ExpertDescriptor, 2)[0] = try ex.descriptor(w0.matrix);
        descs.slice(ex.ExpertDescriptor, 2)[1] = try ex.descriptor(w1.matrix);
        const rows: usize = 128;
        const routes = try device.buffer(rows * 4, mtl.ResourceOptions.shared);
        defer routes.deinit();
        const gather = try device.buffer(rows * 4, mtl.ResourceOptions.shared);
        defer gather.deinit();
        const scatter = try device.buffer(rows * 4, mtl.ResourceOptions.shared);
        defer scatter.deinit();
        for (0..rows) |i| {
            const valid = (i < 45) or (i >= 64 and i < 90);
            routes.slice(u32, rows)[i] = if (!valid) std.math.maxInt(u32) else if (i < 64) 0 else 1;
            gather.slice(u32, rows)[i] = @intCast(i % 16);
            scatter.slice(u32, rows)[i] = @intCast(i);
        }
        const x = try makeInput(device, 16, k);
        defer x.deinit();
        const y_ref = try device.buffer(rows * n * 4, mtl.ResourceOptions.shared);
        defer y_ref.deinit();
        const y_got = try device.buffer(rows * n * 4, mtl.ResourceOptions.shared);
        defer y_got.deinit();
        @memset(y_ref.slice(u8, rows * n * 4), 0);
        @memset(y_got.slice(u8, rows * n * 4), 0);
        const scr = try device.buffer(try fast.scratchBytes(k, n, rows, 1), mtl.ResourceOptions.shared);
        defer scr.deinit();
        const exp: ex.Experts = .{ .descriptors = .{ .buffer = descs }, .count = 2, .k = k, .n = n };
        const r: ex.Rows = .{
            .count = rows,
            .x_stride = k,
            .y_stride = n,
            .output = .f32,
            .grouped = true,
            .routes = .{ .ids = .{ .buffer = routes } },
            .input_ids = .{ .buffer = gather },
            .output_ids = .{ .buffer = scatter },
            .input_rows = 16,
            .output_rows = rows,
        };
        {
            const cb = queue.commandBuffer();
            const e = cb.compute(.concurrent);
            ex.useMatrix(e, w0.matrix);
            ex.useMatrix(e, w1.matrix);
            try ex.encodeIndexed(&p_ref, e, exp, .{ .buffer = x }, .{ .buffer = y_ref }, .{ .buffer = scr }, r);
            try complete(cb, e);
        }
        {
            const cb = queue.commandBuffer();
            const e = cb.compute(.concurrent);
            ex.useMatrix(e, w0.matrix);
            ex.useMatrix(e, w1.matrix);
            try fast.encode.encodeIndexed(&p_fast, e, exp, .{ .buffer = x }, .{ .buffer = y_got }, .{ .buffer = scr }, r, .{});
            try complete(cb, e);
        }
        const err = maxRelErr(y_got.slice(f32, rows * n), y_ref.slice(f32, rows * n));
        try std.testing.expect(err < 1e-4);
        std.debug.print("PASS sgmm_prefill dense (16/32/64 x H=5..12) + grouped MoE (128 padded rows): maxRelErr={e}\n", .{err});
    }
}
