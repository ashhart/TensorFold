//! GPU parity tests for pure Metal 3.2 EXL3 fast dense, narrow, routed (W=8 & moe128), batched, and SGMM.
const std = @import("std");
const mtl = @import("metal");
const ex = @import("exl3_projection.zig");
const fast = @import("exl3_fast.zig");
const sup = @import("exl3_fast_test_support.zig");
const sources = @import("kernel_sources");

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

test "pure Metal 3.2 routed MoE preserves frozen-main bytes, H3 and H4, W8 and moe128" {
    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    const baseline = @import("exl3_fast_baseline.zig");
    const text = try baseline.source(std.testing.allocator);
    defer std.testing.allocator.free(text);
    var p_ref = try fast.Pipelines.loadSource(device, text, .{});
    defer p_ref.deinit();
    var p_fast = try fast.Pipelines.load(device);
    defer p_fast.deinit();
    const k: usize = 512;
    const n: usize = 256;
    const widths = [_]u16{ 4, 4, 5, 6, 7, 8, 10, 12, 3 };
    var mats: [widths.len]MatrixFixture = undefined;
    var made: usize = 0;
    defer for (mats[0..made]) |mat| mat.deinit();
    for (widths, 0..) |h, i| {
        mats[i] = try MatrixFixture.init(device, k, n, h, if (i == 1) .mcg else .mul1, 0x2000 + i * 17, i == 3, (i & 1) == 1);
        made += 1;
    }
    const descs = try device.buffer(widths.len * @sizeOf(ex.ExpertDescriptor), mtl.ResourceOptions.shared);
    defer descs.deinit();
    for (mats, 0..) |mat, i| descs.slice(ex.ExpertDescriptor, widths.len)[i] = try ex.descriptor(mat.matrix);
    const experts: ex.Experts = .{ .descriptors = .{ .buffer = descs }, .count = widths.len, .k = k, .n = n };
    for ([_]usize{ 9, 25 }) |rows| {
        const routes = try device.buffer(rows * 4, mtl.ResourceOptions.shared);
        defer routes.deinit();
        const indirect = [_]u32{ 3, 2, 5, 0, 1, 4, 6, 7, 3, 2, 5, 3, 2, 5, 3, 2, 5, 3, 2, 5, 0, 4, 6, 7, 8 };
        for (routes.slice(u32, rows), 0..) |*v, i| v.* = if (rows == 9) @intCast(i) else indirect[i];
        const gather = try device.buffer(rows * 4, mtl.ResourceOptions.shared);
        defer gather.deinit();
        for (gather.slice(u32, rows), 0..) |*v, i| v.* = @intCast(i % 4);
        const scatter = try device.buffer(rows * 4, mtl.ResourceOptions.shared);
        defer scatter.deinit();
        for (scatter.slice(u32, rows), 0..) |*v, i| v.* = @intCast(rows - 1 - i);
        const x = try makeInput(device, if (rows == 9) 4 else rows, k);
        defer x.deinit();
        const y_ref = try device.buffer(rows * n * 4, mtl.ResourceOptions.shared);
        defer y_ref.deinit();
        const y_got = try device.buffer(rows * n * 4, mtl.ResourceOptions.shared);
        defer y_got.deinit();
        const scratch = try device.buffer(try fast.scratchBytes(k, n, rows, 1), mtl.ResourceOptions.shared);
        defer scratch.deinit();
        const r: ex.Rows = .{ .count = rows, .x_stride = k, .y_stride = n, .output = .f32, .routes = .{ .ids = .{ .buffer = routes } }, .input_ids = if (rows == 9) .{ .buffer = gather } else null, .input_rows = if (rows == 9) 4 else rows, .output_ids = .{ .buffer = scatter }, .output_rows = rows };
        for ([_]bool{ false, true }) |wide| {
            const off = try fast.sumsOffset(k, rows);
            {
                const cb = queue.commandBuffer();
                const e = cb.compute(.concurrent);
                for (mats) |mat| ex.useMatrix(e, mat.matrix);
                try fast.encode.encodeIndexed(&p_ref, e, experts, .{ .buffer = x }, .{ .buffer = y_ref }, .{ .buffer = scratch }, r, .{ .force_moe128 = wide });
                try complete(cb, e);
            }
            const sums = try std.testing.allocator.dupe(u8, scratch.contents()[off..][0 .. rows * n * 4]);
            defer std.testing.allocator.free(sums);
            {
                const cb = queue.commandBuffer();
                const e = cb.compute(.concurrent);
                for (mats) |mat| ex.useMatrix(e, mat.matrix);
                try fast.encode.encodeIndexed(&p_fast, e, experts, .{ .buffer = x }, .{ .buffer = y_got }, .{ .buffer = scratch }, r, .{ .force_moe128 = wide });
                try complete(cb, e);
            }
            try baseline.requireExact(sums, scratch.contents()[off..][0 .. rows * n * 4]);
            try baseline.requireExact(y_ref.slice(u8, rows * n * 4), y_got.slice(u8, rows * n * 4));
            std.debug.print("PASS frozen-main routed bytes rows={d} moe128={} H3/H4/mcg/unaligned/gather/scatter\n", .{ rows, wide });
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

test {
    _ = @import("exl3_fast_bucket_test.zig");
    _ = @import("exl3_fast_plan_test.zig");
    _ = @import("exl3_fast_mcg_test.zig");
    _ = @import("exl3_fast_rows_test.zig");
    _ = @import("exl3_fast_prompt_pairs.zig");
    _ = @import("exl3_fast_row_bits_test.zig");
}

test "pure Metal 3.2 routed_narrow32 matches routed_narrow bit-for-bit" {
    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    var p = try fast.Pipelines.load(device);
    defer p.deinit();
    const k: usize = 512;
    const n: usize = 1024;
    for ([_]u16{ 4, 5, 6, 8, 10, 12 }) |halves| {
        for ([_]ex.format.Codebook{ .mul1, .mcg }) |book| {
            if (halves == 5 and book == .mcg) continue;
            for ([_]bool{ false, true }) |unaligned| {
                const w = try MatrixFixture.init(device, k, n, halves, book, 0x4000 + halves + @as(u64, @intFromBool(unaligned)) * 7, unaligned, false);
                defer w.deinit();
                const descs = try device.buffer(@sizeOf(ex.ExpertDescriptor), mtl.ResourceOptions.shared);
                defer descs.deinit();
                descs.slice(ex.ExpertDescriptor, 1)[0] = try ex.descriptor(w.matrix);
                const experts: ex.Experts = .{ .descriptors = .{ .buffer = descs }, .count = 1, .k = k, .n = n };
                for (1..9) |rows| {
                    const routes = try device.buffer(rows * 4, mtl.ResourceOptions.shared);
                    defer routes.deinit();
                    for (routes.slice(u32, rows)) |*v| v.* = 0;
                    const x = try makeInput(device, rows, k);
                    defer x.deinit();
                    const scratch = try device.buffer(try fast.scratchBytes(k, n, rows, 1), mtl.ResourceOptions.shared);
                    defer scratch.deinit();
                    const r: ex.Rows = .{ .count = rows, .x_stride = k, .y_stride = n, .output = .f32, .routes = .{ .ids = .{ .buffer = routes } } };
                    const off = try fast.sumsOffset(k, rows);
                    var sums16: []u8 = undefined;
                    var sums32: []u8 = undefined;
                    {
                        const cb = queue.commandBuffer();
                        const e = cb.compute(.concurrent);
                        ex.useMatrix(e, w.matrix);
                        try fast.encode.encodeIndexed(&p, e, experts, .{ .buffer = x }, .{ .buffer = x }, .{ .buffer = scratch }, r, .{ .no_epilogue = true, .force_narrow16 = true });
                        try complete(cb, e);
                        sums16 = try std.testing.allocator.dupe(u8, scratch.contents()[off..][0 .. rows * n * 4]);
                    }
                    defer std.testing.allocator.free(sums16);
                    {
                        const cb = queue.commandBuffer();
                        const e = cb.compute(.concurrent);
                        ex.useMatrix(e, w.matrix);
                        try fast.encode.encodeIndexed(&p, e, experts, .{ .buffer = x }, .{ .buffer = x }, .{ .buffer = scratch }, r, .{ .no_epilogue = true, .force_narrow32 = true });
                        try complete(cb, e);
                        sums32 = try std.testing.allocator.dupe(u8, scratch.contents()[off..][0 .. rows * n * 4]);
                    }
                    defer std.testing.allocator.free(sums32);
                    if (!std.mem.eql(u8, sums16, sums32)) {
                        std.debug.print("FAIL main H={d} book={s} unaligned={} rows={d}\n", .{ halves, @tagName(book), unaligned, rows });
                        return error.MainMismatch;
                    }
                    try std.testing.expectEqualSlices(u8, sums16, sums32);
                }
            }
        }
    }
    {
        const w = try MatrixFixture.init(device, k, n, 6, .mul1, 0x5151, false, false);
        defer w.deinit();
        const descs = try device.buffer(@sizeOf(ex.ExpertDescriptor), mtl.ResourceOptions.shared);
        defer descs.deinit();
        descs.slice(ex.ExpertDescriptor, 1)[0] = try ex.descriptor(w.matrix);
        const experts: ex.Experts = .{ .descriptors = .{ .buffer = descs }, .count = 1, .k = k, .n = n };
        const routes = try device.buffer(8 * 4, mtl.ResourceOptions.shared);
        defer routes.deinit();
        for (routes.slice(u32, 8)) |*v| v.* = 0;
        const x = try makeInput(device, 8, k);
        defer x.deinit();
        const scratch8 = try device.buffer(try fast.scratchBytes(k, n, 8, 1), mtl.ResourceOptions.shared);
        defer scratch8.deinit();
        const r8: ex.Rows = .{ .count = 8, .x_stride = k, .y_stride = n, .output = .f32, .routes = .{ .ids = .{ .buffer = routes } } };
        {
            const cb = queue.commandBuffer();
            const e = cb.compute(.concurrent);
            ex.useMatrix(e, w.matrix);
            try fast.encode.encodeIndexed(&p, e, experts, .{ .buffer = x }, .{ .buffer = x }, .{ .buffer = scratch8 }, r8, .{ .no_epilogue = true, .force_narrow32 = true });
            try complete(cb, e);
        }
        const off8 = try fast.sumsOffset(k, 8);
        const sums8 = try std.testing.allocator.dupe(u8, scratch8.contents()[off8..][0 .. 8 * n * 4]);
        defer std.testing.allocator.free(sums8);
        for (0..8) |r| {
            const scratch1 = try device.buffer(try fast.scratchBytes(k, n, 1, 1), mtl.ResourceOptions.shared);
            defer scratch1.deinit();
            const r1: ex.Rows = .{ .count = 1, .x_stride = k, .y_stride = n, .output = .f32, .routes = .{ .ids = .{ .buffer = routes, .offset = r * 4 } } };
            {
                const cb = queue.commandBuffer();
                const e = cb.compute(.concurrent);
                ex.useMatrix(e, w.matrix);
                try fast.encode.encodeIndexed(&p, e, experts, .{ .buffer = x, .offset = r * k * 2 }, .{ .buffer = x, .offset = r * k * 2 }, .{ .buffer = scratch1 }, r1, .{ .no_epilogue = true, .force_narrow32 = true });
                try complete(cb, e);
            }
            const off1 = try fast.sumsOffset(k, 1);
            const sums1 = try std.testing.allocator.dupe(u8, scratch1.contents()[off1..][0 .. n * 4]);
            defer std.testing.allocator.free(sums1);
            if (!std.mem.eql(u8, sums1, sums8[r * n * 4 ..][0 .. n * 4])) {
                std.debug.print("FAIL row invariance r={d}\n", .{r});
                return error.RowInvarianceMismatch;
            }
            try std.testing.expectEqualSlices(u8, sums1, sums8[r * n * 4 ..][0 .. n * 4]);
        }
    }
    {
        const w = try MatrixFixture.init(device, k, n, 6, .mul1, 0x6161, false, false);
        defer w.deinit();
        var desc = try ex.descriptor(w.matrix);
        desc.reserved = @intCast(n - 16);
        const descs = try device.buffer(@sizeOf(ex.ExpertDescriptor), mtl.ResourceOptions.shared);
        defer descs.deinit();
        descs.slice(ex.ExpertDescriptor, 1)[0] = desc;
        const experts: ex.Experts = .{ .descriptors = .{ .buffer = descs }, .count = 1, .k = k, .n = n };
        const routes = try device.buffer(4 * 4, mtl.ResourceOptions.shared);
        defer routes.deinit();
        for (routes.slice(u32, 4)) |*v| v.* = 0;
        const x = try makeInput(device, 4, k);
        defer x.deinit();
        const scratch = try device.buffer(try fast.scratchBytes(k, n, 4, 1), mtl.ResourceOptions.shared);
        defer scratch.deinit();
        const r: ex.Rows = .{ .count = 4, .x_stride = k, .y_stride = n, .output = .f32, .routes = .{ .ids = .{ .buffer = routes } } };
        const off = try fast.sumsOffset(k, 4);
        var sums16: []u8 = &.{};
        defer std.testing.allocator.free(sums16);
        var sums32: []u8 = &.{};
        defer std.testing.allocator.free(sums32);
        @memset(scratch.slice(u8, scratch.length()), 0);
        {
            const cb = queue.commandBuffer();
            const e = cb.compute(.concurrent);
            ex.useMatrix(e, w.matrix);
            try fast.encode.encodeIndexed(&p, e, experts, .{ .buffer = x }, .{ .buffer = x }, .{ .buffer = scratch }, r, .{ .no_epilogue = true, .force_narrow16 = true });
            try complete(cb, e);
            sums16 = try std.testing.allocator.dupe(u8, scratch.contents()[off..][0 .. 4 * n * 4]);
        }
        @memset(scratch.slice(u8, scratch.length()), 0);
        {
            const cb = queue.commandBuffer();
            const e = cb.compute(.concurrent);
            ex.useMatrix(e, w.matrix);
            try fast.encode.encodeIndexed(&p, e, experts, .{ .buffer = x }, .{ .buffer = x }, .{ .buffer = scratch }, r, .{ .no_epilogue = true, .force_narrow32 = true });
            try complete(cb, e);
            sums32 = try std.testing.allocator.dupe(u8, scratch.contents()[off..][0 .. 4 * n * 4]);
        }
        if (!std.mem.eql(u8, sums16, sums32)) {
            std.debug.print("FAIL odd width H=6 reserved={d}\n", .{n - 16});
            return error.OddWidthMismatch;
        }
        try std.testing.expectEqualSlices(u8, sums16, sums32);
    }
    std.debug.print("PASS routed_narrow32 vs routed_narrow: 0-ULP H=4,5,6,8,10,12 mul1/mcg aligned/unaligned rows=1..8\n", .{});
}

fn h5GeneralSource(a: std.mem.Allocator) ![]u8 {
    const src = sources.core_exl3_fast;
    const narrow_from = "if (desc.halves == 5u)  { tf_exl3_fast_routed_step<5, W>";
    const narrow_to = "if (false)               { tf_exl3_fast_routed_step<5, W>";
    const wide_from = "if (desc.halves == 5u)  { TF_R32_STEP(5) return; }";
    const wide_to = "if (false)               { TF_R32_STEP(5) return; }";
    const n1 = std.mem.replacementSize(u8, src, narrow_from, narrow_to);
    const tmp = try a.alloc(u8, n1);
    defer a.free(tmp);
    if (std.mem.replace(u8, src, narrow_from, narrow_to, tmp) != 1) return error.H5SourceShape;
    const n2 = std.mem.replacementSize(u8, tmp, wide_from, wide_to);
    const out = try a.alloc(u8, n2);
    if (std.mem.replace(u8, tmp, wide_from, wide_to, out) != 1) return error.H5SourceShape;
    return out;
}

test "H5 routed narrow16 and narrow32 match the general fallback bit-for-bit" {
    const a = std.testing.allocator;
    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    var special = try fast.Pipelines.load(device);
    defer special.deinit();
    const general_src = try h5GeneralSource(a);
    defer a.free(general_src);
    var general = try fast.Pipelines.loadSource(device, general_src, .{});
    defer general.deinit();
    const k: usize = 512;
    const n: usize = 1024;
    for ([_]bool{ false, true }) |unaligned| {
        const w = try MatrixFixture.init(device, k, n, 5, .mul1, 0x5150 + @as(u64, @intFromBool(unaligned)), unaligned, false);
        defer w.deinit();
        const descs = try device.buffer(@sizeOf(ex.ExpertDescriptor), mtl.ResourceOptions.shared);
        defer descs.deinit();
        descs.slice(ex.ExpertDescriptor, 1)[0] = try ex.descriptor(w.matrix);
        const experts: ex.Experts = .{ .descriptors = .{ .buffer = descs }, .count = 1, .k = k, .n = n };
        for (1..9) |rows| {
            const routes = try device.buffer(rows * 4, mtl.ResourceOptions.shared);
            defer routes.deinit();
            for (routes.slice(u32, rows)) |*v| v.* = 0;
            const x = try makeInput(device, rows, k);
            defer x.deinit();
            const scratch = try device.buffer(try fast.scratchBytes(k, n, rows, 1), mtl.ResourceOptions.shared);
            defer scratch.deinit();
            const r: ex.Rows = .{ .count = rows, .x_stride = k, .y_stride = n, .output = .f32, .routes = .{ .ids = .{ .buffer = routes } } };
            const off = try fast.sumsOffset(k, rows);
            const bytes = rows * n * 4;
            for ([_]bool{ false, true }) |wide| {
                const opts: fast.encode.Options = if (wide)
                    .{ .no_epilogue = true, .force_narrow32 = true }
                else
                    .{ .no_epilogue = true, .force_narrow16 = true };
                var got: []u8 = undefined;
                var want: []u8 = undefined;
                {
                    const cb = queue.commandBuffer();
                    const e = cb.compute(.concurrent);
                    ex.useMatrix(e, w.matrix);
                    try fast.encode.encodeIndexed(&special, e, experts, .{ .buffer = x }, .{ .buffer = x }, .{ .buffer = scratch }, r, opts);
                    try complete(cb, e);
                    got = try a.dupe(u8, scratch.contents()[off..][0..bytes]);
                }
                defer a.free(got);
                {
                    const cb = queue.commandBuffer();
                    const e = cb.compute(.concurrent);
                    ex.useMatrix(e, w.matrix);
                    try fast.encode.encodeIndexed(&general, e, experts, .{ .buffer = x }, .{ .buffer = x }, .{ .buffer = scratch }, r, opts);
                    try complete(cb, e);
                    want = try a.dupe(u8, scratch.contents()[off..][0..bytes]);
                }
                defer a.free(want);
                try std.testing.expectEqualSlices(u8, want, got);
            }
        }
    }
    std.debug.print("PASS H5 general fallback vs narrow16/narrow32: 0-ULP rows=1..8 aligned/unaligned\n", .{});
}
