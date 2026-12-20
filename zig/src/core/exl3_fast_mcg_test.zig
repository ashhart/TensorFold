//! GPU checks: register-only mcg decode equals the codebook table; routed bytes hold with that table poisoned.
const std = @import("std");
const t = std.testing;
const mtl = @import("metal");
const sources = @import("kernel_sources");
const ex = @import("exl3_projection.zig");
const fast = @import("exl3_fast.zig");
const baseline = @import("exl3_fast_baseline.zig");
const sup = @import("exl3_fast_test_support.zig");

const values_kernel =
    \\
    \\[[kernel]] void tf_exl3_fast_mcg_values(device half* out [[buffer(0)]],
    \\    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    \\  const uint state = tg.x * 256u + tid;
    \\  out[state] = tf_fast_mcg(ushort(state));
    \\}
    \\
;

test "pure Metal 3.2 inline mcg decode equals the CPU codebook table for all 65536 states" {
    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    const text = try std.mem.concat(t.allocator, u8, &.{ sources.core_exl3_fast, values_kernel });
    defer t.allocator.free(text);
    const lib = try mtl.Library.fromSource(device, text, mtl.CompileOptions.mlx());
    defer lib.deinit();
    const pipe = try mtl.Pipeline.init(device, lib, "tf_exl3_fast_mcg_values", false);
    defer pipe.deinit();
    const out = try device.buffer(65536 * 2, mtl.ResourceOptions.shared);
    defer out.deinit();
    @memset(out.slice(u16, 65536), 0x7e00);
    const table = try fast.populateCodebookTable(device);
    defer table.deinit();
    const cb = queue.commandBuffer();
    const e = cb.compute(.serial);
    e.setPipeline(pipe);
    e.setBuffer(out, 0, 0);
    e.dispatchGroups(.{ .width = 256 }, .{ .width = 256 });
    try sup.complete(cb, e);
    const got = out.slice(u16, 65536);
    const served = table.slice(u16, 3 * 65536)[65536..][0..65536];
    for (got, served, 0..) |g, w, s| {
        const cpu: u16 = @bitCast(ex.decoder.value(.mcg, @intCast(s)));
        if (g != w or g != cpu) {
            std.debug.print("FAIL mcg state={d}: inline={x} table={x} cpu={x}\n", .{ s, g, w, cpu });
            return error.InlineMcgMismatch;
        }
    }
    std.debug.print("PASS inline mcg decode: 65536/65536 states equal the CPU table bits\n", .{});
}

const Launch = struct { name: []const u8, opts: fast.encode.Options };

test "pure Metal 3.2 routed mcg keeps table-path bytes without reading the table, every routed launch" {
    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    const text = try baseline.source(t.allocator);
    defer t.allocator.free(text);
    var p_ref = try fast.Pipelines.loadSource(device, text, .{});
    defer p_ref.deinit();
    var p_fast = try fast.Pipelines.load(device);
    defer p_fast.deinit();
    @memset(p_fast.codebook_table.slice(u16, 3 * 65536)[65536..][0..65536], 0x7e00);
    var p_ctl = p_ref;
    p_ctl.codebook_table = p_fast.codebook_table;
    const k: usize = 512;
    const n: usize = 256;
    // Nine mcg experts over every walk, then mul1 and 3inst experts that must keep their own decode.
    const widths = [_]u16{ 5, 5, 3, 4, 6, 7, 8, 10, 12, 5, 6 };
    var mats: [widths.len]sup.MatrixFixture = undefined;
    var made: usize = 0;
    defer for (mats[0..made]) |mat| mat.deinit();
    for (widths, 0..) |h, i| {
        const book: ex.format.Codebook = if (i < 9) .mcg else if (i == 9) .mul1 else .inst3;
        mats[i] = try sup.MatrixFixture.init(device, k, n, h, book, 0x6000 + i * 23, i == 1 or i == 4, (i & 1) == 1);
        made += 1;
    }
    const descs = try device.buffer(widths.len * @sizeOf(ex.ExpertDescriptor), mtl.ResourceOptions.shared);
    defer descs.deinit();
    for (mats, 0..) |mat, i| descs.slice(ex.ExpertDescriptor, widths.len)[i] = try ex.descriptor(mat.matrix);
    const experts: ex.Experts = .{ .descriptors = .{ .buffer = descs }, .count = widths.len, .k = k, .n = n };
    const launches = [_]Launch{
        .{ .name = "narrow16", .opts = .{ .force_moe128 = false, .force_narrow16 = true } },
        .{ .name = "narrow32", .opts = .{ .force_moe128 = false, .force_narrow32 = true } },
        .{ .name = "moe128 direct", .opts = .{ .force_moe128 = true } },
        .{ .name = "bucketed", .opts = .{ .force_moe128 = false, .force_bucketed = true } },
        .{ .name = "moe128 bucketed", .opts = .{ .force_moe128 = true, .force_bucketed = true } },
    };
    for ([_]usize{ 1, 12, 25 }) |rows| {
        const routes = try device.buffer(rows * 4, mtl.ResourceOptions.shared);
        defer routes.deinit();
        for (routes.slice(u32, rows), 0..) |*v, i| v.* = @intCast((i * 7 + 3) % widths.len);
        const x = try sup.makeInput(device, rows, k);
        defer x.deinit();
        const y_ref = try device.buffer(rows * n * 4, mtl.ResourceOptions.shared);
        defer y_ref.deinit();
        const y_got = try device.buffer(rows * n * 4, mtl.ResourceOptions.shared);
        defer y_got.deinit();
        const scratch = try device.buffer(try fast.scratchBytes(k, n, rows, 1), mtl.ResourceOptions.shared);
        defer scratch.deinit();
        const r: ex.Rows = .{ .count = rows, .x_stride = k, .y_stride = n, .output = .f32, .routes = .{ .ids = .{ .buffer = routes } } };
        const off = try fast.sumsOffset(k, rows);
        for (launches) |launch| {
            // Fifteen rows and more always plan, so only the bucketed launches run there.
            if (rows >= 15 and !launch.opts.force_bucketed) continue;
            var sums: [3][]u8 = undefined;
            var kept: usize = 0;
            defer for (sums[0..kept]) |s| t.allocator.free(s);
            for ([_]*const fast.Pipelines{ &p_ref, &p_ctl, &p_fast }, [_]mtl.Buffer{ y_ref, y_got, y_got }) |p, y| {
                @memset(scratch.contents()[off..][0 .. rows * n * 4], 0xa5);
                const cb = queue.commandBuffer();
                const e = cb.compute(.concurrent);
                for (mats) |mat| ex.useMatrix(e, mat.matrix);
                try fast.encode.encodeIndexed(p, e, experts, .{ .buffer = x }, .{ .buffer = y }, .{ .buffer = scratch }, r, launch.opts);
                try sup.complete(cb, e);
                sums[kept] = try t.allocator.dupe(u8, scratch.contents()[off..][0 .. rows * n * 4]);
                kept += 1;
            }
            try t.expectError(error.DefaultOutputChanged, baseline.requireExact(sums[0], sums[1]));
            try baseline.requireExact(sums[0], sums[2]);
            try baseline.requireExact(y_ref.slice(u8, rows * n * 4), y_got.slice(u8, rows * n * 4));
            for (y_got.slice(f32, rows * n)) |v| try t.expect(std.math.isFinite(v));
            std.debug.print("PASS routed mcg bytes with a poisoned mcg table rows={d} {s}; table control red\n", .{ rows, launch.name });
        }
    }
}
