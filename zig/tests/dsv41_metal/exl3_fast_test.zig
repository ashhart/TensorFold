//! End-to-end DeepSeek-V4.1 EXL3 fast MoE + fused epilogues + gate_fast parity against the exact TwoSum layer.
const std = @import("std");
const pkg = @import("dsv41_metal");
const fixture = @import("fixture.zig");

const testing = std.testing;

fn bf16ToF32(u: u16) f32 {
    return @bitCast(@as(u32, u) << 16);
}

fn maxRelBf16(got: []const u16, want: []const u16) f32 {
    var mag: f32 = 1.0;
    for (want) |u| mag = @max(mag, @abs(bf16ToF32(u)));
    var worst: f32 = 0.0;
    for (got, want) |gu, wu| worst = @max(worst, @abs(bf16ToF32(gu) - bf16ToF32(wu)) / mag);
    return worst;
}

fn maxRelF32(got: []const f32, want: []const f32) f32 {
    var mag: f32 = 1.0;
    for (want) |w| mag = @max(mag, @abs(w));
    var worst: f32 = 0.0;
    for (got, want) |g, w| worst = @max(worst, @abs(g - w) / mag);
    return worst;
}

test "dsv41 metal exl3 fast: full layer (gate_fast + moe16/moe128 + fused epilogues) matches exact TwoSum layer" {
    const a = testing.allocator;
    var c = fixture.config();
    c.format = .exl3;
    const r = try fixture.Rig.initWith(a, testing.io, c, 2048, 53);
    defer r.deinit();

    var p_w8 = try pkg.pipelines.Pipelines.loadWith(a, r.device, &r.c, .{ .exl3_fast = true, .exl3_moe128 = false });
    defer p_w8.deinit();
    var p_128 = try pkg.pipelines.Pipelines.loadWith(a, r.device, &r.c, .{ .exl3_fast = true, .exl3_moe128 = true });
    defer p_128.deinit();
    var p_fd = try pkg.pipelines.Pipelines.loadWith(a, r.device, &r.c, .{ .exl3_fast = true, .exl3_moe128 = false, .fast_decode = true });
    defer p_fd.deinit();
    try testing.expect(!p_w8.x3.?.fast.?.prefer_moe128);
    try testing.expect(p_128.x3.?.fast.?.prefer_moe128);
    try testing.expect(p_fd.x3.?.fast_decode != null);

    const p0: u32 = 1101;
    const w = &r.layers[1];
    const H = r.c.hidden;
    const E = r.c.experts;

    for ([_]u32{ 1, 5, 16 }) |rows| {
        fixture.fillInput(r, rows, 31 + rows);
        const x_in = try a.dupe(u16, r.io[0].slice(u16, rows * 4 * H));
        defer a.free(x_in);
        const pre_in = try a.dupe(f32, r.io[2].slice(f32, rows * 4));
        defer a.free(pre_in);
        try r.s.writeRows(&r.c, p0, rows);

        // 1. Exact TwoSum reference layer
        {
            fixture.fillPast(&r.c, &r.slot, p0, 7);
            const ctx = r.ctx(&r.slot, p0, rows);
            const pass = fixture.Pass.begin(r.queue);
            try pkg.layer.encode(&ctx, pass.e, w, .{ .x = r.streams()[0], .pre = r.pres()[0], .x_out = r.streams()[1], .pre_out = r.pres()[1] });
            try pass.finish();
        }
        const ref_out = try a.dupe(u16, r.io[1].slice(u16, rows * 4 * H));
        defer a.free(ref_out);
        const ref_logits = try a.dupe(f32, @as([*]const f32, @ptrCast(@alignCast(r.s.buf.contents() + r.s.logits.off)))[0 .. rows * E]);
        defer a.free(ref_logits);

        // 2. Fast path with BOTH 16-col W=8 and 128-col moe128
        for ([_]struct { name: []const u8, p: *const pkg.pipelines.Pipelines }{
            .{ .name = "16-col W=8", .p = &p_w8 },
            .{ .name = "128-col moe128", .p = &p_128 },
            .{ .name = "fast decode", .p = &p_fd },
        }) |mode| {
            fixture.fillPast(&r.c, &r.slot, p0, 7);
            @memcpy(r.io[0].slice(u16, rows * 4 * H), x_in);
            @memcpy(r.io[2].slice(f32, rows * 4), pre_in);
            var ctx = r.ctx(&r.slot, p0, rows);
            ctx.p = mode.p;
            const pass = fixture.Pass.begin(r.queue);
            try pkg.layer.encode(&ctx, pass.e, w, .{ .x = r.streams()[0], .pre = r.pres()[0], .x_out = r.streams()[1], .pre_out = r.pres()[1] });
            try pass.finish();

            const got_out = r.io[1].slice(u16, rows * 4 * H);
            const got_logits = @as([*]const f32, @ptrCast(@alignCast(r.s.buf.contents() + r.s.logits.off)))[0 .. rows * E];
            const err_logits = maxRelF32(got_logits, ref_logits);
            const err_out = maxRelBf16(got_out, ref_out);
            std.debug.print("PASS dsv41 metal exl3 fast layer (rows={d}, {s}): gate_fast rel={e:.2}, stream rel={e:.2}\n", .{ rows, mode.name, err_logits, err_out });
            try testing.expect(err_logits < 1e-4);
            try testing.expect(err_out < 2e-2);
        }
    }
}
