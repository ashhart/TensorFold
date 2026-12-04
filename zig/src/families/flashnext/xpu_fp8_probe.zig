//! Device diagnostic for the production FP8 routed-down kernels on Xe2.
const std = @import("std");
const core = @import("core");
const ze = @import("ze");
const ld = @import("xpu_load.zig");
const weights = @import("xpu_weights.zig");

const hidden = ld.geometry.qwen4_fp8.hidden;
const inputs = ld.geometry.qwen4_fp8.expert_width;
const rows = 17; // Dispatches the 32-row expert tile and tests its tail.
const scale_cols = inputs / 128;
const scale_count = (hidden / 128) * scale_cols;
const codeset = [_]u8{ 0, 1, 7, 0x08, 0x24, 0x38, 0x3b, 0xb8, 0xad, 0xbc };

pub fn run(gpa: std.mem.Allocator) !void {
    var gpu = try ze.Gpu.open(try ld.detectDeviceId());
    var d = ld.Dev.initFromGpu(gpu, ld.geometry.qwen4_fp8) catch |err| {
        gpu.close();
        return err;
    };
    defer d.g.close();

    const codes = try gpa.alloc(u8, hidden * inputs);
    defer gpa.free(codes);
    const tiled = try gpa.alloc(u8, codes.len);
    defer gpa.free(tiled);
    var scales: [scale_count]f32 = undefined;
    for (&scales, 0..) |*scale, i| scale.* = 0.173 + 0.019 * @as(f32, @floatFromInt(i % 23));
    for (codes, 0..) |*code, i| code.* = codeset[(i * 3 + i / inputs + i / 7) % codeset.len];
    weights.packTiles(1, codes, tiled, hidden, inputs);

    var x: [rows * inputs]u16 = undefined;
    const values = [_]f32{ -1, 0.125, 0, 0.25, -0.5, 1, 0.5, -0.0625 };
    for (&x, 0..) |*bits, i| bits.* = core.bf16_round.bits(values[(i * 3 + i / 11) % values.len]);
    const w = try d.upload(tiled);
    const s = try d.upload(std.mem.sliceAsBytes(&scales));
    const x_device = try d.upload(std.mem.sliceAsBytes(&x));
    const active = try d.upload(std.mem.asBytes(&@as(i32, 0)));
    const group = try d.upload(std.mem.asBytes(&@as(u32, rows << 16)));
    const counts = try d.upload(std.mem.asBytes(&[_]i32{ 1, 1 }));
    const y_bytes = rows * hidden * @sizeOf(f32);
    const y = try d.allocBuf(y_bytes);
    const readback: [*]f32 = @ptrCast(@alignCast(try d.g.hostAlloc(y_bytes)));
    const disabled_bias: ?*anyopaque = null;

    try d.launch(d.k.moe_down_1, .{ .x = hidden / 16 }, .{ x_device, active, counts, w, s, disabled_bias, y });
    try d.copy(readback, y, hidden * @sizeOf(f32));
    try d.sync();
    const decode = compare(readback[0..hidden], codes, &scales, x[0..inputs]);
    if (decode.failures != 0) {
        std.log.err("routed down decode: {d} mismatches, max abs {e}", .{ decode.failures, decode.worst });
        return error.Fp8DecodeOracleMismatch;
    }

    try d.launch(d.k.moe_down_dpas, .{ .x = hidden / 64 }, .{ x_device, group, counts, w, s, disabled_bias, y });
    try d.copy(readback, y, y_bytes);
    try d.sync();
    const prompt = compare(readback[0 .. rows * hidden], codes, &scales, &x);
    if (prompt.failures != 0) {
        std.log.err("routed down prompt: {d} mismatches, max abs {e}", .{ prompt.failures, prompt.worst });
        return error.Fp8PromptOracleMismatch;
    }

    var permuted = scales;
    std.mem.swap(f32, &permuted[0], &permuted[1]);
    const control_scale = try d.upload(std.mem.sliceAsBytes(&permuted));
    try d.launch(d.k.moe_down_1, .{ .x = hidden / 16 }, .{ x_device, active, counts, w, control_scale, disabled_bias, y });
    try d.copy(readback, y, hidden * @sizeOf(f32));
    try d.sync();
    const control = compare(readback[0..hidden], codes, &scales, x[0..inputs]);
    if (control.failures == 0) return error.Fp8ScaleControlPassed;
    std.debug.print("FP8 routed-down oracle: decode {d} values, prompt {d} values, max abs {e}/{e}, swapped-scale control red ({d} mismatches)\n", .{
        hidden, rows * hidden, decode.worst, prompt.worst, control.failures,
    });
}

fn compare(output: []const f32, codes: []const u8, scales: []const f32, x: []const u16) struct { failures: usize, worst: f64 } {
    var failures: usize = 0;
    var worst: f64 = 0;
    for (output, 0..) |word, at| {
        const col = at % hidden;
        const row = at / hidden;
        var want: f64 = 0;
        var mass: f64 = 0;
        for (0..inputs) |k| {
            const code = codes[col * inputs + k];
            const scale = scales[(col / 128) * scale_cols + k / 128];
            const exact: f32 = @floatCast(core.quant.fp8.e4m3(code));
            const w = ld.promote(core.bf16_round.bits(exact * scale));
            const product = @as(f64, w) * ld.promote(x[row * inputs + k]);
            want += product;
            mass += @abs(product);
        }
        const error_abs = @abs(@as(f64, word) - want);
        worst = @max(worst, error_abs);
        if (!std.math.isFinite(word) or error_abs > mass * 0x1p-19 + 0x1p-23) failures += 1;
    }
    return .{ .failures = failures, .worst = worst };
}
