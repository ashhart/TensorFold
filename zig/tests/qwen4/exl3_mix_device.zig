//! Exercise the production weighted-expert shader across one decode row and a prefill batch.
const std = @import("std");
const M = @import("metal");
const F = @import("qwen4").family;
const Storage = F.metal_gpu.Gpu(M).Storage;
const Mode = enum { precise, narrowed_control, invalid_extent };
const width = 2048;
const top = F.moe_contract.top;
const guard: u16 = 0x7fc1;

fn values(comptime T: type, buffer: M.Buffer) []T {
    return @as([*]T, @ptrCast(@alignCast(buffer.contents())))[0 .. buffer.length() / @sizeOf(T)];
}

pub fn run(b: *Storage) !void {
    const source = F.limits_sources.moe_source ++ @embedFile("../../src/families/qwen4/exl3_mix.metal");
    const lib = try M.Library.fromSource(b.device, source, M.CompileOptions.mlx());
    defer lib.deinit();
    const precise = try M.Pipeline.init(b.device, lib, "q4_mix_exl3", false);
    defer precise.deinit();
    const narrowed = try M.Pipeline.init(b.device, lib, "q4_mix", false);
    defer narrowed.deinit();
    for ([_]usize{ 1, 16 }) |rows| try checkRows(b, precise, narrowed, rows);
    std.debug.print("PASS Qwen4 EXL3 expert reduction: signed FP32 cancellation, BF16 and extent controls, end guards\n", .{});
}

fn checkRows(b: *Storage, precise: M.Pipeline, narrowed: M.Pipeline, rows: usize) !void {
    const cells = rows * width;
    const experts = try b.allocate(cells * top * @sizeOf(f32));
    defer experts.deinit();
    const rounded = try b.allocate(cells * top * @sizeOf(u16));
    defer rounded.deinit();
    const weights = try b.allocate(rows * top * @sizeOf(u16));
    defer weights.deinit();
    const shared = try b.allocate(cells * @sizeOf(u16));
    defer shared.deinit();
    const gates = try b.allocate(rows * @sizeOf(u16));
    defer gates.deinit();
    const output = try b.allocate((cells + 2) * @sizeOf(u16));
    defer output.deinit();
    for ([_]M.Buffer{ experts, rounded, weights, shared, gates }) |buf| @memset(buf.contents()[0..buf.length()], 0);

    for (0..rows) |r| {
        @memset(values(u16, weights)[r * top ..][0..2], 0x3f00);
        for (0..width) |col| {
            const sign: f32 = if (((r + col) & 1) == 0) 1 else -1;
            const i = r * top * width + col;
            values(f32, experts)[i] = sign * (1.0 + 1.0 / 1024.0);
            values(f32, experts)[i + width] = -sign;
            values(u16, rounded)[i] = @intCast(@as(u32, @bitCast(sign)) >> 16);
            values(u16, rounded)[i + width] = @intCast(@as(u32, @bitCast(-sign)) >> 16);
        }
    }
    for ([_]Mode{ .precise, .narrowed_control, .invalid_extent }) |mode| {
        @memset(values(u16, output), guard);
        const cb = b.queue.commandBuffer();
        const enc = cb.compute(.serial);
        enc.setPipeline(if (mode == .narrowed_control) narrowed else precise);
        const input = if (mode == .narrowed_control) rounded else experts;
        for ([_]M.Buffer{ input, weights, shared, gates, output }, 0..) |buf, index| enc.setBuffer(buf, 0, index);
        const dims: F.metal_experts.Mix = .{
            .width = width,
            .rows = @intCast(rows),
            .experts = @intCast(cells * top - @intFromBool(mode == .invalid_extent)),
            .weights = @intCast(rows * top),
            .shared = @intCast(cells),
            .gate = @intCast(rows),
            .out = @intCast(cells),
        };
        enc.setBytes(std.mem.asBytes(&dims), 5);
        enc.dispatchThreads(.{ .width = width, .height = rows }, .{ .width = 128 });
        enc.end();
        cb.commit();
        cb.wait();
        if (cb.failure() != null) return error.Exl3MixCommandFailed;
        for (values(u16, output), 0..) |got, i| {
            const expected: u16 = if (i >= cells) guard else switch (mode) {
                .invalid_extent => guard,
                .narrowed_control => 0,
                .precise => if (((i / width + i % width) & 1) == 0) 0x3a00 else 0xba00,
            };
            if (got != expected) return error.Exl3MixPrecisionOrBounds;
        }
    }
}
