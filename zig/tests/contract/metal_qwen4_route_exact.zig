//! Qwen4 q4_route (32 lanes) against main's insertion sort, both from one Metal library on the same raw BF16 rows.
const std = @import("std");
const mtl = @import("metal");
const route = @import("qwen4_route_source");

const top = 8;
const source = route.moe_source ++ "\n" ++ route.main_route;
const Route = extern struct { width: u32, top: u32, rows: u32, logits: u32, picks: u32, weights: u32 };
const Fill = enum { nan_payload, signed_zero, infinities, all_equal, finite, specials };
const Case = struct { name: []const u8, width: u32, fill: Fill };

/// One row's raw BF16 logit for expert `i`; `seed` varies rows and cases.
fn logit(fill: Fill, row: usize, i: usize, seed: u64) u16 {
    var h = std.hash.Wyhash.hash(seed, std.mem.asBytes(&[2]u64{ row, i }));
    switch (fill) {
        .nan_payload => return if (i == 0) 0xffc1 else 0x0000,
        .signed_zero => return if ((i + row) % 2 == 0) 0x8000 else 0x0000,
        .infinities => return ([_]u16{ 0x7f80, 0xff80, 0x3f80, 0x0000, 0xff80 })[h % 5],
        .all_equal => return 0x3f80,
        .finite => {
            // Few distinct values so ties land across lanes and slots.
            const v: u16 = @truncate(h >> 8);
            return if (h % 3 == 0) 0x3f80 else if ((v & 0x7f80) == 0x7f80) v & 0xbfff else v;
        },
        .specials => {
            h >>= 3;
            return ([_]u16{ 0x7fc0, 0xffc1, 0x7f81, 0x8000, 0x0000, 0x7f80, 0xff80, 0x3f80, 0xbf80, 0x0001 })[h % 10];
        },
    }
}

const Run = struct { picks: []u8, weights: []u8 };

fn launch(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, pipe: mtl.Pipeline, lanes: usize, logits: []const u16, width: u32, rows: u32) !Run {
    const slots = rows * top;
    const x = try device.buffer(logits.len * 2, mtl.ResourceOptions.shared);
    defer x.deinit();
    const p = try device.buffer(slots * 4, mtl.ResourceOptions.shared);
    defer p.deinit();
    const w = try device.buffer(slots * 2, mtl.ResourceOptions.shared);
    defer w.deinit();
    @memcpy(x.contents()[0 .. logits.len * 2], std.mem.sliceAsBytes(logits));
    @memset(p.contents()[0 .. slots * 4], 0xa5);
    @memset(w.contents()[0 .. slots * 2], 0xa5);
    const g: Route = .{ .width = width, .top = top, .rows = rows, .logits = @intCast(logits.len), .picks = slots, .weights = slots };
    const cb = queue.commandBuffer();
    const e = cb.compute(.serial);
    e.setPipeline(pipe);
    e.setBuffer(x, 0, 0);
    e.setBuffer(p, 0, 1);
    e.setBuffer(w, 0, 2);
    e.setBytes(std.mem.asBytes(&g), 3);
    e.dispatchThreads(.{ .width = rows * lanes }, .{ .width = lanes });
    e.end();
    cb.commit();
    cb.wait();
    if (cb.failure()) |why| {
        std.debug.print("GPU failed: {s}\n", .{why});
        return error.GpuFailed;
    }
    return .{ .picks = try a.dupe(u8, p.contents()[0 .. slots * 4]), .weights = try a.dupe(u8, w.contents()[0 .. slots * 2]) };
}

test "qwen4 route exact: 32-lane q4_route equals main's insertion sort byte for byte" {
    const a = std.testing.allocator;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    const lib = try mtl.Library.fromSource(device, source, mtl.CompileOptions.mlx());
    defer lib.deinit();
    const lanes = try mtl.Pipeline.init(device, lib, "q4_route", false);
    defer lanes.deinit();
    const main = try mtl.Pipeline.init(device, lib, "q4_route_main", false);
    defer main.deinit();
    const cases = [_]Case{
        .{ .name = "nan payload 0xffc1", .width = 256, .fill = .nan_payload },
        .{ .name = "signed-zero ties", .width = 256, .fill = .signed_zero },
        .{ .name = "+inf/-inf mix", .width = 256, .fill = .infinities },
        .{ .name = "all equal", .width = 256, .fill = .all_equal },
        .{ .name = "finite with ties", .width = 256, .fill = .finite },
        .{ .name = "finite narrow", .width = 128, .fill = .finite },
        .{ .name = "specials", .width = 256, .fill = .specials },
        .{ .name = "fallback finite", .width = 257, .fill = .finite },
        .{ .name = "fallback specials", .width = 257, .fill = .specials },
        .{ .name = "fallback +inf/-inf", .width = 257, .fill = .infinities },
        .{ .name = "fallback nan payload", .width = 257, .fill = .nan_payload },
    };
    var failed: usize = 0;
    for (cases, 0..) |c, seed| for ([_]u32{ 1, 2, 7, 128 }) |rows| {
        const logits = try a.alloc(u16, rows * c.width);
        defer a.free(logits);
        for (logits, 0..) |*v, at| v.* = logit(c.fill, at / c.width, at % c.width, seed);
        const want = try launch(a, device, queue, main, 1, logits, c.width, rows);
        defer a.free(want.picks);
        defer a.free(want.weights);
        const got = try launch(a, device, queue, lanes, 32, logits, c.width, rows);
        defer a.free(got.picks);
        defer a.free(got.weights);
        const ids_ok = std.mem.eql(u8, want.picks, got.picks);
        const weights_ok = std.mem.eql(u8, want.weights, got.weights);
        if (ids_ok and weights_ok) continue;
        failed += 1;
        const at = std.mem.indexOfDiff(u8, if (ids_ok) want.weights else want.picks, if (ids_ok) got.weights else got.picks).?;
        std.debug.print("qwen4 route exact: {s} width {d} rows {d}: {s} differ at byte {d}\n", .{ c.name, c.width, rows, if (ids_ok) "weights" else "ids", at });
    };
    try std.testing.expectEqual(@as(usize, 0), failed);
}
