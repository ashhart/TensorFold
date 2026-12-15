//! Chunk-grid cadence, caps and startup through the real lanes adapter and native host over recording storage.
const std = @import("std");
const t = std.testing;
const a = t.allocator;
const L = @import("core").lanes;
const Api = @import("core").api;
const grid = @import("chunk_grid.zig");
const fixture = @import("lanes_adapter_test.zig");

/// Each forward's end as the adapter reports it, every step given `max_rows`.
fn fills(f: *fixture.Fixture, prompt: []const u32, chunks: []const u32, max_rows: u32, out: []u32) ![]u32 {
    const b = f.adapter.backend();
    var s = try L.Stream.init(a, .{ .id = "grid", .prompt = prompt, .chunks = chunks, .max_new = 4 });
    defer s.deinit(a);
    defer b.release(&s);
    var n: usize = 0;
    while (true) {
        const done = try b.vtable.prefill_step.?(b.ptr, &s, max_rows);
        out[n] = s.fill_at.load(.acquire);
        n += 1;
        if (done) return out[0..n];
    }
}

test "Qwen4 chunk grid lanes: forwards end on the absolute tile grid after a cold cut, and the backend declares it" {
    var f = try fixture.Fixture.open();
    defer f.close();
    const prompt = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11 };
    var buf: [16]u32 = undefined;
    try t.expect(!f.adapter.backend().chunk_invariant);
    const window = @import("native_admission.zig").prefillWindow(f.e.o);
    try t.expectEqualSlices(u32, &.{ 3, 3 + @as(u32, @intCast(window)), 11 }, try fills(&f, &prompt, &.{3}, 0, &buf));
    f.adapter.grid = grid.tileFor(window);
    try t.expectEqual(@as(usize, 4), f.adapter.grid);
    try t.expect(f.adapter.backend().chunk_invariant);
    try t.expectEqualSlices(u32, &.{ 3, 4, 8, 11 }, try fills(&f, &prompt, &.{3}, 0, &buf));
    try t.expectEqualSlices(u32, &.{ 4, 8, 11 }, try fills(&f, &prompt, &.{}, 0, &buf));
}

test "Qwen4 chunk grid lanes: a lane-host row cap is honored under the grid and ignored without it" {
    var f = try fixture.Fixture.open();
    defer f.close();
    const prompt = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11 };
    var buf: [16]u32 = undefined;
    try t.expectEqualSlices(u32, &.{ 4, 8, 11 }, try fills(&f, &prompt, &.{}, 2, &buf));
    f.adapter.grid = 4;
    try t.expectEqualSlices(u32, &.{ 2, 4, 6, 8, 10, 11 }, try fills(&f, &prompt, &.{}, 2, &buf));
    try t.expectEqualSlices(u32, &.{ 3, 4, 7, 8, 11 }, try fills(&f, &prompt, &.{}, 3, &buf));
}

/// The recording host: Metal takes the switch; every other GPU tag refuses it before any read.
fn expectHost(comptime kind: @import("native_admission.zig").Backend) !void {
    const P = @import("native_host_test.zig").Platform(@import("engine_test.zig").RecordingGpu(kind));
    const H = @import("native_host.zig").Host(P, Api, L);
    const env = @import("sys").env;
    defer _ = env.unsetenv(grid.env_name);
    var f = try fixture.Fixture.open();
    defer f.close();
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const path = try std.fmt.allocPrint(arena.allocator(), ".zig-cache/tmp/{s}", .{f.tmp.sub_path});
    for ([_]?[*:0]const u8{ null, "0", "1" }) |raw| {
        try t.expectEqual(@as(c_int, 0), if (raw) |v| env.setenv(grid.env_name, v, 1) else env.unsetenv(grid.env_name));
        const on = raw != null and raw.?[0] == '1';
        var p: @import("config.zig").Problem = .{};
        if (comptime P.Engine.Gpu.kind != .metal) if (on) {
            const missing: Api.Open = .{ .dir = "/missing-chunk-grid", .model_type = "qwen4", .context = 32, .lanes = 1, .lanes_fixed = true };
            try t.expectError(error.UnsupportedQwen4, H.open(a, t.io, missing, &p));
            try t.expectEqualStrings(grid.env_name ++ "=1 is wired only for Qwen4 on Metal", p.name());
            continue;
        };
        const opened = try H.open(a, t.io, .{ .dir = path, .model_type = "qwen4", .context = 32, .lanes = 2, .lanes_fixed = true, .prompt_cache_gib = 0 }, &p);
        const h: *H = @ptrCast(@alignCast(opened.ctx));
        const tile = grid.tileFor(@import("native_admission.zig").prefillWindow(h.adapter.e.o));
        try t.expectEqual(if (on) tile else 0, h.adapter.grid);
        try t.expectEqual(on, h.core.backend.chunk_invariant);
        opened.close(opened.ctx);
        try t.expect(H.recover());
    }
}

test "Qwen4 chunk grid lanes: the native host takes the switch on Metal and refuses it on CUDA before any read" {
    try expectHost(.metal);
    try expectHost(.cuda);
}
