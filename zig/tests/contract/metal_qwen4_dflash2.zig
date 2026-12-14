//! Metal arithmetic matches the serial host by NaN class; other words, repeats, copies and top-k stay exact.
const std = @import("std");
const bits = @import("qwen4").family.dflash2_bits;
const equal = bits.exact;
const M = @import("metal");
const F = @import("qwen4").family;
const tf = @import("tensorfold");
const hk = F.metal_dflash2_kernels.host;
const B = F.metal_storage.Backend(M);
const T = F.arena.Arena(B).Tensor;
const K = F.metal_dflash2_kernels.Kernels(M, tf.draft_ops, tf.bf16_topk_gpu);
const Rig = @import("rig.zig").Rig;
const Ref = @import("rig.zig").Ref;
const Host = struct {
    pub const Buffer = []u8;
    pub fn read(_: *@This(), b: Buffer, off: usize, out: []u8) !void {
        @memcpy(out, b[off..][0..out.len]);
    }
    pub fn write(_: *@This(), b: Buffer, off: usize, in: []const u8) !void {
        @memcpy(b[off..][0..in.len], in);
    }
};
const HT = F.arena.Arena(Host).Tensor;
pub const Part = enum { norm, rope, conv, attention };
pub fn outputEqual(part: Part, want: []const u8, got: []const u8) !void {
    switch (part) {
        .norm, .rope, .conv, .attention => try bits.arithmetic(want, got),
    }
}
fn view(r: Ref, rows: usize, width: usize) T {
    return .{ .buffer = r.buf, .offset = r.off, .rows = rows, .width = width, .kind = .bf16 };
}
fn host(t: T) HT {
    return .{ .buffer = t.buffer.contents()[0..t.buffer.length()], .offset = t.offset, .rows = t.rows, .width = t.width, .kind = t.kind };
}
fn input(r: *Rig, rows: usize, width: usize, seed: u64, nonfinite: bool) !T {
    const words = try r.a.alloc(u16, rows * width);
    defer r.a.free(words);
    var rng: std.Random.DefaultPrng = .init(seed);
    for (words) |*v| v.* = hk.bf((rng.random().float(f32) - 0.5) * 4);
    if (nonfinite) {
        words[0] = 0x7fc1;
        words[width - 1] = 0x7f80;
        words[width] = 0xff80;
    }
    return view(try r.input(std.mem.sliceAsBytes(words)), rows, width);
}
fn check(a: std.mem.Allocator, device: M.Device, queue: M.Queue, part: Part, rows: usize, secondary: usize, nonfinite: bool, window: u32) !void {
    var rig: Rig = .{ .a = a, .device = device, .queue = queue };
    defer rig.deinit();
    var session = M.CommandSession.init(a, queue);
    defer session.deinit() catch {};
    var b: B = .{ .device = device, .queue = queue, .commands = &session };
    const k = try K.load(a, &b);
    defer k.deinit();
    var cpu: Host = .{};
    var oracle: hk.Kernels(Host) = .{ .a = a, .b = &cpu };
    const x = try input(&rig, rows, 2048, 123, nonfinite);
    const y = view(try rig.output(rows * 2048 * 2), rows, 2048);
    const expected = try a.alloc(u8, rows * 2048 * 2);
    defer a.free(expected);
    const first = try a.alloc(u8, expected.len);
    defer a.free(first);
    const hy: HT = .{ .buffer = expected, .offset = 0, .rows = rows, .width = 2048, .kind = .bf16 };
    var gain: T = undefined;
    var dynamic: T = undefined;
    var base: T = undefined;
    var residual: T = undefined;
    var attention: K.Attend_ = undefined;
    var positions: [128]u64 = undefined;
    for (positions[0..rows], 0..) |*p, i| p.* = ([_]u64{ 0, 1, 2047, 2048, 70000, 1048575, 1048576, 7 })[i % 8];
    switch (part) {
        .norm => {
            const words = try a.alloc(f32, secondary);
            defer a.free(words);
            for (words, 0..) |*w, i| w.* = hk.round(1 + @as(f32, @floatFromInt(i % 17)) / 64);
            const g = try rig.input(std.mem.sliceAsBytes(words));
            gain = .{ .buffer = g.buf, .offset = g.off, .rows = 1, .width = secondary, .kind = .f32 };
            try oracle.rms(host(x), host(gain), @intCast(2048 / secondary), @intCast(secondary), 1e-6, hy);
        },
        .rope => try oracle.rope(host(x), positions[0..rows], 16, 128, 1e7, hy),
        .conv => {
            dynamic = try input(&rig, rows, 512, 124, false);
            base = try input(&rig, 1, 4 * 2048, 125, false);
            residual = try input(&rig, rows, 2048, 126, false);
            try oracle.conv(host(x), host(dynamic), host(base), host(residual), @intCast(secondary), 16, 8, hy);
        },
        .attention => {
            const kb = try input(&rig, rows, 256, 124, false);
            const vb = try input(&rig, rows, 256, 125, false);
            const kr = try input(&rig, 2175, 256, 126, false);
            const vr = try input(&rig, 2175, 256, 127, false);
            const begin: u64 = 4 * 2175 - 17;
            attention = .{ .q = x, .k = kb, .v = vb, .keys = kr.buffer, .values = vr.buffer, .cap = 2175, .begin = begin, .end = begin + secondary, .heads = 16, .kv_heads = 2, .dim = 128, .window = window, .causal = true, .scale = 0.125 };
            // Ring handles name offset zero, as the serving cache does; prefix words are immutable inputs too.
            try oracle.attend(.{ .q = host(x), .k = host(kb), .v = host(vb), .keys = kr.buffer.contents()[0..kr.buffer.length()], .values = vr.buffer.contents()[0..vr.buffer.length()], .cap = 2175, .begin = begin, .end = begin + secondary, .heads = 16, .kv_heads = 2, .dim = 128, .window = window, .causal = true, .scale = 0.125 }, undefined, hy);
        },
    }
    const original = try a.dupe(u8, try rig.inputBytes());
    defer a.free(original);
    for (0..5) |repeat| {
        try session.begin();
        errdefer session.discard();
        switch (part) {
            .norm => try k.rms(x, gain, @intCast(2048 / secondary), @intCast(secondary), 1e-6, y),
            .rope => try k.rope(x, positions[0..rows], 16, 128, 1e7, y),
            .conv => try k.conv(x, dynamic, base, residual, @intCast(secondary), 16, 8, y),
            .attention => try k.attend(attention, undefined, y),
        }
        try session.submit();
        try b.drain();
        const actual = try rig.outputBytes();
        try outputEqual(part, expected, actual);
        if (repeat == 0) @memcpy(first, actual) else try equal(first, actual);
        try equal(original, try rig.inputBytes());
        if (!try rig.intact()) return error.DFlash2MetalGuard;
    }
}
fn topk(a: std.mem.Allocator, device: M.Device, queue: M.Queue) !void {
    var rig: Rig = .{ .a = a, .device = device, .queue = queue };
    defer rig.deinit();
    var session = M.CommandSession.init(a, queue);
    defer session.deinit() catch {};
    var b: B = .{ .device = device, .queue = queue, .commands = &session };
    const k = try K.load(a, &b);
    defer k.deinit();
    const x = try input(&rig, 7, 248320, 128, false);
    var cpu: Host = .{};
    var oracle: hk.Kernels(Host) = .{ .a = a, .b = &cpu };
    var ids: [7 * 16]u32 = undefined;
    var values: [ids.len]f32 = undefined;
    var want_ids: [ids.len]u32 = undefined;
    var want_values: [ids.len]f32 = undefined;
    try oracle.topk(host(x), 16, &want_ids, &want_values);
    const original = try a.dupe(u8, try rig.inputBytes());
    defer a.free(original);
    for (0..5) |_| {
        try k.topk(x, 16, &ids, &values);
        try equal(std.mem.asBytes(&want_ids), std.mem.asBytes(&ids));
        try equal(std.mem.asBytes(&want_values), std.mem.asBytes(&values));
        try equal(original, try rig.inputBytes());
        if (!try rig.intact()) return error.DFlash2MetalGuard;
    }
    std.mem.writeInt(u16, x.buffer.contents()[x.offset..][0..2], 0x7fc1, .little);
    if (k.topk(x, 16, &ids, &values)) |_| return error.DFlash2MetalNonfinite else |err| if (err != error.DraftLatticeFinite) return err;
}
/// An arithmetic probe supplements gates 1-4; it does not claim compile-limit or whole-checkpoint qualification.
pub fn run(a: std.mem.Allocator, device: M.Device, queue: M.Queue, only: ?[]const u8) !void {
    if (only) |needle| if (std.mem.eql(u8, needle, "qwen4-dflash2-rope")) {
        for ([_]usize{ 8, 128 }) |rows| for ([_]bool{ false, true }) |nf| try check(a, device, queue, .rope, rows, 128, nf, 0);
        std.debug.print("QWEN4_DFLASH2 metal rope exact: cases=4 repeats=5 PASS; arithmetic NaNs by class; checkpoint tokens unchecked\n", .{});
        return;
    };
    if (only) |needle| if (std.mem.indexOf(u8, "qwen4 dflash2 metal exact", needle) == null) return;
    var cases: usize = 0;
    for ([_]usize{ 8, 128 }) |rows| {
        for ([_]usize{ 128, 2048 }) |dim| for ([_]bool{ false, true }) |nf| {
            try check(a, device, queue, .norm, rows, dim, nf, 0);
            cases += 1;
        };
        for ([_]bool{ false, true }) |nf| {
            try check(a, device, queue, .rope, rows, 128, nf, 0);
            cases += 1;
        }
        for (0..2) |branch| for ([_]bool{ false, true }) |nf| {
            try check(a, device, queue, .conv, rows, branch, nf, 0);
            cases += 1;
        };
    }
    // 2048 is the declared window; serving passes 2047 (the window less the query's own row)
    for ([_]u32{ 2048, 2047 }) |window| for ([_]usize{ 0, 40, 2047 }) |kept| for ([_]bool{ false, true }) |nf| {
        try check(a, device, queue, .attention, 8, kept, nf, window);
        cases += 1;
    };
    try topk(a, device, queue);
    cases += 1;
    std.debug.print("QWEN4_DFLASH2 metal exact: cases={d} repeats=5 PASS; arithmetic NaNs by class; compile limits and checkpoint tokens unchecked\n", .{cases});
}
