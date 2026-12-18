//! Direct tree/subgroup dispatches share immutable inputs; all six dtype paths compare exact bytes.
const std = @import("std");
const vk = @import("vulkan");
const bits = @import("norm_pair_bits.zig");
comptime {
    if (@offsetOf(vk.params.Params, "beta") + 4 != 68) @compileError("norm push block drifted from Params");
}
pub const Pair = struct {
    name: []const u8,
    tree: []align(4) const u8,
    fold: []align(4) const u8,
    gated: bool = false,
    in_f32: bool = false,
    out_f32: bool = false,
};
const Owned = struct {
    a: std.mem.Allocator,
    buf: vk.Buffer,
    initial: []u8,
    prefix: usize,
    payload: usize,
    fn init(a: std.mem.Allocator, dev: *const vk.Device, payload: usize) !Owned {
        const prefix = @max(256, dev.properties.limits.minStorageBufferOffsetAlignment);
        const padded = std.mem.alignForward(usize, payload, 4);
        const initial = try a.alloc(u8, prefix + padded + prefix);
        errdefer a.free(initial);
        @memset(initial, 0xa5);
        return .{ .a = a, .buf = try vk.Buffer.init(dev, .device, initial.len), .initial = initial, .prefix = prefix, .payload = payload };
    }
    fn deinit(s: *Owned) void {
        s.buf.deinit();
        s.a.free(s.initial);
    }
    fn binding(s: *const Owned) vk.dispatch.Binding {
        return .{ .buffer = &s.buf, .offset = s.prefix, .len = std.mem.alignForward(usize, s.payload, 4) };
    }
    fn guards(s: Owned, actual: []const u8) !void {
        for (actual, 0..) |v, i| if ((i < s.prefix or i >= s.prefix + s.payload) and v != 0xa5) return error.NormPairGuard;
    }
    fn upload(s: Owned, cmds: *vk.Commands, staging: vk.Buffer, timeout: u64) !void {
        try vk.orExit(vk.upload(cmds, s.buf, 0, staging, s.initial, timeout));
    }
    fn unchanged(s: Owned, cmds: *vk.Commands, staging: vk.Buffer, timeout: u64) !void {
        const got = try s.a.alloc(u8, s.initial.len);
        defer s.a.free(got);
        try vk.orExit(vk.download(cmds, s.buf, 0, staging, got, timeout));
        try bits.exact(s.initial, got);
    }
};
fn fill(s: *Owned, bytes: usize, width: usize, role: u8, exceptional: bool) void {
    for (0..s.payload / bytes) |i| {
        const k: u32 = @intCast(i);
        const h = (k *% 1664525 +% 1013904223) ^ ((k >> 3) *% 2246822519);
        var word: u16 = @as(u16, @intCast(0x3e00 + h % 512)) | (if (h & 0x80000000 != 0) @as(u16, 0x8000) else 0);
        if (role == 1) word = @intCast(0x3f00 + h % 192);
        if (exceptional and role == 0) {
            const row = i / width;
            const col = i % width;
            if (col == 0) word = ([_]u16{ 0x7fc1, 0x7f80, 0xff80, 0x0001, 0x8000 })[row % 5];
            if (row == 0 and col == 1) word = 0x7f81;
            if (row == 4) word = if (col % 2 == 0) 0x8000 else 0;
            if (row == 3 and col == 1) word = 0x8001;
        }
        if (exceptional and role == 2 and i % width == 0) word = 0xffc5;
        const at = s.prefix + i * bytes;
        if (bytes == 2) std.mem.writeInt(u16, s.initial[at..][0..2], word, .little) else std.mem.writeInt(u32, s.initial[at..][0..4], (@as(u32, word) << 16) | (if (exceptional) 0 else h & 0xffff), .little);
    }
}
fn one(a: std.mem.Allocator, dev: *const vk.Device, cmds: *vk.Commands, staging: vk.Buffer, p: Pair, tree: *vk.dispatch.Pipeline, fold: *vk.dispatch.Pipeline, width: usize, rows: usize, exceptional: bool, timeout: u64) !void {
    const count = width * rows;
    const input_bytes: usize = if (p.in_f32) 4 else 2;
    const output_bytes: usize = if (p.out_f32) 4 else 2;
    var x = try Owned.init(a, dev, count * input_bytes);
    defer x.deinit();
    fill(&x, input_bytes, width, 0, exceptional);
    var gain = try Owned.init(a, dev, width * 2);
    defer gain.deinit();
    fill(&gain, 2, width, 1, false);
    var z = try Owned.init(a, dev, count * input_bytes);
    defer z.deinit();
    fill(&z, input_bytes, width, 2, exceptional);
    var left = try Owned.init(a, dev, count * output_bytes);
    defer left.deinit();
    var right = try Owned.init(a, dev, count * output_bytes);
    defer right.deinit();
    const lhs = try a.alloc(u8, left.initial.len);
    defer a.free(lhs);
    const rhs = try a.alloc(u8, right.initial.len);
    defer a.free(rhs);
    const first = try a.alloc(u8, left.initial.len);
    defer a.free(first);
    for ([_]*Owned{ &x, &gain, &z }) |input| try input.upload(cmds, staging, timeout);
    var push: vk.params.Params = .{ .count = @intCast(count), .lhs_size = @intCast(width), .rhs_size = @intCast(width), .reduce_size = @intCast(width), .output_size = @intCast(rows) };
    push.alpha = 1e-6;
    for (0..5) |repeat| {
        try left.upload(cmds, staging, timeout);
        try right.upload(cmds, staging, timeout);
        // Direct, padded descriptor ranges admit odd widths without changing the production View admission.
        for ([_]*vk.dispatch.Pipeline{ tree, fold }, [_]*Owned{ &left, &right }) |pipeline, output| {
            try pipeline.bind(&.{ x.binding(), gain.binding(), z.binding(), output.binding() });
            // Exactly one workgroup forces all rows through the shader's grid-stride reuse loop.
            try vk.orExit(pipeline.run(cmds, std.mem.asBytes(&push)[0..68], .{ 1, 1, 1 }, timeout));
        }
        try vk.orExit(vk.download(cmds, left.buf, 0, staging, lhs, timeout));
        try vk.orExit(vk.download(cmds, right.buf, 0, staging, rhs, timeout));
        try left.guards(lhs);
        try right.guards(rhs);
        try bits.exact(lhs, rhs);
        if (repeat == 0) @memcpy(first, lhs) else try bits.exact(first, lhs);
        // A changed candidate readback byte must fail this very comparator, even for NaN payloads.
        rhs[right.prefix] ^= 1;
        if (bits.exact(lhs, rhs)) |_| return error.MissedNormPairControl else |err| if (err != error.NormPairBits) return err;
        rhs[right.prefix] ^= 1;
    }
    for ([_]*Owned{ &x, &gain, &z }) |input| try input.unchanged(cmds, staging, timeout);
}
/// Call only for an applicable shuffle32 device; missing capability must be reported as unrun by the caller.
pub fn run(a: std.mem.Allocator, dev: *const vk.Device, cmds: *vk.Commands, pairs: []const Pair, timeout: u64) !bool {
    if (!vk.subgroup.shuffle32(dev.features, dev.v11, dev.v13)) return error.MissingSubgroupNorm;
    if (pairs.len != 6) return error.NormVariantCoverage;
    var seen: u8 = 0;
    var cases: usize = 0;
    var staging = try vk.Buffer.init(dev, .staging, 64 << 10);
    defer staging.deinit();
    for (pairs) |p| {
        if (p.gated and p.in_f32 != p.out_f32) return error.NormVariantCoverage;
        const index: u3 = if (p.gated) 4 + @as(u3, @intFromBool(p.in_f32)) else @as(u3, @intFromBool(p.in_f32)) * 2 + @intFromBool(p.out_f32);
        const flag = @as(u8, 1) << index;
        if (seen & flag != 0 or std.mem.eql(u8, p.tree, p.fold)) return error.NormVariantCoverage;
        seen |= flag;
        var tree = try vk.dispatch.Pipeline.init(dev, p.tree, .{ .bindings = 4, .push_bytes = 68, .writes = 1 << 3 });
        defer tree.deinit();
        var fold = try vk.dispatch.Pipeline.init(dev, p.fold, .{ .bindings = 4, .push_bytes = 68, .writes = 1 << 3 });
        defer fold.deinit();
        for ([_]usize{ 1, 31, 32, 33, 127, 128, 129, 255, 256, 257, 2048, 4096 }) |width| for ([_]usize{ 1, 5 }) |rows| for ([_]bool{ false, true }) |exceptional| {
            one(a, dev, cmds, staging, p, &tree, &fold, width, rows, exceptional, timeout) catch |err| {
                std.debug.print("FAIL norm-pair {s} width={d} rows={d} exceptional={}: {s}\n", .{ p.name, width, rows, exceptional, @errorName(err) });
                return err;
            };
            cases += 1;
        };
        std.debug.print("NORM_PAIR {s}: 48 cases, repeats=5, exact bytes/guards/inputs; readback fault rejected\n", .{p.name});
    }
    if (seen != 63) return error.NormVariantCoverage;
    std.debug.print("NORM_PAIR variants=6 cases={d} repeats=5 PASS\n", .{cases});
    return true;
}
