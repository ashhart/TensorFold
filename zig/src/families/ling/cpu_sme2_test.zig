//! Contract checks for the future native SME2 entry and the real pre-open CPU selector.
const std = @import("std");
const t = std.testing;
const sys = @import("sys");
const rows = @import("cpu_rows.zig");
const select = @import("cpu_projection.zig");
const sme2 = @import("cpu_sme2.zig");
const name: [:0]const u8 = "TF_CPU_AARCH64_SME2";
const avx_name: [:0]const u8 = "TF_LING_AVX2";
const Record = struct {
    asked: bool = false,
    bad: bool = false,
    avx: bool = false,
    caps: sme2.Capability = .{},
    reads: usize = 0,
    avx_reads: usize = 0,
    probes: usize = 0,
    fn get(p: *anyopaque) *Record {
        return @ptrCast(@alignCast(p));
    }
    fn read(p: *anyopaque) !bool {
        const r = get(p);
        r.reads += 1;
        if (r.bad) return error.InvalidEnvironment;
        return r.asked;
    }
    fn avxRead(p: *anyopaque) !bool {
        const r = get(p);
        r.avx_reads += 1;
        return r.avx;
    }
    fn probe(p: *anyopaque) sme2.Capability {
        const r = get(p);
        r.probes += 1;
        return r.caps;
    }
    fn setup(r: *Record) !?select.Selection {
        return select.setupSme2With(.{ .context = r, .read = read, .avx2_read = avxRead, .probe = probe });
    }
};
fn admitted() !select.Selection {
    var r: Record = .{ .asked = true, .caps = .{ .aarch64_linux = true, .hwcap2 = sme2.required_hwcap2 } };
    const s = (try r.setup()).?;
    try t.expect(s.sme2_contract and s.mode == .off);
    try t.expectEqualStrings("SME2 contract scaffold (exact portable arithmetic)", s.label());
    try t.expect(s.range == sme2.projectRange and s.project == sme2.project);
    try t.expectEqual(@as(usize, 1), r.probes);
    return s;
}

test "SME2 CPU setup: disabled does no optional work; bad input and conflicts refuse before probing" {
    var r: Record = .{};
    try t.expect(try r.setup() == null);
    try t.expectEqual(@as(usize, 1), r.reads);
    try t.expectEqual(@as(usize, 0), r.probes + r.avx_reads);
    r.bad = true;
    try t.expectError(error.InvalidEnvironment, r.setup());
    try t.expectEqual(@as(usize, 0), r.probes + r.avx_reads);
    r.bad = false;
    r.asked = true;
    try t.expectError(error.CpuSme2Unavailable, r.setup());
    r.avx = true;
    try t.expectError(error.CpuProjectionConflict, r.setup());
    try t.expectEqual(@as(usize, 1), r.probes);
    _ = try admitted();
}
const Env = struct {
    key: [:0]const u8,
    old: ?[:0]u8,
    fn save(key: [:0]const u8) !Env {
        return .{ .key = key, .old = if (sys.environment.rawText(key)) |s| try t.allocator.dupeSentinel(u8, s, 0) else null };
    }
    fn restore(e: Env) void {
        if (e.old) |s| {
            _ = sys.env.setenv(e.key.ptr, s.ptr, 1);
            t.allocator.free(s);
        } else _ = sys.env.unsetenv(e.key.ptr);
    }
};

test "SME2 CPU setup: real flag is strict, defaults retain original entries, actual GGUF open refuses before IO" {
    const saved = try Env.save(name);
    defer saved.restore();
    const saved_avx = try Env.save(avx_name);
    defer saved_avx.restore();
    _ = sys.env.setenv(avx_name.ptr, "0", 1);
    for ([_]?[:0]const u8{ null, "0" }) |raw| {
        if (raw) |s| _ = sys.env.setenv(name.ptr, s.ptr, 1) else _ = sys.env.unsetenv(name.ptr);
        const s = try select.setup();
        try t.expect(!s.sme2_contract and s.mode == .off);
        try t.expect(s.range == rows.projectRange and s.project == rows.projectOn);
    }
    for ([_][:0]const u8{ "", " ", "\t", "2", "true", " 1", "1 " }) |raw| {
        try t.expectError(error.InvalidEnvironment, sys.environment.value(bool, name, raw, false));
        const why = try sys.environment.describe(t.allocator, name, raw);
        defer t.allocator.free(why);
        try t.expect(std.mem.indexOf(u8, why, name) != null);
        // Windows _putenv_s unsets a variable set to "", so an empty value never reaches the live reader there.
        if (raw.len == 0 and @import("builtin").os.tag == .windows) continue;
        _ = sys.env.setenv(name.ptr, raw.ptr, 1);
        try t.expectError(error.InvalidEnvironment, @import("cpu_gguf.zig").File.open(t.allocator, t.io, "sme2-must-not-open.gguf"));
    }
    _ = sys.env.setenv(name.ptr, "1", 1);
    if (!sme2.host().ready()) try t.expectError(error.CpuSme2Unavailable, @import("cpu_gguf.zig").File.open(t.allocator, t.io, "sme2-must-not-open.gguf"));
    _ = sys.env.setenv(avx_name.ptr, "1", 1);
    try t.expectError(error.CpuProjectionConflict, @import("cpu_gguf.zig").File.open(t.allocator, t.io, "sme2-must-not-open.gguf"));
}
fn store(bytes: []u8, i: usize, v: f32, bf16: bool) void {
    if (bf16) {
        const bits: u32 = @bitCast(rows.round(v));
        std.mem.writeInt(u16, bytes[i * 2 ..][0..2], @intCast(bits >> 16), .little);
    } else std.mem.writeInt(u32, bytes[i * 4 ..][0..4], @bitCast(v), .little);
}
fn finiteCase(s: select.Selection, width: usize, bf16: bool, rounded: bool) !void {
    const n = 5;
    const count = 3;
    var storage: [5 * 129 * 4 + 1]u8 = @splat(0xa5);
    const bytes = storage[1..][0 .. n * width * (if (bf16) @as(usize, 2) else 4)];
    for (0..n * width) |i| store(bytes, i, @as(f32, @floatFromInt(@as(i32, @intCast(i % 13)) - 6)) / 7, bf16);
    var input: [count * 129]f32 = @splat(0);
    const x = input[0 .. count * width];
    for (x, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 11)) - 5)) / 9;
    const before = storage;
    const input_before = input;
    const matrix: rows.Tensor = .{ .dtype = if (bf16) .bf16 else .f32, .rank = 2, .shape = .{ n, width, 1, 1, 1 }, .bytes = bytes };
    var want: [count * n]f32 = undefined;
    try rows.project(matrix, x, &want, count, width, n, rounded);
    var actual: [count * n + 2]f32 = @splat(98765);
    for ([_]usize{ 1, 2, 3, 4, 8 }) |threads| {
        try s.project(matrix, x, actual[1..][0 .. count * n], count, width, n, rounded, threads);
        try t.expectEqualSlices(u8, std.mem.sliceAsBytes(&want), std.mem.sliceAsBytes(actual[1..][0 .. count * n]));
        try t.expectEqual(@as(f32, 98765), actual[0]);
        try t.expectEqual(@as(f32, 98765), actual[count * n + 1]);
    }
    for (0..count) |r| for (0..n) |column| {
        var reference: f64 = 0;
        var magnitude: f64 = 0;
        for (0..width) |i| {
            const product = @as(f64, rows.value(matrix, column * width + i)) * @as(f64, x[r * width + i]);
            reference += product;
            magnitude += @abs(product);
        }
        const nu = @as(f64, @floatFromInt(width + 16)) * 0x1p-24;
        const bound = nu / (1 - nu) * magnitude;
        const rounding: f64 = if (rounded) (@abs(reference) + bound) / 256 + 0x1p-133 else 0;
        try t.expect(@abs(@as(f64, want[r * n + column]) - reference) <= bound + rounding + 0x1p-149);
    };
    try t.expectEqualSlices(u8, &before, &storage);
    try t.expectEqualSlices(u8, std.mem.sliceAsBytes(&input_before), std.mem.sliceAsBytes(&input));
    var file: @import("cpu_gguf.zig").File = .{ .source = undefined, .arena = .init(t.allocator), .plan = &.{}, .io = t.io, .projection = s };
    defer {
        if (file.pool) |p| p.destroy();
        file.arena.deinit();
    }
    if (!bf16) for ([_]usize{ 1, 3, 8 }) |threads| {
        const pool = try file.workers(threads);
        pool.min_weights = 0;
        try t.expect(pool.f32_range == s.range);
        const tensor: @import("core").gguf.Tensor = .{ .name = "f32", .kind = .f32, .rank = 2, .shape = .{ width, n, 1, 1 }, .offset = 0, .len = bytes.len, .bytes = bytes };
        try pool.project(tensor, x, actual[1..][0 .. count * n], count, rounded);
        try t.expectEqualSlices(u8, std.mem.sliceAsBytes(&want), std.mem.sliceAsBytes(actual[1..][0 .. count * n]));
    };
}

test "SME2 CPU contract: BF16/F32 tails, guards, FP64 reference and actual persistent workers" {
    const s = try admitted();
    for ([_]bool{ false, true }) |bf16| for ([_]bool{ false, true }) |rounded| {
        for ([_]usize{ 1, 7, 8, 9, 31, 32, 33, 63, 64, 65, 127, 128, 129 }) |width| try finiteCase(s, width, bf16, rounded);
    };
}

test "SME2 CPU contract: nonfinite classes, subnormals and shape errors retain the portable definition" {
    const s = try admitted();
    const weights: [9]f32 = @splat(1);
    const matrix: rows.Tensor = .{ .dtype = .f32, .rank = 2, .shape = .{ 1, 9, 1, 1, 1 }, .bytes = std.mem.sliceAsBytes(&weights) };
    for ([_]f32{ std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32), -0.0, @bitCast(@as(u32, 1)) }) |v| {
        var x: [9]f32 = @splat(0);
        x[8] = v;
        var want: [1]f32 = undefined;
        var actual: [1]f32 = undefined;
        try rows.project(matrix, &x, &want, 1, 9, 1, false);
        try s.project(matrix, &x, &actual, 1, 9, 1, false, 1);
        if (std.math.isNan(want[0])) try t.expect(std.math.isNan(actual[0])) else try t.expectEqualSlices(u8, std.mem.sliceAsBytes(&want), std.mem.sliceAsBytes(&actual));
    }
    var output: [1]f32 = .{98765};
    try t.expectError(error.CpuThreadCount, s.project(matrix, &.{1}, &output, 1, 9, 1, false, 0));
    try t.expectError(error.CpuRowShape, s.project(matrix, &.{1}, &output, 1, 9, 1, false, 1));
    try t.expectEqual(@as(f32, 98765), output[0]);
}
