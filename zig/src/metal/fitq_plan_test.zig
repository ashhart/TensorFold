//! Linux conformance against checked FITQ images, independent arithmetic and dispatch rejection controls.
const std = @import("std");
const fitq = @import("fitq");
const p = @import("fitq_plan.zig");
const o = p.oracle;
const sources = @import("kernel_sources");
const records = @import("records");
const expect = std.testing.expect;
const equal = std.testing.expectEqual;

fn fill(a: std.mem.Allocator, n: usize, seed: u32) ![]u8 {
    const bytes = try a.alloc(u8, n);
    var state = seed;
    for (bytes) |*v| {
        state = state *% 1664525 +% 1013904223;
        v.* = @truncate(state >> 16);
    }
    return bytes;
}

fn matrix(f: *fitq.fixture.Fixture, name: []const u8, code: ?fitq.Code, n: usize, k: usize, b: usize) !void {
    const a = f.a;
    var fields: std.ArrayList(fitq.fixture.Field) = .empty;
    const si = try std.fmt.allocPrint(a, "{s}.signs", .{name});
    try fields.appendSlice(a, &.{
        .{ .key = "rot_in", .text = try std.fmt.allocPrint(a, "{d}", .{b}) },
        .{ .key = "rot_out", .text = try std.fmt.allocPrint(a, "{d}", .{b}) },
        .{ .key = "sign_in", .text = if (b == 1) "null" else try std.fmt.allocPrint(a, "\"{s}\"", .{si}) },
    });
    if (code) |c| {
        const s = c.spec();
        try fields.appendSlice(a, &.{
            .{ .key = "code", .text = try std.fmt.allocPrint(a, "\"{s}\"", .{c.name()}) },
            .{ .key = "effort", .text = "\"1x\"" },
            .{ .key = "unit", .text = "0.0371093787252903" },
            .{ .key = "centre", .text = if (c == .t3p5) "21.0" else try std.fmt.allocPrint(a, "{d}", .{s.centre()}) },
            .{ .key = "L", .text = try std.fmt.allocPrint(a, "{d}", .{s.L}) },
            .{ .key = "kS", .text = try std.fmt.allocPrint(a, "{d}", .{s.kS}) },
            .{ .key = "V", .text = "4" },
        });
    }
    const scales = try a.alloc(u8, n * 2);
    for (0..n) |i| std.mem.writeInt(u16, scales[2 * i ..][0..2], switch (i % 7) {
        0 => 0xC000,
        1 => 1,
        2 => 0x03FF,
        3 => 0x3555,
        4 => 0x7BFF,
        5 => 0x42AB,
        else => 0x3C00,
    }, .little);
    var parts: std.ArrayList(fitq.fixture.Part) = .empty;
    try parts.appendSlice(a, &.{
        .{ .name = if (code != null) "streams" else "u8", .bytes = try fill(a, if (code) |c| n * k / 256 * c.spec().W * 4 else n * k, 123) },
        .{ .name = "s_row", .bytes = scales },
    });
    if (b != 1) {
        try parts.append(a, .{ .name = "out_signs", .bytes = try fill(a, @intCast(p.signBytes(n)), 456) });
        try f.add(si, "signs", &.{k}, &.{
            .{ .key = "n", .text = try std.fmt.allocPrint(a, "{d}", .{k}) },
            .{ .key = "block", .text = try std.fmt.allocPrint(a, "{d}", .{b}) },
        }, &.{.{ .name = "bits", .bytes = try fill(a, @intCast(p.signBytes(k)), 789) }});
    }
    try f.add(name, if (code == null) "plain8" else "packed", &.{ n, k }, fields.items, parts.items);
}

fn openFixture(f: *fitq.fixture.Fixture, tmp: anytype, name: []const u8) !fitq.File {
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = name, .data = try f.image(.{}) });
    const path = try std.fmt.allocPrint(f.a, ".zig-cache/tmp/{s}/{s}", .{ tmp.sub_path, name });
    var why: fitq.Why = .{};
    return fitq.File.open(std.testing.allocator, std.testing.io, path, .{ .every = true, .why = &why }) catch |err| {
        std.debug.print("FITQ fixture refused: {s}\n", .{why.text()});
        return err;
    };
}

test "Metal FITQ: all codes and plain8 match decoded integer and FP32 bits across tile rows" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var f = try fitq.fixture.standard(a);
    for (0..8) |c| try matrix(&f, try std.fmt.allocPrint(a, "parity{d}", .{c}), if (c == 7) null else @fromBackingInt(@intCast(c)), 32, 48, 1);
    var file = try openFixture(&f, tmp, "codes.fitq");
    defer file.close(std.testing.io);
    for (0..8) |c| {
        const name = try std.fmt.allocPrint(a, "parity{d}", .{c});
        const r = file.record(name).?;
        const plan = try p.fromFile(&file, name);
        try equal(c, plan.args.code);
        var q: [32 * 48]u8 = undefined;
        var w: [32 * 48]f32 = undefined;
        fitq.decode.rows(r, 0, 32, &q, &w);
        for (q, w, 0..) |byte, weight, i| {
            try equal(byte, o.integer(r, i / 48, i % 48));
            try equal(@as(u32, @bitCast(weight)), @as(u32, @bitCast(o.weight(r, i / 48, i % 48))));
        }
        for ([_]p.Span{ plan.layout.payload, plan.layout.scales, plan.layout.sign_in, plan.layout.sign_out }) |s|
            try equal(@as(u64, 0), s.offset % 256);
        try equal(@as(u64, 0), plan.layout.bytes % 256);
    }
}

fn independentRotation(x: []f32, b: usize, signs: []const u8, after: bool) void {
    @setFloatMode(.strict);
    var tmp: [512]f32 = undefined;
    if (!after) for (x, 0..) |*v, i| {
        if (o.sign(signs, i) == 1) v.* = -v.*;
    };
    var base: usize = 0;
    while (base < x.len) : (base += b) {
        var h: usize = 1;
        while (h < b) : (h *= 2) {
            @memcpy(tmp[0..b], x[base..][0..b]);
            for (0..b) |j| x[base + j] = if (j & h == 0) tmp[j] + tmp[j + h] else tmp[j - h] - tmp[j];
        }
    }
    for (x, 0..) |*v, i| {
        v.* /= @sqrt(@as(f32, @floatFromInt(b)));
        if (after and o.sign(signs, i) == 1) v.* = -v.*;
    }
}

test "Metal FITQ: FP32 canonical rotations 128 256 512 preserve every bit and sign placement" {
    for ([_]usize{ 128, 256, 512 }) |b| for ([_]bool{ false, true }) |after| {
        var x: [1024]f32 = undefined;
        var want: [1024]f32 = undefined;
        var bits: [128]u8 = undefined;
        for (&bits, 0..) |*v, i| v.* = @truncate(i * 71 + 13);
        for (&x, 0..) |*v, i| v.* = switch (i % 7) {
            0 => 16777216,
            1 => -16777216,
            2 => 1,
            3 => 0.00000011920928955078125,
            4 => -0.0,
            5 => -3.5,
            else => 7.25,
        };
        @memcpy(&want, &x);
        independentRotation(want[0 .. 2 * b], b, &bits, after);
        o.rotate(x[0 .. 2 * b], b, &bits, after);
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(want[0 .. 2 * b]), std.mem.sliceAsBytes(x[0 .. 2 * b]));
    };
}

test "Metal FITQ: FP64 original basis agrees on exact dyadic 256 rotation fixture" {
    var r: fitq.Record = .{ .name = "dyadic", .kind = .plain8, .layer = -1, .role = "test", .rank = 2, .shape = @splat(1), .rot_in = 256, .rot_out = 1 };
    r.shape[0] = 16;
    r.shape[1] = 256;
    var wt: [16 * 256]f32 = undefined;
    for (&wt, 0..) |*v, i| v.* = @floatFromInt(@as(i32, @intCast(i % 19)) - 9);
    var mirror = wt;
    const bits: [32]u8 = @splat(0x96);
    for (0..16) |i| o.rotate(mirror[i * 256 ..][0..256], 256, &bits, true);
    var out: [16 * 256]f32 = undefined;
    var scratch: [16 * 256]f64 = undefined;
    fitq.decode.original(&r, &bits, 0, 16, &wt, &out, &scratch);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&out), std.mem.sliceAsBytes(&mirror));
}

test "Metal FITQ: checked rotation fixtures and dense routed MoE BF16 oracle parity" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var f = try fitq.fixture.standard(a);
    for ([_]usize{ 128, 256, 512 }) |b| for (0..8) |c|
        try matrix(&f, try std.fmt.allocPrint(a, "gemv{d}_{d}", .{ b, c }), if (c == 7) null else @fromBackingInt(@intCast(c)), b, b, b);
    var file = try openFixture(&f, tmp, "gemv.fitq");
    defer file.close(std.testing.io);
    for ([_]usize{ 128, 256, 512 }) |b| for (0..8) |c| {
        const name = try std.fmt.allocPrint(a, "gemv{d}_{d}", .{ b, c });
        const r = file.record(name).?;
        const si = file.record(r.sign_in.?).?.parts.bits;
        const plan = try p.record(r, si, 2);
        try equal(@as(u32, 1), (try p.dispatch(plan, 2, 3, &.{ 1, 0, 1, 0, 1, std.math.maxInt(u32) })).groups[0]);
        const q = try a.alloc(u8, b * b);
        const w = try a.alloc(f32, b * b);
        fitq.decode.rows(r, 0, b, q, w);
        const input = try a.alloc(u16, b * 2);
        for (input, 0..) |*v, i| v.* = o.bf16(@as(f32, @floatFromInt(@as(i32, @intCast(i % 17)) - 8)) * 0.0625);
        const x = try a.alloc(f32, b);
        for (x, input[0..b]) |*v, h| v.* = @bitCast(@as(u32, h) << 16);
        independentRotation(x, b, si, false);
        const sums = try a.alloc(f32, b);
        for (sums, 0..) |*v, row| {
            var sum: f32 = 0;
            for (x, w[row * b ..][0..b]) |act, weight| {
                const product: f32 = act * weight;
                sum = sum + product;
            }
            v.* = sum;
        }
        independentRotation(sums, b, r.parts.out_signs, true);
        const expected = try a.alloc(u16, b);
        for (expected, sums) |*v, s| v.* = o.bf16(s);
        const got = try a.alloc(u16, b);
        const scratch = try a.alloc(f32, b * 2);
        o.gemv(r, si, input[0..b], got, scratch);
        try std.testing.expectEqualSlices(u16, expected, got);
        var second = r.*;
        const scales = try a.dupe(u8, r.parts.s_row);
        for (0..b) |i| std.mem.writeInt(u16, scales[i * 2 ..][0..2], 0x3800, .little);
        second.parts.s_row = scales;
        const experts = [_]fitq.Record{ r.*, second };
        const batched = try p.batch(&experts, &.{ si, si });
        try equal(@as(u32, 2), batched.args.experts);
        var mixed = experts;
        mixed[1].unit = if (c == 7) r.unit else 0.0625;
        if (c != 7) try std.testing.expectError(error.MixedExperts, p.batch(&mixed, &.{ si, si }));
        const routes = [_]u32{ 1, 0, 1, 0, 1, std.math.maxInt(u32) };
        const routed = try a.alloc(u16, b * 6);
        o.moe(&experts, &.{ si, si }, input, &routes, 3, routed, scratch);
        for (routes, 0..) |e, slot| {
            if (e == std.math.maxInt(u32)) {
                for (routed[slot * b ..][0..b]) |v| try equal(@as(u16, 0), v);
                continue;
            }
            o.gemv(&experts[e], si, input[(slot / 3) * b ..][0..b], got, scratch);
            try std.testing.expectEqualSlices(u16, got, routed[slot * b ..][0..b]);
        }
    };
}

test "Metal FITQ: invalid records dispatches and residency budgets refuse before allocation" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var f = try fitq.fixture.standard(arena.allocator());
    var file = try openFixture(&f, tmp, "invalid.fitq");
    defer file.close(std.testing.io);
    var r = file.record("m.t2").?.*;
    const plan = try p.record(&r, &.{}, 1);
    try std.testing.expectError(error.UnsupportedKind, p.fromFile(&file, "t.int8row"));
    try std.testing.expectError(error.BadRotation, p.fromFile(&file, "m.t3"));
    try std.testing.expectError(error.BadShape, p.record(&r, &.{}, 0));
    r.shape[1] = 17;
    try std.testing.expectError(error.BadShape, p.record(&r, &.{}, 1));
    r = file.record("m.t2").?.*;
    r.parts.streams = &.{};
    try std.testing.expectError(error.BadPartSize, p.record(&r, &.{}, 1));
    r = file.record("m.t2").?.*;
    r.unit = std.math.nan(f64);
    try std.testing.expectError(error.BadUnit, p.record(&r, &.{}, 1));
    r = file.record("m.t2").?.*;
    const bad_scales: [32]u8 = @splat(255);
    r.parts.s_row = &bad_scales;
    try std.testing.expectError(error.BadScale, p.record(&r, &.{}, 1));
    try std.testing.expectError(error.BadDispatch, p.dispatch(plan, 0, 1, null));
    try std.testing.expectError(error.BadRoutes, p.dispatch(plan, 1, 2, null));
    try std.testing.expectError(error.BadRoutes, p.dispatch(plan, 1, 1, &.{1}));
    const d = try p.dispatch(plan, 3, 1, null);
    try equal(@as(u64, 3 * 16 * 2), d.output_bytes);
    const gib: u64 = 1 << 30;
    const profile = p.Budget{ .weights = (159 * gib + 9) / 10, .kv = gib, .activations = gib / 2, .runtime = gib / 4, .reserve = gib };
    try equal(try profile.total(), try profile.admit(24 * gib, 22 * gib));
    try std.testing.expectError(error.ResidencyBudget, profile.admit(16 * gib, 16 * gib));
    try std.testing.expectError(error.ResidencyBudget, profile.admit(24 * gib, 16 * gib));
    try std.testing.expectError(error.Overflow, (p.Budget{ .weights = std.math.maxInt(u64), .kv = 1 }).total());
    try equal(plan.layout.bytes * 2, try p.resident(&.{ plan, plan }));
}

test "Metal FITQ: large mixed storage fits the declared 15.9 GiB weight class without expansion" {
    const args = p.Args{ .n = 65536, .k = 491520, .code = 3, .rot_in = 512, .rot_out = 512, .experts = 1, .tokens = 1, .topk = 1, .unit = 0.03125 };
    const tiled = try p.storage(args);
    try equal(@as(u64, 65536) * 491520 * 7 / 16, tiled.payload.bytes);
    var head = args;
    head.n = 196608;
    head.k = 15232;
    head.code = 7;
    head.rot_in = 128;
    head.rot_out = 128;
    const plain = try p.storage(head);
    try equal(@as(u64, head.n) * head.k, plain.payload.bytes);
    const weights = tiled.bytes + plain.bytes;
    const gib: u64 = 1 << 30;
    try expect(weights > 159 * gib / 10 and weights < 160 * gib / 10);
    try expect(weights > std.math.maxInt(u32));
    const budget = p.Budget{ .weights = weights, .kv = gib, .activations = gib / 2, .runtime = gib / 4, .reserve = gib };
    _ = try budget.admit(24 * gib, 22 * gib);
    try std.testing.expectError(error.ResidencyBudget, budget.admit(16 * gib, 16 * gib));
    var bad = args;
    bad.n = 0xFFFFFFF0;
    bad.k = 0xFFFFFFF0;
    bad.code = 7;
    bad.rot_in = 1;
    bad.rot_out = 1;
    bad.experts = std.math.maxInt(u32);
    try std.testing.expectError(error.Overflow, p.storage(bad));
}

test "Metal FITQ: dequantization checks both output extents and rounded grids" {
    const args = p.Args{ .n = 16, .k = 144, .code = 0, .rot_in = 1, .rot_out = 1, .experts = 2, .tokens = 1, .topk = 1, .unit = 0.03125 };
    const d = try p.dequantize(args);
    try equal(args, d.args);
    try equal([3]u32{ 2, 16, 2 }, d.groups);
    try equal(@as(u64, 4608), d.elements);
    try equal(d.elements, d.code_bytes);
    try equal(d.elements * 4, d.weight_bytes);
    try d.checkOutputs(d.code_bytes, d.weight_bytes);
    try d.checkOutputs(d.code_bytes + 1, d.weight_bytes + 1);
    try std.testing.expectError(error.ShortOutput, d.checkOutputs(d.code_bytes - 1, d.weight_bytes));
    try std.testing.expectError(error.ShortOutput, d.checkOutputs(d.code_bytes, d.weight_bytes - 1));
    var bad = args;
    bad.k = 0;
    try std.testing.expectError(error.BadShape, p.dequantize(bad));
    bad = args;
    bad.code = 8;
    try std.testing.expectError(error.BadCode, p.dequantize(bad));
    bad = args;
    bad.rot_in = 128;
    try std.testing.expectError(error.BadRotation, p.dequantize(bad));
}

test "Metal FITQ: compressed t2 storage fits while expanded expert elements overflow" {
    const args = p.Args{ .n = 0xFFFFFFF0, .k = 0xFFFFFFF0, .code = 0, .rot_in = 1, .rot_out = 1, .experts = 2, .tokens = 1, .topk = 1, .unit = 0.03125 };
    try equal(@as(u64, 9223371985315168512), (try p.storage(args)).bytes);
    const elements = @as(u128, args.experts) * args.n * args.k;
    try equal(@as(u128, 36893487872541196800), elements);
    try expect(elements > std.math.maxInt(u64));
    try expect(elements * @sizeOf(u8) > std.math.maxInt(u64));
    try expect(elements * @sizeOf(f32) > std.math.maxInt(u64));
    try std.testing.expectError(error.Overflow, p.dequantize(args));
    var single = args;
    single.experts = 1;
    _ = try p.storage(single);
    try expect(@as(u128, single.n) * single.k <= std.math.maxInt(u64));
    try std.testing.expectError(error.Overflow, p.dequantize(single));
}

test "Metal FITQ: FP32 expansion accepts the last aligned extent below the U64 boundary" {
    var args = p.Args{ .n = 0x80000000, .k = 0x7FFFFFF0, .code = 0, .rot_in = 1, .rot_out = 1, .experts = 1, .tokens = 1, .topk = 1, .unit = 0.03125 };
    const d = try p.dequantize(args);
    try equal(@as(u64, 4611685984067649536), d.elements);
    try equal(d.elements, d.code_bytes);
    try equal(@as(u64, 18446743936270598144), d.weight_bytes);
    try d.checkOutputs(d.code_bytes, d.weight_bytes);
    args.k += 16;
    _ = try p.storage(args);
    try equal(@as(u128, 1) << 64, @as(u128, args.n) * args.k * @sizeOf(f32));
    try std.testing.expectError(error.Overflow, p.dequantize(args));
}

test "Metal FITQ: every source entry buffer ABI and threadgroup ceiling is registered" {
    try equal(@as(usize, 36), @sizeOf(p.Args));
    try equal(@as(usize, 32), @offsetOf(p.Args, "unit"));
    try equal(@as(usize, 8), @sizeOf(p.RotArgs));
    try equal(@as(usize, 6), std.mem.count(u8, sources.core_fitq_rot_gemv, "[[max_total_threads_per_threadgroup(128)]]\nkernel void tf_metal_fitq_"));
    try equal(@as(usize, 6), std.mem.count(u8, sources.core_fitq_rot_gemv, "max_total_threads_per_threadgroup"));
    try equal(p.entries.len, records.metal.len);
    for (p.entries, records.metal) |entry, launch| {
        try expect(std.mem.endsWith(u8, launch.name, entry.symbol));
        try equal(entry.tg_bytes, launch.tg_memory);
        try equal(p.threads, launch.threads);
        try equal(p.threads, launch.reserved);
        try expect(entry.tg_bytes <= 32768);
        const head = try std.fmt.allocPrint(std.testing.allocator, "[[max_total_threads_per_threadgroup(128)]]\nkernel void {s}(", .{entry.symbol});
        defer std.testing.allocator.free(head);
        const at = std.mem.indexOf(u8, sources.core_fitq_rot_gemv, head).?;
        const end = std.mem.indexOfScalarPos(u8, sources.core_fitq_rot_gemv, at, '{').?;
        const signature = sources.core_fitq_rot_gemv[at..end];
        try equal(@as(usize, entry.buffers), std.mem.count(u8, signature, "[[buffer("));
        try expect(std.mem.endsWith(u8, std.mem.trim(u8, signature, " \n"), ")"));
    }
    try expect(std.mem.indexOf(u8, sources.core_fitq_rot_gemv, "#pragma clang fp contract(off)") != null);
    try expect(std.mem.indexOf(u8, sources.core_fitq_rot_gemv, "#pragma clang fp reassociate(off)") != null);
    try equal(@as(u16, 0x3F80), o.bf16(@bitCast(@as(u32, 0x3F808000))));
    try equal(@as(u16, 0x3F82), o.bf16(@bitCast(@as(u32, 0x3F818000))));
    try equal(@as(u16, 0x8000), o.bf16(-0.0));
    try equal(@as(u16, 0x7FC1), o.bf16(@bitCast(@as(u32, 0x7F810001))));
}

test "Metal FITQ: plan refuses FITQ 2.0 plain8 and packed records explicitly" {
    var shape: @FieldType(fitq.Record, "shape") = @splat(1);
    shape[0] = 16;
    shape[1] = 16;
    const p8_v2: fitq.Record = .{ .name = "m.plain8", .kind = .plain8, .layer = 0, .role = "core", .rank = 2, .shape = shape, .s_row_f32 = true };
    const fq4_v2: fitq.Record = .{ .name = "m.fq4", .kind = .@"packed", .layer = 0, .role = "core", .rank = 2, .shape = shape, .code2 = .fq4, .s_row_f32 = true, .input_major = true, .unit = 0.125 };
    try std.testing.expectError(error.UnsupportedFitqVersion, p.record(&p8_v2, &.{}, 1));
    try std.testing.expectError(error.UnsupportedFitqVersion, p.record(&fq4_v2, &.{}, 1));
}

fn isIdent(c: u8) bool {
    return (c >= 'a' and c <= 'z') or (c >= 'A' and c <= 'Z') or (c >= '0' and c <= '9') or c == '_';
}

fn hasExactSymbol(src: []const u8, sym: []const u8) bool {
    if (sym.len == 0) return false;
    var pos: usize = 0;
    while (std.mem.indexOfPos(u8, src, pos, sym)) |at| {
        const left_ok = (at == 0) or !isIdent(src[at - 1]);
        const end = at + sym.len;
        const right_ok = (end == src.len) or !isIdent(src[end]);
        if (left_ok and right_ok) return true;
        pos = at + 1;
    }
    return false;
}

fn hasConcreteKernel(src: []const u8, sym: []const u8) bool {
    if (std.mem.startsWith(u8, sym, "tf_fitq2_gemv_bw_")) {
        const rest = sym["tf_fitq2_gemv_bw_".len..];
        if (!std.mem.startsWith(u8, rest, "gen_")) {
            for ([_][]const u8{ "fq2", "fq3", "fq3p5", "fq4" }) |nm| {
                if (std.mem.startsWith(u8, rest, nm) and rest.len > nm.len and rest[nm.len] == '_') {
                    const suf = rest[nm.len + 1 ..];
                    const ok_suf = std.mem.eql(u8, suf, "1") or std.mem.eql(u8, suf, "1_sk1") or
                        std.mem.eql(u8, suf, "2") or std.mem.eql(u8, suf, "4");
                    if (!ok_suf) return false;
                    var buf: [64]u8 = undefined;
                    const mac = std.fmt.bufPrint(&buf, "TF_FQ2_DEF_FAST({s},", .{nm}) catch return false;
                    var pbuf: [64]u8 = undefined;
                    const pat = std.fmt.bufPrint(&pbuf, "void tf_fitq2_gemv_bw_##NAME##_{s}(", .{suf}) catch return false;
                    return std.mem.indexOf(u8, src, mac) != null and
                        std.mem.indexOf(u8, src, pat) != null and
                        hasExactSymbol(src, "TF_FQ2_DEF_FAST");
                }
            }
            for ([_][]const u8{ "fq5", "fq6" }) |nm| {
                if (std.mem.startsWith(u8, rest, nm) and rest.len > nm.len and rest[nm.len] == '_') {
                    const suf = rest[nm.len + 1 ..];
                    if (!std.mem.eql(u8, suf, "1") and !std.mem.eql(u8, suf, "4")) return false;
                    var buf: [64]u8 = undefined;
                    const mac = std.fmt.bufPrint(&buf, "TF_FQ2_DEF_NS56({s},", .{nm}) catch return false;
                    var pbuf: [64]u8 = undefined;
                    const pat = std.fmt.bufPrint(&pbuf, "void tf_fitq2_gemv_bw_##NAME##_{s}(", .{suf}) catch return false;
                    return std.mem.indexOf(u8, src, mac) != null and
                        std.mem.indexOf(u8, src, pat) != null and
                        hasExactSymbol(src, "TF_FQ2_DEF_NS56");
                }
            }
        }
    }
    var buf: [128]u8 = undefined;
    const def = std.fmt.bufPrint(&buf, "void {s}(", .{sym}) catch return false;
    var pos: usize = 0;
    while (std.mem.indexOfPos(u8, src, pos, def)) |at| {
        const left_ok = (at == 0) or !isIdent(src[at - 1]);
        if (left_ok) return true;
        pos = at + 1;
    }
    return false;
}

test "Metal FITQ: v2 spec table ABI and row-invariant splitK match core fitq2_codes" {
    const v2 = @import("fitq2_metal.zig");
    try equal(@as(usize, 32), @sizeOf(v2.GemvArgs));
    try equal(@as(usize, 15), std.enums.values(fitq.codes2.Code).len);
    for (std.enums.values(fitq.codes2.Code), 0..) |c, i| {
        const ref = c.spec();
        const got = v2.specs[i];
        try equal(@as(u32, @intCast(i)), got.code);
        try expect(std.mem.eql(u8, c.name(), got.name));
        try equal(@as(u32, ref.V), got.V);
        try equal(@as(u32, ref.L), got.L);
        try equal(@as(u32, ref.kS), got.kS);
        try equal(@as(u32, ref.f_bits), got.f_bits);
        try equal(@as(u32, @backingInt(ref.fam)), got.fam);
        try equal(@as(u32, ref.sc), got.sc);
        try equal(@as(u32, ref.delta), got.delta);
        try equal(@as(u32, ref.W), got.W);
        try equal(@as(u32, @intCast(ref.coarseWords())), got.w_c);
        try equal(ref.centre256, got.centre256);
        try equal(ref.unit_bits, got.unit_bits);
    }
    for ([_][2]u32{ .{ 5632, 5632 }, .{ 22528, 5632 }, .{ 5632, 22528 }, .{ 7168, 1536 }, .{ 1536, 7168 } }) |sh| {
        const sk = v2.chooseSplitK(sh[0], sh[1]);
        try expect(sk >= 1 and sk <= sh[1] / 16);
        try expect(v2.gemvGridX(sh[0], 1, 10) >= 1);
        try expect(v2.gemvGridX(sh[0], 4, 15) >= 1);
    }
}

test "Metal FITQ: v2 planner refuses bad shapes codes layouts rotations and buffer aliasing" {
    const v2 = @import("fitq2_metal.zig");
    try std.testing.expectError(error.BadShape, v2.validateShape(12, 128, 1, 1));
    try std.testing.expectError(error.BadRotation, v2.validateShape(128, 128, 64, 1));
    try std.testing.expectError(error.BadRotation, v2.validateShape(64, 128, 1, 128));
    try std.testing.expectError(error.BadCode, v2.payloadBytes(128, 128, 16));
    try std.testing.expectError(error.BadCode, v2.gemvKernel(16, 1, 1));
    try std.testing.expectError(error.BadRows, v2.gemvKernel(10, 0, 1));
    try std.testing.expectError(error.BadRows, v2.gemvKernel(10, 5, 1));
    const need_w = try v2.payloadBytes(128, 128, 10);
    try v2.validateLayout(128, 128, 10, need_w, 128 * 4, 16, 16, 128, 128);
    try std.testing.expectError(error.ShortWeights, v2.validateLayout(128, 128, 10, need_w - 1, 128 * 4, 0, 0, 1, 1));
    try std.testing.expectError(error.ShortScales, v2.validateLayout(128, 128, 10, need_w, 128 * 4 - 1, 0, 0, 1, 1));
    try std.testing.expectError(error.BadSigns, v2.validateLayout(128, 128, 10, need_w, 128 * 4, 12, 16, 128, 128));
    try std.testing.expectError(error.BadSigns, v2.validateLayout(128, 128, 10, need_w, 128 * 4, 16, 12, 128, 128));
    const p8_w = try v2.payloadBytes(128, 128, v2.plain8_code_id);
    try equal(@as(u64, 128 * 128), p8_w);
    try v2.validateLayout(128, 128, v2.plain8_code_id, p8_w, 128 * 4, 0, 0, 1, 1);
    const FakeBuf = struct { id: usize };
    const b1 = FakeBuf{ .id = 101 };
    const b2 = FakeBuf{ .id = 202 };
    try v2.validateNoAlias(b1, 0, 128, b2, 0, 128);
    try v2.validateNoAlias(b1, 0, 128, b1, 128, 128);
    try v2.validateNoAlias(b1, 128, 128, b1, 0, 128);
    try std.testing.expectError(error.AliasedBuffer, v2.validateNoAlias(b1, 0, 128, b1, 0, 128));
    try std.testing.expectError(error.AliasedBuffer, v2.validateNoAlias(b1, 0, 129, b1, 128, 128));
    try std.testing.expectError(error.AliasedBuffer, v2.validateNoAlias(b1, 64, 16, b1, 32, 64));
}

test "Metal FITQ: v2 registry entries match exact shader symbols and reject mutated names" {
    const v2 = @import("fitq2_metal.zig");
    try equal(v2.entries.len, records.v2_metal.len);
    for (v2.entries, records.v2_metal) |entry, launch| {
        try expect(std.mem.startsWith(u8, launch.name, "Metal FITQ2 "));
        try expect(std.mem.endsWith(u8, launch.name, entry.symbol));
        try equal(entry.threads, launch.threads);
        try equal(entry.threads, launch.reserved);
        try equal(entry.tg_bytes, launch.tg_memory);
        try expect(launch.offline);
        try expect(entry.tg_bytes == 0);
        try expect(entry.threads == 128);
        try expect(hasConcreteKernel(sources.core_fitq2_gemv, entry.symbol));
    }
    try expect(std.mem.indexOf(u8, sources.core_fitq2_gemv, "#pragma clang fp contract(off)") != null);
    try expect(std.mem.indexOf(u8, sources.core_fitq2_gemv, "#pragma clang fp reassociate(off)") != null);
    try expect(hasExactSymbol(sources.core_fitq2_gemv, "tf_fitq2_gemv_plain8_1"));
    try expect(hasExactSymbol(sources.core_fitq2_gemv, "tf_fitq2_rot128_in"));
    const mut1 = try std.mem.replaceOwned(u8, std.testing.allocator, sources.core_fitq2_gemv, "tf_fitq2_gemv_plain8_1", "tf_fitq2_gemv_plain8_1_broken");
    defer std.testing.allocator.free(mut1);
    try expect(!hasExactSymbol(mut1, "tf_fitq2_gemv_plain8_1"));
    try expect(!hasConcreteKernel(mut1, "tf_fitq2_gemv_plain8_1"));
    const mut2 = try std.mem.replaceOwned(u8, std.testing.allocator, sources.core_fitq2_gemv, "tf_fitq2_rot128_in", "tf_fitq2_rot128_in_broken");
    defer std.testing.allocator.free(mut2);
    try expect(!hasExactSymbol(mut2, "tf_fitq2_rot128_in"));
    try expect(!hasConcreteKernel(mut2, "tf_fitq2_rot128_in"));
    const mut3 = try std.mem.replaceOwned(u8, std.testing.allocator, sources.core_fitq2_gemv, "void tf_fitq2_gemv_bw_##NAME##_4(", "void tf_fitq2_gemv_bw_##NAME##_4_broken(");
    defer std.testing.allocator.free(mut3);
    try expect(!hasConcreteKernel(mut3, "tf_fitq2_gemv_bw_fq4_4"));
    try expect(!hasConcreteKernel(mut3, "tf_fitq2_gemv_bw_fq5_4"));
}

test "Metal FITQ: v2 encoders enforce single split_k source of truth and alias guards" {
    const v2 = @import("fitq2_metal.zig");
    const FakeBuf = struct { id: usize };
    const FakeRef = struct { buf: FakeBuf, off: usize };
    const MockEnc = struct {
        dispatches: usize = 0,
        last_height: u32 = 0,
        last_split_k: u32 = 0,
        pub fn setPipeline(_: *@This(), _: u8) void {}
        pub fn setBuffer(_: *@This(), _: FakeBuf, _: usize, _: u32) void {}
        pub fn setValue(self: *@This(), val: anytype, _: u32) void {
            if (@TypeOf(val) == v2.GemvArgs) self.last_split_k = val.split_k;
        }
        pub fn dispatchGroups(self: *@This(), grid: anytype, _: u32) void {
            self.dispatches += 1;
            self.last_height = grid.height;
        }
    };
    const pool = FakeBuf{ .id = 303 };
    const rw = FakeRef{ .buf = pool, .off = 0 };
    const rs = FakeRef{ .buf = pool, .off = 8192 };
    const rx = FakeRef{ .buf = pool, .off = 8704 };
    const rx_ov = FakeRef{ .buf = pool, .off = 8960 };
    const ry = FakeRef{ .buf = pool, .off = 16384 };
    const rp = FakeRef{ .buf = pool, .off = 24576 };
    var enc = MockEnc{};
    try std.testing.expectError(error.InvalidSplitK, v2.gemvKernel(10, 1, 0));
    const ga0 = v2.GemvArgs{ .n = 128, .k = 128, .rows = 1, .rot_out = 1, .has_out_signs = 0, .out_f32 = 1, .split_k = 0, .code = 10 };
    try std.testing.expectError(error.InvalidSplitK, v2.encodeGemvG1(&enc, 0, rw, rs, rx, ry, rp, ga0, 1, 128));
    try std.testing.expectError(error.InvalidSplitK, v2.encodeReduce(&enc, 0, 0, rp, rs, ry, ga0, 128));
    try equal(@as(usize, 0), enc.dispatches);
    const ga1 = v2.GemvArgs{ .n = 128, .k = 128, .rows = 1, .rot_out = 1, .has_out_signs = 0, .out_f32 = 1, .split_k = 1, .code = 10 };
    try std.testing.expectError(error.AliasedBuffer, v2.encodeGemvG1(&enc, 0, rw, rs, rx, rx, rp, ga1, 1, 128));
    try std.testing.expectError(error.AliasedBuffer, v2.encodeGemvG1(&enc, 0, rw, rs, rx, rx_ov, rp, ga1, 1, 128));
    try equal(@as(usize, 0), enc.dispatches);
    try v2.encodeGemvG1(&enc, 0, rw, rs, rx, ry, rx, ga1, 1, 128);
    try equal(@as(usize, 1), enc.dispatches);
    try equal(@as(u32, 1), enc.last_height);
    try equal(@as(u32, 1), enc.last_split_k);
    const ga2 = v2.GemvArgs{ .n = 128, .k = 128, .rows = 1, .rot_out = 1, .has_out_signs = 0, .out_f32 = 1, .split_k = 2, .code = 10 };
    try std.testing.expectError(error.AliasedBuffer, v2.encodeGemvG1(&enc, 0, rw, rs, rx, ry, rx, ga2, 1, 128));
    try std.testing.expectError(error.AliasedBuffer, v2.encodeGemvG1(&enc, 0, rw, rs, rx, ry, rx_ov, ga2, 1, 128));
    try equal(@as(usize, 1), enc.dispatches);
    try v2.encodeGemvG1(&enc, 0, rw, rs, rx, rx, rp, ga2, 1, 128);
    try equal(@as(usize, 2), enc.dispatches);
    try equal(@as(u32, 2), enc.last_height);
    try equal(@as(u32, 2), enc.last_split_k);
    try std.testing.expectError(error.AliasedBuffer, v2.encodeReduce(&enc, 0, 0, rp, rs, rp, ga2, 128));
    try equal(@as(usize, 2), enc.dispatches);
    try v2.encodeReduce(&enc, 0, 0, rp, rs, ry, ga2, 128);
    try equal(@as(usize, 3), enc.dispatches);
    try equal(@as(u32, 1), enc.last_height);
    try equal(@as(u32, 2), enc.last_split_k);
}
