//! CPU census, independent fixtures and actual production dispatch recording for GLM window contracts.
const std = @import("std");
const contract = @import("contract");
const c = contract.spec;
const cases = @import("tests/contract/glm_rows_cases.zig");
const Fixture = @import("tests/contract/glm_rows_fixture.zig").Fixture;
const metal = @import("metal");
const tf = @import("tensorfold");
const wide = tf.glm.wide;
const Affine = tf.glm.affine.Affine;
const Probe = @import("tests/contract/metal_glm_rows.zig").Probe;
const sources = @import("kernel_sources");
const a = std.testing.allocator;
const Collector = struct {
    a: std.mem.Allocator,
    list: std.ArrayList(cases.Entry) = .empty,
    pub fn add(s: *@This(), v: cases.Entry, _: []const u8) !void {
        try s.list.append(s.a, v);
    }
};
test "GLM window contract: all twelve row symbols and both gather paths reach the actual collector" {
    var found: Collector = .{ .a = a };
    defer found.list.deinit(a);
    try cases.visit(&found, null);
    try std.testing.expectEqual(@as(usize, 78), found.list.items.len);
    var controls: usize = 0;
    for (found.list.items) |v| controls += @intFromBool(v.mode == .control);
    try std.testing.expectEqual(@as(usize, 24), controls);
    for ([_]cases.Kind{ .narrow, .wide, .down, .glu }) |kind| for (cases.bits) |bits| {
        var modes: [4]usize = @splat(0);
        for (found.list.items) |v| if (v.kind == kind and v.bits == bits) {
            modes[@backingInt(v.mode)] += 1;
        };
        try std.testing.expectEqualSlices(usize, if (kind == .glu) &.{ 1, 1, 1, 1 } else &.{ 1, 1, 1, 0 }, &modes);
    };
    const main = @embedFile("tests/contract/metal_main.zig");
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, main, "try glm_windows.collect(o.only);"));
    found.list.clearRetainingCapacity();
    try cases.visit(&found, "narrow q3");
    try std.testing.expectEqual(@as(usize, 3), found.list.items.len);
}
test "GLM window contract: real shapes and every window width are admitted, replacements name a frozen predecessor" {
    for (cases.entries) |v| {
        const served = cases.served(v.kind);
        const s = cases.spec(v, "test", &served);
        for (served) |shape| try std.testing.expect(Fixture.takes(v, shape));
        for (1..18) |m| {
            var found = false;
            for (served) |shape| if (shape.rows == m) {
                found = true;
            };
            try std.testing.expect(found);
        }
        try std.testing.expect((s.replaces != null) == (v.mode == .replacement or v.mode == .control));
        const shapes = try c.shapes(a, s);
        defer a.free(shapes);
        var saw_tail = false;
        for (shapes) |shape| if (shape.k == 544 or shape.k == 576) {
            saw_tail = true;
        };
        try std.testing.expect(saw_tail);
    }
}
test "GLM window contract: logical maps retain head strides, empty experts, permutation, repeated picks and padding" {
    for ([_]cases.Kind{ .narrow, .wide, .down, .glu }) |kind| {
        const v: cases.Entry = .{ .kind = kind, .bits = 3, .mode = .oracle };
        const f = try Fixture.init(a, v, .{ .rows = 7, .n = 8, .k = 576 }, .random, 1130);
        defer f.deinit();
        @memset(f.f.scales, c.toBf16(0.5));
        @memset(f.f.biases, c.toBf16(-1));
        for (0..f.f.shape.rows) |r| @memset(f.f.x[r * 576 ..][0..576], c.toBf16(@floatFromInt(r + 1)));
        for (0..f.f.shape.n) |j| @memset(f.f.codes[j * 576 ..][0..576], @intCast(j % 3 + 1));
        const want = try a.alloc(f64, f.count());
        defer a.free(want);
        const mag = try a.alloc(f64, f.count());
        defer a.free(mag);
        f.reference(want, mag);
        const used = try a.alloc(bool, f.outputElements());
        defer a.free(used);
        @memset(used, false);
        for (want, 0..) |w, i| {
            const out_row = i / 8;
            const sorted = if (kind == .down) 6 - out_row else out_row;
            const is_rows = kind == .narrow or kind == .wide;
            const input_row = if (is_rows) out_row else if (kind == .glu) (6 - sorted) / 2 else sorted;
            const column = if (is_rows) (out_row % 2) * 8 + i % 8 else (if (sorted < 3) @as(usize, 1) else 3) * 8 + i % 8;
            const at = f.coordinates(i);
            try std.testing.expectEqual(input_row, at.row);
            try std.testing.expectEqual(column, at.col);
            const expected_index = if (is_rows) (out_row / 2) * 32 + (out_row % 2) * 12 + i % 8 else out_row * 16 + i % 8;
            try std.testing.expectEqual(expected_index, f.outputIndex(i));
            const expected = 576 * @as(f64, @floatFromInt(input_row + 1)) * (0.5 * @as(f64, @floatFromInt(column % 3 + 1)) - 1);
            try std.testing.expectEqual(expected, w);
            try std.testing.expect(!used[f.outputIndex(i)]);
            used[f.outputIndex(i)] = true;
        }
        const x = try a.alloc(u16, f.inputElements());
        defer a.free(x);
        f.packX(x);
        for (0..f.f.shape.rows) |r| {
            const offset = if (kind == .narrow or kind == .wide) (r / 2) * 1168 + (r % 2) * 576 else r * 576;
            try std.testing.expectEqualSlices(u16, f.f.x[r * 576 ..][0..576], x[offset..][0..576]);
        }
        if (f.heads == 2) try std.testing.expectEqual(@as(u16, 0x7fc1), x[2 * 576]);
        if (kind == .down or kind == .glu) {
            try std.testing.expectEqualSlices(i32, &.{ 0, 0, 3, 3 }, &f.offsets);
            try std.testing.expectEqualSlices(i32, &.{ 6, 5, 4, 3, 2, 1, 0 }, f.order);
        }
    }
}
test "GLM window contract: every dispatched source control has a nontrivial oracle witness" {
    const text = sources.core_row_projection ++ sources.glm_rows ++ sources.glm_gather;
    for (cases.entries) |v| {
        if (v.mode != .control) continue;
        const changed = try cases.source(a, text, v);
        defer a.free(changed);
        try std.testing.expect(!std.mem.eql(u8, changed, text));
        const f = try Fixture.init(a, v, .{ .rows = 7, .n = 8, .k = 576 }, .random, 0x1130 + @as(u64, v.bits));
        defer f.deinit();
        try std.testing.expect(f.controlDiffers());
    }
    for ([_]cases.Mode{ .oracle, .up_oracle }) |mode| {
        const text_ = try cases.source(a, text, .{ .kind = .glu, .bits = 3, .mode = mode });
        defer a.free(text_);
        try std.testing.expect(std.mem.indexOf(u8, text_, cases.glu_store) == null);
        try std.testing.expect(std.mem.indexOf(u8, text_, if (mode == .oracle) "bfloat(acc[b][j])" else "bfloat(up[b][j])") != null);
    }
}
test "GLM window contract: each raw projection stress fixture rejects reduced sums in every order" {
    for (cases.bits) |bits| for ([_]cases.Kind{ .narrow, .down, .glu }) |kind| for ([_]cases.Mode{ .oracle, .up_oracle }) |mode| {
        if (mode == .up_oracle and kind != .glu) continue;
        for ([_]usize{ 4096, 16384 }) |k| for ([_]u64{ 0x6b63, 0xa11ce }) |seed| {
            const v: cases.Entry = .{ .kind = kind, .bits = bits, .mode = mode };
            const f = try Fixture.init(a, v, .{ .rows = 4, .n = 4, .k = k }, .stress, seed);
            defer f.deinit();
            var want: [16]f64 = undefined;
            var mag: [16]f64 = undefined;
            var got: [16]f64 = undefined;
            f.reference(&want, &mag);
            const served = cases.served(kind);
            const spec = cases.spec(v, "test", &served);
            for ([_]contract.gates.Order{ .sequential, .pairwise, .strided }) |order| {
                try f.simulate(.f32, order, &got);
                try std.testing.expectEqualSlices(f64, &want, &got);
                for ([_]c.Accum{ .f16, .bf16 }) |acc| {
                    try f.simulate(acc, order, &got);
                    var most: f64 = 0;
                    for (got, want) |value, expected| most = @max(most, if (std.math.isFinite(value)) @abs(value - expected) / c.boundExact(spec, expected) else std.math.inf(f64));
                    if (most < 100) std.debug.print("weak stress q{d} {s} {s} k{d} {s}/{s}: {d}\n", .{ bits, @tagName(kind), @tagName(mode), k, @tagName(acc), @tagName(order), most });
                    try std.testing.expect(most >= 100);
                }
            }
        };
    };
}
test "GLM window contract: actual dense and per-head launchers select narrow/wide, strides and four-column grids" {
    for (cases.bits, 0..) |bits, i| for ([_]u32{ 1, 2, 3, 4, 5, 8, 16 }) |rows| {
        var p: wide.Pipes = undefined;
        p.rows[i] = 11;
        p.rows_wide[i] = 22;
        const q: Affine = .{ .w = .{ .buf = .{ .id = 2 }, .off = 24 }, .s = .{ .buf = .{ .id = 3 }, .off = 32 }, .b = .{ .buf = .{ .id = 4 }, .off = 48 }, .n = 24, .k = 576, .bits = bits, .group = 32 };
        var record: metal.Record = .{};
        wide.perHead(&p, .{ .r = &record }, q, 2, .{ .in = .{ .buf = .{ .id = 1 }, .off = 64 }, .out = .{ .buf = .{ .id = 5 }, .off = 80 }, .ldx = 1200, .ldo = 40, .rows = rows }, 576, 16);
        try std.testing.expectEqual(@as(usize, 1), record.n);
        const pass = record.passes[0];
        const dims = std.mem.bytesToValue(wide.RowDims, pass.values[4][0..@sizeOf(wide.RowDims)]);
        try std.testing.expectEqual(@as(u32, if (rows < 4) 11 else 22), pass.pipe);
        try std.testing.expectEqual(@as(usize, 3), pass.grid.width);
        try std.testing.expectEqual(@as(usize, 2), pass.grid.height);
        try std.testing.expectEqual(@as(usize, 64), pass.threads.width);
        try std.testing.expectEqual(@as(i32, 1200), dims.ldx);
        try std.testing.expectEqual(@as(i32, 16), dims.hso);
        try std.testing.expectEqual(@as(usize, 80), pass.buffers[5].off);
    };
}
test "GLM window contract: actual gather binds independent up width, empty-expert tiles and output stride" {
    const q: Affine = .{ .w = .{ .buf = .{ .id = 2 } }, .s = .{ .buf = .{ .id = 3 } }, .b = .{ .buf = .{ .id = 4 } }, .n = 12, .k = 576, .bits = 3, .group = 32 };
    var up = q;
    up.bits = 6;
    up.group = 64;
    var record: metal.Record = .{};
    wide.gather.encode(metal.ComputeEncoder{ .r = &record }, 99, q, up, .{ .x = .{ .buf = .{ .id = 1 } }, .offsets = .{ .buf = .{ .id = 6 } }, .order = .{ .buf = .{ .id = 7 } }, .out = .{ .buf = .{ .id = 5 } } }, 9, 4, 2, 20, 10);
    const pass = record.passes[0];
    const d = std.mem.bytesToValue(wide.gather.Dims, pass.values[4][0..@sizeOf(wide.gather.Dims)]);
    try std.testing.expectEqual(@as(i32, 3), d.bits);
    try std.testing.expectEqual(@as(i32, 6), d.up_bits);
    try std.testing.expectEqual(@as(i32, 64), d.up_group);
    try std.testing.expectEqual(@as(i32, 20), d.ldo);
    try std.testing.expectEqual(@as(usize, 2), pass.grid.width);
    try std.testing.expectEqual(@as(usize, 6), pass.grid.height);
    try std.testing.expectEqual(@as(usize, 6), pass.buffers[6].id);
    try std.testing.expectEqual(@as(usize, 7), pass.buffers[7].id);
}

test "GLM window contract: the real adapter encodes the new grid and original kernel independently" {
    const f = try Fixture.init(a, .{ .kind = .wide, .bits = 3, .mode = .replacement }, .{ .rows = 3, .n = 12, .k = 576 }, .random, 1130);
    defer f.deinit();
    var p: Probe = .{
        .a = a,
        .rig = .{ .a = a, .device = .{}, .queue = .{} },
        .v = f.v,
        .name = "test",
        .served = cases.served(.wide),
        .pipe = 11,
        .base_pipe = 33,
        .f = f,
        .x = .{ .buf = .{ .id = 1 }, .off = 64 },
        .w = .{ .w = .{ .buf = .{ .id = 2 }, .off = 80 }, .s = .{ .buf = .{ .id = 3 }, .off = 96 }, .b = .{ .buf = .{ .id = 4 }, .off = 112 } },
        .y = .{ .buf = .{ .id = 5 }, .off = 128 },
        .base = .{ .buf = .{ .id = 6 }, .off = 144 },
    };
    var record: metal.Record = .{};
    p.encode(metal.ComputeEncoder{ .r = &record }, p.pipe, p.y, false);
    try p.encodePredecessor(metal.ComputeEncoder{ .r = &record });
    try std.testing.expectEqual(@as(u32, 11), record.passes[0].pipe);
    try std.testing.expectEqual(@as(u32, 33), record.passes[1].pipe);
    try std.testing.expectEqual(@as(usize, 3), record.passes[0].grid.width);
    try std.testing.expectEqual(@as(usize, 2), record.passes[1].grid.width);
    try std.testing.expectEqual(@as(usize, 144), record.passes[1].buffers[5].off);
    p.base_pipe = null;
    try std.testing.expectError(error.MissingPredecessor, p.encodePredecessor(metal.ComputeEncoder{ .r = &record }));
}
test "GLM window contract: nonfinite raw taps retain mixed finite and nonfinite outputs" {
    for (cases.entries) |v| {
        if (v.mode != .oracle and v.mode != .up_oracle) continue;
        const f = try Fixture.init(a, v, .{ .rows = 5, .n = 8, .k = 576 }, .nonfinite, 0x6b63);
        defer f.deinit();
        const want = try a.alloc(f64, f.count());
        defer a.free(want);
        const mag = try a.alloc(f64, f.count());
        defer a.free(mag);
        f.reference(want, mag);
        var nonfinite: usize = 0;
        for (want) |value| nonfinite += @intFromBool(!std.math.isFinite(value));
        try std.testing.expect(nonfinite > 0 and nonfinite < want.len);
    }
}

test "GLM window contract: frozen kernels are the actual pre-change bytes, not the replacement oracle" {
    const files = .{
        .{ @embedFile("tests/contract/baselines/glm_row_projection.metal.txt"), "4631914a81bb4dfeaec7d09f8078ba7453b37935272061406ea59ecd2322547c" },
        .{ @embedFile("tests/contract/baselines/glm_rows.metal.txt"), "92f6e89d1162b07eff3868105900b2f3e72951db49e3d465a74eb99ad1aaaf1e" },
        .{ @embedFile("tests/contract/baselines/glm_gather.metal.txt"), "56b05e1cf8eef8a2f9d43a9de1eb3cac9dd5a2281b3d7f6d5a967e164c89488d" },
    };
    inline for (files) |file| {
        var hash: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(file[0], &hash, .{});
        const hex = std.fmt.bytesToHex(hash, .lower);
        try std.testing.expectEqualStrings(file[1], &hex);
    }
    const original = @import("tests/contract/metal_glm_rows.zig").predecessor_source;
    try std.testing.expect(std.mem.startsWith(u8, original, files[0][0]));
    try std.testing.expect(std.mem.indexOf(u8, original, "decltype(glm_rows<B, true>)") == null);
    try std.testing.expect(std.mem.indexOf(u8, sources.glm_rows, "decltype(glm_rows<B, true>)") != null);
}
test "GLM window contract: clipped final SwiGLU retains its stress reference without pretending to prove sums" {
    for (cases.bits) |bits| for ([_]u64{ 0x6b63, 0xa11ce }) |seed| {
        const v: cases.Entry = .{ .kind = .glu, .bits = bits, .mode = .replacement };
        const f = try Fixture.init(a, v, .{ .rows = 4, .n = 4, .k = 4096 }, .stress, seed);
        defer f.deinit();
        var want: [16]f64 = undefined;
        var mag: [16]f64 = undefined;
        var got: [16]f64 = undefined;
        f.reference(&want, &mag);
        const served = cases.served(.glu);
        const spec = cases.spec(v, "test", &served);
        try std.testing.expectEqual(@as(f64, 0), spec.sums.f16);
        try std.testing.expectEqual(@as(f64, 0), spec.sums.bf16);
        try std.testing.expect(spec.sums.why.len != 0);
        for ([_]contract.gates.Order{ .sequential, .pairwise, .strided }) |order| {
            try f.simulate(.f32, order, &got);
            for (got, want, mag) |value, w, m| try std.testing.expect(@abs(value - w) <= c.bound(spec, f.shape, w, m));
        }
    };
}

test "GLM window contract: gate and up observers read different matrices at independently selected widths" {
    for (cases.bits) |bits| {
        const f = try Fixture.init(a, .{ .kind = .glu, .bits = bits, .mode = .up_oracle }, .{ .rows = 7, .n = 8, .k = 576 }, .random, 1130);
        defer f.deinit();
        @memset(f.f.codes, 1);
        @memset(f.up.?.codes, 3);
        @memset(f.f.scales, c.toBf16(1));
        @memset(f.up.?.scales, c.toBf16(1));
        @memset(f.f.biases, 0);
        @memset(f.up.?.biases, 0);
        @memset(f.f.x, c.toBf16(1));
        @memset(f.up.?.x, c.toBf16(1));
        try std.testing.expect(f.f.bits != f.up.?.bits and f.f.group != f.up.?.group);
        var want: [56]f64 = undefined;
        var mag: [56]f64 = undefined;
        f.reference(&want, &mag);
        for (want) |w| try std.testing.expectEqual(@as(f64, 3 * 576), w);
        var gate = f;
        gate.v.mode = .oracle;
        gate.reference(&want, &mag);
        for (want) |w| try std.testing.expectEqual(@as(f64, 576), w);
    }
}

fn metalScalarBf(v: f32) f32 {
    const normal = if (@abs(v) < 0x1p-126) std.math.copysign(@as(f32, 0), v) else v;
    return c.fromBf16(c.toBf16(normal));
}
fn metalScalarGlu(gate: f64, value: f64) f64 {
    const x = metalScalarBf(@min(metalScalarBf(@floatCast(gate)), 10));
    const up = metalScalarBf(std.math.clamp(metalScalarBf(@floatCast(value)), -10, 10));
    const e = metalScalarBf(@exp(@abs(x)));
    const y = metalScalarBf(1 / metalScalarBf(1 + e));
    return metalScalarBf(metalScalarBf(x * (if (x < 0) y else metalScalarBf(1 - y))) * up);
}
fn fixedGluDots(f: Fixture) void {
    for ([_]contract.affine.Affine{ f.f, f.up.? }, [_]u8{ 11, 2 }) |q, delta| {
        const half: u8 = @as(u8, 1) << @intCast(q.bits - 1);
        for (0..q.shape.n) |j| for (0..q.shape.k / 2) |i| {
            q.codes[j * q.shape.k + i] = half + delta;
            q.codes[j * q.shape.k + q.shape.k / 2 + i] = half - delta;
        };
    }
}
test "GLM window contract: exact FP32 dots cannot falsely fail final GLU at a subnormal sigmoid" {
    for ([_]u8{ 5, 6 }) |bits| {
        const shape: c.Shape = .{ .rows = 4, .n = 4, .k = 4096 };
        const v: cases.Entry = .{ .kind = .glu, .bits = bits, .mode = .replacement };
        const f = try Fixture.init(a, v, shape, .stress, 0x6b63);
        defer f.deinit();
        fixedGluDots(f);
        var want: [16]f64 = undefined;
        var mag: [16]f64 = undefined;
        f.reference(&want, &mag);
        const spec = cases.spec(v, "normal nonlinear stress", &.{shape});
        for (want, mag, 0..) |w, m, i| {
            const at = f.coordinates(i);
            const gate = f.f.one(at.row, at.col)[0];
            const up = f.up.?.one(at.row, at.col)[0];
            const got = metalScalarGlu(gate, up);
            try std.testing.expect(@abs(got - w) <= c.bound(spec, shape, w, m));
        }
        for ([_]cases.Mode{ .oracle, .up_oracle }) |mode| {
            const raw = try Fixture.init(a, .{ .kind = .glu, .bits = bits, .mode = mode }, shape, .stress, 0x6b63);
            defer raw.deinit();
            fixedGluDots(raw);
            const at = raw.coordinates(0);
            try std.testing.expectEqual(@as(f64, -88), raw.f.one(at.row, at.col)[0]);
            try std.testing.expectEqual(@as(f64, -16), raw.up.?.one(at.row, at.col)[0]);
            for ([_]contract.affine.Affine{ raw.f, raw.up.? }) |q| {
                for (q.scales) |s| try std.testing.expectEqual(c.toBf16(1), s);
                for (q.biases) |b| try std.testing.expectEqual(c.toBf16(-@as(f32, @floatFromInt(@as(u32, 1) << @intCast(q.bits - 1)))), b);
            }
        }
    }
}

test "GLM window contract: final nonlinear stress stays normal across widths, groups and seeds" {
    for (cases.bits) |bits| for ([_]usize{ 3, 4 }) |rows| for ([_]usize{ 576, 4096 }) |k| for ([_]u64{ 0x6b63, 0xa11ce }) |seed| {
        const shape: c.Shape = .{ .rows = rows, .n = 4, .k = k };
        const v: cases.Entry = .{ .kind = .glu, .bits = bits, .mode = .replacement };
        const f = try Fixture.init(a, v, shape, .stress, seed);
        defer f.deinit();
        var want: [16]f64 = undefined;
        var mag: [16]f64 = undefined;
        f.reference(want[0..f.count()], mag[0..f.count()]);
        const spec = cases.spec(v, "normal nonlinear stress", &.{shape});
        for (0..f.count()) |i| {
            const at = f.coordinates(i);
            const gate = f.f.one(at.row, at.col)[0];
            const up = f.up.?.one(at.row, at.col)[0];
            try std.testing.expect(gate < 0 and gate >= -16 and up < 0 and up >= -16);
            try std.testing.expect(want[i] >= 0x1p-126);
            const got = metalScalarGlu(gate, up);
            try std.testing.expect(@abs(got - want[i]) <= c.bound(spec, shape, want[i], mag[i]));
        }
    };
}

fn scalarNeighbor(value: f32, direction: i8) f32 {
    return if (direction == 0) value else std.math.nextAfter(f32, value, if (direction < 0) 0 else std.math.inf(f32));
}
fn scalarGluRounding(gate: f64, value: f64, exp_direction: i8, reciprocal_direction: i8) f64 {
    @setFloatMode(.strict);
    const x = metalScalarBf(@min(metalScalarBf(@floatCast(gate)), 10));
    const up = metalScalarBf(std.math.clamp(metalScalarBf(@floatCast(value)), -10, 10));
    const exp32: f32 = @floatCast(@exp(@as(f64, @abs(x))));
    const e = metalScalarBf(scalarNeighbor(exp32, exp_direction));
    const y = metalScalarBf(scalarNeighbor(1 / metalScalarBf(1 + e), reciprocal_direction));
    return metalScalarBf(metalScalarBf(x * (if (x < 0) y else metalScalarBf(1 - y))) * up);
}
test "GLM window contract: a normal q8 scalar exp midpoint cannot falsely reject exact FP32 dots" {
    const shape: c.Shape = .{ .rows = 4, .n = 4, .k = 4096 };
    const v: cases.Entry = .{ .kind = .glu, .bits = 8, .mode = .replacement };
    const f = try Fixture.init(a, v, shape, .stress, 0x6b63);
    defer f.deinit();
    const deltas = [_]u8{ 54, 54, 55, 55, 55, 55, 55, 55 };
    for ([_]contract.affine.Affine{ f.f, f.up.? }) |q| {
        const half: u8 = @as(u8, 1) << @intCast(q.bits - 1);
        for (0..q.shape.n) |j| for (0..q.shape.k / 2) |i| {
            const delta: u8 = if (q.bits == 8 and i < deltas.len) deltas[i] else 1;
            q.codes[j * q.shape.k + i] = half + delta;
            q.codes[j * q.shape.k + q.shape.k / 2 + i] = half - delta;
        };
    }
    const at = f.coordinates(0);
    const gate = f.f.one(at.row, at.col)[0];
    const up = f.up.?.one(at.row, at.col)[0];
    try std.testing.expectEqual(@as(f64, -6.84375), gate);
    try std.testing.expectEqual(@as(f64, -8), up);
    const exp32: f32 = @floatCast(@exp(@as(f64, 6.84375)));
    try std.testing.expectEqual(@as(u32, 0x8001), @as(u32, @bitCast(exp32)) & 0xffff);
    try std.testing.expect(c.toBf16(exp32) != c.toBf16(scalarNeighbor(exp32, -1)));
    var want: [16]f64 = undefined;
    var mag: [16]f64 = undefined;
    f.reference(&want, &mag);
    const got = scalarGluRounding(gate, up, -1, 0);
    try std.testing.expectEqual(@as(f64, 0.05810546875), want[0]);
    try std.testing.expectEqual(@as(f64, 0.05859375), got);
    const spec = cases.spec(v, "scalar midpoint", &.{shape});
    var without_postops = spec;
    without_postops.ops = 0;
    without_postops.mids = 0;
    const old_ratio = @abs(got - want[0]) / c.bound(without_postops, shape, want[0], mag[0]);
    try std.testing.expect(old_ratio > 2.14 and old_ratio < 2.15);
    try std.testing.expect(@abs(got - want[0]) <= c.bound(spec, shape, want[0], mag[0]));
}
test "GLM window contract: only final GLU budgets the two staged scalar paths" {
    const u: f64 = 0x1p-8;
    const f32_u: f64 = 0x1p-24;
    var spread: f64 = 1;
    for (0..6) |_| spread *= ((1 + u) / (1 - u)) * ((1 + f32_u) / (1 - f32_u));
    for (cases.entries) |v| {
        const shapes = cases.served(v.kind);
        const spec = cases.spec(v, "scalar rounding budget", &shapes);
        if (v.kind == .glu and v.mode == .replacement) {
            try std.testing.expect(c.boundExact(spec, 1) >= spread - 1);
            try std.testing.expect(c.boundExact(spec, 1) < 0.0625);
        } else {
            try std.testing.expectEqual(@as(f64, 0), spec.ops);
            try std.testing.expectEqual(@as(f64, 0), spec.mids);
        }
    }
}
test "GLM window contract: every nonlinear stress residual covers scalar FP32 rounding neighbors" {
    const shape: c.Shape = .{ .rows = 4, .n = 4, .k = 4096 };
    for (cases.bits, 0..) |bits, index| {
        const up_bits = cases.bits[(index + 1) % cases.bits.len];
        const scale = std.math.ldexp(@as(f64, 1), 2 - @as(i32, bits));
        const up_scale = std.math.ldexp(@as(f64, 1), 2 - @as(i32, up_bits));
        const gate_max = 8 * ((@as(usize, 1) << @intCast(bits - 1)) - 1);
        const up_max = 8 * ((@as(usize, 1) << @intCast(up_bits - 1)) - 1);
        const spec = cases.spec(.{ .kind = .glu, .bits = bits, .mode = .replacement }, "all scalar residuals", &.{shape});
        for (8..gate_max + 1) |n| for (8..up_max + 1) |m| {
            const gate = -@as(f64, @floatFromInt(n)) * scale;
            const up = -@as(f64, @floatFromInt(m)) * up_scale;
            const want = scalarGluRounding(gate, up, 0, 0);
            try std.testing.expect(want >= 0x1p-126);
            const limit = c.bound(spec, shape, want, @abs(want));
            try std.testing.expect(limit < want);
            for ([_]i8{ -1, 0, 1 }) |e| for ([_]i8{ -1, 0, 1 }) |r| {
                const got = scalarGluRounding(gate, up, e, r);
                try std.testing.expect(@abs(got - want) <= limit);
            };
        };
    }
}

test "GLM window contract: eh reference parallel rows preserve FP64 bytes and thread failure fallback" {
    try @import("tests/contract/metal_glm_eh.zig").checkParallelReference();
}

test "GLM window contract: fixture parallel reference preserves every variant map and thread failure bytes" {
    try @import("tests/contract/glm_rows_fixture.zig").checkParallelReference();
}

test "GLM window contract: qmv and qmvp entries share one template across all 15 shapes" {
    var qmv_count: usize = 0;
    var qmvp_count: usize = 0;
    for (sources.glm.all, 0..) |kernel, i| {
        const is_qmv = std.mem.startsWith(u8, kernel.key, "qmv_");
        const is_qmvp = std.mem.startsWith(u8, kernel.key, "qmvp_");
        if (!is_qmv and !is_qmvp) continue;
        if (is_qmv) qmv_count += 1 else qmvp_count += 1;
        try std.testing.expectEqual(@as(usize, 1), kernel.functions.len);
        const fn_name = kernel.functions[0];
        for (sources.glm.all[i + 1 ..]) |other| {
            try std.testing.expect(!std.mem.eql(u8, fn_name, other.functions[0]));
        }
        try std.testing.expect(std.mem.indexOf(u8, kernel.source, "template <int K, int N, int RPS, typename OUT_T>") != null);
        var needle_buf: [256]u8 = undefined;
        const host_needle = try std.fmt.bufPrint(&needle_buf, "[[host_name(\"{s}\")]]", .{fn_name});
        try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, kernel.source, host_needle));
        const out_needle = if (is_qmvp) ", 4, float>)" else ", 4, bfloat16_t>)";
        try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, kernel.source, out_needle));
    }
    try std.testing.expectEqual(@as(usize, 12), qmv_count);
    try std.testing.expectEqual(@as(usize, 3), qmvp_count);
}

test "GLM window contract: moe_gateup and moe_down entries share two templates across all 6 shapes" {
    var gateup_count: usize = 0;
    var down_count: usize = 0;
    for (sources.glm.all, 0..) |kernel, i| {
        const is_gu = std.mem.startsWith(u8, kernel.key, "moe_gateup_");
        const is_dn = std.mem.startsWith(u8, kernel.key, "moe_down_");
        if (!is_gu and !is_dn) continue;
        if (is_gu) gateup_count += 1 else down_count += 1;
        try std.testing.expectEqual(@as(usize, 1), kernel.functions.len);
        const fn_name = kernel.functions[0];
        for (sources.glm.all[i + 1 ..]) |other| {
            try std.testing.expect(!std.mem.eql(u8, fn_name, other.functions[0]));
        }
        var needle_buf: [256]u8 = undefined;
        const host_needle = try std.fmt.bufPrint(&needle_buf, "[[host_name(\"{s}\")]]", .{fn_name});
        try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, kernel.source, host_needle));
        if (is_gu) {
            try std.testing.expect(std.mem.indexOf(u8, kernel.source, "[[kernel]] void tf_glm5_fused_moe_gateup(") != null);
        } else {
            try std.testing.expect(std.mem.indexOf(u8, kernel.source, "SLB, typename OUT_T>") != null);
            const out_needle = if (std.mem.eql(u8, kernel.key, "moe_down_2h")) ", 8, float>)" else ", 8, bfloat16_t>)";
            try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, kernel.source, out_needle));
        }
    }
    try std.testing.expectEqual(@as(usize, 3), gateup_count);
    try std.testing.expectEqual(@as(usize, 3), down_count);
}

test "GLM window contract: gemv_t and gemv_scores entries share two templates across all 5 tilings" {
    var gemv_t_count: usize = 0;
    var gemv_scores_count: usize = 0;
    for (sources.glm.all, 0..) |kernel, i| {
        const is_t = std.mem.startsWith(u8, kernel.key, "gemv_t_");
        const is_s = std.mem.startsWith(u8, kernel.key, "gemv_scores");
        if (!is_t and !is_s) continue;
        if (is_t) gemv_t_count += 1 else gemv_scores_count += 1;
        try std.testing.expectEqual(@as(usize, 1), kernel.functions.len);
        const fn_name = kernel.functions[0];
        for (sources.glm.all[i + 1 ..]) |other| {
            try std.testing.expect(!std.mem.eql(u8, fn_name, other.functions[0]));
        }
        var needle_buf: [256]u8 = undefined;
        const host_needle = try std.fmt.bufPrint(&needle_buf, "[[host_name(\"{s}\")]]", .{fn_name});
        try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, kernel.source, host_needle));
        const sym = if (is_t) "[[kernel]] void tf_glm5_gemv_t_rows(" else "[[kernel]] void tf_glm5_gemv_rows(";
        try std.testing.expect(std.mem.indexOf(u8, kernel.source, sym) != null);
    }
    try std.testing.expectEqual(@as(usize, 2), gemv_t_count);
    try std.testing.expectEqual(@as(usize, 3), gemv_scores_count);
}
