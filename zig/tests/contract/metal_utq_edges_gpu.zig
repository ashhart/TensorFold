//! Compare wide dispatches with the single-row kernels and inspect both FWHT scratch regions.

const std = @import("std");
const mtl = @import("metal");
const utq = @import("core").utq;
const um = @import("utq_metal");
const Dense = um.dense.DenseFor(mtl);
const Moe = um.moe.MoeFor(mtl);
const counts = [_]usize{ 1, 4, 8, 16, 17, 31, 32, 33, 64, 65, 130 };
const max_rows = counts[counts.len - 1];
const code: um.dense.Code = .{ .bpw_x2 = 8, .cb = .gauss1024_i8 };
const shape: um.moe.Shape = .{ .experts = 3, .top_k = 2, .hidden = 576, .inter = 192 };

fn exact(got: []const u16, want: []const u16) !void {
    if (!std.mem.eql(u16, got, want)) return error.UtqBitMismatch;
}

fn check(got: []u16, want: []const u16) !void {
    try exact(got, want);
    const last = &got[got.len - 1];
    last.* ^= 1;
    defer last.* ^= 1;
    try std.testing.expectError(error.UtqBitMismatch, exact(got, want));
}

fn rotation(comptime F: type, x: mtl.Buffer, mat: F.Packed, rows: usize, scratch: mtl.Buffer, offset: usize) !void {
    const k = mat.eff_k;
    const pad = mat.n_cb * 8;
    var input: [shape.hidden]f32 = undefined;
    var rotated: [um.layout.pad128(shape.hidden)]f32 = undefined;
    var expected: [um.layout.pad128(shape.hidden)]u16 = undefined;
    const got = scratch.slice(u16, offset / 2 + rows * pad)[offset / 2 ..];
    for (0..rows) |i| {
        for (input[0..k], x.slice(u16, rows * k)[i * k ..][0..k]) |*v, b| v.* = F.value(b);
        try utq.oracle.rotateInputBf16(input[0..k], mat.signs.contents()[0..mat.n_cb], k, pad, rotated[0..pad]);
        for (expected[0..pad], rotated[0..pad]) |*v, y| v.* = F.bits(y);
        try check(got[i * pad ..][0..pad], expected[0..pad]);
    }
}

fn projections(comptime F: type, g: F.Gpu, random: std.Random, x: mtl.Buffer) !void {
    const k = shape.hidden;
    const n = 67;
    const pitch = n + 5;
    const mat = try F.Packed.init(g, random, 1, n, k, code);
    defer mat.deinit();
    var pipes = try Dense.load(std.testing.allocator, g.device, &.{code});
    defer pipes.deinit();
    const scratch = try g.buffer(try um.dense.rotBytes(mat.n_cb * 8, max_rows));
    defer scratch.deinit();
    const scalar = try g.buffer(max_rows * pitch * 2);
    defer scalar.deinit();
    const wide = try g.buffer(max_rows * pitch * 2);
    defer wide.deinit();
    const w = try g.buffer(k * n * 2);
    defer w.deinit();
    const scales = try g.buffer(k * n / 64 * 2);
    defer scales.deinit();
    for (scales.slice(f16, k * n / 64)) |*v| v.* = @floatCast(0.001 + random.float(f32) * 0.02);
    for ([_]?um.dense.AuxKind{ null, .int8_gs64, .bf16 }) |kind| {
        if (kind == .bf16) F.fillRows(random, w.slice(u16, k * n)) else random.bytes(w.contents()[0 .. k * n]);
        for (counts) |rows| {
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb, const enc = g.start();
            for ([_]mtl.Buffer{ scalar, wide }, [_]um.dense.Shape{ .narrow, .wide }) |y, config| {
                pipes.shape = config;
                @memset(y.contents()[0 .. rows * pitch * 2], 0xa5);
                if (kind) |aux| {
                    const args = try um.dense.makeAuxArgs(aux, n, k, rows, pitch);
                    pipes.encodeAux(enc, aux, .{ .buf = w }, .{ .buf = scales }, .{ .buf = x }, .{ .buf = y }, args);
                } else {
                    try pipes.encode(enc, mat.matrix(), .{ .buf = g.lut }, .{ .buf = x }, .{ .buf = y }, rows, pitch, .{ .buf = scratch });
                }
            }
            try F.Gpu.finish(cb, enc);
            try check(wide.slice(u16, rows * pitch), scalar.slice(u16, rows * pitch));
            if (kind == null) try rotation(F, x, mat, rows, scratch, 0);
        }
    }
}

fn descriptors(g: anytype, mat: anytype, untied: bool) !mtl.Buffer {
    const meta = try g.buffer(shape.experts * @sizeOf(um.moe.ExpertDesc));
    const stride = mat.n_rt * mat.n_cb * utq.format.tileWords(mat.code.bpw_x2);
    const rates = [_]um.dense.Code{
        code,
        .{ .bpw_x2 = 7, .cb = .gauss128_i8 },
        .{ .bpw_x2 = if (untied) 5 else 6, .cb = .gauss128_i8 },
    };
    for (rates, 0..) |rate, i| meta.slice(um.moe.ExpertDesc, shape.experts)[i] = .of(i * stride, rate);
    return meta;
}

fn experts(comptime F: type, g: F.Gpu, random: std.Random, x: mtl.Buffer) !void {
    const k = shape.hidden;
    const n = shape.inter;
    const gate = try F.Packed.init(g, random, shape.experts, n, k, code);
    defer gate.deinit();
    const up = try F.Packed.init(g, random, shape.experts, n, k, code);
    defer up.deinit();
    @memcpy(up.signs.contents()[0..up.n_cb], gate.signs.contents()[0..gate.n_cb]);
    const down = try F.Packed.init(g, random, shape.experts, k, n, code);
    defer down.deinit();
    const gm = try descriptors(g, gate, false);
    defer gm.deinit();
    const umeta = try descriptors(g, up, true);
    defer umeta.deinit();
    const dm = try descriptors(g, down, false);
    defer dm.deinit();
    const max_pairs = max_rows * shape.top_k;
    const picks = try g.buffer(max_pairs * 4);
    defer picks.deinit();
    for (picks.slice(u32, max_pairs), 0..) |*v, i| v.* = @intCast(if (i % 2 == 0) 0 else 1 + (i / 2) % 2);
    const scratch = try g.buffer((try um.moe.Scratch.init(shape, max_rows)).total);
    defer scratch.deinit();
    const act = try g.buffer(max_pairs * n * 2);
    defer act.deinit();
    const out = try g.buffer(max_pairs * k * 2);
    defer out.deinit();
    const ref_act = try g.buffer(max_pairs * n * 2);
    defer ref_act.deinit();
    const ref_out = try g.buffer(max_pairs * k * 2);
    defer ref_out.deinit();
    var pipes = try Moe.load(std.testing.allocator, g.device);
    defer pipes.deinit();
    var layer: Moe.Layer = .{ .gate = gate.experts(), .up = up.experts(), .down = down.experts() };
    for ([_]bool{ false, true }) |pe| {
        if (pe) {
            layer.gate.meta = .{ .buf = gm };
            layer.up.meta = .{ .buf = umeta };
            layer.down.meta = .{ .buf = dm };
        }
        try pipes.prepare(g.device, layer);
        for (counts) |rows| {
            const pairs = rows * shape.top_k;
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb, const enc = g.start();
            for ([_]usize{ rows, 0 }, [_]mtl.Buffer{ ref_act, act }, [_]mtl.Buffer{ ref_out, out }) |limit, a, y| {
                pipes.narrow_max = limit;
                @memset(a.contents()[0 .. pairs * n * 2], if (limit == 0) 0xa5 else 0x5a);
                @memset(y.contents()[0 .. pairs * k * 2], if (limit == 0) 0xa5 else 0x5a);
                try pipes.encode(enc, layer, shape, .{
                    .x = .{ .buf = x },
                    .picks = .{ .buf = picks },
                    .acts = .{ .buf = a },
                    .out = .{ .buf = y },
                    .lut = .{ .buf = g.lut },
                    .scratch = .{ .buf = scratch },
                }, rows);
            }
            try F.Gpu.finish(cb, enc);
            try check(act.slice(u16, pairs * n), ref_act.slice(u16, pairs * n));
            try check(out.slice(u16, pairs * k), ref_out.slice(u16, pairs * k));
            const at = try um.moe.Scratch.init(shape, rows);
            try rotation(F, x, gate, rows, scratch, at.x_rot);
            try rotation(F, act, down, pairs, scratch, at.a_rot);
        }
    }
}

pub fn run(comptime F: type) !void {
    const g = try F.Gpu.open();
    defer g.close();
    var prng = std.Random.DefaultPrng.init(0x7a11);
    const random = prng.random();
    const x = try g.buffer(max_rows * shape.hidden * 2);
    defer x.deinit();
    F.fillRows(random, x.slice(u16, max_rows * shape.hidden));
    try projections(F, g, random, x);
    try experts(F, g, random, x);
}

const Spy = struct {
    pub const Pipeline = enum { rotate, narrow, wide };
    pub const Buffer = struct {
        address: u64,

        pub fn gpuAddress(b: Buffer) u64 {
            return b.address;
        }
    };

    pub const ComputeEncoder = *Spy;
    rotations: usize = 0,
    products: usize = 0,

    pub fn setPipeline(s: *Spy, pipe: Pipeline) void {
        if (pipe == .rotate) s.rotations += 1 else s.products += 1;
    }

    pub fn setBuffer(_: *Spy, _: Buffer, _: usize, _: usize) void {}
    pub fn setThreadgroupMemory(_: *Spy, _: usize, _: usize) void {}
    pub fn setValue(_: *Spy, _: anytype, _: usize) void {}
    pub fn dispatchGroups(_: *Spy, _: anytype, _: anytype) void {}
    pub fn barrier(_: *Spy) void {}
};

test "rotation reuse is scoped to the same input, signs, shape and scratch" {
    const D = um.dense.DenseFor(Spy);
    const a = std.testing.allocator;
    var d: D = .{ .a = a, .aux = undefined, .shape = .wide };
    defer d.entries.deinit(a);
    try d.entries.append(a, .{ .code = code, .rot = .rotate, .rows = .narrow, .wide = .wide });
    const buf: D.Ref = .{ .buf = .{ .address = 4096 } };
    var m: D.Matrix = .{ .words = buf, .scales = buf, .signs = buf, .code = code, .n_rt = 2, .n_cb = 32, .eff_n = 64, .eff_k = 256 };
    var spy: Spy = .{};
    var saved: ?um.dense.Rotation = null;
    var input = buf;
    var scratch = buf;
    for (0..3) |i| {
        m.words.off = 1024 * i;
        try d.encodeShared(&spy, m, buf, input, buf, 33, 192, scratch, &saved);
    }
    try std.testing.expectEqual(@as(usize, 1), spy.rotations);
    try std.testing.expectEqual(@as(usize, 3), spy.products);
    for (0..8) |i| {
        switch (i) {
            0 => m.signs.off += 4,
            1 => m.signs.buf.address += 4096,
            2 => input.off += 2,
            3 => m.eff_k -= 1,
            4 => m.n_cb += 16,
            5 => scratch.off += 256,
            6 => {},
            7 => saved = null,
            else => unreachable,
        }
        try d.encodeShared(&spy, m, buf, input, buf, if (i >= 6) 32 else 33, 192, scratch, &saved);
        try std.testing.expectEqual(i + 2, spy.rotations);
    }
}
