//! TensorFold oQh v2 projection tests against the FP64 format specification.
const std = @import("std");
const mtl = @import("metal");
const oqh = @import("oqh.zig");
const ref = @import("oqh_reference_test.zig");

const Ref = struct {
    buf: mtl.Buffer,
    off: usize,

    pub fn ptr(b: Ref, comptime T: type) [*]T {
        return @ptrCast(@alignCast(b.buf.contents() + b.off));
    }
};

const Matrix = struct { words: Ref, rscale: Ref, isign: Ref, osign: Ref, k: u32, n: u32, w: u32, rot: u32, shared_isign: bool };

fn bits(b: Ref, len: usize) void {
    for (b.ptr(u32)[0..len], 0..) |*v, i| v.* = @as(u32, @intCast(i)) *% 2654435761 +% 1234567;
}

fn matrix(buf: mtl.Buffer, start: usize, n: u32, k: u32, w: u32, experts: u32, shared: bool) Matrix {
    const meta = start + @as(usize, experts) * n * k * w / 64;
    const m: Matrix = .{ .words = .{ .buf = buf, .off = start }, .rscale = .{ .buf = buf, .off = meta }, .isign = .{ .buf = buf, .off = meta + 10000 }, .osign = .{ .buf = buf, .off = meta + 20000 }, .k = k, .n = n, .rot = @min(k & (0 -% k), 4096), .w = w, .shared_isign = shared };
    bits(m.words, experts * n * k * w / 256);
    bits(m.isign, experts * k / 32);
    bits(m.osign, experts * n / 32);
    for (m.rscale.ptr(f32)[0 .. experts * n], 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 7 + 1)) / 4096;
    return m;
}

fn denseRef(m: Matrix, in: Ref, out: Ref) !void {
    var control_red = false;
    for (0..2) |row| {
        var x: [8192]f64 = undefined;
        var want: [128]f64 = undefined;
        for (x[0..m.k], in.ptr(u16)[row * m.k ..][0..m.k]) |*v, bits_| v.* = ref.bf(bits_);
        ref.project(m, x[0..m.k], 0, &want, false);
        for (want, out.ptr(u16)[row * 128 ..][0..128]) |v, got| try std.testing.expect(ref.close(ref.bf(got), v, true));
        ref.project(m, x[0..m.k], 0, &want, true);
        for (want, out.ptr(u16)[row * 128 ..][0..128]) |v, got| control_red = control_red or !ref.close(ref.bf(got), v, true);
    }
    try std.testing.expect(control_red);
}

fn routedRef(mats: [2]Matrix, in: Ref, ids: Ref, scores: Ref, act: Ref, tmp: Ref, out: Ref) !void {
    var unclipped = false;
    var unweighted = false;
    var missing_slot = false;
    for (0..4) |pair| {
        const expert = ids.ptr(u32)[pair];
        var x: [512]f64 = undefined;
        var y: [512]f64 = undefined;
        for (&x, in.ptr(u16)[512 * (pair / 2) ..][0..512]) |*v, bits_| v.* = ref.bf(bits_);
        ref.project(mats[0], &x, expert, &y, false);
        for (0..256) |i| {
            const got = act.ptr(f32)[pair * 256 + i];
            try std.testing.expect(ref.close(got, ref.activation(y[i], y[256 + i], 1), false));
            unclipped = unclipped or !ref.close(got, ref.activation(y[i], y[256 + i], 1e9), false);
            x[i] = got;
        }
        ref.project(mats[1], x[0..256], expert, &y, false);
        for (y, tmp.ptr(u16)[512 * pair ..][0..512]) |v, bits_| {
            const got = ref.bf(bits_);
            try std.testing.expect(ref.close(got, v * scores.ptr(f32)[pair], true));
            unweighted = unweighted or !ref.close(got, v, true);
        }
    }
    for (0..2) |row| for (0..512) |i| {
        const a = ref.bf(tmp.ptr(u16)[1024 * row + i]);
        const b = ref.bf(tmp.ptr(u16)[1024 * row + 512 + i]);
        const got = out.ptr(f32)[512 * row + i];
        try std.testing.expectEqual(@as(f32, @floatCast(a + b)), got);
        missing_slot = missing_slot or got != a;
    };
    try std.testing.expect(unclipped and unweighted and missing_slot);
}

test "oQh v2 dense widths, short stripe, 4096 rotation and weighted routed experts" {
    const d = try mtl.Device.init();
    defer d.deinit();
    const q = try d.queue();
    defer q.deinit();
    var p = try oqh.Pipelines.load(d);
    defer p.deinit();
    const buf = try d.buffer(1200000, 0);
    defer buf.deinit();
    const in: Ref = .{ .buf = buf, .off = 900000 };
    const out: Ref = .{ .buf = buf, .off = 810000 };
    for (in.ptr(u16)[0..16384], 0..) |*v, i| {
        const x: f32 = (@as(f32, @floatFromInt(i % 17)) - 8) / 16;
        v.* = @truncate(@as(u32, @bitCast(x)) >> 16);
    }
    for ([_]u32{ 16, 20, 24, 48 }) |width| {
        const mat = matrix(buf, 64, 128, 768, width, 1, true);
        const cmd = q.commandBuffer();
        const e = cmd.compute(.concurrent);
        try std.testing.expectError(error.BadOqhShape, oqh.aux(p, e, in, in, in, out, 1, 0, 31, 128));
        try std.testing.expectError(error.BadOqhShape, oqh.aux(p, e, in, in, in, out, 0, 1, 32, 128));
        try std.testing.expectError(error.BadOqhShape, oqh.aux(p, e, in, in, in, out, 1, 1, 0, 128));
        try std.testing.expectError(error.BadOqhShape, oqh.aux(p, e, in, in, in, out, 1, 1, 32, 0));
        try oqh.dense(p, e, mat, in, out, 2, false);
        e.end();
        cmd.commit();
        try cmd.waitWithin(15000);
        try std.testing.expect(cmd.status() == .completed);
        try denseRef(mat, in, out);
    }
    {
        const mat = matrix(buf, 64, 128, 8192, 48, 1, true);
        const large = q.commandBuffer();
        const enc = large.compute(.concurrent);
        try oqh.dense(p, enc, mat, in, out, 2, false);
        enc.end();
        large.commit();
        try large.waitWithin(15000);
        try std.testing.expect(large.status() == .completed);
        try denseRef(mat, in, out);
    }
    const mats = [2]Matrix{ matrix(buf, 64, 512, 512, 20, 3, true), matrix(buf, 400000, 512, 256, 20, 3, false) };
    const ids: Ref = .{ .buf = buf, .off = 820000 };
    const scores: Ref = .{ .buf = buf, .off = 830000 };
    ids.ptr(u32)[0..4].* = .{ 2, 0, 1, 2 };
    scores.ptr(f32)[0..4].* = .{ 0.75, 0.25, 0.125, 0.875 };
    const cmd = q.commandBuffer();
    const e = cmd.compute(.concurrent);
    try oqh.routed(p, e, mats, in, ids, scores, .{ .buf = buf, .off = 840000 }, .{ .buf = buf, .off = 850000 }, out, 2, 2, 512, 256, 1);
    e.end();
    cmd.commit();
    try cmd.waitWithin(15000);
    try std.testing.expect(cmd.status() == .completed);
    try routedRef(mats, in, ids, scores, .{ .buf = buf, .off = 840000 }, .{ .buf = buf, .off = 850000 }, out);
    const single: Ref = .{ .buf = buf, .off = 870000 };
    const replay = q.commandBuffer();
    const re = replay.compute(.concurrent);
    try oqh.routed(p, re, mats, in, ids, scores, .{ .buf = buf, .off = 840000 }, .{ .buf = buf, .off = 850000 }, single, 1, 2, 512, 256, 1);
    re.end();
    replay.commit();
    try replay.waitWithin(15000);
    try std.testing.expect(replay.status() == .completed);
    try std.testing.expectEqualSlices(f32, out.ptr(f32)[0..512], single.ptr(f32)[0..512]);
}
test "grouped wo_a transposes rows and MXFP8 uses a scale per row per 32 inputs" {
    const d = try mtl.Device.init();
    defer d.deinit();
    const q = try d.queue();
    defer q.deinit();
    var p = try oqh.Pipelines.load(d);
    defer p.deinit();
    const buf = try d.buffer(4096, 0);
    defer buf.deinit();
    const x: Ref = .{ .buf = buf, .off = 0 };
    const w: Ref = .{ .buf = buf, .off = 1024 };
    const y: Ref = .{ .buf = buf, .off = 2048 };
    const codes: Ref = .{ .buf = buf, .off = 2304 };
    const scales: Ref = .{ .buf = buf, .off = 2560 };
    const z: Ref = .{ .buf = buf, .off = 3072 };
    for (0..4) |i| @memset(x.ptr(u16)[64 * i ..][0..64], @intCast(0x3f80 + 128 * i));
    @memset(w.ptr(u16)[0..128], 0x3f80);
    @memset(codes.ptr(u8)[0..64], 0x38);
    @memset(codes.ptr(u8)[64..128], 0xb8);
    scales.ptr(u8)[0..4].* = .{ 127, 128, 126, 127 };
    const cmd = q.commandBuffer();
    const e = cmd.compute(.concurrent);
    try oqh.aux(p, e, x, w, w, y, 2, 2, 64, 1);
    try oqh.aux(p, e, x, codes, scales, z, 2, 0, 64, 2);
    var bad: Matrix = .{ .words = w, .rscale = w, .isign = w, .osign = w, .k = 256, .n = 0, .rot = 256, .w = 16, .shared_isign = true };
    try std.testing.expectError(error.BadOqhShape, oqh.dense(p, e, bad, x, y, 1, false));
    bad.n = 128;
    bad.w = 17;
    try std.testing.expectError(error.BadOqhCode, oqh.dense(p, e, bad, x, y, 1, false));
    e.end();
    cmd.commit();
    try cmd.waitWithin(15000);
    try std.testing.expect(cmd.status() == .completed);
    try std.testing.expectEqualSlices(u16, &.{ 0x4280, 0x4380, 0x4300, 0x4400 }, y.ptr(u16)[0..4]);
    try std.testing.expectEqualSlices(u16, &.{ 0x42c0, 0xc240, 0x4340, 0xc2c0 }, z.ptr(u16)[0..4]);
    // Vary mantissas, signs and exponents within each scale block, including subnormals and signed zero.
    for (0..128) |i| {
        const samples = [_]u8{ 0, 1, 7, 0x80, 0x87, 0x39, 0xc3, 0x51, 0x32 };
        codes.ptr(u8)[i] = samples[i % samples.len];
        w.ptr(u16)[i] = if (i % 5 < 2) 0xbf00 else 0x3e80;
    }
    const again = q.commandBuffer();
    const enc = again.compute(.concurrent);
    try oqh.aux(p, enc, x, w, w, y, 2, 2, 64, 1);
    try oqh.aux(p, enc, x, codes, scales, z, 2, 0, 64, 2);
    enc.end();
    again.commit();
    try again.waitWithin(15000);
    try std.testing.expect(again.status() == .completed);
    var wrong_layout = false;
    var wrong_scale = false;
    for (0..2) |token| for (0..2) |row| {
        var grouped: f64 = 0;
        var token_major: f64 = 0;
        var mxfp: f64 = 0;
        var one_scale: f64 = 0;
        for (0..64) |i| {
            const j = row * 64 + i;
            const weight = ref.bf(w.ptr(u16)[j]);
            grouped += ref.bf(x.ptr(u16)[(row * 2 + token) * 64 + i]) * weight;
            token_major += ref.bf(x.ptr(u16)[(token * 2 + row) * 64 + i]) * weight;
            const code = codes.ptr(u8)[j];
            const exp = code >> 3 & 15;
            const frac: f64 = @as(f64, @floatFromInt(code & 7)) / 8;
            const mag = if (exp == 0) frac / 64 else std.math.ldexp(1 + frac, @as(i32, exp) - 7);
            const dot = ref.bf(x.ptr(u16)[token * 64 + i]) * (if (code >= 128) -mag else mag);
            mxfp += std.math.ldexp(dot, @as(i32, scales.ptr(u8)[j / 32]) - 127);
            one_scale += std.math.ldexp(dot, @as(i32, scales.ptr(u8)[row * 2]) - 127);
        }
        const a = ref.bf(y.ptr(u16)[token * 2 + row]);
        const b = ref.bf(z.ptr(u16)[token * 2 + row]);
        try std.testing.expect(ref.close(a, grouped, true) and ref.close(b, mxfp, true));
        wrong_layout = wrong_layout or !ref.close(a, token_major, true);
        wrong_scale = wrong_scale or !ref.close(b, one_scale, true);
    };
    try std.testing.expect(wrong_layout and wrong_scale);
    // Put the special byte in a nonzero SIMD lane of the last block. Row one stays finite.
    const quant = @import("core").contract.quant;
    for ([_][2]u8{ .{ 0x7f, 0x7f }, .{ 0xff, 0x7f }, .{ 0x01, 0xff }, .{ 0x7e, 0x7f } }) |pair| {
        @memset(codes.ptr(u8)[0..128], 0);
        @memset(scales.ptr(u8)[0..4], 127);
        codes.ptr(u8)[63] = pair[0];
        scales.ptr(u8)[1] = pair[1];
        @memset(x.ptr(u16)[0..64], 0x3f80);
        const cb = q.commandBuffer();
        const pass = cb.compute(.concurrent);
        try oqh.aux(p, pass, x, codes, scales, z, 1, 0, 64, 2);
        pass.end();
        cb.commit();
        try cb.waitWithin(15000);
        try std.testing.expect(cb.status() == .completed);
        const want = quant.mxfp8(pair[0], pair[1]).round(quant.bf16);
        try std.testing.expect(quant.bf16.same(want, z.ptr(u16)[0]));
        try std.testing.expectEqual(@as(u16, 0), z.ptr(u16)[1]);
    }
}
test "oQh local DSpark checkpoint and sampled main projection" {
    const sys = @import("sys");
    const dir = sys.environment.Process.get(.{}, "TF_DSV41_TEST_DRAFT_DIR") orelse return error.SkipZigTest;
    const a = std.testing.allocator;
    const path = try std.fs.path.join(a, &.{ dir, "config.json" });
    defer a.free(path);
    const bytes = try std.Io.Dir.cwd().readFileAlloc(std.testing.io, path, a, .limited(64 << 20));
    defer a.free(bytes);
    const parsed = try std.json.parseFromSlice(std.json.Value, a, bytes, .{});
    defer parsed.deinit();
    var pack = try @import("dsv41").pack.Pack.open(a, std.testing.io, dir);
    defer pack.deinit();
    const draft = @import("draft_oqh.zig");
    const report = try draft.validate(&pack, parsed.value.object);
    const cfg = try @import("dsv41").config.Config.parseMetadata(a, bytes);
    var plan = @import("weights.zig").Loader{ .a = a, .pack = &pack };
    defer plan.items.deinit(a);
    var offsets: [24]@import("weights.zig").Place = undefined;
    for (0..3) |i| {
        _ = try draft.planStage(&plan, &cfg, @intCast(i), &offsets);
    }
    try std.testing.expect(plan.size < report.bytes and plan.size > 7 * 1024 * 1024 * 1024);
    try std.testing.expect(report.mx8 == 22 and report.mx4 == 9 and report.plain == 50);
    const key = "language_model.mtp.0.main_proj";
    const winfo = try pack.need(key ++ ".weight");
    const sinfo = try pack.need(key ++ ".scales");
    const k = 15360;
    const n = 8;
    const d = try mtl.Device.init();
    defer d.deinit();
    const q = try d.queue();
    defer q.deinit();
    var pipes = try oqh.Pipelines.load(d);
    defer pipes.deinit();
    try checkDraftDown(d, &pack);
    const buf = try d.buffer(180000, 0);
    defer buf.deinit();
    const x: Ref = .{ .buf = buf, .off = 0 };
    const w: Ref = .{ .buf = buf, .off = 32768 };
    const sc: Ref = .{ .buf = buf, .off = 156672 };
    const y: Ref = .{ .buf = buf, .off = 163840 };
    const ids = [_]usize{ 0, 1, 31, 32, 127, 511, 3072, 5119 };
    for (ids, 0..) |id, j| {
        try pack.read(std.testing.io, winfo, .{ .offset = id * k, .len = k }, w.ptr(u8)[j * k ..][0..k]);
        try pack.read(std.testing.io, sinfo, .{ .offset = id * (k / 32), .len = k / 32 }, sc.ptr(u8)[j * (k / 32) ..][0 .. k / 32]);
    }
    const quant = @import("core").contract.quant;
    for ([_]usize{ 0, 31, 32, 511, 4096, 15359, k }) |col| {
        @memset(x.ptr(u16)[0..k], 0);
        if (col < k) x.ptr(u16)[col] = 0x3f80 else {
            for (0..k) |i| x.ptr(u16)[i] = if (i % 7 < 3) 0xbf00 else 0x3e80;
        }
        const cb = q.commandBuffer();
        const enc = cb.compute(.concurrent);
        try oqh.aux(pipes, enc, x, w, sc, y, 1, 0, k, n);
        enc.end();
        cb.commit();
        try cb.waitWithin(15000);
        try std.testing.expect(cb.status() == .completed);
        for (0..n) |row| {
            const start = row * k;
            if (col < k) {
                const at = start + col;
                const want = quant.mxfp8(w.ptr(u8)[at], sc.ptr(u8)[at / 32]).round(quant.bf16);
                try std.testing.expect(quant.bf16.same(want, y.ptr(u16)[row]));
            } else {
                var acc: f64 = 0;
                for (0..k) |i| {
                    const at = start + i;
                    acc += ref.bf(x.ptr(u16)[i]) * quant.mxfp8(w.ptr(u8)[at], sc.ptr(u8)[at / 32]).toF64();
                }
                try std.testing.expect(ref.close(ref.bf(y.ptr(u16)[row]), acc, true));
            }
        }
    }
}
test "oQh stacked draft experts expose exact disjoint spans" {
    const d = @import("draft_oqh.zig");
    const p = try d.expertRange(128 * 64, 127);
    try std.testing.expect(p.offset == 127 * 64 and p.len == 64);
    try std.testing.expectError(error.BadDraftShape, d.expertRange(128 * 64, 128));
    try std.testing.expectError(error.BadDraftShape, d.expertRange(127, 0));
    try std.testing.expectError(error.BadDraftShape, d.expertRange(0, 0));
}
fn checkDraftDown(d: mtl.Device, pack: *const @import("dsv41").pack.Pack) !void {
    const ex = @import("experts.zig");
    const draft = @import("draft_oqh.zig");
    const quant = @import("core").contract.quant;
    const q = try d.queue();
    defer q.deinit();
    var pipes = try ex.Pipelines.load(std.testing.allocator, d);
    defer pipes.deinit();
    const buf = try d.buffer(98304, 0);
    defer buf.deinit();
    const code = buf.slice(u8, 36864);
    const scale = buf.slice(u8, 40960)[36864..39168];

    const ptrs: [*]ex.ExpertPtrs = @ptrCast(@alignCast(buf.contents() + 40960));
    const route: ex.Route = .{ .ids = .{ .buf = buf, .off = 49152 }, .weights = .{ .buf = buf, .off = 49408 }, .slots = .{ .buf = buf, .off = 49664 }, .nslots = .{ .buf = buf, .off = 49920 }, .pairs = .{ .buf = buf, .off = 50176 }, .where = .{ .buf = buf, .off = 50432 } };
    const input: Ref = .{ .buf = buf, .off = 53248 };
    const output: Ref = .{ .buf = buf, .off = 61440 };
    const c: ex.Call = .{ .rows = 1, .k = 32, .n = 2304, .experts = 128, .topk = 1 };
    try ex.check(c);
    for (0..3) |stage| for ([_]u32{ 0, 63, 127 }) |id| {
        const start: u32 = if (id == 0) 0 else 5120 - 32;
        try draft.expertRows(pack, std.testing.io, @intCast(stage), 2, id, start, code, scale);
        const idptr: *u32 = @ptrCast(@alignCast(buf.contents() + route.ids.off));
        idptr.* = id;
        ptrs[id] = .{ .w1p = 0, .w1s = 0, .w3p = 0, .w3s = 0, .w2p = buf.gpuAddress(), .w2s = buf.gpuAddress() + 36864 };
        for ([_]usize{ 0, 1, 31, 32, 2303, 2304 }) |col| {
            @memset(input.ptr(u16)[0..2304], 0);
            if (col < 2304) input.ptr(u16)[col] = 0x3f80 else {
                for (0..2304) |i| input.ptr(u16)[i] = if (i % 3 == 0) 0xbf00 else 0x3e80;
            }
            const cb = q.commandBuffer();
            const e = cb.compute(.concurrent);
            ex.use(e, &.{buf});
            ex.plan(&pipes, e, route, c);
            e.barrier();
            ex.down(&pipes, e, .{ .buf = buf, .off = input.off }, .{ .buf = buf, .off = 40960 }, route, .{ .buf = buf, .off = output.off }, c);
            e.end();
            cb.commit();
            try cb.waitWithin(15000);
            try std.testing.expect(cb.status() == .completed);
            for (0..32) |row| {
                var total: f64 = 0;
                for (0..2304) |j| {
                    if (col < 2304 and j != col) continue;
                    const at = row * 2304 + j;
                    const nibble = (code[at / 2] >> @intCast(4 * (at % 2))) & 15;
                    total += ref.bf(input.ptr(u16)[j]) * quant.mxfp4(nibble, scale[at / 32]).toF64();
                }
                try std.testing.expect(ref.close(ref.bf(output.ptr(u16)[row]), total, true));
            }
        }
    };
}
