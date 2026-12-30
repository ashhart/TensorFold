//! Live Metal checks for per-expert UTQ dispatch and partially filled wide groups.

const std = @import("std");
const mtl = @import("metal");
const utq = @import("core").utq;
const um = @import("utq_metal");
const Moe = um.moe.MoeFor(mtl);
const Code = um.moe.Code;
const round = utq.oracle.bf16Round;
const alloc = std.testing.allocator;

const codes = [_]Code{
    .{ .bpw_x2 = 3, .cb = .gauss128_i8 },
    .{ .bpw_x2 = 4, .cb = .gauss128_i8 },
    .{ .bpw_x2 = 5, .cb = .gauss128_i8 },
    .{ .bpw_x2 = 6, .cb = .gauss128_i8 },
    .{ .bpw_x2 = 7, .cb = .gauss128_i8 },
    .{ .bpw_x2 = 8, .cb = .gauss512_i8 },
    .{ .bpw_x2 = 8, .cb = .gauss1024_i8 },
    .{ .bpw_x2 = 9, .cb = .gauss512_i8 },
    .{ .bpw_x2 = 9, .cb = .gauss1024_i8 },
    .{ .bpw_x2 = 10, .cb = .gauss512_i8 },
    .{ .bpw_x2 = 10, .cb = .gauss1024_i8 },
    .{ .bpw_x2 = 11, .cb = .gauss512_i8 },
    .{ .bpw_x2 = 11, .cb = .gauss1024_i8 },
    .{ .bpw_x2 = 12, .cb = .gauss512_i8 },
    .{ .bpw_x2 = 12, .cb = .gauss1024_i8 },
};
const shape: um.moe.Shape = .{ .experts = codes.len, .top_k = 3, .hidden = 256, .inter = 128 };

fn bits(x: f32) u16 {
    return @truncate(@as(u32, @bitCast(round(x))) >> 16);
}

fn swigluMidpointOk(got: u16, gv: f32, uv: f32) bool {
    const gr = round(gv);
    const ur = round(uv);
    const ev = @exp(-@abs(gr));
    const ev_bits: u32 = @bitCast(ev);
    // Metal 32-bit exp is accurate to <= 3 FP32 ULPs; accept only BF16 outcomes reachable within +/- 3 ULPs of exp.
    for ([_]i32{ -3, -2, -1, 0, 1, 2, 3 }) |delta| {
        const adj = @as(i64, ev_bits) + delta;
        if (adj < 0 or adj > std.math.maxInt(u32)) continue;
        const e: f32 = @bitCast(@as(u32, @intCast(adj)));
        const silu = round((if (gr < 0) gr * e else gr) / (1.0 + e));
        if (bits(silu * ur) == got) return true;
    }
    return false;
}

// Both input widths split into 16 whole chunks of eight-column tiles.
fn chunked(q: []const i8, x: []const f32) f32 {
    const width = x.len / 16;
    var sums: [4]f32 = @splat(0);
    for (0..16) |chunk| {
        var acc: f32 = 0;
        for (chunk * width..(chunk + 1) * width) |i| {
            const w = @as(f32, @floatFromInt(q[i])) * utq.format.inv_128_f32;
            acc = @mulAdd(f32, w, x[i], acc);
        }
        sums[chunk % 4] += acc;
    }
    return (sums[0] + sums[1]) + (sums[2] + sums[3]);
}

const Projection = struct {
    words: mtl.Buffer,
    scales: mtl.Buffer,
    meta: mtl.Buffer,
    signs: mtl.Buffer,
    first: Code,
    decoded: []i8,

    fn init(device: mtl.Device, r: std.Random, signs: mtl.Buffer, n: usize, k: usize, shift: usize) !Projection {
        const tiles = (n / 32) * (k / 8);
        var total: usize = 0;
        for (codes) |code| total += tiles * utq.format.tileWords(code.bpw_x2);
        const words = try device.buffer(total * 4, mtl.ResourceOptions.shared);
        errdefer words.deinit();
        const scales = try device.buffer(codes.len * n * 4, mtl.ResourceOptions.shared);
        errdefer scales.deinit();
        const meta = try device.buffer(codes.len * @sizeOf(um.moe.ExpertDesc), mtl.ResourceOptions.shared);
        errdefer meta.deinit();
        const decoded = try alloc.alloc(i8, codes.len * n * k);
        errdefer alloc.free(decoded);

        r.bytes(words.contents()[0 .. total * 4]);
        for (scales.slice(f32, codes.len * n)) |*s| s.* = 0.01 + r.float(f32) * 0.09;
        var offset: usize = 0;
        for (meta.slice(um.moe.ExpertDesc, codes.len), 0..) |*desc, e| {
            const code = codes[(e + shift) % codes.len];
            desc.* = um.moe.ExpertDesc.of(offset, code);
            const count = tiles * utq.format.tileWords(code.bpw_x2);
            const plane = try utq.format.decodeCodesAndWrot(
                alloc,
                words.contents()[offset * 4 ..][0 .. count * 4],
                scales.contents()[e * n * 4 ..][0 .. n * 4],
                1,
                n / 32,
                k / 8,
                code.bpw_x2,
                code.cb,
            );
            defer plane.deinit(alloc);
            @memcpy(decoded[e * n * k ..][0 .. n * k], plane.q_i8);
            offset += count;
        }
        return .{ .words = words, .scales = scales, .meta = meta, .signs = signs, .first = codes[shift], .decoded = decoded };
    }

    fn deinit(p: Projection) void {
        alloc.free(p.decoded);
        p.meta.deinit();
        p.scales.deinit();
        p.words.deinit();
    }

    fn experts(p: Projection) Moe.Experts {
        return .{
            .words = .{ .buf = p.words },
            .scales = .{ .buf = p.scales },
            .signs = .{ .buf = p.signs },
            .meta = .{ .buf = p.meta },
            .code = p.first,
        };
    }

    fn reference(p: Projection, e: usize, input: []const u16, out: []f32) !void {
        const k = input.len;
        var x: [shape.hidden]f32 = undefined;
        var rot: [shape.hidden]f32 = undefined;
        for (input, x[0..k]) |v, *f| f.* = @bitCast(@as(u32, v) << 16);
        try utq.oracle.rotateInputBf16(x[0..k], p.signs.contents()[0 .. k / 8], k, k, rot[0..k]);
        const scales = p.scales.slice(f32, codes.len * out.len);
        for (out, e * out.len..) |*y, row| {
            y.* = chunked(p.decoded[row * k ..][0..k], rot[0..k]) * scales[row];
        }
    }
};

const Output = struct {
    acts: mtl.Buffer,
    down: mtl.Buffer,

    fn init(device: mtl.Device, pairs: usize, fill: u8) !Output {
        const acts = try device.buffer(pairs * shape.inter * 2, mtl.ResourceOptions.shared);
        errdefer acts.deinit();
        const down = try device.buffer(pairs * shape.hidden * 2, mtl.ResourceOptions.shared);
        @memset(acts.contents()[0..acts.length()], fill);
        @memset(down.contents()[0..down.length()], fill);
        return .{ .acts = acts, .down = down };
    }

    fn deinit(out: Output) void {
        out.down.deinit();
        out.acts.deinit();
    }
};

test "utq metal: untied per-expert projections match the chunked oracle for one to four live rows" {
    const device = mtl.Device.init() catch |err| switch (err) {
        error.NoDevice => return error.SkipZigTest,
        else => return err,
    };
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    const lut = try device.buffer(utq.luts.blob_bytes, mtl.ResourceOptions.shared);
    defer lut.deinit();
    @memcpy(lut.contents()[0..utq.luts.blob_bytes], utq.luts.canonical_blob);
    var prng = std.Random.DefaultPrng.init(0x5a02);
    const r = prng.random();
    const gu_signs = try device.buffer(shape.hidden / 8, mtl.ResourceOptions.shared);
    defer gu_signs.deinit();
    r.bytes(gu_signs.contents()[0 .. shape.hidden / 8]);
    const down_signs = try device.buffer(shape.inter / 8, mtl.ResourceOptions.shared);
    defer down_signs.deinit();
    r.bytes(down_signs.contents()[0 .. shape.inter / 8]);

    // Adjacent gate and up codes include equal rates with distinct lookup tables.
    const gate = try Projection.init(device, r, gu_signs, shape.inter, shape.hidden, 0);
    defer gate.deinit();
    const up = try Projection.init(device, r, gu_signs, shape.inter, shape.hidden, 1);
    defer up.deinit();
    const down = try Projection.init(device, r, down_signs, shape.hidden, shape.inter, 2);
    defer down.deinit();
    const layer: Moe.Layer = .{ .gate = gate.experts(), .up = up.experts(), .down = down.experts() };
    var pipes = try Moe.load(alloc, device);
    defer pipes.deinit();
    try pipes.prepare(device, layer);

    for (1..5) |live| {
        const pairs = live * shape.experts;
        const rows = pairs / shape.top_k;
        const x = try device.buffer(rows * shape.hidden * 2, mtl.ResourceOptions.shared);
        defer x.deinit();
        const inputs = x.slice(u16, rows * shape.hidden);
        for (inputs) |*v| v.* = bits(r.floatNorm(f32) * 1.7);
        const picks = try device.buffer(pairs * 4, mtl.ResourceOptions.shared);
        defer picks.deinit();
        // Each pass through the expert list adds one assignment per expert from a different input row.
        for (picks.slice(u32, pairs), 0..) |*pick, i| pick.* = @intCast(i % shape.experts);
        const scratch = try device.buffer((try um.moe.Scratch.init(shape, rows)).total, mtl.ResourceOptions.shared);
        defer scratch.deinit();
        const narrow = try Output.init(device, pairs, 0xa5);
        defer narrow.deinit();
        const wide = try Output.init(device, pairs, 0x5a);
        defer wide.deinit();
        for ([_]Output{ narrow, wide }, [_]usize{ rows, 0 }) |out, limit| {
            pipes.narrow_max = limit;
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = queue.commandBuffer();
            const enc = cb.compute(.serial);
            try pipes.encode(enc, layer, shape, .{
                .x = .{ .buf = x },
                .picks = .{ .buf = picks },
                .acts = .{ .buf = out.acts },
                .out = .{ .buf = out.down },
                .lut = .{ .buf = lut },
                .scratch = .{ .buf = scratch },
            }, rows);
            enc.end();
            cb.commit();
            cb.wait();
            if (cb.failure()) |_| return error.MetalCommandFailed;
        }
        const acts = wide.acts.slice(u16, pairs * shape.inter);
        const outputs = wide.down.slice(u16, pairs * shape.hidden);
        try std.testing.expectEqualSlices(u16, narrow.acts.slice(u16, acts.len), acts);
        try std.testing.expectEqualSlices(u16, narrow.down.slice(u16, outputs.len), outputs);

        var exp_ties: usize = 0;
        for (0..pairs) |i| {
            const e = i % shape.experts;
            const row = inputs[i / shape.top_k * shape.hidden ..][0..shape.hidden];
            var g: [shape.inter]f32 = undefined;
            var u: [shape.inter]f32 = undefined;
            try gate.reference(e, row, &g);
            try up.reference(e, row, &u);
            var expected_acts: [shape.inter]u16 = undefined;
            for (&expected_acts, g, u) |*a, gv, uv| {
                const gr = round(gv);
                const exp = @exp(-@abs(gr));
                const silu = round((if (gr < 0) gr * exp else gr) / (1.0 + exp));
                a.* = bits(silu * round(uv));
            }
            const acts_row = acts[i * shape.inter ..][0..shape.inter];
            for (acts_row, expected_acts, g, u) |ga, wa, gv, uv| {
                if (ga != wa) {
                    try std.testing.expect(swigluMidpointOk(ga, gv, uv));
                    exp_ties += 1;
                }
            }
            var d: [shape.hidden]f32 = undefined;
            try down.reference(e, acts_row, &d);
            var expected_down: [shape.hidden]u16 = undefined;
            for (&expected_down, d) |*o, v| o.* = bits(v);
            try std.testing.expectEqualSlices(u16, &expected_down, outputs[i * shape.hidden ..][0..shape.hidden]);
        }
        try std.testing.expect(exp_ties <= 8);
    }
}
