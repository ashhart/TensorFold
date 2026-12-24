//! Metal TFQ5 MoE grouped by expert against the per-pair kernels on this GPU: every act and ey byte equal.
const std = @import("std");
const mtl = @import("metal");
const tf5 = @import("tfq3_format").tfq5;
const m5 = @import("exlr8_metal").tfq5;

fn upload(device: mtl.Device, raw: []const u8) !mtl.Buffer {
    const b = try device.buffer(@max(raw.len, 16), mtl.ResourceOptions.shared);
    if (raw.len > 0) @memcpy(b.contents()[0..raw.len], raw);
    return b;
}

fn filled(device: mtl.Device, len: usize, byte: u8) !mtl.Buffer {
    const b = try device.buffer(@max(len, 16), mtl.ResourceOptions.shared);
    @memset(b.contents()[0..b.length()], byte);
    return b;
}

fn submit(cb: mtl.CommandBuffer) !void {
    cb.commit();
    cb.wait();
    if (cb.failure()) |msg| {
        std.debug.print("GPU failure: {s}\n", .{msg});
        return error.GpuFailure;
    }
}

const Layer = struct { bufs: [4]mtl.Buffer, layer: m5.MoeLayer };

fn layer(a: std.mem.Allocator, device: mtl.Device, rng: std.Random, lut: mtl.Buffer, experts: u32, k: u32) !Layer {
    var words: std.ArrayList(u32) = .empty;
    defer words.deinit(a);
    var scales: std.ArrayList(u16) = .empty;
    defer scales.deinit(a);
    var su_sv: std.ArrayList(u16) = .empty;
    defer su_sv.deinit(a);
    const metas = try a.alloc(tf5.ExpertMeta, experts);
    defer a.free(metas);
    for (metas, 0..) |*m, e| {
        var off: [3]u64 = undefined;
        var sc: [3]u32 = undefined;
        var su: [6]u32 = undefined;
        var rate: [3]u32 = undefined;
        for (0..3) |which| {
            rate[which] = 3 + @as(u32, @intCast((e * 3 + which * 5) % 8));
            off[which] = words.items.len;
            for (0..@as(usize, @intCast(try tf5.tensorU32Words(k, k, rate[which])))) |_| try words.append(a, rng.int(u32));
            sc[which] = @intCast(scales.items.len);
            for (0..@as(usize, @intCast(tf5.matScales(k, k)))) |_| try scales.append(a, @bitCast(@as(f16, @floatCast(0.02 + rng.float(f32) * 0.1))));
            for (0..2) |h| {
                su[2 * which + h] = @intCast(su_sv.items.len);
                for (0..k) |_| try su_sv.append(a, @bitCast(@as(f16, @floatCast(0.6 + rng.float(f32) * 0.8))));
            }
        }
        if (e % 4 == 3) su[2] = su[0];
        m.* = .{
            .gate_word_off = off[0],
            .up_word_off = off[1],
            .down_word_off = off[2],
            .gate_sc_off = sc[0],
            .up_sc_off = sc[1],
            .down_sc_off = sc[2],
            .gate_su_off = su[0],
            .gate_sv_off = su[1],
            .up_su_off = su[2],
            .up_sv_off = su[3],
            .down_su_off = su[4],
            .down_sv_off = su[5],
            .gate_rate_x2 = rate[0],
            .up_rate_x2 = rate[1],
            .down_rate_x2 = rate[2],
            .flags = switch (e % 4) {
                1 => 0x3A,
                2 => 0x15,
                else => 0x3F,
            },
        };
    }
    const bufs = [4]mtl.Buffer{
        try upload(device, std.mem.sliceAsBytes(words.items)),
        try upload(device, std.mem.sliceAsBytes(scales.items)),
        try upload(device, std.mem.sliceAsBytes(su_sv.items)),
        try upload(device, std.mem.sliceAsBytes(metas)),
    };
    return .{ .bufs = bufs, .layer = .{ .words = .{ .buf = bufs[0] }, .scales = .{ .buf = bufs[1] }, .su_sv = .{ .buf = bufs[2] }, .metas = .{ .buf = bufs[3] }, .lut_fp16 = .{ .buf = lut }, .dims = k, .inter = k, .num_experts = experts } };
}

const Picks = enum { random, shared, distinct, invalid };

pub fn checkGroupedParity(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, lut: mtl.Buffer) !void {
    var mp = try m5.MoePipelines.load(device);
    defer mp.deinit();
    const g = if (mp.group) |*x| x else return error.Tfq5GroupedMissing;
    var prng = std.Random.DefaultPrng.init(0x47524F55);
    const rng = prng.random();
    const k: u32 = 256;
    const experts: u32 = 24;
    const l = try layer(a, device, rng, lut, experts, k);
    defer for (l.bufs) |b| b.deinit();
    var cases: usize = 0;
    for ([_]u32{ 1, 2, 8, 16, 32, 64 }) |rows| for ([_]u32{ 6, 8 }) |top_k| for (std.enums.values(Picks)) |kind| for ([_]u32{ 0, 7 }) |flags| {
        const picks = try a.alloc(i32, rows * top_k);
        defer a.free(picks);
        for (picks, 0..) |*p, q| p.* = switch (kind) {
            .random => @intCast(rng.uintLessThan(u32, experts)),
            .shared => 5,
            .distinct => @intCast(q % experts),
            .invalid => if (q % 5 == 1) -1 else if (q % 7 == 2) @intCast(experts + q) else @intCast(rng.uintLessThan(u32, experts)),
        };
        const elem: usize = if (flags == 0) 2 else 4;
        const x = try a.alloc(u8, rows * k * elem);
        defer a.free(x);
        for (0..rows * k) |i| {
            const v = (rng.float(f32) * 2 - 1) * 0.8;
            if (elem == 4) std.mem.writeInt(u32, x[i * 4 ..][0..4], @bitCast(v), .little) else std.mem.writeInt(u16, x[i * 2 ..][0..2], @truncate(@as(u32, @bitCast(v)) >> 16), .little);
        }
        const bx = try upload(device, x);
        defer bx.deinit();
        const bp = try upload(device, std.mem.sliceAsBytes(picks));
        defer bp.deinit();
        var outs: [2][2]mtl.Buffer = undefined;
        for (&outs) |*o| o.* = .{ try filled(device, rows * top_k * k * elem, 0x5A), try filled(device, rows * top_k * k * elem, 0xA5) };
        defer for (outs) |o| for (o) |b| b.deinit();
        const mode: tf5.MoeActMode = switch (cases % 3) {
            0 => .swiglu_plain,
            1 => .swiglu_clamp,
            else => .swiglu_softcap,
        };
        const params: m5.MoeParams = .{ .rows = rows, .dims = k, .inter = k, .experts = experts, .top_k = top_k, .pick_stride = top_k, .out_slot_stride = top_k, .act_mode = @backingInt(mode), .param0 = if (mode == .swiglu_plain) 0 else 4, .param1 = 25, .x_stride = k, .flags = flags };
        for (outs, 0..) |o, i| {
            const cb = queue.commandBuffer();
            const e = cb.compute(.serial);
            if (i == 0) m5.encodeMoePairs(&mp, e, l.layer, .{ .buf = bx }, .{ .buf = bp }, .{ .buf = o[0] }, .{ .buf = o[1] }, params) else g.encode(e, l.layer, m5.Ref{ .buf = bx }, m5.Ref{ .buf = bp }, m5.Ref{ .buf = o[0] }, m5.Ref{ .buf = o[1] }, params);
            e.end();
            try submit(cb);
        }
        for (0..2) |j| {
            const n = outs[0][j].length();
            if (!std.mem.eql(u8, outs[0][j].contents()[0..n], outs[1][j].contents()[0..n])) {
                std.debug.print("FAIL grouped TFQ5 MoE rows={d} top_k={d} {s} flags={d}: {s} bytes moved\n", .{ rows, top_k, @tagName(kind), flags, if (j == 0) "act" else "ey" });
                return error.Tfq5GroupedParityFailed;
            }
        }
        cases += 1;
    };
    std.debug.print("PASS Metal TFQ5 MoE grouped by expert: {d} cases byte-equal to the per-pair kernels\n", .{cases});
}
