//! EXL3 prefill dense, grouped, and gate/up GPU tests against core.exl3_format CPU reference, plus --alone == --serial.

const std = @import("std");
const core = @import("core");
const DeviceBuffer = @import("../memory.zig").DeviceBuffer;
const rig = @import("rig.zig");
const pre = @import("../launches/exl3_prefill.zig");
const fmt = core.exl3_format;

const Rig = rig.Rig;
const gpa = rig.gpa;
const at = rig.at;
pub const had: f32 = 0.08838834764831845;

pub fn fwht128(v: *[128]f32) void {
    var d: usize = 1;
    while (d < 128) : (d *= 2) {
        var base: usize = 0;
        while (base < 128) : (base += 2 * d) for (0..d) |j| {
            const a = v[base + j];
            const b = v[base + j + d];
            v[base + j] = a + b;
            v[base + j + d] = a - b;
        };
    }
}

pub fn bf16Round(v: f32) f32 {
    const u: u32 = @bitCast(v);
    const b: u32 = if (v != v) 0x7fc0 else (u + (((u >> 16) & 1) + 0x7fff)) >> 16;
    return @bitCast(b << 16);
}

pub fn swigluCpu(g: f32, u: f32, limit: f32, mode: c_int) f32 {
    var gg = if (mode == 0) bf16Round(g) else g;
    var uu = if (mode == 0) bf16Round(u) else u;
    if (limit > 0) {
        gg = @min(gg, limit);
        uu = @min(@max(uu, -limit), limit);
    }
    const silu = gg / (1.0 + @exp(-gg));
    if (mode == 0) return bf16Round(bf16Round(silu) * uu);
    const prod = silu * uu;
    return if (mode == 2) bf16Round(prod) else prod;
}

pub fn randomHalves(rng: *rig.Rng, n: usize) ![]u16 {
    const out = try gpa.alloc(u16, n);
    for (out) |*v| v.* = rig.f16Bits(rng.unit() * 0.5);
    return out;
}

pub fn randomBf16(rng: *rig.Rng, n: usize) ![]u16 {
    const out = try gpa.alloc(u16, n);
    for (out) |*v| v.* = rig.bf16Bits(rng.unit() * 0.5);
    return out;
}

pub fn randomTrellis(rng: *rig.Rng, w: fmt.Width, k: usize, n: usize) ![]i16 {
    const tr = try gpa.alloc(i16, (k / 16) * (n / 16) * w.tileWords());
    for (tr) |*v| v.* = @bitCast(@as(u16, @truncate(rng.next())));
    return tr;
}

pub fn toStrips(w: fmt.Width, stored: []const i16, k: usize, n: usize) ![]i16 {
    const words = w.tileWords();
    const out = try gpa.alloc(i16, stored.len);
    for (0..n / 128) |nb| for (0..k / 16) |kt| for (0..8) |t| {
        const from = (kt * (n / 16) + nb * 8 + t) * words;
        const to = ((nb * (k / 16) + kt) * 8 + t) * words;
        @memcpy(out[to..][0..words], stored[from..][0..words]);
    };
    return out;
}

pub fn stridesOf(w: fmt.Width, k: usize, n: usize, strips: bool) [2]i64 {
    const tw: i64 = @intCast(w.tileWords() / 2);
    return if (strips) .{ 8 * tw, @as(i64, @intCast(k / 16)) * 8 * tw } else .{ @as(i64, @intCast(n / 16)) * tw, 8 * tw };
}

pub fn rotInCpuBf16(x: []const u16, suh: []const u16, rows: usize, k: usize) ![]u16 {
    const out = try gpa.alloc(u16, rows * k);
    for (0..rows) |r| for (0..k / 128) |b| {
        var v: [128]f32 = undefined;
        for (&v, 0..) |*e, q| {
            const xv: f32 = @floatCast(rig.bf16Value(x[r * k + b * 128 + q]));
            const sv: f32 = @floatCast(rig.f16Value(suh[b * 128 + q]));
            e.* = xv * sv;
        }
        fwht128(&v);
        for (v, 0..) |e, q| out[r * k + b * 128 + q] = @bitCast(@as(f16, @floatCast(e * had)));
    };
    return out;
}

pub fn denseCpu(xh: []const u16, wq: []const f16, svh: []const u16, rows: usize, k: usize, n: usize) ![]f32 {
    const out = try gpa.alloc(f32, rows * n);
    for (0..rows) |r| {
        for (0..n) |c| {
            var sum: f64 = 0;
            for (0..k) |q| {
                const xv: f64 = @floatCast(@as(f16, @bitCast(xh[r * k + q])));
                sum += xv * @as(f64, wq[q * n + c]);
            }
            out[r * n + c] = @floatCast(sum);
        }
        for (0..n / 128) |b| {
            var v: [128]f32 = undefined;
            @memcpy(&v, out[r * n + b * 128 ..][0..128]);
            fwht128(&v);
            for (v, 0..) |e, q| {
                const sc: f32 = @floatCast(rig.f16Value(svh[b * 128 + q]));
                out[r * n + b * 128 + q] = e * had * sc;
            }
        }
    }
    return out;
}

pub fn maxAbsDiff(a: []const f32, b: []const f32) f32 {
    var best: f32 = 0;
    for (a, b) |x, y| best = @max(best, @abs(x - y));
    return best;
}

test "exl3 dense decodes all 6 widths identically to exl3_format on xh = I, both layouts" {
    const t = try Rig.open(1 << 20);
    defer t.close();
    var rng: rig.Rng = .{ .state = 0xE3A1 };
    const k: usize = 128;
    const n: usize = 256;
    const xh = try gpa.alloc(u16, k * k);
    defer gpa.free(xh);
    @memset(xh, 0);
    for (0..k) |r| xh[r * k + r] = 0x3c00;
    const ones = try gpa.alloc(u16, n);
    defer gpa.free(ones);
    @memset(ones, 0x3c00);
    var dx = try t.upload(xh);
    defer dx.free();
    var dsvh = try t.upload(ones);
    defer dsvh.free();
    var dy = try t.alloc(k * n * 4);
    defer dy.free();
    const wq = try gpa.alloc(f16, k * n);
    defer gpa.free(wq);

    for (pre.widths) |halves| for ([_]bool{ false, true }) |as_strips| {
        const w = fmt.Width{ .halves = @intCast(halves) };
        const stored = try randomTrellis(&rng, w, k, n);
        defer gpa.free(stored);
        fmt.unpack(w, .mul1, stored, k / 16, n / 16, wq);
        const words = if (as_strips) try toStrips(w, stored, k, n) else try gpa.dupe(i16, stored);
        defer gpa.free(words);
        var dt = try t.upload(words);
        defer dt.free();
        const st = stridesOf(w, k, n, as_strips);
        try pre.dense(&t.on, halves, .{
            .mat = .{ .xh = at(dx), .t = at(dt), .stride_k = st[0], .stride_nb = st[1], .svh = at(dsvh), .y = at(dy), .y_kind = 0, .n = n },
            .m = k,
            .k = k,
            .m0 = 0,
            .m_count = k,
            .nb0 = 0,
        }, n / 128, t.stream.handle);
        try t.stream.synchronize();
        const got = try rig.download(f32, dy);
        defer gpa.free(got);
        for (0..k) |r| for (0..n / 128) |b| {
            var v: [128]f32 = undefined;
            for (&v, 0..) |*e, q| e.* = wq[r * n + b * 128 + q];
            fwht128(&v);
            for (v, 0..) |e, q| try std.testing.expectApproxEqAbs(e * had, got[r * n + b * 128 + q], 1e-6);
        };
    };
}

test "exl3 rotInGroup + denseGroup matches CPU reference and --alone == --serial bit-for-bit" {
    const t = try Rig.open(1 << 20);
    defer t.close();
    var rng: rig.Rng = .{ .state = 0xE3A2 };
    const rows: usize = 137;
    const k: usize = 256;
    const ns = [_]usize{ 256, 128, 128, 256 };
    const halves: u32 = 12;
    const w = fmt.Width{ .halves = halves };

    const x = try randomBf16(&rng, rows * k);
    defer gpa.free(x);
    var dx = try t.upload(x);
    defer dx.free();

    var suh_bufs: [4][]u16 = undefined;
    var svh_bufs: [4][]u16 = undefined;
    var wq_bufs: [4][]f16 = undefined;
    var dsuh: [4]DeviceBuffer = undefined;
    var dxh: [4]DeviceBuffer = undefined;
    var dt: [4]DeviceBuffer = undefined;
    var dsvh: [4]DeviceBuffer = undefined;
    var dy: [4]DeviceBuffer = undefined;
    var dy_alone: [4]DeviceBuffer = undefined;
    defer for (0..4) |i| {
        gpa.free(suh_bufs[i]);
        gpa.free(svh_bufs[i]);
        gpa.free(wq_bufs[i]);
        dsuh[i].free();
        dxh[i].free();
        dt[i].free();
        dsvh[i].free();
        dy[i].free();
        dy_alone[i].free();
    };

    var rot_args: pre.RotGroupArgs = .{
        .x = at(dx),
        .x_kind = 2,
        .suh = .{ 0, 0, 0, 0 },
        .xh = .{ 0, 0, 0, 0 },
        .count = 4,
        .m = rows,
        .k = k,
        .m0 = 0,
    };
    var grp_args: pre.DenseGroupArgs = .{
        .mats = undefined,
        .count = 4,
        .m = rows,
        .k = k,
        .m0 = 0,
        .m_count = rows,
        .nb0 = 0,
    };
    var nb_total: usize = 0;
    for (ns, 0..) |n, i| {
        suh_bufs[i] = try randomHalves(&rng, k);
        svh_bufs[i] = try randomHalves(&rng, n);
        const tr = try randomTrellis(&rng, w, k, n);
        defer gpa.free(tr);
        wq_bufs[i] = try gpa.alloc(f16, k * n);
        fmt.unpack(w, .mul1, tr, k / 16, n / 16, wq_bufs[i]);
        dsuh[i] = try t.upload(suh_bufs[i]);
        dxh[i] = try t.alloc(rows * k * 2);
        dt[i] = try t.upload(tr);
        dsvh[i] = try t.upload(svh_bufs[i]);
        dy[i] = try t.alloc(rows * n * 4);
        dy_alone[i] = try t.alloc(n * 4);
        const st = stridesOf(w, k, n, false);
        rot_args.suh[i] = at(dsuh[i]);
        rot_args.xh[i] = at(dxh[i]);
        grp_args.mats[i] = .{
            .xh = at(dxh[i]),
            .t = at(dt[i]),
            .stride_k = st[0],
            .stride_nb = st[1],
            .svh = at(dsvh[i]),
            .y = at(dy[i]),
            .y_kind = 0,
            .n = @intCast(n),
        };
        nb_total += n / 128;
    }

    try pre.rotInGroup(&t.on, rot_args, rows, t.stream.handle);
    try pre.denseGroup(&t.on, halves, grp_args, nb_total, t.stream.handle);
    try t.stream.synchronize();

    const probe_row: usize = 131;
    var alone_grp = grp_args;
    alone_grp.m = 1;
    alone_grp.m0 = 0;
    alone_grp.m_count = 1;
    for (0..4) |i| {
        alone_grp.mats[i].xh = at(dxh[i]) + probe_row * k * 2;
        alone_grp.mats[i].y = at(dy_alone[i]);
    }
    try pre.denseGroup(&t.on, halves, alone_grp, nb_total, t.stream.handle);
    try t.stream.synchronize();

    for (ns, 0..) |n, i| {
        const xh_cpu = try rotInCpuBf16(x, suh_bufs[i], rows, k);
        defer gpa.free(xh_cpu);
        const want = try denseCpu(xh_cpu, wq_bufs[i], svh_bufs[i], rows, k, n);
        defer gpa.free(want);
        const got = try rig.download(f32, dy[i]);
        defer gpa.free(got);
        try std.testing.expect(maxAbsDiff(want, got) < 1e-4);

        const alone = try rig.download(f32, dy_alone[i]);
        defer gpa.free(alone);
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(got[probe_row * n ..][0..n]), std.mem.sliceAsBytes(alone));
    }
}

test "exl3 denseGateUp matches CPU reference across act_modes and --alone == --serial" {
    const t = try Rig.open(1 << 20);
    defer t.close();
    var rng: rig.Rng = .{ .state = 0xE3A3 };
    const rows: usize = 73;
    const k: usize = 256;
    const n: usize = 256;
    const halves: u32 = 12;
    const w = fmt.Width{ .halves = halves };

    const xg = try randomHalves(&rng, rows * k);
    defer gpa.free(xg);
    const xu = try randomHalves(&rng, rows * k);
    defer gpa.free(xu);
    const svh_g = try randomHalves(&rng, n);
    defer gpa.free(svh_g);
    const svh_u = try randomHalves(&rng, n);
    defer gpa.free(svh_u);
    const suh_d = try randomHalves(&rng, n);
    defer gpa.free(suh_d);
    const tg = try randomTrellis(&rng, w, k, n);
    defer gpa.free(tg);
    const tu = try randomTrellis(&rng, w, k, n);
    defer gpa.free(tu);
    const wg = try gpa.alloc(f16, k * n);
    defer gpa.free(wg);
    const wu = try gpa.alloc(f16, k * n);
    defer gpa.free(wu);
    fmt.unpack(w, .mul1, tg, k / 16, n / 16, wg);
    fmt.unpack(w, .mul1, tu, k / 16, n / 16, wu);

    var dxg = try t.upload(xg);
    defer dxg.free();
    var dxu = try t.upload(xu);
    defer dxu.free();
    var dtg = try t.upload(tg);
    defer dtg.free();
    var dtu = try t.upload(tu);
    defer dtu.free();
    var dsvg = try t.upload(svh_g);
    defer dsvg.free();
    var dsvu = try t.upload(svh_u);
    defer dsvu.free();
    var dsud = try t.upload(suh_d);
    defer dsud.free();
    var dxd = try t.alloc(rows * n * 2);
    defer dxd.free();
    var dxd_alone = try t.alloc(n * 2);
    defer dxd_alone.free();

    const g_cpu = try denseCpu(xg, wg, svh_g, rows, k, n);
    defer gpa.free(g_cpu);
    const u_cpu = try denseCpu(xu, wu, svh_u, rows, k, n);
    defer gpa.free(u_cpu);
    const st = stridesOf(w, k, n, false);

    for ([_]c_int{ 0, 1, 2 }) |mode| {
        const args: pre.DenseGateUpArgs = .{
            .xg = at(dxg),
            .xu = at(dxu),
            .tg = at(dtg),
            .tu = at(dtu),
            .stride_k = st[0],
            .stride_nb = st[1],
            .svh_g = at(dsvg),
            .svh_u = at(dsvu),
            .suh_d = at(dsud),
            .xd = at(dxd),
            .m = rows,
            .k = k,
            .n = n,
            .limit = 0,
            .act_mode = mode,
            .m0 = 0,
            .m_count = rows,
            .nb0 = 0,
        };
        try pre.denseGateUp(&t.on, halves, args, n / 128, t.stream.handle);
        const probe: usize = 67;
        var alone = args;
        alone.xg = at(dxg) + probe * k * 2;
        alone.xu = at(dxu) + probe * k * 2;
        alone.xd = at(dxd_alone);
        alone.m = 1;
        alone.m_count = 1;
        try pre.denseGateUp(&t.on, halves, alone, n / 128, t.stream.handle);
        try t.stream.synchronize();

        const got = try rig.download(u16, dxd);
        defer gpa.free(got);
        const got_alone = try rig.download(u16, dxd_alone);
        defer gpa.free(got_alone);
        try std.testing.expectEqualSlices(u16, got[probe * n ..][0..n], got_alone);

        for (0..rows) |r| for (0..n / 128) |b| {
            var v: [128]f32 = undefined;
            for (&v, 0..) |*e, q| {
                const idx = r * n + b * 128 + q;
                const sc: f32 = @floatCast(rig.f16Value(suh_d[b * 128 + q]));
                e.* = swigluCpu(g_cpu[idx], u_cpu[idx], 0, mode) * sc;
            }
            fwht128(&v);
            for (v, 0..) |e, q| {
                const want: f32 = @floatCast(@as(f16, @floatCast(e * had)));
                const have: f32 = @floatCast(rig.f16Value(got[r * n + b * 128 + q]));
                try std.testing.expectApproxEqAbs(want, have, 1e-2);
            }
        };
    }
}
