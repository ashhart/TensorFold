//! TF_DSV41_EXL3_EXACT on this GPU: the lane's bytes against the default lane's at 1..16 rows, with controls.
const std = @import("std");
const mtl = @import("metal");
const pkg = @import("dsv41_metal");
const ex = @import("exl3_proj").exl3_projection;
const sources = @import("kernel_sources");

const testing = std.testing;
const lane = pkg.exl3_lane;
const xd = pkg.exl3_exact_dense;
const Ref = pkg.ctx.Ref;
const R: u32 = xd.tier_rows;

test {
    _ = @import("exl3_exact_sites_test.zig");
}

fn toBf(v: f32) u16 {
    const b: u32 = @bitCast(v);
    return @truncate((b + 0x7fff + ((b >> 16) & 1)) >> 16);
}

const Pass = struct {
    pool: mtl.objc.Pool,
    cb: mtl.CommandBuffer,
    e: mtl.ComputeEncoder,

    fn begin(q: mtl.Queue) Pass {
        const pool = mtl.objc.Pool.push();
        const cb = q.commandBuffer();
        return .{ .pool = pool, .cb = cb, .e = cb.compute(.concurrent) };
    }

    fn finish(p: Pass) !void {
        defer p.pool.pop();
        p.e.end();
        p.cb.commit();
        p.cb.wait();
        if (p.cb.failure()) |msg| {
            std.debug.print("command buffer failed: {s}\n", .{msg});
            return error.CommandBufferFailed;
        }
    }
};

/// A random trellis with +-1 input scales and +-1/sqrt(K) output scales, as exl3_fixture.zig draws a pack's.
const Mat = struct {
    tb: mtl.Buffer,
    su: mtl.Buffer,
    sv: mtl.Buffer,
    m: ex.Matrix,

    fn init(device: mtl.Device, k: usize, n: usize, halves: u16, seed: u64) !Mat {
        const probe: ex.Matrix = .{ .trellis = undefined, .suh = undefined, .svh = undefined, .k = k, .n = n, .width = .{ .halves = halves }, .codebook = .mcg };
        const bytes = try probe.storageBytes();
        const tb = try device.buffer(bytes, mtl.ResourceOptions.shared);
        errdefer tb.deinit();
        const su = try device.buffer(k * 2, mtl.ResourceOptions.shared);
        errdefer su.deinit();
        const sv = try device.buffer(n * 2, mtl.ResourceOptions.shared);
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        rng.bytes(tb.contents()[0..bytes]);
        const scale: f16 = @floatCast(1.0 / @sqrt(@as(f32, @floatFromInt(k))));
        for (su.slice(u16, k)) |*v| v.* = @bitCast(if (rng.boolean()) @as(f16, 1) else @as(f16, -1));
        for (sv.slice(u16, n)) |*v| v.* = @bitCast(if (rng.boolean()) scale else -scale);
        return .{ .tb = tb, .su = su, .sv = sv, .m = .{ .trellis = .{ .buffer = tb }, .suh = .{ .buffer = su }, .svh = .{ .buffer = sv }, .k = k, .n = n, .width = .{ .halves = halves }, .codebook = .mcg } };
    }

    fn deinit(m: Mat) void {
        m.sv.deinit();
        m.su.deinit();
        m.tb.deinit();
    }
};

/// Matrices alive to the end of a test: the lane finds a copy by its trellis's address, free again once freed.
const Kept = struct {
    mats: [24]Mat = undefined,
    len: usize = 0,

    fn add(k: *Kept, m: Mat) void {
        k.mats[k.len] = m;
        k.len += 1;
    }

    fn deinit(k: *Kept) void {
        for (k.mats[0..k.len]) |m| m.deinit();
    }
};

/// Input families: 0 uniform; 1 tiny; 2 mixed scales, a zero row, a row out of range, a +Inf; 3 sparse outliers.
const families = 4;

fn fill(x: []u16, k: usize, family: usize, seed: u64) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    for (x, 0..) |*v, i| {
        const row = i / k;
        const u = rng.float(f32) * 2 - 1;
        v.* = toBf(switch (family) {
            0 => u,
            1 => u * 0x1p-12,
            2 => if (row == 9) 0 else if (row == 5) u * 4000 else if (row == 11 and i % k == 77) std.math.inf(f32) else u * @as(f32, @floatFromInt(1 + row * 3)),
            else => if (rng.uintLessThan(u32, 61) == 0) u * 40 else u * 0x1p-14,
        });
    }
}

const Rig = struct {
    device: mtl.Device,
    queue: mtl.Queue,
    p: lane.Pipes,
    scratch: mtl.Buffer,

    fn init() !Rig {
        // boot's load with the switch on: TF_EXL3_ROW_SPLIT_K's default walk, everything else at its default
        return initWith(.{ .exact = true, .split_k = 16 });
    }

    fn initWith(opts: lane.LoadOptions) !Rig {
        const device = try mtl.Device.init();
        errdefer device.deinit();
        if (!device.tensorUnits()) return error.SkipZigTest;
        const queue = try pkg.boot.openQueue(device, true);
        errdefer queue.deinit();
        var p = try lane.Pipes.loadWith(device, opts);
        errdefer p.deinit();
        return .{ .device = device, .queue = queue, .p = p, .scratch = try device.buffer(64 << 20, mtl.ResourceOptions.shared) };
    }

    fn deinit(r: *Rig) void {
        r.scratch.deinit();
        r.p.deinit();
        r.queue.deinit();
        r.device.deinit();
    }

    fn sc(r: *const Rig) Ref {
        return .{ .buf = r.scratch };
    }

    /// The default lane, as decode launches it with the switch off.
    fn main(r: *const Rig, m: ex.Matrix, x: mtl.Buffer, out: mtl.Buffer, rows: u32, f32_out: bool) !void {
        const pass = Pass.begin(r.queue);
        ex.useMatrix(pass.e, m);
        try lane.proj(&r.p, pass.e, m, .{ .buf = x }, .{ .buf = out }, rows, f32_out, r.sc());
        try pass.finish();
    }

    /// This lane whatever the row count: the launch choice is left out, so every count is compared.
    fn exact(r: *const Rig, m: ex.Matrix, x: mtl.Buffer, out: mtl.Buffer, rows: u32, f32_out: bool) !u32 {
        const l = &r.p.exact.?;
        const pass = Pass.begin(r.queue);
        ex.useMatrix(pass.e, m);
        try l.wave(&r.p.proj, pass.e, &.{.{ .m = m, .in = .{ .buf = x }, .out = .{ .buf = out }, .f32_out = f32_out }}, &.{l.find(m).?}, rows, r.sc(), true);
        try pass.finish();
        return xd.flagged(r.sc(), m.k, m.n, rows);
    }

    /// The lane's kernels from edited text, for a control.
    fn plant(r: *Rig, units_from: []const u8, units_to: []const u8, walk_from: []const u8, walk_to: []const u8) !void {
        const a = testing.allocator;
        if (std.mem.count(u8, sources.dsv41.exl3_exact_units, units_from) != 1 or std.mem.count(u8, sources.dsv41.exl3_exact_walk, walk_from) != 1) return error.ControlNotPlanted;
        const ut = try std.mem.replaceOwned(u8, a, sources.dsv41.exl3_exact_units, units_from, units_to);
        defer a.free(ut);
        const wt = try std.mem.replaceOwned(u8, a, sources.dsv41.exl3_exact_walk, walk_from, walk_to);
        defer a.free(wt);
        const units = try std.mem.concat(a, u8, &.{ sources.core_exl3_nax, ut });
        defer a.free(units);
        const walk = try std.mem.concat(a, u8, &.{ sources.core_exl3_walk, wt });
        defer a.free(walk);
        const pipes = try xd.Pipes.loadSource(r.device, units, walk);
        r.p.exact.?.pipes.deinit();
        r.p.exact.?.pipes = pipes;
    }
};

const Tally = struct { sums: u64 = 0, differ: u64 = 0, flagged: u64 = 0 };

/// Rows 1..16 of one input family: fp32 sums after rotate_out at every count, bf16 at three; counts differences.
fn compare(r: *const Rig, m: ex.Matrix, family: usize, seed: u64, t: *Tally) !void {
    const x = try r.device.buffer(R * m.k * 2, mtl.ResourceOptions.shared);
    defer x.deinit();
    fill(x.slice(u16, R * m.k), m.k, family, seed);
    const want = try r.device.buffer(R * m.n * 4, mtl.ResourceOptions.shared);
    defer want.deinit();
    const got = try r.device.buffer(R * m.n * 4, mtl.ResourceOptions.shared);
    defer got.deinit();
    for (1..R + 1) |count| {
        const rows: u32 = @intCast(count);
        for ([_]bool{ true, false }) |f32_out| {
            if (!f32_out and count != 1 and count != 7 and count != 16) continue;
            const bytes = count * m.n * @as(usize, if (f32_out) 4 else 2);
            @memset(want.contents()[0..bytes], 0x5a);
            @memset(got.contents()[0..bytes], 0xa5);
            try r.main(m, x, want, rows, f32_out);
            const fl = try r.exact(m, x, got, rows, f32_out);
            if (fl > count * m.n) return error.FlagListOverflow;
            if (!f32_out) continue;
            t.sums += count * m.n;
            t.flagged += fl;
            for (want.slice(u32, count * m.n), got.slice(u32, count * m.n)) |w, g| t.differ += @intFromBool(w != g);
        }
        // the bf16 outputs of the last pair, when they were made
        if (count == 1 or count == 7 or count == 16) {
            if (!std.mem.eql(u8, want.contents()[0 .. count * m.n * 2], got.contents()[0 .. count * m.n * 2])) t.differ += 1;
        }
    }
}

const Shape = struct { k: usize, n: usize, halves: u16 };
/// The release's dense shapes (the proof's section 8 names them), then the least and 8 bpw on K of 1 and 3 x 256.
const shapes = [_]Shape{
    .{ .k = 5120, .n = 1280, .halves = 12 },   .{ .k = 5120, .n = 512, .halves = 12 },
    .{ .k = 1280, .n = 32768, .halves = 12 },  .{ .k = 4096, .n = 1024, .halves = 12 },
    .{ .k = 8192, .n = 5120, .halves = 12 },   .{ .k = 1280, .n = 4096, .halves = 12 },
    .{ .k = 512, .n = 128, .halves = 12 },     .{ .k = 5120, .n = 2304, .halves = 12 },
    .{ .k = 2304, .n = 5120, .halves = 12 },   .{ .k = 4096, .n = 25600, .halves = 12 },
    .{ .k = 5120, .n = 129280, .halves = 16 }, .{ .k = 256, .n = 128, .halves = 12 },
    .{ .k = 256, .n = 256, .halves = 16 },     .{ .k = 768, .n = 384, .halves = 16 },
};

test "dsv41 exl3 exact device: every dense shape at 1..16 rows equals the default lane bit for bit" {
    var r = try Rig.init();
    defer r.deinit();
    var kept: Kept = .{};
    defer kept.deinit();
    var all: Tally = .{};
    for (shapes, 0..) |s, i| {
        const mat = try Mat.init(r.device, s.k, s.n, s.halves, 0x6578 + i);
        kept.add(mat);
        try r.p.exact.?.repack(testing.allocator, r.device, &.{mat.m});
        try testing.expect(xd.has(&r.p, mat.m));
        var t: Tally = .{};
        var uniform: f64 = 0;
        // the head takes two families (its launches are the long ones), every other shape all four
        for (0..families) |f| {
            if (s.n > 100000 and f != 0 and f != 2) continue;
            var ft: Tally = .{};
            try compare(&r, mat.m, f, 0x1000 * (f + 1) + i, &ft);
            // family 0 is in range: some sums are certified and some are redone, so both paths were compared
            if (f == 0 and s.k >= 1024) try testing.expect(ft.flagged > 0 and ft.flagged < ft.sums / 4);
            if (f == 0) uniform = 100.0 * @as(f64, @floatFromInt(ft.flagged)) / @as(f64, @floatFromInt(ft.sums));
            t.sums += ft.sums;
            t.differ += ft.differ;
            t.flagged += ft.flagged;
        }
        std.debug.print("  K={d} N={d} {d} bpw: {d} of {d} sums differ from the default lane, {d:.2}% redone by the walk ({d:.2}% of the uniform family's)\n", .{ s.k, s.n, s.halves / 2, t.differ, t.sums, 100.0 * @as(f64, @floatFromInt(t.flagged)) / @as(f64, @floatFromInt(t.sums)), uniform });
        all.sums += t.sums;
        all.differ += t.differ;
        all.flagged += t.flagged;
    }
    try testing.expectEqual(@as(u64, 0), all.differ);
    std.debug.print("PASS dsv41 exl3 exact: {d} shapes, {d} sums at 1..16 rows, 0 differ; {d} redone by the walk\n", .{ shapes.len, all.sums, all.flagged });
}

test "dsv41 exl3 exact device: the shared gate/up pair and decode's dispatch equal the default lane's bytes" {
    var r = try Rig.init();
    defer r.deinit();
    const l = &r.p.exact.?;
    const w1 = try Mat.init(r.device, 5120, 2304, 12, 0x77a);
    defer w1.deinit();
    const w3 = try Mat.init(r.device, 5120, 2304, 12, 0x77b);
    defer w3.deinit();
    const qa = try Mat.init(r.device, 5120, 1280, 12, 0x77c);
    defer qa.deinit();
    const kv = try Mat.init(r.device, 5120, 512, 12, 0x77d);
    defer kv.deinit();
    // a width the lane leaves alone: its launches keep the default lane through the dispatch
    const odd = try Mat.init(r.device, 5120, 512, 10, 0x77e);
    defer odd.deinit();
    try l.repack(testing.allocator, r.device, &.{ w1.m, w3.m, qa.m, kv.m, odd.m });
    try testing.expect(xd.has(&r.p, w1.m) and xd.has(&r.p, kv.m) and !xd.has(&r.p, odd.m));
    const x = try r.device.buffer(R * 5120 * 2, mtl.ResourceOptions.shared);
    defer x.deinit();
    var bufs: [8]mtl.Buffer = undefined;
    // SwiGLU y and its act_quant yq, then the wave's wq_a (bf16) and wkv (fp32); 0..3 default, 4..7 the lane
    const row = [4]usize{ 2304 * 2, 2304 * 2, 1280 * 2, 512 * 4 };
    for (&bufs, 0..) |*buf, i| buf.* = try r.device.buffer(R * row[i % 4], mtl.ResourceOptions.shared);
    defer for (bufs) |buf| buf.deinit();
    const in: Ref = .{ .buf = x };
    const limit: f32 = 10.0;
    var taken: u32 = 0;
    for (0..3) |family| {
        fill(x.slice(u16, R * 5120), 5120, family, 0x9000 + family);
        for (1..R + 1) |count| {
            const rows: u32 = @intCast(count);
            for (bufs, 0..) |buf, i| @memset(buf.contents()[0 .. R * row[i % 4]], if (i < 4) 0x5a else 0xa5);
            {
                const pass = Pass.begin(r.queue);
                try lane.gateUp(&r.p, pass.e, w1.m, w3.m, in, .{ .buf = bufs[0] }, .{ .buf = bufs[1] }, rows, limit, r.sc());
                pass.e.barrier();
                try lane.proj(&r.p, pass.e, qa.m, in, .{ .buf = bufs[2] }, rows, false, r.sc());
                try lane.proj(&r.p, pass.e, kv.m, in, .{ .buf = bufs[3] }, rows, true, r.sc());
                try pass.finish();
            }
            {
                // the lane itself at every count, then decode's dispatch, which takes it only where it is faster
                const pass = Pass.begin(r.queue);
                try l.gateUp(&r.p.proj, &r.p.gate_up, pass.e, w1.m, w3.m, l.find(w1.m).?, l.find(w3.m).?, in, .{ .buf = bufs[4] }, .{ .buf = bufs[5] }, rows, limit, r.sc());
                const wave = [2]lane.Wave{ .{ .m = qa.m, .in = in, .out = .{ .buf = bufs[6] } }, .{ .m = kv.m, .in = in, .out = .{ .buf = bufs[7] }, .f32_out = true } };
                try l.wave(&r.p.proj, pass.e, &wave, &.{ l.find(qa.m).?, l.find(kv.m).? }, rows, r.sc(), true);
                try pass.finish();
            }
            for (0..4) |i| {
                if (!std.mem.eql(u8, bufs[i].contents()[0 .. count * row[i]], bufs[4 + i].contents()[0 .. count * row[i]])) {
                    std.debug.print("FAIL output {d} (0 SwiGLU, 1 act_quant, 2 wave bf16, 3 wave fp32): family {d}, {d} rows\n", .{ i, family, count });
                    return error.DiffersFromDefault;
                }
            }
            for (bufs[4..], 0..) |buf, i| @memset(buf.contents()[0 .. R * row[i]], 0xa5);
            // the count slice's second word is 1 only after this lane's digit stage ran on this scratch
            const mark = r.scratch.slice(u32, (try xd.span(5120, 2304, count)) / 4);
            @memset(mark, 0);
            {
                const pass = Pass.begin(r.queue);
                try xd.gateUp(&r.p, pass.e, w1.m, w3.m, in, .{ .buf = bufs[4] }, .{ .buf = bufs[5] }, rows, limit, r.sc());
                try pass.finish();
            }
            const ran = (try xd.flagged(.{ .buf = r.scratch, .off = 4 }, 5120, 2304, count)) == 1;
            try testing.expectEqual(xd.faster(2 * 5120 * 2304, rows, 2), ran);
            taken += @intFromBool(ran);
            {
                const pass = Pass.begin(r.queue);
                const wave = [2]lane.Wave{ .{ .m = qa.m, .in = in, .out = .{ .buf = bufs[6] } }, .{ .m = kv.m, .in = in, .out = .{ .buf = bufs[7] }, .f32_out = true } };
                try xd.projWaveBatch(&r.p, pass.e, &wave, rows, r.sc(), true);
                // a matrix with no copy here goes on to the default lane (its bytes are not this test's subject)
                try xd.proj(&r.p, pass.e, odd.m, in, .{ .buf = bufs[0] }, rows, false, r.sc());
                try pass.finish();
            }
            for (1..4) |i| {
                if (!std.mem.eql(u8, bufs[i].contents()[0 .. count * row[i]], bufs[4 + i].contents()[0 .. count * row[i]])) {
                    std.debug.print("FAIL dispatch output {d} (1 act_quant, 2 wave bf16, 3 wave fp32): family {d}, {d} rows\n", .{ i, family, count });
                    return error.DiffersFromDefault;
                }
            }
        }
    }
    try testing.expect(taken > 0);
    std.debug.print("PASS dsv41 exl3 exact: gate/up and a staged wave at 1..16 rows on 3 input families; the dispatch took {d} of {d} gate/up launches\n", .{ taken, 3 * R });
}

test "dsv41 exl3 exact device: controls - the certificate, the fallback and the int8 sums each decide the bytes" {
    var r = try Rig.init();
    defer r.deinit();
    const mat = try Mat.init(r.device, 5120, 1280, 12, 0xc0de);
    defer mat.deinit();
    try r.p.exact.?.repack(testing.allocator, r.device, &.{mat.m});
    const cert = "const float E = open ? INFINITY : cert;";
    const none = "[[kernel, max_total_threads_per_threadgroup(128)]]";
    var t: Tally = .{};
    // as loaded: equal on the family with a row past the digits' range and a row of Inf
    try compare(&r, mat.m, 2, 0xd00d, &t);
    try testing.expectEqual(@as(u64, 0), t.differ);
    // 1. certificate off: those rows are no longer sent to the walk, and their int8 sums are not the default's
    try r.plant(cert, "const float E = (broken || !lay) ? INFINITY : 0.0f * colW[col];", none, none);
    t = .{};
    try compare(&r, mat.m, 2, 0xd00d, &t);
    try testing.expectEqual(@as(u64, 0), t.flagged);
    try testing.expect(t.differ > 0);
    const cert_off = t.differ;
    // 2. every sum flagged: the fallback alone gives the default's bytes at every sum
    try r.plant(cert, "const float E = INFINITY + 0.0f * cert;", none, none);
    t = .{};
    for (0..families) |f| try compare(&r, mat.m, f, 0xd100 + f, &t);
    try testing.expectEqual(t.sums, t.flagged);
    try testing.expectEqual(@as(u64, 0), t.differ);
    const redone = t.sums;
    // 3. every sum flagged and the fallback's fold without its low part: not the default's bytes
    try r.plant(cert, "const float E = INFINITY + 0.0f * cert;", "a.n + col] = high + low;", "a.n + col] = high;");
    t = .{};
    try compare(&r, mat.m, 0, 0xd200, &t);
    try testing.expect(t.differ > 0);
    const fold = t.differ;
    // 4. the certificate as loaded over int8 sums 2^-13 too large (far past its margin): not the default's bytes
    try r.plant("        v += p;", "        v += p + (1l << 24);", none, none);
    t = .{};
    try compare(&r, mat.m, 0, 0xd300, &t);
    try testing.expect(t.differ > 0);
    std.debug.print("PASS dsv41 exl3 exact controls: certificate off {d} sums differ; fallback alone 0 of {d}; fallback without its low part {d}; int8 sums shifted {d}\n", .{ cert_off, redone, fold, t.differ });
}

test "dsv41 exl3 exact device: with TF_EXL3_PREFILL_TENSOROPS on, a 16-row launch keeps the default's tensor kernels" {
    var r = try Rig.initWith(.{ .exact = true, .split_k = 16, .prefill_tensorops = .twosum });
    defer r.deinit();
    try testing.expect(r.p.tensorops != null);
    const mat = try Mat.init(r.device, 5120, 1280, 12, 0x70a5);
    defer mat.deinit();
    try r.p.exact.?.repack(testing.allocator, r.device, &.{mat.m});
    const x = try r.device.buffer(R * 5120 * 2, mtl.ResourceOptions.shared);
    defer x.deinit();
    fill(x.slice(u16, R * 5120), 5120, 0, 0x70a6);
    const want = try r.device.buffer(R * 1280 * 4, mtl.ResourceOptions.shared);
    defer want.deinit();
    const got = try r.device.buffer(R * 1280 * 4, mtl.ResourceOptions.shared);
    defer got.deinit();
    // 15 rows: the default launches the walk and the lane takes the launch; 16: the default's tensor kernels stay
    for ([_]u32{ 15, 16 }) |rows| {
        const bytes = @as(usize, rows) * 1280 * 4;
        try r.main(mat.m, x, want, rows, true);
        @memset(r.scratch.slice(u32, (try xd.span(5120, 1280, rows)) / 4), 0);
        @memset(got.contents()[0..bytes], 0xa5);
        const pass = Pass.begin(r.queue);
        try xd.proj(&r.p, pass.e, mat.m, .{ .buf = x }, .{ .buf = got }, rows, true, r.sc());
        try pass.finish();
        // the count slice's second word is 1 only after this lane's digit stage ran on this scratch
        const ran = (try xd.flagged(.{ .buf = r.scratch, .off = 4 }, 5120, 1280, rows)) == 1;
        try testing.expectEqual(rows < 16, ran);
        try testing.expect(std.mem.eql(u8, want.contents()[0..bytes], got.contents()[0..bytes]));
    }
    // the lane itself at 16 rows has the walk's bits: how far the tensor kernels' are from them is only printed
    _ = try r.exact(mat.m, x, got, 16, true);
    var differ: usize = 0;
    for (want.slice(u32, 16 * 1280), got.slice(u32, 16 * 1280)) |w, g| differ += @intFromBool(w != g);
    std.debug.print("PASS dsv41 exl3 exact: with the prefill tensor kernels loaded the dispatch leaves 16 rows to them ({d} of {d} fp32 outputs there differ from the walk's)\n", .{ differ, 16 * 1280 });
}
