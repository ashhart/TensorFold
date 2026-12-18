//! GPU 0-ULP invariance for the coalesced multi-row EXL3 routed MoE path and colliding-bias layer rows.
const std = @import("std");
const mtl = @import("metal");
const pkg = @import("dsv41_metal");
const fixture = @import("fixture.zig");

const testing = std.testing;
const fast = pkg.exl3_lane.x3_fast;

const plan_bytes: usize = 3184;
const max_experts: usize = 8;

const PlanJob = extern struct { expert: u32, count: u32, rows: [4]u32 };
const MultiPlan = extern struct { ind: [5][4]u32, off: [5]u32, pad: [3]u32, jobs: [128]PlanJob };

fn bf16ToF32(u: u16) f32 {
    return @bitCast(@as(u32, u) << 16);
}

const ExpertSet = struct {
    bufs: [max_experts]mtl.Buffer = undefined,
    desc_buf: mtl.Buffer,
    count: usize,

    fn init(device: mtl.Device, k: usize, n: usize, halves: []const u16, books: []const u32, reserved: []const u32, seed: u64) !ExpertSet {
        return initShifted(device, k, n, halves, books, reserved, seed, 0);
    }

    fn initShifted(device: mtl.Device, k: usize, n: usize, halves: []const u16, books: []const u32, reserved: []const u32, seed: u64, shift: usize) !ExpertSet {
        const count = halves.len;
        if (count == 0 or count > max_experts) return error.BadExpertSet;
        var descs: [max_experts]fast.ExpertDescriptor = undefined;
        var set: ExpertSet = .{ .desc_buf = undefined, .count = count };
        var made: usize = 0;
        errdefer for (0..made) |i| set.bufs[i].deinit();
        var prng = std.Random.DefaultPrng.init(seed);
        for (0..count) |i| {
            const h = halves[i];
            const tile_n = @as(usize, h) * 16;
            const tile_k = (n / 16) * tile_n;
            const bytes = (k / 16) * tile_k;
            const buf = try device.buffer(bytes + shift, mtl.ResourceOptions.shared);
            set.bufs[i] = buf;
            made += 1;
            prng.random().bytes(buf.contents()[shift .. shift + bytes]);
            descs[i] = .{
                .trellis = buf.gpuAddress() + shift,
                .suh = 0,
                .svh = 0,
                .bias = 0,
                .tile_k_stride = tile_k,
                .tile_n_stride = tile_n,
                .halves = h,
                .codebook = books[i],
                .suh_signs = 0,
                .svh_signs = 0,
                .has_bias = 0,
                .reserved = reserved[i],
            };
        }
        set.desc_buf = try device.buffer(count * @sizeOf(fast.ExpertDescriptor), mtl.ResourceOptions.shared);
        errdefer set.desc_buf.deinit();
        for (0..count) |i| set.desc_buf.slice(fast.ExpertDescriptor, count)[i] = descs[i];
        return set;
    }

    fn deinit(self: *ExpertSet) void {
        for (0..self.count) |i| self.bufs[i].deinit();
        self.desc_buf.deinit();
    }
};

fn makeArgs(k: usize, n: usize, rows: usize, experts: usize) fast.FastArgs {
    var a = std.mem.zeroes(fast.FastArgs);
    a.k = @intCast(k);
    a.n = @intCast(n);
    a.rows = @intCast(rows);
    a.experts = @intCast(experts);
    a.splits = 1;
    return a;
}

fn bind(e: mtl.ComputeEncoder, buf: mtl.Buffer, index: usize) void {
    e.setBuffer(buf, 0, index);
}

fn runNarrow32(fp: *const fast.Pipelines, queue: mtl.Queue, set: *const ExpertSet, x: mtl.Buffer, routes: mtl.Buffer, sums: mtl.Buffer, a: fast.FastArgs) !void {
    const pass = fixture.Pass.begin(queue);
    for (0..set.count) |i| pass.e.useResource(set.bufs[i], mtl.ResourceUsage.read);
    pass.e.setPipeline(fp.routed_narrow32);
    bind(pass.e, x, 0);
    bind(pass.e, set.desc_buf, 1);
    bind(pass.e, routes, 2);
    bind(pass.e, sums, 3);
    pass.e.setValue(a, 4);
    bind(pass.e, fp.codebook_table, 5);
    pass.e.dispatchGroups(.{ .width = a.n / 32, .height = a.rows }, .{ .width = 256 });
    pass.e.barrier();
    try pass.finish();
}

fn runMulti(fp: *const fast.Pipelines, queue: mtl.Queue, set: *const ExpertSet, x: mtl.Buffer, routes: mtl.Buffer, sums: mtl.Buffer, plan: mtl.Buffer, a: fast.FastArgs) !void {
    @memset(plan.slice(u8, plan.length()), 0x5a);
    const pass = fixture.Pass.begin(queue);
    for (0..set.count) |i| pass.e.useResource(set.bufs[i], mtl.ResourceUsage.read);
    pass.e.setPipeline(fp.moe_multi_plan);
    bind(pass.e, routes, 0);
    bind(pass.e, set.desc_buf, 1);
    bind(pass.e, plan, 2);
    pass.e.setValue(a, 3);
    pass.e.dispatchGroups(.{ .width = 1 }, .{ .width = 32 });
    pass.e.barrier();
    for (0..5) |bi| {
        pass.e.setPipeline(fp.moe_multi_buckets[bi]);
        bind(pass.e, x, 0);
        bind(pass.e, set.desc_buf, 1);
        bind(pass.e, plan, 2);
        bind(pass.e, sums, 3);
        pass.e.setValue(a, 4);
        bind(pass.e, fp.codebook_table, 5);
        pass.e.dispatchIndirect(plan, bi * 16, .{ .width = 256 });
    }
    pass.e.barrier();
    try pass.finish();
    for (plan.slice(u8, plan.length())[plan_bytes..]) |b| try testing.expectEqual(@as(u8, 0x5a), b);
    const p = plan.slice(MultiPlan, 1)[0];
    var jobs: usize = 0;
    for (0..5) |b| jobs += p.ind[b][1];
    try testing.expect(jobs <= a.rows);
}

fn expectZeroU(dp: f32, bit_bad: usize) !void {
    try testing.expectEqual(@as(f32, 0.0), dp);
    try testing.expectEqual(@as(usize, 0), bit_bad);
}

fn compareCase(
    fp: *const fast.Pipelines,
    queue: mtl.Queue,
    set: *const ExpertSet,
    x: mtl.Buffer,
    routes_buf: mtl.Buffer,
    ref_buf: mtl.Buffer,
    got_buf: mtl.Buffer,
    plan_buf: mtl.Buffer,
    k: usize,
    n: usize,
    rows: usize,
    routes: []const u32,
) !f32 {
    return compareCaseBuckets(fp, queue, set, x, routes_buf, ref_buf, got_buf, plan_buf, k, n, rows, routes, null);
}

fn compareCaseBuckets(
    fp: *const fast.Pipelines,
    queue: mtl.Queue,
    set: *const ExpertSet,
    x: mtl.Buffer,
    routes_buf: mtl.Buffer,
    ref_buf: mtl.Buffer,
    got_buf: mtl.Buffer,
    plan_buf: mtl.Buffer,
    k: usize,
    n: usize,
    rows: usize,
    routes: []const u32,
    want_buckets: ?[5]u32,
) !f32 {
    const a = makeArgs(k, n, rows, set.count);
    @memcpy(routes_buf.slice(u32, routes.len), routes);
    @memset(ref_buf.slice(u8, rows * n * 4), 0xa5);
    @memset(got_buf.slice(u8, rows * n * 4), 0xa5);
    try runNarrow32(fp, queue, set, x, routes_buf, ref_buf, a);
    try runMulti(fp, queue, set, x, routes_buf, got_buf, plan_buf, a);
    if (want_buckets) |want| {
        const p = plan_buf.slice(MultiPlan, 1)[0];
        for (0..5) |b| try testing.expectEqual(want[b], p.ind[b][1]);
    }
    const want = ref_buf.slice(f32, rows * n);
    const got = got_buf.slice(f32, rows * n);
    var worst: f32 = 0.0;
    var bit_bad: usize = 0;
    for (want, got) |w, g| {
        worst = @max(worst, @abs(g - w));
        bit_bad += @intFromBool(@as(u32, @bitCast(g)) != @as(u32, @bitCast(w)));
    }
    try expectZeroU(worst, bit_bad);
    return worst;
}

fn testShape(k: usize, n: usize) !usize {
    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    var fp = try fast.Pipelines.load(device);
    defer fp.deinit();
    const halves = [_]u16{ 6, 5, 8, 4, 6, 5, 8, 4 };
    const books = [_]u32{ 2, 2, 2, 2, 2, 2, 2, 2 };
    const reserved = [_]u32{ 0, 0, 0, 0, 0, 0, 0, 0 };
    var set = try ExpertSet.init(device, k, n, &halves, &books, &reserved, 0x9100 + k);
    defer set.deinit();
    const x = try device.buffer(max_experts * k * 2, mtl.ResourceOptions.shared);
    defer x.deinit();
    for (x.slice(u16, max_experts * k), 0..) |*v, i| {
        v.* = @bitCast(@as(f16, @floatCast((@as(f32, @floatFromInt(i % 31)) - 15.0) / 16.0)));
    }
    const routes = try device.buffer(max_experts * 4, mtl.ResourceOptions.shared);
    defer routes.deinit();
    const ref_buf = try device.buffer(max_experts * n * 4, mtl.ResourceOptions.shared);
    defer ref_buf.deinit();
    const got_buf = try device.buffer(max_experts * n * 4, mtl.ResourceOptions.shared);
    defer got_buf.deinit();
    const plan_buf = try device.buffer(plan_bytes + 256, mtl.ResourceOptions.shared);
    defer plan_buf.deinit();
    const mixed = [_]u32{ 0, 0, 1, 1, 1, 2, 2, 3 };
    var cases: usize = 0;
    for ([_]usize{ 1, 2, 3, 4, 5, 6, 7, 8 }) |rows| {
        for (0..4) |e| {
            const all: [max_experts]u32 = @splat(@intCast(e));
            _ = try compareCase(&fp, queue, &set, x, routes, ref_buf, got_buf, plan_buf, k, n, rows, all[0..rows]);
            cases += 1;
        }
        _ = try compareCase(&fp, queue, &set, x, routes, ref_buf, got_buf, plan_buf, k, n, rows, mixed[0..rows]);
        cases += 1;
    }
    std.debug.print("multi routed zero ULP shape k={d} n={d} cases={d} worst_abs=0.0 bits=identical\n", .{ k, n, cases });
    return cases;
}

fn testFallback(k: usize, n: usize) !usize {
    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    var fp = try fast.Pipelines.load(device);
    defer fp.deinit();
    const x = try device.buffer(max_experts * k * 2, mtl.ResourceOptions.shared);
    defer x.deinit();
    for (x.slice(u16, max_experts * k), 0..) |*v, i| {
        v.* = @bitCast(@as(f16, @floatCast((@as(f32, @floatFromInt(i % 29)) - 14.0) / 16.0)));
    }
    const routes = try device.buffer(max_experts * 4, mtl.ResourceOptions.shared);
    defer routes.deinit();
    const ref_buf = try device.buffer(max_experts * n * 4, mtl.ResourceOptions.shared);
    defer ref_buf.deinit();
    const got_buf = try device.buffer(max_experts * n * 4, mtl.ResourceOptions.shared);
    defer got_buf.deinit();
    const plan_buf = try device.buffer(plan_bytes + 256, mtl.ResourceOptions.shared);
    defer plan_buf.deinit();
    var cases: usize = 0;
    const H10 = [_]u16{ 10, 10, 10, 10 };
    const H6 = [_]u16{ 6, 6, 6, 6 };
    const mul1 = [_]u32{ 2, 2, 2, 2 };
    const mcg = [_]u32{ 1, 1, 1, 1 };
    const inst3 = [_]u32{ 0, 0, 0, 0 };
    const zero = [_]u32{ 0, 0, 0, 0 };
    const odd = [_]u32{ 1520, 1520, 1520, 1520 };
    {
        var set = try ExpertSet.init(device, k, n, &H10, &mul1, &zero, 0xa100);
        defer set.deinit();
        for ([_]usize{ 1, 4, 8 }) |rows| {
            const same: [max_experts]u32 = @splat(0);
            _ = try compareCase(&fp, queue, &set, x, routes, ref_buf, got_buf, plan_buf, k, n, rows, same[0..rows]);
            cases += 1;
        }
    }
    {
        var set = try ExpertSet.init(device, k, n, &H6, &mul1, &odd, 0xa200);
        defer set.deinit();
        const distinct = [_]u32{ 0, 1, 2, 3 };
        for ([_]usize{ 1, 2, 4 }) |rows| {
            _ = try compareCase(&fp, queue, &set, x, routes, ref_buf, got_buf, plan_buf, k, n, rows, distinct[0..rows]);
            cases += 1;
        }
        const same: [max_experts]u32 = @splat(0);
        _ = try compareCase(&fp, queue, &set, x, routes, ref_buf, got_buf, plan_buf, k, n, 4, same[0..4]);
        cases += 1;
    }
    for ([_]struct { books: []const u32, seed: u64 }{
        .{ .books = &mcg, .seed = 0xa300 },
        .{ .books = &inst3, .seed = 0xa400 },
    }) |cfg| {
        var set = try ExpertSet.init(device, k, n, &H6, cfg.books, &zero, cfg.seed);
        defer set.deinit();
        const distinct = [_]u32{ 0, 1, 2, 3 };
        _ = try compareCase(&fp, queue, &set, x, routes, ref_buf, got_buf, plan_buf, k, n, 4, distinct[0..4]);
        cases += 1;
    }
    std.debug.print("multi routed fallback k={d} n={d} cases={d} worst_abs=0.0 bits=identical\n", .{ k, n, cases });
    return cases;
}

fn testUnalignedAndH8(k: usize, n: usize) !usize {
    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    var fp = try fast.Pipelines.load(device);
    defer fp.deinit();
    const x = try device.buffer(max_experts * k * 2, mtl.ResourceOptions.shared);
    defer x.deinit();
    for (x.slice(u16, max_experts * k), 0..) |*v, i| {
        v.* = @bitCast(@as(f16, @floatCast((@as(f32, @floatFromInt(i % 23)) - 11.0) / 16.0)));
    }
    const routes = try device.buffer(max_experts * 4, mtl.ResourceOptions.shared);
    defer routes.deinit();
    const ref_buf = try device.buffer(max_experts * n * 4, mtl.ResourceOptions.shared);
    defer ref_buf.deinit();
    const got_buf = try device.buffer(max_experts * n * 4, mtl.ResourceOptions.shared);
    defer got_buf.deinit();
    const plan_buf = try device.buffer(plan_bytes + 256, mtl.ResourceOptions.shared);
    defer plan_buf.deinit();
    var cases: usize = 0;
    const halves = [_]u16{ 6, 5, 8, 4 };
    const mul1 = [_]u32{ 2, 2, 2, 2 };
    const zero = [_]u32{ 0, 0, 0, 0 };
    var unaligned = try ExpertSet.initShifted(device, k, n, &halves, &mul1, &zero, 0xb100 + k, 2);
    defer unaligned.deinit();
    const ud = unaligned.desc_buf.slice(fast.ExpertDescriptor, unaligned.count);
    for (ud) |d| try testing.expectEqual(@as(u64, 2), d.trellis & 3);
    const distinct = [_]u32{ 0, 1, 2, 3 };
    _ = try compareCaseBuckets(&fp, queue, &unaligned, x, routes, ref_buf, got_buf, plan_buf, k, n, 4, distinct[0..4], .{ 4, 0, 0, 0, 0 });
    cases += 1;
    for ([_]usize{ 2, 3, 4 }) |rows| {
        const h6: [max_experts]u32 = @splat(0);
        _ = try compareCaseBuckets(&fp, queue, &unaligned, x, routes, ref_buf, got_buf, plan_buf, k, n, rows, h6[0..rows], .{ 0, 1, 0, 0, 0 });
        cases += 1;
        const h5: [max_experts]u32 = @splat(1);
        _ = try compareCaseBuckets(&fp, queue, &unaligned, x, routes, ref_buf, got_buf, plan_buf, k, n, rows, h5[0..rows], .{ 0, 0, 1, 0, 0 });
        cases += 1;
        const h8: [max_experts]u32 = @splat(2);
        _ = try compareCaseBuckets(&fp, queue, &unaligned, x, routes, ref_buf, got_buf, plan_buf, k, n, rows, h8[0..rows], .{ 0, 0, 0, 1, 0 });
        cases += 1;
    }
    const h4: [max_experts]u32 = @splat(3);
    _ = try compareCaseBuckets(&fp, queue, &unaligned, x, routes, ref_buf, got_buf, plan_buf, k, n, 2, h4[0..2], .{ 0, 0, 0, 0, 1 });
    cases += 1;
    const H8 = [_]u16{ 8, 8, 8, 8 };
    var aligned = try ExpertSet.init(device, k, n, &H8, &mul1, &zero, 0xb200 + k);
    defer aligned.deinit();
    const ad = aligned.desc_buf.slice(fast.ExpertDescriptor, aligned.count);
    for (ad) |d| try testing.expectEqual(@as(u64, 0), d.trellis & 3);
    for ([_]usize{ 2, 3, 4 }) |rows| {
        const h8: [max_experts]u32 = @splat(0);
        _ = try compareCaseBuckets(&fp, queue, &aligned, x, routes, ref_buf, got_buf, plan_buf, k, n, rows, h8[0..rows], .{ 0, 0, 0, 1, 0 });
        cases += 1;
    }
    std.debug.print("multi routed unaligned 2mod4 k={d} n={d} cases={d} worst_abs=0.0 bits=identical\n", .{ k, n, cases });
    return cases;
}

test "dsv41 metal exl3 fast: coalesced multi-row routed MoE is bit-identical to narrow32" {
    try testing.expectEqual(@as(usize, 3184), @sizeOf(MultiPlan));
    var total: usize = 0;
    total += try testShape(4096, 1536);
    total += try testShape(1536, 4096);
    total += try testFallback(4096, 1536);
    total += try testUnalignedAndH8(4096, 1536);
    std.debug.print("multi routed total cases={d} worst_abs=0.0\n", .{total});
}

fn resetSlot(r: *fixture.Rig, to: *const pkg.kv.Slot, from: *const pkg.kv.Slot) !void {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const cb = r.queue.commandBuffer();
    to.copyFrom(cb, from);
    cb.commit();
    cb.wait();
    if (cb.failure() != null) return error.CommandBufferFailed;
}

fn runChunk(
    r: *fixture.Rig,
    slot: *const pkg.kv.Slot,
    pf: *const pkg.pipelines.Pipelines,
    w: *const pkg.weights.Layer,
    xs: []const u16,
    ps: []const f32,
    out_x: []u16,
    out_pre: []f32,
    p0: u32,
    n: usize,
    chunk: usize,
) !void {
    const H = r.c.hidden;
    var at: usize = 0;
    while (at < n) : (at += chunk) {
        const k = @min(chunk, n - at);
        @memcpy(r.io[0].slice(u16, k * 4 * H), xs[at * 4 * H ..][0 .. k * 4 * H]);
        @memcpy(r.io[2].slice(f32, k * 4), ps[at * 4 ..][0 .. k * 4]);
        try r.s.writeRows(&r.c, p0 + @as(u32, @intCast(at)), @intCast(k));
        var ctx = r.ctx(slot, p0 + @as(u32, @intCast(at)), @intCast(k));
        ctx.p = pf;
        const pass = fixture.Pass.begin(r.queue);
        const st = r.streams();
        const pr = r.pres();
        try pkg.layer.encode(&ctx, pass.e, w, .{ .x = st[0], .pre = pr[0], .x_out = st[1], .pre_out = pr[1] });
        try pass.finish();
        @memcpy(out_x[at * 4 * H ..][0 .. k * 4 * H], r.io[1].slice(u16, k * 4 * H));
        @memcpy(out_pre[at * 4 ..][0 .. k * 4], r.io[3].slice(f32, k * 4));
    }
}

test "dsv41 metal exl3 fast: colliding-bias layer rows 2,4,8 match rows 1 bit-exactly" {
    const a = testing.allocator;
    var c = fixture.config();
    c.format = .exl3;
    const r = try fixture.Rig.initWith(a, testing.io, c, 2048, 59);
    defer r.deinit();
    var p_fd = try pkg.pipelines.Pipelines.loadWith(a, r.device, &r.c, .{ .exl3_fast = true, .exl3_moe128 = false, .fast_decode = true });
    defer p_fd.deinit();
    const w = &r.layers[1];
    const gb: [*]f32 = @ptrCast(@alignCast(w.gate_b.buf.contents() + w.gate_b.off));
    for (0..r.c.experts) |i| {
        gb[i] = if (i < r.c.topk) 1.0e6 - @as(f32, @floatFromInt(i)) * 1000.0 else -1.0e6;
    }
    const p0: u32 = 1101;
    const n: usize = 8;
    const H = r.c.hidden;
    fixture.fillPast(&r.c, &r.slot, p0, 7);
    fixture.fillInput(r, n, 73);
    const xs = try a.dupe(u16, r.io[0].slice(u16, n * 4 * H));
    defer a.free(xs);
    const ps = try a.dupe(f32, r.io[2].slice(f32, n * 4));
    defer a.free(ps);
    var one = try pkg.kv.Slot.init(a, r.device, &r.c, 2048);
    defer one.deinit();
    var many = try pkg.kv.Slot.init(a, r.device, &r.c, 2048);
    defer many.deinit();
    const x1 = try a.alloc(u16, n * 4 * H);
    defer a.free(x1);
    const xn = try a.alloc(u16, n * 4 * H);
    defer a.free(xn);
    const pre1 = try a.alloc(f32, n * 4);
    defer a.free(pre1);
    const pren = try a.alloc(f32, n * 4);
    defer a.free(pren);
    for ([_]usize{ 2, 4, 8 }) |chunk| {
        try resetSlot(r, &one, &r.slot);
        try resetSlot(r, &many, &r.slot);
        try runChunk(r, &one, &p_fd, w, xs, ps, x1, pre1, p0, n, 1);
        try runChunk(r, &many, &p_fd, w, xs, ps, xn, pren, p0, n, chunk);
        var bit_bad: usize = 0;
        var max_abs: f32 = 0.0;
        for (x1, xn) |u, v| {
            bit_bad += @intFromBool(u != v);
            max_abs = @max(max_abs, @abs(bf16ToF32(u) - bf16ToF32(v)));
        }
        for (pre1, pren) |u, v| bit_bad += @intFromBool(@as(u32, @bitCast(u)) != @as(u32, @bitCast(v)));
        try testing.expectEqual(@as(f32, 0.0), max_abs);
        try testing.expectEqual(@as(usize, 0), bit_bad);
        std.debug.print("layer multi rows chunk={d} steps={d} max_abs=0.0 bits=identical\n", .{ chunk, n });
    }
}
