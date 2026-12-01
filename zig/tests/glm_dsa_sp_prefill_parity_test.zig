//! GLM-5.3 Metal SP prefill regression tests (Issue #5652 & TP=8): key AllGather nkeys propagation + Flash-MLA parity.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const g = tf.glm_dsa;
const kn = g.kernels;
const sp = g.prompt_sp;

fn bf16(f: f32) u16 {
    return @truncate(@as(u32, @bitCast(f)) >> 16);
}

fn ref(b: mtl.Buffer) kn.Ref {
    return .{ .buf = b };
}

fn shBuf(dev: mtl.Device, sz: usize) !mtl.Buffer {
    return dev.buffer(sz, mtl.ResourceOptions.shared);
}

fn deinitAll(bufs: []const mtl.Buffer) void {
    for (bufs) |b| b.deinit();
}

fn submitAndWait(cb: mtl.CommandBuffer) !void {
    cb.commit();
    cb.wait();
    if (cb.failure() != null) return error.GpuFailure;
}

fn expectZeroBitDiffs(a: []const u32, b: []const u32) !void {
    try std.testing.expectEqual(a.len, b.len);
    for (a, b) |x, y| try std.testing.expectEqual(x, y);
}

fn runSpKeysAndFlashParity(
    device: mtl.Device,
    queue: mtl.Queue,
    K: *const g.layer.Kernels,
    tp: u32,
    heads: u32,
    rows: u32,
    pos0: u32,
    topk: u32,
    x_seq: u32,
    seed: u64,
) !void {
    const slice: u32 = (rows + tp - 1) / tp;
    const slot_keys: u32 = pos0 + rows;
    const row_u16: u32 = topk / 2;
    const slot_u16: u32 = slice * row_u16;
    const Sync = try shBuf(device, 32 * 4);
    const Flags = try shBuf(device, tp * 16 * 4);
    const Send = try shBuf(device, tp * slot_u16 * 4);
    const Recv = try shBuf(device, tp * slot_u16 * 4);
    const KeysRef = try shBuf(device, rows * topk * 4);
    const KeysSp = try shBuf(device, rows * topk * 4);
    const RowsRef = try shBuf(device, rows * @sizeOf(kn.Row));
    const RowsSp = try shBuf(device, rows * @sizeOf(kn.Row));
    const Qlat = try shBuf(device, rows * heads * 512 * 4);
    const Qrope = try shBuf(device, rows * heads * 64 * 4);
    const Cache = try shBuf(device, @as(usize, slot_keys) * 576 * 2);
    const OlatRef = try shBuf(device, rows * heads * 512 * 4);
    const OlatSp = try shBuf(device, rows * heads * 512 * 4);
    defer deinitAll(&.{ Sync, Flags, Send, Recv, KeysRef, KeysSp, RowsRef, RowsSp, Qlat, Qrope, Cache, OlatRef, OlatSp });

    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    const kref = KeysRef.slice(u32, rows * topk);
    const ksp = KeysSp.slice(u32, rows * topk);
    @memset(ksp, 0);
    for (0..rows) |r| {
        for (0..topk) |j| {
            kref[r * topk + j] = @intCast((j * 8 + r) % (pos0 + r + 1));
        }
        const pos = pos0 + @as(u32, @intCast(r));
        const exp_nk: u32 = if (pos < topk) pos + 1 else topk;
        RowsRef.slice(kn.Row, rows)[r] = .{ .slot = 0, .pos = pos, .list = @intCast(r * topk), .nkeys = exp_nk };
        // Pre-fix reproduction: rank 0 only ran index_topk on its slice [0..slice), leaving peers at nkeys = 0.
        RowsSp.slice(kn.Row, rows)[r] = .{ .slot = 0, .pos = pos, .list = @intCast(r * topk), .nkeys = if (r < slice) exp_nk else 0 };
    }
    @memcpy(ksp[0 .. slice * topk], kref[0 .. slice * topk]);
    for (Qlat.slice(f32, rows * heads * 512)) |*v| v.* = rnd.floatNorm(f32) * 0.2;
    for (Qrope.slice(f32, rows * heads * 64)) |*v| v.* = rnd.floatNorm(f32) * 0.2;
    for (Cache.slice(u16, @as(usize, slot_keys) * 576)) |*v| v.* = bf16(rnd.floatNorm(f32) * 0.25);

    @memset(Sync.slice(u32, 32), 0);
    @memset(Flags.slice(u32, tp * 16), 0);
    @memset(Recv.slice(u32, tp * slot_u16), 0);
    if (pos0 >= topk) {
        for (1..tp) |p| {
            Flags.slice(u32, tp * 16)[p * 16] = x_seq;
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = queue.commandBuffer();
            const e = cb.compute(.serial);
            const pa: sp.SpSliceArgs = .{
                .rows = rows,
                .slice = slice,
                .rank = @intCast(p),
                .tp_size = tp,
                .x = x_seq,
                .send_stride_u32 = slot_u16,
                .recv_slot_u32 = slot_u16,
                .width_u32 = topk,
                .row0 = 0,
                .pad0 = 1,
            };
            e.setPipeline(K.k.sp.pack_keys);
            e.setBuffer(KeysRef, 0, 0);
            e.setBuffer(Send, 0, 1);
            e.setValue(pa, 2);
            e.dispatchGroups(.{ .width = slice }, .{ .width = 256 });
            e.end();
            try submitAndWait(cb);
            @memcpy(Recv.slice(u32, tp * slot_u16)[p * slot_u16 ..][0..slot_u16], Send.slice(u32, tp * slot_u16)[0..slot_u16]);
        }
    }

    const ua: sp.SpSliceArgs = .{
        .rows = rows,
        .slice = slice,
        .rank = 0,
        .tp_size = tp,
        .x = x_seq,
        .send_stride_u32 = slot_u16,
        .recv_slot_u32 = slot_u16,
        .width_u32 = topk,
        .row0 = 0,
        .pad0 = 1,
    };
    const ma: kn.MlaArgs = .{ .rows = rows, .heads = heads, .slot_keys = slot_keys, .proj_stride = 2784, .q_stride = heads * 256, .kvb = 0, .kvb_scale = 0 };
    @memset(OlatRef.contents()[0..OlatRef.length()], 0);
    @memset(OlatSp.contents()[0..OlatSp.length()], 0);
    {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const e = cb.compute(.serial);
        if (pos0 >= topk) {
            e.setPipeline(K.k.sp.unpack_keys);
            e.setBuffer(Sync, 0, 0);
            e.setBuffer(Flags, 0, 1);
            e.setBuffer(Recv, 0, 2);
            e.setBuffer(KeysSp, 0, 3);
            e.setBuffer(RowsSp, 0, 4);
            e.setValue(ua, 5);
            e.dispatchGroups(.{ .width = slice, .height = tp - 1 }, .{ .width = 256 });
            e.barrier();
        }
        kn.attendFlash(&K.k, e, ref(Qlat), ref(Qrope), ref(RowsRef), ref(KeysRef), ref(Cache), ma, ref(OlatRef), pos0);
        kn.attendFlash(&K.k, e, ref(Qlat), ref(Qrope), ref(RowsSp), ref(KeysSp), ref(Cache), ma, ref(OlatSp), pos0);
        e.end();
        try submitAndWait(cb);
    }

    if (pos0 >= topk) {
        try std.testing.expectEqual(x_seq, Sync.slice(u32, 32)[0]);
        try std.testing.expectEqual(@as(u32, 0), Sync.slice(u32, 32)[16]);
        for (0..rows) |r| {
            const exp = RowsRef.slice(kn.Row, rows)[r];
            const got = RowsSp.slice(kn.Row, rows)[r];
            try std.testing.expectEqual(exp.slot, got.slot);
            try std.testing.expectEqual(exp.pos, got.pos);
            try std.testing.expectEqual(exp.list, got.list);
            try std.testing.expectEqual(topk, got.nkeys);
        }
        try expectZeroBitDiffs(kref, ksp);
    }
    try expectZeroBitDiffs(OlatRef.slice(u32, rows * heads * 512), OlatSp.slice(u32, rows * heads * 512));
    // Guard against degenerate all-zero outputs on peers' rows (e.g. broken grid.width=0 on TP=8 or nkeys=0).
    var peer_nonzero: usize = 0;
    for (OlatSp.slice(f32, rows * heads * 512)[slice * heads * 512 ..]) |v| {
        if (@abs(v) > 1e-6) peer_nonzero += 1;
    }
    try std.testing.expect(peer_nonzero > (rows - slice) * heads * 256);
}

test "glm_dsa Metal SP prefill: TP4 pack/unpack keys sets peer nkeys and matches Flash-MLA at pos >= 16384 and > 65535" {
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    var c: g.config.Config = .{};
    var K = try g.layer.Kernels.load(std.testing.allocator, device, &c);
    defer K.deinit();

    // 1) u16-packed path (pos0 = 16384, <= 65536): exact Issue #5652 >15K TP4 SP prefill scenario.
    try runSpKeysAndFlashParity(device, queue, &K, 4, 16, 8, 16384, 2048, 7, 5652);

    // 2) Full u32 path (pad0 = 0, positions > 65535) with non-zero row0 = 4 (straddling chunk offset).
    const tp: u32 = 4;
    const rows: u32 = 8;
    const slice: u32 = 2;
    const topk: u32 = 2048;
    const row0: u32 = 4;
    const total_rows: u32 = row0 + rows;
    const slot_u32: u32 = slice * topk;
    const Sync = try shBuf(device, 32 * 4);
    const Flags = try shBuf(device, tp * 16 * 4);
    const Send32 = try shBuf(device, tp * slot_u32 * 4);
    const Recv32 = try shBuf(device, tp * slot_u32 * 4);
    const Keys32Ref = try shBuf(device, total_rows * topk * 4);
    const Keys32Sp = try shBuf(device, total_rows * topk * 4);
    const Rows32Sp = try shBuf(device, total_rows * @sizeOf(kn.Row));
    defer deinitAll(&.{ Sync, Flags, Send32, Recv32, Keys32Ref, Keys32Sp, Rows32Sp });

    const k32ref = Keys32Ref.slice(u32, total_rows * topk);
    const k32sp = Keys32Sp.slice(u32, total_rows * topk);
    @memset(k32ref, 0);
    @memset(k32sp, 0);
    for (0..total_rows) |r| {
        Rows32Sp.slice(kn.Row, total_rows)[r] = .{
            .slot = 0,
            .pos = 65532 + @as(u32, @intCast(r)),
            .list = @intCast(r * topk),
            .nkeys = if (r < row0) @intCast(100 + r) else if (r < row0 + slice) topk else 0,
        };
    }
    for (row0..total_rows) |r| {
        for (0..topk) |j| k32ref[r * topk + j] = @intCast(65536 + (r - row0) * 17 + j * 3);
    }
    @memcpy(k32sp[row0 * topk .. (row0 + slice) * topk], k32ref[row0 * topk .. (row0 + slice) * topk]);

    const x_seq2: u32 = 11;
    @memset(Sync.slice(u32, 32), 0);
    @memset(Flags.slice(u32, tp * 16), 0);
    for (1..tp) |p| {
        Flags.slice(u32, tp * 16)[p * 16] = x_seq2;
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const e = cb.compute(.serial);
        const pa: sp.SpSliceArgs = .{
            .rows = rows,
            .slice = slice,
            .rank = @intCast(p),
            .tp_size = tp,
            .x = x_seq2,
            .send_stride_u32 = slot_u32,
            .recv_slot_u32 = slot_u32,
            .width_u32 = topk,
            .row0 = row0,
            .pad0 = 0,
        };
        e.setPipeline(K.k.sp.pack_keys);
        e.setBuffer(Keys32Ref, 0, 0);
        e.setBuffer(Send32, 0, 1);
        e.setValue(pa, 2);
        e.dispatchGroups(.{ .width = slice }, .{ .width = 256 });
        e.end();
        try submitAndWait(cb);
        @memcpy(Recv32.slice(u32, tp * slot_u32)[p * slot_u32 ..][0..slot_u32], Send32.slice(u32, tp * slot_u32)[0..slot_u32]);
    }
    {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const e = cb.compute(.serial);
        const ua32: sp.SpSliceArgs = .{
            .rows = rows,
            .slice = slice,
            .rank = 0,
            .tp_size = tp,
            .x = x_seq2,
            .send_stride_u32 = slot_u32,
            .recv_slot_u32 = slot_u32,
            .width_u32 = topk,
            .row0 = row0,
            .pad0 = 0,
        };
        e.setPipeline(K.k.sp.unpack_keys);
        e.setBuffer(Sync, 0, 0);
        e.setBuffer(Flags, 0, 1);
        e.setBuffer(Recv32, 0, 2);
        e.setBuffer(Keys32Sp, 0, 3);
        e.setBuffer(Rows32Sp, 0, 4);
        e.setValue(ua32, 5);
        e.dispatchGroups(.{ .width = slice, .height = tp - 1 }, .{ .width = 256 });
        e.end();
        try submitAndWait(cb);
    }
    try expectZeroBitDiffs(k32ref, k32sp);
    for (0..row0) |r| try std.testing.expectEqual(@as(u32, @intCast(100 + r)), Rows32Sp.slice(kn.Row, total_rows)[r].nkeys);
    for (row0..total_rows) |r| try std.testing.expectEqual(topk, Rows32Sp.slice(kn.Row, total_rows)[r].nkeys);
}

test "glm_dsa Metal SP prefill: TP8 (8 local heads) direct and >15K sparse Flash-MLA parity" {
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    var c: g.config.Config = .{};
    var K = try g.layer.Kernels.load(std.testing.allocator, device, &c);
    defer K.deinit();

    // TP=8 (8 local heads): short direct path (pos0 = 0, pos < 2048) dispatches 8h Flash-MLA (not 16h width=0).
    try runSpKeysAndFlashParity(device, queue, &K, 8, 8, 16, 0, 2048, 3, 8801);
    // TP=8 (8 local heads): >15K sparse path (pos0 = 16384, 8-rank SP key AllGather + peer nkeys + 8h Flash-MLA).
    try runSpKeysAndFlashParity(device, queue, &K, 8, 8, 16, 16384, 2048, 13, 8802);
}
