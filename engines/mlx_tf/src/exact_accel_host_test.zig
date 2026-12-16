//! Without Metal: encoder caching and constant pages, precomputed Ergo RoPE, and overlapped dispatch exactness.
const std = @import("std");
const cache_mod = @import("metal_encode_cache.zig");
const ref = @import("ergo_ref.zig");

const EncoderCache = cache_mod.EncoderCache;

const fake = @import("const_pages_host_test.zig");
const FakeOwner = fake.FakeOwner;
const pagesOf = fake.pagesOf;
const readAt = fake.readAt;

test {
    _ = fake;
}

const FakeNormParams = extern struct {
    rows: u32,
    hidden: u32,
    sums_stride: u32,
    eps: f32,
};

const FakeGateParams = extern struct {
    rows: u32,
    hidden: u32,
    n_experts: u32,
};

test "EncoderCache elides redundant pipeline, Metal 4 address, and Metal 3 buffer binds exactly" {
    var c = EncoderCache{};

    try std.testing.expect(c.shouldBindPipeline(0x1000));
    try std.testing.expect(!c.shouldBindPipeline(0x1000));
    try std.testing.expect(c.shouldBindPipeline(0x2000));
    try std.testing.expect(!c.shouldBindPipeline(0x2000));
    try std.testing.expect(c.shouldBindPipeline(0x1000));

    // Metal 4 GPU address slot cache
    try std.testing.expect(c.shouldBindAddr(0, 0xAAAA_0000));
    try std.testing.expect(!c.shouldBindAddr(0, 0xAAAA_0000));
    try std.testing.expect(c.shouldBindAddr(0, 0xAAAA_0040));
    try std.testing.expect(c.shouldBindAddr(1, 0xAAAA_0040));
    try std.testing.expect(!c.shouldBindAddr(1, 0xAAAA_0040));

    // Out-of-range slot index (>= 32) is never wrongly elided
    try std.testing.expect(c.shouldBindAddr(32, 0xBBBB_0000));
    try std.testing.expect(c.shouldBindAddr(32, 0xBBBB_0000));

    // Metal 3 buffer+offset slot cache and setBytes invalidation
    var m3 = EncoderCache{};
    try std.testing.expect(m3.shouldBindBuffer(2, 0x5555, 0));
    try std.testing.expect(!m3.shouldBindBuffer(2, 0x5555, 0));
    try std.testing.expect(m3.shouldBindBuffer(2, 0x5555, 256));
    try std.testing.expect(!m3.shouldBindBuffer(2, 0x5555, 256));
    try std.testing.expect(m3.shouldBindBuffer(2, 0x6666, 256));
    m3.invalidateSlot(2);
    try std.testing.expect(m3.shouldBindBuffer(2, 0x6666, 256));
    try std.testing.expect(!m3.shouldBindBuffer(2, 0x6666, 256));
}

test "EncoderCache stages and deduplicates constants with an exact byte check, and a full page moves on" {
    var owner: FakeOwner = .{};
    var pages = try pagesOf(&owner, 256);
    defer pages.deinit();
    const base_addr = pages.pages[0].?.gpu_addr;
    var c = EncoderCache{};

    const p1 = FakeNormParams{ .rows = 1, .hidden = 4096, .sums_stride = 16, .eps = 1e-6 };
    const p2 = FakeGateParams{ .rows = 1, .hidden = 4096, .n_experts = 256 };

    const s1 = try c.stageConstant(&pages, &owner, std.mem.asBytes(&p1));
    try std.testing.expect(!s1.hit);
    try std.testing.expectEqual(base_addr, s1.addr);
    try std.testing.expectEqual(@as(usize, 64), pages.bump);
    try std.testing.expectEqualSlices(u8, std.mem.asBytes(&p1), readAt(&pages, s1.addr, @sizeOf(FakeNormParams)));

    // an identical payload hits without taking bytes
    const s1_dup = try c.stageConstant(&pages, &owner, std.mem.asBytes(&p1));
    try std.testing.expect(s1_dup.hit);
    try std.testing.expectEqual(s1.addr, s1_dup.addr);
    try std.testing.expectEqual(@as(usize, 64), pages.bump);

    const s2 = try c.stageConstant(&pages, &owner, std.mem.asBytes(&p2));
    try std.testing.expect(!s2.hit);
    try std.testing.expectEqual(base_addr + 64, s2.addr);

    // a planted hash collision at entry 0 is rejected by the byte check
    const p3 = FakeNormParams{ .rows = 2, .hidden = 4096, .sums_stride = 16, .eps = 1e-6 };
    c.const_entries[0].hash = cache_mod.hashBytes(std.mem.asBytes(&p3));
    const s3 = try c.stageConstant(&pages, &owner, std.mem.asBytes(&p3));
    try std.testing.expect(!s3.hit);
    try std.testing.expectEqual(base_addr + 128, s3.addr);

    const p4 = FakeNormParams{ .rows = 4, .hidden = 4096, .sums_stride = 16, .eps = 1e-6 };
    const s4 = try c.stageConstant(&pages, &owner, std.mem.asBytes(&p4));
    try std.testing.expectEqual(base_addr + 192, s4.addr);
    try std.testing.expectEqual(@as(usize, 1), owner.made);

    // the first page is full: the next payload takes a new resident page and page 0 keeps its bytes
    const p5 = FakeNormParams{ .rows = 8, .hidden = 4096, .sums_stride = 16, .eps = 1e-6 };
    const s5 = try c.stageConstant(&pages, &owner, std.mem.asBytes(&p5));
    try std.testing.expect(!s5.hit);
    try std.testing.expectEqual(pages.pages[1].?.gpu_addr, s5.addr);
    try std.testing.expectEqual(@as(usize, 2), owner.made);
    try std.testing.expectEqual(@as(usize, 1), owner.commits);
    try std.testing.expectEqualSlices(u8, std.mem.asBytes(&p1), readAt(&pages, s1.addr, @sizeOf(FakeNormParams)));
    const s2_again = try c.stageConstant(&pages, &owner, std.mem.asBytes(&p2));
    try std.testing.expect(s2_again.hit);
    try std.testing.expectEqual(s2.addr, s2_again.addr);

    // after an idle point a new encoder writes from the start of page 0 again, with no new page
    pages.recycle();
    var next = EncoderCache{};
    const s6 = try next.stageConstant(&pages, &owner, std.mem.asBytes(&p4));
    try std.testing.expectEqual(base_addr, s6.addr);
    try std.testing.expectEqual(@as(usize, 2), owner.made);
}

test "EncoderCache 64-layer simulation matches uncached state bit-for-bit with large bind reduction" {
    var owner: FakeOwner = .{};
    var pages = try pagesOf(&owner, 4096);
    defer pages.deinit();
    var ring_plain: [65536]u8 align(64) = @splat(0);
    var bump_plain: usize = 0;
    const base_plain: u64 = 0x2000_0000;

    var c = EncoderCache{};
    var hw_slots_cached: [8]u64 = @splat(0);
    var hw_slots_plain: [8]u64 = @splat(0);
    var hw_pipe_cached: usize = 0;
    var hw_pipe_plain: usize = 0;

    var cached_pipe_calls: usize = 0;
    var cached_addr_calls: usize = 0;
    var plain_pipe_calls: usize = 0;
    var plain_addr_calls: usize = 0;

    const p_norm = FakeNormParams{ .rows = 1, .hidden = 4096, .sums_stride = 0, .eps = 1e-12 };
    const p_gate = FakeGateParams{ .rows = 1, .hidden = 4096, .n_experts = 256 };

    for (0..64) |layer| {
        const w_addr: u64 = 0x8000_0000 + @as(u64, @intCast(layer)) * 0x10000;
        // Dispatch A: repeated pipeline, shared normed_buf at slot 0, layer weight at slot 1, repeated p_norm at slot 2
        if (c.shouldBindPipeline(0x1111)) {
            hw_pipe_cached = 0x1111;
            cached_pipe_calls += 1;
        }
        hw_pipe_plain = 0x1111;
        plain_pipe_calls += 1;

        if (c.shouldBindAddr(0, 0x5000_0000)) {
            hw_slots_cached[0] = 0x5000_0000;
            cached_addr_calls += 1;
        }
        hw_slots_plain[0] = 0x5000_0000;
        plain_addr_calls += 1;

        if (c.shouldBindAddr(1, w_addr)) {
            hw_slots_cached[1] = w_addr;
            cached_addr_calls += 1;
        }
        hw_slots_plain[1] = w_addr;
        plain_addr_calls += 1;

        const ca = try c.stageConstant(&pages, &owner, std.mem.asBytes(&p_norm));
        if (c.shouldBindAddr(2, ca.addr)) {
            hw_slots_cached[2] = ca.addr;
            cached_addr_calls += 1;
        }
        const pa_off = bump_plain;
        @memcpy(ring_plain[pa_off..][0..@sizeOf(FakeNormParams)], std.mem.asBytes(&p_norm));
        bump_plain += 64;
        hw_slots_plain[2] = base_plain + pa_off;
        plain_addr_calls += 1;

        try std.testing.expectEqual(hw_pipe_plain, hw_pipe_cached);
        try std.testing.expectEqual(hw_slots_plain[0], hw_slots_cached[0]);
        try std.testing.expectEqual(hw_slots_plain[1], hw_slots_cached[1]);
        const p_off: usize = @intCast(hw_slots_plain[2] - base_plain);
        try std.testing.expectEqualSlices(
            u8,
            ring_plain[p_off..][0..@sizeOf(FakeNormParams)],
            readAt(&pages, hw_slots_cached[2], @sizeOf(FakeNormParams)),
        );

        // Dispatch B: same normed_buf at slot 0, p_gate at slot 3
        const cg = try c.stageConstant(&pages, &owner, std.mem.asBytes(&p_gate));
        if (c.shouldBindAddr(3, cg.addr)) {
            hw_slots_cached[3] = cg.addr;
            cached_addr_calls += 1;
        }
        const pg_off = bump_plain;
        @memcpy(ring_plain[pg_off..][0..@sizeOf(FakeGateParams)], std.mem.asBytes(&p_gate));
        bump_plain += 64;
        hw_slots_plain[3] = base_plain + pg_off;
        plain_addr_calls += 1;

        const pg_r_off: usize = @intCast(hw_slots_plain[3] - base_plain);
        try std.testing.expectEqualSlices(
            u8,
            ring_plain[pg_r_off..][0..@sizeOf(FakeGateParams)],
            readAt(&pages, hw_slots_cached[3], @sizeOf(FakeGateParams)),
        );
    }

    try std.testing.expectEqual(@as(usize, 1), cached_pipe_calls);
    try std.testing.expectEqual(@as(usize, 64), plain_pipe_calls);
    try std.testing.expectEqual(@as(usize, 128), pages.bump);
    try std.testing.expectEqual(@as(usize, 1), owner.made);
    try std.testing.expectEqual(@as(usize, 8192), bump_plain);
    try std.testing.expect(cached_addr_calls < plain_addr_calls / 3);
}

test "Ergo precomputed invFreq + ropeTableWithInvFreq matches baseline ropeTable to 0 ULP across 0..131072" {
    const dims = [_]usize{ 64, 128, 256 };
    const thetas = [_]f64{ 10_000.0, 1_000_000.0 };

    var positions: [96]u32 = undefined;
    for (0..32) |i| positions[i] = @intCast(i);
    for (0..32) |i| positions[32 + i] = @intCast(30_000 + i);
    for (0..32) |i| positions[64 + i] = @intCast(131_040 + i);

    for (dims) |hd| {
        const half = hd / 2;
        for (thetas) |theta| {
            var inv: [128]f32 = undefined;
            ref.fillInvFreq(inv[0..half], hd, theta);

            const baseline = try std.testing.allocator.alloc([2]f32, positions.len * half);
            defer std.testing.allocator.free(baseline);
            const fast = try std.testing.allocator.alloc([2]f32, positions.len * half);
            defer std.testing.allocator.free(fast);

            ref.ropeTable(baseline, &positions, hd, theta);
            ref.ropeTableWithInvFreq(fast, &positions, inv[0..half]);

            for (baseline, fast) |b, f| {
                try std.testing.expectEqual(@as(u32, @bitCast(b[0])), @as(u32, @bitCast(f[0])));
                try std.testing.expectEqual(@as(u32, @bitCast(b[1])), @as(u32, @bitCast(f[1])));
            }
        }
    }
}

fn relu2Bf16(x: f32) f32 {
    const r = @max(x, 0.0);
    return ref.bf16Round(r * r);
}

fn runErgoBlockCpu(
    x_bf16: []const f32,
    pos: u32,
    inv_freq_opt: ?[]const f32,
    overlapped_order: bool,
    out_logits: []f32,
) u32 {
    const H: usize = 16;
    const E: usize = 8;
    const K: usize = 4;
    const vocab: usize = out_logits.len;

    // 1. Interleaved RoPE on Q/K slice
    var q: [H]f32 = undefined;
    var table: [H / 2][2]f32 = undefined;
    const one_pos = [1]u32{pos};
    if (inv_freq_opt) |inv| {
        ref.ropeTableWithInvFreq(&table, &one_pos, inv);
    } else {
        ref.ropeTable(&table, &one_pos, H, 1_000_000.0);
    }
    for (0..H / 2) |i| {
        const a = x_bf16[2 * i];
        const b = x_bf16[2 * i + 1];
        const cs = table[i];
        q[2 * i] = ref.qkScaled(a * cs[0] - b * cs[1], ref.qkScale(2.0));
        q[2 * i + 1] = ref.qkScaled(b * cs[0] + a * cs[1], ref.qkScale(2.0));
    }

    // 2. Router logits & top-K + BF16 shared expert (either sequential or overlapped stage order)
    var router_logits: [E]f32 = undefined;
    var sh_hidden: [H]f32 = undefined;
    var sh_out: [H]f32 = undefined;
    var ids: [K]u32 = undefined;
    var wts: [K]f32 = undefined;
    var routed_out: [H]f32 = @splat(0);

    const computeRouterLogits = struct {
        fn run(in: *const [H]f32, dst: *[E]f32) void {
            for (0..E) |e| {
                var acc: f32 = 0;
                for (0..H) |j| {
                    const w = ref.bf16Round(0.0625 * @as(f32, @floatFromInt(@as(i32, @intCast((e * 7 + j) % 11)) - 5)));
                    acc = @mulAdd(f32, in[j], w, acc);
                }
                dst[e] = acc;
            }
        }
    }.run;

    const computeSharedUp = struct {
        fn run(in: *const [H]f32, dst: *[H]f32) void {
            for (0..H) |j| {
                var acc: f32 = 0;
                for (0..H) |k| {
                    const w = ref.bf16Round(0.03125 * @as(f32, @floatFromInt(@as(i32, @intCast((j * 5 + k) % 9)) - 4)));
                    acc = @mulAdd(f32, in[k], w, acc);
                }
                dst[j] = ref.bf16Round(acc);
            }
        }
    }.run;

    const computeSharedDown = struct {
        fn run(in: *const [H]f32, dst: *[H]f32) void {
            for (0..H) |j| {
                var acc: f32 = 0;
                for (0..H) |k| {
                    const w = ref.bf16Round(0.03125 * @as(f32, @floatFromInt(@as(i32, @intCast((j * 3 + k) % 7)) - 3)));
                    acc = @mulAdd(f32, in[k], w, acc);
                }
                dst[j] = ref.bf16Round(acc);
            }
        }
    }.run;

    const computeRouted = struct {
        fn run(in: *const [H]f32, sel_ids: *const [K]u32, sel_wts: *const [K]f32, dst: *[H]f32) void {
            for (0..H) |j| {
                var acc: f32 = 0;
                for (0..K) |slot| {
                    const eid = sel_ids[slot];
                    var h_act: f32 = 0;
                    for (0..H) |k| {
                        const step: i32 = @intCast((eid * 11 + j + k) % 9);
                        const w = ref.bf16Round(0.03125 * @as(f32, @floatFromInt(step - 4)));
                        h_act = @mulAdd(f32, in[k], w, h_act);
                    }
                    acc = @mulAdd(f32, relu2Bf16(h_act), sel_wts[slot], acc);
                }
                dst[j] = ref.bf16Round(acc);
            }
        }
    }.run;

    if (overlapped_order) {
        // Epoch 1: router + shared_up
        computeRouterLogits(&q, &router_logits);
        computeSharedUp(&q, &sh_hidden);
        // Epoch 2: topk + shared relu2
        ref.sigmoidTopkRouterCpu(&router_logits, null, K, 2.8284271247461903, &ids, &wts);
        for (&sh_hidden) |*v| v.* = relu2Bf16(v.*);
        // Epoch 3: routed experts + shared_down
        computeRouted(&q, &ids, &wts, &routed_out);
        computeSharedDown(&sh_hidden, &sh_out);
    } else {
        // Baseline sequential: router -> topk -> routed -> shared_up -> relu2 -> shared_down
        computeRouterLogits(&q, &router_logits);
        ref.sigmoidTopkRouterCpu(&router_logits, null, K, 2.8284271247461903, &ids, &wts);
        computeRouted(&q, &ids, &wts, &routed_out);
        computeSharedUp(&q, &sh_hidden);
        for (&sh_hidden) |*v| v.* = relu2Bf16(v.*);
        computeSharedDown(&sh_hidden, &sh_out);
    }

    // 3. Combine + LM head logits + greedy argmax
    var combined: [H]f32 = undefined;
    for (0..H) |j| combined[j] = ref.bf16Round(routed_out[j] + sh_out[j]);

    var best_tok: u32 = 0;
    var best_val: f32 = -std.math.inf(f32);
    for (0..vocab) |v| {
        var acc: f32 = 0;
        for (0..H) |j| {
            const w = ref.bf16Round(0.0625 * @as(f32, @floatFromInt(@as(i32, @intCast((v * 13 + j * 3) % 15)) - 7)));
            acc = @mulAdd(f32, combined[j], w, acc);
        }
        out_logits[v] = acc;
        if (acc > best_val) {
            best_val = acc;
            best_tok = @intCast(v);
        }
    }
    return best_tok;
}

test "End-to-end deterministic Ergo prefill and decode: 0 ULP logits and 0 token divergence" {
    const H: usize = 16;
    const vocab: usize = 64;
    var inv: [H / 2]f32 = undefined;
    ref.fillInvFreq(&inv, H, 1_000_000.0);

    var base_logits: [vocab]f32 = undefined;
    var opt_logits: [vocab]f32 = undefined;

    for ([_]u32{ 0, 1, 15, 127, 511, 4095, 30_011, 131_071 }) |pos| {
        var x: [H]f32 = undefined;
        for (&x, 0..) |*v, i| {
            const raw: f32 = 0.125 * @as(f32, @floatFromInt(@as(i32, @intCast((pos * 7 + i * 3) % 19)) - 9));
            v.* = ref.bf16Round(raw);
        }
        const tok_base = runErgoBlockCpu(&x, pos, null, false, &base_logits);
        const tok_opt = runErgoBlockCpu(&x, pos, &inv, true, &opt_logits);

        try std.testing.expectEqual(tok_base, tok_opt);
        for (base_logits, opt_logits) |bl, ol| {
            try std.testing.expectEqual(@as(u32, @bitCast(bl)), @as(u32, @bitCast(ol)));
        }
    }
}

const BufMask = u32;
const Op = struct {
    epoch: usize,
    reads: BufMask,
    writes: BufMask,
};

fn verifyHazardFreeSchedule(ops: []const Op) !void {
    for (ops, 0..) |a, i| {
        for (ops[i + 1 ..]) |b| {
            if (a.epoch == b.epoch) {
                // Concurrent dispatches in the same epoch must have zero RAW, WAR, or WAW conflicts.
                try std.testing.expectEqual(@as(BufMask, 0), a.writes & b.reads);
                try std.testing.expectEqual(@as(BufMask, 0), a.reads & b.writes);
                try std.testing.expectEqual(@as(BufMask, 0), a.writes & b.writes);
            }
        }
    }
}

test "Overlapped MLA, SwiGLU MoE, Ergo MoE, Nemotron-H MoE, and tap schedules are hazard-free" {
    // Bit indices for disjoint scratch/state buffers
    const B_NORMED: BufMask = 1 << 0;
    const B_SUMS: BufMask = 1 << 1;
    const B_PROJ_BIG: BufMask = 1 << 2;
    const B_ACT: BufMask = 1 << 3;
    const B_DELTA: BufMask = 1 << 4;
    const B_H: BufMask = 1 << 5;
    const B_TAPS: BufMask = 1 << 6;
    const B_MLA_KVA: BufMask = 1 << 7;
    const B_MLA_QRAW: BufMask = 1 << 8;
    const B_MOE_LOGITS: BufMask = 1 << 9;
    const B_MOE_INDS: BufMask = 1 << 10;
    const B_MOE_WTS: BufMask = 1 << 11;
    const B_MOE_ACT: BufMask = 1 << 12;
    const B_MOE_OUT: BufMask = 1 << 13;
    const B_MOE_SH_GATE: BufMask = 1 << 14;
    const B_MOE_SH_OUT: BufMask = 1 << 15;
    const B_MOE_BUCKETS: BufMask = 1 << 16;
    const B_ERGO_TILES: BufMask = 1 << 17;
    const B_ERGO_F32: BufMask = 1 << 18;

    // 1. MLA initial projection overlap (non-TFQ3): kv_a_proj || q_a_proj (or q_proj)
    try verifyHazardFreeSchedule(&.{
        .{ .epoch = 0, .reads = B_NORMED | B_SUMS, .writes = B_MLA_KVA },
        .{ .epoch = 0, .reads = B_NORMED | B_SUMS, .writes = B_MLA_QRAW },
    });
    try verifyHazardFreeSchedule(&.{
        .{ .epoch = 0, .reads = B_NORMED | B_SUMS, .writes = B_MLA_KVA },
        .{ .epoch = 0, .reads = B_NORMED | B_SUMS, .writes = B_PROJ_BIG },
    });

    // 2. SwiGLU MoE + shared expert (5 epochs instead of 8)
    try verifyHazardFreeSchedule(&.{
        .{ .epoch = 0, .reads = B_NORMED, .writes = B_MOE_LOGITS },
        .{ .epoch = 0, .reads = B_NORMED | B_SUMS, .writes = B_PROJ_BIG },
        .{ .epoch = 0, .reads = B_NORMED, .writes = B_MOE_SH_GATE },
        .{ .epoch = 1, .reads = B_MOE_LOGITS, .writes = B_MOE_INDS | B_MOE_WTS },
        .{ .epoch = 1, .reads = B_PROJ_BIG, .writes = B_ACT | B_SUMS },
        .{ .epoch = 2, .reads = B_NORMED | B_MOE_INDS, .writes = B_MOE_ACT },
        .{ .epoch = 2, .reads = B_ACT | B_SUMS, .writes = B_MOE_SH_OUT },
        .{ .epoch = 3, .reads = B_MOE_ACT | B_MOE_INDS, .writes = B_MOE_OUT },
        .{ .epoch = 4, .reads = B_MOE_OUT | B_MOE_WTS | B_MOE_SH_OUT | B_MOE_SH_GATE, .writes = B_DELTA },
    });

    // 3. Ergo MoE batched prefill (5 epochs instead of 8) & non-batched decode (4 epochs instead of 7)
    try verifyHazardFreeSchedule(&.{
        .{ .epoch = 0, .reads = B_NORMED, .writes = B_MOE_INDS | B_MOE_WTS },
        .{ .epoch = 0, .reads = B_NORMED, .writes = B_PROJ_BIG },
        .{ .epoch = 1, .reads = B_MOE_INDS, .writes = B_ERGO_TILES | B_MOE_BUCKETS },
        .{ .epoch = 1, .reads = B_PROJ_BIG, .writes = B_PROJ_BIG },
        .{ .epoch = 2, .reads = B_NORMED | B_ERGO_TILES | B_MOE_BUCKETS, .writes = B_MOE_ACT },
        .{ .epoch = 2, .reads = B_PROJ_BIG, .writes = B_MOE_SH_OUT },
        .{ .epoch = 3, .reads = B_MOE_ACT | B_ERGO_TILES | B_MOE_BUCKETS, .writes = B_ERGO_F32 },
        .{ .epoch = 4, .reads = B_ERGO_F32 | B_MOE_INDS | B_MOE_WTS, .writes = B_DELTA },
    });
    try verifyHazardFreeSchedule(&.{
        .{ .epoch = 0, .reads = B_NORMED, .writes = B_MOE_INDS | B_MOE_WTS },
        .{ .epoch = 0, .reads = B_NORMED, .writes = B_PROJ_BIG },
        .{ .epoch = 1, .reads = B_NORMED | B_MOE_INDS, .writes = B_MOE_ACT },
        .{ .epoch = 1, .reads = B_PROJ_BIG, .writes = B_PROJ_BIG },
        .{ .epoch = 2, .reads = B_MOE_ACT | B_MOE_INDS, .writes = B_ERGO_F32 },
        .{ .epoch = 2, .reads = B_PROJ_BIG, .writes = B_MOE_SH_OUT },
        .{ .epoch = 3, .reads = B_ERGO_F32 | B_MOE_INDS | B_MOE_WTS, .writes = B_DELTA },
    });

    // 4. Nemotron-H MoE fused decode (-2 barriers) and prefill (-3 barriers)
    try verifyHazardFreeSchedule(&.{
        .{ .epoch = 0, .reads = B_NORMED, .writes = B_ACT },
        .{ .epoch = 0, .reads = B_NORMED, .writes = B_MOE_LOGITS },
        .{ .epoch = 1, .reads = B_MOE_LOGITS, .writes = B_MOE_INDS | B_MOE_WTS },
        .{ .epoch = 1, .reads = B_ACT, .writes = B_DELTA },
        .{ .epoch = 2, .reads = B_NORMED | B_MOE_INDS, .writes = B_MOE_ACT },
        .{ .epoch = 3, .reads = B_MOE_ACT | B_MOE_INDS, .writes = B_MOE_OUT },
        .{ .epoch = 4, .reads = B_MOE_OUT | B_MOE_WTS | B_DELTA, .writes = B_DELTA },
    });
    try verifyHazardFreeSchedule(&.{
        .{ .epoch = 0, .reads = B_NORMED | B_SUMS, .writes = B_PROJ_BIG },
        .{ .epoch = 0, .reads = B_NORMED, .writes = B_MOE_LOGITS },
        .{ .epoch = 1, .reads = B_MOE_LOGITS, .writes = B_MOE_INDS | B_MOE_WTS },
        .{ .epoch = 1, .reads = B_PROJ_BIG, .writes = B_ACT | B_SUMS },
        .{ .epoch = 2, .reads = B_MOE_INDS, .writes = B_MOE_BUCKETS },
        .{ .epoch = 2, .reads = B_ACT | B_SUMS, .writes = B_DELTA },
    });

    // 5. Tap capture overlapped with next layer's initial projection (reads h_buf, writes taps_buf)
    try verifyHazardFreeSchedule(&.{
        .{ .epoch = 0, .reads = B_H, .writes = B_TAPS },
        .{ .epoch = 0, .reads = B_NORMED | B_SUMS, .writes = B_PROJ_BIG },
    });
}
