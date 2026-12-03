//! EXL3-K5 fused m1_raw, fused attn-gate-rot, and native Metal prefix snapshot + DFlash2 tests.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const dory = tf.dory_metal;
const testing = std.testing;
const Config = dory.Config;
const h = @import("helpers.zig");
const fx = @import("exl3_fixtures.zig");
const dh256Config = h.dh256Config;
const writeExl3MixedAndK5HeadCheckpoint = fx.writeExl3MixedAndK5HeadCheckpoint;
const dfx = @import("dflash2_fixtures.zig");
const writeDFlash2Nvfp4Checkpoint = dfx.writeDFlash2Nvfp4Checkpoint;

test "Dory Metal EXL3-K5 fused m1_raw + T=1.0 zero-readback, decode_vec_gqa_r2 tail-block, and tf_dory_exl3_attn_gate_rot 0-ULP" {
    const gpa = testing.allocator;
    const io = testing.io;
    var c = dh256Config(2);
    c.quant = .exl3;

    var rw = try dory.ref.random(gpa, c, dory.ref_fixture.seed + 277);
    defer rw.deinit();

    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try writeExl3MixedAndK5HeadCheckpoint(arena.allocator(), io, tmp.dir, c, &rw);
    const cwd = try std.process.currentPathAlloc(io, arena.allocator());
    const dir_path = try std.fmt.allocPrint(arena.allocator(), "{s}/.zig-cache/tmp/{s}", .{ cwd, tmp.sub_path });

    const m = try dory.Model.load(gpa, io, dir_path, 2);
    defer m.deinit();
    try testing.expect(m.weights.head == .exl3);
    try testing.expect(m.exl3_m3 != null or m.exl3_nax != null);

    // Gate A: EXL3-K5 lm_head + T=1.0 top_p=0.95 zero-readback GPU sampling.
    {
        var prompt24: [24]u32 = undefined;
        for (&prompt24, 0..) |*slot, i| slot.* = @intCast((i * 29 + 7) % c.vocab);
        const samp: tf.lanes.Sampling = .{ .temperature = 1.0, .top_p = 0.95, .seed = 0x5EED_7007 };

        const feature_layers = [_]usize{ 1, 2, 3, 4, 5 };
        var tmp_d = testing.tmpDir(.{});
        defer tmp_d.cleanup();
        try writeDFlash2Nvfp4Checkpoint(arena.allocator(), io, tmp_d.dir, c, 3, 16, &feature_layers, 0xDF1A7007);
        const draft_dir = try std.fmt.allocPrint(arena.allocator(), "{s}/.zig-cache/tmp/{s}", .{ cwd, tmp_d.sub_path });

        const plain_be = try dory.backend.Metal.init(gpa, m, .{ .capacity = 96, .streams = 2, .budget = 2 << 30 });
        defer plain_be.deinit();
        var plain_clock: tf.lanes.backend.WallClock = .{ .io = io };
        var plain_cfg = try tf.lanes.Config.init(gpa, plain_be.facts(), dory.state.window_rows, dory.state.window_rows - 1);
        defer plain_cfg.deinit(gpa);
        var plain_eng = tf.lanes.Engine.init(gpa, &plain_cfg, plain_be.backend(), plain_clock.clock());
        defer plain_eng.deinit();
        var s_plain = try tf.lanes.Stream.init(gpa, .{ .id = "dory-w7-k5-plain", .prompt = &prompt24, .max_new = 16, .sampling = samp });
        defer s_plain.deinit(gpa);
        try plain_eng.addStream(&s_plain);
        while (plain_eng.activeCount() > 0) try plain_eng.step();
        if (m.headWritesRawBf16()) try testing.expect(!plain_be.scratch.logits_ready);

        const dc = try dory.dflash2.Drafter.readConfig(gpa, io, draft_dir, &m.config);
        const drafter = try dory.dflash2.Drafter.init(gpa, io, m, draft_dir, dc);
        defer drafter.deinit();
        const draft_be = try dory.backend.Metal.init(gpa, m, .{ .capacity = 96, .streams = 2, .budget = 2 << 30 });
        defer draft_be.deinit();
        var wrap = try dory.dflash2_config.wrap(gpa, draft_be.backend(), drafter.drafter());
        defer wrap.deinit();
        var draft_clock: tf.lanes.backend.WallClock = .{ .io = io };
        var draft_cfg = try tf.lanes.Config.init(gpa, wrap.facts(draft_be.facts()), dory.state.window_rows, dory.state.window_rows - 1);
        defer draft_cfg.deinit(gpa);
        var draft_eng = tf.lanes.Engine.init(gpa, &draft_cfg, wrap.backend(), draft_clock.clock());
        defer draft_eng.deinit();
        var s_draft = try tf.lanes.Stream.init(gpa, .{ .id = "dory-w7-k5-draft", .prompt = &prompt24, .max_new = 16, .sampling = samp });
        defer s_draft.deinit(gpa);
        try draft_eng.addStream(&s_draft);
        while (draft_eng.activeCount() > 0) try draft_eng.step();
        try testing.expect(s_draft.drafted > 0);
        if (m.headWritesRawBf16()) try testing.expect(!draft_be.scratch.logits_ready);
        try testing.expectEqualSlices(u32, s_plain.emitted(), s_draft.emitted());
        std.debug.print("[dory-metal EXL3-K5 T=1.0 top_p=0.95 2DSD==plain] drafted={d} 16/16 exact, logits_ready={}\n", .{ s_draft.drafted, draft_be.scratch.logits_ready });
    }

    // Gate B: decode_vec_gqa_r2 tail-block.
    {
        const rows: usize = 16;
        const p0_cases = [_]usize{ 63, 64, 255, 260 };
        const max_kv: usize = 300;
        const qd = c.qDim();
        const kvd = c.kvDim();
        const dh = c.head_dim;

        const q_buf = try m.device.buffer(rows * qd * 2, mtl.ResourceOptions.shared);
        defer q_buf.deinit();
        const k_buf = try m.device.buffer(max_kv * kvd * 2, mtl.ResourceOptions.shared);
        defer k_buf.deinit();
        const v_buf = try m.device.buffer(max_kv * kvd * 2, mtl.ResourceOptions.shared);
        defer v_buf.deinit();
        const o1_buf = try m.device.buffer(rows * qd * 2, mtl.ResourceOptions.shared);
        defer o1_buf.deinit();
        const o2_buf = try m.device.buffer(rows * qd * 2, mtl.ResourceOptions.shared);
        defer o2_buf.deinit();
        const pm_buf = try m.device.buffer(c.heads * rows * 4 * 4, mtl.ResourceOptions.private);
        defer pm_buf.deinit();
        const pl_buf = try m.device.buffer(c.heads * rows * 4 * 4, mtl.ResourceOptions.private);
        defer pl_buf.deinit();
        const po_buf = try m.device.buffer(c.heads * rows * 4 * dh * 4, mtl.ResourceOptions.private);
        defer po_buf.deinit();

        var prng = std.Random.DefaultPrng.init(0xD2F1_7007);
        const rnd = prng.random();
        for ([_]mtl.Buffer{ q_buf, k_buf, v_buf }) |buf| {
            const sl = buf.slice(u16, buf.length() / 2);
            for (sl) |*u| {
                const fv: f32 = (rnd.float(f32) - 0.5) * 0.5;
                const bits: u32 = @bitCast(fv);
                u.* = @truncate((bits +% (0x7FFF + ((bits >> 16) & 1))) >> 16);
            }
        }

        const VecArgs = extern struct {
            rows: u32,
            pos: u32,
            heads: u32,
            groups: u32,
            ring: u32,
            window: u32,
            blocks: u32,
            chunk: u32,
            first: u32,
            scale: f32,
            eps: f32 = 0,
        };
        for (p0_cases) |p0| {
            const chunk: usize = 256;
            const blocks: usize = (p0 + rows - 1) / chunk + 1;
            const va: VecArgs = .{
                .rows = @intCast(rows),
                .pos = @intCast(p0),
                .heads = @intCast(c.heads),
                .groups = @intCast(c.kv_heads),
                .ring = 0,
                .window = 0,
                .blocks = @intCast(blocks),
                .chunk = @intCast(chunk),
                .first = 0,
                .scale = c.factors().attn,
            };
            const cb = m.queue.commandBuffer();
            const e = cb.compute(.serial);
            e.setPipeline(m.pipe(.decode_vec_gqa));
            e.setBuffer(q_buf, 0, 0);
            e.setBuffer(k_buf, 0, 1);
            e.setBuffer(v_buf, 0, 2);
            e.setValue(va, 3);
            e.setBuffer(pm_buf, 0, 4);
            e.setBuffer(pl_buf, 0, 5);
            e.setBuffer(po_buf, 0, 6);
            e.setBuffer(o1_buf, 0, 7);
            e.dispatchGroups(mtl.Size.of(c.kv_heads, rows, blocks), mtl.Size.of(32, c.heads / c.kv_heads, 1));
            if (blocks > 1) {
                e.setPipeline(m.pipe(.merge_vec));
                e.setBuffer(pm_buf, 0, 0);
                e.setBuffer(pl_buf, 0, 1);
                e.setBuffer(po_buf, 0, 2);
                e.setValue(va, 3);
                e.setBuffer(o1_buf, 0, 4);
                e.dispatchGroups(mtl.Size.of(c.heads, rows, 1), mtl.Size.of(32, 1, 1));
            }
            e.setPipeline(m.pipe(.decode_vec_gqa_r2));
            e.setBuffer(q_buf, 0, 0);
            e.setBuffer(k_buf, 0, 1);
            e.setBuffer(v_buf, 0, 2);
            e.setValue(va, 3);
            e.setBuffer(pm_buf, 0, 4);
            e.setBuffer(pl_buf, 0, 5);
            e.setBuffer(po_buf, 0, 6);
            e.setBuffer(o2_buf, 0, 7);
            e.dispatchGroups(mtl.Size.of(c.kv_heads, (rows + 1) / 2, blocks), mtl.Size.of(32, c.heads / c.kv_heads, 1));
            if (blocks > 1) {
                e.setPipeline(m.pipe(.merge_vec));
                e.setBuffer(pm_buf, 0, 0);
                e.setBuffer(pl_buf, 0, 1);
                e.setBuffer(po_buf, 0, 2);
                e.setValue(va, 3);
                e.setBuffer(o2_buf, 0, 4);
                e.dispatchGroups(mtl.Size.of(c.heads, rows, 1), mtl.Size.of(32, 1, 1));
            }
            e.end();
            cb.commit();
            cb.wait();
            try testing.expect(cb.failure() == null);
            try testing.expectEqualSlices(u16, o1_buf.slice(u16, rows * qd), o2_buf.slice(u16, rows * qd));
        }
        std.debug.print("[dory-metal decode_vec_gqa == decode_vec_gqa_r2 tail-block] 4/4 boundary cases 0-ULP bit-exact\n", .{});
    }

    // Gate C.
    {
        const n_segs: usize = 4;
        const rows_per: usize = 16;
        const total_rows: usize = n_segs * rows_per;
        const sk: u32 = 2;
        const max_kv: usize = 256;
        const qd = c.qDim();
        const kvd = c.kvDim();

        const q_buf = try m.device.buffer(total_rows * qd * 2, mtl.ResourceOptions.shared);
        defer q_buf.deinit();
        const g_sum_buf = try m.device.buffer(@as(usize, sk) * total_rows * qd * 4, mtl.ResourceOptions.shared);
        defer g_sum_buf.deinit();
        const svh_buf = try m.device.buffer(qd * 2, mtl.ResourceOptions.shared);
        defer svh_buf.deinit();
        const sg_buf = try m.device.buffer(qd * 4, mtl.ResourceOptions.shared);
        defer sg_buf.deinit();
        const suh_buf = try m.device.buffer(qd * 2, mtl.ResourceOptions.shared);
        defer suh_buf.deinit();
        const att_buf = try m.device.buffer(total_rows * qd * 2, mtl.ResourceOptions.private);
        defer att_buf.deinit();
        const out_ref = try m.device.buffer(total_rows * qd * 2, mtl.ResourceOptions.shared);
        defer out_ref.deinit();
        const out_fused = try m.device.buffer(total_rows * qd * 2, mtl.ResourceOptions.shared);
        defer out_fused.deinit();
        const pm_buf = try m.device.buffer(c.heads * total_rows * 4, mtl.ResourceOptions.private);
        defer pm_buf.deinit();
        const pl_buf = try m.device.buffer(c.heads * total_rows * 4, mtl.ResourceOptions.private);
        defer pl_buf.deinit();
        const po_buf = try m.device.buffer(c.heads * total_rows * c.head_dim * 4, mtl.ResourceOptions.private);
        defer po_buf.deinit();
        var kv_bufs: [n_segs]mtl.Buffer = undefined;
        const kv_half_elems: usize = max_kv * kvd;
        for (0..n_segs) |si| kv_bufs[si] = try m.device.buffer(kv_half_elems * 2 * 2, mtl.ResourceOptions.shared);
        defer for (kv_bufs) |kb| kb.deinit();

        var prng = std.Random.DefaultPrng.init(0xD2F1_8008);
        const rnd = prng.random();
        for ([_]mtl.Buffer{ q_buf, svh_buf, suh_buf }) |buf| {
            const sl = buf.slice(u16, buf.length() / 2);
            for (sl) |*u| {
                const fv: f32 = (rnd.float(f32) - 0.5) * 0.5;
                const bits: u32 = @bitCast(fv);
                u.* = @truncate((bits +% (0x7FFF + ((bits >> 16) & 1))) >> 16);
            }
        }
        for (kv_bufs) |buf| {
            const sl = buf.slice(u16, buf.length() / 2);
            for (sl) |*u| {
                const fv: f32 = (rnd.float(f32) - 0.5) * 0.5;
                const bits: u32 = @bitCast(fv);
                u.* = @truncate((bits +% (0x7FFF + ((bits >> 16) & 1))) >> 16);
            }
        }
        for (g_sum_buf.slice(f32, g_sum_buf.length() / 4)) |*v| v.* = (rnd.float(f32) - 0.5) * 0.5;
        for (sg_buf.slice(f32, sg_buf.length() / 4)) |*v| v.* = (rnd.float(f32) - 0.5) * 0.5;

        const VecArgs = extern struct {
            rows: u32,
            pos: u32,
            heads: u32,
            groups: u32,
            ring: u32,
            window: u32,
            blocks: u32,
            chunk: u32,
            first: u32,
            scale: f32,
            eps: f32 = 0,
        };
        const GateArgs = extern struct {
            rows: u32,
            width: u32,
            extra: u32 = 0,
            stride: u32 = 0,
            scale: f32 = 0,
            eps: f32 = 1e-6,
        };
        const FusedArgs = extern struct {
            total_rows: u32,
            heads: u32,
            kv_heads: u32,
            window: u32,
            n_segs: u32,
            split_k: u32,
            plane_rows: u32,
            pad: u32 = 0,
            scale: f32,
            eps: f32,
            q_f_off: u64 = 0,
            k_f_off: u64 = 0,
            v_f_off: u64 = 0,
            g_f_off: u64 = 0,
            row_off: [8]u32 = @splat(0),
            rows: [8]u32 = @splat(0),
            pos: [8]u32 = @splat(0),
            ring: [8]u32 = @splat(0),
            chunk: [8]u32 = @splat(0),
            first: [8]u32 = @splat(0),
            v_elem_off: [8]u64 = @splat(0),
        };

        const mode_cases = [_]struct { window: u32, ring: u32, chunk: u32, pos: [n_segs]u32 }{
            .{ .window = 0, .ring = 0, .chunk = 256, .pos = .{ 17, 63, 128, 220 } },
            .{ .window = 128, .ring = 128, .chunk = 256, .pos = .{ 112, 130, 195, 224 } },
        };
        for (mode_cases) |mc| {
            var fa: FusedArgs = .{
                .total_rows = @intCast(total_rows),
                .heads = @intCast(c.heads),
                .kv_heads = @intCast(c.kv_heads),
                .window = mc.window,
                .n_segs = @intCast(n_segs),
                .split_k = sk,
                .plane_rows = @intCast(total_rows),
                .scale = c.factors().attn,
                .eps = 1e-6,
            };
            const cb = m.queue.commandBuffer();
            const e = cb.compute(.serial);
            for (0..n_segs) |si| {
                const first: u32 = if (mc.window == 0) 0 else ((mc.pos[si] + 1) -| mc.window) / mc.chunk;
                fa.row_off[si] = @intCast(si * rows_per);
                fa.rows[si] = @intCast(rows_per);
                fa.pos[si] = mc.pos[si];
                fa.ring[si] = mc.ring;
                fa.chunk[si] = mc.chunk;
                fa.first[si] = first;
                fa.v_elem_off[si] = @intCast(kv_half_elems);
                e.setPipeline(m.pipe(.decode_vec_gqa));
                e.setBuffer(q_buf, si * rows_per * qd * 2, 0);
                e.setBuffer(kv_bufs[si], 0, 1);
                e.setBuffer(kv_bufs[si], kv_half_elems * 2, 2);
                e.setValue(VecArgs{
                    .rows = @intCast(rows_per),
                    .pos = mc.pos[si],
                    .heads = @intCast(c.heads),
                    .groups = @intCast(c.kv_heads),
                    .ring = mc.ring,
                    .window = mc.window,
                    .blocks = 1,
                    .chunk = mc.chunk,
                    .first = first,
                    .scale = c.factors().attn,
                }, 3);
                e.setBuffer(pm_buf, 0, 4);
                e.setBuffer(pl_buf, 0, 5);
                e.setBuffer(po_buf, 0, 6);
                e.setBuffer(att_buf, si * rows_per * qd * 2, 7);
                e.dispatchGroups(mtl.Size.of(c.kv_heads, rows_per, 1), mtl.Size.of(32, c.heads / c.kv_heads, 1));
            }
            e.setPipeline(m.pipe(.exl3_rot_gate_rot));
            e.setBuffer(att_buf, 0, 0);
            e.setBuffer(g_sum_buf, 0, 1);
            e.setBuffer(svh_buf, 0, 2);
            e.setBuffer(sg_buf, 0, 3);
            e.setBuffer(suh_buf, 0, 4);
            e.setValue(GateArgs{ .rows = @intCast(total_rows), .width = @intCast(qd), .extra = sk, .eps = 1e-6 }, 5);
            e.setBuffer(out_ref, 0, 6);
            e.dispatchGroups(mtl.Size.of(total_rows, 1, 1), mtl.Size.of(qd / 128 * 32, 1, 1));

            e.setPipeline(m.pipe(.exl3_attn_gate_rot));
            e.setBuffer(q_buf, 0, 0);
            e.setBuffer(g_sum_buf, 0, 1);
            e.setBuffer(svh_buf, 0, 2);
            e.setBuffer(sg_buf, 0, 3);
            e.setBuffer(suh_buf, 0, 4);
            e.setBuffer(out_fused, 0, 5);
            e.setValue(fa, 6);
            for (0..8) |bi| e.setBuffer(kv_bufs[@min(bi, n_segs - 1)], 0, @intCast(7 + bi));
            e.dispatchGroups(mtl.Size.of(total_rows, 1, 1), mtl.Size.of(32, c.heads, 1));
            e.end();
            cb.commit();
            cb.wait();
            try testing.expect(cb.failure() == null);
            try testing.expectEqualSlices(u16, out_ref.slice(u16, total_rows * qd), out_fused.slice(u16, total_rows * qd));
        }
        std.debug.print("[dory-metal tf_dory_exl3_attn_gate_rot (8,192 B TG, 4-seg 64-row full+ring, sk=2)] 0-ULP bit-exact vs unfused\n", .{});
    }
}

test "Dory Metal native Metal prefix snapshot (metal_snap + dflash2) cached==cold 0-ULP parity" {
    const gpa = testing.allocator;
    var c = dh256Config(2);
    c.window = 256;
    c.positions = 4096;
    var rw = try dory.ref.random(gpa, c, dory.ref_fixture.seed + 313);
    defer rw.deinit();
    const m = try dory.Model.fromRef(gpa, c, &rw);
    defer m.deinit();

    const total_len: usize = 640; // > 2 * window (forces sliding ring wrap)
    const split_at: usize = 512;
    const chunk_cap: usize = @min(@as(usize, 512), m.prompt_rows);
    const ids = try gpa.alloc(u32, total_len);
    defer gpa.free(ids);
    for (ids, 0..) |*t, i| t.* = @intCast((i * 41 + 13) % c.vocab);

    // 1. Direct metal_snap save + restore with r1_cascade mirror check: 0-ULP exact logits!
    var sc = try dory.state.Scratch.initWith(m.device, c, chunk_cap, 16, 0, .{ .max_blocks = dory.state.neededBlocks(c, total_len + 32), .multi_stream = false });
    defer sc.deinit();

    const logits_cold = try gpa.alloc(f32, c.vocab);
    defer gpa.free(logits_cold);
    const logits_cached = try gpa.alloc(f32, c.vocab);
    defer gpa.free(logits_cached);
    const scratch_mid = try gpa.alloc(f32, c.vocab);
    defer gpa.free(scratch_mid);

    const feedRange = struct {
        fn run(model: *const dory.Model, cache: *dory.state.Cache, scratch: *dory.state.Scratch, toks: []const u32, start: usize, end: usize, step: usize, force_dec: bool, out_last: []f32) !void {
            var pos: usize = start;
            while (pos < end) {
                const n = @min(step, end - pos);
                try dory.run.forward(model, cache, scratch, toks[pos .. pos + n], pos, false, force_dec, out_last);
                pos += n;
            }
        }
    }.run;

    // Cold path: 0..512 then 512..640 on a fresh cache with different capacity (tests fullSlots decoupling).
    var cache_cold = try dory.state.Cache.initWithR1(m.device, c, m.sched, total_len + 16, m.sliding_ring, true);
    defer cache_cold.deinit();
    try feedRange(m, &cache_cold, &sc, ids, 0, split_at, chunk_cap, false, scratch_mid);
    try feedRange(m, &cache_cold, &sc, ids, split_at, total_len, chunk_cap, false, logits_cold);

    // Cached path: save snapshot at 512 from a smaller-capacity cache, restore into a larger-capacity cache, feed.
    var cache_src = try dory.state.Cache.initWithR1(m.device, c, m.sched, split_at + 16, m.sliding_ring, true);
    defer cache_src.deinit();
    try feedRange(m, &cache_src, &sc, ids, 0, split_at, chunk_cap, false, scratch_mid);
    var sn = try dory.snap.save(gpa, m.device, m.queue, c, m.sched, &cache_src);
    defer sn.deinit();
    try testing.expectEqual(@as(u32, split_at), sn.at);
    try testing.expectEqual(dory.snap.bytes(c, m.sched, split_at), sn.bytes);

    var cache_dst = try dory.state.Cache.initWithR1(m.device, c, m.sched, total_len + 256, m.sliding_ring, true);
    defer cache_dst.deinit();
    try dory.snap.restore(gpa, m.queue, c, m.sched, &sn, &cache_dst);
    try testing.expectEqual(@as(usize, split_at), cache_dst.len);
    try testing.expectEqual(@as(usize, split_at), cache_dst.r1_out_synced);
    try feedRange(m, &cache_dst, &sc, ids, split_at, total_len, chunk_cap, false, logits_cached);

    var bit_diffs: usize = 0;
    var max_abs: f32 = 0;
    for (logits_cold, logits_cached) |a, b| {
        const d = @abs(a - b);
        if (d > max_abs) max_abs = d;
        if (@as(u32, @bitCast(a)) != @as(u32, @bitCast(b))) bit_diffs += 1;
    }
    std.debug.print("[dory-metal metal_snap R=2 wrap] bit_diffs={d}/{d} max_abs={e:.3}\n", .{ bit_diffs, c.vocab, max_abs });
    try testing.expectEqual(@as(usize, 0), bit_diffs);

    // 2. Sliding Split-KV NAX (p0=640, W=256, rows=16) vs force_decode_attn parity check!
    {
        const rows_v: usize = 16;
        const ids_v = try gpa.alloc(u32, total_len + rows_v);
        defer gpa.free(ids_v);
        @memcpy(ids_v[0..total_len], ids);
        for (0..rows_v) |r| ids_v[total_len + r] = @intCast((r * 29 + 7) % c.vocab);
        var c_pa = try dory.state.Cache.init(m.device, c, m.sched, total_len + rows_v + 16, m.sliding_ring);
        defer c_pa.deinit();
        var c_dec = try dory.state.Cache.init(m.device, c, m.sched, total_len + rows_v + 16, m.sliding_ring);
        defer c_dec.deinit();
        try feedRange(m, &c_pa, &sc, ids_v, 0, split_at, chunk_cap, false, scratch_mid);
        try feedRange(m, &c_pa, &sc, ids_v, split_at, total_len, chunk_cap, false, scratch_mid);
        try feedRange(m, &c_dec, &sc, ids_v, 0, split_at, chunk_cap, false, scratch_mid);
        try feedRange(m, &c_dec, &sc, ids_v, split_at, total_len, chunk_cap, false, scratch_mid);
        const log_pa = try gpa.alloc(f32, rows_v * c.vocab);
        defer gpa.free(log_pa);
        const log_dec = try gpa.alloc(f32, rows_v * c.vocab);
        defer gpa.free(log_dec);
        try dory.run.forward(m, &c_pa, &sc, ids_v[total_len..], total_len, true, false, log_pa);
        try dory.run.forward(m, &c_dec, &sc, ids_v[total_len..], total_len, true, true, log_dec);
        var smax: f32 = 0;
        var samm: usize = 0;
        for (0..rows_v) |r| {
            var bp: usize = 0;
            var bd: usize = 0;
            for (0..c.vocab) |v| {
                const a = log_pa[r * c.vocab + v];
                const b = log_dec[r * c.vocab + v];
                const dd = @abs(a - b);
                if (dd > smax) smax = dd;
                if (a > log_pa[r * c.vocab + bp]) bp = v;
                if (b > log_dec[r * c.vocab + bd]) bd = v;
            }
            if (bp != bd) samm += 1;
        }
        std.debug.print("[dory-metal sliding Split-KV p0=640 W=256 rows=16] max_abs_vs_decode={e:.3} argmax_mm={d}/{d}\n", .{ smax, samm, rows_v });
        try testing.expect(smax < 2e-3);
        try testing.expectEqual(@as(usize, 0), samm);
    }
}
