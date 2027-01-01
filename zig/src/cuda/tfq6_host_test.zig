//! Host-only tests for CUDA TFQ dense Col-TP slicing, shared-su groups, MoE EP-in-TP compaction, and bucketing.
const std = @import("std");
const fmt = @import("tfq3_format.zig");
const tfq6 = fmt.tfq6;
const base = @import("tfq6.zig");
const moe = @import("tfq6_moe.zig");

const SimTile = struct { expert: u32, off: u32, nb: u32 };

fn simulateBucketTokens(
    gpa: std.mem.Allocator,
    picks: []const i32,
    rows: u32,
    top_k: u32,
    pick_stride: u32,
    experts: u32,
    tile_bm: u32,
) !struct { tiles: []SimTile, slots: []u32 } {
    const total: usize = @as(usize, rows) * top_k;
    const nbuckets: usize = @as(usize, experts) + 1;
    const cnt = try gpa.alloc(u32, nbuckets);
    defer gpa.free(cnt);
    @memset(cnt, 0);
    for (0..total) |s| {
        const row = s / top_k;
        const slot = s - row * top_k;
        const eid = picks[row * pick_stride + slot];
        const b: usize = if (eid >= 0 and @as(u32, @intCast(eid)) < experts) @intCast(eid) else experts;
        cnt[b] += 1;
    }
    const off = try gpa.alloc(u32, nbuckets);
    defer gpa.free(off);
    var tiles: std.ArrayList(SimTile) = .empty;
    errdefer tiles.deinit(gpa);
    var acc: u32 = 0;
    for (0..nbuckets) |e| {
        off[e] = acc;
        const c = cnt[e];
        const exp_id: u32 = if (e < experts) @intCast(e) else moe.skip_expert_id;
        var m: u32 = 0;
        while (m < c) : (m += tile_bm) {
            try tiles.append(gpa, .{ .expert = exp_id, .off = acc + m, .nb = @min(tile_bm, c - m) });
        }
        acc += c;
    }
    const slots = try gpa.alloc(u32, total);
    errdefer gpa.free(slots);
    for (0..total) |s| {
        const row = s / top_k;
        const slot = s - row * top_k;
        const eid = picks[row * pick_stride + slot];
        const b: usize = if (eid >= 0 and @as(u32, @intCast(eid)) < experts) @intCast(eid) else experts;
        slots[off[b]] = @intCast(s);
        off[b] += 1;
    }
    return .{ .tiles = try tiles.toOwnedSlice(gpa), .slots = slots };
}

fn buildTestMoeShard(
    alloc: std.mem.Allocator,
    num_experts: u32,
    dims: u32,
    inter: u32,
    has_gate: bool,
    share_gu_su: bool,
    seed: u64,
) ![]u8 {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    const per_e: usize = if (has_gate) 3 else 2;
    const total: usize = @as(usize, num_experts) * per_e;
    const sc_gu: usize = @intCast(tfq6.matScales(inter, dims));
    const sc_dn: usize = @intCast(tfq6.matScales(dims, inter));

    const metas = try alloc.alloc(tfq6.Tfp6TensorMeta, total);
    defer alloc.free(metas);
    var scales: std.ArrayList(u16) = .empty;
    defer scales.deinit(alloc);
    var susv: std.ArrayList(u16) = .empty;
    defer susv.deinit(alloc);
    var words: std.ArrayList(u32) = .empty;
    defer words.deinit(alloc);

    const rates = [_]u32{ 3, 5, 8, 9, 11, 12 };
    var mi: usize = 0;
    for (0..num_experts) |e| {
        const Spec = struct { suffix: []const u8, r: u32, c: u32, rate: u32, sc_n: usize, is_up: bool };
        const s3 = [_]Spec{
            .{ .suffix = "gate", .r = inter, .c = dims, .rate = rates[(e + 2) % rates.len], .sc_n = sc_gu, .is_up = false },
            .{ .suffix = "up", .r = inter, .c = dims, .rate = rates[e % rates.len], .sc_n = sc_gu, .is_up = true },
            .{ .suffix = "down", .r = dims, .c = inter, .rate = rates[(e + 1) % rates.len], .sc_n = sc_dn, .is_up = false },
        };
        const s2 = [_]Spec{
            .{ .suffix = "up", .r = inter, .c = dims, .rate = rates[e % rates.len], .sc_n = sc_gu, .is_up = true },
            .{ .suffix = "down", .r = dims, .c = inter, .rate = rates[(e + 1) % rates.len], .sc_n = sc_dn, .is_up = false },
        };
        const specs: []const Spec = if (has_gate) &s3 else &s2;
        var gate_su_off: u32 = 0;
        for (specs) |sp| {
            const wc: usize = @intCast(try tfq6.tensorU32Words(sp.r, sp.c, sp.rate));
            const w_off: u64 = words.items.len;
            try words.ensureUnusedCapacity(alloc, wc);
            for (0..wc) |_| words.appendAssumeCapacity(rng.int(u32));
            const sc_off: u32 = @intCast(scales.items.len);
            try scales.ensureUnusedCapacity(alloc, sp.sc_n);
            for (0..sp.sc_n) |_| scales.appendAssumeCapacity(@bitCast(@as(f16, @floatCast(0.05 + rng.float(f32) * 0.1))));
            const su_off: u32 = if (has_gate and share_gu_su and sp.is_up) gate_su_off else blk: {
                const off: u32 = @intCast(susv.items.len);
                try susv.ensureUnusedCapacity(alloc, sp.c);
                for (0..sp.c) |_| susv.appendAssumeCapacity(@bitCast(@as(f16, @floatCast(0.75 + rng.float(f32) * 0.5))));
                if (has_gate and std.mem.eql(u8, sp.suffix, "gate")) gate_su_off = off;
                break :blk off;
            };
            const sv_off: u32 = @intCast(susv.items.len);
            try susv.ensureUnusedCapacity(alloc, sp.r);
            for (0..sp.r) |_| susv.appendAssumeCapacity(@bitCast(@as(f16, @floatCast(0.75 + rng.float(f32) * 0.5))));

            var m = std.mem.zeroes(tfq6.Tfp6TensorMeta);
            _ = std.fmt.bufPrint(&m.name, "e{d:0>3}.{s}", .{ e, sp.suffix }) catch unreachable;
            m.r = sp.r;
            m.c = sp.c;
            m.orig_r = sp.r;
            m.orig_c = sp.c;
            m.rate_x2 = sp.rate;
            m.flags = tfq6.flag_has_su | tfq6.flag_has_sv | tfq6.flag_a8_hadamard;
            m.sc_off = sc_off;
            m.su_off = su_off;
            m.sv_off = sv_off;
            m.word_off = w_off;
            m.word_count = wc;
            m.weight_xxh64 = std.hash.XxHash64.hash(0, std.mem.sliceAsBytes(words.items[@intCast(w_off)..][0..wc]));
            metas[mi] = m;
            mi += 1;
        }
    }

    const off_meta: u64 = 64;
    const off_scales: u64 = tfq6.alignUp16k(off_meta + @as(u64, total) * 128);
    const off_su_sv: u64 = tfq6.alignUp16k(off_scales + @as(u64, scales.items.len) * 2);
    const off_weights: u64 = tfq6.alignUp16k(off_su_sv + @as(u64, susv.items.len) * 2);
    const size: usize = @intCast(tfq6.alignUp16k(off_weights + @as(u64, words.items.len) * 4));
    const buf = try alloc.alloc(u8, size);
    @memset(buf, 0);
    const hdr: tfq6.Tfp6Header = .{
        .magic = tfq6.magic_tfp6,
        .version = tfq6.format_version,
        .num_tensors = @intCast(total),
        .flags = tfq6.flag_a8_hadamard,
        .off_meta = off_meta,
        .off_scales = off_scales,
        .off_su_sv = off_su_sv,
        .off_weights = off_weights,
        .total_scale_halfs = scales.items.len,
        .total_weight_words = words.items.len,
    };
    @memcpy(buf[0..64], std.mem.asBytes(&hdr));
    @memcpy(buf[@intCast(off_meta)..][0 .. total * 128], std.mem.sliceAsBytes(metas));
    @memcpy(buf[@intCast(off_scales)..][0 .. scales.items.len * 2], std.mem.sliceAsBytes(scales.items));
    @memcpy(buf[@intCast(off_su_sv)..][0 .. susv.items.len * 2], std.mem.sliceAsBytes(susv.items));
    @memcpy(buf[@intCast(off_weights)..][0 .. words.items.len * 4], std.mem.sliceAsBytes(words.items));
    return buf;
}

test "CUDA TFQ v6: DenseWeight.sliceRows across all 10 rates, mixed, Split-K, and runGroupA8 checks" {
    for (3..13) |r2| {
        const w: base.DenseWeight = .{
            .words = 0x100000,
            .scales = 0x200000,
            .su = 0x400000,
            .sv = 0x500000,
            .n = 512,
            .k = 256,
            .rate_x2 = @intCast(r2),
            .flags = tfq6.flag_a8_hadamard,
        };
        const s = try w.sliceRows(256, 256);
        const blk_words: u64 = 256 * @as(u64, @intCast(r2));
        try std.testing.expectEqual(@as(u64, 0x100000 + 2 * 2 * blk_words * 4), s.words);
        try std.testing.expectEqual(@as(u64, 0x200000 + 2 * 2 * 2), s.scales);
        try std.testing.expectEqual(@as(u64, 0x400000), s.su);
        try std.testing.expectEqual(@as(u64, 0x500000 + 256 * 2), s.sv);
        try std.testing.expect(s.prefersA8());
        try std.testing.expectError(error.UnalignedTpShard, w.sliceRows(64, 128));
    }

    const wm: base.DenseWeight = .{
        .words = 0x100000,
        .scales = 0x200000,
        .su = 0x400000,
        .sv = 0x500000,
        .rowblk_rates = 0x600000,
        .rowblk_word_offs = 0x601000,
        .n = 512,
        .k = 256,
        .rate_x2 = 0,
    };
    const sm = try wm.sliceRows(256, 256);
    try std.testing.expect(sm.isMixed());
    try std.testing.expectEqual(@as(u64, 0x600000 + 2), sm.rowblk_rates);
    try std.testing.expectEqual(@as(u64, 0x601000 + 2 * 8), sm.rowblk_word_offs);
    try std.testing.expectEqual(@as(u32, 4), base.pickSplitK(4096, 14336, 1));
    try std.testing.expectEqual(@as(u32, 1), base.pickSplitK(14336, 4096, 8));

    const g_ok = [_]base.GroupProj{
        .{ .w = wm, .out = 0x700000, .ldo = 512 },
        .{ .w = sm, .out = 0x800000, .ldo = 256 },
    };
    const sh = try base.validateSharedGroup(&g_ok);
    try std.testing.expectEqual(@as(u32, 256), sh.k);
    try std.testing.expectEqual(@as(u64, 0x400000), sh.su);

    var bad_su = sm;
    bad_su.su = 0x400080;
    try std.testing.expectError(error.IncompatibleSharedSuGroup, base.validateSharedGroup(&.{
        .{ .w = wm, .out = 0x700000, .ldo = 512 },
        .{ .w = bad_su, .out = 0x800000, .ldo = 256 },
    }));
}

test "CUDA TFQ v6: MoE EP-in-TP compaction preserves shared su_off and exact CPU A16/A8 math" {
    const gpa = std.testing.allocator;
    const total_experts: u32 = 6;
    const dims: u32 = 128;
    const inter: u32 = 128;
    var prng = std.Random.DefaultPrng.init(0x7F666002);
    const rng = prng.random();
    var x: [dims]f32 = undefined;
    for (&x) |*v| v.* = rng.float(f32) * 2.0 - 1.0;

    for ([_]bool{ true, false }) |has_gate| {
        const raw = try buildTestMoeShard(gpa, total_experts, dims, inter, has_gate, true, if (has_gate) 0xA1 else 0xB2);
        defer gpa.free(raw);
        const parsed = try tfq6.validateTfp6Shard(raw);
        const full_metas = try moe.buildMoeMetas(gpa, parsed, total_experts, dims, inter, 0, total_experts);
        defer gpa.free(full_metas);
        try std.testing.expectEqual(has_gate, try moe.shardHasGate(parsed, total_experts));

        for ([_]usize{ 1, 2, 3 }) |world| {
            for (0..world) |rank| {
                const part = try moe.expertSlice(total_experts, world, rank);
                var sl = try moe.compactMoeSlice(gpa, parsed, total_experts, dims, inter, @intCast(part.first), @intCast(part.count));
                defer sl.deinit(gpa);
                try std.testing.expectEqual(has_gate, sl.has_gate);
                try std.testing.expect(sl.prefers_a8);

                const cw = std.mem.bytesAsSlice(u32, sl.words);
                const csc = std.mem.bytesAsSlice(u16, sl.scales);
                const csusv = std.mem.bytesAsSlice(u16, sl.su_sv);
                for (0..part.count) |li| {
                    const ge = part.first + li;
                    if (has_gate) try std.testing.expectEqual(sl.metas[li].gate_su_off, sl.metas[li].up_su_off);
                    var y_full: [inter]f64 = undefined;
                    var y_comp: [inter]f64 = undefined;
                    const fm = full_metas[ge];
                    const cm = sl.metas[li];
                    const uwc: usize = @intCast(try tfq6.tensorU32Words(inter, dims, fm.up_rate_x2));
                    const usc: usize = @intCast(tfq6.matScales(inter, dims));
                    try tfq6.matvecRef(parsed.weights[@intCast(fm.up_word_off)..][0..uwc], parsed.scales[fm.up_sc_off..][0..usc], inter, dims, fm.up_rate_x2, parsed.su_sv[fm.up_su_off..][0..dims], parsed.su_sv[fm.up_sv_off..][0..inter], &x, true, &y_full);
                    try tfq6.matvecRef(cw[@intCast(cm.up_word_off)..][0..uwc], csc[cm.up_sc_off..][0..usc], inter, dims, cm.up_rate_x2, csusv[cm.up_su_off..][0..dims], csusv[cm.up_sv_off..][0..inter], &x, true, &y_comp);
                    for (0..inter) |i| try std.testing.expectEqual(y_full[i], y_comp[i]);
                }
            }
        }
    }
}

test "CUDA TFQ v6: MoE width cuts keep gate and up rows exactly, and down's rank parts sum to the whole" {
    const gpa = std.testing.allocator;
    const width = @import("tfq6_moe_width.zig");
    const experts: u32 = 3;
    const dims: u32 = 256;
    const inter: u32 = 384;
    var prng = std.Random.DefaultPrng.init(0x7F666003);
    const rng = prng.random();
    var x: [dims]f32 = undefined;
    for (&x) |*v| v.* = rng.float(f32) * 2.0 - 1.0;
    var h: [inter]f32 = undefined;
    for (&h) |*v| v.* = rng.float(f32) * 2.0 - 1.0;
    const raw = try buildTestMoeShard(gpa, experts, dims, inter, true, true, 0xC3);
    defer gpa.free(raw);
    const p = try tfq6.validateTfp6Shard(raw);
    const full = try moe.buildMoeMetas(gpa, p, experts, dims, inter, 0, experts);
    defer gpa.free(full);
    const Span = struct { lo: u32, len: u32 };
    const cuts = [_][]const Span{ &.{ .{ .lo = 0, .len = 128 }, .{ .lo = 128, .len = 128 }, .{ .lo = 256, .len = 128 } }, &.{ .{ .lo = 0, .len = 256 }, .{ .lo = 256, .len = 128 } } };
    for ([_]bool{ false, true }) |a8| for (cuts) |cut| for (full, 0..) |fm, e| {
        var gate: [inter]f64 = undefined;
        var up: [inter]f64 = undefined;
        var down: [dims]f64 = undefined;
        const gu_w: usize = @intCast(try tfq6.tensorU32Words(inter, dims, fm.gate_rate_x2));
        const up_w: usize = @intCast(try tfq6.tensorU32Words(inter, dims, fm.up_rate_x2));
        const dn_w: usize = @intCast(try tfq6.tensorU32Words(dims, inter, fm.down_rate_x2));
        const gu_s: usize = @intCast(tfq6.matScales(inter, dims));
        try tfq6.matvecRef(p.weights[@intCast(fm.gate_word_off)..][0..gu_w], p.scales[fm.gate_sc_off..][0..gu_s], inter, dims, fm.gate_rate_x2, p.su_sv[fm.gate_su_off..][0..dims], p.su_sv[fm.gate_sv_off..][0..inter], &x, a8, &gate);
        try tfq6.matvecRef(p.weights[@intCast(fm.up_word_off)..][0..up_w], p.scales[fm.up_sc_off..][0..gu_s], inter, dims, fm.up_rate_x2, p.su_sv[fm.up_su_off..][0..dims], p.su_sv[fm.up_sv_off..][0..inter], &x, a8, &up);
        try tfq6.matvecRef(p.weights[@intCast(fm.down_word_off)..][0..dn_w], p.scales[fm.down_sc_off..][0..gu_s], dims, inter, fm.down_rate_x2, p.su_sv[fm.down_su_off..][0..inter], p.su_sv[fm.down_sv_off..][0..dims], &h, a8, &down);
        var sum: [dims]f64 = @splat(0.0);
        for (cut) |s| {
            var c = try width.compact(gpa, p, width.Held{ .shard = p }, 1, experts, dims, inter, s.lo, s.len);
            defer c.deinit(gpa);
            const cw = std.mem.bytesAsSlice(u32, c.words);
            const cs = std.mem.bytesAsSlice(u16, c.scales);
            const cv = std.mem.bytesAsSlice(u16, c.su_sv);
            const cm = c.metas[e];
            try std.testing.expectEqual(cm.gate_su_off, cm.up_su_off);
            const n: usize = s.len;
            const sc: usize = @intCast(tfq6.matScales(s.len, dims));
            var y: [inter]f64 = undefined;
            try tfq6.matvecRef(cw[@intCast(cm.gate_word_off)..], cs[cm.gate_sc_off..][0..sc], s.len, dims, cm.gate_rate_x2, cv[cm.gate_su_off..][0..dims], cv[cm.gate_sv_off..][0..n], &x, a8, y[0..n]);
            for (0..n) |i| try std.testing.expectEqual(gate[s.lo + i], y[i]);
            try tfq6.matvecRef(cw[@intCast(cm.up_word_off)..], cs[cm.up_sc_off..][0..sc], s.len, dims, cm.up_rate_x2, cv[cm.up_su_off..][0..dims], cv[cm.up_sv_off..][0..n], &x, a8, y[0..n]);
            for (0..n) |i| try std.testing.expectEqual(up[s.lo + i], y[i]);
            var part: [dims]f64 = undefined;
            try tfq6.matvecRef(cw[@intCast(cm.down_word_off)..], cs[cm.down_sc_off..][0..sc], dims, s.len, cm.down_rate_x2, cv[cm.down_su_off..][0..n], cv[cm.down_sv_off..][0..dims], h[s.lo..][0..n], a8, &part);
            for (&sum, part) |*a, b| a.* += b;
        }
        for (down, sum) |want, got| try std.testing.expectApproxEqAbs(want, got, 1e-9 * (1.0 + @abs(want)));
    };
    // off the 128 grid, past the width, or empty: refused
    for ([_]Span{ .{ .lo = 64, .len = 128 }, .{ .lo = 256, .len = 256 }, .{ .lo = 0, .len = 0 }, .{ .lo = 0, .len = 192 } }) |s|
        try std.testing.expectError(error.InvalidTfq6Geometry, width.compact(gpa, p, width.Held{ .shard = p }, 1, experts, dims, inter, s.lo, s.len));
}

test "CUDA TFQ v6: a width cut reads each tensor once, on one thread or many, and refuses words that changed" {
    const gpa = std.testing.allocator;
    const width = @import("tfq6_moe_width.zig");
    const raw = try buildTestMoeShard(gpa, 5, 256, 384, true, true, 0xC4);
    defer gpa.free(raw);
    const p = try tfq6.validateTfp6Shard(raw);
    const Counted = struct {
        shard: tfq6.Tfp6Shard,
        seen: *[15]std.atomic.Value(u32),
        lost: usize = 15, // a tensor whose read fails

        pub fn room(_: @This(), bytes: usize) usize {
            return bytes + 1;
        }

        pub fn words(c: @This(), buf: []align(std.heap.page_size_min) u8, m: *align(1) const tfq6.Tfp6TensorMeta) ![]const u8 {
            for (c.shard.metas, c.seen, 0..) |*other, *n, i| if (other == m) {
                _ = n.fetchAdd(1, .monotonic);
                if (i == c.lost) return error.ReadFailed;
            };
            const from = std.mem.sliceAsBytes(c.shard.tensorWords(m));
            @memset(buf, 0xAA); // no reader's room is another's
            @memcpy(buf[1..][0..from.len], from);
            return buf[1..][0..from.len];
        }
    };
    var one = try width.compact(gpa, p, width.Held{ .shard = p }, 1, 5, 256, 384, 128, 256);
    defer one.deinit(gpa);
    for ([_]usize{ 0, 1, 3, 8, 99 }) |readers| {
        var seen: [15]std.atomic.Value(u32) = @splat(.init(0));
        var many = try width.compact(gpa, p, Counted{ .shard = p, .seen = &seen }, readers, 5, 256, 384, 128, 256);
        defer many.deinit(gpa);
        try std.testing.expectEqualSlices(u8, one.words, many.words);
        try std.testing.expectEqualSlices(u8, one.scales, many.scales);
        try std.testing.expectEqualSlices(u8, one.su_sv, many.su_sv);
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(one.metas), std.mem.sliceAsBytes(many.metas));
        for (&seen) |*n| try std.testing.expectEqual(@as(u32, 1), n.load(.monotonic));
        for (0..15) |lost| try std.testing.expectError(error.ReadFailed, width.compact(gpa, p, Counted{ .shard = p, .seen = &seen, .lost = lost }, readers, 5, 256, 384, 128, 256));
    }
    // a changed byte in any tensor, in the rank's cut or out of it, and in those of an expert the layer does not take
    for (p.metas) |*m| for ([_]u64{ 0, m.word_count * 4 - 1 }) |b| {
        const at: usize = @intCast(p.header.off_weights + m.word_off * 4 + b);
        raw[at] ^= 1;
        defer raw[at] ^= 1;
        for ([_]usize{ 1, 8 }) |readers| for ([_]u32{ 4, 5 }) |experts|
            try std.testing.expectError(error.Tfq6ChecksumMismatch, width.compact(gpa, p, width.Held{ .shard = p }, readers, experts, 256, 384, 128, 256));
    };
}

test "CUDA TFQ v6: MoE bucketing geometry, maxTiles bound, and EP-in-TP sentinel permutation" {
    const gpa = std.testing.allocator;
    try std.testing.expectEqual(@as(u32, 8), moe.pickTileBm(4, 8, 128));
    try std.testing.expectEqual(@as(u32, 8), moe.pickTileBm(8, 8, 192));
    try std.testing.expectEqual(@as(u32, 16), moe.pickTileBm(16, 8, 192));
    try std.testing.expectEqual(@as(u32, 16), moe.pickTileBm(256, 8, 128));
    try std.testing.expectEqual(@as(usize, 4096 * 20), try moe.batchScratchBytes(4096));
    try std.testing.expect(moe.ergoSplitScratchCapRows(8 << 20, 4608, 2304, 8) >= 16);

    var prng = std.Random.DefaultPrng.init(0x7F666003);
    const rng = prng.random();
    const cases = [_]struct { rows: u32, top_k: u32, experts: u32, bm: u32 }{
        .{ .rows = 1, .top_k = 8, .experts = 64, .bm = 8 },
        .{ .rows = 4, .top_k = 8, .experts = 128, .bm = 8 },
        .{ .rows = 8, .top_k = 8, .experts = 192, .bm = 8 },
        .{ .rows = 16, .top_k = 8, .experts = 192, .bm = 16 },
        .{ .rows = 256, .top_k = 8, .experts = 128, .bm = 16 },
    };
    for (cases) |c| {
        const picks = try gpa.alloc(i32, @as(usize, c.rows) * c.top_k);
        defer gpa.free(picks);
        for (picks) |*p| {
            const r = rng.uintLessThan(u32, c.experts + 16);
            p.* = if (r < c.experts) @intCast(r) else -1;
        }
        const res = try simulateBucketTokens(gpa, picks, c.rows, c.top_k, c.top_k, c.experts, c.bm);
        defer gpa.free(res.tiles);
        defer gpa.free(res.slots);
        const bound = try moe.maxTiles(c.rows, c.top_k, c.experts, c.bm);
        try std.testing.expect(res.tiles.len <= bound);

        const seen = try gpa.alloc(bool, picks.len);
        defer gpa.free(seen);
        @memset(seen, false);
        for (res.tiles) |tl| {
            try std.testing.expect(tl.nb >= 1 and tl.nb <= c.bm);
            for (0..tl.nb) |j| {
                const s = res.slots[tl.off + j];
                try std.testing.expect(!seen[s]);
                seen[s] = true;
                const eid = picks[s];
                if (tl.expert == moe.skip_expert_id) {
                    try std.testing.expect(eid < 0 or @as(u32, @intCast(eid)) >= c.experts);
                } else {
                    try std.testing.expectEqual(@as(i32, @intCast(tl.expert)), eid);
                }
            }
        }
        for (seen) |ok| try std.testing.expect(ok);
    }
}

test "CUDA TFQ v6: compaction refuses mixed checkpoint flags before EP slicing" {
    const gpa = std.testing.allocator;
    const raw = try buildTestMoeShard(gpa, 2, 128, 128, true, true, 0xA806);
    defer gpa.free(raw);
    const parsed = try tfq6.validateTfp6Shard(raw);
    const start: usize = @intCast(parsed.header.off_meta);
    const metas = std.mem.bytesAsSlice(tfq6.Tfp6TensorMeta, raw[start..][0 .. parsed.metas.len * @sizeOf(tfq6.Tfp6TensorMeta)]);
    for (metas) |*m| m.flags &= ~tfq6.flag_a8_hadamard;
    var a16 = try moe.compactMoeSlice(gpa, parsed, 2, 128, 128, 0, 1);
    defer a16.deinit(gpa);
    try std.testing.expect(!a16.prefers_a8);
    for (metas) |*m| m.flags |= tfq6.flag_a8_hadamard;
    var a8 = try moe.compactMoeSlice(gpa, parsed, 2, 128, 128, 0, 1);
    defer a8.deinit(gpa);
    try std.testing.expect(a8.prefers_a8);
    for (metas) |*m| {
        m.flags &= ~tfq6.flag_a8_hadamard;
        try std.testing.expectError(error.Tfq6MixedA8Group, moe.compactMoeSlice(gpa, parsed, 2, 128, 128, 0, 1));
        m.flags |= tfq6.flag_a8_hadamard;
    }
    const policy = @import("tfq6_flags.zig");
    try policy.validateMoeBackend("moe_L07.tffp6", parsed.metas, true, true, 2);
    try policy.validateMoeBackend("moe_L07.tffp6", parsed.metas, false, false, 2);
    try std.testing.expectError(error.Tfq6A8MoeUnsupported, policy.validateMoeBackend("moe_L07.tffp6", parsed.metas, true, false, 2));
}

test "CUDA TFQ v6: shared-input load validation accepts uniform A8 and A16" {
    const policy = @import("tfq6_flags.zig");
    var a: base.DenseWeight = .{ .words = 0x100000, .scales = 0x200000, .su = 0x300000, .n = 128, .k = 128, .rate_x2 = 6 };
    const aname = "layers.7.self_attn.q_proj";
    @memcpy(a.name[0..aname.len], aname);
    var b = a;
    const bname = "layers.7.self_attn.k_proj";
    @memcpy(b.name[0..bname.len], bname);
    var group = [_]base.GroupProj{ .{ .w = a, .out = 0x400000, .ldo = 128 }, .{ .w = b, .out = 0x500000, .ldo = 128 } };
    _ = try base.validateSharedGroup(&group);
    try std.testing.expect(!try policy.uniformProjections(&group));
    for (&group) |*p| p.w.flags = tfq6.flag_a8_hadamard;
    _ = try base.validateSharedGroup(&group);
    try std.testing.expect(try policy.uniformProjections(&group));
    group[1].w.flags = 0;
    try std.testing.expectError(error.Tfq6MixedA8Group, base.validateSharedGroup(&group));
    group[1].w.flags = tfq6.flag_a8_hadamard;
    const sliced = try group[1].w.sliceRows(0, 128);
    try std.testing.expect(sliced.prefersA8());
    try std.testing.expectEqualSlices(u8, &group[1].w.name, &sliced.name);
    var metas: [2]tfq6.Tfp6TensorMeta = @splat(std.mem.zeroes(tfq6.Tfp6TensorMeta));
    @memcpy(metas[0].name[0..aname.len], aname);
    @memcpy(metas[1].name[0..bname.len], bname);
    for (&metas) |*m| {
        m.c = 128;
        m.flags = tfq6.flag_has_su;
    }
    try policy.validateDenseMetas("dense_L07.tffp6", &metas);
    for (&metas) |*m| m.flags |= tfq6.flag_a8_hadamard;
    try policy.validateDenseMetas("dense_L07.tffp6", &metas);
    metas[1].flags &= ~tfq6.flag_a8_hadamard;
    try std.testing.expectError(error.Tfq6MixedA8Group, policy.validateDenseMetas("dense_L07.tffp6", &metas));
}

test "CUDA TFQ v6: launches refuse a padded fused norm and chunk strides that misalign later chunks" {
    const scratch: @import("memory.zig").DeviceBuffer = .{ .d = undefined, .ptr = 0x100000, .len = 1 << 12 };
    // the refusals come before any launch, so no module or stream is read
    var k: base.Kernels = undefined;
    k.x_i8 = scratch;
    k.x_i8_elems = 256; // one row of k = 256 per chunk
    k.x_sc = scratch;
    k.x_sc_floats = 2;
    k.moe_batch = null;
    const w: base.DenseWeight = .{ .words = 0x200000, .scales = 0x300000, .su = 0x400000, .n = 128, .k = 256, .orig_k = 250, .rate_x2 = 9, .flags = tfq6.flag_a8_hadamard };
    var one = [_]base.GroupProj{.{ .w = w, .out = 0x500000, .ldo = 128 }};
    try std.testing.expectError(error.Tfq6PaddedNormUnsupported, k.runGroupA8(undefined, &one, 0x600000, 256, 1, 0x700000, 1e-6, false, true, false));
    try std.testing.expectError(error.Tfq6UnalignedChunkStride, k.runGroupA8(undefined, &one, 0x600000, 250, 2, 0, 0, false, false, false));
    one[0].ldo = 130;
    try std.testing.expectError(error.Tfq6UnalignedChunkStride, k.runGroupA8(undefined, &one, 0x600000, 256, 2, 0, 0, false, false, false));

    const l: moe.MoeLayer = .{ .words = 0x200000, .scales = 0x300000, .su_sv = 0x400000, .metas = 0x800000, .dims = 128, .inter = 128, .experts = 4 };
    const act: @import("tfq6_moe_launch.zig").ActivationWorkspace = .{ .ptr = 0x900000, .elements = 2 * 128, .fp32 = false }; // one row of top 2
    try std.testing.expectError(error.Tfq6UnalignedChunkStride, moe.launchMoe(&k, undefined, l, 0x600000, 130, 0xA00000, 2, 0xB00000, 2, 2, 2, .swiglu_plain, 0, 0, false, false, act));
}

test "CUDA TFQ v6: MoE metadata refuses padded projections, which the MoE kernels do not bound" {
    const gpa = std.testing.allocator;
    const raw = try buildTestMoeShard(gpa, 2, 128, 128, true, true, 0xA807);
    defer gpa.free(raw);
    const parsed = try tfq6.validateTfp6Shard(raw);
    gpa.free(try moe.buildMoeMetas(gpa, parsed, 2, 128, 128, 0, 2));
    const start: usize = @intCast(parsed.header.off_meta);
    const metas = std.mem.bytesAsSlice(tfq6.Tfp6TensorMeta, raw[start..][0 .. parsed.metas.len * @sizeOf(tfq6.Tfp6TensorMeta)]);
    for (metas) |*m| for ([_]bool{ true, false }) |rows| {
        if (rows) m.orig_r = m.r - 1 else m.orig_c = m.c - 1;
        try std.testing.expectError(error.InvalidTfq6Geometry, moe.buildMoeMetas(gpa, parsed, 2, 128, 128, 0, 2));
        m.orig_r = m.r;
        m.orig_c = m.c;
    };
}

test "CUDA TFQ v6: the dense shard store is compiled with the host checks" {
    // Zig compiles only what is referenced
    std.testing.refAllDecls(@import("tfq6_store.zig").Tfp6Store);
}

test "CUDA TFQ v6: a folder's dense shards are read through links, experts' ones passed over, anything but a file refused" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(dir);
    const Store = @import("tfq6_store.zig").Tfp6Store;
    const d: @import("driver.zig").Driver = .{ .lib = undefined, .api = undefined }; // no shard here reaches the device
    try tmp.dir.writeFile(t.io, .{ .sub_path = "moe_L01.tffp6", .data = "not a shard" });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "blob", .data = "not a shard" });
    var none = try Store.loadDir(t.allocator, t.io, &d, dir);
    defer none.deinit();
    try t.expectEqual(0, none.tensors.count());
    try tmp.dir.createDirPath(t.io, "a.tffp6");
    try t.expectError(error.InvalidTfq6Shard, Store.loadDir(t.allocator, t.io, &d, dir));
    try tmp.dir.deleteDir(t.io, "a.tffp6");
    try tmp.dir.writeFile(t.io, .{ .sub_path = "a.tffp6", .data = "" });
    try t.expectError(error.InvalidTfq6Shard, Store.loadDir(t.allocator, t.io, &d, dir));
    try tmp.dir.deleteFile(t.io, "a.tffp6");
    tmp.dir.symLink(t.io, "blob", "b.tffp6", .{}) catch return error.SkipZigTest;
    try t.expectError(error.InvalidTfq6Shard, Store.loadDir(t.allocator, t.io, &d, dir)); // read, and no shard
}

test "CUDA TFQ v6: a Col-TP slice keeps a padded last block's checkpoint rows, and no rows take no Split-K" {
    const w: base.DenseWeight = .{ .words = 0x100000, .scales = 0x200000, .n = 512, .k = 256, .orig_n = 500, .rate_x2 = 9 };
    try std.testing.expectEqual(@as(u32, 128), (try w.sliceRows(256, 128)).effN());
    try std.testing.expectEqual(@as(u32, 116), (try w.sliceRows(384, 128)).effN());
    try std.testing.expectEqual(@as(u32, 244), (try w.sliceRows(256, 256)).effN());
    var full = w;
    full.orig_n = 0;
    try std.testing.expectEqual(@as(u32, 128), (try full.sliceRows(384, 128)).effN());
    try std.testing.expectEqual(@as(u32, 1), base.pickSplitK(4096, 14336, 0));
}

test {
    _ = @import("tfq6_smem_dedup_test.zig");
    _ = @import("tfq6_moe_tile_test.zig");
    _ = @import("tfq6_project.zig");
    _ = @import("tfq6_f16.zig");
    _ = @import("tfq6_moe_f16.zig");
    _ = @import("tfq6_splitk_test.zig");
}
