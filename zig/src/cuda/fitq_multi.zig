//! Multi-sign / multi-input rot_256_8 coalesced dense dispatcher (up to 4 x slots, 1 producer + 1-3 decode launches).
const std = @import("std");
const Driver = @import("driver.zig").Driver;
const Stream = @import("stream.zig").Stream;
const DeviceBuffer = @import("memory.zig").DeviceBuffer;
const host = @import("fitq_plan.zig");
const fitq = @import("fitq.zig");
const fd = @import("fitq_dense.zig");

const Kernels = fitq.Kernels;
const Code = host.Code;
const Seg = host.Seg;

pub const max_slots: usize = 4;
pub const max_launches: usize = 3;

/// One same-code matrix subset inside a 5-matrix Inkling core group.
pub const CodeBatch = struct {
    code: Code = .plain8,
    idx: [5]u8 = undefined,
    len: u8 = 0,
};

/// Partition five Inkling core matrices into at most `max_launches` same-code batches in first-seen order.
pub fn groupInkCoreByCode(codes: [5]Code) host.Error!struct { batches: [max_launches]CodeBatch, n: u8 } {
    var batches: [max_launches]CodeBatch = @splat(.{});
    var n: u8 = 0;
    var done = [_]bool{ false, false, false, false, false };
    for (0..5) |i| {
        if (done[i]) continue;
        if (n >= max_launches) return error.FitqShape;
        var b: CodeBatch = .{ .code = codes[i] };
        for (i..5) |j| {
            if (!done[j] and codes[j] == b.code) {
                done[j] = true;
                b.idx[b.len] = @intCast(j);
                b.len += 1;
            }
        }
        batches[n] = b;
        n += 1;
    }
    return .{ .batches = batches, .n = n };
}

/// Device segment-table scratch bytes reserved for `n_groups` multi-slot groups (up to `max_launches` each).
pub fn segBytes(n_groups: usize) usize {
    return n_groups * max_launches * fd.aligned(host.seg_tab * @sizeOf(Seg));
}

/// One pre-planned multi-slot decode/prompt launch (<= seg_tab segments, each bound to its own x slot).
pub const Launch = struct {
    segs: [host.seg_tab]Seg = undefined,
    wide: [host.seg_tab]Seg = undefined,
    mid: [host.seg_tab]Seg = undefined,
    wide16: [host.seg_tab]Seg = undefined,
    has_wide: bool = false,
    has_mid: bool = false,
    has_wide16: bool = false,
    segs_dev: u64 = 0,
    nseg: u8 = 0,
    blocks: u32 = 0,
    code: Code = .plain8,
    k: u32 = 0,
};

/// One coalesced multi-sign/multi-input projection group (e.g. Inkling core [wq,gate,wr] + [wk,wv] with 4 x slots).
pub const Group = struct {
    rot_base: host.RotMulti256 = .{},
    launches: [max_launches]Launch = undefined,
    n_launches: u8 = 0,
    p4_launch: Launch = undefined,
    has_p4: bool = false,
};

/// Scratch holding 4 rot_256_8 x-slots, split-K scratch, and device segment tables for all multi-sign groups.
pub const Scratch = struct {
    work: ?DeviceBuffer = null,
    x: [max_slots]host.Rows = undefined,
    acc0: u64 = 0,
    cnt0: u64 = 0,
    seg_at: u64 = 0,
    cap: u32 = 0,
    d: u32 = 0,

    pub fn init(drv: *const Driver, cap: u32, d: u32, acc_bytes: usize, cnt_bytes: usize, n_groups: usize) !Scratch {
        var sc: Scratch = .{ .cap = cap, .d = d };
        if (n_groups == 0 or cap == 0 or d == 0) return sc;
        const slot_bytes = fd.aligned(fitq.rowsBytes(cap, d));
        const seg_bytes = segBytes(n_groups);
        const total = max_slots * slot_bytes + acc_bytes + cnt_bytes + seg_bytes;
        const buf = try DeviceBuffer.alloc(drv, @max(total, 256));
        try buf.fill8(0, null);
        sc.work = buf;
        const ldx = host.rowPitch(d);
        for (0..max_slots) |i| {
            const base = buf.ptr + i * slot_bytes;
            sc.x[i] = .{ .xq = base, .ldx = ldx, .amax = base + @as(usize, cap) * ldx, .sum = base + @as(usize, cap) * ldx + @as(usize, cap) * 4 };
        }
        sc.acc0 = buf.ptr + max_slots * slot_bytes;
        sc.cnt0 = sc.acc0 + acc_bytes;
        sc.seg_at = sc.cnt0 + cnt_bytes;
        return sc;
    }

    pub fn deinit(sc: *Scratch) void {
        if (sc.work) |*b| b.free();
        sc.* = undefined;
    }

    fn planLaunch(sc: *Scratch, k: *const Kernels, mats: []const host.Matrix, slots: []const u8, outs: []const u64, ldos: []const u32) !Launch {
        var l: Launch = .{ .nseg = @intCast(mats.len), .code = mats[0].code, .k = mats[0].k, .segs_dev = sc.seg_at };
        var acc = sc.acc0;
        var cnt = sc.cnt0;
        for (mats, slots, outs, ldos, 0..) |m, sl, out, ldo, i| {
            l.segs[i] = try host.segment(m, sc.x[sl], .{ .y = out, .ldo = ldo, .acc = acc, .cnt = cnt });
            acc += fd.aligned(host.accBytes(m.n));
            cnt += fd.aligned(host.countBytes(m.n));
        }
        const p = host.plan(l.segs[0..mats.len], k.sms, 0);
        l.blocks = p.blocks;
        const buf = sc.work.?;
        try buf.upload(sc.seg_at - buf.ptr, std.mem.sliceAsBytes(l.segs[0..mats.len]));
        sc.seg_at += fd.aligned(mats.len * @sizeOf(Seg));
        // Wide split for <= 4 rows when total blocks < 2*sms (e.g. [wk, wv] = 16 blocks -> 10 splits = 160 CTAs).
        if (p.blocks > 0 and p.blocks <= 24) {
            const f: u32 = (2 * k.sms + p.blocks - 1) / p.blocks;
            @memcpy(l.wide[0..mats.len], l.segs[0..mats.len]);
            _ = host.plan(l.wide[0..mats.len], k.sms, f);
            l.has_wide = true;
            for ([_]u32{ 1, 2 }) |ntx| {
                const sh = k.splitShape(l.code, ntx);
                const fw = @min(sh.slots / p.blocks, @as(u32, @intCast(l.segs[0].kt)) / sh.min_kts);
                if (fw > @as(u32, @intCast(l.segs[0].nks))) {
                    if (ntx == 1) {
                        @memcpy(l.mid[0..mats.len], l.segs[0..mats.len]);
                        _ = host.plan(l.mid[0..mats.len], k.sms, fw);
                        l.has_mid = true;
                    } else {
                        @memcpy(l.wide16[0..mats.len], l.segs[0..mats.len]);
                        _ = host.plan(l.wide16[0..mats.len], k.sms, fw);
                        l.has_wide16 = true;
                    }
                }
            }
        }
        return l;
    }

    /// Plan a 5-matrix group: 2-launch + P4 for uniform plain8, or <= 3 same-code launches for mixed-code layers.
    pub fn planInkCore(sc: *Scratch, k: *const Kernels, isigns: [4]u64, l0_mats: [3]host.Matrix, l0_outs: [3]u64, l0_ldos: [3]u32, l1_mats: [2]host.Matrix, l1_outs: [2]u64, l1_ldos: [2]u32) !Group {
        var g: Group = .{ .n_launches = 0 };
        g.rot_base = .{ .isign = isigns, .n = 4, .ldi = @intCast(sc.d), .d = @intCast(sc.d), .ldq = @intCast(host.rowPitch(sc.d)) };
        for (0..4) |i| {
            g.rot_base.xq[i] = sc.x[i].xq;
            g.rot_base.xamax[i] = sc.x[i].amax;
            g.rot_base.xsum[i] = sc.x[i].sum;
        }
        const mats5 = [5]host.Matrix{ l0_mats[0], l0_mats[1], l0_mats[2], l1_mats[0], l1_mats[1] };
        const slots5 = [5]u8{ 0, 1, 1, 2, 3 };
        const outs5 = [5]u64{ l0_outs[0], l0_outs[1], l0_outs[2], l1_outs[0], l1_outs[1] };
        const ldos5 = [5]u32{ l0_ldos[0], l0_ldos[1], l0_ldos[2], l1_ldos[0], l1_ldos[1] };
        var all_plain8 = true;
        for (mats5) |m| if (m.code != .plain8) {
            all_plain8 = false;
            break;
        };
        if (!all_plain8) {
            const grouped = try groupInkCoreByCode(.{ mats5[0].code, mats5[1].code, mats5[2].code, mats5[3].code, mats5[4].code });
            for (grouped.batches[0..grouped.n]) |b| {
                var bm: [5]host.Matrix = undefined;
                var bs: [5]u8 = undefined;
                var bo: [5]u64 = undefined;
                var bl: [5]u32 = undefined;
                for (b.idx[0..b.len], 0..) |idx, k_i| {
                    bm[k_i] = mats5[idx];
                    bs[k_i] = slots5[idx];
                    bo[k_i] = outs5[idx];
                    bl[k_i] = ldos5[idx];
                }
                g.launches[g.n_launches] = try sc.planLaunch(k, bm[0..b.len], bs[0..b.len], bo[0..b.len], bl[0..b.len]);
                g.n_launches += 1;
            }
            return g;
        }
        g.n_launches = 2;
        g.launches[0] = try sc.planLaunch(k, &l0_mats, &.{ 0, 1, 1 }, &l0_outs, &l0_ldos);
        g.launches[1] = try sc.planLaunch(k, &l1_mats, &.{ 2, 3 }, &l1_outs, &l1_ldos);
        if (host.seg_tab >= 5) {
            var l5: Launch = .{ .nseg = 5, .code = mats5[0].code, .k = mats5[0].k };
            var acc = sc.acc0;
            var cnt = sc.cnt0;
            for (mats5, slots5, outs5, ldos5, 0..) |m, sl, out, ldo, i| {
                l5.segs[i] = try host.segment(m, sc.x[sl], .{ .y = out, .ldo = ldo, .acc = acc, .cnt = cnt });
                acc += fd.aligned(host.accBytes(m.n));
                cnt += fd.aligned(host.countBytes(m.n));
            }
            const p = host.plan(l5.segs[0..5], k.sms, 0);
            l5.blocks = p.blocks;
            const kt: u32 = @intCast(l5.segs[0].kt);
            const f: u32 = if (p.blocks > 0) @min((3 * k.sms) / p.blocks, kt / 12) else 1;
            if (f > 1) {
                @memcpy(l5.wide[0..5], l5.segs[0..5]);
                _ = host.plan(l5.wide[0..5], k.sms, f);
                l5.has_wide = true;
            }
            g.p4_launch = l5;
            g.has_p4 = true;
        }
        return g;
    }

    /// Execute `g` with 1 multi-slot rot_256_8 launch followed by its planned decode/prompt launches.
    pub fn run(sc: *const Scratch, s: Stream, k: *const Kernels, g: *const Group, ins: [4]u64, once: ?DeviceBuffer, rows: u32) !void {
        if (rows == 0) return;
        if (rows > sc.cap) return error.FitqShape;
        var rm = g.rot_base;
        rm.in = ins;
        try k.produceMulti256(s, rm, rows);
        for (g.launches[0..g.n_launches]) |*l| try execLaunch(k, s, l, once, rows);
    }
};

/// Execute one pre-planned multi-slot launch, using compact 48.5 KiB IMMA prompt kernels on <= 99 KiB GPUs.
pub fn execLaunch(k: *const Kernels, s: Stream, l: *const Launch, once: ?DeviceBuffer, rows: u32) !void {
    if (rows > fd.decode_chunk_rows) {
        const p4 = fd.p4On();
        if (k.promptFits() or ((fd.preOptOn() or p4) and k.promptCompactFits())) {
            const want_once = fd.onceFits(l.blocks, rows, k.sms) or (p4 and fd.onceCompactFits(l.blocks, rows));
            if (want_once and (k.promptFits() or (p4 and k.promptCompactFits()))) if (once) |tab| {
                if (host.onceBytes(l.blocks, l.k) <= tab.len)
                    return k.promptOnce(s, l.code, l.segs_dev, l.nseg, l.blocks, rows, tab.ptr, l.k);
            };
            if (k.promptCompactFits())
                return k.promptCompact(s, l.code, l.segs_dev, l.nseg, l.blocks, rows);
            if (k.promptFits()) return k.prompt(s, l.code, l.segs_dev, l.nseg, l.blocks, rows);
            if (k.promptCompactFits()) return k.promptCompact(s, l.code, l.segs_dev, l.nseg, l.blocks, rows);
        }
    }
    if (rows > fitq.verify_rows) return decodeChunked(k, s, l.code, l.segs[0..l.nseg], rows);
    const segs = if (rows <= fd.wide_rows and l.has_wide) l.wide[0..l.nseg] else if (rows <= 8 and l.has_mid) l.mid[0..l.nseg] else if (rows <= host.decode_rows and l.has_wide16) l.wide16[0..l.nseg] else l.segs[0..l.nseg];
    try k.decode(s, l.code, segs, rows);
}

/// Chunked decode in <= fitq.verify_rows steps for GPUs without 144 KiB opt-in shared memory.
pub fn decodeChunked(k: *const Kernels, s: Stream, code: Code, base: []const Seg, rows: u32) !void {
    var done: u32 = 0;
    while (done < rows) {
        const take: u32 = @min(rows - done, fitq.verify_rows);
        var segs: [host.seg_tab]Seg = undefined;
        for (base, 0..) |sg, i| {
            var sub = sg;
            sub.xq = sg.xq + @as(u64, done) * @as(u64, @intCast(sg.ldx));
            sub.xamax = sg.xamax + @as(u64, done) * 4;
            sub.xsum = sg.xsum + @as(u64, done) * 4;
            sub.out = sg.out + @as(u64, done) * @as(u64, @intCast(sg.ldo)) * 2;
            segs[i] = sub;
        }
        try k.decode(s, code, segs[0..base.len], take);
        done += take;
    }
}

test "fitq multi: groupInkCoreByCode partitions mixed codes into <= 3 launches and refuses 4+" {
    const t = std.testing;
    const g2 = try groupInkCoreByCode(.{ .t6, .t5, .t6, .plain8, .t5 });
    try t.expectEqual(@as(u8, 3), g2.n);
    try t.expectEqual(Code.t6, g2.batches[0].code);
    try t.expectEqualSlices(u8, &.{ 0, 2 }, g2.batches[0].idx[0..g2.batches[0].len]);
    try t.expectEqual(Code.t5, g2.batches[1].code);
    try t.expectEqualSlices(u8, &.{ 1, 4 }, g2.batches[1].idx[0..g2.batches[1].len]);
    try t.expectEqual(Code.plain8, g2.batches[2].code);
    try t.expectEqualSlices(u8, &.{3}, g2.batches[2].idx[0..g2.batches[2].len]);

    const g1 = try groupInkCoreByCode(.{ .t6, .t6, .t6, .t6, .t6 });
    try t.expectEqual(@as(u8, 1), g1.n);
    try t.expectEqualSlices(u8, &.{ 0, 1, 2, 3, 4 }, g1.batches[0].idx[0..g1.batches[0].len]);

    try t.expectError(error.FitqShape, groupInkCoreByCode(.{ .t4, .t5, .t6, .plain8, .t6 }));

    // Worst-case 3-launch aligned segment allocation must fit inside segBytes(1).
    const worst_3 = 3 * fd.aligned(host.seg_tab * @sizeOf(Seg));
    try t.expect(segBytes(1) >= worst_3);
    try t.expect(segBytes(1) >= fd.aligned(8 * @sizeOf(Seg)));
}

test {
    _ = @import("fitq_multi_plan_test.zig");
}
