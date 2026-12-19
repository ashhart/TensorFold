//! GPU correctness and relative-error tests for EXL3 W4A8 INT8 WMMA (dense, grouped, fused MoE + 257th shared expert).

const std = @import("std");
const core = @import("core");
const rig = @import("rig.zig");
const h = @import("exl3_prefill.zig");
const pre = @import("../launches/exl3_prefill.zig");
const w4a8 = @import("../launches/exl3_w4a8.zig");
const fmt = core.exl3_format;

const Rig = rig.Rig;
const gpa = rig.gpa;
const at = rig.at;

fn relL2(ref: []const f32, got: []const f32) f64 {
    var err_sq: f64 = 0;
    var ref_sq: f64 = 0;
    for (ref, got) |a, b| {
        const d = @as(f64, a) - @as(f64, b);
        err_sq += d * d;
        ref_sq += @as(f64, a) * @as(f64, a);
    }
    return if (ref_sq > 0) @sqrt(err_sq / ref_sq) else @sqrt(err_sq);
}

test "exl3 w4a8 dense & denseGroup match FP16 EXL3 reference within bounded int8/u8 error" {
    const t = try Rig.open(1 << 20);
    defer t.close();
    var rng: rig.Rng = .{ .state = 0xE3B1 };
    const rows: usize = 137;
    const k: usize = 512;
    const n: usize = 256;

    const x = try h.randomBf16(&rng, rows * k);
    defer gpa.free(x);
    const suh = try h.randomHalves(&rng, k);
    defer gpa.free(suh);
    const svh = try h.randomHalves(&rng, n);
    defer gpa.free(svh);
    var dx = try t.upload(x);
    defer dx.free();
    var dsuh = try t.upload(suh);
    defer dsuh.free();
    var dsvh = try t.upload(svh);
    defer dsvh.free();

    var dxh_f16 = try t.alloc(rows * k * 2);
    defer dxh_f16.free();
    var dxq = try t.alloc(rows * k);
    defer dxq.free();
    var dxsc = try t.alloc(rows * (k / 128) * 4);
    defer dxsc.free();
    var dxsm = try t.alloc(rows * (k / 128) * 4);
    defer dxsm.free();
    var dy_f16 = try t.alloc(rows * n * 4);
    defer dy_f16.free();
    var dy_w8 = try t.alloc(rows * n * 4);
    defer dy_w8.free();

    try pre.rotInGroup(&t.on, .{
        .x = at(dx),
        .x_kind = 2,
        .suh = .{ at(dsuh), 0, 0, 0 },
        .xh = .{ at(dxh_f16), 0, 0, 0 },
        .count = 1,
        .m = rows,
        .k = k,
        .m0 = 0,
    }, rows, t.stream.handle);
    try w4a8.rotInGroup(&t.on, .{
        .x = at(dx),
        .x_kind = 2,
        .suh = .{ at(dsuh), 0, 0, 0 },
        .xq = .{ at(dxq), 0, 0, 0 },
        .x_scale = .{ at(dxsc), 0, 0, 0 },
        .x_sum = .{ at(dxsm), 0, 0, 0 },
        .count = 1,
        .m = rows,
        .k = k,
        .m0 = 0,
    }, rows, t.stream.handle);

    for ([_]u32{ 4, 8, 12, 16 }) |halves| {
        const w = fmt.Width{ .halves = @intCast(halves) };
        const tr = try h.randomTrellis(&rng, w, k, n);
        defer gpa.free(tr);
        var dt = try t.upload(tr);
        defer dt.free();
        const st = h.stridesOf(w, k, n, false);

        try pre.dense(&t.on, halves, .{
            .mat = .{ .xh = at(dxh_f16), .t = at(dt), .stride_k = st[0], .stride_nb = st[1], .svh = at(dsvh), .y = at(dy_f16), .y_kind = 0, .n = n },
            .m = rows,
            .k = k,
            .m0 = 0,
            .m_count = rows,
            .nb0 = 0,
        }, n / 128, t.stream.handle);
        try w4a8.dense(&t.on, halves, .{
            .mat = .{ .xq = at(dxq), .x_scale = at(dxsc), .x_sum = at(dxsm), .t = at(dt), .stride_k = st[0], .stride_nb = st[1], .svh = at(dsvh), .y = at(dy_w8), .y_kind = 0, .n = n },
            .m = rows,
            .k = k,
            .m0 = 0,
            .m_count = rows,
            .nb0 = 0,
        }, n / 128, t.stream.handle);
        try t.stream.synchronize();

        const ref = try rig.download(f32, dy_f16);
        defer gpa.free(ref);
        const got = try rig.download(f32, dy_w8);
        defer gpa.free(got);
        const rel = relL2(ref, got);
        std.debug.print("  [W4A8 dense k2={d}] rel_l2 vs FP16 = {d:.5}\n", .{ halves, rel });
        try std.testing.expect(rel < 0.02);
    }
}

test "exl3 w4a8 fused MoE (rot_in + gateup + down + combine + 257th shared) and FP16 fused combine" {
    const t = try Rig.open(1 << 20);
    defer t.close();
    var rng: rig.Rng = .{ .state = 0xE3B2 };
    const rows: usize = 277; // > 256 so dense & folded shared expert exercise both MT=16 (>128) and MT=8 (<=128) paths!
    const routed_e: usize = 16;
    const experts: usize = routed_e + 1; // +1 shared expert folded as the last grouped expert
    const top_k: usize = 5; // 4 routed + 1 shared
    const pairs: usize = rows * top_k;
    const k: usize = 512;
    const n: usize = 256;
    const d: usize = 256;
    const halves: u32 = 8;
    const w = fmt.Width{ .halves = halves };

    const x = try h.randomBf16(&rng, rows * k);
    defer gpa.free(x);
    const pick = try gpa.alloc(i32, pairs);
    defer gpa.free(pick);
    const wts = try gpa.alloc(f32, pairs);
    defer gpa.free(wts);
    for (0..rows) |r| {
        var used: [routed_e]bool = @splat(false);
        var sum: f32 = 0;
        for (0..top_k - 1) |s| {
            var e: usize = @intCast(rng.next() % routed_e);
            while (used[e]) e = (e + 1) % routed_e;
            used[e] = true;
            pick[r * top_k + s] = @intCast(e);
            const wt = @abs(rng.unit()) + 0.1;
            wts[r * top_k + s] = wt;
            sum += wt;
        }
        for (0..top_k - 1) |s| wts[r * top_k + s] /= sum;
        // Last slot is the folded shared expert (index routed_e) with its gate weight.
        pick[r * top_k + (top_k - 1)] = @intCast(routed_e);
        wts[r * top_k + (top_k - 1)] = 0.25;
    }

    const suh_g = try h.randomHalves(&rng, experts * k);
    defer gpa.free(suh_g);
    const suh_u = try h.randomHalves(&rng, experts * k);
    defer gpa.free(suh_u);
    const svh_g = try h.randomHalves(&rng, experts * n);
    defer gpa.free(svh_g);
    const svh_u = try h.randomHalves(&rng, experts * n);
    defer gpa.free(svh_u);
    const suh_d = try h.randomHalves(&rng, experts * n);
    defer gpa.free(suh_d);
    const svh_d = try h.randomHalves(&rng, experts * d);
    defer gpa.free(svh_d);

    const e_gu_words = (k / 16) * (n / 16) * w.tileWords();
    const e_dn_words = (n / 16) * (d / 16) * w.tileWords();
    const tg = try gpa.alloc(i16, experts * e_gu_words);
    defer gpa.free(tg);
    const tu = try gpa.alloc(i16, experts * e_gu_words);
    defer gpa.free(tu);
    const td = try gpa.alloc(i16, experts * e_dn_words);
    defer gpa.free(td);
    for (tg) |*v| v.* = @bitCast(@as(u16, @truncate(rng.next())));
    for (tu) |*v| v.* = @bitCast(@as(u16, @truncate(rng.next())));
    for (td) |*v| v.* = @bitCast(@as(u16, @truncate(rng.next())));

    var dx = try t.upload(x);
    defer dx.free();
    var dpick = try t.upload(pick);
    defer dpick.free();
    var dwts = try t.upload(wts);
    defer dwts.free();
    var dsuhg = try t.upload(suh_g);
    defer dsuhg.free();
    var dsuhu = try t.upload(suh_u);
    defer dsuhu.free();
    var dsvhg = try t.upload(svh_g);
    defer dsvhg.free();
    var dsvhu = try t.upload(svh_u);
    defer dsvhu.free();
    var dsuhd = try t.upload(suh_d);
    defer dsuhd.free();
    var dsvhd = try t.upload(svh_d);
    defer dsvhd.free();
    var dtg = try t.upload(tg);
    defer dtg.free();
    var dtu = try t.upload(tu);
    defer dtu.free();
    var dtd = try t.upload(td);
    defer dtd.free();

    const st_gu = h.stridesOf(w, k, n, false);
    const st_dn = h.stridesOf(w, n, d, false);
    const se_gu: i64 = @intCast(e_gu_words / 2);
    const se_dn: i64 = @intCast(e_dn_words / 2);

    // 1. Exact FP16 unfused reference (scatter + moe_combine)
    const cap128 = pre.moeCapacity(pairs, experts, pre.moe_tile);
    var dmem = try t.alloc(pairs * 4);
    defer dmem.free();
    var ditems = try t.alloc(cap128 * 3 * 4);
    defer ditems.free();
    var dicnt = try t.alloc(4);
    defer dicnt.free();
    var dxg = try t.alloc(pairs * k * 2);
    defer dxg.free();
    var dxu = try t.alloc(pairs * k * 2);
    defer dxu.free();
    var dxd = try t.alloc(pairs * n * 2);
    defer dxd.free();
    var dy = try t.alloc(pairs * d * 4);
    defer dy.free();
    var dout_ref = try t.alloc(rows * d * 4);
    defer dout_ref.free();
    var dout_fc = try t.alloc(rows * d * 4);
    defer dout_fc.free();
    try dout_fc.fill8Async(0, t.stream);

    try pre.moeRoute(&t.on, at(dpick), pairs, experts, pre.moe_tile, at(dmem), at(ditems), at(dicnt), cap128, t.stream.handle);
    try pre.moeRotIn(&t.on, at(dx), 2, at(ditems), at(dicnt), at(dmem), at(dsuhg), at(dsuhu), at(dxg), at(dxu), k, top_k, 0, cap128, t.stream.handle);
    try pre.moeGateUp(&t.on, halves, .{
        .xg = at(dxg),
        .xu = at(dxu),
        .tg_base = at(dtg),
        .tu_base = at(dtu),
        .tg_ptrs = 0,
        .tu_ptrs = 0,
        .stride_e = se_gu,
        .stride_k = st_gu[0],
        .stride_nb = st_gu[1],
        .items = at(ditems),
        .item_count = at(dicnt),
        .svh_g = at(dsvhg),
        .svh_u = at(dsvhu),
        .suh_d = at(dsuhd),
        .xd = at(dxd),
        .k = k,
        .n = n,
        .limit = 0,
        .act_mode = 2,
        .item_start = 0,
    }, cap128, t.stream.handle);
    try pre.moeDown(&t.on, halves, .{
        .xd = at(dxd),
        .td_base = at(dtd),
        .td_ptrs = 0,
        .stride_e = se_dn,
        .stride_k = st_dn[0],
        .stride_nb = st_dn[1],
        .items = at(ditems),
        .item_count = at(dicnt),
        .members = at(dmem),
        .svh_d = at(dsvhd),
        .y = at(dy),
        .y_kind = 0,
        .k = n,
        .d = d,
        .item_start = 0,
    }, cap128, t.stream.handle);
    try pre.moeCombine(&t.on, at(dy), 0, at(dwts), 0, at(dout_ref), 0, rows, top_k, top_k, d, t.stream.handle);

    // 2. FP16 fused combine (atomicAdd directly into dout_fc, zero y[pairs, D], zero moe_combine)
    try pre.moeDown(&t.on, halves, .{
        .xd = at(dxd),
        .td_base = at(dtd),
        .td_ptrs = 0,
        .stride_e = se_dn,
        .stride_k = st_dn[0],
        .stride_nb = st_dn[1],
        .items = at(ditems),
        .item_count = at(dicnt),
        .members = at(dmem),
        .svh_d = at(dsvhd),
        .y = at(dout_fc),
        .wts = at(dwts),
        .y_kind = 0,
        .k = n,
        .d = d,
        .x_div = top_k,
        .item_start = 0,
    }, cap128, t.stream.handle);

    // 3. Verify moeRouteFast is bit-exact with moeRoute, then run full W4A8 MoE pipeline (tile=256, BM=256)
    const cap256 = pre.moeCapacity(pairs, experts, w4a8.moe_tile);
    var dscratch = try t.alloc(w4a8.routeScratchBytes(experts));
    defer dscratch.free();
    var dmem_fast = try t.alloc(pairs * 4);
    defer dmem_fast.free();
    var ditems256 = try t.alloc(cap256 * 3 * 4);
    defer ditems256.free();
    var dicnt256 = try t.alloc(4);
    defer dicnt256.free();
    var dmem_ref256 = try t.alloc(pairs * 4);
    defer dmem_ref256.free();
    var ditems_ref256 = try t.alloc(cap256 * 3 * 4);
    defer ditems_ref256.free();
    var dicnt_ref256 = try t.alloc(4);
    defer dicnt_ref256.free();

    try pre.moeRoute(&t.on, at(dpick), pairs, experts, w4a8.moe_tile, at(dmem_ref256), at(ditems_ref256), at(dicnt_ref256), cap256, t.stream.handle);
    try w4a8.moeRouteFast(&t.on, at(dpick), pairs, experts, w4a8.moe_tile, at(dscratch), at(dmem_fast), at(ditems256), at(dicnt256), cap256, t.stream.handle);
    try t.stream.synchronize();
    const r_cnt = try rig.download(i32, dicnt_ref256);
    defer gpa.free(r_cnt);
    const f_cnt = try rig.download(i32, dicnt256);
    defer gpa.free(f_cnt);
    try std.testing.expectEqual(r_cnt[0], f_cnt[0]);
    const r_mem = try rig.download(i32, dmem_ref256);
    defer gpa.free(r_mem);
    const f_mem = try rig.download(i32, dmem_fast);
    defer gpa.free(f_mem);
    try std.testing.expectEqualSlices(i32, r_mem, f_mem);
    const r_itm = try rig.download(i32, ditems_ref256);
    defer gpa.free(r_itm);
    const f_itm = try rig.download(i32, ditems256);
    defer gpa.free(f_itm);
    const active_i: usize = @intCast(r_cnt[0]);
    try std.testing.expectEqualSlices(i32, r_itm[0 .. active_i * 3], f_itm[0 .. active_i * 3]);

    var dxg_q = try t.alloc(pairs * k);
    defer dxg_q.free();
    var dxg_sc = try t.alloc(pairs * 4);
    defer dxg_sc.free();
    var dxg_sm = try t.alloc(pairs * 4);
    defer dxg_sm.free();
    var dxu_q = try t.alloc(pairs * k);
    defer dxu_q.free();
    var dxu_sc = try t.alloc(pairs * 4);
    defer dxu_sc.free();
    var dxu_sm = try t.alloc(pairs * 4);
    defer dxu_sm.free();
    var dxd_bf16 = try t.alloc(pairs * n * 2);
    defer dxd_bf16.free();
    var dxd_q = try t.alloc(pairs * n);
    defer dxd_q.free();
    var dxd_sc = try t.alloc(pairs * 4);
    defer dxd_sc.free();
    var dxd_sm = try t.alloc(pairs * 4);
    defer dxd_sm.free();
    var dy_w8 = try t.alloc(pairs * d * 2);
    defer dy_w8.free();
    var dout_w8 = try t.alloc(rows * d * 4);
    defer dout_w8.free();

    try w4a8.moeRotIn(&t.on, .{
        .x = at(dx),
        .x_kind = 2,
        .items = at(ditems256),
        .item_count = at(dicnt256),
        .members = at(dmem_fast),
        .suh_g = at(dsuhg),
        .suh_u = at(dsuhu),
        .xg_q = at(dxg_q),
        .xg_scale = at(dxg_sc),
        .xg_sum = at(dxg_sm),
        .xu_q = at(dxu_q),
        .xu_scale = at(dxu_sc),
        .xu_sum = at(dxu_sm),
        .k = k,
        .x_div = top_k,
        .item_start = 0,
    }, cap256, t.stream.handle);
    try w4a8.moeGateUp(&t.on, halves, .{
        .xg_q = at(dxg_q),
        .xg_scale = at(dxg_sc),
        .xg_sum = at(dxg_sm),
        .xu_q = at(dxu_q),
        .xu_scale = at(dxu_sc),
        .xu_sum = at(dxu_sm),
        .tg_base = at(dtg),
        .tu_base = at(dtu),
        .tg_ptrs = 0,
        .tu_ptrs = 0,
        .stride_e = se_gu,
        .stride_k = st_gu[0],
        .stride_nb = st_gu[1],
        .items = at(ditems256),
        .item_count = at(dicnt256),
        .svh_g = at(dsvhg),
        .svh_u = at(dsvhu),
        .suh_d = at(dsuhd),
        .xd = at(dxd_bf16),
        .k = k,
        .n = n,
        .limit = 0,
        .act_mode = 2,
        .item_start = 0,
    }, cap256, t.stream.handle);
    try w4a8.quantRows(&t.on, at(dxd_bf16), 2, at(dxd_q), at(dxd_sc), at(dxd_sm), pairs, n, t.stream.handle);
    try w4a8.moeDown(&t.on, halves, .{
        .xd_q = at(dxd_q),
        .xd_scale = at(dxd_sc),
        .xd_sum = at(dxd_sm),
        .td_base = at(dtd),
        .td_ptrs = 0,
        .stride_e = se_dn,
        .stride_k = st_dn[0],
        .stride_nb = st_dn[1],
        .items = at(ditems256),
        .item_count = at(dicnt256),
        .members = at(dmem_fast),
        .svh_d = at(dsvhd),
        .y = at(dy_w8),
        .y_kind = 2,
        .k = n,
        .d = d,
        .item_start = 0,
    }, cap256, t.stream.handle);
    try pre.moeCombine(&t.on, at(dy_w8), 2, at(dwts), 0, at(dout_w8), 0, rows, top_k, top_k, d, t.stream.handle);
    try t.stream.synchronize();

    const ref = try rig.download(f32, dout_ref);
    defer gpa.free(ref);
    const fc = try rig.download(f32, dout_fc);
    defer gpa.free(fc);
    const w8 = try rig.download(f32, dout_w8);
    defer gpa.free(w8);

    const rel_fc = relL2(ref, fc);
    const rel_w8 = relL2(ref, w8);
    std.debug.print("  [FP16 fused combine] rel_l2 vs exact scatter+combine = {d:.7}\n", .{rel_fc});
    std.debug.print("  [W4A8 full fused MoE + 257th shared] rel_l2 vs FP16 = {d:.5}\n", .{rel_w8});
    try std.testing.expect(rel_fc < 1e-5);
    try std.testing.expect(rel_w8 < 0.025);
}
