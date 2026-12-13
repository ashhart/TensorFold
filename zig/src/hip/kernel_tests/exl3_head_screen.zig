//! Certified-lossless head screen GPU tests: 4b+4b cascade, provable bounds, bit-exact argmax and top-k vs exl3.linear.
const std = @import("std");
const core = @import("core");
const rig = @import("rig.zig");
const exl3_test = @import("exl3.zig");
const exl3 = @import("../launches/exl3.zig");
const sl = exl3.screen;
const fmt = core.exl3_format;
const Rig = rig.Rig;
const gpa = rig.gpa;
const at = rig.at;

fn bf(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

test "head screen: exact 4b+4b cascade matches full exl3.linear argmax bit-for-bit across M=1,3,8,17 and small hot" {
    const t = try Rig.open(1 << 20);
    defer t.close();
    if (!t.on.dense.wmma12) return error.SkipZigTest;
    var rng: rig.Rng = .{ .state = 0x5C2E };
    const k: usize = 512;
    const n: usize = 128 * 48;
    const nb = n / 128;
    const w16 = fmt.Width{ .halves = 16 };
    const suh = try exl3_test.randomHalves(&rng, k);
    defer gpa.free(suh);
    const svh = try exl3_test.randomHalves(&rng, n);
    defer gpa.free(svh);
    const words = try exl3_test.randomTrellis(&rng, w16, k, n);
    defer gpa.free(words);
    var dsuh = try t.upload(suh);
    defer dsuh.free();
    var dsvh = try t.upload(svh);
    defer dsvh.free();
    var dtr = try t.upload(words);
    defer dtr.free();
    const tr = exl3.stored(at(dtr), 16, n);

    const eye = try gpa.alloc(u16, k * k);
    defer gpa.free(eye);
    @memset(eye, 0);
    for (0..k) |i| eye[i * k + i] = 0x3c00;
    var deye = try t.upload(eye);
    defer deye.free();
    var dw = try t.alloc(128 * n * 4);
    defer dw.free();
    var dwsq = try t.alloc(n * 4);
    defer dwsq.free();
    var dcodes4 = try t.alloc(sl.code4Bytes(k, n));
    defer dcodes4.free();
    var dscales4 = try t.alloc(sl.scaleBytes(k, n));
    defer dscales4.free();
    var dcodes2 = try t.alloc(sl.code4Bytes(k, n));
    defer dcodes2.free();
    var dscales2 = try t.alloc(sl.scaleBytes(k, n));
    defer dscales2.free();
    var denorm4 = try t.alloc(sl.enormBytes(n));
    defer denorm4.free();
    var denorm6 = try t.alloc(sl.enormBytes(n));
    defer denorm6.free();
    var dflags = try t.alloc(8);
    defer dflags.free();
    try dflags.fill8(0);
    const head: sl.Head = .{ .t = tr, .svh = at(dsvh), .y = 0, .n = n };
    const planes: sl.Planes = .{
        .codes4 = at(dcodes4),
        .scales4 = at(dscales4),
        .codes2 = at(dcodes2),
        .scales2 = at(dscales2),
        .enorm4 = at(denorm4),
        .enorm6 = at(denorm6),
    };
    try sl.build(&t.on, at(deye), at(dw), at(dwsq), head, planes, k, t.stream.handle);

    // Test both normal hot=8 and tiny hot=1 (forces Stage 2 + surv_list to catch missed true argmax!).
    for ([_]usize{ 8, 1 }) |hot| {
        for ([_]usize{ 1, 3, 8, 17 }) |rows| {
            const x = try gpa.alloc(u16, rows * k);
            defer gpa.free(x);
            for (x) |*v| v.* = rig.bf16Bits(@floatCast(rng.normal()));
            var dx = try t.upload(x);
            defer dx.free();
            var dxh = try t.alloc(rows * k * 2);
            defer dxh.free();
            var dref = try t.alloc(rows * n * 2);
            defer dref.free();
            var dy = try t.alloc(rows * n * 2);
            defer dy.free();
            var dyf = try t.alloc(rows * n * 4);
            defer dyf.free();
            var dbmax = try t.alloc(rows * nb * 4);
            defer dbmax.free();
            var dbub4 = try t.alloc(sl.bub4Bytes(rows, n));
            defer dbub4.free();
            var dxstats = try t.alloc(sl.xstatsBytes(rows, k));
            defer dxstats.free();
            var dlist = try t.alloc(rows * hot * 4);
            defer dlist.free();
            var dbest = try t.alloc(rows * 4);
            defer dbest.free();
            var dneed = try t.alloc(nb);
            defer dneed.free();
            var dsurv = try t.alloc(nb * 4);
            defer dsurv.free();
            var darg = try t.alloc(rows * 4);
            defer darg.free();

            try exl3.rotIn(&t.on, at(dx), 2, at(dsuh), at(dxh), rows, k, t.stream.handle);
            try exl3.linear(&t.on, at(dxh), tr, at(dsvh), at(dref), 2, rows, k, n, t.stream.handle);
            try sl.screen(&t.on, .{
                .xh = at(dxh),
                .codes = at(dcodes4),
                .scales = at(dscales4),
                .enorm = at(denorm4),
                .y = at(dy),
                .y_f32 = at(dyf),
                .bmax = at(dbmax),
                .bub = at(dbub4),
                .xstats = at(dxstats),
                .y_kind = 2,
                .m = @intCast(rows),
                .k = @intCast(k),
                .n = @intCast(n),
            }, t.stream.handle);
            try t.stream.synchronize();
            const screened = try rig.download(u16, dy);
            defer gpa.free(screened);
            const bub4 = try rig.download(f32, dbub4);
            defer gpa.free(bub4);
            if (rows > 1 and hot == 8) {
                var d1 = try t.alloc(n * 2);
                defer d1.free();
                var dm1 = try t.alloc(nb * 4);
                defer dm1.free();
                var du1 = try t.alloc(sl.bub4Bytes(1, n));
                defer du1.free();
                for (0..rows) |r| {
                    const xr = at(dxh) + r * k * 2;
                    const single: sl.ScreenArgs = .{
                        .xh = xr,
                        .codes = at(dcodes4),
                        .scales = at(dscales4),
                        .enorm = at(denorm4),
                        .y = at(d1),
                        .y_f32 = 0,
                        .bmax = at(dm1),
                        .bub = at(du1),
                        .xstats = 0,
                        .y_kind = 2,
                        .m = 1,
                        .k = @intCast(k),
                        .n = @intCast(n),
                    };
                    if (rows > 4) try sl.screenW12(&t.on, single, t.stream.handle) else try sl.screenSimt(&t.on, single, t.stream.handle);
                    try t.stream.synchronize();
                    const alone = try rig.download(u16, d1);
                    defer gpa.free(alone);
                    try std.testing.expectEqualSlices(u16, screened[r * n ..][0..n], alone);
                }
            }
            try sl.pick(&t.on, at(dbmax), at(dlist), rows, nb, hot, t.stream.handle);
            var listed = head;
            listed.y = at(dy);
            try sl.project(&t.on, at(dxh), listed, 2, rows, k, at(dlist), rows * hot, t.stream.handle);
            try sl.mark(&t.on, .{
                .y = at(dy),
                .list0 = at(dlist),
                .bub4 = at(dbub4),
                .best_val = at(dbest),
                .need_s2 = at(dneed),
                .flags = if (rows >= 8) at(dflags) else 0,
                .y_kind = 2,
                .m = @intCast(rows),
                .n = @intCast(n),
                .hot = @intCast(hot),
            }, t.stream.handle);
            try sl.refine(&t.on, .{
                .xh = at(dxh),
                .codes2 = at(dcodes2),
                .scales2 = at(dscales2),
                .enorm6 = at(denorm6),
                .enorm4 = at(denorm4),
                .xstats = at(dxstats),
                .y_f32 = at(dyf),
                .need_s2 = at(dneed),
                .best_val = at(dbest),
                .y = at(dy),
                .surv_list = at(dsurv),
                .y_kind = 2,
                .m = @intCast(rows),
                .k = @intCast(k),
                .n = @intCast(n),
            }, t.stream.handle);
            try sl.project(&t.on, at(dxh), listed, 2, rows, k, at(dsurv), nb, t.stream.handle);
            try sl.argmax(&t.on, at(dy), at(dlist), at(dsurv), 2, rows, n, hot, at(darg), t.stream.handle);
            try t.stream.synchronize();
            const ref = try rig.download(u16, dref);
            defer gpa.free(ref);
            const got = try rig.download(u16, dy);
            defer gpa.free(got);
            const list = try rig.download(i32, dlist);
            defer gpa.free(list);
            const surv = try rig.download(i32, dsurv);
            defer gpa.free(surv);
            const arg = try rig.download(i32, darg);
            defer gpa.free(arg);

            var exact_blk: [48]bool = @splat(false);
            for (list) |b| exact_blk[@intCast(b)] = true;
            for (surv) |b| if (b >= 0) {
                exact_blk[@intCast(b)] = true;
            };
            for (0..rows) |r| {
                for (0..nb) |b| {
                    for (0..4) |w| {
                        var wmax_exact: f32 = -std.math.inf(f32);
                        for (0..32) |c| wmax_exact = @max(wmax_exact, bf(ref[r * n + b * 128 + w * 32 + c]));
                        try std.testing.expect(bub4[(r * nb + b) * 4 + w] >= wmax_exact);
                    }
                }
                var best_ref: usize = 0;
                var best_got: usize = 0;
                for (0..n) |j| {
                    const i = r * n + j;
                    if (exact_blk[j / 128]) try std.testing.expectEqual(ref[i], got[i]);
                    if (bf(ref[i]) > bf(ref[r * n + best_ref])) best_ref = j;
                    if (bf(got[i]) > bf(got[r * n + best_got])) best_got = j;
                }
                try std.testing.expectEqual(best_ref, best_got);
                try std.testing.expectEqual(best_ref, @as(usize, @intCast(arg[r])));
                try std.testing.expectEqual(ref[r * n + best_ref], got[r * n + best_got]);
            }
        }
    }
}

test "head screen 2b: fast drafter screen and draft_topk match exl3.linear bit-exact across M=1,3,8,17" {
    const t = try Rig.open(1 << 20);
    defer t.close();
    if (!t.on.dense.wmma12) return error.SkipZigTest;
    var rng: rig.Rng = .{ .state = 0x2B5C };
    const k: usize = 512;
    const n: usize = 128 * 32;
    const nb = n / 128;
    const hot: usize = 8;
    const topk: usize = 8;
    const w16 = fmt.Width{ .halves = 16 };
    const suh = try exl3_test.randomHalves(&rng, k);
    defer gpa.free(suh);
    const svh = try exl3_test.randomHalves(&rng, n);
    defer gpa.free(svh);
    const words = try exl3_test.randomTrellis(&rng, w16, k, n);
    defer gpa.free(words);
    var dsuh = try t.upload(suh);
    defer dsuh.free();
    var dsvh = try t.upload(svh);
    defer dsvh.free();
    var dtr = try t.upload(words);
    defer dtr.free();
    const tr = exl3.stored(at(dtr), 16, n);
    const eye = try gpa.alloc(u16, k * k);
    defer gpa.free(eye);
    @memset(eye, 0);
    for (0..k) |i| eye[i * k + i] = 0x3c00;
    var deye = try t.upload(eye);
    defer deye.free();
    var dw = try t.alloc(128 * n * 4);
    defer dw.free();
    var dcodes = try t.alloc(sl.code2Bytes(k, n));
    defer dcodes.free();
    var dscales = try t.alloc(sl.scaleBytes(k, n));
    defer dscales.free();
    const head: sl.Head = .{ .t = tr, .svh = at(dsvh), .y = 0, .n = n };
    try sl.build2b(&t.on, at(deye), at(dw), head, at(dcodes), at(dscales), k, t.stream.handle);

    for ([_]usize{ 1, 3, 8, 17 }) |rows| {
        const x = try gpa.alloc(u16, rows * k);
        defer gpa.free(x);
        for (x) |*v| v.* = rig.bf16Bits(@floatCast(rng.normal()));
        var dx = try t.upload(x);
        defer dx.free();
        var dxh = try t.alloc(rows * k * 2);
        defer dxh.free();
        var dref = try t.alloc(rows * n * 2);
        defer dref.free();
        var dy = try t.alloc(rows * n * 2);
        defer dy.free();
        var dbmax = try t.alloc(rows * nb * 4);
        defer dbmax.free();
        var dlist = try t.alloc(rows * hot * 4);
        defer dlist.free();
        var dids = try t.alloc(rows * topk * 4);
        defer dids.free();
        var dvals = try t.alloc(rows * topk * 2);
        defer dvals.free();
        try exl3.rotIn(&t.on, at(dx), 2, at(dsuh), at(dxh), rows, k, t.stream.handle);
        try exl3.linear(&t.on, at(dxh), tr, at(dsvh), at(dref), 2, rows, k, n, t.stream.handle);
        try sl.screen2b(&t.on, .{ .xh = at(dxh), .codes = at(dcodes), .scales = at(dscales), .y = at(dy), .bmax = at(dbmax), .y_kind = 2, .m = @intCast(rows), .k = @intCast(k), .n = @intCast(n) }, t.stream.handle);
        try sl.pick(&t.on, at(dbmax), at(dlist), rows, nb, hot, t.stream.handle);
        var part = head;
        part.y = at(dy);
        try sl.project(&t.on, at(dxh), part, 2, rows, k, at(dlist), rows * hot, t.stream.handle);
        try sl.draftTopk(&t.on, at(dy), at(dlist), rows, n, hot, topk, at(dids), at(dvals), t.stream.handle);
        try t.stream.synchronize();

        const ref = try rig.download(u16, dref);
        defer gpa.free(ref);
        const got = try rig.download(u16, dy);
        defer gpa.free(got);
        const list = try rig.download(i32, dlist);
        defer gpa.free(list);
        const ids = try rig.download(i32, dids);
        defer gpa.free(ids);
        const vals = try rig.download(u16, dvals);
        defer gpa.free(vals);
        for (0..rows) |r| {
            for (list[r * hot ..][0..hot]) |b| {
                const base = r * n + @as(usize, @intCast(b)) * 128;
                try std.testing.expectEqualSlices(u16, ref[base..][0..128], got[base..][0..128]);
            }
            for (0..topk) |j| {
                const id: usize = @intCast(ids[r * topk + j]);
                try std.testing.expectEqual(ref[r * n + id], vals[r * topk + j]);
            }
        }
    }
}

test "head screen: exact top-k threshold (k_req > 1) matches full exl3.linear top-k set and values bit-for-bit" {
    const t = try Rig.open(1 << 20);
    defer t.close();
    if (!t.on.dense.wmma12) return error.SkipZigTest;
    var rng: rig.Rng = .{ .state = 0x709B };
    const k: usize = 512;
    const n: usize = 128 * 48;
    const nb = n / 128;
    const hot: usize = 8;
    const w16 = fmt.Width{ .halves = 16 };
    const suh = try exl3_test.randomHalves(&rng, k);
    defer gpa.free(suh);
    const svh = try exl3_test.randomHalves(&rng, n);
    defer gpa.free(svh);
    const words = try exl3_test.randomTrellis(&rng, w16, k, n);
    defer gpa.free(words);
    var dsuh = try t.upload(suh);
    defer dsuh.free();
    var dsvh = try t.upload(svh);
    defer dsvh.free();
    var dtr = try t.upload(words);
    defer dtr.free();
    const tr = exl3.stored(at(dtr), 16, n);

    const eye = try gpa.alloc(u16, k * k);
    defer gpa.free(eye);
    @memset(eye, 0);
    for (0..k) |i| eye[i * k + i] = 0x3c00;
    var deye = try t.upload(eye);
    defer deye.free();
    var dw = try t.alloc(128 * n * 4);
    defer dw.free();
    var dwsq = try t.alloc(n * 4);
    defer dwsq.free();
    var dcodes4 = try t.alloc(sl.code4Bytes(k, n));
    defer dcodes4.free();
    var dscales4 = try t.alloc(sl.scaleBytes(k, n));
    defer dscales4.free();
    var dcodes2 = try t.alloc(sl.code4Bytes(k, n));
    defer dcodes2.free();
    var dscales2 = try t.alloc(sl.scaleBytes(k, n));
    defer dscales2.free();
    var denorm4 = try t.alloc(sl.enormBytes(n));
    defer denorm4.free();
    var denorm6 = try t.alloc(sl.enormBytes(n));
    defer denorm6.free();
    const head: sl.Head = .{ .t = tr, .svh = at(dsvh), .y = 0, .n = n };
    const planes: sl.Planes = .{
        .codes4 = at(dcodes4),
        .scales4 = at(dscales4),
        .codes2 = at(dcodes2),
        .scales2 = at(dscales2),
        .enorm4 = at(denorm4),
        .enorm6 = at(denorm6),
    };
    try sl.build(&t.on, at(deye), at(dw), at(dwsq), head, planes, k, t.stream.handle);

    const rows: usize = 4;
    const k_reqs = [_]i32{ 1, 20, 5, 32 };
    const x = try gpa.alloc(u16, rows * k);
    defer gpa.free(x);
    for (x) |*v| v.* = rig.bf16Bits(@floatCast(rng.normal()));
    var dx = try t.upload(x);
    defer dx.free();
    var dxh = try t.alloc(rows * k * 2);
    defer dxh.free();
    var dref = try t.alloc(rows * n * 2);
    defer dref.free();
    var dy = try t.alloc(rows * n * 2);
    defer dy.free();
    var dyf = try t.alloc(rows * n * 4);
    defer dyf.free();
    var dbmax = try t.alloc(rows * nb * 4);
    defer dbmax.free();
    var dbub4 = try t.alloc(sl.bub4Bytes(rows, n));
    defer dbub4.free();
    var dxstats = try t.alloc(sl.xstatsBytes(rows, k));
    defer dxstats.free();
    var dlist = try t.alloc(rows * hot * 4);
    defer dlist.free();
    var dbest = try t.alloc(rows * 4);
    defer dbest.free();
    var dneed = try t.alloc(nb);
    defer dneed.free();
    var dsurv = try t.alloc(nb * 4);
    defer dsurv.free();
    var dkreq = try t.upload(&k_reqs);
    defer dkreq.free();

    try exl3.rotIn(&t.on, at(dx), 2, at(dsuh), at(dxh), rows, k, t.stream.handle);
    try exl3.linear(&t.on, at(dxh), tr, at(dsvh), at(dref), 2, rows, k, n, t.stream.handle);
    try sl.screen(&t.on, .{ .xh = at(dxh), .codes = at(dcodes4), .scales = at(dscales4), .enorm = at(denorm4), .y = at(dy), .y_f32 = at(dyf), .bmax = at(dbmax), .bub = at(dbub4), .xstats = at(dxstats), .y_kind = 2, .m = rows, .k = k, .n = n }, t.stream.handle);
    try sl.pick(&t.on, at(dbmax), at(dlist), rows, nb, hot, t.stream.handle);
    var listed = head;
    listed.y = at(dy);
    try sl.project(&t.on, at(dxh), listed, 2, rows, k, at(dlist), rows * hot, t.stream.handle);
    try sl.mark(&t.on, .{ .y = at(dy), .list0 = at(dlist), .bub4 = at(dbub4), .best_val = at(dbest), .need_s2 = at(dneed), .k_req = at(dkreq), .y_kind = 2, .m = rows, .n = n, .hot = hot }, t.stream.handle);
    try sl.refine(&t.on, .{ .xh = at(dxh), .codes2 = at(dcodes2), .scales2 = at(dscales2), .enorm6 = at(denorm6), .enorm4 = at(denorm4), .xstats = at(dxstats), .y_f32 = at(dyf), .need_s2 = at(dneed), .best_val = at(dbest), .y = at(dy), .surv_list = at(dsurv), .y_kind = 2, .m = rows, .k = k, .n = n }, t.stream.handle);
    try sl.project(&t.on, at(dxh), listed, 2, rows, k, at(dsurv), nb, t.stream.handle);
    try t.stream.synchronize();

    const ref = try rig.download(u16, dref);
    defer gpa.free(ref);
    const got = try rig.download(u16, dy);
    defer gpa.free(got);
    const Pair = struct { v: f32, id: usize };
    const cmp = struct {
        fn less(_: void, a: Pair, b: Pair) bool {
            return a.v > b.v or (a.v == b.v and a.id < b.id);
        }
    }.less;
    const ref_ord = try gpa.alloc(Pair, n);
    defer gpa.free(ref_ord);
    const got_ord = try gpa.alloc(Pair, n);
    defer gpa.free(got_ord);
    for (0..rows) |r| {
        for (0..n) |j| {
            ref_ord[j] = .{ .v = bf(ref[r * n + j]), .id = j };
            got_ord[j] = .{ .v = bf(got[r * n + j]), .id = j };
        }
        std.mem.sort(Pair, ref_ord, {}, cmp);
        std.mem.sort(Pair, got_ord, {}, cmp);
        const kr: usize = @intCast(k_reqs[r]);
        for (0..kr) |i| {
            try std.testing.expectEqual(ref_ord[i].id, got_ord[i].id);
            try std.testing.expectEqual(ref[r * n + ref_ord[i].id], got[r * n + got_ord[i].id]);
        }
    }
}
