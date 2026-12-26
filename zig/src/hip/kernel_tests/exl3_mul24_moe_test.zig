//! GPU 0-ULP bit-exact parity tests for EXL3 mul24 grouped MoE kernels (moe_gu_f16 & moe_dn_f16, K=4 and K=6).
const std = @import("std");
const core = @import("core");
const DeviceBuffer = @import("../memory.zig").DeviceBuffer;
const rig = @import("rig.zig");
const exl3_test = @import("exl3.zig");
const exl3 = @import("../launches/exl3.zig");
const m24 = @import("../launches/exl3_mul24.zig");
const fmt = core.exl3_format;
const Rig = rig.Rig;
const gpa = rig.gpa;
const at = rig.at;

fn ptr(b: DeviceBuffer) ?*anyopaque {
    return @ptrFromInt(at(b));
}

fn ptrCF(b: DeviceBuffer) ?[*]const f32 {
    return @ptrFromInt(at(b));
}

test "exl3 mul24 moe: moeGuF16 (K=4, K=6) matches denseF16 + tf_moe_act + rotIn 0-ULP bit-for-bit" {
    const t = try Rig.open(1 << 20);
    defer t.close();
    if (!t.on.dense.wmma12) return error.SkipZigTest;
    var rng: rig.Rng = .{ .state = 0x2460 };

    const experts: usize = 3;
    const k: usize = 256;
    const n: usize = 256;
    const items_host = [_]i32{ 0, 0, 5, 1, 5, 19, 2, 24, 3 };
    const count_host = [_]i32{3};
    const pairs: usize = 27;

    var ditems = try t.upload(items_host[0..]);
    defer ditems.free();
    var dcnt = try t.upload(count_host[0..]);
    defer dcnt.free();

    const xg = try exl3_test.randomHalves(&rng, pairs * k);
    defer gpa.free(xg);
    const xu = try exl3_test.randomHalves(&rng, pairs * k);
    defer gpa.free(xu);
    const svh_g = try exl3_test.randomHalves(&rng, experts * n);
    defer gpa.free(svh_g);
    const svh_u = try exl3_test.randomHalves(&rng, experts * n);
    defer gpa.free(svh_u);
    const suh_d = try exl3_test.randomHalves(&rng, experts * n);
    defer gpa.free(suh_d);

    var dxg = try t.upload(xg);
    defer dxg.free();
    var dxu = try t.upload(xu);
    defer dxu.free();
    var dsvh_g = try t.upload(svh_g);
    defer dsvh_g.free();
    var dsvh_u = try t.upload(svh_u);
    defer dsvh_u.free();
    var dsuh_d = try t.upload(suh_d);
    defer dsuh_d.free();
    var dxd_got = try t.alloc(pairs * n * 2);
    defer dxd_got.free();
    var dxd_ref = try t.alloc(pairs * n * 2);
    defer dxd_ref.free();
    var dg_f32 = try t.alloc(pairs * n * 4);
    defer dg_f32.free();
    var du_f32 = try t.alloc(pairs * n * 4);
    defer du_f32.free();
    var dboth = try t.alloc(pairs * 2 * n * 4);
    defer dboth.free();
    var dact = try t.alloc(pairs * n * 2);
    defer dact.free();

    for ([_]u8{ 8, 12 }) |halves| {
        const w = fmt.Width{ .halves = halves };
        const exp_i16 = (k / 16) * (n / 16) * w.tileWords();
        const tg = try gpa.alloc(i16, experts * exp_i16);
        defer gpa.free(tg);
        const tu = try gpa.alloc(i16, experts * exp_i16);
        defer gpa.free(tu);
        for (0..experts) |e| {
            const eg = try exl3_test.randomTrellis(&rng, w, k, n);
            defer gpa.free(eg);
            const eu = try exl3_test.randomTrellis(&rng, w, k, n);
            defer gpa.free(eu);
            @memcpy(tg[e * exp_i16 ..][0..exp_i16], eg);
            @memcpy(tu[e * exp_i16 ..][0..exp_i16], eu);
        }
        var dtg = try t.upload(tg);
        defer dtg.free();
        var dtu = try t.upload(tu);
        defer dtu.free();
        const st0 = exl3.stored(at(dtg), halves, n);
        const stride_e_u32: usize = (exp_i16 * 2) / 4;

        for ([_]c_int{ 2, 3 }) |act_mode| for ([_]bool{ true, false }) |shared_x| {
            const limit: f32 = if (act_mode == 2) 7.0 else 0.0;
            const act_kind: c_int = if (act_mode == 2) 2 else 1;
            try m24.moeGuF16SubMs(&t.on, halves, .{
                .xg = at(dxg),
                .xu = if (shared_x) 0 else at(dxu),
                .tg_base = at(dtg),
                .tu_base = at(dtu),
                .tg_ptrs = 0,
                .tu_ptrs = 0,
                .stride_e = @intCast(stride_e_u32),
                .stride_k = @intCast(st0.stride_k),
                .stride_nb = @intCast(st0.stride_nb),
                .items = at(ditems),
                .item_count = at(dcnt),
                .svh_g = at(dsvh_g),
                .svh_u = at(dsvh_u),
                .suh_d = at(dsuh_d),
                .xd = at(dxd_got),
                .k = k,
                .n = n,
                .limit = limit,
                .act_mode = act_mode,
            }, 3, pairs, t.stream.handle);

            // Reference: per-expert denseF16(gate) + denseF16(up) -> tf_moe_act -> exl3.rotIn.
            for (0..3) |it| {
                const e: usize = @intCast(items_host[3 * it]);
                const first: usize = @intCast(items_host[3 * it + 1]);
                const cnt: usize = @intCast(items_host[3 * it + 2]);
                const tg_e = at(dtg) + e * stride_e_u32 * 4;
                const tu_e = at(dtu) + e * stride_e_u32 * 4;
                const xg_e = at(dxg) + first * k * 2;
                const xu_e = (if (shared_x) at(dxg) else at(dxu)) + first * k * 2;
                try m24.denseF16SubMs(&t.on, halves, .{ .xh = xg_e, .t = tg_e, .stride_k = @intCast(st0.stride_k), .stride_nb = @intCast(st0.stride_nb), .svh = at(dsvh_g) + e * n * 2, .y = at(dg_f32), .y_kind = 0, .m = @intCast(cnt), .k = k, .n = n, .m0 = 0, .m_count = @intCast(cnt), .nb0 = 0 }, t.stream.handle);
                try m24.denseF16SubMs(&t.on, halves, .{ .xh = xu_e, .t = tu_e, .stride_k = @intCast(st0.stride_k), .stride_nb = @intCast(st0.stride_nb), .svh = at(dsvh_u) + e * n * 2, .y = at(du_f32), .y_kind = 0, .m = @intCast(cnt), .k = k, .n = n, .m0 = 0, .m_count = @intCast(cnt), .nb0 = 0 }, t.stream.handle);
                try t.stream.synchronize();
                const g_raw = try rig.download(u32, dg_f32);
                defer gpa.free(g_raw);
                const u_raw = try rig.download(u32, du_f32);
                defer gpa.free(u_raw);
                const both = try gpa.alloc(u32, cnt * 2 * n);
                defer gpa.free(both);
                for (0..cnt) |r| {
                    @memcpy(both[r * 2 * n ..][0..n], g_raw[r * n ..][0..n]);
                    @memcpy(both[r * 2 * n + n ..][0..n], u_raw[r * n ..][0..n]);
                }
                try dboth.upload(0, std.mem.sliceAsBytes(both));
                try t.on.tf_moe_act(ptrCF(dboth), ptr(dact), act_kind, @intCast(cnt), n, limit, t.stream.handle);
                try exl3.rotIn(&t.on, at(dact), act_kind, at(dsuh_d) + e * n * 2, at(dxd_ref) + first * n * 2, cnt, n, t.stream.handle);
            }
            try t.stream.synchronize();
            const want = try rig.download(u16, dxd_ref);
            defer gpa.free(want);
            const got = try rig.download(u16, dxd_got);
            defer gpa.free(got);
            try std.testing.expectEqualSlices(u16, want, got);
        };
    }
}

test "exl3 mul24 moe: moeDnF16 (K=4, K=6) matches per-expert denseF16 + scatter 0-ULP bit-for-bit" {
    const t = try Rig.open(1 << 20);
    defer t.close();
    if (!t.on.dense.wmma12) return error.SkipZigTest;
    var rng: rig.Rng = .{ .state = 0x2461 };

    const experts: usize = 3;
    const k: usize = 256;
    const d: usize = 256;
    const items_host = [_]i32{ 0, 0, 5, 1, 5, 19, 2, 24, 3 };
    const count_host = [_]i32{3};
    const pairs: usize = 27;
    var members_host: [pairs]i32 = undefined;
    for (0..pairs) |p| members_host[p] = @intCast((p * 11 + 5) % pairs);

    var ditems = try t.upload(items_host[0..]);
    defer ditems.free();
    var dcnt = try t.upload(count_host[0..]);
    defer dcnt.free();
    var dmem = try t.upload(members_host[0..]);
    defer dmem.free();

    const xd = try exl3_test.randomHalves(&rng, pairs * k);
    defer gpa.free(xd);
    const svh_d = try exl3_test.randomHalves(&rng, experts * d);
    defer gpa.free(svh_d);
    var dxd = try t.upload(xd);
    defer dxd.free();
    var dsvh_d = try t.upload(svh_d);
    defer dsvh_d.free();
    var dy_got = try t.alloc(pairs * d * 4);
    defer dy_got.free();
    var dy_tmp = try t.alloc(pairs * d * 4);
    defer dy_tmp.free();

    for ([_]u8{ 8, 12 }) |halves| {
        const w = fmt.Width{ .halves = halves };
        const exp_i16 = (k / 16) * (d / 16) * w.tileWords();
        const td = try gpa.alloc(i16, experts * exp_i16);
        defer gpa.free(td);
        for (0..experts) |e| {
            const ed = try exl3_test.randomTrellis(&rng, w, k, d);
            defer gpa.free(ed);
            @memcpy(td[e * exp_i16 ..][0..exp_i16], ed);
        }
        var dtd = try t.upload(td);
        defer dtd.free();
        const st0 = exl3.stored(at(dtd), halves, d);
        const stride_e_u32: usize = (exp_i16 * 2) / 4;

        for ([_]c_int{ 2, 0 }) |y_kind| {
            const elem_bytes: usize = if (y_kind == 0) 4 else 2;
            try m24.moeDnF16SubMs(&t.on, halves, .{
                .xd = at(dxd),
                .td_base = at(dtd),
                .td_ptrs = 0,
                .stride_e = @intCast(stride_e_u32),
                .stride_k = @intCast(st0.stride_k),
                .stride_nb = @intCast(st0.stride_nb),
                .items = at(ditems),
                .item_count = at(dcnt),
                .members = at(dmem),
                .svh_d = at(dsvh_d),
                .y = at(dy_got),
                .y_kind = y_kind,
                .k = k,
                .d = d,
            }, 3, pairs, t.stream.handle);

            const y_want = try gpa.alloc(u8, pairs * d * elem_bytes);
            defer gpa.free(y_want);
            for (0..3) |it| {
                const e: usize = @intCast(items_host[3 * it]);
                const first: usize = @intCast(items_host[3 * it + 1]);
                const cnt: usize = @intCast(items_host[3 * it + 2]);
                try m24.denseF16SubMs(&t.on, halves, .{
                    .xh = at(dxd) + first * k * 2,
                    .t = at(dtd) + e * stride_e_u32 * 4,
                    .stride_k = @intCast(st0.stride_k),
                    .stride_nb = @intCast(st0.stride_nb),
                    .svh = at(dsvh_d) + e * d * 2,
                    .y = at(dy_tmp),
                    .y_kind = y_kind,
                    .m = @intCast(cnt),
                    .k = k,
                    .n = d,
                    .m0 = 0,
                    .m_count = @intCast(cnt),
                    .nb0 = 0,
                }, t.stream.handle);
                try t.stream.synchronize();
                const chunk = try gpa.alloc(u8, cnt * d * elem_bytes);
                defer gpa.free(chunk);
                try dy_tmp.download(0, chunk);
                for (0..cnt) |r| {
                    const dst_row: usize = @intCast(members_host[first + r]);
                    @memcpy(y_want[dst_row * d * elem_bytes ..][0 .. d * elem_bytes], chunk[r * d * elem_bytes ..][0 .. d * elem_bytes]);
                }
            }
            const y_got = try gpa.alloc(u8, pairs * d * elem_bytes);
            defer gpa.free(y_got);
            try dy_got.download(0, y_got);
            try std.testing.expectEqualSlices(u8, y_want, y_got);
        }
    }
}
