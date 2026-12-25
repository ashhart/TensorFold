//! GPU 0-ULP bit-exact parity tests for the 5 EXL3 prologue/epilogue kernels vs main's reference chains.
const std = @import("std");
const DeviceBuffer = @import("../memory.zig").DeviceBuffer;
const rig = @import("rig.zig");
const exl3 = @import("../launches/exl3.zig");
const fus = @import("../launches/exl3_hc.zig");
const dense_text = @import("../launches/dense_text.zig");
const Rig = rig.Rig;
const gpa = rig.gpa;
const at = rig.at;

fn ptr(b: DeviceBuffer) ?*anyopaque {
    return @ptrFromInt(at(b));
}

fn ptrCF(b: DeviceBuffer) ?[*]const f32 {
    return @ptrFromInt(at(b));
}

fn randomKind(rng: *rig.Rng, n: usize, kind: c_int) ![]u16 {
    const out = try gpa.alloc(u16, n);
    for (out) |*v| {
        const x = rng.unit() * 0.5;
        v.* = if (kind == 1) rig.f16Bits(x) else rig.bf16Bits(x);
    }
    return out;
}

fn randomFloats(rng: *rig.Rng, n: usize, scale: f32) ![]f32 {
    const out = try gpa.alloc(f32, n);
    for (out) |*v| v.* = rng.unit() * scale;
    return out;
}

fn randomHalves(rng: *rig.Rng, n: usize) ![]u16 {
    const out = try gpa.alloc(u16, n);
    for (out) |*v| v.* = rig.f16Bits(if (rng.next() & 1 == 0) 1.0 else -1.0);
    return out;
}

test "exl3 prologues: gnormRotIn matches tf_gnorm_out + rotIn 0-ULP bit-for-bit (silu & sigmoid, weight on/off)" {
    const t = try Rig.open(1 << 20);
    defer t.close();
    var rng: rig.Rng = .{ .state = 0x6101 };
    const rows: usize = 17;
    const heads: usize = 4;
    const width: usize = heads * 128;
    const eps: f32 = 1e-6;
    const y = try randomFloats(&rng, rows * width, 0.8);
    defer gpa.free(y);
    const w = try randomFloats(&rng, 128, 1.0);
    defer gpa.free(w);
    const suh = try randomHalves(&rng, width);
    defer gpa.free(suh);
    var dy = try t.upload(y);
    defer dy.free();
    var dw = try t.upload(w);
    defer dw.free();
    var dsuh = try t.upload(suh);
    defer dsuh.free();
    var dtmp = try t.alloc(rows * width * 2);
    defer dtmp.free();
    var dxh_ref = try t.alloc(rows * width * 2);
    defer dxh_ref.free();
    var dxh_got = try t.alloc(rows * width * 2);
    defer dxh_got.free();

    for ([_]c_int{ 1, 2 }) |kind| {
        const z = try randomKind(&rng, rows * width, kind);
        defer gpa.free(z);
        var dz = try t.upload(z);
        defer dz.free();
        for ([_]c_int{ 0, 1 }) |sig| for ([_]bool{ false, true }) |has_w| {
            try t.on.tf_gnorm_out(ptrCF(dy), if (has_w) ptrCF(dw) else null, ptr(dz), ptr(dtmp), kind, rows * heads, 128, eps, sig, t.stream.handle);
            try exl3.rotIn(&t.on, at(dtmp), kind, at(dsuh), at(dxh_ref), rows, width, t.stream.handle);
            try fus.gnormRotIn(&t.on, .{
                .y = at(dy),
                .weight = if (has_w) at(dw) else 0,
                .z = at(dz),
                .suh = at(dsuh),
                .xh = at(dxh_got),
                .kind = kind,
                .m = rows,
                .heads = heads,
                .eps = eps,
                .sigmoid_gate = sig,
                .m0 = 0,
            }, rows, t.stream.handle);
            try t.stream.synchronize();
            const want = try rig.download(u16, dxh_ref);
            defer gpa.free(want);
            const got = try rig.download(u16, dxh_got);
            defer gpa.free(got);
            try std.testing.expectEqualSlices(u16, want, got);
        };
    }
}

test "exl3 prologues: attnGateRotIn matches tf_attn_gate + rotIn 0-ULP bit-for-bit (head-major & row-major)" {
    const t = try Rig.open(1 << 20);
    defer t.close();
    var rng: rig.Rng = .{ .state = 0x6102 };
    const rows: usize = 13;
    const heads: usize = 4;
    const d: usize = 128;
    const width: usize = heads * d;
    const att = try randomFloats(&rng, rows * width, 0.8);
    defer gpa.free(att);
    const suh = try randomHalves(&rng, width);
    defer gpa.free(suh);
    var datt = try t.upload(att);
    defer datt.free();
    var dsuh = try t.upload(suh);
    defer dsuh.free();
    var dtmp = try t.alloc(rows * width * 2);
    defer dtmp.free();
    var dxh_ref = try t.alloc(rows * width * 2);
    defer dxh_ref.free();
    var dxh_got = try t.alloc(rows * width * 2);
    defer dxh_got.free();

    for ([_]c_int{ 1, 2 }) |kind| {
        const qg = try randomKind(&rng, rows * heads * 2 * d, kind);
        defer gpa.free(qg);
        var dqg = try t.upload(qg);
        defer dqg.free();
        for ([_]c_int{ 0, 1 }) |rm| {
            try t.on.tf_attn_gate(ptrCF(datt), ptr(dqg), ptr(dtmp), kind, rows, heads, d, rm, t.stream.handle);
            try exl3.rotIn(&t.on, at(dtmp), kind, at(dsuh), at(dxh_ref), rows, width, t.stream.handle);
            try fus.attnGateRotIn(&t.on, .{
                .att = at(datt),
                .qg = at(dqg),
                .suh = at(dsuh),
                .xh = at(dxh_got),
                .kind = kind,
                .m = rows,
                .heads = heads,
                .d = d,
                .rows_major = rm,
                .m0 = 0,
            }, rows, t.stream.handle);
            try t.stream.synchronize();
            const want = try rig.download(u16, dxh_ref);
            defer gpa.free(want);
            const got = try rig.download(u16, dxh_got);
            defer gpa.free(got);
            try std.testing.expectEqualSlices(u16, want, got);
        }
    }
}

test "exl3 prologues: rmsRotInGroup matches [tf_add +] tf_rms + rotIn 0-ULP bit-for-bit (K=512 & K=2048)" {
    const t = try Rig.open(1 << 20);
    defer t.close();
    var rng: rig.Rng = .{ .state = 0x6103 };
    const rows: usize = 9;
    const count: usize = 3;
    const eps: f32 = 1e-6;

    for ([_]usize{ 512, 2048 }) |k| {
        const w = try randomFloats(&rng, k, 1.0);
        defer gpa.free(w);
        var dw = try t.upload(w);
        defer dw.free();
        var suhs: [count][]u16 = undefined;
        var dsuh: [count]DeviceBuffer = undefined;
        var dxh_ref: [count]DeviceBuffer = undefined;
        var dxh_got: [count]DeviceBuffer = undefined;
        for (0..count) |m| {
            suhs[m] = try randomHalves(&rng, k);
            dsuh[m] = try t.upload(suhs[m]);
            dxh_ref[m] = try t.alloc(rows * k * 2);
            dxh_got[m] = try t.alloc(rows * k * 2);
        }
        defer for (0..count) |m| {
            gpa.free(suhs[m]);
            dsuh[m].free();
            dxh_ref[m].free();
            dxh_got[m].free();
        };
        var dtmp = try t.alloc(rows * k * 2);
        defer dtmp.free();

        for ([_]c_int{ 1, 2 }) |kind| {
            const x0 = try randomKind(&rng, rows * k, kind);
            defer gpa.free(x0);
            const res = try randomKind(&rng, rows * k, kind);
            defer gpa.free(res);
            var dres = try t.upload(res);
            defer dres.free();
            for ([_]bool{ false, true }) |has_res| for ([_]bool{ false, true }) |has_w| {
                var dx_ref = try t.upload(x0);
                defer dx_ref.free();
                var dx_got = try t.upload(x0);
                defer dx_got.free();
                if (has_res) try t.on.tf_add(ptr(dx_ref), ptr(dres), ptr(dx_ref), kind, @intCast(rows * k), t.stream.handle);
                try t.on.tf_rms(ptr(dx_ref), if (has_w) ptrCF(dw) else null, ptr(dtmp), kind, rows, @intCast(k), eps, t.stream.handle);
                for (0..count) |m| try exl3.rotIn(&t.on, at(dtmp), kind, at(dsuh[m]), at(dxh_ref[m]), rows, k, t.stream.handle);
                try fus.rmsRotInGroup(&t.on, .{
                    .x = at(dx_got),
                    .residual = if (has_res) at(dres) else 0,
                    .weight = if (has_w) at(dw) else 0,
                    .suh = .{ at(dsuh[0]), at(dsuh[1]), at(dsuh[2]), 0 },
                    .xh = .{ at(dxh_got[0]), at(dxh_got[1]), at(dxh_got[2]), 0 },
                    .count = count,
                    .kind = kind,
                    .m = rows,
                    .k = @intCast(k),
                    .eps = eps,
                    .m0 = 0,
                }, rows, t.stream.handle);
                try t.stream.synchronize();
                if (has_res) {
                    const xw = try rig.download(u16, dx_ref);
                    defer gpa.free(xw);
                    const xg = try rig.download(u16, dx_got);
                    defer gpa.free(xg);
                    try std.testing.expectEqualSlices(u16, xw, xg);
                }
                for (0..count) |m| {
                    const want = try rig.download(u16, dxh_ref[m]);
                    defer gpa.free(want);
                    const got = try rig.download(u16, dxh_got[m]);
                    defer gpa.free(got);
                    try std.testing.expectEqualSlices(u16, want, got);
                }
            };
        }
    }
}

test "exl3 prologues: moeCombineHc matches tf_moe_combine_gate + fn_hc_norm 0-ULP bit-for-bit (D=256 & D=2048)" {
    const t = try Rig.open(1 << 20);
    defer t.close();
    var rng: rig.Rng = .{ .state = 0x6104 };
    const rows: usize = 11;
    const top_k: usize = 4;
    const streams: usize = 4;
    const low: usize = 128;
    const eps: f32 = 1e-6;

    for ([_]usize{ 256, 2048 }) |d| {
        const nb_h = @min(d, 1024) / 32;
        const h0 = try randomKind(&rng, rows * streams * d, 2);
        defer gpa.free(h0);
        const inj = try randomKind(&rng, rows * streams, 2);
        defer gpa.free(inj);
        const sc = try randomFloats(&rng, streams * d, 1.0);
        defer gpa.free(sc);
        const w_dn = try randomKind(&rng, low * streams * d, 2);
        defer gpa.free(w_dn);
        const sh_f = try randomFloats(&rng, rows * d, 0.5);
        defer gpa.free(sh_f);
        var dinj = try t.upload(inj);
        defer dinj.free();
        var dsc = try t.upload(sc);
        defer dsc.free();
        var dwd = try t.upload(w_dn);
        defer dwd.free();
        var dsh = try t.upload(sh_f);
        defer dsh.free();
        var dbr = try t.alloc(rows * d * 2);
        defer dbr.free();
        var dx_norm = try t.alloc(rows * streams * d * 2);
        defer dx_norm.free();
        var dpart = try t.alloc(rows * streams * nb_h * 4);
        defer dpart.free();
        var dact_ref = try t.alloc(rows * low * 2);
        defer dact_ref.free();
        var dact_got = try t.alloc(rows * low * 2);
        defer dact_got.free();

        for ([_]bool{ false, true }) |has_sh| for ([_]c_int{ 0, 2 }) |y_kind| {
            const slots: usize = if (has_sh) top_k + 1 else top_k;
            const wts = try randomFloats(&rng, rows * slots, 0.5);
            defer gpa.free(wts);
            const y_f32 = try randomFloats(&rng, rows * slots * d, 0.5);
            defer gpa.free(y_f32);
            const y_bf16 = try gpa.alloc(u16, rows * top_k * d);
            defer gpa.free(y_bf16);
            if (y_kind == 2) {
                for (0..rows) |r| for (0..top_k) |k_i| for (0..d) |c_i| {
                    const src_i = (r * slots + k_i) * d + c_i;
                    const bits = rig.bf16Bits(y_f32[src_i]);
                    y_bf16[(r * top_k + k_i) * d + c_i] = bits;
                    y_f32[src_i] = @floatCast(rig.bf16Value(bits));
                };
            } else {
                // Pack top_k rows contiguously for moeCombineHc while slots rows feed tf_moe_combine_gate.
                const y_f32_pack = try gpa.alloc(f32, rows * top_k * d);
                defer gpa.free(y_f32_pack);
                for (0..rows) |r| for (0..top_k) |k_i| {
                    @memcpy(y_f32_pack[(r * top_k + k_i) * d ..][0..d], y_f32[(r * slots + k_i) * d ..][0..d]);
                };
                var dy_ref = try t.upload(y_f32);
                defer dy_ref.free();
                var dy_got = try t.upload(y_f32_pack);
                defer dy_got.free();
                var dwts = try t.upload(wts);
                defer dwts.free();
                var dh_ref = try t.upload(h0);
                defer dh_ref.free();
                var dh_got = try t.upload(h0);
                defer dh_got.free();
                if (has_sh) {
                    try t.on.tf_moe_combine_gate(ptrCF(dy_ref), ptrCF(dwts), ptrCF(dsh), ptr(dbr), 2, rows, @intCast(slots), @intCast(d), null, -1, t.stream.handle);
                } else {
                    try t.on.tf_moe_combine(ptrCF(dy_ref), ptrCF(dwts), ptr(dbr), 2, rows, @intCast(slots), @intCast(d), t.stream.handle);
                }
                try t.on.fn_hc_norm(ptr(dh_ref), ptr(dbr), ptr(dinj), ptr(dh_ref), ptr(dx_norm), ptrCF(dsc), 2, rows, streams, @intCast(d), eps, t.stream.handle);
                try fus.hcDownGatesK32(&t.on, 2, .{ .h = at(dx_norm), .part_sq = 0, .scale = 0, .rinv_out = 0, .w = at(dwd), .act = at(dact_ref), .inject = 0, .kind = 2, .m = rows, .streams = streams, .hidden = @intCast(d), .low = low, .nb_h = 0, .eps = eps, .m0 = 0, .m_count = rows }, t.stream.handle);
                try fus.moeCombineHc(&t.on, .{ .y = at(dy_got), .y_kind = 0, .wts = at(dwts), .shared = if (has_sh) at(dsh) else 0, .h = at(dh_got), .inject = at(dinj), .part_sq = at(dpart), .kind = 2, .m = rows, .top_k = top_k, .wts_stride = @intCast(slots), .d = @intCast(d), .streams = streams, .m0 = 0, .shared_kind = 0 }, rows, t.stream.handle);
                try fus.hcDownGatesK32(&t.on, 2, .{ .h = at(dh_got), .part_sq = at(dpart), .scale = at(dsc), .rinv_out = 0, .w = at(dwd), .act = at(dact_got), .inject = 0, .kind = 2, .m = rows, .streams = streams, .hidden = @intCast(d), .low = low, .nb_h = @intCast(nb_h), .eps = eps, .m0 = 0, .m_count = rows }, t.stream.handle);
                try t.stream.synchronize();
                const hw = try rig.download(u16, dh_ref);
                defer gpa.free(hw);
                const hg = try rig.download(u16, dh_got);
                defer gpa.free(hg);
                const aw = try rig.download(u16, dact_ref);
                defer gpa.free(aw);
                const ag = try rig.download(u16, dact_got);
                defer gpa.free(ag);
                try std.testing.expectEqualSlices(u16, hw, hg);
                try std.testing.expectEqualSlices(u16, aw, ag);
                continue;
            }
            var dy_ref = try t.upload(y_f32);
            defer dy_ref.free();
            var dy_bf = try t.upload(y_bf16);
            defer dy_bf.free();
            var dwts = try t.upload(wts);
            defer dwts.free();
            var dh_ref = try t.upload(h0);
            defer dh_ref.free();
            var dh_got = try t.upload(h0);
            defer dh_got.free();
            if (has_sh) {
                try t.on.tf_moe_combine_gate(ptrCF(dy_ref), ptrCF(dwts), ptrCF(dsh), ptr(dbr), 2, rows, @intCast(slots), @intCast(d), null, -1, t.stream.handle);
            } else {
                try t.on.tf_moe_combine(ptrCF(dy_ref), ptrCF(dwts), ptr(dbr), 2, rows, @intCast(slots), @intCast(d), t.stream.handle);
            }
            try t.on.fn_hc_norm(ptr(dh_ref), ptr(dbr), ptr(dinj), ptr(dh_ref), ptr(dx_norm), ptrCF(dsc), 2, rows, streams, @intCast(d), eps, t.stream.handle);
            try fus.hcDownGatesK32(&t.on, 2, .{ .h = at(dx_norm), .part_sq = 0, .scale = 0, .rinv_out = 0, .w = at(dwd), .act = at(dact_ref), .inject = 0, .kind = 2, .m = rows, .streams = streams, .hidden = @intCast(d), .low = low, .nb_h = 0, .eps = eps, .m0 = 0, .m_count = rows }, t.stream.handle);
            try fus.moeCombineHc(&t.on, .{ .y = at(dy_bf), .y_kind = 2, .wts = at(dwts), .shared = if (has_sh) at(dsh) else 0, .h = at(dh_got), .inject = at(dinj), .part_sq = at(dpart), .kind = 2, .m = rows, .top_k = top_k, .wts_stride = @intCast(slots), .d = @intCast(d), .streams = streams, .m0 = 0, .shared_kind = 0 }, rows, t.stream.handle);
            try fus.hcDownGatesK32(&t.on, 2, .{ .h = at(dh_got), .part_sq = at(dpart), .scale = at(dsc), .rinv_out = 0, .w = at(dwd), .act = at(dact_got), .inject = 0, .kind = 2, .m = rows, .streams = streams, .hidden = @intCast(d), .low = low, .nb_h = @intCast(nb_h), .eps = eps, .m0 = 0, .m_count = rows }, t.stream.handle);
            try t.stream.synchronize();
            const hw = try rig.download(u16, dh_ref);
            defer gpa.free(hw);
            const hg = try rig.download(u16, dh_got);
            defer gpa.free(hg);
            const aw = try rig.download(u16, dact_ref);
            defer gpa.free(aw);
            const ag = try rig.download(u16, dact_got);
            defer gpa.free(ag);
            try std.testing.expectEqualSlices(u16, hw, hg);
            try std.testing.expectEqualSlices(u16, aw, ag);
        };
    }
}

test "exl3 prologues: hcEmbedSq matches dense_text.embed + fn_hc_norm 0-ULP bit-for-bit (D=256 & D=2048)" {
    const t = try Rig.open(1 << 20);
    defer t.close();
    var rng: rig.Rng = .{ .state = 0x6105 };
    const rows: usize = 13;
    const streams: usize = 4;
    const vocab: usize = 64;
    const low: usize = 128;
    const eps: f32 = 1e-6;
    const ids = try gpa.alloc(i32, rows * streams);
    defer gpa.free(ids);
    for (0..rows) |r| {
        const tok: i32 = @intCast((r * 7 + 3) % vocab);
        for (0..streams) |s_i| ids[r * streams + s_i] = tok;
    }
    var dids = try t.upload(ids);
    defer dids.free();

    for ([_]usize{ 256, 2048 }) |d| {
        const nb_h = @min(d, 1024) / 32;
        const table = try randomKind(&rng, vocab * d, 2);
        defer gpa.free(table);
        const sc = try randomFloats(&rng, streams * d, 1.0);
        defer gpa.free(sc);
        const w_dn = try randomKind(&rng, low * streams * d, 2);
        defer gpa.free(w_dn);
        var dtable = try t.upload(table);
        defer dtable.free();
        var dsc = try t.upload(sc);
        defer dsc.free();
        var dwd = try t.upload(w_dn);
        defer dwd.free();
        var dh_ref = try t.alloc(rows * streams * d * 2);
        defer dh_ref.free();
        var dh_got = try t.alloc(rows * streams * d * 2);
        defer dh_got.free();
        var dx_norm = try t.alloc(rows * streams * d * 2);
        defer dx_norm.free();
        var dpart = try t.alloc(rows * streams * nb_h * 4);
        defer dpart.free();
        var dact_ref = try t.alloc(rows * low * 2);
        defer dact_ref.free();
        var dact_got = try t.alloc(rows * low * 2);
        defer dact_got.free();

        try dense_text.embed(&t.on, at(dtable), at(dids), at(dh_ref), rows * streams, d, vocab, t.stream.handle);
        try t.on.fn_hc_norm(ptr(dh_ref), null, null, null, ptr(dx_norm), ptrCF(dsc), 2, rows, streams, @intCast(d), eps, t.stream.handle);
        try fus.hcDownGatesK32(&t.on, 2, .{ .h = at(dx_norm), .part_sq = 0, .scale = 0, .rinv_out = 0, .w = at(dwd), .act = at(dact_ref), .inject = 0, .kind = 2, .m = rows, .streams = streams, .hidden = @intCast(d), .low = low, .nb_h = 0, .eps = eps, .m0 = 0, .m_count = rows }, t.stream.handle);
        try fus.hc_pre.embedSq(&t.on, at(dtable), at(dids), at(dh_got), at(dpart), rows, streams, d, .{}, t.stream.handle);
        try fus.hcDownGatesK32(&t.on, 2, .{ .h = at(dh_got), .part_sq = at(dpart), .scale = at(dsc), .rinv_out = 0, .w = at(dwd), .act = at(dact_got), .inject = 0, .kind = 2, .m = rows, .streams = streams, .hidden = @intCast(d), .low = low, .nb_h = @intCast(nb_h), .eps = eps, .m0 = 0, .m_count = rows }, t.stream.handle);
        try t.stream.synchronize();
        const hw = try rig.download(u16, dh_ref);
        defer gpa.free(hw);
        const hg = try rig.download(u16, dh_got);
        defer gpa.free(hg);
        const aw = try rig.download(u16, dact_ref);
        defer gpa.free(aw);
        const ag = try rig.download(u16, dact_got);
        defer gpa.free(ag);
        try std.testing.expectEqualSlices(u16, hw, hg);
        try std.testing.expectEqualSlices(u16, aw, ag);
    }
}
