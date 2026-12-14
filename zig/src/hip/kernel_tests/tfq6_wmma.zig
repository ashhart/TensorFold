//! TFQ v6 INT8 WMMA MoE kernels against scalar tf_tfq6_moe_{gu,down}_a8: exact 0-bit parity on gfx11/gfx12.
const std = @import("std");
const core = @import("core");
const tfq6_fmt = core.tfq6_format;
const rig = @import("rig.zig");
const tfq6 = @import("../launches/tfq6.zig");

const Rig = rig.Rig;
const gpa = rig.gpa;

fn toBf16(v: f32) u16 {
    if (std.math.isNan(v)) return 0x7FC0;
    const u: u32 = @bitCast(v);
    const lsb: u32 = (u >> 16) & 1;
    return @truncate((u + 0x7fff + lsb) >> 16);
}

fn fillExpertWords(rng: *rig.Rng, rate_x2: u32, rows: u32, cols: u32, out: *std.ArrayList(u32)) !u64 {
    const off: u64 = @intCast(out.items.len);
    const n_words = try tfq6_fmt.tensorU32Words(rows, cols, rate_x2);
    const start = out.items.len;
    try out.resize(gpa, start + @as(usize, @intCast(n_words)));
    for (out.items[start..]) |*w| w.* = @truncate(rng.next());
    return off;
}

fn fillScales(rng: *rig.Rng, rows: u32, cols: u32, out: *std.ArrayList(u16)) !u32 {
    const off: u32 = @intCast(out.items.len);
    const n: usize = @intCast(tfq6_fmt.matScales(rows, cols));
    const start = out.items.len;
    try out.resize(gpa, start + n);
    // Positive finite f16 scales in [0.0625, 0.5]
    const vals = [_]u16{ 0x2C00, 0x3000, 0x3400, 0x3600, 0x3800 };
    for (out.items[start..]) |*s| s.* = vals[rng.next() % vals.len];
    return off;
}

fn fillSigns(rng: *rig.Rng, n: u32, out: *std.ArrayList(u16)) !u32 {
    const off: u32 = @intCast(out.items.len);
    const start = out.items.len;
    try out.resize(gpa, start + n);
    // IEEE-754 FP16 +-1.0 (0x3C00 / 0xBC00), decoded by tfq6_half_to_f32.
    for (out.items[start..]) |*v| v.* = if ((rng.next() & 1) == 0) 0x3C00 else 0xBC00;
    return off;
}

test "tfq6 a8 wmma gu and down match scalar a8 bit-for-bit across rates, shapes, and flags" {
    const t = try Rig.open(16 << 20);
    defer t.close();
    if (!t.on.tfq6.has_wmma) return error.SkipZigTest;

    const dims: u32 = 256;
    const x_stride: u32 = 260; // > dims and 4-element aligned for f32 vector loads
    const inter: u32 = 256;
    const x_div: u32 = 2;
    var rng: rig.Rng = .{ .state = 0x7F6A_8811_C0DE_5512 };

    var words: std.ArrayList(u32) = .empty;
    defer words.deinit(gpa);
    var scales: std.ArrayList(u16) = .empty;
    defer scales.deinit(gpa);
    var su_sv: std.ArrayList(u16) = .empty;
    defer su_sv.deinit(gpa);

    // 4 valid experts covering rates 3..12, same_su true/false, asymmetric g_su != u_su, and no su/sv.
    const cfg = [_]struct { gr: u32, ur: u32, dr: u32, same_su: bool, flags: u32 }{
        .{ .gr = 9, .ur = 9, .dr = 9, .same_su = true, .flags = 0x3F },
        .{ .gr = 6, .ur = 8, .dr = 10, .same_su = false, .flags = 0x3F },
        .{ .gr = 12, .ur = 7, .dr = 5, .same_su = true, .flags = 0x00 },
        .{ .gr = 3, .ur = 4, .dr = 11, .same_su = false, .flags = 0x19 }, // g_su=1, u_su=0, u_sv=1, d_su=1
    };
    var metas: [cfg.len]tfq6_fmt.ExpertMeta = undefined;
    for (cfg, 0..) |c, ei| {
        const gw = try fillExpertWords(&rng, c.gr, inter, dims, &words);
        const uw = try fillExpertWords(&rng, c.ur, inter, dims, &words);
        const dw = try fillExpertWords(&rng, c.dr, dims, inter, &words);
        const gs = try fillScales(&rng, inter, dims, &scales);
        const us = try fillScales(&rng, inter, dims, &scales);
        const ds = try fillScales(&rng, dims, inter, &scales);
        const g_su = try fillSigns(&rng, dims, &su_sv);
        const g_sv = try fillSigns(&rng, inter, &su_sv);
        const u_su = if (c.same_su) g_su else try fillSigns(&rng, dims, &su_sv);
        const u_sv = try fillSigns(&rng, inter, &su_sv);
        const d_su = try fillSigns(&rng, inter, &su_sv);
        const d_sv = try fillSigns(&rng, dims, &su_sv);
        metas[ei] = .{
            .gate_word_off = gw,
            .up_word_off = uw,
            .down_word_off = dw,
            .gate_sc_off = gs,
            .up_sc_off = us,
            .down_sc_off = ds,
            .gate_su_off = g_su,
            .gate_sv_off = g_sv,
            .up_su_off = u_su,
            .up_sv_off = u_sv,
            .down_su_off = d_su,
            .down_sv_off = d_sv,
            .gate_rate_x2 = c.gr,
            .up_rate_x2 = c.ur,
            .down_rate_x2 = c.dr,
            .flags = c.flags,
        };
    }

    // Cover nrows = 0, 1, 7, 16, 17, 32, 33, 65 + invalid experts (eid=-1 and eid>=experts, nrows>8).
    const specs = [_]struct { eid: i32, nrows: i32 }{
        .{ .eid = 0, .nrows = 65 },
        .{ .eid = 1, .nrows = 33 },
        .{ .eid = 2, .nrows = 17 },
        .{ .eid = 3, .nrows = 19 },
        .{ .eid = 0, .nrows = 32 },
        .{ .eid = 1, .nrows = 16 },
        .{ .eid = 2, .nrows = 7 },
        .{ .eid = 0, .nrows = 1 },
        .{ .eid = 0, .nrows = 0 },
        .{ .eid = 4, .nrows = 11 }, // invalid >= experts, >8 rows (multi-pass zeroing loop)
        .{ .eid = -1, .nrows = 5 }, // invalid negative sentinel
    };
    var total_pairs: usize = 0;
    for (specs) |sp| total_pairs += @intCast(sp.nrows);
    const n_tokens: usize = (total_pairs + x_div - 1) / x_div;

    var items_h: [specs.len * 3]i32 = undefined;
    const members_h = try gpa.alloc(i32, total_pairs);
    defer gpa.free(members_h);
    // Fill with a deterministic non-identity permutation of [0, total_pairs).
    for (members_h, 0..) |*m, idx| m.* = @intCast(idx);
    var p_idx: usize = total_pairs;
    while (p_idx > 1) {
        p_idx -= 1;
        const j: usize = @intCast(rng.next() % (p_idx + 1));
        std.mem.swap(i32, &members_h[p_idx], &members_h[j]);
    }
    var cursor: usize = 0;
    for (specs, 0..) |sp, idx| {
        items_h[idx * 3 + 0] = sp.eid;
        items_h[idx * 3 + 1] = @intCast(cursor);
        items_h[idx * 3 + 2] = sp.nrows;
        cursor += @intCast(sp.nrows);
    }

    const x_bf16 = try gpa.alloc(u16, n_tokens * x_stride);
    defer gpa.free(x_bf16);
    const x_f32 = try gpa.alloc(f32, n_tokens * x_stride);
    defer gpa.free(x_f32);
    for (0..n_tokens) |tok| {
        for (0..x_stride) |col| {
            const v: f32 = if (tok == 0)
                0.0 // all-zero row
            else if (tok == 1 and col == 3)
                std.math.nan(f32)
            else if (tok == 2 and col == 17)
                std.math.inf(f32)
            else if (tok == 3 and col == 5)
                -std.math.inf(f32)
            else
                rng.unit() * 2.5;
            x_f32[tok * x_stride + col] = v;
            x_bf16[tok * x_stride + col] = toBf16(v);
        }
    }

    var d_words = try t.upload(words.items);
    defer d_words.free();
    var d_scales = try t.upload(scales.items);
    defer d_scales.free();
    var d_su_sv = try t.upload(su_sv.items);
    defer d_su_sv.free();
    var d_metas = try t.upload(metas[0..]);
    defer d_metas.free();
    var d_items = try t.upload(items_h[0..]);
    defer d_items.free();
    var d_members = try t.upload(members_h);
    defer d_members.free();
    var d_x_bf16 = try t.upload(x_bf16);
    defer d_x_bf16.free();
    var d_x_f32 = try t.upload(x_f32);
    defer d_x_f32.free();

    const layer: tfq6.Layer = .{
        .words = rig.at(d_words),
        .scales = rig.at(d_scales),
        .su_sv = rig.at(d_su_sv),
        .metas = rig.at(d_metas),
        .dims = dims,
        .inter = inter,
        .experts = cfg.len,
        .prefers_a8 = true,
    };

    var d_act_ref = try t.alloc(total_pairs * inter * 4);
    defer d_act_ref.free();
    var d_act_wmma = try t.alloc(total_pairs * inter * 4);
    defer d_act_wmma.free();
    var d_y_ref = try t.alloc(total_pairs * dims * 4);
    defer d_y_ref.free();
    var d_y_wmma = try t.alloc(total_pairs * dims * 4);
    defer d_y_wmma.free();

    const flag_cases = [_]struct { gu: tfq6.Flags, dn: tfq6.Flags, act_mode: tfq6_fmt.MoeActMode, p0: f32, p1: f32 }{
        .{ .gu = .{ .in_f32 = false, .out_f32 = false }, .dn = .{ .in_f32 = false, .out_f32 = true }, .act_mode = .swiglu_plain, .p0 = 0, .p1 = 0 },
        .{ .gu = .{ .in_f32 = true, .out_f32 = true }, .dn = .{ .in_f32 = true, .out_f32 = false }, .act_mode = .swiglu_softcap, .p0 = 1.702, .p1 = 7.0 },
        .{ .gu = .{ .in_f32 = false, .out_f32 = false }, .dn = .{ .in_f32 = false, .out_f32 = false }, .act_mode = .swiglu_clamp, .p0 = 7.0, .p1 = 0 },
    };

    const act_fill = try gpa.alloc(u8, total_pairs * inter * 4);
    defer gpa.free(act_fill);
    @memset(act_fill, 0xA5);
    const y_fill = try gpa.alloc(u8, total_pairs * dims * 4);
    defer gpa.free(y_fill);
    @memset(y_fill, 0x5A);

    for (flag_cases) |fc| {
        const x_ptr = if (fc.gu.in_f32) rig.at(d_x_f32) else rig.at(d_x_bf16);
        const act_bytes = total_pairs * inter * (if (fc.gu.out_f32) @as(usize, 4) else 2);
        const y_bytes = total_pairs * dims * (if (fc.dn.out_f32) @as(usize, 4) else 2);
        try d_act_ref.upload(0, act_fill[0..act_bytes]);
        try d_act_wmma.upload(0, act_fill[0..act_bytes]);
        try d_y_ref.upload(0, y_fill[0..y_bytes]);
        try d_y_wmma.upload(0, y_fill[0..y_bytes]);

        try tfq6.moeGuWith(&t.r, t.on.tfq6.moe_gu_a8, layer, x_ptr, rig.at(d_items), rig.at(d_members), rig.at(d_act_ref), specs.len, x_div, x_stride, fc.act_mode, fc.p0, fc.p1, fc.gu, t.stream.handle);
        try tfq6.moeGuWith(&t.r, t.on.tfq6.moe_gu_a8_wmma, layer, x_ptr, rig.at(d_items), rig.at(d_members), rig.at(d_act_wmma), specs.len, x_div, x_stride, fc.act_mode, fc.p0, fc.p1, fc.gu, t.stream.handle);
        try tfq6.moeDownWith(&t.r, t.on.tfq6.moe_down_a8, layer, rig.at(d_act_ref), rig.at(d_items), rig.at(d_members), rig.at(d_y_ref), specs.len, fc.dn, t.stream.handle);
        try tfq6.moeDownWith(&t.r, t.on.tfq6.moe_down_a8_wmma, layer, rig.at(d_act_wmma), rig.at(d_items), rig.at(d_members), rig.at(d_y_wmma), specs.len, fc.dn, t.stream.handle);
        try t.stream.synchronize();

        const act_ref = try gpa.alloc(u8, act_bytes);
        defer gpa.free(act_ref);
        const act_wmma = try gpa.alloc(u8, act_bytes);
        defer gpa.free(act_wmma);
        try d_act_ref.download(0, act_ref);
        try d_act_wmma.download(0, act_wmma);
        try std.testing.expectEqualSlices(u8, act_ref, act_wmma);

        const y_ref = try gpa.alloc(u8, y_bytes);
        defer gpa.free(y_ref);
        const y_wmma = try gpa.alloc(u8, y_bytes);
        defer gpa.free(y_wmma);
        try d_y_ref.download(0, y_ref);
        try d_y_wmma.download(0, y_wmma);
        try std.testing.expectEqualSlices(u8, y_ref, y_wmma);
    }

    // Verify su_sv == 0 (null device pointer) when no su/sv flags are set (expert 2).
    const null_specs = [_]i32{ 2, 0, 17 };
    var d_null_items = try t.upload(null_specs[0..]);
    defer d_null_items.free();
    var null_layer = layer;
    null_layer.su_sv = 0;
    try tfq6.moeGuWith(&t.r, t.on.tfq6.moe_gu_a8, null_layer, rig.at(d_x_bf16), rig.at(d_null_items), rig.at(d_members), rig.at(d_act_ref), 1, x_div, x_stride, .swiglu_plain, 0, 0, .{}, t.stream.handle);
    try tfq6.moeGuWith(&t.r, t.on.tfq6.moe_gu_a8_wmma, null_layer, rig.at(d_x_bf16), rig.at(d_null_items), rig.at(d_members), rig.at(d_act_wmma), 1, x_div, x_stride, .swiglu_plain, 0, 0, .{}, t.stream.handle);
    try t.stream.synchronize();
    const act_ref_n = try gpa.alloc(u8, total_pairs * inter * 2);
    defer gpa.free(act_ref_n);
    const act_wmma_n = try gpa.alloc(u8, total_pairs * inter * 2);
    defer gpa.free(act_wmma_n);
    try d_act_ref.download(0, act_ref_n);
    try d_act_wmma.download(0, act_wmma_n);
    try std.testing.expectEqualSlices(u8, act_ref_n, act_wmma_n);
}

fn runFusedParityShape(t: *Rig, dims: u32, inter: u32, seed: u64) !void {
    const x_stride: u32 = dims + 4;
    const x_div: u32 = 2;
    var rng: rig.Rng = .{ .state = seed };

    var words: std.ArrayList(u32) = .empty;
    defer words.deinit(gpa);
    var scales: std.ArrayList(u16) = .empty;
    defer scales.deinit(gpa);
    var su_sv: std.ArrayList(u16) = .empty;
    defer su_sv.deinit(gpa);

    const cfg = [_]struct { gr: u32, ur: u32, dr: u32, same_su: bool, flags: u32 }{
        .{ .gr = 9, .ur = 9, .dr = 9, .same_su = true, .flags = 0x3F },
        .{ .gr = 10, .ur = 8, .dr = 10, .same_su = false, .flags = 0x3F },
        .{ .gr = 12, .ur = 7, .dr = 5, .same_su = true, .flags = 0x00 },
        .{ .gr = 3, .ur = 4, .dr = 11, .same_su = false, .flags = 0x19 }, // g_su=1, u_su=0
        .{ .gr = 6, .ur = 10, .dr = 12, .same_su = false, .flags = 0x24 }, // g_su=0, u_su=1, d_sv=1
    };
    var metas: [cfg.len]tfq6_fmt.ExpertMeta = undefined;
    for (cfg, 0..) |c, ei| {
        const gw = try fillExpertWords(&rng, c.gr, inter, dims, &words);
        const uw = try fillExpertWords(&rng, c.ur, inter, dims, &words);
        const dw = try fillExpertWords(&rng, c.dr, dims, inter, &words);
        const gs = try fillScales(&rng, inter, dims, &scales);
        const us = try fillScales(&rng, inter, dims, &scales);
        const ds = try fillScales(&rng, dims, inter, &scales);
        const g_su = try fillSigns(&rng, dims, &su_sv);
        const g_sv = try fillSigns(&rng, inter, &su_sv);
        const u_su = if (c.same_su) g_su else try fillSigns(&rng, dims, &su_sv);
        const u_sv = try fillSigns(&rng, inter, &su_sv);
        const d_su = try fillSigns(&rng, inter, &su_sv);
        const d_sv = try fillSigns(&rng, dims, &su_sv);
        metas[ei] = .{
            .gate_word_off = gw,
            .up_word_off = uw,
            .down_word_off = dw,
            .gate_sc_off = gs,
            .up_sc_off = us,
            .down_sc_off = ds,
            .gate_su_off = g_su,
            .gate_sv_off = g_sv,
            .up_su_off = u_su,
            .up_sv_off = u_sv,
            .down_su_off = d_su,
            .down_sv_off = d_sv,
            .gate_rate_x2 = c.gr,
            .up_rate_x2 = c.ur,
            .down_rate_x2 = c.dr,
            .flags = c.flags,
        };
    }

    // Cover both panel sizes, partial output bands and multi-pass zeroing of invalid experts.
    const specs = [_]struct { eid: i32, nrows: i32 }{
        .{ .eid = 3, .nrows = 129 },
        .{ .eid = 1, .nrows = 128 },
        .{ .eid = 4, .nrows = 97 },
        .{ .eid = 4, .nrows = 65 },
        .{ .eid = 0, .nrows = 64 },
        .{ .eid = 2, .nrows = 63 },
        .{ .eid = 4, .nrows = 49 },
        .{ .eid = 3, .nrows = 48 },
        .{ .eid = 1, .nrows = 33 },
        .{ .eid = 0, .nrows = 32 },
        .{ .eid = 4, .nrows = 31 },
        .{ .eid = 2, .nrows = 17 },
        .{ .eid = 3, .nrows = 16 },
        .{ .eid = 4, .nrows = 15 },
        .{ .eid = 0, .nrows = 7 },
        .{ .eid = 1, .nrows = 1 },
        .{ .eid = 0, .nrows = 0 },
        .{ .eid = 5, .nrows = 21 }, // invalid >= experts, >16 rows
        .{ .eid = -1, .nrows = 19 }, // invalid negative sentinel, >16 rows
    };
    var total_pairs: usize = 0;
    for (specs) |sp| total_pairs += @intCast(sp.nrows);
    const n_tokens: usize = (total_pairs + x_div - 1) / x_div;

    var items_h: [specs.len * 3]i32 = undefined;
    const members_h = try gpa.alloc(i32, total_pairs);
    defer gpa.free(members_h);
    for (members_h, 0..) |*m, idx| m.* = @intCast(idx);
    var p_idx: usize = total_pairs;
    while (p_idx > 1) {
        p_idx -= 1;
        const j: usize = @intCast(rng.next() % (p_idx + 1));
        std.mem.swap(i32, &members_h[p_idx], &members_h[j]);
    }
    var cursor: usize = 0;
    for (specs, 0..) |sp, idx| {
        items_h[idx * 3 + 0] = sp.eid;
        items_h[idx * 3 + 1] = @intCast(cursor);
        items_h[idx * 3 + 2] = sp.nrows;
        cursor += @intCast(sp.nrows);
    }

    const x_bf16 = try gpa.alloc(u16, n_tokens * x_stride);
    defer gpa.free(x_bf16);
    const x_f32 = try gpa.alloc(f32, n_tokens * x_stride);
    defer gpa.free(x_f32);
    for (0..n_tokens) |tok| {
        for (0..x_stride) |col| {
            const v: f32 = if (tok == 0)
                0.0
            else if (tok == 1 and col == 3)
                std.math.nan(f32)
            else if (tok == 2 and col == 17)
                std.math.inf(f32)
            else if (tok == 3 and col == 5)
                -std.math.inf(f32)
            else
                rng.unit() * 2.5;
            x_f32[tok * x_stride + col] = v;
            x_bf16[tok * x_stride + col] = toBf16(v);
        }
    }

    var d_words = try t.upload(words.items);
    defer d_words.free();
    var d_scales = try t.upload(scales.items);
    defer d_scales.free();
    var d_su_sv = try t.upload(su_sv.items);
    defer d_su_sv.free();
    var d_metas = try t.upload(metas[0..]);
    defer d_metas.free();
    var d_items = try t.upload(items_h[0..]);
    defer d_items.free();
    var d_members = try t.upload(members_h);
    defer d_members.free();
    var d_x_bf16 = try t.upload(x_bf16);
    defer d_x_bf16.free();
    var d_x_f32 = try t.upload(x_f32);
    defer d_x_f32.free();

    const layer: tfq6.Layer = .{
        .words = rig.at(d_words),
        .scales = rig.at(d_scales),
        .su_sv = rig.at(d_su_sv),
        .metas = rig.at(d_metas),
        .dims = dims,
        .inter = inter,
        .experts = cfg.len,
        .prefers_a8 = true,
    };

    const y_cap_bytes = total_pairs * dims * 4;
    const dn_bytes = tfq6.fusedDownScratchBytes(total_pairs, inter).?;
    var d_act_ref = try t.alloc(total_pairs * inter * 4);
    defer d_act_ref.free();
    var d_y_ref = try t.alloc(y_cap_bytes);
    defer d_y_ref.free();
    var d_y_fused = try t.alloc(y_cap_bytes);
    defer d_y_fused.free();
    var d_dn_scratch = try t.alloc(dn_bytes);
    defer d_dn_scratch.free();

    const gu_sc = tfq6.fusedGuScratch(rig.at(d_y_fused), y_cap_bytes, total_pairs, dims).?;
    const dn_sc = tfq6.fusedDownScratch(rig.at(d_dn_scratch), total_pairs, inter).?;

    const cases = [_]struct { gu: tfq6.Flags, dn: tfq6.Flags, act_mode: tfq6_fmt.MoeActMode, p0: f32, p1: f32 }{
        .{ .gu = .{ .in_f32 = false, .out_f32 = false }, .dn = .{ .in_f32 = false, .out_f32 = true }, .act_mode = .swiglu_plain, .p0 = 0, .p1 = 0 },
        .{ .gu = .{ .in_f32 = true, .out_f32 = true }, .dn = .{ .in_f32 = true, .out_f32 = false }, .act_mode = .swiglu_softcap, .p0 = 1.702, .p1 = 7.0 },
        .{ .gu = .{ .in_f32 = false, .out_f32 = false }, .dn = .{ .in_f32 = false, .out_f32 = false }, .act_mode = .swiglu_clamp, .p0 = 7.0, .p1 = 0 },
    };

    const y_fill = try gpa.alloc(u8, y_cap_bytes);
    defer gpa.free(y_fill);
    @memset(y_fill, 0x5A);

    for (cases) |fc| {
        const x_ptr = if (fc.gu.in_f32) rig.at(d_x_f32) else rig.at(d_x_bf16);
        const y_bytes = total_pairs * dims * (if (fc.dn.out_f32) @as(usize, 4) else 2);
        try d_y_ref.upload(0, y_fill[0..y_bytes]);
        try d_y_fused.upload(0, y_fill[0..y_cap_bytes]);

        try tfq6.moeGuWith(&t.r, t.on.tfq6.moe_gu_a8, layer, x_ptr, rig.at(d_items), rig.at(d_members), rig.at(d_act_ref), specs.len, x_div, x_stride, fc.act_mode, fc.p0, fc.p1, fc.gu, t.stream.handle);
        try tfq6.moeDownWith(&t.r, t.on.tfq6.moe_down_a8, layer, rig.at(d_act_ref), rig.at(d_items), rig.at(d_members), rig.at(d_y_ref), specs.len, fc.dn, t.stream.handle);

        try tfq6.moePrepGuA8(&t.r, t.on.tfq6, layer, x_ptr, rig.at(d_items), rig.at(d_members), gu_sc, specs.len, x_div, x_stride, fc.gu, t.stream.handle);
        try tfq6.moeGuA8WmmaFused(&t.r, t.on.tfq6, layer, gu_sc, rig.at(d_items), dn_sc, specs.len, fc.act_mode, fc.p0, fc.p1, fc.gu, t.stream.handle);
        try tfq6.moeDownA8WmmaFused(&t.r, t.on.tfq6, layer, dn_sc, rig.at(d_items), rig.at(d_members), rig.at(d_y_fused), specs.len, fc.dn, t.stream.handle);
        try t.stream.synchronize();

        const y_ref = try gpa.alloc(u8, y_bytes);
        defer gpa.free(y_ref);
        const y_got = try gpa.alloc(u8, y_bytes);
        defer gpa.free(y_got);
        try d_y_ref.download(0, y_ref);
        try d_y_fused.download(0, y_got);
        try std.testing.expectEqualSlices(u8, y_ref, y_got);
    }

    // Verify su_sv == 0 (null device pointer) when no su/sv flags are set (expert 2).
    const null_specs = [_]i32{ 2, 0, 65 };
    var d_null_items = try t.upload(null_specs[0..]);
    defer d_null_items.free();
    var null_layer = layer;
    null_layer.su_sv = 0;
    try d_y_ref.upload(0, y_fill[0..y_cap_bytes]);
    try d_y_fused.upload(0, y_fill[0..y_cap_bytes]);
    try tfq6.moeGuWith(&t.r, t.on.tfq6.moe_gu_a8, null_layer, rig.at(d_x_bf16), rig.at(d_null_items), rig.at(d_members), rig.at(d_act_ref), 1, x_div, x_stride, .swiglu_plain, 0, 0, .{}, t.stream.handle);
    try tfq6.moeDownWith(&t.r, t.on.tfq6.moe_down_a8, null_layer, rig.at(d_act_ref), rig.at(d_null_items), rig.at(d_members), rig.at(d_y_ref), 1, .{ .out_f32 = true }, t.stream.handle);
    try tfq6.moePrepGuA8(&t.r, t.on.tfq6, null_layer, rig.at(d_x_bf16), rig.at(d_null_items), rig.at(d_members), gu_sc, 1, x_div, x_stride, .{}, t.stream.handle);
    try tfq6.moeGuA8WmmaFused(&t.r, t.on.tfq6, null_layer, gu_sc, rig.at(d_null_items), dn_sc, 1, .swiglu_plain, 0, 0, .{}, t.stream.handle);
    try tfq6.moeDownA8WmmaFused(&t.r, t.on.tfq6, null_layer, dn_sc, rig.at(d_null_items), rig.at(d_members), rig.at(d_y_fused), 1, .{ .out_f32 = true }, t.stream.handle);
    try t.stream.synchronize();

    // Only rows written by the single 65-row item (members_h[0..65]) are guaranteed written; compare those exact rows.
    const y_ref_n = try gpa.alloc(u8, y_cap_bytes);
    defer gpa.free(y_ref_n);
    const y_got_n = try gpa.alloc(u8, y_cap_bytes);
    defer gpa.free(y_got_n);
    try d_y_ref.download(0, y_ref_n);
    try d_y_fused.download(0, y_got_n);
    const row_bytes = dims * 4;
    for (members_h[0..65]) |pair_i| {
        const off = @as(usize, @intCast(pair_i)) * row_bytes;
        try std.testing.expectEqualSlices(u8, y_ref_n[off .. off + row_bytes], y_got_n[off .. off + row_bytes]);
    }
}

test "tfq6 a8 fused wmma v2 matches scalar a8 bit-for-bit across rectangular shapes, nbc=1, panel boundaries, and y aliasing" {
    const t = try Rig.open(32 << 20);
    defer t.close();
    if (!t.on.tfq6.has_wmma) return error.SkipZigTest;
    try runFusedParityShape(t, 256, 128, 0x51C0_F05E_D202_6BEE);
    try runFusedParityShape(t, 128, 256, 0x7A11_C0DE_9102_3344);
    try runFusedParityShape(t, 2048, 512, 0xB480_4B73_6A9E_74A1);
}
