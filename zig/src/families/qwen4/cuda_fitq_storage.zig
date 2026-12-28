//! Device admission mirrors FITQ repacking, dense tables, routed descriptors and shared work buffers.
const std = @import("std");
const contract = @import("cuda_fitq_contract.zig");
const cfg = @import("config.zig");
const fq = @import("core").checkpoint.fitq_model.format;

pub fn add(a: usize, b: usize) !usize {
    return std.math.add(usize, a, b);
}
fn mul(a: usize, b: usize) !usize {
    return std.math.mul(usize, a, b);
}
fn product(ns: []const usize) !usize {
    var n: usize = 1;
    for (ns) |v| n = try mul(n, v);
    return n;
}
fn sum(ns: []const usize) !usize {
    var n: usize = 0;
    for (ns) |v| n = try add(n, v);
    return n;
}
pub fn alignUp(n: usize, a: usize) !usize {
    if (a == 0 or !std.math.isPowerOfTwo(a)) return error.FitqShape;
    const mask = a - 1;
    return (try add(n, mask)) & ~mask;
}
pub fn cap(rows: usize) u32 {
    return @intCast(@min(@max(rows, 1), 2048));
}
pub fn code(comptime C: type, r: *const contract.Record) !C.fitq.Code {
    if (r.kind == .plain8) return .plain8;
    if (r.kind != .@"packed") return error.UnsupportedFitqKind;
    if (r.code2) |c2| return switch (c2) {
        .fq2 => .fq2,
        .fq2p5 => .fq2p5,
        .fq3 => .fq3,
        .fq3p5 => .t3p5,
        .fq4 => .t4,
        .fq5 => .t5,
        .fq5p5 => .fq5p5,
        .fq6 => .fq6,
        else => error.UnsupportedFitqCode,
    };
    return std.meta.stringToEnum(C.fitq.Code, @tagName(r.code orelse return error.UnsupportedFitqCode)) orelse
        error.UnsupportedFitqCode;
}

fn matrixRows(p: contract.Projection) !u32 {
    const n = try add(p.first.shape[0], if (p.second) |r| r.shape[0] else 0);
    if (n > std.math.maxInt(i32) - 127) return error.Overflow;
    return @intCast(n);
}
fn matrixCols(p: contract.Projection) !u32 {
    const k = p.first.shape[1];
    if (k > 32768) return error.FitqShape;
    return @intCast(k);
}
fn rawBytes(p: contract.Projection) !usize {
    const first = contract.rawBytes(p.first).len;
    const raw = if (p.second) |r| try add(try alignUp(first, 16), contract.rawBytes(r).len) else first;
    if (!p.first.s_row_f32) return raw;
    const s0 = p.first.parts.s_row.len;
    const scales = if (p.second) |r| try add(try alignUp(s0, 16), r.parts.s_row.len) else s0;
    return add(try alignUp(raw, 16), scales);
}

pub fn matrixBytes(comptime C: type, p: contract.Projection, dense: bool) !usize {
    return (try MatrixLayout.of(C, p, dense, 0)).end;
}

pub const MatrixLayout = struct {
    weight: usize,
    scales: usize,
    output_signs: ?usize = null,
    sums: ?usize = null,
    end: usize,

    pub fn of(comptime C: type, p: contract.Projection, dense: bool, start: usize) !MatrixLayout {
        const n = try matrixRows(p);
        const k = try matrixCols(p);
        const cd = try code(C, p.first);
        const weight = try alignUp(start, 256);
        if (n == 0 or k == 0 or n % 16 != 0 or k % 16 != 0) return error.FitqShape;
        const packed_bytes = try product(&.{ (try alignUp(n, 128)) / 128, (try alignUp(k, 64)) / 64, cd.words(), 32, 4 });
        const scales = try alignUp(try add(weight, packed_bytes), 16);
        var m: MatrixLayout = .{ .weight = weight, .scales = scales, .end = try add(scales, try mul(n, 2)) };
        if (p.first.rot_out > 1) {
            m.output_signs = try alignUp(m.end, 16);
            m.end = try add(m.output_signs.?, try mul((try add(n, 31)) / 32, 4));
        }
        if (dense and cd.hasVsum()) {
            m.sums = try alignUp(m.end, 16);
            m.end = try add(m.sums.?, try mul(try alignUp(n, 128), 4));
        }
        return m;
    }
};

pub fn layerBytes(comptime C: type, list: []const contract.Expert) !usize {
    if (list.len == 0) return error.FitqShape;
    var mixed = false;
    for (list) |e| mixed = mixed or try code(C, e.gu.first) != try code(C, list[0].gu.first) or
        try code(C, e.down.first) != try code(C, list[0].down.first);
    const r = list[0].down.first;
    const words = (try add(r.shape[1], 31)) / 32;
    return sum(&.{
        try product(&.{ 2, list.len, @sizeOf(C.fitq.moe.W) }),
        if (r.rot_in > 1) try product(&.{ list.len, words, 4 }) else 0,
        if (mixed) try mul(2, list.len) else 0,
    });
}

pub fn expertOutputBytes(rows: usize, slots: usize, dims: usize) !usize {
    return product(&.{ rows, slots, dims, @sizeOf(f32) });
}

pub fn moeWorkBytes(comptime C: type, rows: u32, slots: usize, experts: usize, width: usize, dims: usize) !usize {
    const host = C.fitq.host;
    const pairs = try mul(rows, slots);
    const nseg = try add(@min(pairs, try add(experts, 1)), pairs / C.fitq.moe.tile);
    const lens = [_]usize{
        try mul(rows, try alignUp(dims, 64)),
        try mul(rows, 4),
        try mul(rows, 4),
        try product(&.{ pairs, 2, width, 2 }),
        try product(&.{ pairs, width, 2 }),
        try mul(pairs, try alignUp(width, 64)),
        try mul(pairs, 4),
        try mul(pairs, 4),
        try product(&.{ pairs, dims, 2 }),
        try mul(pairs, 4),
        try mul(pairs, 4),
        try mul(nseg, @sizeOf(host.Seg)),
        try mul(nseg, @sizeOf(host.Seg)),
        try product(&.{ 1024, host.decode_rows, 128, 4 }),
        try mul(1024, 4),
        try add(try product(&.{ 2, C.fitq.moe.mix_max, nseg, 12 }), try product(&.{ 2, C.fitq.moe.mix_max, 8 })),
        try product(&.{ C.fitq.moe.mix_max, nseg, @sizeOf(host.Seg) }),
        try product(&.{ C.fitq.moe.mix_max, nseg, @sizeOf(host.Seg) }),
    };
    var at: usize = 256;
    for (lens) |n| at = try alignUp(try add(at, n), 256);
    return at;
}

fn sameSign(a: ?[]const u8, b: ?[]const u8) bool {
    if (a) |x| return if (b) |y| std.mem.eql(u8, x, y) else false;
    return b == null;
}

fn sameGroupMember(a: *const contract.Record, b: *const contract.Record, suf_a: []const u8, suf_b: []const u8) bool {
    if (!std.mem.endsWith(u8, b.name, suf_b)) return false;
    if (!std.mem.eql(u8, a.name[0 .. a.name.len - suf_a.len], b.name[0 .. b.name.len - suf_b.len])) return false;
    return a.shape[1] == b.shape[1] and a.rot_in == b.rot_in and a.kind == b.kind and
        a.code == b.code and a.code2 == b.code2 and sameSign(a.sign_in, b.sign_in);
}

/// Coalesced dense projection group length starting at `dense[i]` (0 when not a group start).
pub fn denseGroupLen(dense: []const contract.Projection, i: usize) usize {
    const r0 = dense[i].first;
    if (dense[i].second != null) return 0;
    const g_suf = ".mlp.shared_expert.gate_proj.weight";
    const u_suf = ".mlp.shared_expert.up_proj.weight";
    if (std.mem.endsWith(u8, r0.name, g_suf) and i + 1 < dense.len and dense[i + 1].second == null and
        sameGroupMember(r0, dense[i + 1].first, g_suf, u_suf)) return 2;
    const qkv_suf = ".linear_attn.in_proj_qkv.weight";
    const z_suf = ".linear_attn.in_proj_z.weight";
    if (std.mem.endsWith(u8, r0.name, qkv_suf) and i + 1 < dense.len and dense[i + 1].second == null and
        sameGroupMember(r0, dense[i + 1].first, qkv_suf, z_suf)) return 2;
    const q_suf = ".self_attn.q_proj.weight";
    const k_suf = ".self_attn.k_proj.weight";
    const v_suf = ".self_attn.v_proj.weight";
    if (std.mem.endsWith(u8, r0.name, q_suf) and i + 2 < dense.len and dense[i + 1].second == null and dense[i + 2].second == null and
        sameGroupMember(r0, dense[i + 1].first, q_suf, k_suf) and sameGroupMember(r0, dense[i + 2].first, q_suf, v_suf)) return 3;
    return 0;
}

pub const Plan = struct {
    buf: usize = 0,
    staging: usize = 256,
    ones: usize = 256,
    dense_work: usize = 0,
    dense_once: usize = 0,
    moe_work: usize = 0,
    expert_out: usize = 0,
    tables: usize = 0,
    router: usize = 0,
    count: usize = 0,

    pub fn of(comptime C: type, inv: contract.Inventory, index: fq.Index, c: *const cfg.Config, rows: usize, sms: u32) !Plan {
        if (sms == 0) return error.FitqShape;
        _ = try std.math.mul(u32, sms, 2);
        const host = C.fitq.host;
        const cap_rows = cap(rows);
        var p: Plan = .{ .count = inv.dense.len };
        for (index.records) |r| if (r.kind == .signs) {
            p.buf = try add(try alignUp(p.buf, 16), r.parts.bits.len);
        };
        var k_most: u32 = 0;
        var acc: usize = 0;
        var cnt: usize = 0;
        var narrow: usize = 0;
        var seg_bytes: usize = 0;
        for (inv.dense) |m| {
            try p.addMatrix(C, m, true);
            const n = try matrixRows(m);
            const k = try matrixCols(m);
            const cd = try code(C, m.first);
            const n128 = try alignUp(n, 128);
            const nb: u32 = @intCast(n128 / 128);
            k_most = @max(k_most, k);
            acc = @max(acc, try alignUp(host.segAccBytes(cd, n, k, sms), 256));
            cnt = @max(cnt, try alignUp(try product(&.{ 4, nb, 4 }), 256));
            if (host.narrowFits(nb, 1, sms) and host.narrowFrom(cd) != null) {
                const splits = host.narrowSplitsMost(@intCast((try add(k, 63)) / 64), nb, sms);
                narrow = @max(narrow, try alignUp(try product(&.{ @max(splits, 1), host.decode_rows, n128, 4 }), 256));
            }
            seg_bytes = try add(seg_bytes, try alignUp(@sizeOf(host.Seg), 256));
            const call_cap: u32 = if (n >= 65536) @min(cap_rows, 128) else cap_rows;
            if (call_cap >= 384 and cd != .plain8 and (C.fitq.dense.onceFits(nb, call_cap, sms) or C.fitq.dense.onceCompactFits(nb, call_cap))) {
                p.dense_once = @max(p.dense_once, host.onceBytes(nb, k));
            }
        }
        for (inv.dense, 0..) |_, gi| {
            const gn = denseGroupLen(inv.dense, gi);
            if (gn < 2) continue;
            var g_acc: usize = 0;
            var g_cnt: usize = 0;
            var g_narrow: usize = 0;
            var g_nb: u32 = 0;
            const k0 = try matrixCols(inv.dense[gi]);
            const cd0 = try code(C, inv.dense[gi].first);
            for (inv.dense[gi .. gi + gn]) |gm| {
                const n = try matrixRows(gm);
                const k = try matrixCols(gm);
                const cd = try code(C, gm.first);
                const n128 = try alignUp(n, 128);
                const nb: u32 = @intCast(n128 / 128);
                g_acc = try add(g_acc, try alignUp(host.segAccBytes(cd, n, k, sms), 256));
                g_cnt = try add(g_cnt, try alignUp(try product(&.{ 4, nb, 4 }), 256));
                if (host.narrowFits(nb, 1, sms) and host.narrowFrom(cd) != null) {
                    const splits = host.narrowSplitsMost(@intCast((try add(k, 63)) / 64), nb, sms);
                    g_narrow = try add(g_narrow, try alignUp(try product(&.{ @max(splits, 1), host.decode_rows, n128, 4 }), 256));
                }
                g_nb += nb;
            }
            acc = @max(acc, g_acc);
            cnt = @max(cnt, g_cnt);
            narrow = @max(narrow, g_narrow);
            seg_bytes = try add(seg_bytes, try alignUp(try mul(gn, @sizeOf(host.Seg)), 256));
            if (cap_rows >= 384 and cd0 != .plain8 and (C.fitq.dense.onceFits(g_nb, cap_rows, sms) or C.fitq.dense.onceCompactFits(g_nb, cap_rows))) {
                p.dense_once = @max(p.dense_once, host.onceBytes(g_nb, k0));
            }
        }
        if (inv.dense.len > 0) {
            const input = try add(try mul(cap_rows, try alignUp(k_most, 64)), try product(&.{ 2, cap_rows, 4 }));
            p.dense_work = @max(256, try sum(&.{
                try alignUp(input, 256),
                acc,
                cnt,
                try alignUp(host.rot_spread_bytes, 256),
                narrow,
                seg_bytes,
            }));
        }
        for (inv.layers) |l| {
            for (l) |e| {
                try p.addMatrix(C, e.gu, false);
                try p.addMatrix(C, e.down, false);
            }
            p.tables = try add(p.tables, try layerBytes(C, l));
        }
        p.buf = try alignUp(@max(p.buf, 256), 256);
        if (inv.layers.len > 0) {
            p.moe_work = try moeWorkBytes(C, cap_rows, c.top_k, c.experts, c.intermediate, c.hidden);
            p.expert_out = try expertOutputBytes(cap_rows, c.top_k, c.hidden);
            p.router = (try @import("cuda_safetensors_experts.zig").planLayout(cap_rows, try add(c.experts, 1), C.grouped.small)).total;
        }
        _ = try p.required();
        return p;
    }

    fn addMatrix(p: *Plan, comptime C: type, m: contract.Projection, dense: bool) !void {
        p.buf = (try MatrixLayout.of(C, m, dense, p.buf)).end;
        p.staging = @max(p.staging, try alignUp(try rawBytes(m), 256));
        if (dense) p.ones = @max(p.ones, try alignUp(try matrixCols(m), 64));
    }
    pub fn kept(p: Plan) !usize {
        return sum(&.{ p.buf, p.dense_work, p.dense_once, p.moe_work, p.expert_out, p.tables, p.router });
    }
    pub fn required(p: Plan) !usize {
        return sum(&.{ try p.kept(), p.staging, p.ones });
    }
};
