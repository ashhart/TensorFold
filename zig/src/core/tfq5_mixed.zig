//! TFQ5 per-128-row-block mixed rate (`FLAG_PER_ROWBLK_RATE`) and per-expert MoE metadata & CPU fp64 references.
const std = @import("std");
const tfq5 = @import("tfq5_format.zig");
const ranges = @import("tfq_ranges.zig");

pub const Error = tfq5.Error;

pub const RowblkMeta = struct {
    rates: []const u8,
    word_offs: []align(1) const u64,
};

pub const MoeProj = enum { gate, up, down };

pub const MoeActMode = enum(u32) {
    swiglu_clamp = 0,
    swiglu_plain = 1,
    swiglu_softcap = 2,
    relu2 = 3,
};

pub const ExpertMeta = extern struct {
    gate_word_off: u64,
    up_word_off: u64,
    down_word_off: u64,
    gate_sc_off: u32,
    up_sc_off: u32,
    down_sc_off: u32,
    gate_su_off: u32,
    gate_sv_off: u32,
    up_su_off: u32,
    up_sv_off: u32,
    down_su_off: u32,
    down_sv_off: u32,
    gate_rate_x2: u32,
    up_rate_x2: u32,
    down_rate_x2: u32,
    flags: u32,
    pad0: u32 = 0,

    /// True for 3-projection SwiGLU experts (gate+up+down); false for 2-projection ReLU^2 experts (e.g. Ergo).
    pub fn hasGate(self: ExpertMeta) bool {
        return self.gate_rate_x2 != 0;
    }
};

comptime {
    std.debug.assert(@sizeOf(ExpertMeta) == 80);
    std.debug.assert(@alignOf(ExpertMeta) == 8);
}

pub fn alignUp8(x: u64) u64 {
    return (x + 7) & ~@as(u64, 7);
}

/// Exact byte size of one `FLAG_PER_ROWBLK_RATE` block-meta table for `nbr = R / 128` row-blocks.
pub fn rowblkMetaBytes(nbr: u32) u64 {
    return alignUp8(nbr) + (@as(u64, nbr) + 1) * 8;
}

/// Validates and views a `FLAG_PER_ROWBLK_RATE` table at `block_meta_off` inside `bytes`.
pub fn validateRowblkMeta(bytes: []const u8, block_meta_off: u64, r: u32, c: u32, word_count: u64) Error!RowblkMeta {
    if (r == 0 or c == 0 or (r % 128) != 0 or (c % 128) != 0) return error.InvalidTfq5Geometry;
    if (block_meta_off < @sizeOf(tfq5.Tfp5Header) or (block_meta_off % 8) != 0) return error.InvalidTfq5Shard;
    const nbr: u32 = r / 128;
    const nbc: u64 = c / 128;
    const total_bytes = rowblkMetaBytes(nbr);
    const end = std.math.add(u64, block_meta_off, total_bytes) catch return error.Tfq5Overflow;
    if (end > bytes.len) return error.InvalidTfq5Shard;

    const base: usize = @intCast(block_meta_off);
    const rates = bytes[base..][0..nbr];
    const pad_end: usize = @intCast(alignUp8(nbr));
    for (bytes[base + nbr .. base + pad_end]) |b| if (b != 0) return error.InvalidTfq5Shard;

    const offs_bytes = bytes[base + pad_end ..][0 .. (@as(usize, nbr) + 1) * 8];
    const word_offs = std.mem.bytesAsSlice(u64, offs_bytes);
    if (word_offs[0] != 0) return error.InvalidTfq5Shard;

    var cur: u64 = 0;
    for (0..nbr) |br| {
        const rate: u32 = rates[br];
        if (!tfq5.validRateX2(rate)) return error.InvalidTfq5Rate;
        const row_words = std.math.mul(u64, nbc, @as(u64, 256) * rate) catch return error.Tfq5Overflow;
        const nxt = std.math.add(u64, cur, row_words) catch return error.Tfq5Overflow;
        if (word_offs[br + 1] != nxt) return error.InvalidTfq5Shard;
        cur = nxt;
    }
    if (cur != word_count) return error.InvalidTfq5Shard;
    return .{ .rates = rates, .word_offs = word_offs };
}

/// Builds a canonical `FLAG_PER_ROWBLK_RATE` block-meta buffer for `rowblk_rates[nbr]` and column count `c`.
pub fn packRowblkMeta(alloc: std.mem.Allocator, rowblk_rates: []const u8, c: u32) (Error || std.mem.Allocator.Error)![]u8 {
    if (rowblk_rates.len == 0 or c == 0 or (c % 128) != 0) return error.InvalidTfq5Geometry;
    const nbr: u32 = std.math.cast(u32, rowblk_rates.len) orelse return error.Tfq5Overflow;
    const nbc: u64 = c / 128;
    const total: usize = @intCast(rowblkMetaBytes(nbr));
    const buf = try alloc.alloc(u8, total);
    @memset(buf, 0);
    @memcpy(buf[0..nbr], rowblk_rates);
    const offs_off: usize = @intCast(alignUp8(nbr));
    var cur: u64 = 0;
    std.mem.writeInt(u64, buf[offs_off..][0..8], 0, .little);
    for (rowblk_rates, 0..) |rate, br| {
        if (!tfq5.validRateX2(rate)) {
            alloc.free(buf);
            return error.InvalidTfq5Rate;
        }
        cur += nbc * 256 * @as(u64, rate);
        std.mem.writeInt(u64, buf[offs_off + (br + 1) * 8 ..][0..8], cur, .little);
    }
    return buf;
}

/// Checks `rowblk_rates[r/128]` and `rowblk_word_offs[r/128 + 1]` consistency against `words.len`.
pub fn checkMixedLayout(
    r: u32,
    c: u32,
    rowblk_rates: []const u8,
    rowblk_word_offs: []align(1) const u64,
    words_len: usize,
) Error!void {
    if (r == 0 or c == 0 or (r % 128) != 0 or (c % 128) != 0) return error.InvalidTfq5Geometry;
    const nbr: usize = r / 128;
    const nbc: u64 = c / 128;
    if (rowblk_rates.len < nbr or rowblk_word_offs.len < nbr + 1) return error.InvalidTfq5Geometry;
    if (rowblk_word_offs[0] != 0) return error.InvalidTfq5Shard;
    var cur: u64 = 0;
    for (0..nbr) |br| {
        const rate: u32 = rowblk_rates[br];
        if (!tfq5.validRateX2(rate)) return error.InvalidTfq5Rate;
        const row_words = std.math.mul(u64, nbc, @as(u64, 256) * rate) catch return error.Tfq5Overflow;
        cur = std.math.add(u64, cur, row_words) catch return error.Tfq5Overflow;
        if (rowblk_word_offs[br + 1] != cur) return error.InvalidTfq5Shard;
    }
    if (words_len < cur) return error.InvalidTfq5Geometry;
}

/// Reference f64 dequantization of a `FLAG_PER_ROWBLK_RATE` `[r, c]` matrix with optional `su`/`sv`.
pub fn dequantizeMixed(
    words: []align(1) const u32,
    scales_u16: []align(1) const u16,
    r: u32,
    c: u32,
    rowblk_rates: []const u8,
    rowblk_word_offs: []align(1) const u64,
    lut_fp16: []align(1) const u16,
    su_u16: ?[]align(1) const u16,
    sv_u16: ?[]align(1) const u16,
    out_w: []f64,
) Error!void {
    try checkMixedLayout(r, c, rowblk_rates, rowblk_word_offs, words.len);
    const es = tfq5.matScales(r, c);
    if (scales_u16.len < es or out_w.len < @as(usize, r) * @as(usize, c)) return error.InvalidTfq5Geometry;
    if (su_u16) |su| if (su.len < c) return error.InvalidTfq5Geometry;
    if (sv_u16) |sv| if (sv.len < r) return error.InvalidTfq5Geometry;

    const nbr: usize = r / 128;
    const nbc: usize = c / 128;
    var blk: [128 * 128]f64 = undefined;
    for (0..nbr) |br| {
        const rate_x2: u32 = rowblk_rates[br];
        const rp = try tfq5.rateParams(rate_x2);
        const row_base: usize = @intCast(rowblk_word_offs[br]);
        for (0..nbc) |bc| {
            const idx = br * nbc + bc;
            const b_off = row_base + bc * rp.block128_words;
            try tfq5.dequantizeBlock128(words[b_off..][0..rp.block128_words], scales_u16[idx], rate_x2, lut_fp16, &blk);
            for (0..128) |lr| {
                const row_off = (br * 128 + lr) * @as(usize, c) + bc * 128;
                @memcpy(out_w[row_off..][0..128], blk[lr * 128 ..][0..128]);
            }
        }
    }
    if (sv_u16) |sv| {
        for (0..r) |row| {
            const sv_f: f64 = @floatCast(@as(f16, @bitCast(sv[row])));
            const row_off = row * @as(usize, c);
            for (0..c) |col| out_w[row_off + col] *= sv_f;
        }
    }
    if (su_u16) |su| {
        for (0..r) |row| {
            const row_off = row * @as(usize, c);
            for (0..c) |col| {
                const su_f: f64 = @floatCast(@as(f16, @bitCast(su[col])));
                out_w[row_off + col] *= su_f;
            }
        }
    }
}

/// Reference f64 matvec `y = W @ x` for a `FLAG_PER_ROWBLK_RATE` matrix using factored FWHT-128.
pub fn matvecRefMixed(
    words: []align(1) const u32,
    scales_u16: []align(1) const u16,
    r: u32,
    c: u32,
    rowblk_rates: []const u8,
    rowblk_word_offs: []align(1) const u64,
    lut_fp16: []align(1) const u16,
    su_u16: ?[]align(1) const u16,
    sv_u16: ?[]align(1) const u16,
    x: []const f32,
    y_out: []f64,
) Error!void {
    try checkMixedLayout(r, c, rowblk_rates, rowblk_word_offs, words.len);
    const es = tfq5.matScales(r, c);
    if (scales_u16.len < es or x.len < c or y_out.len < r) return error.InvalidTfq5Geometry;
    if (su_u16) |su| if (su.len < c) return error.InvalidTfq5Geometry;
    if (sv_u16) |sv| if (sv.len < r) return error.InvalidTfq5Geometry;

    const nbr: usize = r / 128;
    const nbc: usize = c / 128;
    var tile_bits: [256]u16 = undefined;
    var x_rot: [128]f64 = undefined;
    var acc: [128]f64 = undefined;

    for (0..nbr) |br| {
        const rate_x2: u32 = rowblk_rates[br];
        const rp = try tfq5.rateParams(rate_x2);
        const row_base: usize = @intCast(rowblk_word_offs[br]);
        @memset(&acc, 0.0);
        for (0..nbc) |bc| {
            for (0..128) |lc| {
                const col = bc * 128 + lc;
                const su_f: f64 = if (su_u16) |su| @floatCast(@as(f16, @bitCast(su[col]))) else 1.0;
                x_rot[lc] = @as(f64, x[col]) * su_f;
            }
            tfq5.fwht128(&x_rot);
            const idx = br * nbc + bc;
            const scale: f64 = @floatCast(@as(f16, @bitCast(scales_u16[idx])));
            const b_off = row_base + bc * rp.block128_words;
            for (0..8) |tc8| {
                for (0..8) |tr8| {
                    const t_off = b_off + (8 * tc8 + tr8) * rp.tile_words;
                    try tfq5.decodeTileFp16Bits(words[t_off..][0..rp.tile_words], rate_x2, lut_fp16, &tile_bits);
                    for (0..16) |lr| {
                        var sum: f64 = 0.0;
                        for (0..16) |lc| {
                            const w: f64 = @floatCast(@as(f16, @bitCast(tile_bits[lr * 16 + lc])));
                            sum += w * x_rot[tc8 * 16 + lc];
                        }
                        acc[tr8 * 16 + lr] += sum * scale;
                    }
                }
            }
        }
        tfq5.fwht128(&acc);
        for (0..128) |lr| {
            const row = br * 128 + lr;
            const sv_f: f64 = if (sv_u16) |sv| @floatCast(@as(f16, @bitCast(sv[row]))) else 1.0;
            y_out[row] = acc[lr] * sv_f;
        }
    }
}

pub const ParsedExpertTensor = struct { expert: u32, proj: MoeProj };

/// Parses a TFQ5 MoE tensor name (`e{E}.gate|up|down`, `experts.{E}.{gate|up|down}_proj`, or `w1|w3|w2`).
pub fn parseMoeTensorName(raw: []const u8) ?ParsedExpertTensor {
    var name = raw;
    if (std.mem.endsWith(u8, name, ".weight")) name = name[0 .. name.len - ".weight".len];
    const dot = std.mem.lastIndexOfScalar(u8, name, '.') orelse return null;
    const leaf = name[dot + 1 ..];
    const proj: MoeProj = if (std.mem.eql(u8, leaf, "gate") or std.mem.eql(u8, leaf, "gate_proj") or std.mem.eql(u8, leaf, "w1"))
        .gate
    else if (std.mem.eql(u8, leaf, "up") or std.mem.eql(u8, leaf, "up_proj") or std.mem.eql(u8, leaf, "w3"))
        .up
    else if (std.mem.eql(u8, leaf, "down") or std.mem.eql(u8, leaf, "down_proj") or std.mem.eql(u8, leaf, "w2"))
        .down
    else
        return null;

    const head = name[0..dot];
    const prev_dot = std.mem.lastIndexOfScalar(u8, head, '.');
    const seg = if (prev_dot) |p| head[p + 1 ..] else head;
    const digits = if (seg.len > 1 and (seg[0] == 'e' or seg[0] == 'E')) seg[1..] else seg;
    if (digits.len == 0) return null;
    const expert = std.fmt.parseInt(u32, digits, 10) catch return null;
    return .{ .expert = expert, .proj = proj };
}

/// Returns `true` for 3-projection (`gate`, `up`, `down`) MoE shards and `false` for 2-projection (`up`, `down`,.
pub fn shardHasGate(shard: tfq5.Tfp5Shard, num_experts: u32) Error!bool {
    if (num_experts == 0) return error.InvalidTfq5Geometry;
    const ne: usize = num_experts;
    if (shard.metas.len == ne * 3) return true;
    if (shard.metas.len == ne * 2) return false;
    return error.InvalidTfq5Shard;
}

/// Validates a `moe_L{ll}.tffp5` shard and packs per-expert metadata for `[first, first+count)`.
pub fn buildMoeMetas(
    alloc: std.mem.Allocator,
    shard: tfq5.Tfp5Shard,
    num_experts: u32,
    hidden: u32,
    inter: u32,
    first: u32,
    count: u32,
) (Error || std.mem.Allocator.Error)![]ExpertMeta {
    if (num_experts == 0 or count == 0 or first + count > num_experts) return error.InvalidTfq5Geometry;
    if (hidden == 0 or inter == 0 or (hidden % 128) != 0 or (inter % 128) != 0) return error.InvalidTfq5Geometry;
    const has_gate = try shardHasGate(shard, num_experts);
    const expected_mask: u8 = if (has_gate) 0b111 else 0b110;

    const out = try alloc.alloc(ExpertMeta, count);
    errdefer alloc.free(out);
    const seen = try alloc.alloc(u8, num_experts);
    defer alloc.free(seen);
    @memset(seen, 0);
    @memset(out, std.mem.zeroes(ExpertMeta));

    for (shard.metas) |*m| {
        if (m.isMixed()) return error.InvalidTfq5Rate;
        const parsed = parseMoeTensorName(m.nameSlice()) orelse return error.InvalidTfq5Shard;
        if (parsed.expert >= num_experts) return error.InvalidTfq5Shard;
        if (!has_gate and parsed.proj == .gate) return error.InvalidTfq5Shard;
        const bit: u8 = @as(u8, 1) << @backingInt(parsed.proj);
        if ((seen[parsed.expert] & bit) != 0) return error.InvalidTfq5Shard;
        seen[parsed.expert] |= bit;

        const want_r = if (parsed.proj == .down) hidden else inter;
        const want_c = if (parsed.proj == .down) inter else hidden;
        if (m.r != want_r or m.c != want_c) return error.InvalidTfq5Geometry;
        if (parsed.expert < first or parsed.expert >= first + count) continue;

        const dst = &out[parsed.expert - first];
        switch (parsed.proj) {
            .gate => {
                dst.gate_word_off = m.word_off;
                dst.gate_sc_off = m.sc_off;
                dst.gate_su_off = m.su_off;
                dst.gate_sv_off = m.sv_off;
                dst.gate_rate_x2 = m.rate_x2;
                if (m.hasSu()) dst.flags |= 1 << 0;
                if (m.hasSv()) dst.flags |= 1 << 1;
            },
            .up => {
                dst.up_word_off = m.word_off;
                dst.up_sc_off = m.sc_off;
                dst.up_su_off = m.su_off;
                dst.up_sv_off = m.sv_off;
                dst.up_rate_x2 = m.rate_x2;
                if (m.hasSu()) dst.flags |= 1 << 2;
                if (m.hasSv()) dst.flags |= 1 << 3;
            },
            .down => {
                dst.down_word_off = m.word_off;
                dst.down_sc_off = m.sc_off;
                dst.down_su_off = m.su_off;
                dst.down_sv_off = m.sv_off;
                dst.down_rate_x2 = m.rate_x2;
                if (m.hasSu()) dst.flags |= 1 << 4;
                if (m.hasSv()) dst.flags |= 1 << 5;
            },
        }
    }
    for (seen) |mask| if (mask != expected_mask) return error.InvalidTfq5Shard;
    return out;
}

/// Validates a 2-projection (`up`, `down`, no `gate`) Ergo `moe_L{ll}.tffp5` shard for `[first, first+count)`.
pub fn buildMoeMetasUpDown(
    alloc: std.mem.Allocator,
    shard: tfq5.Tfp5Shard,
    num_experts: u32,
    hidden: u32,
    inter: u32,
    first: u32,
    count: u32,
) (Error || std.mem.Allocator.Error)![]ExpertMeta {
    if (try shardHasGate(shard, num_experts)) return error.InvalidTfq5Shard;
    return buildMoeMetas(alloc, shard, num_experts, hidden, inter, first, count);
}

pub fn roundBf16F64(x: f64) f64 {
    const f: f32 = @floatCast(x);
    const bits: u32 = @bitCast(f);
    const r = bits +% 0x7FFF +% ((bits >> 16) & 1);
    return @floatCast(@as(f32, @bitCast(r & 0xFFFF0000)));
}

/// Reference f64 MoE activation matching CUDA/Metal TFQ5 MoE kernels (SwiGLU clamp/plain/softcap or Ergo ReLU^2).
pub fn moeActivateF64(g: f64, u: f64, mode: MoeActMode, param0: f32, param1: f32) f64 {
    return switch (mode) {
        .swiglu_softcap => blk: {
            const gc: f64 = param0;
            const uc: f64 = param1;
            const raw = roundBf16F64(g);
            const g_cap = gc * std.math.tanh(raw / gc);
            const u_cap = uc * std.math.tanh(roundBf16F64(u) / uc);
            const sig = 1.0 / (1.0 + @exp(-raw));
            break :blk (g_cap * sig) * u_cap;
        },
        .swiglu_clamp => blk: {
            var gv = g;
            var uv = u;
            if (param0 > 0.0) {
                const lim: f64 = param0;
                gv = @min(gv, lim);
                uv = @min(@max(uv, -lim), lim);
            }
            break :blk (gv / (1.0 + @exp(-gv))) * uv;
        },
        .swiglu_plain => (g / (1.0 + @exp(-g))) * u,
        .relu2 => blk: {
            const uf: f32 = @floatCast(u);
            const r: f32 = @max(uf, 0.0);
            break :blk roundBf16F64(@as(f64, r * r));
        },
    };
}

/// CPU fp64 reference for one TFQ5 MoE expert (3-proj SwiGLU or 2-proj Ergo ReLU^2) with mixed per-projection rates.
pub fn moeExpertRef(
    alloc: std.mem.Allocator,
    words: []align(1) const u32,
    scales: []align(1) const u16,
    su_sv: []align(1) const u16,
    em: ExpertMeta,
    hidden: u32,
    inter: u32,
    lut_fp16: []align(1) const u16,
    x: []const f32,
    mode: MoeActMode,
    param0: f32,
    param1: f32,
    y_out: []f64,
) (Error || std.mem.Allocator.Error)!void {
    const has_gate = em.hasGate();
    if (!has_gate and mode != .relu2) return error.InvalidTfq5Geometry;

    const u_y = try alloc.alloc(f64, inter);
    defer alloc.free(u_y);
    const act = try alloc.alloc(f32, inter);
    defer alloc.free(act);

    const u_su = if ((em.flags & 4) != 0) su_sv[em.up_su_off..][0..hidden] else null;
    const u_sv = if ((em.flags & 8) != 0) su_sv[em.up_sv_off..][0..inter] else null;
    const d_su = if ((em.flags & 16) != 0) su_sv[em.down_su_off..][0..inter] else null;
    const d_sv = if ((em.flags & 32) != 0) su_sv[em.down_sv_off..][0..hidden] else null;

    const u_wc: usize = @intCast(try tfq5.tensorU32Words(inter, hidden, em.up_rate_x2));
    const d_wc: usize = @intCast(try tfq5.tensorU32Words(hidden, inter, em.down_rate_x2));
    const sc_gu: usize = @intCast(tfq5.matScales(inter, hidden));
    const sc_dn: usize = @intCast(tfq5.matScales(hidden, inter));

    try tfq5.matvecRef(
        words[@intCast(em.up_word_off)..][0..u_wc],
        scales[em.up_sc_off..][0..sc_gu],
        inter,
        hidden,
        em.up_rate_x2,
        lut_fp16,
        u_su,
        u_sv,
        x,
        u_y,
    );

    if (has_gate and mode != .relu2) {
        const g_y = try alloc.alloc(f64, inter);
        defer alloc.free(g_y);
        const g_su = if ((em.flags & 1) != 0) su_sv[em.gate_su_off..][0..hidden] else null;
        const g_sv = if ((em.flags & 2) != 0) su_sv[em.gate_sv_off..][0..inter] else null;
        const g_wc: usize = @intCast(try tfq5.tensorU32Words(inter, hidden, em.gate_rate_x2));
        try tfq5.matvecRef(
            words[@intCast(em.gate_word_off)..][0..g_wc],
            scales[em.gate_sc_off..][0..sc_gu],
            inter,
            hidden,
            em.gate_rate_x2,
            lut_fp16,
            g_su,
            g_sv,
            x,
            g_y,
        );
        for (0..inter) |i| act[i] = @floatCast(moeActivateF64(g_y[i], u_y[i], mode, param0, param1));
    } else {
        for (0..inter) |i| act[i] = @floatCast(moeActivateF64(0.0, u_y[i], .relu2, param0, param1));
    }

    try tfq5.matvecRef(
        words[@intCast(em.down_word_off)..][0..d_wc],
        scales[em.down_sc_off..][0..sc_dn],
        hidden,
        inter,
        em.down_rate_x2,
        lut_fp16,
        d_su,
        d_sv,
        act,
        y_out,
    );
}

/// Computes the byte end of used `su`/`sv` vectors across all metas in a `TFP5` shard.
pub fn susvUsedEnd(off_su_sv: u64, metas: []align(1) const tfq5.Tfp5TensorMeta) Error!u64 {
    var used_halfs: u64 = 0;
    for (metas) |*m| {
        if (m.hasSu()) used_halfs = @max(used_halfs, std.math.add(u64, m.su_off, m.c) catch return error.Tfq5Overflow);
        if (m.hasSv()) used_halfs = @max(used_halfs, std.math.add(u64, m.sv_off, m.r) catch return error.Tfq5Overflow);
    }
    return std.math.add(u64, off_su_sv, used_halfs * 2) catch return error.Tfq5Overflow;
}

fn tableRange(metas: []align(1) const tfq5.Tfp5TensorMeta, i: usize) [1]ranges.Range {
    const m = &metas[i];
    return .{.{ .section = 0, .off = m.block_meta_off, .len = if (m.isMixed()) rowblkMetaBytes(m.r / 128) else 0 }};
}

/// Refuses two mixed-rate tensors whose row-block tables share bytes, unless one is an exact copy (same offset, rows).
pub fn checkBlockMetaTablesDisjoint(metas: []align(1) const tfq5.Tfp5TensorMeta) Error!void {
    if (ranges.firstShared(metas.len, metas, 1, tableRange) != null) return error.Tfq5SharedTable;
}

/// A tensor's words, scales, and su/sv vectors, in their sections' units (words, then halfs).
fn payloadRange(metas: []align(1) const tfq5.Tfp5TensorMeta, i: usize) [4]ranges.Range {
    const m = &metas[i];
    return .{
        .{ .section = 0, .off = m.word_off, .len = m.word_count },
        .{ .section = 1, .off = m.sc_off, .len = tfq5.matScales(m.r, m.c) },
        .{ .section = 2, .off = m.su_off, .len = if (m.hasSu()) m.c else 0 },
        .{ .section = 2, .off = m.sv_off, .len = if (m.hasSv()) m.r else 0 },
    };
}

/// Refuses two tensors whose words, scales or su/sv vectors partly share units, unless one is an exact copy.
pub fn checkPayloadRangesDisjoint(metas: []align(1) const tfq5.Tfp5TensorMeta) Error!void {
    if (ranges.firstShared(metas.len, metas, 4, payloadRange) != null) return error.Tfq5SharedRange;
}

/// Rejects `block_meta_off` overlapping header, metadata, scales, used `su`/`sv`, or weights.
pub fn checkBlockMetaNonOverlap(h: tfq5.Tfp5Header, m: *align(1) const tfq5.Tfp5TensorMeta, meta_end: u64, sc_end: u64, susv_end: u64, w_end: u64) Error!void {
    const bm_end = std.math.add(u64, m.block_meta_off, rowblkMetaBytes(m.r / 128)) catch return error.Tfq5Overflow;
    const overlaps = (m.block_meta_off < @sizeOf(tfq5.Tfp5Header)) or
        (m.block_meta_off < meta_end and bm_end > h.off_meta) or
        (m.block_meta_off < sc_end and bm_end > h.off_scales) or
        (m.block_meta_off < susv_end and bm_end > h.off_su_sv) or
        (m.block_meta_off < w_end and bm_end > h.off_weights);
    if (overlaps) return error.InvalidTfq5Shard;
}
