//! Metal 4 NAX FITQ 2.0 ABI structs, N-pair tile repacking, scratch sizing, and weight slab builders.
const std = @import("std");
const cfg = @import("config.zig");
const core = @import("core");
const fq = core.checkpoint.fitq_model.format;
const Reader = @import("reader.zig").Reader;
const v2r = @import("metal_fitq2_reader.zig");

pub const NaxArgs = extern struct {
    rows: u32,
    hidden: u32,
    num_experts: u32,
    top_k: u32,
    moe_inter: u32,
    flags: u32,
};

pub const ExpertDesc = extern struct {
    payload: u64,
    s_row: u64,
    sign_in: u64,
    sign_out: u64,
    tile_n_stride: u64,
    code: u32,
    words: u32,
    rot_in: u32,
    rot_out: u32,
    unit: f32,
    pad0: u32 = 0,
};

pub const DenseArgs = extern struct {
    payload: u64,
    s_row: u64,
    sign_in: u64,
    sign_out: u64,
    tile_n_stride: u64,
    rows: u32,
    n: u32,
    k: u32,
    x_stride: u32,
    y_stride: u32,
    code: u32,
    words: u32,
    rot_in: u32,
    rot_out: u32,
    ks_flags: u32,
    unit: f32,
    y_col_off: u32,
};

pub const SharedGuArgs = extern struct {
    g: DenseArgs,
    u: DenseArgs,
    down_sign_in: u64,
    down_rot_in: u32,
    pad0: u32 = 0,
};

comptime {
    if (@sizeOf(NaxArgs) != 24 or @sizeOf(ExpertDesc) != 64 or @sizeOf(DenseArgs) != 88 or @sizeOf(SharedGuArgs) != 192)
        @compileError("FITQ2 NAX Zig/Metal ABI size mismatch");
}

pub const DenseEntry = struct {
    payload_off: u64,
    s_row_off: u64,
    sign_in_off: u64,
    sign_out_off: u64,
    tile_n_stride: u64,
    n: u32,
    k: u32,
    code: u32,
    words: u32,
    rot_in: u32,
    rot_out: u32,
    unit: f32,
};

pub fn align16(v: usize) usize {
    return std.mem.alignForward(usize, v, 16);
}

pub fn recordWords(r: *const fq.Record) !u32 {
    if (r.kind == .plain8) return 64;
    if (r.kind == .@"packed") {
        const c2 = r.code2 orelse return error.UnsupportedFitqCode;
        return c2.spec().W;
    }
    return error.UnsupportedFitqKind;
}

/// Repacks FITQ 2.0 input-major `[K/16, N/16, W]` (or row-major `plain8`) into N-pair `[N/32, K/16, 2, W]`.
pub fn repackNPair(dst: []u8, r: *const fq.Record, words: u32) !u64 {
    const n = r.shape[0];
    const k = r.shape[1];
    if (n % 32 != 0 or k % 16 != 0) return error.FitqShape;
    const n_tiles = n / 16;
    const n_pairs = n_tiles / 2;
    const k_tiles = k / 16;
    const raw = v2r.rawPayload(r);
    if (r.kind == .plain8) {
        const pair_b: usize = 512;
        if (dst.len < n_pairs * k_tiles * pair_b) return error.FitqShape;
        for (0..n_pairs) |np| for (0..k_tiles) |kt| {
            const d_pair = (np * k_tiles + kt) * pair_b;
            for (0..2) |h| for (0..16) |rn| {
                const row = (2 * np + h) * 16 + rn;
                const col = kt * 16;
                @memcpy(dst[d_pair + h * 256 + rn * 16 ..][0..16], raw[row * k + col ..][0..16]);
            };
        };
        return @intCast(k_tiles * 128);
    }
    const tile_b: usize = @as(usize, words) * 4;
    const pair_b: usize = tile_b * 2;
    const src_ks = n_tiles * tile_b;
    const dst_ns = k_tiles * pair_b;
    if (dst.len < n_pairs * dst_ns) return error.FitqShape;
    for (0..n_pairs) |np| for (0..k_tiles) |kt| {
        @memcpy(dst[np * dst_ns + kt * pair_b ..][0..pair_b], raw[kt * src_ks + np * pair_b ..][0..pair_b]);
    };
    return @intCast(k_tiles * 2 * @as(usize, words));
}

pub fn canUseNaxGeometry(c: *const cfg.Config) bool {
    return c.experts <= 512 and c.top_k > 0 and c.top_k <= 16 and
        c.hidden >= 128 and c.hidden % 128 == 0 and
        (c.experts == 0 or (c.intermediate >= 128 and c.intermediate % 128 == 0));
}

pub fn moeScratchBytes(c: *const cfg.Config, rows: usize) !usize {
    if (c.experts == 0) return 256;
    const pairs = try std.math.mul(usize, rows, c.top_k);
    const act_b = align16(try std.math.mul(usize, pairs, c.intermediate * 2));
    const xrot_b = align16(try std.math.mul(usize, rows, c.hidden * 2));
    const gu_sums = align16(try std.math.mul(usize, pairs, c.intermediate * 4));
    const dn_sums = align16(try std.math.mul(usize, pairs, c.hidden * 4));
    const buckets = align16(pairs * 16) + align16(pairs * 4) * 2 + 16;
    return act_b + @max(xrot_b + gu_sums * 2, dn_sums) + buckets + 256;
}

pub fn sharedTailBytes(c: *const cfg.Config) usize {
    if (c.experts == 0) return 0;
    return align16(c.intermediate * 4) * 2 + align16(c.intermediate * 2) + 64;
}

pub fn denseScratchBytes(max_n: usize, max_k: usize, max_rows: usize) !usize {
    if (max_n == 0) return 256;
    const xrot_b = align16(try std.math.mul(usize, @max(max_rows, 16), max_k * 2));
    const sums_elems = @max(try std.math.mul(usize, 16, max_n), 8 * 16 * 4096);
    const sums_b = align16(try std.math.mul(usize, sums_elems, 4));
    return xrot_b + sums_b + 256;
}

pub fn counterBytes(c: *const cfg.Config, max_dense_n: usize) usize {
    const gu_c = if (c.experts > 0) align16(c.top_k * (c.intermediate / 128) * 4) else 0;
    const dn_c = if (c.experts > 0) align16((c.hidden / 128) * 4) else 0;
    const sh_c = if (c.experts > 0) align16((c.intermediate / 128) * 4) else 0;
    const de_c = if (max_dense_n > 0) align16(((max_dense_n + 127) / 128) * 4) else 0;
    return @max(@as(usize, 16), gu_c + dn_c + sh_c + de_c);
}

pub fn extraBudgetBytes(_: std.mem.Allocator, r: *const Reader, c: *const cfg.Config, rows: usize) !usize {
    const index = r.checkpoint.fitq orelse return 0;
    var max_dn: usize = 0;
    var max_dk: usize = 0;
    for (index.records) |*rec| {
        if (!v2r.isCoded(rec) or v2r.isExpertName(rec.name) or v2r.isUnreadName(rec.name)) continue;
        max_dn = @max(max_dn, rec.shape[0]);
        max_dk = @max(max_dk, rec.shape[1]);
    }
    const mr = @max(rows, 1);
    const moe_sc = try moeScratchBytes(c, mr);
    const de_sc = try denseScratchBytes(max_dn, max_dk, mr);
    const cnt_b = counterBytes(c, max_dn);
    const desc_extra = if (c.experts > 0) c.layers * align16(c.experts * 3 * @sizeOf(ExpertDesc)) else 0;
    return @max(moe_sc, de_sc) + sharedTailBytes(c) + cnt_b + desc_extra;
}

pub fn denseKs(n: u32, k: u32) u32 {
    const k_tiles = k >> 4;
    if (k_tiles < 8) return 1;
    if (n <= 1024 and k_tiles >= 32) return 8;
    if (n <= 2048 and k_tiles >= 64) return 8;
    if (n <= 2048 and k_tiles >= 32) return 4;
    if (n <= 8192 and k_tiles >= 16) return 2;
    return 1;
}

pub fn buildDenseSlab(
    comptime M: type,
    a: std.mem.Allocator,
    index: fq.Index,
    device: M.Device,
) !struct { slab: ?M.Buffer, map: std.StringHashMapUnmanaged(DenseEntry), max_n: usize, max_k: usize } {
    var dense_pos: usize = 0;
    var max_dn: usize = 0;
    var max_dk: usize = 0;
    var seen_ds: std.StringHashMapUnmanaged(void) = .empty;
    defer seen_ds.deinit(a);
    for (index.records) |*rec| {
        if (!v2r.isCoded(rec) or v2r.isExpertName(rec.name) or v2r.isUnreadName(rec.name)) continue;
        if (rec.shape[0] % 128 != 0 or rec.shape[1] % 128 != 0) continue;
        if ((rec.rot_in != 1 and rec.rot_in != 128) or (rec.rot_out != 1 and rec.rot_out != 128)) continue;
        max_dn = @max(max_dn, rec.shape[0]);
        max_dk = @max(max_dk, rec.shape[1]);
        try v2r.addRecordBytes(index, a, &seen_ds, &dense_pos, rec);
    }
    var map: std.StringHashMapUnmanaged(DenseEntry) = .empty;
    errdefer map.deinit(a);
    if (dense_pos == 0) return .{ .slab = null, .map = map, .max_n = 0, .max_k = 0 };
    const dsize = try v2r.alignUp(dense_pos);
    const db = try device.buffer(dsize, M.ResourceOptions.shared);
    errdefer db.deinit();
    const raw = db.contents()[0..dsize];
    @memset(raw, 0);
    var dpos: usize = 0;
    var seen_off: std.StringHashMapUnmanaged(u64) = .empty;
    defer seen_off.deinit(a);
    for (index.records) |*rec| {
        if (!v2r.isCoded(rec) or v2r.isExpertName(rec.name) or v2r.isUnreadName(rec.name)) continue;
        if (rec.shape[0] % 128 != 0 or rec.shape[1] % 128 != 0) continue;
        if ((rec.rot_in != 1 and rec.rot_in != 128) or (rec.rot_out != 1 and rec.rot_out != 128)) continue;
        const w = try recordWords(rec);
        const p_off = try v2r.alignUp(dpos);
        const p_len = v2r.rawPayload(rec).len;
        const t_stride = try repackNPair(raw[p_off..][0..p_len], rec, w);
        dpos = p_off + p_len;
        const sr_off = try v2r.alignUp(dpos);
        @memcpy(raw[sr_off..][0..rec.parts.s_row.len], rec.parts.s_row);
        dpos = sr_off + rec.parts.s_row.len;
        const so_off: u64 = if (rec.rot_out > 1) blk: {
            const o = try v2r.alignUp(dpos);
            @memcpy(raw[o..][0..rec.parts.out_signs.len], rec.parts.out_signs);
            dpos = o + rec.parts.out_signs.len;
            break :blk @intCast(o);
        } else 0;
        const si_off: u64 = if (rec.rot_in > 1) blk: {
            const sname = rec.sign_in.?;
            if (seen_off.get(sname)) |ex| break :blk ex;
            const sr = index.find(sname) orelse return error.FitqMissingPart;
            const o = try v2r.alignUp(dpos);
            @memcpy(raw[o..][0..sr.parts.bits.len], sr.parts.bits);
            dpos = o + sr.parts.bits.len;
            try seen_off.put(a, sname, @intCast(o));
            break :blk @intCast(o);
        } else 0;
        try map.put(a, rec.name, .{
            .payload_off = @intCast(p_off),
            .s_row_off = @intCast(sr_off),
            .sign_in_off = si_off,
            .sign_out_off = so_off,
            .tile_n_stride = t_stride,
            .n = @intCast(rec.shape[0]),
            .k = @intCast(rec.shape[1]),
            .code = try v2r.codeIndex(rec),
            .words = w,
            .rot_in = @intCast(rec.rot_in),
            .rot_out = @intCast(rec.rot_out),
            .unit = if (rec.kind == .plain8) 1.0 else rec.unit32(),
        });
    }
    return .{ .slab = db, .map = map, .max_n = max_dn, .max_k = max_dk };
}

pub const Offsets = struct { act: usize, xrot: usize, sg: usize, su: usize, sd: usize, buckets: usize, bpairs: usize, p2s: usize, bcount: usize };

pub fn scratchOffsets(pairs: usize, rows: usize, hidden: usize, inter: usize) Offsets {
    const act_b = align16(pairs * inter * 2);
    const xrot = act_b;
    const sg = xrot + align16(rows * hidden * 2);
    const su = sg + align16(pairs * inter * 4);
    const stage1 = align16(rows * hidden * 2) + align16(pairs * inter * 4) * 2;
    const stage2 = align16(pairs * hidden * 4);
    const buckets = act_b + @max(stage1, stage2);
    const bpairs = buckets + align16(pairs * 16);
    const p2s = bpairs + align16(pairs * 4);
    return .{ .act = 0, .xrot = xrot, .sg = sg, .su = su, .sd = act_b, .buckets = buckets, .bpairs = bpairs, .p2s = p2s, .bcount = p2s + align16(pairs * 4) };
}

pub const pipe_specs = [_]struct { [:0]const u8, usize }{
    .{ "qwen4_moe_fitq2_bucket", 256 },
    .{ "qwen4_moe_fitq2_route_bucket", 256 },
    .{ "qwen4_moe_fitq2_route_rot_gu_r1", 32 },
    .{ "qwen4_moe_fitq2_rot_gu_in", 128 },
    .{ "qwen4_moe_fitq2_swiglu_rot_in", 128 },
    .{ "qwen4_moe_fitq2_rot_out_combine", 256 },
    .{ "qwen4_moe_fitq2_nax_gu_swiglu_m1", 256 },
    .{ "qwen4_moe_fitq2_nax_gu_swiglu_m1_low4", 256 },
    .{ "qwen4_moe_fitq2_nax_gu_swiglu_m1_fq4", 256 },
    .{ "qwen4_moe_fitq2_nax_down_comb_m1", 128 },
    .{ "qwen4_moe_fitq2_nax_down_comb_m1_low4", 128 },
    .{ "qwen4_moe_fitq2_nax_down_comb_m1_fq4", 128 },
    .{ "qwen4_moe_fitq2_nax_gu_m8", 256 },
    .{ "qwen4_moe_fitq2_nax_gu_m16", 256 },
    .{ "qwen4_moe_fitq2_nax_down_m8", 128 },
    .{ "qwen4_moe_fitq2_nax_down_m16", 128 },
    .{ "qwen4_moe_fitq2_nax_gu_p32_fused", 128 },
    .{ "qwen4_moe_fitq2_nax_gu_p64_fused", 128 },
    .{ "qwen4_moe_fitq2_nax_gu_p64_fq4", 128 },
    .{ "qwen4_moe_fitq2_nax_down_p32", 128 },
    .{ "qwen4_moe_fitq2_nax_down_p64", 128 },
    .{ "qwen4_moe_fitq2_nax_down_p64_fq4", 128 },
    .{ "qwen4_dense_fitq2_rot_in_h16", 128 },
    .{ "qwen4_dense_fitq2_nax_m1_128", 256 },
    .{ "qwen4_dense_fitq2_nax_m1_128_fq6", 256 },
    .{ "qwen4_dense_fitq2_m1_split", 128 },
    .{ "qwen4_dense_fitq2_m1_split_fq6", 128 },
    .{ "qwen4_dense_fitq2_m1_epi", 32 },
    .{ "qwen4_dense_fitq2_nax_m16", 128 },
    .{ "qwen4_dense_fitq2_gu_swiglu_m1", 256 },
    .{ "qwen4_dense_fitq2_gu_swiglu_m1_fq6", 256 },
    .{ "qwen4_dense_fitq2_nax_p64_prerot", 128 },
    .{ "qwen4_dense_fitq2_nax_p64_fq6", 128 },
};

pub fn canInlineSplit(n: u32, k: u32) bool {
    const ks = denseKs(n, k);
    return (k % (ks * 128)) == 0 and (k / ks) <= 1024;
}

pub fn Layer(comptime M: type) type {
    return struct {
        slab: M.Buffer,
        gate: M.Buffer,
        up: M.Buffer,
        down: M.Buffer,
        fused_gu: bool,
        rot_128: bool,
        all_fq4: bool,
        all_low4: bool,
    };
}

pub fn buildMoeLayers(
    comptime M: type,
    a: std.mem.Allocator,
    r: *const Reader,
    g: anytype,
    index: fq.Index,
) ![]Layer(M) {
    const c = g.c;
    if (c.experts == 0) return &.{};
    const device = g.backend.device;
    const layers = try a.alloc(Layer(M), c.layers);
    errdefer a.free(layers);
    var l_ready: usize = 0;
    errdefer for (layers[0..l_ready]) |l| {
        l.down.deinit();
        l.up.deinit();
        l.gate.deinit();
        l.slab.deinit();
    };
    const pre = r.namespace.prefix();
    const dg = try a.alloc(ExpertDesc, c.experts);
    defer a.free(dg);
    const du = try a.alloc(ExpertDesc, c.experts);
    defer a.free(du);
    const dd = try a.alloc(ExpertDesc, c.experts);
    defer a.free(dd);
    const recs = try a.alloc(*const fq.Record, 3 * c.experts);
    defer a.free(recs);
    for (0..c.layers) |li| {
        var pos_sz: usize = 0;
        var seen_s: std.StringHashMapUnmanaged(void) = .empty;
        defer seen_s.deinit(a);
        var fused_gu = true;
        var rot_128 = true;
        var all_fq4 = true;
        var all_low4 = true;
        var gu_sign: ?[]const u8 = null;
        for (0..c.experts) |id| {
            const gr = try v2r.findExpert(index, pre, li, id, "gate_proj", "gate");
            const ur = try v2r.findExpert(index, pre, li, id, "up_proj", "up");
            const dr = try v2r.findExpert(index, pre, li, id, "down_proj", "down");
            if (id == 0) gu_sign = gr.sign_in;
            if (gr.rot_in != 128 or ur.rot_in != 128 or dr.rot_in != 128 or
                gr.rot_out != 128 or ur.rot_out != 128 or dr.rot_out != 128) rot_128 = false;
            if (!v2r.sameOptStr(gr.sign_in, gu_sign) or !v2r.sameOptStr(ur.sign_in, gu_sign)) fused_gu = false;
            recs[id] = gr;
            recs[c.experts + id] = ur;
            recs[2 * c.experts + id] = dr;
            try v2r.addRecordBytes(index, a, &seen_s, &pos_sz, gr);
            try v2r.addRecordBytes(index, a, &seen_s, &pos_sz, ur);
            try v2r.addRecordBytes(index, a, &seen_s, &pos_sz, dr);
        }
        const slab_b = try v2r.alignUp(pos_sz);
        const slab = try device.buffer(slab_b, M.ResourceOptions.shared);
        errdefer slab.deinit();
        const raw = slab.contents()[0..slab_b];
        @memset(raw, 0);
        const base = slab.gpuAddress();
        var pos: usize = 0;
        var seen_o: std.StringHashMapUnmanaged(u64) = .empty;
        defer seen_o.deinit(a);
        for (0..c.experts) |id| {
            const specs = [_]struct { *const fq.Record, *ExpertDesc }{
                .{ recs[id], &dg[id] },
                .{ recs[c.experts + id], &du[id] },
                .{ recs[2 * c.experts + id], &dd[id] },
            };
            for (specs) |sp| {
                const rec = sp[0];
                const w = try recordWords(rec);
                const code = try v2r.codeIndex(rec);
                if (code != 10) all_fq4 = false;
                if (code < 6 or code > 10) all_low4 = false;
                const p_off = try v2r.alignUp(pos);
                const p_len = v2r.rawPayload(rec).len;
                const t_stride = try repackNPair(raw[p_off..][0..p_len], rec, w);
                pos = p_off + p_len;
                const sr_off = try v2r.alignUp(pos);
                @memcpy(raw[sr_off..][0..rec.parts.s_row.len], rec.parts.s_row);
                pos = sr_off + rec.parts.s_row.len;
                const so_off: u64 = if (rec.rot_out > 1) blk: {
                    const o = try v2r.alignUp(pos);
                    @memcpy(raw[o..][0..rec.parts.out_signs.len], rec.parts.out_signs);
                    pos = o + rec.parts.out_signs.len;
                    break :blk @intCast(o);
                } else 0;
                const si_off: u64 = if (rec.rot_in > 1) blk: {
                    const sname = rec.sign_in.?;
                    if (seen_o.get(sname)) |ex| break :blk ex;
                    const sr = index.find(sname) orelse return error.FitqMissingPart;
                    const o = try v2r.alignUp(pos);
                    @memcpy(raw[o..][0..sr.parts.bits.len], sr.parts.bits);
                    pos = o + sr.parts.bits.len;
                    try seen_o.put(a, sname, @intCast(o));
                    break :blk @intCast(o);
                } else 0;
                sp[1].* = .{
                    .payload = base + @as(u64, @intCast(p_off)),
                    .s_row = base + @as(u64, @intCast(sr_off)),
                    .sign_in = if (rec.rot_in > 1) base + si_off else 0,
                    .sign_out = if (rec.rot_out > 1) base + so_off else 0,
                    .tile_n_stride = t_stride,
                    .code = code,
                    .words = w,
                    .rot_in = @intCast(rec.rot_in),
                    .rot_out = @intCast(rec.rot_out),
                    .unit = if (rec.kind == .plain8) 1.0 else rec.unit32(),
                };
            }
        }
        const gb = try g.backend.upload(std.mem.sliceAsBytes(dg));
        errdefer gb.deinit();
        const ub = try g.backend.upload(std.mem.sliceAsBytes(du));
        errdefer ub.deinit();
        const db = try g.backend.upload(std.mem.sliceAsBytes(dd));
        layers[li] = .{ .slab = slab, .gate = gb, .up = ub, .down = db, .fused_gu = fused_gu, .rot_128 = rot_128, .all_fq4 = all_fq4, .all_low4 = all_low4 };
        l_ready += 1;
    }
    return layers;
}
