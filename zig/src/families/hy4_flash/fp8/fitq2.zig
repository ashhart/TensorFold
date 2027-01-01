//! Hy4-flash FITQ 2.0 routed MoE loader, sizing, and CUDA dispatch (TP=1/2/4 expert-parallel).
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const weights = @import("weights.zig");

const fitq2 = core.fitq.v2;
const codes = fitq2.codes;
const Record = core.fitq.Record;
const Index = core.fitq.Index;
const Stream = cuda.Stream;
const DeviceBuffer = cuda.DeviceBuffer;

pub const max_local_experts: usize = 512;
pub const max_rot: u32 = 512;
pub const chunk_rows: usize = 256;
const plain8_code: u8 = 15;
const fq3_code: u8 = 8;
const fq2p5_code: u8 = 7;

const types = @import("fitq2_types.zig");
pub const ExpertDesc = types.ExpertDesc;
pub const Kernels = types.Kernels;
pub const Layer = types.Layer;
pub const Scratch = types.Scratch;

fn align16(n: usize) usize {
    return std.mem.alignForward(usize, n, 16);
}

fn align256(n: usize) usize {
    return std.mem.alignForward(usize, n, 256);
}

fn cdiv(a: usize, b: usize) u32 {
    return @intCast((a + b - 1) / b);
}

fn log2Pow2(v: u32) !u8 {
    if (v == 0 or (v & (v - 1)) != 0 or v > max_rot) return error.BadFitqShape;
    return @intCast(@ctz(v));
}

fn checkRot(rot: usize, dim: usize) !u32 {
    const r = std.math.cast(u32, rot) orelse return error.BadFitqShape;
    _ = try log2Pow2(r);
    if (dim == 0 or dim % r != 0) return error.BadFitqShape;
    return r;
}

const ValidRec = struct {
    code: u8,
    unit: f32,
    rot_in: u32,
    rot_out: u32,
    w_bytes: []const u8,
    s_bytes: []const u8,
    os_bytes: []const u8,
    sign_in_name: ?[]const u8,
};

fn validateRec(r: *const Record, n: usize, k: usize) !ValidRec {
    if (r.rank != 2 or r.shape[0] != n or r.shape[1] != k) return error.BadFitqShape;
    if (n == 0 or k == 0 or n % 16 != 0 or k % 16 != 0) return error.BadFitqShape;
    if (!r.s_row_f32 or r.parts.s_row.len != n * 4) return error.BadFitqShape;
    const rot_in = try checkRot(r.rot_in, k);
    const rot_out = try checkRot(r.rot_out, n);
    if ((rot_in > 1) != (r.sign_in != null)) return error.BadFitqShape;
    const os_need = if (rot_out > 1) ((n + 31) / 32) * 4 else 0;
    if (r.parts.out_signs.len != os_need) return error.BadFitqShape;

    switch (r.kind) {
        .@"packed" => {
            if (!r.input_major) return error.BadFitqShape;
            const c2 = r.code2 orelse return error.UnknownFitqCode;
            const sp = c2.spec();
            const need_w = (k / 16) * (n / 16) * @as(usize, sp.W) * 4;
            if (r.parts.streams.len != need_w) return error.BadFitqShape;
            const u32_f: f32 = @floatCast(r.unit);
            if (!std.math.isFinite(u32_f) or u32_f <= 0) return error.BadFitqShape;
            return .{
                .code = @intCast(@backingInt(c2)),
                .unit = u32_f,
                .rot_in = rot_in,
                .rot_out = rot_out,
                .w_bytes = r.parts.streams,
                .s_bytes = r.parts.s_row,
                .os_bytes = r.parts.out_signs,
                .sign_in_name = r.sign_in,
            };
        },
        .plain8 => {
            if (r.parts.u8.len != n * k) return error.BadFitqShape;
            return .{
                .code = plain8_code,
                .unit = 1.0,
                .rot_in = rot_in,
                .rot_out = rot_out,
                .w_bytes = r.parts.u8,
                .s_bytes = r.parts.s_row,
                .os_bytes = r.parts.out_signs,
                .sign_in_name = r.sign_in,
            };
        },
        else => return error.BadFitqShape,
    }
}

fn findRec(idx: Index, buf: *[192]u8, layer: usize, expert: usize, comptime p: []const u8) !*const Record {
    const name = try std.fmt.bufPrint(buf, "model.layers.{d}.mlp.experts.{d}." ++ p ++ ".weight", .{ layer, expert });
    return idx.find(name) orelse error.MissingTensor;
}

fn signBitsLen(idx: Index, name: []const u8, dim: usize) ![]const u8 {
    const sr = idx.find(name) orelse return error.MissingTensor;
    if (sr.kind != .signs) return error.BadFitqShape;
    const need = ((dim + 31) / 32) * 4;
    if (sr.parts.bits.len != need) return error.BadFitqShape;
    return sr.parts.bits;
}

const PartLens = struct { w: usize, s: usize, os: usize };

/// Byte lengths of the weight, row-scale, and optional out-sign parts for one routed expert record.
fn recordPartLens(r: *const Record, n: usize, k: usize) !PartLens {
    if (r.rank != 2 or r.shape[0] != n or r.shape[1] != k) return error.BadFitqShape;
    if (n == 0 or k == 0 or n % 16 != 0 or k % 16 != 0 or !r.s_row_f32) return error.BadFitqShape;
    _ = try checkRot(r.rot_in, k);
    const rot_out = try checkRot(r.rot_out, n);
    const w_len: usize = switch (r.kind) {
        .@"packed" => blk: {
            if (!r.input_major) return error.BadFitqShape;
            const c2 = r.code2 orelse return error.UnknownFitqCode;
            break :blk (k / 16) * (n / 16) * @as(usize, c2.spec().W) * 4;
        },
        .plain8 => n * k,
        else => return error.BadFitqShape,
    };
    return .{ .w = w_len, .s = n * 4, .os = if (rot_out > 1) ((n + 31) / 32) * 4 else 0 };
}

/// Exact GPU bytes `loadLayer` allocates for `rank`'s local routed experts in `layer` (blob, signs, descs).
pub fn layerGpuBytes(idx: Index, layer: usize, total_experts: usize, inter: usize, latent: usize, rank: usize, world: usize) !usize {
    if (inter % 32 != 0 or latent % 32 != 0) return error.BadFitqShape;
    const rg = try rankRange(total_experts, rank, world);
    var nb: [192]u8 = undefined;
    var blob_bytes: usize = 0;
    var has_gu_sign = false;
    var has_dn_sign = false;
    for (0..rg.count) |el| {
        const e = rg.lo + el;
        const gr = try findRec(idx, &nb, layer, e, "gate_proj");
        const ur = try findRec(idx, &nb, layer, e, "up_proj");
        const dr = try findRec(idx, &nb, layer, e, "down_proj");
        const g = try recordPartLens(gr, inter, latent);
        const u = try recordPartLens(ur, inter, latent);
        const d = try recordPartLens(dr, latent, inter);
        if (gr.rot_in > 1 or ur.rot_in > 1) has_gu_sign = true;
        if (dr.rot_in > 1) has_dn_sign = true;
        for ([_]PartLens{ g, u, d }) |pl| {
            blob_bytes = align16(blob_bytes) + pl.w;
            blob_bytes = align16(blob_bytes) + pl.s;
            if (pl.os > 0) blob_bytes = align16(blob_bytes) + pl.os;
        }
    }
    var total: usize = @max(blob_bytes, 16) + rg.count * @sizeOf(ExpertDesc);
    if (has_gu_sign) total += ((latent + 31) / 32) * 4;
    if (has_dn_sign) total += ((inter + 31) / 32) * 4;
    return total;
}

/// Exact GPU bytes `loadLayer` allocates across every active MoE layer for `rank`'s local routed experts.
pub fn localRoutedBytes(idx: Index, dense: []const bool, total_experts: usize, inter: usize, latent: usize, rank: usize, world: usize) !usize {
    var total: usize = 0;
    for (dense, 0..) |is_dense, layer| {
        if (is_dense) continue;
        total += try layerGpuBytes(idx, layer, total_experts, inter, latent, rank, world);
    }
    return total;
}

/// Expert range [e_lo, e_lo + count) for `rank` of `world`.
pub fn rankRange(total: usize, rank: usize, world: usize) !struct { lo: usize, count: usize } {
    if (world == 0 or rank >= world or total == 0 or total % world != 0) return error.TpShape;
    const per = total / world;
    if (per > max_local_experts) return error.BadFitqShape;
    return .{ .lo = rank * per, .count = per };
}

/// Upload local rank's FITQ 2.0 routed experts for `layer` into contiguous 16-byte-aligned GPU storage.
pub fn loadLayer(
    w: *weights.Weights,
    ck: *core.checkpoint.Checkpoint,
    layer: usize,
    total_experts: usize,
    inter: usize,
    latent: usize,
    limit: f32,
    at_rank: weights.Rank,
) !Layer {
    const idx = ck.fitq orelse return error.MissingFitq;
    if (inter % 32 != 0 or latent % 32 != 0) return error.BadFitqShape;
    const rg = try rankRange(total_experts, at_rank.rank, at_rank.world);
    var nb: [192]u8 = undefined;

    // Pass 1: fail-closed validation and exact blob sizing across local experts.
    var blob_bytes: usize = 0;
    var gu_rot_in: ?u32 = null;
    var dn_rot_in: ?u32 = null;
    var gu_si_name: ?[]const u8 = null;
    var dn_si_name: ?[]const u8 = null;
    var rot_out_max_gu: u32 = 1;
    var rot_out_max_dn: u32 = 1;
    var gu_pure_c8 = true;
    var gu_pure_c7 = true;
    var dn_pure_c8 = true;
    var dn_pure_c7 = true;

    for (0..rg.count) |el| {
        const e = rg.lo + el;
        const g = try validateRec(try findRec(idx, &nb, layer, e, "gate_proj"), inter, latent);
        const u = try validateRec(try findRec(idx, &nb, layer, e, "up_proj"), inter, latent);
        const d = try validateRec(try findRec(idx, &nb, layer, e, "down_proj"), latent, inter);

        for ([_]ValidRec{ g, u, d }) |vr| {
            var si: usize = 0;
            while (si < vr.s_bytes.len) : (si += 4) {
                const bits = std.mem.readInt(u32, vr.s_bytes[si..][0..4], .little);
                if (!codes.isNormalPositiveF32(bits)) return error.BadFitqShape;
            }
        }
        if (gu_rot_in) |prev| {
            if (prev != g.rot_in or prev != u.rot_in) return error.BadFitqShape;
        } else {
            if (g.rot_in != u.rot_in) return error.BadFitqShape;
            gu_rot_in = g.rot_in;
        }
        if (dn_rot_in) |prev| {
            if (prev != d.rot_in) return error.BadFitqShape;
        } else dn_rot_in = d.rot_in;

        if (g.rot_in > 1) {
            const gn = g.sign_in_name orelse return error.BadFitqShape;
            const un = u.sign_in_name orelse return error.BadFitqShape;
            if (!std.mem.eql(u8, gn, un)) return error.BadFitqShape;
            if (gu_si_name) |prev| {
                if (!std.mem.eql(u8, prev, gn)) return error.BadFitqShape;
            } else gu_si_name = gn;
        }
        if (d.rot_in > 1) {
            const dn = d.sign_in_name orelse return error.BadFitqShape;
            if (dn_si_name) |prev| {
                if (!std.mem.eql(u8, prev, dn)) return error.BadFitqShape;
            } else dn_si_name = dn;
        }

        rot_out_max_gu = @max(rot_out_max_gu, @max(g.rot_out, u.rot_out));
        rot_out_max_dn = @max(rot_out_max_dn, d.rot_out);
        gu_pure_c8 = gu_pure_c8 and (g.code == fq3_code) and (u.code == fq3_code);
        gu_pure_c7 = gu_pure_c7 and (g.code == fq2p5_code) and (u.code == fq2p5_code);
        dn_pure_c8 = dn_pure_c8 and (d.code == fq3_code);
        dn_pure_c7 = dn_pure_c7 and (d.code == fq2p5_code);

        for ([_]ValidRec{ g, u, d }) |vr| {
            blob_bytes = align16(blob_bytes) + vr.w_bytes.len;
            blob_bytes = align16(blob_bytes) + vr.s_bytes.len;
            if (vr.os_bytes.len > 0) blob_bytes = align16(blob_bytes) + vr.os_bytes.len;
        }
    }

    const r_gu_in = gu_rot_in orelse 1;
    const r_dn_in = dn_rot_in orelse 1;
    const ep_gu_blk = @max(@as(u32, 128), @max(rot_out_max_gu, r_dn_in));
    const ep_dn_blk = @max(@as(u32, 128), rot_out_max_dn);
    if (inter % ep_gu_blk != 0 or latent % ep_dn_blk != 0) return error.BadFitqShape;

    const gu_sign_ptr: u64 = if (gu_si_name) |sn| try w.upload(try signBitsLen(idx, sn, latent)) else 0;
    const dn_sign_ptr: u64 = if (dn_si_name) |sn| try w.upload(try signBitsLen(idx, sn, inter)) else 0;

    // Pass 2: single GPU allocation per layer, upload each local expert's parts 16-byte aligned.
    var blob_buf = try DeviceBuffer.alloc(w.d, @max(blob_bytes, 16));
    errdefer blob_buf.free();
    try w.buffers.append(w.gpa, blob_buf);
    w.bytes += blob_buf.len;
    const base_ptr = blob_buf.ptr;

    const descs = try w.gpa.alloc(ExpertDesc, rg.count);
    defer w.gpa.free(descs);

    var at: usize = 0;
    for (0..rg.count) |el| {
        const e = rg.lo + el;
        const g = try validateRec(try findRec(idx, &nb, layer, e, "gate_proj"), inter, latent);
        const u = try validateRec(try findRec(idx, &nb, layer, e, "up_proj"), inter, latent);
        const d = try validateRec(try findRec(idx, &nb, layer, e, "down_proj"), latent, inter);

        var ptrs: [3][3]u64 = undefined;
        for ([_]ValidRec{ g, u, d }, 0..) |vr, pi| {
            at = align16(at);
            try blob_buf.upload(at, vr.w_bytes);
            ptrs[pi][0] = base_ptr + at;
            at += vr.w_bytes.len;

            at = align16(at);
            try blob_buf.upload(at, vr.s_bytes);
            ptrs[pi][1] = base_ptr + at;
            at += vr.s_bytes.len;

            if (vr.os_bytes.len > 0) {
                at = align16(at);
                try blob_buf.upload(at, vr.os_bytes);
                ptrs[pi][2] = base_ptr + at;
                at += vr.os_bytes.len;
            } else {
                ptrs[pi][2] = 0;
            }
        }
        const codes_packed: u32 = @as(u32, g.code) | (@as(u32, u.code) << 8) | (@as(u32, d.code) << 16);
        const rot_packed: u32 = @as(u32, try log2Pow2(g.rot_out)) |
            (@as(u32, try log2Pow2(u.rot_out)) << 8) |
            (@as(u32, try log2Pow2(d.rot_in)) << 16) |
            (@as(u32, try log2Pow2(d.rot_out)) << 24);
        descs[el] = .{
            .gate_w = ptrs[0][0],
            .gate_s = ptrs[0][1],
            .gate_os = ptrs[0][2],
            .up_w = ptrs[1][0],
            .up_s = ptrs[1][1],
            .up_os = ptrs[1][2],
            .down_w = ptrs[2][0],
            .down_s = ptrs[2][1],
            .down_os = ptrs[2][2],
            .unit_g = g.unit,
            .unit_u = u.unit,
            .unit_d = d.unit,
            .codes_g_u_d = codes_packed,
            .rot_log2 = rot_packed,
        };
    }

    const descs_ptr = try w.upload(std.mem.sliceAsBytes(descs));
    return .{
        .experts_dev = descs_ptr,
        .gu_sign_in = gu_sign_ptr,
        .dn_sign_in = dn_sign_ptr,
        .rot_in_gu = r_gu_in,
        .rot_out_max_gu = rot_out_max_gu,
        .rot_in_dn = r_dn_in,
        .rot_out_max_dn = rot_out_max_dn,
        .e_lo = @intCast(rg.lo),
        .local_experts = @intCast(rg.count),
        .total_experts = @intCast(total_experts),
        .inter = @intCast(inter),
        .latent = @intCast(latent),
        .limit = limit,
        .gu_pure_c8 = gu_pure_c8,
        .gu_pure_c7 = gu_pure_c7,
        .dn_pure_c8 = dn_pure_c8,
        .dn_pure_c7 = dn_pure_c7,
    };
}

/// Fail-closed validation before any GPU launch (returns error with 0 launches on malformed inputs).
pub fn validateCall(fq: Layer, sc: Scratch, rows: usize, topk: usize, x: u64, x_stride: usize, pick: u64, ey: u64) !void {
    if (rows == 0 or topk == 0 or fq.local_experts == 0 or fq.local_experts > max_local_experts) return error.BadFitqShape;
    if (@as(u64, fq.e_lo) + fq.local_experts > fq.total_experts) return error.BadFitqShape;
    if (fq.inter == 0 or fq.latent == 0 or fq.inter % 32 != 0 or fq.latent % 32 != 0) return error.BadFitqShape;
    if (x_stride < fq.latent) return error.BadFitqShape;
    if (fq.rot_in_gu == 0 or fq.latent % fq.rot_in_gu != 0 or fq.rot_in_gu > max_rot) return error.BadFitqShape;
    if (fq.rot_in_dn == 0 or fq.inter % fq.rot_in_dn != 0 or fq.rot_in_dn > max_rot) return error.BadFitqShape;
    const ep_gu_blk = @max(@as(u32, 128), @max(fq.rot_out_max_gu, fq.rot_in_dn));
    const ep_dn_blk = @max(@as(u32, 128), fq.rot_out_max_dn);
    if (fq.inter % ep_gu_blk != 0 or fq.latent % ep_dn_blk != 0) return error.BadFitqShape;
    if ((fq.rot_in_gu > 1 and fq.gu_sign_in == 0) or (fq.rot_in_dn > 1 and fq.dn_sign_in == 0)) return error.BadFitqShape;
    const pairs = std.math.mul(usize, rows, topk) catch return error.BadFitqShape;
    const active = @min(pairs, fq.local_experts);
    if (rows > sc.max_rows or pairs > sc.max_pairs or active > sc.max_active) return error.BadFitqShape;
    if (fq.experts_dev == 0 or x == 0 or pick == 0 or ey == 0) return error.BadFitqShape;
    if (sc.xrot == 0 or sc.part_gu == 0 or sc.act_rot == 0 or sc.part_dn == 0 or sc.jobs == 0 or sc.pairs == 0) return error.BadFitqShape;
}

/// Run one chunk (`rows <= sc.max_rows`) of FITQ 2.0 routed experts into FP32 `ey[rows * topk, latent]`.
pub fn forwardChunk(
    k: *const Kernels,
    s: Stream,
    fq: Layer,
    sc: Scratch,
    x: u64,
    x_stride: usize,
    pick: u64,
    ey: u64,
    rows: usize,
    topk: usize,
) !void {
    try validateCall(fq, sc, rows, topk, x, x_stride, pick, ey);
    const pairs = rows * topk;
    const max_active: usize = @min(pairs, fq.local_experts);
    const L: usize = fq.latent;
    const I: usize = fq.inter;
    const ep_gu_blk: usize = @max(@as(u32, 128), @max(fq.rot_out_max_gu, fq.rot_in_dn));
    const ep_dn_blk: usize = @max(@as(u32, 128), fq.rot_out_max_dn);

    // 1. Input rotation: strided BF16 x[rows, x_stride] -> contiguous FP32 xrot[rows, L].
    {
        var a: cuda.launch.Args = .{};
        a.add(x);
        a.add(@as(c_int, @intCast(x_stride)));
        a.add(fq.gu_sign_in);
        a.add(sc.xrot);
        inline for (.{ rows, L, @as(usize, fq.rot_in_gu) }) |v| a.add(@as(c_int, @intCast(v)));
        const gx = if (fq.rot_in_gu > 1) cdiv(L, fq.rot_in_gu) else cdiv(L, 128);
        try cuda.launch.launch(k.rot_in, .{ .grid = .{ .x = gx, .y = @intCast(rows) }, .block = .{ .x = 128 } }, s, &a);
    }

    // 2. Pack local active experts [e_lo, e_lo + local_experts) -> jobs + pairs.
    {
        var a: cuda.launch.Args = .{};
        inline for (.{ pick, fq.experts_dev, sc.jobs, sc.pairs }) |v| a.add(v);
        inline for (.{ rows, topk, @as(usize, fq.e_lo), @as(usize, fq.local_experts), max_active }) |v| a.add(@as(c_int, @intCast(v)));
        try cuda.launch.launch(k.pack, .{ .grid = .{ .x = 1 }, .block = .{ .x = 256 } }, s, &a);
    }

    // 3A. Gate & Up Stage 1.
    {
        var a: cuda.launch.Args = .{};
        inline for (.{ sc.xrot, sc.jobs, sc.pairs, sc.part_gu }) |v| a.add(v);
        inline for (.{ max_active, L, I }) |v| a.add(@as(c_int, @intCast(v)));
        const f = if (fq.gu_pure_c8) k.gu_c8 else if (fq.gu_pure_c7) k.gu_c7 else k.gu_any;
        try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(I / 32), .y = @intCast(max_active), .z = 2 }, .block = .{ .x = 256 } }, s, &a);
    }

    // 3B. Gate & Up epilogue: scale + rot_out + Hy4 pre-SiLU clamped SwiGLU + down rot_in -> FP32 act_rot.
    {
        var a: cuda.launch.Args = .{};
        inline for (.{ sc.part_gu, sc.jobs, sc.pairs, sc.act_rot, fq.dn_sign_in }) |v| a.add(v);
        inline for (.{ max_active, I, ep_gu_blk }) |v| a.add(@as(c_int, @intCast(v)));
        a.add(fq.limit);
        try cuda.launch.launch(k.gu_epi, .{ .grid = .{ .x = @intCast(I / ep_gu_blk), .y = @intCast(max_active) }, .block = .{ .x = 128 } }, s, &a);
    }

    // 4A. Down Stage 1.
    {
        var a: cuda.launch.Args = .{};
        inline for (.{ sc.act_rot, sc.jobs, sc.pairs, sc.part_dn }) |v| a.add(v);
        inline for (.{ max_active, L, I }) |v| a.add(@as(c_int, @intCast(v)));
        const f = if (fq.dn_pure_c8) k.dn_c8 else if (fq.dn_pure_c7) k.dn_c7 else k.dn_any;
        try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(L / 32), .y = @intCast(max_active) }, .block = .{ .x = 256 } }, s, &a);
    }

    // 4B. Down epilogue: scale + rot_out -> FP32 ey[pairs, L].
    {
        var a: cuda.launch.Args = .{};
        inline for (.{ sc.part_dn, sc.jobs, sc.pairs, ey }) |v| a.add(v);
        inline for (.{ max_active, L, ep_dn_blk }) |v| a.add(@as(c_int, @intCast(v)));
        try cuda.launch.launch(k.dn_epi_f32, .{ .grid = .{ .x = @intCast(L / ep_dn_blk), .y = @intCast(max_active) }, .block = .{ .x = 128 } }, s, &a);
    }
}

test "hy4 FITQ2 ExpertDesc ABI and fail-closed forwardChunk refusal with zero GPU launches" {
    try std.testing.expectEqual(@as(usize, 104), @sizeOf(ExpertDesc));
    try std.testing.expectEqual(@as(usize, 72), @offsetOf(ExpertDesc, "unit_g"));
    try std.testing.expectEqual(@as(usize, 84), @offsetOf(ExpertDesc, "codes_g_u_d"));
    try std.testing.expectEqual(@as(usize, 92), @offsetOf(ExpertDesc, "pair_offset"));
    const lay = Scratch.layout(4096, 16, 512, 1536, 1536);
    try std.testing.expectEqual(@as(usize, 256), lay.cap_rows);
    try std.testing.expectEqual(@as(usize, 4096), lay.cap_pairs);
    try std.testing.expectEqual(@as(usize, 512), lay.cap_active);
    try std.testing.expectEqual(@as(usize, 512 * @sizeOf(ExpertDesc)), lay.sizes[4]);
    try std.testing.expectEqual(@as(usize, 4096 * 8), lay.sizes[5]);
    try std.testing.expectEqual(@as(usize, 102322176), lay.total);

    const k: Kernels = undefined;
    const s: Stream = undefined;
    const base_fq: Layer = .{
        .experts_dev = 0x1000,
        .gu_sign_in = 0x2000,
        .dn_sign_in = 0x3000,
        .rot_in_gu = 128,
        .rot_out_max_gu = 128,
        .rot_in_dn = 128,
        .rot_out_max_dn = 128,
        .e_lo = 0,
        .local_experts = 256,
        .total_experts = 512,
        .inter = 1536,
        .latent = 1536,
        .limit = 10.0,
    };
    const base_sc: Scratch = .{
        .buf = undefined,
        .xrot = 0x4000,
        .part_gu = 0x5000,
        .act_rot = 0x6000,
        .part_dn = 0x7000,
        .jobs = 0x8000,
        .pairs = 0x9000,
        .max_rows = 16,
        .max_pairs = 256,
        .max_active = 256,
    };
    // Every refusal returns before touching Stream/Driver (zero GPU launches).
    try std.testing.expectError(error.BadFitqShape, forwardChunk(&k, s, base_fq, base_sc, 1, 1536, 2, 3, 0, 16));
    try std.testing.expectError(error.BadFitqShape, forwardChunk(&k, s, base_fq, base_sc, 1, 1536, 2, 3, 17, 16));
    try std.testing.expectError(error.BadFitqShape, forwardChunk(&k, s, base_fq, base_sc, 1, 1024, 2, 3, 1, 16));
    var bad = base_fq;
    bad.gu_sign_in = 0;
    try std.testing.expectError(error.BadFitqShape, forwardChunk(&k, s, bad, base_sc, 1, 1536, 2, 3, 1, 16));
    bad = base_fq;
    bad.e_lo = 300;
    try std.testing.expectError(error.BadFitqShape, forwardChunk(&k, s, bad, base_sc, 1, 1536, 2, 3, 1, 16));
    bad = base_fq;
    bad.inter = 1552;
    try std.testing.expectError(error.BadFitqShape, forwardChunk(&k, s, bad, base_sc, 1, 1536, 2, 3, 1, 16));
}

test "hy4 FITQ2 localRoutedBytes matches pass-1 per-tensor w/s/os bytes on mixed codes and plain8" {
    const mk = struct {
        fn rec(name: []const u8, kind: core.fitq.Kind, code2: ?codes.Code, n: usize, k: usize, rin: usize, rout: usize) Record {
            return .{
                .name = name,
                .kind = kind,
                .layer = 1,
                .role = "experts",
                .rank = 2,
                .shape = .{ n, k, 0, 0, 0 },
                .code2 = code2,
                .s_row_f32 = true,
                .input_major = kind == .@"packed",
                .rot_in = rin,
                .rot_out = rout,
            };
        }
    }.rec;
    // Layer 0 dense, layer 1 MoE with 2 experts: e0 = fq2/fq3p5/fq6, e1 = plain8 with rot_in=32 and rot_out=32.
    const recs = [_]Record{
        mk("model.layers.1.mlp.experts.0.down_proj.weight", .@"packed", .fq6, 64, 32, 1, 1),
        mk("model.layers.1.mlp.experts.0.gate_proj.weight", .@"packed", .fq2, 32, 64, 1, 1),
        mk("model.layers.1.mlp.experts.0.up_proj.weight", .@"packed", .fq3p5, 32, 64, 1, 1),
        mk("model.layers.1.mlp.experts.1.down_proj.weight", .plain8, null, 64, 32, 32, 32),
        mk("model.layers.1.mlp.experts.1.gate_proj.weight", .plain8, null, 32, 64, 32, 32),
        mk("model.layers.1.mlp.experts.1.up_proj.weight", .plain8, null, 32, 64, 32, 32),
    };
    const idx: Index = .{ .records = &recs, .version = 2 };
    const dense = [_]bool{ true, false };
    // Rank 0 (e0): 8 tiles each; W={16,28,48} -> w={512,896,1536}, s={128,128,256}.
    const want_r0: usize = (512 + 128 + 896 + 128 + 1536 + 256) + @sizeOf(ExpertDesc);
    try std.testing.expectEqual(want_r0, try localRoutedBytes(idx, &dense, 2, 32, 64, 0, 2));
    // Rank 1 (e1 plain8): w=2048, s={128,128,256}, os={4,4,8} aligned to 16, plus signs (8+4).
    const blob_r1: usize = align16(align16(2048 + 128) + 4) + align16(2048 + 128) + 4;
    const blob_r1_full: usize = align16(blob_r1) + 2048 + 256 + 8;
    const want_r1: usize = blob_r1_full + @sizeOf(ExpertDesc) + 8 + 4;
    try std.testing.expectEqual(want_r1, try localRoutedBytes(idx, &dense, 2, 32, 64, 1, 2));
}
