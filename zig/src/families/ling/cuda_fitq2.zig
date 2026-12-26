//! Ling-3.3 FITQ 2.0 routed MoE loader, sizing, and CUDA dispatch (TP=1 and TP=2 expert-partitioned).
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const graph = @import("graph.zig");
const proj = @import("weights_proj.zig");

const fitq2 = core.fitq.v2;
const codes = fitq2.codes;
const Record = core.fitq.Record;
const Index = core.fitq.Index;

pub const max_local_experts: usize = 512;
pub const max_rot: u32 = 512;
const plain8_code: u8 = 15;
const fq2p5_code: u8 = 7;

/// Device descriptor for one local FITQ 2.0 expert (matches ling_fitq2::ExpertDesc, 104 bytes).
pub const ExpertDesc = extern struct {
    gate_w: u64 = 0,
    gate_s: u64 = 0,
    gate_os: u64 = 0,
    up_w: u64 = 0,
    up_s: u64 = 0,
    up_os: u64 = 0,
    down_w: u64 = 0,
    down_s: u64 = 0,
    down_os: u64 = 0,
    unit_g: f32 = 1.0,
    unit_u: f32 = 1.0,
    unit_d: f32 = 1.0,
    codes_g_u_d: u32 = 0,
    rot_log2: u32 = 0,
    pair_offset: u32 = 0,
    count: u32 = 0,
    pad0: u32 = 0,
};

comptime {
    if (@sizeOf(ExpertDesc) != 104) @compileError("ling.cuda_fitq2.ExpertDesc must be 104 bytes");
}

/// Loaded FITQ 2.0 routed experts for one MoE layer on this rank (expert range [e_lo, e_lo + local_experts)).
pub const Layer = struct {
    experts_dev: u64 = 0,
    gu_sign_in: u64 = 0,
    dn_sign_in: u64 = 0,
    rot_in_gu: u32 = 1,
    rot_out_max_gu: u32 = 1,
    rot_in_dn: u32 = 1,
    rot_out_max_dn: u32 = 1,
    e_lo: u32 = 0,
    local_experts: u32 = 0,
    total_experts: u32 = 0,
    inter: u32 = 0,
    hidden: u32 = 0,
    limit: f32 = 0,
    gu_pure_c7: bool = false,
    dn_pure_c7: bool = false,
};

/// Scratch sub-allocations inside `state.Buffers` for FITQ 2.0 routed MoE execution.
pub const Scratch = struct {
    xrot: u64 = 0, // fp32 [rows][hidden]
    part_gu: u64 = 0, // fp32 [pairs_routed * 2][inter]
    act_rot: u64 = 0, // fp32 [pairs_routed][inter]
    part_dn: u64 = 0, // fp32 [pairs_routed][hidden]
    jobs: u64 = 0, // ExpertDesc [max_active]
    pairs: u64 = 0, // uint2 [pairs_routed]
    max_rows: usize = 0,
    max_pairs: usize = 0,
    max_active: usize = 0,
};

pub fn scratchSizes(rows: usize, topk: usize, local_experts: usize, hidden: usize, inter: usize) [6]usize {
    const pairs = rows * topk;
    const active = @min(pairs, local_experts);
    return .{
        rows * hidden * 4,
        pairs * 2 * inter * 4,
        pairs * inter * 4,
        pairs * hidden * 4,
        active * @sizeOf(ExpertDesc),
        pairs * 8,
    };
}

fn align16(n: usize) usize {
    return std.mem.alignForward(usize, n, 16);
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

fn findRec(idx: Index, buf: *[192]u8, layer: u32, expert: usize, comptime p: []const u8) !*const Record {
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

/// Expert range [e_lo, e_lo + local) for `rank` of `world`.
pub fn rankRange(total: usize, rank: u32, world: u32) !struct { lo: usize, count: usize } {
    if (world == 0 or rank >= world or total == 0 or total % world != 0) return error.TpShape;
    const per = total / world;
    if (per > max_local_experts) return error.BadFitqShape;
    return .{ .lo = @as(usize, rank) * per, .count = per };
}

/// Exact GPU allocation sizes for one FITQ 2.0 MoE layer on `rank` of `world` (mirrors loadLayer).
pub fn layerBytes(idx: Index, layer: u32, total_experts: usize, inter: usize, hidden: usize, rank: u32, world: u32) !struct { blob: usize, descs: usize, gu_sign: usize, dn_sign: usize } {
    const rg = try rankRange(total_experts, rank, world);
    var nb: [192]u8 = undefined;
    var blob: usize = 0;
    var gu_rot: u32 = 1;
    var dn_rot: u32 = 1;
    for (0..rg.count) |el| {
        const e = rg.lo + el;
        const g = try validateRec(try findRec(idx, &nb, layer, e, "gate_proj"), inter, hidden);
        const u = try validateRec(try findRec(idx, &nb, layer, e, "up_proj"), inter, hidden);
        const d = try validateRec(try findRec(idx, &nb, layer, e, "down_proj"), hidden, inter);
        gu_rot = @max(gu_rot, @max(g.rot_in, u.rot_in));
        dn_rot = @max(dn_rot, d.rot_in);
        for ([_]ValidRec{ g, u, d }) |vr| {
            blob = align16(blob) + vr.w_bytes.len;
            blob = align16(blob) + vr.s_bytes.len;
            if (vr.os_bytes.len > 0) blob = align16(blob) + vr.os_bytes.len;
        }
    }
    return .{
        .blob = @max(blob, 16),
        .descs = rg.count * @sizeOf(ExpertDesc),
        .gu_sign = if (gu_rot > 1) ((hidden + 31) / 32) * 4 else 0,
        .dn_sign = if (dn_rot > 1) ((inter + 31) / 32) * 4 else 0,
    };
}

/// Load local rank's FITQ 2.0 routed experts for `layer` into contiguous 16-byte-aligned GPU storage.
pub fn loadLayer(r: *proj.Reader, layer: u32, total_experts: usize, inter: usize, hidden: usize, limit: f32, rank: u32, world: u32) !Layer {
    const idx = r.ck.fitq orelse return error.MissingFitq;
    if (inter % 32 != 0 or hidden % 32 != 0) return error.BadFitqShape;
    const rg = try rankRange(total_experts, rank, world);
    var nb: [192]u8 = undefined;

    // Pass 1: fail-closed validation and exact blob sizing across local experts.
    var blob_bytes: usize = 0;
    var gu_rot_in: ?u32 = null;
    var dn_rot_in: ?u32 = null;
    var gu_si_name: ?[]const u8 = null;
    var dn_si_name: ?[]const u8 = null;
    var rot_out_max_gu: u32 = 1;
    var rot_out_max_dn: u32 = 1;
    var gu_pure_c7 = true;
    var dn_pure_c7 = true;

    for (0..rg.count) |el| {
        const e = rg.lo + el;
        const g = try validateRec(try findRec(idx, &nb, layer, e, "gate_proj"), inter, hidden);
        const u = try validateRec(try findRec(idx, &nb, layer, e, "up_proj"), inter, hidden);
        const d = try validateRec(try findRec(idx, &nb, layer, e, "down_proj"), hidden, inter);

        // Validate every s_row entry is finite positive normal FP32.
        for ([_]ValidRec{ g, u, d }) |vr| {
            var si: usize = 0;
            while (si < vr.s_bytes.len) : (si += 4) {
                const bits = std.mem.readInt(u32, vr.s_bytes[si..][0..4], .little);
                if (!codes.isNormalPositiveF32(bits)) return error.BadFitqShape;
            }
        }
        // Layer-shared input rotation & sign_in check.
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
        gu_pure_c7 = gu_pure_c7 and (g.code == fq2p5_code) and (u.code == fq2p5_code);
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
    if (inter % ep_gu_blk != 0 or hidden % ep_dn_blk != 0) return error.BadFitqShape;

    // Upload shared layer sign_in vectors.
    var lb: [96]u8 = undefined;
    const gu_sign_ptr: u64 = if (gu_si_name) |sn|
        try r.store.keep(try signBitsLen(idx, sn, hidden), try std.fmt.bufPrint(&lb, "ling.{d}.fq2.gu_sign_in", .{layer}))
    else
        0;
    const dn_sign_ptr: u64 = if (dn_si_name) |sn|
        try r.store.keep(try signBitsLen(idx, sn, inter), try std.fmt.bufPrint(&lb, "ling.{d}.fq2.dn_sign_in", .{layer}))
    else
        0;

    // Pass 2: single GPU allocation per layer, upload each local expert's parts 16-byte aligned.
    const base_ptr = try r.store.alloc(@max(blob_bytes, 16), try std.fmt.bufPrint(&lb, "ling.{d}.fq2.blob", .{layer}));
    const blob_buf = &r.store.buffers.items[r.store.buffers.items.len - 1];
    const descs = try r.gpa.alloc(ExpertDesc, rg.count);
    defer r.gpa.free(descs);

    var at: usize = 0;
    for (0..rg.count) |el| {
        const e = rg.lo + el;
        const g = try validateRec(try findRec(idx, &nb, layer, e, "gate_proj"), inter, hidden);
        const u = try validateRec(try findRec(idx, &nb, layer, e, "up_proj"), inter, hidden);
        const d = try validateRec(try findRec(idx, &nb, layer, e, "down_proj"), hidden, inter);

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
        if ((el + 1) % 32 == 0) r.ck.release();
    }
    r.ck.release();

    const descs_ptr = try r.store.keep(std.mem.sliceAsBytes(descs), try std.fmt.bufPrint(&lb, "ling.{d}.fq2.descs", .{layer}));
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
        .hidden = @intCast(hidden),
        .limit = limit,
        .gu_pure_c7 = gu_pure_c7,
        .dn_pure_c7 = dn_pure_c7,
    };
}

/// Fail-closed validation before any GPU launch (returns error with 0 launches on malformed inputs).
pub fn validateCall(fq: Layer, sc: Scratch, rows: usize, topk: usize, slots: usize, x: u64, pick: u64, wts: u64, ey: u64, out: u64) !void {
    if (rows == 0 or topk == 0 or slots < topk or fq.local_experts == 0 or fq.local_experts > max_local_experts) return error.BadFitqShape;
    if (@as(u64, fq.e_lo) + fq.local_experts > fq.total_experts) return error.BadFitqShape;
    if (fq.inter == 0 or fq.hidden == 0 or fq.inter % 32 != 0 or fq.hidden % 32 != 0) return error.BadFitqShape;
    if (fq.rot_in_gu == 0 or fq.hidden % fq.rot_in_gu != 0 or fq.rot_in_gu > max_rot) return error.BadFitqShape;
    if (fq.rot_in_dn == 0 or fq.inter % fq.rot_in_dn != 0 or fq.rot_in_dn > max_rot) return error.BadFitqShape;
    const ep_gu_blk = @max(@as(u32, 128), @max(fq.rot_out_max_gu, fq.rot_in_dn));
    const ep_dn_blk = @max(@as(u32, 128), fq.rot_out_max_dn);
    if (fq.inter % ep_gu_blk != 0 or fq.hidden % ep_dn_blk != 0) return error.BadFitqShape;
    if ((fq.rot_in_gu > 1 and fq.gu_sign_in == 0) or (fq.rot_in_dn > 1 and fq.dn_sign_in == 0)) return error.BadFitqShape;
    const pairs = std.math.mul(usize, rows, topk) catch return error.BadFitqShape;
    const active = @min(pairs, fq.local_experts);
    if (rows > sc.max_rows or pairs > sc.max_pairs or active > sc.max_active) return error.BadFitqShape;
    if (fq.experts_dev == 0 or x == 0 or pick == 0 or wts == 0 or ey == 0 or out == 0) return error.BadFitqShape;
    if (sc.xrot == 0 or sc.part_gu == 0 or sc.act_rot == 0 or sc.part_dn == 0 or sc.jobs == 0 or sc.pairs == 0) return error.BadFitqShape;
}

/// Run FITQ 2.0 routed MoE + local-rank weighted combine (+ optional shared expert) on stream `o.s`.
pub fn forward(o: graph.Ops, fq: Layer, sc: Scratch, x: u64, pick: u64, wts: u64, ey: u64, shared: u64, out: u64, rows: usize, topk: usize, slots: usize) !void {
    try validateCall(fq, sc, rows, topk, slots, x, pick, wts, ey, out);
    const pairs = rows * topk;
    const max_active: usize = @min(pairs, fq.local_experts);
    const H: usize = fq.hidden;
    const I: usize = fq.inter;
    const ep_gu_blk: usize = @max(@as(u32, 128), @max(fq.rot_out_max_gu, fq.rot_in_dn));
    const ep_dn_blk: usize = @max(@as(u32, 128), fq.rot_out_max_dn);

    // 1. Input rotation: BF16 x -> FP32 xrot.
    {
        var a: cuda.Args = .{};
        inline for (.{ x, fq.gu_sign_in, sc.xrot }) |v| a.add(v);
        inline for (.{ rows, H, @as(usize, fq.rot_in_gu) }) |v| a.add(@as(c_int, @intCast(v)));
        const gx = if (fq.rot_in_gu > 1) cdiv(H, fq.rot_in_gu) else cdiv(H, 128);
        try cuda.launch.launch(o.m.fq2_rot_in, .{ .grid = .{ .x = gx, .y = @intCast(rows) }, .block = .{ .x = 128 } }, o.s, &a);
    }

    // 2. Pack local active experts [e_lo, e_lo + local_experts) -> jobs + pairs.
    {
        var a: cuda.Args = .{};
        inline for (.{ pick, fq.experts_dev, sc.jobs, sc.pairs }) |v| a.add(v);
        inline for (.{ rows, topk, slots, @as(usize, fq.e_lo), @as(usize, fq.local_experts), max_active }) |v| a.add(@as(c_int, @intCast(v)));
        try cuda.launch.launch(o.m.fq2_pack, .{ .grid = .{ .x = 1 }, .block = .{ .x = 256 } }, o.s, &a);
    }

    // 3A. Gate & Up Stage 1.
    {
        var a: cuda.Args = .{};
        inline for (.{ sc.xrot, sc.jobs, sc.pairs, sc.part_gu }) |v| a.add(v);
        inline for (.{ max_active, H, I }) |v| a.add(@as(c_int, @intCast(v)));
        const f = if (fq.gu_pure_c7) o.m.fq2_gu_c7 else o.m.fq2_gu_any;
        try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(I / 32), .y = @intCast(max_active), .z = 2 }, .block = .{ .x = 256 } }, o.s, &a);
    }

    // 3B. Gate & Up epilogue: scale + rot_out + clamped SwiGLU + down rot_in -> FP32 act_rot.
    {
        var a: cuda.Args = .{};
        inline for (.{ sc.part_gu, sc.jobs, sc.pairs, sc.act_rot, fq.dn_sign_in }) |v| a.add(v);
        inline for (.{ max_active, I, ep_gu_blk }) |v| a.add(@as(c_int, @intCast(v)));
        a.add(fq.limit);
        try cuda.launch.launch(o.m.fq2_gu_epi, .{ .grid = .{ .x = @intCast(I / ep_gu_blk), .y = @intCast(max_active) }, .block = .{ .x = 128 } }, o.s, &a);
    }

    // 4A. Down Stage 1.
    {
        var a: cuda.Args = .{};
        inline for (.{ sc.act_rot, sc.jobs, sc.pairs, sc.part_dn }) |v| a.add(v);
        inline for (.{ max_active, H, I }) |v| a.add(@as(c_int, @intCast(v)));
        const f = if (fq.dn_pure_c7) o.m.fq2_dn_c7 else o.m.fq2_dn_any;
        try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(H / 32), .y = @intCast(max_active) }, .block = .{ .x = 256 } }, o.s, &a);
    }

    // 4B. Down epilogue: scale + rot_out -> BF16 ey.
    {
        var a: cuda.Args = .{};
        inline for (.{ sc.part_dn, sc.jobs, sc.pairs, ey }) |v| a.add(v);
        inline for (.{ max_active, H, topk, slots, ep_dn_blk }) |v| a.add(@as(c_int, @intCast(v)));
        try cuda.launch.launch(o.m.fq2_dn_epi, .{ .grid = .{ .x = @intCast(H / ep_dn_blk), .y = @intCast(max_active) }, .block = .{ .x = 128 } }, o.s, &a);
    }

    // 5. Local-rank weighted combine + shared expert residual.
    {
        var a: cuda.Args = .{};
        inline for (.{ ey, pick, wts, shared, out }) |v| a.add(v);
        inline for (.{ @as(i64, @intCast(rows)), @as(i64, @intCast(H)) }) |v| a.add(v);
        inline for (.{ slots, topk, @as(usize, fq.e_lo), @as(usize, fq.e_lo + fq.local_experts) }) |v| a.add(@as(c_int, @intCast(v)));
        try cuda.launch.launch(o.m.fq2_combine, .{ .grid = .{ .x = @intCast(rows), .y = cdiv(H, 256) }, .block = .{ .x = 256 } }, o.s, &a);
    }
}

test "FITQ2 ExpertDesc ABI and fail-closed forward refusal with zero GPU launches" {
    const fake = @import("fake_driver.zig");
    try std.testing.expectEqual(@as(usize, 104), @sizeOf(ExpertDesc));
    try std.testing.expectEqual(@as(usize, 72), @offsetOf(ExpertDesc, "unit_g"));
    try std.testing.expectEqual(@as(usize, 84), @offsetOf(ExpertDesc, "codes_g_u_d"));
    try std.testing.expectEqual(@as(usize, 92), @offsetOf(ExpertDesc, "pair_offset"));

    fake.reset(null, 0);
    const d = fake.driver();
    var m: graph.Modules = undefined;
    const o: graph.Ops = .{ .m = &m, .s = .{ .d = &d, .handle = null }, .prompt = false, .part = 0 };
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
        .inter = 1280,
        .hidden = 4096,
    };
    const base_sc: Scratch = .{
        .xrot = 0x4000,
        .part_gu = 0x5000,
        .act_rot = 0x6000,
        .part_dn = 0x7000,
        .jobs = 0x8000,
        .pairs = 0x9000,
        .max_rows = 16,
        .max_pairs = 128,
        .max_active = 128,
    };
    // Zero rows refused with zero GPU launches.
    try std.testing.expectError(error.BadFitqShape, forward(o, base_fq, base_sc, 1, 2, 3, 4, 0, 5, 0, 8, 9));
    // Rows exceeding scratch refused.
    try std.testing.expectError(error.BadFitqShape, forward(o, base_fq, base_sc, 1, 2, 3, 4, 0, 5, 17, 8, 9));
    // Missing sign_in when rot_in > 1 refused.
    var bad = base_fq;
    bad.gu_sign_in = 0;
    try std.testing.expectError(error.BadFitqShape, forward(o, bad, base_sc, 1, 2, 3, 4, 0, 5, 1, 8, 9));
    // Expert range overflow refused.
    bad = base_fq;
    bad.e_lo = 300;
    try std.testing.expectError(error.BadFitqShape, forward(o, bad, base_sc, 1, 2, 3, 4, 0, 5, 1, 8, 9));
    // Non-32-aligned hidden/inter refused.
    bad = base_fq;
    bad.inter = 1296;
    try std.testing.expectError(error.BadFitqShape, forward(o, bad, base_sc, 1, 2, 3, 4, 0, 5, 1, 8, 9));
    // Zero kernel launches across every refusal.
    try std.testing.expectEqual(@as(u64, 0), fake.count());
}
