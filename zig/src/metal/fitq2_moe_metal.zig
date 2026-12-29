//! Model-agnostic FITQ 2.0 grouped MoE Metal 3.2 lossless FP32 planner, ABI, and encoders.
const std = @import("std");
const v2 = @import("fitq2_metal.zig");

pub const tile_dim = v2.tile_dim;
pub const plain8_code_id = v2.plain8_code_id;
pub const fq3p5_code_id: u32 = 9;
pub const fq5_code_id: u32 = 12;
pub const fq6_code_id: u32 = 14;
pub const payloadBytes = v2.payloadBytes;
pub const signBytes = v2.signBytes;
pub const validateNoAlias = v2.validateNoAlias;

pub const ActKind = enum(u32) { clamped_relu2 = 0, swiglu = 1 };

pub const ExpertDesc = extern struct {
    w_off: u64,
    s_off: u64,
    sin_off: u64,
    sout_off: u64,
    slab_idx: u32 = 0,
    pad: u32 = 0,
};

pub const GroupedMoeArgs = extern struct {
    n: u32,
    k: u32,
    rows: u32,
    top_k: u32,
    split_k: u32,
    code: u32,
    num_experts: u32,
    has_in_signs: u32 = 0,
    has_out_signs: u32 = 0,
    out_f32: u32 = 1,
    act_kind: u32 = 0,
    per_slot_x: u32 = 0,
    clamp_scale: f32 = 16.0,
    routed_scale: f32 = 1.0,
    pad0: u32 = 0,
    pad1: u32 = 0,
    w0_bytes: u64 = 0,
    w1_bytes: u64 = 0,
    s_bytes: u64 = 0,
    sin_bytes: u64 = 0,
    sout_bytes: u64 = 0,
    x_bytes: u64 = 0,
    y_bytes: u64 = 0,
    p_bytes: u64 = 0,
    out_bytes: u64 = 0,
    wt_bytes: u64 = 0,
    num_jobs: u32 = 0,
    pad2: u32 = 0,
};

pub const GroupedJob = extern struct {
    expert_id: u32,
    count: u32,
    token_ids: [4]u32 = .{ 0, 0, 0, 0 },
    out_slots: [4]u32 = .{ 0, 0, 0, 0 },
};

comptime {
    if (@sizeOf(ExpertDesc) != 40 or @alignOf(ExpertDesc) != 8) @compileError("ExpertDesc ABI");
    if (@sizeOf(GroupedMoeArgs) != 152 or @alignOf(GroupedMoeArgs) != 8) @compileError("GroupedMoeArgs ABI");
    if (@sizeOf(GroupedJob) != 40 or @alignOf(GroupedJob) != 4) @compileError("GroupedJob ABI");
}

pub const Entry = struct { symbol: []const u8, threads: u32, tg_bytes: u32 = 0, buffers: u8 };

pub const entries = [_]Entry{
    .{ .symbol = "tf_fitq2_moe_gemv_fq3p5_ns_sg1", .threads = 32, .buffers = 9 },
    .{ .symbol = "tf_fitq2_moe_gemv_fq3p5_ns_sg2", .threads = 64, .buffers = 9 },
    .{ .symbol = "tf_fitq2_moe_gemv_fq3p5_ns_sg4", .threads = 128, .buffers = 9 },
    .{ .symbol = "tf_fitq2_moe_gemv_fq3p5_4r_sg1", .threads = 32, .buffers = 9 },
    .{ .symbol = "tf_fitq2_moe_gemv_fq3p5_grp_b2", .threads = 128, .buffers = 9 },
    .{ .symbol = "tf_fitq2_moe_gemv_fq3p5_grp_b4", .threads = 128, .buffers = 9 },
    .{ .symbol = "tf_fitq2_moe_gemv_fq5_ns_sg2", .threads = 64, .buffers = 9 },
    .{ .symbol = "tf_fitq2_moe_gemv_fq6_ns_sg2", .threads = 64, .buffers = 9 },
    .{ .symbol = "tf_fitq2_moe_gemv_plain8", .threads = 128, .buffers = 9 },
    .{ .symbol = "tf_fitq2_moe_mid_clamped_relu2", .threads = 128, .buffers = 8 },
    .{ .symbol = "tf_fitq2_moe_mid_swiglu", .threads = 128, .buffers = 8 },
    .{ .symbol = "tf_fitq2_moe_reduce_sk_rot128", .threads = 128, .buffers = 7 },
    .{ .symbol = "tf_fitq2_moe_weighted_combine", .threads = 128, .buffers = 4 },
};

pub const EncodeError = error{ AliasedBuffer, BadCode, BadShape, InvalidSplitK, MisalignedBuffer, Overflow, ShortBuffer, NonFp32Intermediate };

pub fn entryBySymbol(sym: []const u8) EncodeError!Entry {
    for (entries) |e| if (std.mem.eql(u8, e.symbol, sym)) return e;
    return error.BadCode;
}

/// Unified monotonic split-K law matching cold-L2 measurements for grouped MoE shapes.
pub fn chooseSplitK(n: u32, k: u32, top_k: u32, code: u32) u32 {
    const k_tiles = @max(1, k / tile_dim);
    const raw: u32 = if (code == plain8_code_id)
        4
    else if (code == fq3p5_code_id)
        (if (n <= 1536 and k <= 3072) 24 else if (n <= 3072 and k <= 1536) 12 else if (top_k >= 4) 8 else 12)
    else if (top_k >= 4) 4 else if (k <= 1536) 8 else if (n <= 1536) 24 else 12;
    return @min(k_tiles, raw);
}

pub fn validateMoeArgs(args: GroupedMoeArgs) EncodeError!void {
    if (args.split_k == 0) return error.InvalidSplitK;
    if (args.n == 0 or args.k == 0 or args.rows == 0 or args.top_k == 0 or args.num_experts == 0) return error.BadShape;
    if ((args.n % tile_dim) != 0 or (args.k % tile_dim) != 0) return error.BadShape;
    if (args.code != fq3p5_code_id and args.code != fq5_code_id and args.code != fq6_code_id and args.code != plain8_code_id) return error.BadCode;
}

pub fn gemvKernelForSg(args: GroupedMoeArgs, sg: u32) EncodeError!Entry {
    try validateMoeArgs(args);
    return switch (args.code) {
        fq3p5_code_id => switch (sg) {
            1 => entries[0],
            2 => entries[1],
            4 => entries[2],
            else => error.BadShape,
        },
        fq5_code_id => entries[6],
        fq6_code_id => entries[7],
        plain8_code_id => entries[8],
        else => error.BadCode,
    };
}

pub fn gemvKernel(args: GroupedMoeArgs) EncodeError!Entry {
    try validateMoeArgs(args);
    if (args.code == fq3p5_code_id) {
        if (args.n <= 1536 and args.k >= 4096) return entries[3];
        if (args.n <= 3072 and args.k <= 3072) return entries[1];
        return entries[0];
    }
    return gemvKernelForSg(args, 2);
}

pub fn groupedKernel(bm: u32, args: GroupedMoeArgs) EncodeError!Entry {
    try validateMoeArgs(args);
    if (args.code != fq3p5_code_id) return error.BadCode;
    return switch (bm) {
        2 => entries[4],
        4 => entries[5],
        else => error.BadShape,
    };
}

fn cdiv(num: u32, den: u32) u32 {
    return @intCast((@as(u64, num) + @as(u64, den) - 1) / @as(u64, den));
}

fn directTilesPerTg(sym: []const u8, code: u32) EncodeError!u32 {
    if (code == fq3p5_code_id) {
        if (std.mem.eql(u8, sym, entries[0].symbol)) return 2;
        if (std.mem.eql(u8, sym, entries[1].symbol)) return 4;
        if (std.mem.eql(u8, sym, entries[2].symbol) or std.mem.eql(u8, sym, entries[3].symbol)) return 8;
    } else if (code == fq5_code_id and std.mem.eql(u8, sym, entries[6].symbol)) return 4 else if (code == fq6_code_id and std.mem.eql(u8, sym, entries[7].symbol)) return 4 else if (code == plain8_code_id and std.mem.eql(u8, sym, entries[8].symbol)) return 4;
    return error.BadCode;
}

pub fn gemvGrid(args: GroupedMoeArgs, sym: []const u8) EncodeError![3]u32 {
    try validateMoeArgs(args);
    const slots = std.math.mul(u32, args.rows, args.top_k) catch return error.Overflow;
    const per_tg = try directTilesPerTg(sym, args.code);
    const gx = if (args.code == plain8_code_id) cdiv(args.n, per_tg) else cdiv(args.n / tile_dim, per_tg);
    return .{ gx, slots, args.split_k };
}

fn mulLen(a: usize, b: usize) EncodeError!usize {
    return std.math.mul(usize, a, b) catch error.Overflow;
}

fn refLen(ref: anytype, fallback: usize) usize {
    return if (@hasField(@TypeOf(ref), "len")) @intCast(ref.len) else fallback;
}

fn checkAlign(off: usize, align_bytes: usize) EncodeError!void {
    if ((off & (align_bytes - 1)) != 0) return error.MisalignedBuffer;
}

fn viewLen(buf: anytype) EncodeError!u64 {
    const T = @TypeOf(buf);
    if (@hasDecl(T, "length")) return std.math.cast(u64, buf.length()) orelse error.Overflow;
    if (@hasField(T, "len")) return std.math.cast(u64, buf.len) orelse error.Overflow;
    return error.ShortBuffer;
}

fn checkSpan(ref: anytype, required_bytes: usize) EncodeError!u64 {
    const limit = try viewLen(ref.buf);
    const off = std.math.cast(u64, ref.off) orelse return error.Overflow;
    if (off > limit) return error.ShortBuffer;
    var avail = limit - off;
    if (@hasField(@TypeOf(ref), "len")) {
        const vlen = std.math.cast(u64, ref.len) orelse return error.Overflow;
        if (vlen > avail) return error.ShortBuffer;
        avail = vlen;
    }
    const need: u64 = @intCast(required_bytes);
    if (need > avail) return error.ShortBuffer;
    return avail;
}

fn checkGemvAliases(
    out: anytype,
    out_len: usize,
    other: anytype,
    other_len: usize,
    w0: anytype,
    w1: anytype,
    s: anytype,
    descs: anytype,
    idx: anytype,
    x: anytype,
    idx_len: usize,
    x_rows: usize,
    args: GroupedMoeArgs,
) EncodeError!GroupedMoeArgs {
    _ = other_len;
    const w_one = std.math.cast(usize, payloadBytes(args.n, args.k, args.code) catch return error.BadCode) orelse return error.Overflow;
    const w_one_u64: u64 = @intCast(w_one);
    const d_all = try mulLen(args.num_experts, @sizeOf(ExpertDesc));
    const x_len = try mulLen(try mulLen(x_rows, args.k), 4);
    const s_one = try mulLen(args.n, 4);
    var a = args;
    const w0_avail = try checkSpan(w0, 0);
    const w1_avail = try checkSpan(w1, 0);
    if (@max(w0_avail, w1_avail) < w_one_u64) return error.ShortBuffer;
    a.w0_bytes = w0_avail;
    a.w1_bytes = w1_avail;
    a.s_bytes = try checkSpan(s, s_one);
    _ = try checkSpan(descs, d_all);
    _ = try checkSpan(idx, idx_len);
    a.x_bytes = try checkSpan(x, x_len);
    const out_avail = try checkSpan(out, out_len);
    _ = try checkSpan(other, 0);
    a.y_bytes = if (args.split_k == 1) out_avail else 0;
    a.p_bytes = if (args.split_k == 1) 0 else out_avail;
    const w0_alias: usize = std.math.cast(usize, a.w0_bytes) orelse std.math.maxInt(usize);
    const w1_alias: usize = std.math.cast(usize, a.w1_bytes) orelse std.math.maxInt(usize);
    const s_alias: usize = std.math.cast(usize, a.s_bytes) orelse std.math.maxInt(usize);
    try validateNoAlias(out.buf, out.off, out_len, w0.buf, w0.off, w0_alias);
    try validateNoAlias(out.buf, out.off, out_len, w1.buf, w1.off, w1_alias);
    try validateNoAlias(out.buf, out.off, out_len, s.buf, s.off, s_alias);
    try validateNoAlias(out.buf, out.off, out_len, descs.buf, descs.off, refLen(descs, d_all));
    try validateNoAlias(out.buf, out.off, out_len, idx.buf, idx.off, refLen(idx, idx_len));
    try validateNoAlias(out.buf, out.off, out_len, x.buf, x.off, refLen(x, x_len));
    return a;
}

pub fn encodeGemv(
    enc: anytype,
    pipe: anytype,
    sym: []const u8,
    w0: anytype,
    w1: anytype,
    s: anytype,
    descs: anytype,
    route_ids: anytype,
    x: anytype,
    y: anytype,
    p: anytype,
    args: GroupedMoeArgs,
) EncodeError!void {
    const entry = try entryBySymbol(sym);
    const grid = try gemvGrid(args, sym);
    const elem_b: usize = if (args.out_f32 != 0) 4 else 2;
    const slots = try mulLen(args.rows, args.top_k);
    const y_len = try mulLen(try mulLen(slots, args.n), elem_b);
    const p_len = try mulLen(try mulLen(try mulLen(slots, args.split_k), args.n), 4);
    const x_rows: usize = if (args.per_slot_x != 0) slots else args.rows;
    const a = if (args.split_k == 1)
        try checkGemvAliases(y, y_len, p, p_len, w0, w1, s, descs, route_ids, x, try mulLen(slots, 4), x_rows, args)
    else
        try checkGemvAliases(p, p_len, y, y_len, w0, w1, s, descs, route_ids, x, try mulLen(slots, 4), x_rows, args);
    try checkAlign(s.off, 4);
    try checkAlign(descs.off, 8);
    try checkAlign(route_ids.off, 4);
    try checkAlign(x.off, 4);
    if (args.split_k == 1) try checkAlign(y.off, elem_b) else try checkAlign(p.off, 4);
    enc.setPipeline(pipe);
    enc.setBuffer(w0.buf, w0.off, 0);
    enc.setBuffer(w1.buf, w1.off, 1);
    enc.setBuffer(s.buf, s.off, 2);
    enc.setBuffer(descs.buf, descs.off, 3);
    enc.setBuffer(route_ids.buf, route_ids.off, 4);
    enc.setBuffer(x.buf, x.off, 5);
    enc.setBuffer(y.buf, y.off, 6);
    enc.setBuffer(p.buf, p.off, 7);
    enc.setValue(a, 8);
    enc.dispatchGroups(.{ .width = grid[0], .height = grid[1], .depth = grid[2] }, .{ .width = entry.threads, .height = 1, .depth = 1 });
}

// Grouped jobs must use unique out_slots[m] (single writer); per_slot_x indexes X by out_slots[m].
pub fn encodeGroupedGemv(
    enc: anytype,
    pipe: anytype,
    bm: u32,
    w0: anytype,
    w1: anytype,
    s: anytype,
    descs: anytype,
    jobs: anytype,
    num_jobs: u32,
    x: anytype,
    y: anytype,
    p: anytype,
    args: GroupedMoeArgs,
) EncodeError!void {
    const entry = try groupedKernel(bm, args);
    if (num_jobs == 0) return error.BadShape;
    const elem_b: usize = if (args.out_f32 != 0) 4 else 2;
    const slots = try mulLen(args.rows, args.top_k);
    const y_len = try mulLen(try mulLen(slots, args.n), elem_b);
    const p_len = try mulLen(try mulLen(try mulLen(slots, args.split_k), args.n), 4);
    const j_len = try mulLen(num_jobs, @sizeOf(GroupedJob));
    const x_rows: usize = if (args.per_slot_x != 0) slots else args.rows;
    var a = if (args.split_k == 1)
        try checkGemvAliases(y, y_len, p, p_len, w0, w1, s, descs, jobs, x, j_len, x_rows, args)
    else
        try checkGemvAliases(p, p_len, y, y_len, w0, w1, s, descs, jobs, x, j_len, x_rows, args);
    a.num_jobs = num_jobs;
    try checkAlign(s.off, 4);
    try checkAlign(descs.off, 8);
    try checkAlign(jobs.off, 4);
    try checkAlign(x.off, 4);
    if (args.split_k == 1) try checkAlign(y.off, elem_b) else try checkAlign(p.off, 4);
    enc.setPipeline(pipe);
    enc.setBuffer(w0.buf, w0.off, 0);
    enc.setBuffer(w1.buf, w1.off, 1);
    enc.setBuffer(s.buf, s.off, 2);
    enc.setBuffer(descs.buf, descs.off, 3);
    enc.setBuffer(jobs.buf, jobs.off, 4);
    enc.setBuffer(x.buf, x.off, 5);
    enc.setBuffer(y.buf, y.off, 6);
    enc.setBuffer(p.buf, p.off, 7);
    enc.setValue(a, 8);
    enc.dispatchGroups(.{ .width = cdiv(args.n / tile_dim, 32), .height = num_jobs, .depth = args.split_k }, .{ .width = entry.threads, .height = 1, .depth = 1 });
}

fn checkEpilogueBase(
    out: anytype,
    out_len: usize,
    p: anytype,
    y_sk1: anytype,
    signs: anytype,
    d0: anytype,
    d1: anytype,
    route_ids: anytype,
    in_n: usize,
    sign_n: usize,
    need_signs: bool,
    args: *GroupedMoeArgs,
) EncodeError!usize {
    if (args.split_k == 0) return error.InvalidSplitK;
    if (args.split_k == 1 and args.out_f32 == 0) return error.NonFp32Intermediate;
    if (args.n == 0 or args.rows == 0 or args.top_k == 0 or args.num_experts == 0 or (args.n % 128) != 0) return error.BadShape;
    const slots_u32 = std.math.mul(u32, args.rows, args.top_k) catch return error.Overflow;
    const slots: usize = slots_u32;
    const p_len = try mulLen(try mulLen(try mulLen(slots, args.split_k), in_n), 4);
    const y_len = try mulLen(try mulLen(slots, in_n), 4);
    const d_len = try mulLen(args.num_experts, @sizeOf(ExpertDesc));
    var min_sb: usize = 0;
    if (args.has_out_signs != 0) min_sb = @max(min_sb, std.math.cast(usize, signBytes(sign_n) catch return error.Overflow) orelse return error.Overflow);
    if (args.has_in_signs != 0) min_sb = @max(min_sb, std.math.cast(usize, signBytes(args.n) catch return error.Overflow) orelse return error.Overflow);
    args.out_bytes = try checkSpan(out, out_len);
    var sign_alias_len: usize = 0;
    if (need_signs) {
        const sign_avail = try checkSpan(signs, min_sb);
        args.sout_bytes = if (args.has_out_signs != 0) sign_avail else 0;
        args.sin_bytes = if (args.has_in_signs != 0) sign_avail else 0;
        sign_alias_len = std.math.cast(usize, sign_avail) orelse std.math.maxInt(usize);
    } else {
        _ = try checkSpan(signs, 0);
        args.sout_bytes = 0;
        args.sin_bytes = 0;
    }
    if (args.split_k == 1) {
        args.y_bytes = try checkSpan(y_sk1, y_len);
        args.p_bytes = 0;
        _ = try checkSpan(p, 0);
    } else {
        args.p_bytes = try checkSpan(p, p_len);
        args.y_bytes = 0;
        _ = try checkSpan(y_sk1, 0);
    }
    _ = try checkSpan(d0, d_len);
    _ = try checkSpan(d1, d_len);
    _ = try checkSpan(route_ids, try mulLen(slots, 4));
    try checkAlign(d0.off, 8);
    try checkAlign(d1.off, 8);
    try checkAlign(route_ids.off, 4);
    if (args.split_k == 1) try checkAlign(y_sk1.off, 4) else try checkAlign(p.off, 4);
    const y_alias: usize = std.math.cast(usize, args.y_bytes) orelse std.math.maxInt(usize);
    const p_alias: usize = std.math.cast(usize, args.p_bytes) orelse std.math.maxInt(usize);
    if (args.split_k == 1)
        try validateNoAlias(out.buf, out.off, out_len, y_sk1.buf, y_sk1.off, y_alias)
    else
        try validateNoAlias(out.buf, out.off, out_len, p.buf, p.off, p_alias);
    try validateNoAlias(out.buf, out.off, out_len, signs.buf, signs.off, sign_alias_len);
    try validateNoAlias(out.buf, out.off, out_len, d0.buf, d0.off, refLen(d0, d_len));
    try validateNoAlias(out.buf, out.off, out_len, d1.buf, d1.off, refLen(d1, d_len));
    try validateNoAlias(out.buf, out.off, out_len, route_ids.buf, route_ids.off, refLen(route_ids, try mulLen(slots, 4)));
    return slots;
}

pub fn encodeMidEpilogue(
    enc: anytype,
    pipe: anytype,
    p: anytype,
    y_sk1: anytype,
    signs: anytype,
    gu_descs: anytype,
    dn_descs: anytype,
    route_ids: anytype,
    act_rot: anytype,
    args: GroupedMoeArgs,
) EncodeError!void {
    if (args.act_kind > @backingInt(ActKind.swiglu)) return error.BadCode;
    const is_swiglu = args.act_kind == @backingInt(ActKind.swiglu);
    const gu_n: usize = if (is_swiglu) (std.math.mul(u32, args.n, 2) catch return error.Overflow) else args.n;
    const out_len = try mulLen(try mulLen(args.rows, args.top_k), try mulLen(args.n, 4));
    var a = args;
    const slots = try checkEpilogueBase(act_rot, out_len, p, y_sk1, signs, gu_descs, dn_descs, route_ids, gu_n, gu_n, args.has_out_signs != 0 or args.has_in_signs != 0, &a);
    try checkAlign(act_rot.off, 4);
    enc.setPipeline(pipe);
    enc.setBuffer(p.buf, p.off, 0);
    enc.setBuffer(y_sk1.buf, y_sk1.off, 1);
    enc.setBuffer(signs.buf, signs.off, 2);
    enc.setBuffer(gu_descs.buf, gu_descs.off, 3);
    enc.setBuffer(dn_descs.buf, dn_descs.off, 4);
    enc.setBuffer(route_ids.buf, route_ids.off, 5);
    enc.setBuffer(act_rot.buf, act_rot.off, 6);
    enc.setValue(a, 7);
    enc.dispatchGroups(.{ .width = cdiv(args.n / 128, 4), .height = @intCast(slots), .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
}

pub fn encodeReduceRot128(
    enc: anytype,
    pipe: anytype,
    p: anytype,
    y_sk1: anytype,
    signs: anytype,
    descs: anytype,
    route_ids: anytype,
    y_out: anytype,
    args: GroupedMoeArgs,
) EncodeError!void {
    const elem_b: usize = if (args.out_f32 != 0) 4 else 2;
    const out_len = try mulLen(try mulLen(args.rows, args.top_k), try mulLen(args.n, elem_b));
    var a = args;
    const slots = try checkEpilogueBase(y_out, out_len, p, y_sk1, signs, descs, descs, route_ids, args.n, args.n, args.has_out_signs != 0, &a);
    try checkAlign(y_out.off, elem_b);
    enc.setPipeline(pipe);
    enc.setBuffer(p.buf, p.off, 0);
    enc.setBuffer(y_sk1.buf, y_sk1.off, 1);
    enc.setBuffer(signs.buf, signs.off, 2);
    enc.setBuffer(descs.buf, descs.off, 3);
    enc.setBuffer(route_ids.buf, route_ids.off, 4);
    enc.setBuffer(y_out.buf, y_out.off, 5);
    enc.setValue(a, 6);
    enc.dispatchGroups(.{ .width = cdiv(args.n / 128, 4), .height = @intCast(slots), .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
}

// Unique out_slots[m] per active job; rejected routes leave slots untouched; zero weights skip Y_dn reads.
pub fn encodeWeightedCombine(
    enc: anytype,
    pipe: anytype,
    y_dn: anytype,
    weights: anytype,
    out_hidden: anytype,
    args: GroupedMoeArgs,
) EncodeError!void {
    if (args.n == 0 or args.rows == 0 or args.top_k == 0) return error.BadShape;
    const slots_u32 = std.math.mul(u32, args.rows, args.top_k) catch return error.Overflow;
    const slots: usize = slots_u32;
    const total_u32 = std.math.mul(u32, args.rows, args.n) catch return error.Overflow;
    const total: usize = total_u32;
    const gx = std.math.cast(u32, (@as(u64, total_u32) + 127) / 128) orelse return error.Overflow;
    const elem_b: usize = if (args.out_f32 != 0) 4 else 2;
    const out_len = try mulLen(total, elem_b);
    const y_len = try mulLen(try mulLen(slots, args.n), 4);
    const w_len = try mulLen(slots, 4);
    var a = args;
    a.y_bytes = try checkSpan(y_dn, y_len);
    a.wt_bytes = try checkSpan(weights, w_len);
    a.out_bytes = try checkSpan(out_hidden, out_len);
    try checkAlign(y_dn.off, 4);
    try checkAlign(weights.off, 4);
    try checkAlign(out_hidden.off, elem_b);
    try validateNoAlias(out_hidden.buf, out_hidden.off, out_len, y_dn.buf, y_dn.off, y_len);
    try validateNoAlias(out_hidden.buf, out_hidden.off, out_len, weights.buf, weights.off, w_len);
    enc.setPipeline(pipe);
    enc.setBuffer(y_dn.buf, y_dn.off, 0);
    enc.setBuffer(weights.buf, weights.off, 1);
    enc.setBuffer(out_hidden.buf, out_hidden.off, 2);
    enc.setValue(a, 3);
    enc.dispatchGroups(.{ .width = gx, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
}
