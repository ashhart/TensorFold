//! Packing checkpoint tensors: affine, BF16 and QK layouts, the embedding quantizer and tile workers.
const weights = @import("weights.zig");
const dispatch_apply_f = weights.dispatch_apply_f;
const dispatch_get_global_queue = weights.dispatch_get_global_queue;
const st = @import("safetensors.zig");
const pack_validate = @import("pack_validate.zig");
const std = @import("std");
const tfq3_mod = @import("tfq3.zig");
const AffineMatrix = weights.AffineMatrix;
const Bf16Matrix = weights.Bf16Matrix;
const Buffer = weights.Buffer;
const ConcatLinear = weights.ConcatLinear;
const LinearWeight = weights.LinearWeight;
const QkMatrix = weights.QkMatrix;
const RawQuant = weights.RawQuant;
const SbDType = weights.SbDType;
const align64 = weights.align64;
const f32ToBf16 = weights.f32ToBf16;
const qk_block_bytes = weights.qk_block_bytes;
const qk_codes_per_block = weights.qk_codes_per_block;
const qk_gs = weights.qk_gs;
const qk_nt = weights.qk_nt;
const quantGroup64Bf16 = weights.quantGroup64Bf16;

pub const EmbedQuantJob = struct {
    src: [*]align(1) const u16,
    dst_codes: [*]u8,
    dst_scales: [*]u16,
    dst_biases: [*]u16,
    hidden: usize,
    groups: usize,
};

pub fn embedQuantWorker(raw_ctx: ?*anyopaque, row_idx: usize) callconv(.c) void {
    const job: *const EmbedQuantJob = @ptrCast(@alignCast(raw_ctx.?));
    const src_row = job.src + row_idx * job.hidden;
    const dst_c = job.dst_codes + row_idx * (job.hidden / 2);
    const dst_s = job.dst_scales + row_idx * job.groups;
    const dst_b = job.dst_biases + row_idx * job.groups;
    for (0..job.groups) |g| {
        const sb = quantGroup64Bf16(src_row + g * qk_gs, dst_c + g * 32);
        dst_s[g] = sb.s;
        dst_b[g] = sb.b;
    }
}

pub fn quantizeEmbedBf16(ew: st.Tensor, vocab: usize, hidden: usize, dst_codes: [*]u8, dst_scales: [*]u16, dst_biases: [*]u16) void {
    var job = EmbedQuantJob{
        .src = ew.asSlice(u16).ptr,
        .dst_codes = dst_codes,
        .dst_scales = dst_scales,
        .dst_biases = dst_biases,
        .hidden = hidden,
        .groups = hidden / qk_gs,
    };
    const q = dispatch_get_global_queue(0, 0);
    dispatch_apply_f(vocab, q, &job, embedQuantWorker);
}

pub fn packInto(buf: Buffer, off: *usize, srcs: []const RawQuant, n: usize, k: usize) !QkMatrix {
    const start = off.*;
    const size = QkMatrix.byteSize(n, k);
    try packQkConcat(buf.ptr + start, srcs, n, k);
    off.* += align64(size);
    return .{ .ref = buf.view(start), .n = @intCast(n), .k = @intCast(k) };
}

pub const AffineSpec = struct {
    bits: u8,
    gs: u16,
    sb_dtype: SbDType,

    fn eql(a: AffineSpec, b: AffineSpec) bool {
        return a.bits == b.bits and a.gs == b.gs and a.sb_dtype == b.sb_dtype;
    }
};

pub const TensorSpec = union(enum) {
    qk4: void,
    affine: AffineSpec,
    bf16: void,
    tfq3: void,
    tfq5: void,
};

pub fn detectTensorSpec(rq: RawQuant, k: usize, keep_bf16: bool) !TensorSpec {
    if (rq.tfq5 != null) return .tfq5;
    if (rq.tfq3 != null) return .tfq3;
    if (try affineSpecOf(rq, k)) |as| {
        if (as.bits == 4 and as.gs == 64 and as.sb_dtype == .bf16 and k % qk_gs == 0) {
            return .qk4;
        }
        return .{ .affine = as };
    }
    const w = rq.w orelse return error.InvalidCheckpoint;
    if (rq.s != null or rq.b != null or w.rank != 2 or w.shape[0] != rq.n or w.shape[1] != k)
        return error.InvalidCheckpoint;
    const width: usize = switch (w.dtype) {
        .bf16, .f16 => 2,
        .f32 => 4,
        else => return error.InvalidCheckpoint,
    };
    const count = std.math.mul(usize, rq.n, k) catch return error.InvalidCheckpoint;
    // pack_validate checks the qk4 byte span; packBf16Concat copies whatever bytes the tensor holds.
    if (!keep_bf16 and k % qk_gs == 0) return .qk4;
    const bytes = std.math.mul(usize, count, width) catch return error.InvalidCheckpoint;
    if (w.bytes.len != bytes) return error.InvalidCheckpoint;
    return .bf16;
}

/// Null when the source has no affine metadata; present but malformed metadata refuses instead of falling back.
pub fn affineSpecOf(rq: RawQuant, k: usize) !?AffineSpec {
    if (rq.tfq5 != null or rq.tfq3 != null or rq.s == null or rq.b == null) return null;
    const w_t = rq.w orelse return error.InvalidCheckpoint;
    if (w_t.dtype != .u32) return error.InvalidCheckpoint;
    const s = rq.s.?;
    const b = rq.b.?;
    if (rq.n == 0 or s.rank == 0 or s.rank > s.shape.len or b.rank == 0 or b.rank > b.shape.len) return error.InvalidCheckpoint;
    const groups = s.shape[s.rank - 1];
    if (groups == 0 or groups > k) return error.InvalidCheckpoint;
    const gs_raw = k / groups;
    if (gs_raw > std.math.maxInt(u16)) return error.InvalidCheckpoint;
    if (k % groups != 0) return error.InvalidCheckpoint;
    const row_bytes = std.math.mul(usize, rq.n, 4) catch return error.InvalidCheckpoint;
    if (w_t.bytes.len % row_bytes != 0) return error.InvalidCheckpoint;
    const w_words = w_t.bytes.len / row_bytes;
    const row_bits = std.math.mul(usize, w_words, 32) catch return error.InvalidCheckpoint;
    if (row_bits % k != 0) return error.InvalidCheckpoint;
    const bits_raw = row_bits / k;
    if (bits_raw == 0 or bits_raw > 31) return error.InvalidCheckpoint;
    const need_sb = std.math.mul(usize, rq.n, groups) catch return error.InvalidCheckpoint;
    if ((try s.checkedElemCount()) < need_sb or (try b.checkedElemCount()) < need_sb) return error.InvalidCheckpoint;
    // packAffineConcat copies these spans whole into a region affineByteSize sized from n, k, bits and gs alone.
    if (s.dtype != b.dtype) return error.InvalidCheckpoint;
    if (s.dtype != .bf16 and s.dtype != .f16 and s.dtype != .f32) return error.InvalidCheckpoint;
    const sb_elem = SbDType.fromSt(s.dtype).elemBytes();
    const sb_bytes = std.math.mul(usize, need_sb, sb_elem) catch return error.InvalidCheckpoint;
    if (s.bytes.len != sb_bytes or b.bytes.len != sb_bytes) return error.InvalidCheckpoint;
    return .{ .bits = @intCast(bits_raw), .gs = @intCast(gs_raw), .sb_dtype = SbDType.fromSt(s.dtype) };
}

pub fn affineByteSize(n: usize, k: usize, spec: AffineSpec) usize {
    const codes_bytes = n * ((k * @as(usize, spec.bits)) / 32) * 4;
    const sb_bytes = n * (k / @as(usize, spec.gs)) * spec.sb_dtype.elemBytes();
    return align64(codes_bytes) + align64(sb_bytes) * 2;
}

pub fn copyRawAsBf16(dst_ptr: [*]u8, t: st.Tensor) !void {
    const n = try t.checkedElemCount();
    const width: usize = switch (t.dtype) {
        .bf16, .f16 => 2,
        .f32 => 4,
        else => return error.InvalidCheckpoint,
    };
    const need = std.math.mul(usize, n, width) catch return error.InvalidCheckpoint;
    if (t.bytes.len != need) return error.InvalidCheckpoint;
    if (t.dtype == .bf16) {
        @memcpy(dst_ptr[0..t.bytes.len], t.bytes);
        return;
    }
    const dst: [*]u16 = @ptrCast(@alignCast(dst_ptr));
    if (t.dtype == .f16) {
        const src = t.asSlice(u16);
        for (0..n) |i| {
            const h: f16 = @bitCast(src[i]);
            dst[i] = f32ToBf16(@floatCast(h));
        }
    } else {
        const src = t.asSlice(f32);
        for (0..n) |i| dst[i] = f32ToBf16(src[i]);
    }
}

pub fn measureLinear(srcs: []const RawQuant, total_n: usize, k: usize, keep_bf16: bool) !usize {
    var all_qk4 = (total_n % qk_nt == 0 and k % qk_gs == 0);
    var all_bf16 = true;
    var all_affine = true;
    var common_aff: ?AffineSpec = null;

    for (srcs) |rq| {
        const sp = try detectTensorSpec(rq, k, keep_bf16);
        if (sp != .qk4) all_qk4 = false;
        if (sp != .bf16) all_bf16 = false;
        if (try affineSpecOf(rq, k)) |as| {
            if (common_aff) |ca| {
                if (!ca.eql(as)) all_affine = false;
            } else {
                common_aff = as;
            }
        } else {
            all_affine = false;
        }
    }

    if (all_qk4) return align64(QkMatrix.byteSize(total_n, k));
    if (all_affine and common_aff != null) return affineByteSize(total_n, k, common_aff.?);
    if (all_bf16) return align64(total_n * k * 2);

    var total: usize = 0;
    for (srcs) |rq| {
        if (rq.tfq5 != null or rq.tfq3 != null) continue;
        if (try affineSpecOf(rq, k)) |as| {
            total += affineByteSize(rq.n, k, as);
        } else {
            total += align64(rq.n * k * 2);
        }
    }
    return total;
}

pub fn packAffineConcat(buf: Buffer, off: *usize, srcs: []const RawQuant, total_n: usize, k: usize, spec: AffineSpec) AffineMatrix {
    const codes_bytes = total_n * ((k * @as(usize, spec.bits)) / 32) * 4;
    const sb_bytes = total_n * (k / @as(usize, spec.gs)) * spec.sb_dtype.elemBytes();
    const c_start = off.*;
    var c_cur = c_start;
    for (srcs) |rq| {
        const w_t = rq.w.?;
        @memcpy(buf.ptr[c_cur..][0..w_t.bytes.len], w_t.bytes);
        c_cur += w_t.bytes.len;
    }
    off.* = c_start + align64(codes_bytes);

    const s_start = off.*;
    var s_cur = s_start;
    for (srcs) |rq| {
        const s = rq.s.?;
        @memcpy(buf.ptr[s_cur..][0..s.bytes.len], s.bytes);
        s_cur += s.bytes.len;
    }
    off.* = s_start + align64(sb_bytes);

    const b_start = off.*;
    var b_cur = b_start;
    for (srcs) |rq| {
        const b = rq.b.?;
        @memcpy(buf.ptr[b_cur..][0..b.bytes.len], b.bytes);
        b_cur += b.bytes.len;
    }
    off.* = b_start + align64(sb_bytes);

    return .{
        .codes = buf.view(c_start),
        .scales = buf.view(s_start),
        .biases = buf.view(b_start),
        .n = @intCast(total_n),
        .k = @intCast(k),
        .bits = spec.bits,
        .gs = spec.gs,
        .sb_dtype = spec.sb_dtype,
    };
}

pub fn qk4MoeDimsOk(moe_inter: usize, hidden: usize) bool {
    return moe_inter >= qk_gs and hidden >= qk_gs and
        moe_inter % qk_nt == 0 and moe_inter % qk_gs == 0 and
        hidden % qk_nt == 0 and hidden % qk_gs == 0;
}

pub fn packBf16Concat(buf: Buffer, off: *usize, srcs: []const RawQuant, total_n: usize, k: usize) !Bf16Matrix {
    const start = off.*;
    var cur = start;
    for (srcs) |rq| {
        try copyRawAsBf16(buf.ptr + cur, rq.w.?);
        cur += rq.n * k * 2;
    }
    off.* = start + align64(total_n * k * 2);
    return .{ .ref = buf.view(start), .n = @intCast(total_n), .k = @intCast(k) };
}

pub fn packLinearInto(buf_opt: ?Buffer, off: *usize, srcs: []const RawQuant, total_n: usize, k: usize, keep_bf16: bool) !LinearWeight {
    // Fast zero-copy TFQ5 / TFQ3 single or pair-fused dispatch!
    if (srcs.len == 1 and srcs[0].tfq5 != null) {
        return .{ .tfq5 = srcs[0].tfq5.? };
    }
    if (srcs.len == 1 and srcs[0].tfq3 != null) {
        return .{ .tfq3 = srcs[0].tfq3.?.tfq3 };
    }
    if (srcs.len == 2 and srcs[0].tfq3 != null and srcs[1].tfq3 != null and tfq3_mod.canFusePair(srcs[0].tfq3.?, srcs[1].tfq3.?)) {
        return .{ .tfq3 = tfq3_mod.fusePair(srcs[0].tfq3.?, srcs[1].tfq3.?) };
    }

    var all_qk4 = (total_n % qk_nt == 0 and k % qk_gs == 0);
    var all_bf16 = true;
    var all_affine = true;
    var common_aff: ?AffineSpec = null;

    for (srcs) |rq| {
        const sp = try detectTensorSpec(rq, k, keep_bf16);
        if (sp != .qk4) all_qk4 = false;
        if (sp != .bf16) all_bf16 = false;
        if (try affineSpecOf(rq, k)) |as| {
            if (common_aff) |ca| {
                if (!ca.eql(as)) all_affine = false;
            } else {
                common_aff = as;
            }
        } else {
            all_affine = false;
        }
    }

    if (all_qk4) return .{ .qk4 = try packInto(buf_opt.?, off, srcs, total_n, k) };
    if (all_affine and common_aff != null) return .{ .affine = packAffineConcat(buf_opt.?, off, srcs, total_n, k, common_aff.?) };
    if (all_bf16) return .{ .bf16 = try packBf16Concat(buf_opt.?, off, srcs, total_n, k) };

    var cat = ConcatLinear{ .count = 0, .n = @intCast(total_n), .k = @intCast(k) };
    var col_off: u32 = 0;
    var i: usize = 0;
    while (i < srcs.len) {
        // Automatic adjacent TFQ3 pair fusion (e.g. k_proj + v_proj inside qkv_proj!)
        if (i + 1 < srcs.len and srcs[i].tfq3 != null and srcs[i + 1].tfq3 != null and tfq3_mod.canFusePair(srcs[i].tfq3.?, srcs[i + 1].tfq3.?)) {
            const fused = tfq3_mod.fusePair(srcs[i].tfq3.?, srcs[i + 1].tfq3.?);
            cat.col_offs[cat.count] = col_off;
            cat.parts[cat.count] = .{ .tfq3 = fused };
            cat.count += 1;
            col_off += fused.n;
            i += 2;
            continue;
        }
        const rq = srcs[i];
        cat.col_offs[cat.count] = col_off;
        if (rq.tfq5) |f5| {
            cat.parts[cat.count] = .{ .tfq5 = f5 };
        } else if (rq.tfq3) |ft| {
            cat.parts[cat.count] = .{ .tfq3 = ft.tfq3 };
        } else if (try affineSpecOf(rq, k)) |as| {
            cat.parts[cat.count] = .{ .affine = packAffineConcat(buf_opt.?, off, &.{rq}, rq.n, k, as) };
        } else {
            cat.parts[cat.count] = .{ .bf16 = try packBf16Concat(buf_opt.?, off, &.{rq}, rq.n, k) };
        }
        cat.count += 1;
        col_off += @intCast(rq.n);
        i += 1;
    }
    return .{ .concat = cat };
}

pub const PackJob = struct {
    dst: [*]u8,
    srcs: []const RawQuant,
    groups: usize,
    row_code_bytes: usize,
};

pub fn packTileWorker(raw_ctx: ?*anyopaque, tile_idx: usize) callconv(.c) void {
    const job: *const PackJob = @ptrCast(@alignCast(raw_ctx.?));
    const g_count = job.groups;
    const k_cols = g_count * qk_gs;
    const tile_dst = job.dst + tile_idx * g_count * qk_block_bytes;
    const base_row = tile_idx * qk_nt;

    for (0..qk_nt) |c| {
        const global_row = base_row + c;
        // Locate which source matrix owns global_row
        var local_row = global_row;
        var src_idx: usize = 0;
        while (src_idx < job.srcs.len and local_row >= job.srcs[src_idx].n) : (src_idx += 1) {
            local_row -= job.srcs[src_idx].n;
        }
        const src = job.srcs[src_idx];
        if (src.s != null and src.b != null) {
            const w_row = src.w.?.bytes.ptr + local_row * job.row_code_bytes;
            const s_row = src.s.?.asSlice(u16).ptr + local_row * g_count;
            const b_row = src.b.?.asSlice(u16).ptr + local_row * g_count;

            for (0..g_count) |g| {
                const blk = tile_dst + g * qk_block_bytes;
                @memcpy(blk[c * 32 ..][0..32], w_row[g * 32 ..][0..32]);
                const sb: u32 = @as(u32, s_row[g]) | (@as(u32, b_row[g]) << 16);
                std.mem.writeInt(u32, blk[qk_codes_per_block + c * 4 ..][0..4], sb, .little);
            }
        } else {
            // Raw BF16 weight -> on-the-fly 4-bit affine group-64 quantization directly into qk tile!
            const bf_row = src.w.?.asSlice(u16).ptr + local_row * k_cols;
            for (0..g_count) |g| {
                const blk = tile_dst + g * qk_block_bytes;
                const sb_pair = quantGroup64Bf16(bf_row + g * qk_gs, blk + c * 32);
                const sb: u32 = @as(u32, sb_pair.s) | (@as(u32, sb_pair.b) << 16);
                std.mem.writeInt(u32, blk[qk_codes_per_block + c * 4 ..][0..4], sb, .little);
            }
        }
    }
}

/// Pack vertically concatenated MLX 4-bit matrices into qk tile layout in parallel via GCD.
pub fn packQkConcat(dst: [*]u8, srcs: []const RawQuant, total_n: usize, k: usize) !void {
    const tiles = total_n / qk_nt;
    const groups = k / qk_gs;
    var vsrcs: [8]pack_validate.Src = undefined;
    if (srcs.len > vsrcs.len) return error.InvalidCheckpoint;
    for (srcs, 0..) |r, i| vsrcs[i] = .{ .w = r.w, .s = r.s, .b = r.b, .n = r.n };
    try pack_validate.validate(vsrcs[0..srcs.len], tiles * qk_nt, groups, k);
    var job = PackJob{
        .dst = dst,
        .srcs = srcs,
        .groups = groups,
        .row_code_bytes = k / 2,
    };
    const q = dispatch_get_global_queue(0, 0);
    dispatch_apply_f(tiles, q, &job, packTileWorker);
    // Zero trailing slack block
    @memset(dst[tiles * groups * qk_block_bytes ..][0..qk_block_bytes], 0);
}

fn testTensor(bytes: []const u8, dtype: st.DType, rows: usize, cols: usize) st.Tensor {
    return .{ .bytes = bytes, .dtype = dtype, .shape = .{ rows, cols, 0, 0, 0, 0 }, .rank = 2 };
}

fn expectAffineRefused(rq: RawQuant, k: usize) !void {
    try std.testing.expectError(error.InvalidCheckpoint, affineSpecOf(rq, k));
    try std.testing.expectError(error.InvalidCheckpoint, measureLinear(&.{rq}, rq.n, k, false));
}

test "affineSpecOf packs a valid source exactly into the region measureLinear sized" {
    var region: [512]u8 = @splat(0xaa);
    var codes: [2 * 16 * 4]u8 = @splat(1);
    var sb: [2 * 2 * 4]u8 = @splat(2);
    const s = testTensor(&sb, .f32, 2, 2);
    const rq: RawQuant = .{ .w = testTensor(&codes, .u32, 2, 16), .s = s, .b = s, .n = 2 };
    const spec = (try affineSpecOf(rq, 64)).?;
    try std.testing.expectEqual(AffineSpec{ .bits = 8, .gs = 32, .sb_dtype = .f32 }, spec);
    const measured = try measureLinear(&.{rq}, 2, 64, false);
    try std.testing.expectEqual(@as(usize, 256), measured);
    const buf: Buffer = .{ .id = undefined, .gpu_addr = 0, .ptr = &region, .len = region.len };
    var off: usize = 0;
    _ = packAffineConcat(buf, &off, &.{rq}, 2, 64, spec);
    try std.testing.expectEqual(measured, off);
    for (region[measured..]) |byte| try std.testing.expectEqual(@as(u8, 0xaa), byte);
}

test "affineSpecOf refuses spans packAffineConcat would copy past the measured region or misread" {
    var codes: [2 * 8 * 4 + 4]u8 = @splat(0);
    var sb: [64 * 4]u8 = @splat(0);
    const s1 = testTensor(sb[0..4], .bf16, 2, 1);
    // n = 2, k = 64, 4-bit g64: scales and biases declared [64, 1] hold 64 groups where the region has room for 2.
    const tall = testTensor(sb[0..128], .bf16, 64, 1);
    try expectAffineRefused(.{ .w = testTensor(codes[0..64], .u32, 2, 8), .s = tall, .b = tall, .n = 2 }, 64);
    // Codes one word past two whole rows.
    try expectAffineRefused(.{ .w = testTensor(&codes, .u32, 2, 8), .s = s1, .b = s1, .n = 2 }, 64);
    // 255 words for k = 4096 is 1.99 bits a code: 1020 bytes copied into a 768-byte 1-bit layout.
    var wide: [255 * 4]u8 = @splat(0);
    const s64 = testTensor(sb[0..128], .bf16, 1, 64);
    try expectAffineRefused(.{ .w = testTensor(&wide, .u32, 1, 255), .s = s64, .b = s64, .n = 1 }, 4096);
    // bf16 scales with f32 biases: the packed layout has one scale dtype, so the f32 biases would be read as bf16.
    const b1 = testTensor(sb[0..8], .f32, 2, 1);
    try expectAffineRefused(.{ .w = testTensor(codes[0..64], .u32, 2, 8), .s = s1, .b = b1, .n = 2 }, 64);
    try expectAffineRefused(.{ .w = testTensor(codes[0..64], .u32, 2, 8), .s = b1, .b = s1, .n = 2 }, 64);
}

test "affineSpecOf refuses scale dtypes and group counts the packed layout cannot describe" {
    var codes: [2 * 8 * 4]u8 = @splat(0);
    var sb: [2 * 48 * 2]u8 = @splat(0);
    const w = testTensor(&codes, .u32, 2, 8);
    const s_other = testTensor(sb[0..4], .other, 2, 1);
    try expectAffineRefused(.{ .w = w, .s = s_other, .b = s_other, .n = 2 }, 64);
    // 48 groups over k = 64 is no whole group size: affineByteSize would read 64 groups a row.
    const s48 = testTensor(&sb, .bf16, 2, 48);
    try expectAffineRefused(.{ .w = w, .s = s48, .b = s48, .n = 2 }, 64);
}

test "raw packing refuses model and payload geometry mismatches before sizing a copy" {
    const t = std.testing;
    const bytes: [128]u8 = @splat(0);
    const bad = [_]st.Tensor{
        testTensor(&bytes, .bf16, 1, 64),
        testTensor(bytes[0..4], .bf16, 2, 1),
        testTensor(bytes[0..2], .bf16, 1, 2),
        testTensor(bytes[0..4], .u32, 1, 2),
    };
    for (bad) |w| {
        const rq = RawQuant{ .w = w, .n = 1 };
        try t.expectError(error.InvalidCheckpoint, measureLinear(&.{rq}, 1, 2, true));
    }
    const half = testTensor(bytes[0..4], .bf16, 1, 2);
    try t.expectError(error.InvalidCheckpoint, detectTensorSpec(.{ .w = half, .s = half, .n = 1 }, 2, true));
    try t.expectError(error.InvalidCheckpoint, detectTensorSpec(.{ .n = 1 }, 2, true));
    for ([_]st.DType{ .bf16, .f16, .f32 }) |dtype| {
        const len: usize = if (dtype == .f32) 8 else 4;
        const rq = RawQuant{ .w = testTensor(bytes[0..len], dtype, 1, 2), .n = 1 };
        try t.expect((try detectTensorSpec(rq, 2, true)) == .bf16);
        try t.expectEqual(@as(usize, 64), try measureLinear(&.{rq}, 1, 2, true));
    }
    const wide = RawQuant{ .w = testTensor(&bytes, .bf16, 1, 64), .n = 1 };
    try t.expect((try detectTensorSpec(wide, 64, false)) == .qk4);
    try t.expect((try detectTensorSpec(wide, 64, true)) == .bf16);
}

test "affineSpecOf and copyRawAsBf16 refuse non-u32 codes and mismatched tensor spans" {
    const t = std.testing;
    var codes: [2 * 8 * 4]u8 = @splat(0);
    var sb: [2 * 1 * 2]u8 = @splat(0);
    const s1 = testTensor(&sb, .bf16, 2, 1);

    // Affine packed codes must use u32 storage; non-u32 weights paired with scales/biases must refuse.
    for ([_]st.DType{ .bf16, .f16, .f32, .other }) |bad_dt| {
        try expectAffineRefused(.{ .w = testTensor(&codes, bad_dt, 2, 8), .s = s1, .b = s1, .n = 2 }, 64);
    }

    // copyRawAsBf16 must refuse misaligned, truncated, oversized, and rank-overflowing tensors without panicking.
    var dst: [16]u8 = @splat(0xaa);
    const odd3 = [_]u8{ 0, 0, 0 };
    try t.expectError(error.InvalidCheckpoint, copyRawAsBf16(&dst, .{ .bytes = &odd3, .dtype = .bf16, .shape = .{ 1, 1, 0, 0, 0, 0 }, .rank = 2 }));
    try t.expectError(error.InvalidCheckpoint, copyRawAsBf16(&dst, .{ .bytes = &odd3, .dtype = .f16, .shape = .{ 1, 1, 0, 0, 0, 0 }, .rank = 2 }));
    try t.expectError(error.InvalidCheckpoint, copyRawAsBf16(&dst, .{ .bytes = &odd3, .dtype = .f32, .shape = .{ 1, 1, 0, 0, 0, 0 }, .rank = 2 }));
    const short_f16 = [_]u8{ 0x00, 0x3c };
    try t.expectError(error.InvalidCheckpoint, copyRawAsBf16(&dst, testTensor(&short_f16, .f16, 2, 2)));
    const bad_rank = st.Tensor{ .bytes = &short_f16, .dtype = .f16, .shape = .{ 1, 0, 0, 0, 0, 0 }, .rank = 7 };
    try t.expectError(error.InvalidCheckpoint, copyRawAsBf16(&dst, bad_rank));

    // Valid f16 and f32 tensors convert bit-identically into dst.
    var f16_in: [2]u8 = undefined;
    std.mem.writeInt(u16, &f16_in, @bitCast(@as(f16, -2.0)), .little);
    var out_u16: [2]u16 align(4) = @splat(0);
    try copyRawAsBf16(std.mem.sliceAsBytes(&out_u16).ptr, testTensor(&f16_in, .f16, 1, 1));
    try t.expectEqual(@as(u16, 0xc000), out_u16[0]);

    var f32_in: [4]u8 = undefined;
    std.mem.writeInt(u32, &f32_in, @bitCast(@as(f32, 1.5)), .little);
    try copyRawAsBf16(std.mem.sliceAsBytes(&out_u16).ptr, testTensor(&f32_in, .f32, 1, 1));
    try t.expectEqual(@as(u16, 0x3fc0), out_u16[0]);
}
