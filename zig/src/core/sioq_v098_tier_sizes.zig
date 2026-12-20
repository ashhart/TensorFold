//! Exhaustive per-tier geometry and byte-size validators for SiOQ v0.9.8 tensor descriptors.

const std = @import("std");
const t = @import("sioq_v098_types.zig");

const LoaderError = t.LoaderError;
const Tier = t.Tier;
const ActMode = t.ActMode;
const ScaleMode = t.ScaleMode;
const TensorDesc = t.TensorDesc;

pub fn mulU64(a: u64, b: u64) LoaderError!u64 {
    return std.math.mul(u64, a, b) catch error.Overflow;
}

pub fn addU64(a: u64, b: u64) LoaderError!u64 {
    return std.math.add(u64, a, b) catch error.Overflow;
}

pub fn ring128GroupBytes(rate_q4: u16) u64 {
    return switch (rate_q4) {
        3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16, 20 => @as(u64, rate_q4) * 128,
        else => 0,
    };
}

pub fn hi4SuperBytes(d: TensorDesc) LoaderError!u64 {
    if (d.scale_mode == @backingInt(ScaleMode.hi4_row_u4) or d.scale_mode == @backingInt(ScaleMode.hi_row_f16)) {
        return mulU64(d.rows, 2);
    }
    if (d.cols < 128 or (d.cols & 127) != 0) return error.InvalidArg;
    return mulU64(try mulU64(d.rows, d.cols >> 7), 2);
}

fn validateNative(d: TensorDesc, elem_bytes: u64) LoaderError!void {
    if (d.rows == 0 or d.cols == 0) return error.InvalidArg;
    if (d.scale_mode != @backingInt(ScaleMode.none)) return error.Unsupported;
    const need = try mulU64(try mulU64(d.rows, d.cols), elem_bytes);
    if (d.data_bytes != need or d.scale_bytes != 0 or d.aux_bytes != 0) return error.InvalidArg;
}

fn validateMxfp4(d: TensorDesc) LoaderError!void {
    const r: u64 = d.rows;
    const c: u64 = d.cols;
    if (r == 0 or c == 0 or (c & 31) != 0) return error.InvalidArg;
    const codes = try mulU64(r, c >> 1);
    const need_sc: u64 = switch (d.scale_mode) {
        @backingInt(ScaleMode.ue8m0_raw) => try mulU64(r, c >> 5),
        @backingInt(ScaleMode.tile128_fp16) => blk: {
            if (r < 128 or c < 128 or (r & 127) != 0 or (c & 127) != 0) return error.InvalidArg;
            break :blk try mulU64(try mulU64(r >> 7, c >> 7), 2);
        },
        else => return error.Unsupported,
    };
    if (d.data_bytes != codes or d.scale_bytes != need_sc or d.aux_bytes != 0) return error.InvalidArg;
}

pub fn validateTierSizes(d: TensorDesc, known_aux_mask: u32) LoaderError!void {
    const r: u64 = d.rows;
    const c: u64 = d.cols;
    const tier = std.enums.fromInt(Tier, d.tier) orelse return error.Unsupported;
    switch (tier) {
        .native_bf16, .native_fp16 => try validateNative(d, 2),
        .native_fp32 => try validateNative(d, 4),
        .fp8_e4m3 => {
            if (r == 0 or c == 0) return error.InvalidArg;
            const codes = try mulU64(r, c);
            const need_sc: u64 = switch (d.scale_mode) {
                @backingInt(ScaleMode.none) => 0,
                @backingInt(ScaleMode.ue8m0_raw) => blk: {
                    if ((c & 31) != 0) return error.InvalidArg;
                    break :blk try mulU64(r, c >> 5);
                },
                @backingInt(ScaleMode.tile128_fp16) => blk: {
                    if ((r & 127) != 0 or (c & 127) != 0) return error.InvalidArg;
                    break :blk try mulU64(try mulU64(r >> 7, c >> 7), 2);
                },
                else => return error.Unsupported,
            };
            if (d.data_bytes != codes or d.scale_bytes != need_sc or d.aux_bytes != 0) return error.InvalidArg;
        },
        .mxfp4, .draft_mxfp4 => try validateMxfp4(d),
        .nvfp4 => {
            if (r == 0 or c == 0 or (c & 15) != 0) return error.InvalidArg;
            if (d.scale_mode != @backingInt(ScaleMode.g16_e4m3_tensor)) return error.Unsupported;
            const n_exp: u64 = if (d.num_experts > 1) d.num_experts else 1;
            const codes = try mulU64(r, c >> 1);
            const scales = try addU64(try mulU64(n_exp, 4), try mulU64(r, c >> 4));
            if (d.data_bytes != codes or d.scale_bytes != scales or d.aux_bytes != 0) return error.InvalidArg;
        },
        .trellis_i8 => {
            if (r == 0 or c == 0 or (r & 31) != 0 or (c & 127) != 0) return error.InvalidArg;
            const grp_b = ring128GroupBytes(d.rate_q4);
            if (grp_b == 0) return error.Unsupported;
            const codes = try mulU64(try mulU64(r >> 5, c >> 7), grp_b);
            const sc_ok = switch (d.scale_mode) {
                @backingInt(ScaleMode.none) => d.scale_bytes == 0,
                @backingInt(ScaleMode.tile128_fp16) => blk: {
                    if ((r & 127) != 0) return error.InvalidArg;
                    break :blk d.scale_bytes == try mulU64(try mulU64(r >> 7, c >> 7), 2);
                },
                @backingInt(ScaleMode.trellis_g128_f16), @backingInt(ScaleMode.trellis_row_u4_g128) => true,
                else => return error.Unsupported,
            };
            if (d.data_bytes != codes or !sc_ok or d.aux_bytes != 0) return error.InvalidArg;
        },
        .engram_tans_fp8 => return error.Unsupported,
        .i8_head => {
            if (r == 0 or c == 0 or (c & 31) != 0) return error.InvalidArg;
            if (d.scale_mode != @backingInt(ScaleMode.g32_fp16_i8head)) return error.Unsupported;
            const codes = try mulU64(r, c);
            const scales = try mulU64(try mulU64(r, c >> 5), 2);
            if (d.data_bytes != codes or d.scale_bytes != scales or
                (d.aux_bytes != 0 and d.aux_bytes != try mulU64(r, 4))) return error.InvalidArg;
        },
        .mixed_expert_bank => {
            if (r == 0 or c == 0 or d.num_experts == 0 or d.data_bytes == 0) return error.InvalidArg;
        },
        .slab_trellis_i8 => {
            if (r == 0 or c == 0 or (r & 127) != 0 or (c & 127) != 0) return error.InvalidArg;
        },
        .fp4_head => {
            if (r == 0 or c == 0 or (c & 31) != 0) return error.InvalidArg;
            const codes = try mulU64(r, c >> 1);
            const scales = try mulU64(try mulU64(r, c >> 5), 2);
            if (d.data_bytes != codes or d.scale_bytes != scales or
                (d.aux_bytes != 0 and d.aux_bytes != try mulU64(r, 4))) return error.InvalidArg;
        },
        .hi8 => {
            if (r == 0 or c == 0) return error.InvalidArg;
            if (c > t.INT8_K_MAX) return error.Overflow;
            const codes = try mulU64(r, c);
            const ok = switch (d.scale_mode) {
                @backingInt(ScaleMode.hi_row_f16) => blk: {
                    if ((c & 127) != 0) return error.InvalidArg;
                    break :blk d.scale_bytes == try mulU64(r, 2);
                },
                @backingInt(ScaleMode.hi_g128_f16) => blk: {
                    if ((c & 127) != 0) return error.InvalidArg;
                    break :blk d.scale_bytes == try mulU64(try mulU64(r, c >> 7), 2);
                },
                @backingInt(ScaleMode.g32_fp16_a8) => blk: {
                    if ((c & 31) != 0) return error.InvalidArg;
                    const row_f32 = try mulU64(r, 4);
                    const blk_f16 = try mulU64(try mulU64(r, c >> 5), 2);
                    break :blk d.scale_bytes == row_f32 or d.scale_bytes == blk_f16;
                },
                else => return error.Unsupported,
            };
            if (d.data_bytes != codes or !ok) return error.InvalidArg;
        },
        .fp6_e2m3, .fp6_e3m2 => {
            if (r == 0 or c == 0 or (c & 31) != 0) return error.InvalidArg;
            const codes = try mulU64(try mulU64(r, c >> 2), 3);
            const scales = try mulU64(r, c >> 5);
            if (d.data_bytes != codes or d.scale_bytes != scales) return error.InvalidArg;
        },
        .affine_q8_g64, .affine_q4_g64, .affine_q6_g64 => {
            if (r == 0 or c == 0 or (c & 63) != 0) return error.InvalidArg;
            const codes = switch (tier) {
                .affine_q8_g64 => try mulU64(r, c),
                .affine_q4_g64 => try mulU64(r, c >> 1),
                else => try mulU64(try mulU64(r, c >> 2), 3),
            };
            const ng = try mulU64(r, c >> 6);
            const ng2 = try mulU64(ng, 2);
            const ng4 = try mulU64(ng, 4);
            const split_sb = d.aux_bytes == ng2 and d.scale_bytes == ng2;
            const packed_sb = d.scale_bytes == ng4 and d.aux_bytes == 0;
            if (d.data_bytes != codes or (!packed_sb and !split_sb)) return error.InvalidArg;
        },
        .hi6 => {
            if (r == 0 or c == 0 or (c & 127) != 0 or
                (d.act_mode != @backingInt(ActMode.i8_rot) and d.act_mode != @backingInt(ActMode.i8_blk128)))
            {
                return error.InvalidArg;
            }
            if (c > t.INT8_K_MAX) return error.Overflow;
            const codes = try mulU64(try mulU64(r, c >> 2), 3);
            if (d.scale_mode == @backingInt(ScaleMode.hi6_lut64_g128)) {
                if (d.act_mode != @backingInt(ActMode.i8_blk128)) return error.InvalidArg;
                const blk_sc = try mulU64(try mulU64(r, c >> 7), 2);
                if (d.data_bytes != codes or d.scale_bytes != try addU64(64, blk_sc) or d.aux_bytes != 0) {
                    return error.InvalidArg;
                }
            } else {
                const need_sc = switch (d.scale_mode) {
                    @backingInt(ScaleMode.hi_row_f16) => try mulU64(r, 2),
                    @backingInt(ScaleMode.hi_g128_f16) => try mulU64(try mulU64(r, c >> 7), 2),
                    else => return error.InvalidArg,
                };
                if (d.data_bytes != codes or d.scale_bytes != need_sc) return error.InvalidArg;
            }
        },
        .hi4 => {
            if (r == 0 or c == 0 or (c & 127) != 0 or
                (d.act_mode != @backingInt(ActMode.i8_rot) and d.act_mode != @backingInt(ActMode.i8_blk128)))
            {
                return error.InvalidArg;
            }
            if (c > t.INT8_K_MAX) return error.Overflow;
            if (d.scale_mode != @backingInt(ScaleMode.hi4_g128_u4) and
                d.scale_mode != @backingInt(ScaleMode.hi4_row_u4) and
                d.scale_mode != @backingInt(ScaleMode.hi_row_f16)) return error.InvalidArg;
            const codes = try mulU64(r, c >> 1);
            const sub = try mulU64(r, c >> 5);
            const sup = try hi4SuperBytes(d);
            const packed_v9 = d.scale_bytes == try addU64(sup, sub) and d.aux_bytes == 0;
            const split_v8 = d.scale_bytes == sub and d.aux_bytes == sup;
            if (d.data_bytes != codes or (!packed_v9 and !split_v8)) return error.InvalidArg;
        },
        .hsq4 => {
            if (r == 0 or c == 0 or (c & 127) != 0 or
                (d.act_mode != @backingInt(ActMode.i8_rot) and d.act_mode != @backingInt(ActMode.i8_blk128)))
            {
                return error.InvalidArg;
            }
            if (c > t.INT8_K_MAX) return error.Overflow;
            if (d.scale_mode != @backingInt(ScaleMode.hsq4_row_u2_g8) and
                d.scale_mode != @backingInt(ScaleMode.hsq4_row_u4_g16)) return error.InvalidArg;
            const codes = try mulU64(r, c >> 1);
            const scales = try addU64(try mulU64(r, 2), try mulU64(r, c >> 5));
            if (d.data_bytes != codes or d.scale_bytes != scales) return error.InvalidArg;
        },
        .prq_i8, .prq_fp4 => {
            if (r == 0 or c == 0 or (c & 7) != 0) return error.InvalidArg;
            if (tier == .prq_i8 and c > t.INT8_K_MAX) return error.Overflow;
            const seeds = try mulU64(try mulU64(r, c >> 3), 2);
            if (d.data_bytes != seeds or d.scale_bytes != try mulU64(r, 2)) return error.InvalidArg;
        },
        .l0_bf16_top3 => {
            if (r == 0 or c == 0 or d.scale_mode != @backingInt(ScaleMode.l0_top3_exp) or
                d.data_bytes < try mulU64(r, c) or d.scale_bytes < 4) return error.InvalidArg;
        },
        .aux_blob => {
            if (d.data_bytes == 0) return error.InvalidArg;
            const sub = d.auxSubtype();
            const is_known = sub > 0 and sub < 32 and (known_aux_mask & (@as(u32, 1) << @intCast(sub))) != 0;
            if (!is_known and d.auxIsRequired()) return error.Unsupported;
        },
    }
}
