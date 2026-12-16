//! Opt-in e4m3 attention KV cache foundation for Flash Next qwen4_moe: planner, oracle and memory budget.
const std = @import("std");
const flashnext_geom = @import("cuda_shape.zig");
const kv_switch = @import("sys").flashnext_kv_fp8;

pub const env_flag: [:0]const u8 = kv_switch.env_name;
pub const e4m3_max_finite: f32 = 448.0;
pub const min_normal_f32: f32 = 0x1p-126;
pub const e4m3_pos_nan: u8 = 0x7f;
pub const e4m3_neg_nan: u8 = 0xff;

pub const Format = enum(u8) { bf16, fp8 };

pub const Error = error{
    NonFiniteKvInput,
    NonFiniteKvScale,
    E4m3NanCode,
    LengthMismatch,
    BadPageTokens,
    BadCapacity,
    BadLayer,
    BadRow,
    LayoutOverflow,
    UnsupportedShape,
};

pub fn shapeEligible(s: flashnext_geom.Shape) bool {
    return flashnext_geom.isQwen4Moe(s);
}

/// Resolves requested KV format from CLI `--kv-cache fp8` and strict `TF_FLASHNEXT_KV_FP8`; defaults to bf16.
pub fn resolveFormat(cli_kv8: bool, env_raw: ?[]const u8) !Format {
    const env_on = try kv_switch.parse(env_raw);
    return if (cli_kv8 or env_on) .fp8 else .bf16;
}

/// IEEE-754 round-to-nearest-even FP32 to BF16 bit conversion, refusing non-finite values.
pub fn f32ToBf16(x: f32) Error!u16 {
    if (!std.math.isFinite(x)) return error.NonFiniteKvInput;
    const bits: u32 = @bitCast(x);
    const lsb: u32 = (bits >> 16) & 1;
    const rounded: u32 = bits +% 0x7fff +% lsb;
    const out: u16 = @truncate(rounded >> 16);
    if ((out & 0x7f80) == 0x7f80) return error.NonFiniteKvInput;
    return out;
}

/// Exact BF16 bit pattern to FP32 widening, refusing NaN and infinity.
pub fn bf16ToF32(bits: u16) Error!f32 {
    if ((bits & 0x7f80) == 0x7f80) return error.NonFiniteKvInput;
    return @bitCast(@as(u32, bits) << 16);
}

/// Exact OCP E4M3FN saturating RNE encoder matching CUDA `__nv_cvt_float_to_fp8(..., __NV_SATFINITE)`.
pub fn f32ToE4m3SatRne(x: f32) Error!u8 {
    if (!std.math.isFinite(x)) return error.NonFiniteKvInput;
    const bits: u32 = @bitCast(x);
    const sign: u8 = @intCast((bits >> 24) & 0x80);
    const abs_bits: u32 = bits & 0x7fff_ffff;
    const abs_f: f32 = @bitCast(abs_bits);
    if (abs_bits == 0) return sign;
    if (abs_f >= e4m3_max_finite) return sign | 0x7e;
    if (abs_f < 0x1p-6) {
        const scaled: f64 = @as(f64, abs_f) * 512.0;
        const floor_i: u32 = @intFromFloat(@floor(scaled));
        const frac: f64 = scaled - @as(f64, @floatFromInt(floor_i));
        const up: u32 = if (frac > 0.5 or (frac == 0.5 and (floor_i & 1) == 1)) 1 else 0;
        const mag: u8 = @intCast(floor_i + up);
        return sign | mag;
    }
    const f_exp: i32 = @as(i32, @intCast((abs_bits >> 23) & 0xff)) - 127;
    const mant23: u32 = abs_bits & 0x007f_ffff;
    const top3: u32 = mant23 >> 20;
    const round_bit: u32 = (mant23 >> 19) & 1;
    const sticky: u32 = @intFromBool((mant23 & 0x0007_ffff) != 0);
    const inc: u32 = if (round_bit == 1 and (sticky == 1 or (top3 & 1) == 1)) 1 else 0;
    var e4_exp: i32 = f_exp + 7;
    var e4_mant: u32 = top3 + inc;
    if (e4_mant == 8) {
        e4_mant = 0;
        e4_exp += 1;
    }
    if (e4_exp > 15 or (e4_exp == 15 and e4_mant >= 7)) return sign | 0x7e;
    return sign | @as(u8, @intCast((@as(u32, @intCast(e4_exp)) << 3) | e4_mant));
}

/// Exact OCP E4M3FN decoder to FP32, strictly refusing NaN encodings 0x7f and 0xff.
pub fn e4m3ToF32(code: u8) Error!f32 {
    if (code == e4m3_pos_nan or code == e4m3_neg_nan) return error.E4m3NanCode;
    const sign_bit: u32 = @as(u32, code & 0x80) << 24;
    const exp: u32 = (code >> 3) & 0x0f;
    const mant: u32 = code & 0x07;
    if (exp == 0) {
        if (mant == 0) return @bitCast(sign_bit);
        const val: f32 = @as(f32, @floatFromInt(mant)) * 0x1p-9;
        return if (sign_bit != 0) -val else val;
    }
    const f_bits: u32 = sign_bit | ((exp + 120) << 23) | (mant << 20);
    return @bitCast(f_bits);
}

pub const RowQuant = struct {
    scale: f32,
    amax: f32,
};

fn computeFiniteScale(amax: f32) Error!struct { scale: f32, inv: f32 } {
    if (!std.math.isFinite(amax) or amax < 0.0) return error.NonFiniteKvInput;
    if (amax == 0.0) return .{ .scale = 1.0, .inv = 1.0 };
    var scale: f32 = amax / e4m3_max_finite;
    var inv: f32 = e4m3_max_finite / amax;
    if (scale < min_normal_f32) {
        scale = min_normal_f32;
        inv = 1.0 / scale;
    }
    if (!std.math.isFinite(scale) or scale <= 0.0 or !std.math.isFinite(inv)) return error.NonFiniteKvScale;
    return .{ .scale = scale, .inv = inv };
}

/// Per-head-row symmetric FP32 -> E4M3FN quantization matching `tf_kv_fp8::quant_row<WIDTH, true>`.
pub fn quantizeRowF32(src: []const f32, dst_codes: []u8) Error!RowQuant {
    if (src.len == 0 or src.len != dst_codes.len) return error.LengthMismatch;
    var amax: f32 = 0.0;
    for (src) |v| {
        if (!std.math.isFinite(v)) return error.NonFiniteKvInput;
        const a = @abs(v);
        if (a > amax) amax = a;
    }
    const s = try computeFiniteScale(amax);
    for (src, dst_codes) |v, *q| q.* = try f32ToE4m3SatRne(v * s.inv);
    return .{ .scale = s.scale, .amax = amax };
}

/// Per-head-row symmetric BF16 -> E4M3FN quantization using exact BF16 widening.
pub fn quantizeRowBf16(src_bf16: []const u16, dst_codes: []u8) Error!RowQuant {
    if (src_bf16.len == 0 or src_bf16.len != dst_codes.len) return error.LengthMismatch;
    var amax: f32 = 0.0;
    for (src_bf16) |bits| {
        const v = try bf16ToF32(bits);
        const a = @abs(v);
        if (a > amax) amax = a;
    }
    const s = try computeFiniteScale(amax);
    for (src_bf16, dst_codes) |bits, *q| {
        const v = try bf16ToF32(bits);
        q.* = try f32ToE4m3SatRne(v * s.inv);
    }
    return .{ .scale = s.scale, .amax = amax };
}

/// Dequantizes one E4M3FN head row with its positive finite FP32 scale to FP32.
pub fn dequantizeRowToF32(codes: []const u8, scale: f32, dst: []f32) Error!void {
    if (codes.len == 0 or codes.len != dst.len) return error.LengthMismatch;
    if (!std.math.isFinite(scale) or scale <= 0.0) return error.NonFiniteKvScale;
    for (codes, dst) |c, *out| {
        const v = (try e4m3ToF32(c)) * scale;
        if (!std.math.isFinite(v)) return error.NonFiniteKvScale;
        out.* = v;
    }
}

/// Dequantizes one E4M3FN head row with its positive finite FP32 scale to BF16.
pub fn dequantizeRowToBf16(codes: []const u8, scale: f32, dst_bf16: []u16) Error!void {
    if (codes.len == 0 or codes.len != dst_bf16.len) return error.LengthMismatch;
    if (!std.math.isFinite(scale) or scale <= 0.0) return error.NonFiniteKvScale;
    for (codes, dst_bf16) |c, *out| {
        const v = (try e4m3ToF32(c)) * scale;
        if (!std.math.isFinite(v)) return error.NonFiniteKvScale;
        out.* = try f32ToBf16(v);
    }
}

/// Decode-kernel factored attention dot product: `scale * sum_d(q[d] * e4m3(k[d]))`.
pub fn scoreDotFactored(q: []const f32, k_codes: []const u8, k_scale: f32) Error!f32 {
    if (q.len == 0 or q.len != k_codes.len) return error.LengthMismatch;
    if (!std.math.isFinite(k_scale) or k_scale <= 0.0) return error.NonFiniteKvScale;
    var acc: f32 = 0.0;
    for (q, k_codes) |qv, kc| {
        if (!std.math.isFinite(qv)) return error.NonFiniteKvInput;
        acc += qv * try e4m3ToF32(kc);
    }
    const out = acc * k_scale;
    if (!std.math.isFinite(out)) return error.NonFiniteKvScale;
    return out;
}

/// Reference FP64 dot product against dequantized E4M3FN keys for precision error checks.
pub fn scoreDotF64(q: []const f32, k_codes: []const u8, k_scale: f32) Error!f64 {
    if (q.len == 0 or q.len != k_codes.len) return error.LengthMismatch;
    if (!std.math.isFinite(k_scale) or k_scale <= 0.0) return error.NonFiniteKvScale;
    var acc: f64 = 0.0;
    for (q, k_codes) |qv, kc| {
        if (!std.math.isFinite(qv)) return error.NonFiniteKvInput;
        acc += @as(f64, qv) * (@as(f64, try e4m3ToF32(kc)) * @as(f64, k_scale));
    }
    if (!std.math.isFinite(acc)) return error.NonFiniteKvScale;
    return acc;
}

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        pub const shape = S;
        pub const eligible: bool = shapeEligible(S);
        pub const kv_heads: usize = S.kv_heads;
        pub const head_dim: usize = S.head_dim;
        pub const attn_n: usize = S.attn_n;
        pub const linear_n: usize = S.linear_n;
        pub const index_dim: usize = S.index_dim;
        pub const index_ratio: usize = S.index_ratio;
        pub const window: usize = S.window;

        pub const bf16_kv_row: usize = kv_heads * head_dim * 2;
        pub const fp8_code_row: usize = kv_heads * head_dim;
        pub const fp8_scale_row: usize = kv_heads * @sizeOf(f32);
        pub const index_row: usize = index_dim * 2;

        pub const Part = enum { key_codes, value_codes, key_scales, value_scales, index, pooled };

        pub fn requireEligible() Error!void {
            if (!eligible) return error.UnsupportedShape;
        }

        pub fn validPageTokens(tokens: usize) bool {
            return tokens > 0 and tokens <= window and tokens <= std.math.maxInt(c_int) and tokens % index_ratio == 0;
        }

        pub fn rowBytes(part: Part) usize {
            return switch (part) {
                .key_codes, .value_codes => fp8_code_row,
                .key_scales, .value_scales => fp8_scale_row,
                .index, .pooled => index_row,
            };
        }

        pub fn rowsPerPage(part: Part, tokens: usize) usize {
            return if (part == .pooled) tokens / index_ratio else tokens;
        }

        /// Bytes one attention layer occupies inside an e4m3 KV page of `tokens` positions (QSA indexer stays BF16).
        pub fn layerBytes(tokens: usize) Error!usize {
            if (!validPageTokens(tokens)) return error.BadPageTokens;
            const per_tok = 2 * fp8_code_row + 2 * fp8_scale_row + index_row;
            const main = std.math.mul(usize, tokens, per_tok) catch return error.LayoutOverflow;
            const pooled = std.math.mul(usize, tokens / index_ratio, index_row) catch return error.LayoutOverflow;
            return std.math.add(usize, main, pooled) catch return error.LayoutOverflow;
        }

        /// Matching BF16 baseline layer page bytes (identical to `cuda_pages.zig`).
        pub fn bf16LayerBytes(tokens: usize) Error!usize {
            if (!validPageTokens(tokens)) return error.BadPageTokens;
            const per_tok = 2 * bf16_kv_row + index_row;
            const main = std.math.mul(usize, tokens, per_tok) catch return error.LayoutOverflow;
            const pooled = std.math.mul(usize, tokens / index_ratio, index_row) catch return error.LayoutOverflow;
            return std.math.add(usize, main, pooled) catch return error.LayoutOverflow;
        }

        pub fn pageBytesOf(tokens: usize, layers: usize) Error!usize {
            if (layers == 0) return error.BadLayer;
            return std.math.mul(usize, layers, try layerBytes(tokens)) catch return error.LayoutOverflow;
        }

        pub fn bf16PageBytesOf(tokens: usize, layers: usize) Error!usize {
            if (layers == 0) return error.BadLayer;
            return std.math.mul(usize, layers, try bf16LayerBytes(tokens)) catch return error.LayoutOverflow;
        }

        pub fn spanBytes(tokens: usize, part: Part) Error!usize {
            if (!validPageTokens(tokens)) return error.BadPageTokens;
            return std.math.mul(usize, rowsPerPage(part, tokens), rowBytes(part)) catch return error.LayoutOverflow;
        }

        /// Byte offset of `part` for `layer` within a single page; scale slabs stay 4-byte aligned.
        pub fn offset(tokens: usize, layers: usize, layer: usize, part: Part) Error!usize {
            if (layer >= layers) return error.BadLayer;
            const lb = try layerBytes(tokens);
            const at = std.math.mul(usize, layer, lb) catch return error.LayoutOverflow;
            const codes = std.math.mul(usize, tokens, fp8_code_row) catch return error.LayoutOverflow;
            const scales = std.math.mul(usize, tokens, fp8_scale_row) catch return error.LayoutOverflow;
            const idx = std.math.mul(usize, tokens, index_row) catch return error.LayoutOverflow;
            const rel: usize = switch (part) {
                .key_codes => 0,
                .value_codes => codes,
                .key_scales => 2 * codes,
                .value_scales => 2 * codes + scales,
                .index => 2 * codes + 2 * scales,
                .pooled => 2 * codes + 2 * scales + idx,
            };
            return std.math.add(usize, at, rel) catch return error.LayoutOverflow;
        }

        /// Byte offset of row `row` in a paged arena mapped by `page_ids`.
        pub fn rowOffset(page_ids: []const u32, tokens: usize, layers: usize, layer: usize, part: Part, row: usize) Error!usize {
            if (!validPageTokens(tokens)) return error.BadPageTokens;
            const per = rowsPerPage(part, tokens);
            const page_idx = row / per;
            if (page_idx >= page_ids.len) return error.BadRow;
            const page_stride = try pageBytesOf(tokens, layers);
            const page_base = std.math.mul(usize, page_ids[page_idx], page_stride) catch return error.LayoutOverflow;
            const part_off = try offset(tokens, layers, layer, part);
            const in_part = std.math.mul(usize, row % per, rowBytes(part)) catch return error.LayoutOverflow;
            const step1 = std.math.add(usize, page_base, part_off) catch return error.LayoutOverflow;
            return std.math.add(usize, step1, in_part) catch return error.LayoutOverflow;
        }

        pub const PageLayout = struct {
            pages: usize,
            tokens: usize,
            layers: usize,
            page_bytes: usize,
            bf16_page_bytes: usize,
            arena_bytes: usize,
            bf16_arena_bytes: usize,
            table_bytes: usize,
            total_bytes: usize,
            bf16_total_bytes: usize,
        };

        /// Checked paged KV allocation plan for `cap` tokens with overflow and shape eligibility guards.
        pub fn checkedLayout(cap: usize, tokens: usize, include_mtp: bool) Error!PageLayout {
            try requireEligible();
            if (cap == 0 or cap > window) return error.BadCapacity;
            if (!validPageTokens(tokens)) return error.BadPageTokens;
            const n = cap / tokens + @intFromBool(cap % tokens != 0);
            if (n > std.math.maxInt(c_int)) return error.BadCapacity;
            const layers = attn_n + @intFromBool(include_mtp);
            const page_b = try pageBytesOf(tokens, layers);
            const bf16_page_b = try bf16PageBytesOf(tokens, layers);
            const arena_b = std.math.mul(usize, n, page_b) catch return error.LayoutOverflow;
            const bf16_arena_b = std.math.mul(usize, n, bf16_page_b) catch return error.LayoutOverflow;
            const table_b = std.math.mul(usize, n, @sizeOf(u32)) catch return error.LayoutOverflow;
            if (arena_b / 2 > std.math.maxInt(i64)) return error.LayoutOverflow;
            const total_b = std.math.add(usize, arena_b, table_b) catch return error.LayoutOverflow;
            const bf16_total_b = std.math.add(usize, bf16_arena_b, table_b) catch return error.LayoutOverflow;
            return .{
                .pages = n,
                .tokens = tokens,
                .layers = layers,
                .page_bytes = page_b,
                .bf16_page_bytes = bf16_page_b,
                .arena_bytes = arena_b,
                .bf16_arena_bytes = bf16_arena_b,
                .table_bytes = table_b,
                .total_bytes = total_b,
                .bf16_total_bytes = bf16_total_b,
            };
        }

        fn al256(n: usize) usize {
            return std.mem.alignForward(usize, n, 256);
        }

        /// Per-stream DeltaNet recurrent states, convolution tails and PLE n-gram tail (`cuda_kv_lanes.seqRunBytes`).
        pub fn seqStateBytes() usize {
            const conv_bytes = (S.taps - 1) * S.conv_dim * 2;
            const state_bytes = S.state_n * 4;
            const tail_bytes = S.ple_tail_n * S.wide * 2;
            return linear_n * (al256(conv_bytes) + al256(state_bytes)) + al256(tail_bytes);
        }

        pub const StreamBudget = struct {
            cap: usize,
            tokens: usize,
            layers: usize,
            bf16_attn_bytes: usize,
            fp8_attn_bytes: usize,
            state_bytes: usize,
            bf16_stream_bytes: usize,
            fp8_stream_bytes: usize,
            attn_saved_bytes: usize,
            stream_saved_bytes: usize,
            attn_reduction_bps: u32,
            stream_reduction_bps: u32,
        };

        /// Exact per-stream memory budget comparing BF16 vs e4m3 attention KV beside fixed GDN/PLE states.
        pub fn streamBudget(cap: usize, tokens: usize, include_mtp: bool) Error!StreamBudget {
            const layout = try checkedLayout(cap, tokens, include_mtp);
            const state = seqStateBytes();
            const bf16_stream = std.math.add(usize, layout.bf16_total_bytes, state) catch return error.LayoutOverflow;
            const fp8_stream = std.math.add(usize, layout.total_bytes, state) catch return error.LayoutOverflow;
            const attn_saved = layout.bf16_total_bytes - layout.total_bytes;
            const stream_saved = bf16_stream - fp8_stream;
            const attn_bps: u32 = @intCast((@as(u128, attn_saved) * 10000 + layout.bf16_total_bytes / 2) / layout.bf16_total_bytes);
            const stream_bps: u32 = @intCast((@as(u128, stream_saved) * 10000 + bf16_stream / 2) / bf16_stream);
            return .{
                .cap = cap,
                .tokens = tokens,
                .layers = layout.layers,
                .bf16_attn_bytes = layout.bf16_total_bytes,
                .fp8_attn_bytes = layout.total_bytes,
                .state_bytes = state,
                .bf16_stream_bytes = bf16_stream,
                .fp8_stream_bytes = fp8_stream,
                .attn_saved_bytes = attn_saved,
                .stream_saved_bytes = stream_saved,
                .attn_reduction_bps = attn_bps,
                .stream_reduction_bps = stream_bps,
            };
        }

        pub fn maxStreams(memory_budget_bytes: usize, per_stream_bytes: usize) usize {
            if (per_stream_bytes == 0) return 0;
            return memory_budget_bytes / per_stream_bytes;
        }

        /// Writes one quantized K or V head row (256 codes + 1 FP32 scale) into a paged host arena.
        pub fn writePagedHeadRow(
            arena: []u8,
            page_ids: []const u32,
            tokens: usize,
            layers: usize,
            layer: usize,
            is_value: bool,
            row: usize,
            head: usize,
            src_f32: []const f32,
        ) Error!RowQuant {
            if (head >= kv_heads or src_f32.len != head_dim) return error.LengthMismatch;
            const code_part: Part = if (is_value) .value_codes else .key_codes;
            const scale_part: Part = if (is_value) .value_scales else .key_scales;
            const code_off = try rowOffset(page_ids, tokens, layers, layer, code_part, row) + head * head_dim;
            const scale_off = try rowOffset(page_ids, tokens, layers, layer, scale_part, row) + head * @sizeOf(f32);
            if (code_off + head_dim > arena.len or scale_off + @sizeOf(f32) > arena.len) return error.LayoutOverflow;
            const q = try quantizeRowF32(src_f32, arena[code_off .. code_off + head_dim]);
            const scale_bits: u32 = @bitCast(q.scale);
            std.mem.writeInt(u32, arena[scale_off..][0..4], scale_bits, .little);
            return q;
        }

        /// Reads and dequantizes one K or V head row from a paged host arena to FP32.
        pub fn readPagedHeadRow(
            arena: []const u8,
            page_ids: []const u32,
            tokens: usize,
            layers: usize,
            layer: usize,
            is_value: bool,
            row: usize,
            head: usize,
            dst_f32: []f32,
        ) Error!f32 {
            if (head >= kv_heads or dst_f32.len != head_dim) return error.LengthMismatch;
            const code_part: Part = if (is_value) .value_codes else .key_codes;
            const scale_part: Part = if (is_value) .value_scales else .key_scales;
            const code_off = try rowOffset(page_ids, tokens, layers, layer, code_part, row) + head * head_dim;
            const scale_off = try rowOffset(page_ids, tokens, layers, layer, scale_part, row) + head * @sizeOf(f32);
            if (code_off + head_dim > arena.len or scale_off + @sizeOf(f32) > arena.len) return error.LayoutOverflow;
            const scale: f32 = @bitCast(std.mem.readInt(u32, arena[scale_off..][0..4], .little));
            try dequantizeRowToF32(arena[code_off .. code_off + head_dim], scale, dst_f32);
            return scale;
        }
    };
}
