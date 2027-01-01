//! DFlash-2 speculative drafter configuration and exact weight-size accounting.
const std = @import("std");
const cfg_mod = @import("cuda_config.zig");
const layout = @import("cuda_layout.zig");

pub const DConfig = struct {
    layers: u32 = 5,
    hidden: u32 = 6656,
    intermediate: u32 = 19968,
    n_heads: u32 = 32,
    n_kv: u32 = 8,
    head_dim: u32 = 128,
    vocab: u32 = 202048,
    sliding_window: u32 = 2048,
    rms_norm_eps: f32 = 1e-5,
    rope_theta: f32 = 500000.0,
    block_size: u32 = 16,
    mask_token_id: u32 = 201818,
    conv_k: u32 = 2,
    conv_g: u32 = 16,
    sel_rank: u32 = 256,
    sel_top_k: u32 = 16,
    taps: [8]u32 = @splat(0),
    ntaps: u32 = 0,
    quant: cfg_mod.Quant = .none,
    out_mult: f32 = 1.0, // the assistant's own logit scale, not the target's (Meta's export: 1.0, no softcap)
    softcap: f32 = 0.0,

    pub fn qDim(c: DConfig) u32 {
        return c.n_heads * c.head_dim;
    }

    pub fn kvDim(c: DConfig) u32 {
        return c.n_kv * c.head_dim;
    }

    pub fn convGroups(c: DConfig) u32 {
        return c.hidden / c.conv_g;
    }

    pub fn convDynDim(c: DConfig) u32 {
        return 2 * c.conv_k * c.convGroups();
    }

    pub fn tapIndexOf(c: DConfig, layer: usize) ?i32 {
        for (c.taps[0..c.ntaps], 0..) |t, i| {
            if (t == layer) return @intCast(i);
        }
        return null;
    }

    pub fn parse(gpa: std.mem.Allocator, text: []const u8) !DConfig {
        const parsed = try std.json.parseFromSlice(std.json.Value, gpa, text, .{});
        defer parsed.deinit();
        if (parsed.value != .object) return error.BadDrafterConfig;
        const top = parsed.value.object;
        const arch = blk: {
            const arr = top.get("architectures") orelse break :blk "";
            if (arr == .array and arr.array.items.len > 0 and arr.array.items[0] == .string) break :blk arr.array.items[0].string;
            break :blk "";
        };
        if (!std.mem.eql(u8, arch, "DFlash2DraftModel")) return error.NotDFlash2;
        const df: ?std.json.ObjectMap = if (top.get("dflash_config")) |v| (if (v == .object) v.object else null) else null;

        var quant: cfg_mod.Quant = .none;
        if (top.get("quantization_config")) |qv| {
            if (qv != .null) {
                if (qv != .object) return error.UnsupportedDtype;
                const qm = if (qv.object.get("quant_method")) |m| (if (m == .string) m.string else "") else "";
                quant = if (std.mem.eql(u8, qm, "fractional_q4")) .fractional_q4 else try modelOpt(qv.object);
            }
        }

        var c: DConfig = .{
            .layers = try needU32(top, "num_hidden_layers"),
            .hidden = try needU32(top, "hidden_size"),
            .intermediate = try needU32(top, "intermediate_size"),
            .n_heads = try needU32(top, "num_attention_heads"),
            .n_kv = try needU32(top, "num_key_value_heads"),
            .head_dim = optU32(top, "head_dim") orelse 128,
            .vocab = try needU32(top, "vocab_size"),
            .sliding_window = optU32(top, "sliding_window") orelse 2048,
            .rms_norm_eps = optF32(top, "rms_norm_eps") orelse 1e-5,
            .block_size = pickU32(df, top, "block_size") orelse 16,
            .mask_token_id = pickU32(df, top, "mask_token_id") orelse return error.MissingMaskToken,
            .conv_k = pickU32(df, top, "conv_kernel_size") orelse 2,
            .conv_g = pickU32(df, top, "conv_group_size") orelse 16,
            .sel_rank = pickU32(df, top, "selector_rank") orelse 256,
            .sel_top_k = pickU32(df, top, "selector_top_k") orelse 16,
            .quant = quant,
            .out_mult = pickF32(df, top, "output_multiplier") orelse 1.0,
            .softcap = pickF32(df, top, "final_logit_softcapping") orelse 0.0,
        };
        if (top.get("rope_parameters")) |rp| if (rp == .object) {
            if (optF32(rp.object, "rope_theta")) |th| c.rope_theta = th;
        };
        if (optF32(top, "rope_theta")) |th| c.rope_theta = th;

        const ids = (if (df) |d| d.get("target_layer_ids") else null) orelse top.get("target_layer_ids") orelse return error.MissingTapIds;
        if (ids != .array or ids.array.items.len == 0 or ids.array.items.len > c.taps.len) return error.BadTapIds;
        for (ids.array.items, 0..) |v, i| {
            if (v != .integer) return error.BadTapIds;
            c.taps[i] = std.math.cast(u32, v.integer) orelse return error.BadTapIds;
            c.ntaps += 1;
        }
        if (c.layers == 0 or c.hidden == 0 or c.intermediate == 0 or c.n_heads == 0 or c.n_kv == 0 or c.vocab == 0 or c.conv_k == 0 or c.conv_g == 0) return error.UnsupportedDrafterGeometry;
        if (c.head_dim != 128 or c.sel_rank != 256 or c.sel_top_k != 16) return error.UnsupportedDrafterGeometry;
        if (c.block_size < 2 or c.block_size > 16) return error.UnsupportedDrafterBlock;
        if (c.hidden % c.conv_g != 0) return error.UnsupportedDrafterGeometry;
        _ = std.math.mul(u32, c.n_heads, c.head_dim) catch return error.UnsupportedDrafterGeometry;
        _ = std.math.mul(u32, c.n_kv, c.head_dim) catch return error.UnsupportedDrafterGeometry;
        const conv_rows = std.math.mul(u32, c.conv_k, c.convGroups()) catch return error.UnsupportedDrafterGeometry;
        _ = std.math.mul(u32, 2, conv_rows) catch return error.UnsupportedDrafterGeometry;
        return c;
    }

    pub fn loadFromDir(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !DConfig {
        const path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
        defer gpa.free(path);
        const text = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(4 << 20));
        defer gpa.free(text);
        return parse(gpa, text);
    }

    pub fn weightBytes(c: DConfig) !u64 {
        const H: u64 = c.hidden;
        const I: u64 = c.intermediate;
        const Q: u64 = c.qDim();
        const KV: u64 = c.kvDim();
        const V: u64 = c.vocab;
        const DYN: u64 = c.convDynDim();
        const R: u64 = c.sel_rank;
        var total: u64 = 0;
        // Unquantized BF16 tensors: hidden_norm, norm, sel_proj, pred_cb, succ_cb + per-layer norms & convs.
        total += (H * 2 + R * H + 2 * V * R) * 2;
        total += @as(u64, c.layers) * (2 * H + 2 * c.head_dim + 2 * DYN * H + 4 * c.conv_k * H) * 2;
        if (c.quant == .modelopt_nvfp4) {
            total += try layout.nvfp4MatrixBytes(H, @as(u64, c.ntaps) * H);
            const per = (try layout.nvfp4MatrixBytes(Q, H)) + 2 * (try layout.nvfp4MatrixBytes(KV, H)) +
                (try layout.nvfp4MatrixBytes(H, Q)) + 2 * (try layout.nvfp4MatrixBytes(I, H)) + (try layout.nvfp4MatrixBytes(H, I));
            total += @as(u64, c.layers) * per;
        } else if (c.quant == .fractional_q4) {
            total += try layout.q4MatrixBytes(H, @as(u64, c.ntaps) * H, true);
            const per = (try layout.q4MatrixBytes(Q, H, true)) +
                2 * (try layout.q4MatrixBytes(KV, H, true)) +
                (try layout.q4MatrixBytes(H, Q, true)) +
                2 * (try layout.q4MatrixBytes(I, H, true)) +
                (try layout.q4MatrixBytes(H, I, true));
            total += @as(u64, c.layers) * per;
        } else {
            total += H * @as(u64, c.ntaps) * H * 2;
            const per = (Q * H + 2 * KV * H + H * Q + 2 * I * H + H * I) * 2;
            total += @as(u64, c.layers) * per;
        }
        return total;
    }
};

/// A ModelOpt W4A16_NVFP4 assistant: NVFP4 projections in groups of 16, BF16 activations, no KV quantization.
fn modelOpt(q: std.json.ObjectMap) !cfg_mod.Quant {
    const method = if (q.get("quant_method")) |m| (if (m == .string) m.string else "") else "";
    const algo = if (q.get("quant_algo")) |m| (if (m == .string) m.string else "") else "";
    if (!std.mem.eql(u8, method, "modelopt") or !std.mem.eql(u8, algo, "W4A16_NVFP4")) return error.UnsupportedDtype;
    if ((optU32(q, "group_size") orelse 0) != cfg_mod.nvfp4_group_size) return error.UnsupportedDtype;
    if (q.get("kv_cache_quant_algo")) |v| if (v != .null) return error.UnsupportedDtype;
    return .modelopt_nvfp4;
}

fn needU32(o: std.json.ObjectMap, k: []const u8) !u32 {
    return optU32(o, k) orelse error.BadDrafterConfig;
}

fn optU32(o: std.json.ObjectMap, k: []const u8) ?u32 {
    const v = o.get(k) orelse return null;
    return switch (v) {
        .integer => |i| if (i >= 0 and i <= std.math.maxInt(u32)) @intCast(i) else null,
        else => null,
    };
}

fn pickU32(a: ?std.json.ObjectMap, b: std.json.ObjectMap, k: []const u8) ?u32 {
    if (a) |m| if (optU32(m, k)) |v| return v;
    return optU32(b, k);
}

fn pickF32(a: ?std.json.ObjectMap, b: std.json.ObjectMap, k: []const u8) ?f32 {
    if (a) |m| if (optF32(m, k)) |v| return v;
    return optF32(b, k);
}

fn optF32(o: std.json.ObjectMap, k: []const u8) ?f32 {
    const v = o.get(k) orelse return null;
    return switch (v) {
        .integer => |i| @floatFromInt(i),
        .float => |f| @floatCast(f),
        else => null,
    };
}

test "DConfig.parse refuses oversized tap ids, zero conv_group_size, and overflowing dimensions" {
    const big_tap =
        \\{"architectures": ["DFlash2DraftModel"], "num_hidden_layers": 1, "hidden_size": 128,
        \\ "intermediate_size": 256, "num_attention_heads": 4, "num_key_value_heads": 2,
        \\ "head_dim": 128, "vocab_size": 1024, "mask_token_id": 1,
        \\ "target_layer_ids": [4294967296]}
    ;
    try std.testing.expectError(error.BadTapIds, DConfig.parse(std.testing.allocator, big_tap));
    const zero_conv =
        \\{"architectures": ["DFlash2DraftModel"], "num_hidden_layers": 1, "hidden_size": 128,
        \\ "intermediate_size": 256, "num_attention_heads": 4, "num_key_value_heads": 2,
        \\ "head_dim": 128, "vocab_size": 1024, "mask_token_id": 1,
        \\ "conv_group_size": 0, "target_layer_ids": [0]}
    ;
    try std.testing.expectError(error.UnsupportedDrafterGeometry, DConfig.parse(std.testing.allocator, zero_conv));
    const over_heads =
        \\{"architectures": ["DFlash2DraftModel"], "num_hidden_layers": 1, "hidden_size": 128,
        \\ "intermediate_size": 256, "num_attention_heads": 4294967292, "num_key_value_heads": 2,
        \\ "head_dim": 128, "vocab_size": 1024, "mask_token_id": 1,
        \\ "target_layer_ids": [0]}
    ;
    try std.testing.expectError(error.UnsupportedDrafterGeometry, DConfig.parse(std.testing.allocator, over_heads));
}
