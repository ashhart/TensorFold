//! Config parser and shape validation for Flash Next (Qwen4-35B-A3B) external DFlash2 drafters.
const std = @import("std");
const qwen4 = @import("cuda_shape.zig").qwen4_moe;

pub const max_taps: usize = 8;

/// Target layer taps captured for an external drafter: `s.mixed` [rows, dims] bf16 at each pass layer.
pub const Taps = struct {
    /// Device [rows, count * dims] bf16 for solo passes (multi-lane writes each lane's `Lane.taps`); 0: none.
    dst: u64 = 0,
    /// 0-based pass layer index to capture `s.mixed` at (after `attn_hc` readout, i.e. `target_layer_id + 1`).
    layers: [max_taps]u16 = @splat(0xffff),
    count: u8 = 0,
};

pub const hidden: usize = qwen4.dims; // 2048
pub const target_layers: usize = qwen4.layers; // 40
pub const layers_n: usize = 5;
pub const q_heads: usize = 16;
pub const kv_heads: usize = 2;
pub const head_dim: usize = 128;
pub const query_width: usize = q_heads * head_dim; // 2048
pub const kv_width: usize = kv_heads * head_dim; // 256
pub const intermediate: usize = 6144;
pub const conv_group_size: usize = 16;
pub const conv_groups: usize = hidden / conv_group_size; // 128
pub const dyn_width: usize = 2 * conv_groups * 2; // 512
pub const block_size: usize = 8;
pub const draft_rows: usize = block_size - 1; // 7
pub const rank: usize = 256;
pub const top_k: usize = 16;
pub const window_size: usize = 2048;
pub const ring_size: usize = std.mem.alignForward(usize, window_size + block_size, 128); // 2176
pub const vocab: usize = qwen4.vocab; // 248320
pub const taps_n: usize = 5;

pub const Config = struct {
    layers: u32 = layers_n,
    heads: u32 = q_heads,
    kv_heads: u32 = kv_heads,
    hidden: u32 = hidden,
    ffn: u32 = intermediate,
    window: u32 = window_size,
    block: u32 = block_size,
    mask: u32 = 248077,
    rank: u32 = rank,
    top_k: u32 = top_k,
    conv_group_size: u32 = conv_group_size,
    taps: [taps_n]u32 = .{ 19, 23, 27, 31, 35 },
    theta: f32 = 10_000_000.0,
    eps: f32 = 1e-6,
    softcap: f32 = 0.0,

    pub fn parse(gpa: std.mem.Allocator, text: []const u8) !Config {
        var doc = try std.json.parseFromSlice(std.json.Value, gpa, text, .{});
        defer doc.deinit();
        if (doc.value != .object) return error.BadDFlash2Config;
        const root = doc.value.object;
        const arch = root.get("architectures") orelse return error.NotDFlash2Config;
        if (arch != .array or arch.array.items.len == 0 or arch.array.items[0] != .string or
            !std.mem.eql(u8, arch.array.items[0].string, "DFlash2DraftModel")) return error.NotDFlash2Config;
        const dc_val = root.get("dflash_config") orelse return error.BadDFlash2Config;
        if (dc_val != .object) return error.BadDFlash2Config;
        const dc = dc_val.object;
        const read = struct {
            fn int(o: std.json.ObjectMap, key: []const u8) !u32 {
                const v = o.get(key) orelse return error.BadDFlash2Config;
                if (v != .integer or v.integer <= 0 or v.integer > std.math.maxInt(u32)) return error.BadDFlash2Config;
                return @intCast(v.integer);
            }
            fn float(o: std.json.ObjectMap, key: []const u8) !f32 {
                const v = o.get(key) orelse return error.BadDFlash2Config;
                return switch (v) {
                    .integer => |i| @floatFromInt(i),
                    .float => |f| @floatCast(f),
                    else => error.BadDFlash2Config,
                };
            }
            fn optFloat(o: std.json.ObjectMap, key: []const u8) !f32 {
                const v = o.get(key) orelse return 0.0;
                return switch (v) {
                    .null => 0.0,
                    .integer => |i| @floatFromInt(i),
                    .float => |f| @floatCast(f),
                    else => error.BadDFlash2Config,
                };
            }
        };
        if (root.get("has_embed_tokens")) |v| {
            if (v != .bool or v.bool) return error.UnsupportedDFlash2Config;
        }
        if (root.get("use_gemma_norm")) |v| {
            if (v != .bool or v.bool) return error.UnsupportedDFlash2Config;
        }
        const theta: f32 = if (root.get("rope_parameters")) |rp| blk: {
            if (rp != .object) return error.BadDFlash2Config;
            break :blk try read.float(rp.object, "rope_theta");
        } else try read.float(root, "rope_theta");
        var c: Config = .{
            .layers = try read.int(root, "num_hidden_layers"),
            .heads = try read.int(root, "num_attention_heads"),
            .kv_heads = try read.int(root, "num_key_value_heads"),
            .hidden = try read.int(root, "hidden_size"),
            .ffn = try read.int(root, "intermediate_size"),
            .window = try read.int(root, "sliding_window"),
            .block = try read.int(dc, "block_size"),
            .mask = try read.int(dc, "mask_token_id"),
            .rank = try read.int(dc, "selector_rank"),
            .top_k = try read.int(dc, "selector_top_k"),
            .conv_group_size = try read.int(dc, "conv_group_size"),
            .theta = theta,
            .eps = try read.float(root, "rms_norm_eps"),
            .softcap = try read.optFloat(dc, "final_logit_softcapping"),
        };
        const taps_v = dc.get("target_layer_ids") orelse return error.BadDFlash2Config;
        if (taps_v != .array or taps_v.array.items.len != taps_n) return error.UnsupportedDFlash2Config;
        for (taps_v.array.items, &c.taps) |item, *dst| {
            if (item != .integer or item.integer < 0 or item.integer >= target_layers - 1) return error.UnsupportedDFlash2Config;
            dst.* = @intCast(item.integer);
        }
        if ((try read.int(root, "head_dim")) != head_dim or
            (try read.int(root, "vocab_size")) != vocab or
            (try read.int(dc, "conv_kernel_size")) != 2 or
            c.layers != layers_n or c.heads != q_heads or c.kv_heads != kv_heads or
            c.hidden != hidden or c.ffn != intermediate or c.window != window_size or
            c.block != block_size or c.rank != rank or c.top_k != top_k or
            c.conv_group_size != conv_group_size or c.mask >= vocab or
            !std.math.isFinite(c.theta) or c.theta <= 0 or !std.math.isFinite(c.eps) or c.eps <= 0)
            return error.UnsupportedDFlash2Config;
        return c;
    }

    /// Pass layer indices where `s.mixed` is captured: HF output of layer `tid` = attn input of layer `tid + 1`.
    pub fn tapSpec(c: *const Config, dst: u64) Taps {
        var t: Taps = .{ .dst = dst, .count = taps_n };
        for (c.taps, 0..) |tid, i| t.layers[i] = @intCast(tid + 1);
        return t;
    }
};

pub fn readConfig(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !Config {
    const path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
    defer gpa.free(path);
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(64 << 20));
    defer gpa.free(bytes);
    return Config.parse(gpa, bytes);
}

test "Cyber-Frost-35B-DFlash2 config parses and maps target_layer_ids + 1" {
    const sample =
        \\{
        \\  "architectures": ["DFlash2DraftModel"],
        \\  "hidden_size": 2048,
        \\  "vocab_size": 248320,
        \\  "num_hidden_layers": 5,
        \\  "intermediate_size": 6144,
        \\  "num_attention_heads": 16,
        \\  "num_key_value_heads": 2,
        \\  "head_dim": 128,
        \\  "sliding_window": 2048,
        \\  "rms_norm_eps": 1e-6,
        \\  "rope_parameters": {"rope_theta": 10000000},
        \\  "has_embed_tokens": false,
        \\  "use_gemma_norm": false,
        \\  "dflash_config": {
        \\    "block_size": 8,
        \\    "target_layer_ids": [19, 23, 27, 31, 35],
        \\    "mask_token_id": 248077,
        \\    "conv_kernel_size": 2,
        \\    "conv_group_size": 16,
        \\    "selector_rank": 256,
        \\    "selector_top_k": 16,
        \\    "final_logit_softcapping": null
        \\  }
        \\}
    ;
    const c = try Config.parse(std.testing.allocator, sample);
    try std.testing.expectEqual(@as(u32, 248077), c.mask);
    try std.testing.expectEqual(@as(f32, 0.0), c.softcap);
    const spec = c.tapSpec(0x1000);
    try std.testing.expectEqual(@as(u8, 5), spec.count);
    try std.testing.expectEqualSlices(u16, &.{ 20, 24, 28, 32, 36 }, spec.layers[0..5]);
}
