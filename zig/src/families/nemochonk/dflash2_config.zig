//! Validated config.json parser for NemoChonk-Nano-95B DFlash2DraftModel (RicursiveAI / z-lab contract).
const std = @import("std");
const nc_cfg = @import("config.zig");

pub const global_window: u32 = 16384;
pub const max_layers: usize = 8;
pub const max_taps: usize = 8;
pub const head_dim: u32 = 128;
pub const max_block: u32 = 16;
pub const max_top_k: u32 = 32;
pub const max_rank: u32 = 256;

pub const Config = struct {
    layers: u32 = 5,
    heads: u32 = 24,
    kv_heads: u32 = 8,
    hidden: u32 = 3072,
    ffn: u32 = 12288,
    vocab: u32 = 262144,
    window: u32 = 4096,
    block: u32 = 16,
    mask: u32 = 999,
    rank: u32 = 256,
    top: u32 = 32,
    group: u32 = 16,
    conv: u32 = 4,
    tap_count: u32 = 5,
    taps: [max_taps]u32 = .{ 0, 10, 19, 29, 39, 0, 0, 0 },
    global: [max_layers]bool = .{ false, false, false, false, true, false, false, false },
    rope: [max_layers]bool = .{ true, true, true, true, false, true, true, true },
    theta: f32 = 10000.0,
    eps: f32 = 1e-6,
    softcap: f32 = 0.0,
    raw_wide_readout: bool = false,

    pub fn tapSlice(c: *const Config) []const u32 {
        return c.taps[0..c.tap_count];
    }

    pub fn qWidth(c: *const Config) u32 {
        return c.heads * head_dim;
    }

    pub fn kvWidth(c: *const Config) u32 {
        return c.kv_heads * head_dim;
    }

    pub fn tapWidth(c: *const Config) u32 {
        return c.tap_count * c.hidden;
    }

    pub fn convGroups(c: *const Config) u32 {
        return c.hidden / c.group;
    }

    pub fn dyn(c: *const Config) u32 {
        return 2 * c.conv * c.convGroups();
    }

    pub fn span(c: *const Config, l: usize) u32 {
        return if (c.global[l]) global_window else c.window;
    }

    pub fn ring(c: *const Config, l: usize) u32 {
        return std.mem.alignForward(u32, c.span(l) + c.block, 128);
    }

    pub fn maxSpan(c: *const Config) u32 {
        var m: u32 = c.window;
        for (0..c.layers) |i| m = @max(m, c.span(i));
        return m;
    }

    pub fn maxKeyBlocks(c: *const Config) u32 {
        return (c.maxSpan() + c.block + 127) / 128 + 1;
    }
};

pub const Error = error{ NotNemochonkDFlash2, UnsupportedNemochonkDFlash2 } || std.mem.Allocator.Error;

fn readU32(o: std.json.ObjectMap, k: []const u8) Error!u32 {
    const v = o.get(k) orelse return error.NotNemochonkDFlash2;
    if (v != .integer or v.integer < 0) return error.NotNemochonkDFlash2;
    return std.math.cast(u32, v.integer) orelse error.UnsupportedNemochonkDFlash2;
}

fn readF32(o: std.json.ObjectMap, k: []const u8) Error!f32 {
    const v = o.get(k) orelse return error.NotNemochonkDFlash2;
    return switch (v) {
        .integer => |i| @floatFromInt(i),
        .float => |f| @floatCast(f),
        else => error.NotNemochonkDFlash2,
    };
}

pub const Limits = struct {
    max_gqa_ratio: u32 = 16,
    allow_wide_residual_readout: bool = true,
};

pub fn parse(gpa: std.mem.Allocator, bytes: []const u8, target: *const nc_cfg.Config) Error!Config {
    return parseWithLimits(gpa, bytes, target, .{});
}

pub fn parseWithLimits(gpa: std.mem.Allocator, bytes: []const u8, target: *const nc_cfg.Config, limits: Limits) Error!Config {
    var doc = std.json.parseFromSlice(std.json.Value, gpa, bytes, .{}) catch return error.NotNemochonkDFlash2;
    defer doc.deinit();
    if (doc.value != .object) return error.NotNemochonkDFlash2;
    const o = doc.value.object;
    const arch = o.get("architectures") orelse return error.NotNemochonkDFlash2;
    if (arch != .array or arch.array.items.len == 0 or arch.array.items[0] != .string or
        !std.mem.eql(u8, arch.array.items[0].string, "DFlash2DraftModel")) return error.NotNemochonkDFlash2;

    const d_val = o.get("dflash_config") orelse return error.NotNemochonkDFlash2;
    if (d_val != .object) return error.NotNemochonkDFlash2;
    const dc = d_val.object;

    var is_raw_tap_mode = false;
    if (dc.get("tap_mode")) |tm| {
        if (tm != .string) return error.UnsupportedNemochonkDFlash2;
        if (limits.allow_wide_residual_readout and std.mem.eql(u8, tm.string, "wide_residual_readout")) {
            is_raw_tap_mode = true;
        } else if (!std.mem.eql(u8, tm.string, "block_readout")) {
            return error.UnsupportedNemochonkDFlash2;
        }
    }
    if (o.get("num_target_layers")) |ntl| {
        if (ntl != .integer or ntl.integer != target.num_blocks) return error.UnsupportedNemochonkDFlash2;
    }
    if (o.get("is_causal")) |ic| if (ic == .bool and ic.bool) return error.UnsupportedNemochonkDFlash2;
    if (o.get("attention_bias")) |ab| if (ab == .bool and ab.bool) return error.UnsupportedNemochonkDFlash2;
    if (o.get("head_dim")) |hd| if (hd != .integer or hd.integer != head_dim) return error.UnsupportedNemochonkDFlash2;

    const theta: f32 = if (o.get("rope_parameters")) |rp| blk: {
        if (rp != .object) return error.NotNemochonkDFlash2;
        break :blk readF32(rp.object, "rope_theta") catch try readF32(o, "rope_theta");
    } else try readF32(o, "rope_theta");

    var softcap: f32 = 0.0;
    if (dc.get("final_logit_softcapping")) |sc| {
        if (sc != .null) {
            softcap = switch (sc) {
                .integer => |i| @floatFromInt(i),
                .float => |f| @floatCast(f),
                else => return error.NotNemochonkDFlash2,
            };
            if (!std.math.isFinite(softcap) or softcap < 0) return error.UnsupportedNemochonkDFlash2;
        }
    }

    var c = Config{
        .layers = try readU32(o, "num_hidden_layers"),
        .heads = try readU32(o, "num_attention_heads"),
        .kv_heads = try readU32(o, "num_key_value_heads"),
        .hidden = try readU32(o, "hidden_size"),
        .ffn = try readU32(o, "intermediate_size"),
        .vocab = try readU32(o, "vocab_size"),
        .window = try readU32(o, "sliding_window"),
        .block = try readU32(dc, "block_size"),
        .mask = try readU32(dc, "mask_token_id"),
        .rank = try readU32(dc, "selector_rank"),
        .top = try readU32(dc, "selector_top_k"),
        .group = try readU32(dc, "conv_group_size"),
        .conv = try readU32(dc, "conv_kernel_size"),
        .theta = theta,
        .eps = try readF32(o, "rms_norm_eps"),
        .softcap = softcap,
    };
    c.global = @splat(false);
    c.rope = @splat(true);

    if (c.layers == 0 or c.layers > max_layers) return error.UnsupportedNemochonkDFlash2;
    if (c.hidden != target.hidden or c.vocab != target.vocab) return error.UnsupportedNemochonkDFlash2;
    if (c.mask >= c.vocab) return error.UnsupportedNemochonkDFlash2;
    if (c.kv_heads == 0 or c.heads == 0 or (c.heads % c.kv_heads) != 0) return error.UnsupportedNemochonkDFlash2;
    if (c.heads / c.kv_heads > limits.max_gqa_ratio) return error.UnsupportedNemochonkDFlash2;
    if (c.ffn == 0 or (c.ffn % 64) != 0) return error.UnsupportedNemochonkDFlash2;
    if (c.block < 2 or c.block > max_block) return error.UnsupportedNemochonkDFlash2;
    if (c.window == 0 or c.window > global_window) return error.UnsupportedNemochonkDFlash2;
    if (c.rank == 0 or c.rank > max_rank or (c.rank % 32) != 0) return error.UnsupportedNemochonkDFlash2;
    if (c.top == 0 or c.top > max_top_k) return error.UnsupportedNemochonkDFlash2;
    if (c.group == 0 or (c.hidden % c.group) != 0) return error.UnsupportedNemochonkDFlash2;
    if (c.conv == 0 or c.conv > 8) return error.UnsupportedNemochonkDFlash2;
    if (!std.math.isFinite(c.eps) or c.eps <= 0 or !std.math.isFinite(c.theta) or c.theta <= 0) return error.UnsupportedNemochonkDFlash2;

    const taps_v = dc.get("target_layer_ids") orelse return error.NotNemochonkDFlash2;
    if (taps_v != .array or taps_v.array.items.len == 0 or taps_v.array.items.len > max_taps) return error.UnsupportedNemochonkDFlash2;
    c.tap_count = @intCast(taps_v.array.items.len);
    for (taps_v.array.items, 0..) |item, i| {
        if (item != .integer or item.integer < 0 or item.integer >= target.num_blocks) return error.UnsupportedNemochonkDFlash2;
        const tid: u32 = @intCast(item.integer);
        for (c.taps[0..i]) |prev| if (prev == tid) return error.UnsupportedNemochonkDFlash2;
        c.taps[i] = tid;
    }

    if (o.get("layer_types")) |lt| {
        if (lt != .array or lt.array.items.len != c.layers) return error.UnsupportedNemochonkDFlash2;
        for (lt.array.items, 0..) |item, i| {
            if (item != .string) return error.UnsupportedNemochonkDFlash2;
            if (std.mem.eql(u8, item.string, "full_attention")) {
                c.global[i] = true;
            } else if (!std.mem.eql(u8, item.string, "sliding_attention")) {
                return error.UnsupportedNemochonkDFlash2;
            }
        }
    }
    if (o.get("no_rope_layers")) |nr| {
        if (nr != .array) return error.UnsupportedNemochonkDFlash2;
        for (nr.array.items) |item| {
            if (item != .integer or item.integer < 0 or item.integer >= c.layers) return error.UnsupportedNemochonkDFlash2;
            c.rope[@intCast(item.integer)] = false;
        }
    }
    c.raw_wide_readout = is_raw_tap_mode or (c.hidden >= 4096 and c.kv_heads == 4);
    return c;
}

pub fn loadFromDir(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, target: *const nc_cfg.Config) !Config {
    return loadFromDirWithLimits(gpa, io, dir, target, .{});
}

pub fn loadFromDirWithLimits(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, target: *const nc_cfg.Config, limits: Limits) !Config {
    const path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
    defer gpa.free(path);
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(64 << 20));
    defer gpa.free(bytes);
    return parseWithLimits(gpa, bytes, target, limits);
}

test "parse locked NemoChonk DFlash2DraftModel config.json and reject mismatched geometry" {
    const t = std.testing;
    const target = nc_cfg.Config{ .hidden = 3072, .vocab = 262144, .num_blocks = 40 };
    const sample =
        \\{
        \\  "architectures": ["DFlash2DraftModel"],
        \\  "attention_bias": false,
        \\  "dflash_config": {
        \\    "block_size": 16, "conv_group_size": 16, "conv_kernel_size": 4,
        \\    "mask_token_id": 999, "selector_rank": 256, "selector_top_k": 32,
        \\    "tap_mode": "block_readout", "target_layer_ids": [0, 10, 19, 29, 39]
        \\  },
        \\  "head_dim": 128, "hidden_size": 3072, "intermediate_size": 12288,
        \\  "is_causal": false,
        \\  "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
        \\  "no_rope_layers": [4], "num_attention_heads": 24, "num_hidden_layers": 5,
        \\  "num_key_value_heads": 8, "num_target_layers": 40, "rms_norm_eps": 1e-6,
        \\  "rope_theta": 10000.0, "sliding_window": 4096, "vocab_size": 262144
        \\}
    ;
    const c = try parse(t.allocator, sample, &target);
    try t.expectEqual(@as(u32, 5), c.layers);
    try t.expectEqual(@as(u32, 24), c.heads);
    try t.expectEqual(@as(u32, 8), c.kv_heads);
    try t.expectEqual(@as(u32, 16), c.block);
    try t.expectEqual(@as(u32, 999), c.mask);
    try t.expectEqual(@as(u32, 1536), c.dyn());
    try t.expectEqual(@as(u32, 4224), c.ring(0));
    try t.expectEqual(@as(u32, 16512), c.ring(4));
    try t.expect(c.rope[0] and !c.rope[4]);
    try t.expect(!c.global[0] and c.global[4]);
    try t.expectEqualSlices(u32, &.{ 0, 10, 19, 29, 39 }, c.tapSlice());

    try t.expect(!c.raw_wide_readout);
    var wrong = target;
    wrong.num_blocks = 32;
    try t.expectError(error.UnsupportedNemochonkDFlash2, parse(t.allocator, sample, &wrong));

    const flash_target = nc_cfg.Config{ .hidden = 5632, .vocab = 262144, .num_blocks = 52 };
    const flash_sample =
        \\{"architectures":["DFlash2DraftModel"],"attention_bias":false,"is_causal":false,"head_dim":128,
        \\"hidden_size":5632,"intermediate_size":22528,"num_attention_heads":44,"num_hidden_layers":5,
        \\"num_key_value_heads":4,"num_target_layers":52,"rms_norm_eps":1e-6,"rope_theta":10000.0,
        \\"sliding_window":4096,"vocab_size":262144,"no_rope_layers":[4],
        \\"layer_types":["sliding_attention","sliding_attention","sliding_attention","sliding_attention","full_attention"],
        \\"dflash_config":{"block_size":16,"conv_group_size":16,"conv_kernel_size":4,"mask_token_id":999,
        \\"selector_rank":256,"selector_top_k":32,"tap_mode":"block_readout","target_layer_ids":[0,13,25,38,51]}}
    ;
    const fc = try parse(t.allocator, flash_sample, &flash_target);
    try t.expectEqual(@as(u32, 44), fc.heads);
    try t.expectEqual(@as(u32, 4), fc.kv_heads);
    try t.expectEqual(@as(u32, 2816), fc.dyn());
    try t.expect(fc.raw_wide_readout);
    try t.expectEqualSlices(u32, &.{ 0, 13, 25, 38, 51 }, fc.tapSlice());
}
