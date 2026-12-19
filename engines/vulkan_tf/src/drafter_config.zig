//! A DFlash2 drafter config.json: its geometry, target layers and selector settings.
const drafter = @import("drafter.zig");
const os = @import("os.zig");
const std = @import("std");
const max_block_size = drafter.max_block_size;
const max_target_layers = drafter.max_target_layers;

pub const DFlashConfig = struct {
    hidden_size: u32 = 5120,
    intermediate_size: u32 = 17408,
    num_layers: u32 = 5,
    num_heads: u32 = 32,
    num_kv_heads: u32 = 8,
    head_dim: u32 = 128,
    mask_token_id: u32 = 248070,
    window_size: u32 = 2048,
    conv_group: u32 = 16,
    selector_rank: u32 = 256,
    trained_block: u32 = 8,
    block_size: u32 = 16,
    rms_eps: f32 = 1e-6,
    rope_theta: f64 = 10_000_000.0,
    target_layer_ids: [max_target_layers]u32 = .{ 5, 19, 33, 47, 61, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 },
    num_target_layers: usize = 5,

    pub fn tapWidth(self: DFlashConfig) u32 {
        return self.hidden_size *| @as(u32, @intCast(self.num_target_layers));
    }

    pub fn dynWidth(self: DFlashConfig) u32 {
        return 4 *| (self.hidden_size / @max(self.conv_group, 1));
    }

    pub fn qWidth(self: DFlashConfig) u32 {
        return self.num_heads *| self.head_dim;
    }

    pub fn kvWidth(self: DFlashConfig) u32 {
        return self.num_kv_heads *| self.head_dim;
    }

    pub fn targetLayers(self: *const DFlashConfig) []const u32 {
        return self.target_layer_ids[0..self.num_target_layers];
    }

    /// Embedding rows, taps and LM head inputs all take the target's width, so the drafter must share it.
    pub fn checkTarget(self: DFlashConfig, target_hidden: usize) error{DrafterTargetMismatch}!void {
        if (self.hidden_size != target_hidden) return error.DrafterTargetMismatch;
    }

    pub fn load(a: std.mem.Allocator, drafter_dir: []const u8) !DFlashConfig {
        var cfg = DFlashConfig{};
        const path = try std.fs.path.join(a, &.{ drafter_dir, "config.json" });
        defer a.free(path);
        const bytes = os.mapFile(a, path) catch return cfg;
        defer os.unmapFile(bytes);

        const parsed = std.json.parseFromSlice(std.json.Value, a, bytes, .{}) catch return cfg;
        defer parsed.deinit();
        if (parsed.value != .object) return cfg;
        const root = parsed.value.object;

        cfg.hidden_size = getU32(root, "hidden_size", cfg.hidden_size);
        cfg.intermediate_size = getU32(root, "intermediate_size", cfg.intermediate_size);
        cfg.num_layers = getU32(root, "num_hidden_layers", cfg.num_layers);
        cfg.num_heads = getU32(root, "num_attention_heads", cfg.num_heads);
        cfg.num_kv_heads = getU32(root, "num_key_value_heads", cfg.num_kv_heads);
        cfg.head_dim = getU32(root, "head_dim", cfg.hidden_size / @max(cfg.num_heads, 1));
        cfg.mask_token_id = getU32(root, "mask_token_id", cfg.mask_token_id);
        cfg.window_size = getU32(root, "sliding_window", getU32(root, "window_size", cfg.window_size));
        cfg.block_size = @min(getU32(root, "block_size", cfg.block_size), @as(u32, max_block_size));
        cfg.rms_eps = getF32(root, "rms_norm_eps", cfg.rms_eps);
        cfg.rope_theta = getF64(root, "rope_theta", cfg.rope_theta);
        if (root.get("rope_parameters")) |rp_val| {
            if (rp_val == .object) {
                cfg.rope_theta = getF64(rp_val.object, "rope_theta", cfg.rope_theta);
            }
        }

        if (root.get("dflash_config")) |dc_val| {
            if (dc_val == .object) {
                const dc = dc_val.object;
                cfg.mask_token_id = getU32(dc, "mask_token_id", cfg.mask_token_id);
                cfg.block_size = @min(getU32(dc, "block_size", cfg.block_size), @as(u32, max_block_size));
                cfg.conv_group = getU32(dc, "conv_group_size", getU32(dc, "conv_group", cfg.conv_group));
                cfg.selector_rank = getU32(dc, "selector_rank", cfg.selector_rank);
                parseTargetLayers(dc, &cfg);
            }
        }
        parseTargetLayers(root, &cfg);
        cfg.trained_block = @min(getU32(root, "trained_block_size", cfg.block_size), cfg.block_size);
        // The tap ring takes `% window_size` and `win - 1`: a zero window divides by zero or underflows.
        if (cfg.window_size == 0) return error.InvalidConfig;
        // A block holds the pending token plus at least one mask slot: block_size < 2 leaves zero mask rows.
        if (cfg.block_size < 2) return error.InvalidConfig;
        // Norms and RoPE require finite positive rms_eps and rope_theta.
        if (!(std.math.isFinite(cfg.rms_eps) and cfg.rms_eps > 0.0)) return error.InvalidConfig;
        if (!(std.math.isFinite(cfg.rope_theta) and cfg.rope_theta > 0.0)) return error.InvalidConfig;
        return cfg;
    }
};

pub fn parseTargetLayers(obj: std.json.ObjectMap, cfg: *DFlashConfig) void {
    const val = obj.get("target_layer_ids") orelse return;
    if (val != .array or val.array.items.len == 0) return;
    const cnt = @min(val.array.items.len, max_target_layers);
    for (0..cnt) |i| {
        if (val.array.items[i] == .integer and val.array.items[i].integer >= 0) {
            cfg.target_layer_ids[i] = std.math.cast(u32, val.array.items[i].integer) orelse continue;
        }
    }
    cfg.num_target_layers = cnt;
}

pub fn getU32(obj: std.json.ObjectMap, key: []const u8, fallback: u32) u32 {
    const v = obj.get(key) orelse return fallback;
    return switch (v) {
        .integer => |i| if (i >= 0) std.math.cast(u32, i) orelse fallback else fallback,
        .float => |f| if (f >= 0 and f < 4294967296.0) @intFromFloat(f) else fallback,
        else => fallback,
    };
}

pub fn getF32(obj: std.json.ObjectMap, key: []const u8, fallback: f32) f32 {
    const v = obj.get(key) orelse return fallback;
    return switch (v) {
        .float => |f| @floatCast(f),
        .integer => |i| @floatFromInt(i),
        else => fallback,
    };
}

pub fn getF64(obj: std.json.ObjectMap, key: []const u8, fallback: f64) f64 {
    const v = obj.get(key) orelse return fallback;
    return switch (v) {
        .float => |f| f,
        .integer => |i| @floatFromInt(i),
        else => fallback,
    };
}

test "drafter config out-of-range numeric fields fall back instead of panicking" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    // getU32 refuses integers and floats that do not fit u32.
    const parsed = try std.json.parseFromSlice(std.json.Value, a, "{\"big_int\":5000000000,\"big_float\":1e30}", .{});
    defer parsed.deinit();
    try std.testing.expectEqual(@as(u32, 7), getU32(parsed.value.object, "big_int", 7));
    try std.testing.expectEqual(@as(u32, 7), getU32(parsed.value.object, "big_float", 7));

    // parseTargetLayers skips ids wider than u32.
    const tl_parsed = try std.json.parseFromSlice(std.json.Value, a, "{\"target_layer_ids\":[5,5000000000]}", .{});
    defer tl_parsed.deinit();
    var cfg = DFlashConfig{};
    parseTargetLayers(tl_parsed.value.object, &cfg);
    try std.testing.expectEqual(@as(usize, 2), cfg.num_target_layers);
    try std.testing.expectEqual(@as(u32, 5), cfg.target_layer_ids[0]);

    // Width products saturate instead of wrapping.
    var huge = DFlashConfig{ .hidden_size = std.math.maxInt(u32) };
    try std.testing.expectEqual(std.math.maxInt(u32), huge.tapWidth());
    huge.conv_group = 1;
    try std.testing.expectEqual(std.math.maxInt(u32), huge.dynWidth());
    huge.num_heads = std.math.maxInt(u32);
    try std.testing.expectEqual(std.math.maxInt(u32), huge.qWidth());

    // A crafted config.json loads with fallbacks, no panic.
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"hidden_size\":5000000000,\"target_layer_ids\":[5000000000]}" });
    const loaded = try DFlashConfig.load(a, dir);
    try std.testing.expectEqual((DFlashConfig{}).hidden_size, loaded.hidden_size);
}

test "drafter config refuses a zero ring window or block size before the drafter divides or underflows by it" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);

    // Each body sets one zero size that `% window_size`, `win - 1` or `block_size - 1` would trip on.
    const bad = [_][]const u8{
        "{\"sliding_window\":0}",
        "{\"window_size\":0}",
        "{\"block_size\":0}",
        "{\"block_size\":1}",
        "{\"dflash_config\":{\"block_size\":0}}",
        "{\"dflash_config\":{\"block_size\":1}}",
        "{\"sliding_window\":0.5,\"block_size\":16}",
    };
    for (bad) |body| {
        try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = body });
        try std.testing.expectError(error.InvalidConfig, DFlashConfig.load(a, dir));
    }

    // Valid sizes (window >= 1, block_size >= 2), and a null window that keeps the default, load as before.
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"sliding_window\":1,\"block_size\":2}" });
    const tiny = try DFlashConfig.load(a, dir);
    try std.testing.expectEqual(@as(u32, 1), tiny.window_size);
    try std.testing.expectEqual(@as(u32, 2), tiny.block_size);
    try std.testing.expectEqual(@as(u32, 2), tiny.trained_block);
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"sliding_window\":null,\"dflash_config\":{\"block_size\":16}}" });
    const usual = try DFlashConfig.load(a, dir);
    try std.testing.expectEqual((DFlashConfig{}).window_size, usual.window_size);
    try std.testing.expectEqual(@as(u32, 16), usual.block_size);
}

test "drafter config refuses normalization and rotary parameters that are not finite and positive" {
    const t = std.testing;
    const a = t.allocator;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);
    const bad = [_][]const u8{
        "{\"rms_norm_eps\":0}",
        "{\"rms_norm_eps\":-1}",
        "{\"rms_norm_eps\":1e100}",
        "{\"rope_theta\":0}",
        "{\"rope_theta\":-1}",
        "{\"rope_parameters\":{\"rope_theta\":-1}}",
    };
    for (bad) |body| {
        try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = body });
        try t.expectError(error.InvalidConfig, DFlashConfig.load(a, dir));
    }
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{}" });
    const defaults = try DFlashConfig.load(a, dir);
    try t.expectEqual((DFlashConfig{}).rms_eps, defaults.rms_eps);
    try t.expectEqual((DFlashConfig{}).rope_theta, defaults.rope_theta);
    const good = "{\"rms_norm_eps\":0.0001,\"rope_parameters\":{\"rope_theta\":10000}}";
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = good });
    const cfg = try DFlashConfig.load(a, dir);
    try t.expectEqual(@as(f32, 0.0001), cfg.rms_eps);
    try t.expectEqual(@as(f64, 10000.0), cfg.rope_theta);
}

test "drafter config refuses a target whose hidden width is not the drafter's" {
    const cfg = DFlashConfig{};
    try std.testing.expectError(error.DrafterTargetMismatch, cfg.checkTarget(4096));
    try std.testing.expectError(error.DrafterTargetMismatch, cfg.checkTarget(6144));
    try std.testing.expectError(error.DrafterTargetMismatch, cfg.checkTarget(@as(usize, cfg.hidden_size) << 32));
    try cfg.checkTarget(5120);
    const small = DFlashConfig{ .hidden_size = 2048 };
    try small.checkTarget(2048);
    try std.testing.expectError(error.DrafterTargetMismatch, small.checkTarget(5120));
}
