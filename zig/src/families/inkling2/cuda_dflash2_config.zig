//! Supported Inkling2 Mini DFlash2 checkpoint layouts accepted by the CUDA drafter.
const std = @import("std");
const dm = @import("core").draft_metadata;
const drafter_meta = @import("drafter_metadata.zig");
const target_config = @import("config.zig");
const engine = @import("loop_engine.zig");

pub const hidden = 2304;
pub const layers_n = 5;
pub const max_layers = 8;
pub const q_heads = 32;
pub const kv_heads = 8;
pub const head_dim = 128;
pub const query_width = q_heads * head_dim;
pub const kv_width = kv_heads * head_dim;
pub const intermediate = 6912;
pub const conv_group_size = 16;
pub const conv_groups = hidden / conv_group_size;
pub const dyn_width = 2 * conv_groups * 2;
pub const block_size = 8;
pub const max_block_size = 16;
pub const rank = 256;
pub const top_k = 16;
pub const window_size = 2048;
pub const ring_size = std.mem.alignForward(usize, window_size + max_block_size, 128);
pub const padded_vocab = 201024;
pub const valid_vocab = 200058;
pub const taps_n = 4;

pub const Config = struct {
    layers: u32 = layers_n,
    heads: u32 = q_heads,
    kv_heads: u32 = kv_heads,
    hidden: u32 = hidden,
    ffn: u32 = intermediate,
    window: u32 = window_size,
    block: u32 = block_size,
    mask: u32 = 200056,
    rank: u32 = rank,
    top_k: u32 = top_k,
    conv_group_size: u32 = conv_group_size,
    taps: [taps_n]u32 = engine.tap_layers,
    theta: f32 = 10000.0,
    eps: f32 = 1e-6,
    softcap: f32 = 30.0,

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
        };
        const theta: f32 = if (root.get("rope_parameters")) |rp| blk: {
            if (rp != .object) return error.BadDFlash2Config;
            break :blk try read.float(rp.object, "rope_theta");
        } else try read.float(root, "rope_theta");
        const mode = dc.get("selector_softcap_mode") orelse return error.BadDFlash2Config;
        if (mode != .string or !std.mem.eql(u8, mode.string, "after_correction")) return error.UnsupportedDFlash2Config;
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
            .softcap = try read.float(dc, "final_logit_softcapping"),
        };
        const taps_v = dc.get("target_layer_ids") orelse return error.BadDFlash2Config;
        if (taps_v != .array or taps_v.array.items.len != taps_n) return error.UnsupportedDFlash2Config;
        for (taps_v.array.items, &c.taps) |item, *dst| {
            if (item != .integer or item.integer < 0 or item.integer > std.math.maxInt(u32)) return error.BadDFlash2Config;
            dst.* = @intCast(item.integer);
        }
        if ((try read.int(root, "head_dim")) != head_dim or
            (try read.int(root, "vocab_size")) != padded_vocab or
            (try read.int(dc, "conv_kernel_size")) != 2 or
            c.layers == 0 or c.layers > max_layers or c.heads != q_heads or c.kv_heads != kv_heads or
            c.hidden != hidden or c.ffn != intermediate or c.window != window_size or
            c.block < 2 or c.block > max_block_size or c.rank != rank or c.top_k != top_k or
            c.conv_group_size != conv_group_size or c.mask >= padded_vocab or
            !std.mem.eql(u32, &c.taps, &engine.tap_layers)) return error.UnsupportedDFlash2Config;
        return c;
    }
};

pub fn isDFlash2Dir(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) bool {
    if (std.mem.endsWith(u8, dir, ".safetensors")) return false;
    const path = std.fs.path.join(gpa, &.{ dir, "config.json" }) catch return false;
    defer gpa.free(path);
    const bytes = std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(64 << 20)) catch return false;
    defer gpa.free(bytes);
    const c = Config.parse(gpa, bytes) catch return false;
    _ = c;
    return true;
}

pub fn readConfigForTarget(
    gpa: std.mem.Allocator,
    io: std.Io,
    target_dir: ?[]const u8,
    dir: []const u8,
    target: *const target_config.Config,
    diag: ?*dm.Diagnostic,
) !Config {
    const path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
    defer gpa.free(path);
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(64 << 20));
    defer gpa.free(bytes);
    _ = try drafter_meta.validateDFlash2Json(gpa, io, target, target_dir, dir, bytes, diag);
    const c = try Config.parse(gpa, bytes);
    if (target.text.hidden != hidden or target.text.visitCount() != 48 or target.text.vocab != padded_vocab or target.text.unpadded_vocab != valid_vocab)
        return error.DFlash2TargetMismatch;
    const mtp = target.mtp orelse return error.DFlash2TargetMismatch;
    if (mtp.taps_n != taps_n or !std.mem.eql(u32, mtp.taps[0..mtp.taps_n], &c.taps)) return error.DFlash2TargetMismatch;
    return c;
}

pub fn readConfig(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, target: *const target_config.Config) !Config {
    return readConfigForTarget(gpa, io, null, dir, target, null);
}

const valid =
    \\{"architectures":["DFlash2DraftModel"],"head_dim":128,"hidden_size":2304,"intermediate_size":6912,
    \\"num_attention_heads":32,"num_hidden_layers":5,"num_key_value_heads":8,"rms_norm_eps":1e-6,
    \\"rope_parameters":{"rope_theta":10000.0},"sliding_window":2048,"vocab_size":201024,
    \\"dflash_config":{"block_size":8,"conv_group_size":16,"conv_kernel_size":2,"final_logit_softcapping":30.0,
    \\"mask_token_id":200056,"selector_rank":256,"selector_softcap_mode":"after_correction","selector_top_k":16,
    \\"target_layer_ids":[5,23,41,48]}}
;

test "CUDA DFlash2 config accepts served block_size (2..16) and layers (1..8) and refuses out-of-range" {
    const a = std.testing.allocator;
    const c = try Config.parse(a, valid);
    try std.testing.expectEqual(@as(u32, block_size), c.block);
    try std.testing.expectEqual(@as(u32, layers_n), c.layers);
    try std.testing.expectEqual(engine.tap_layers, c.taps);
    try std.testing.expectEqual(@as(u32, 200056), c.mask);

    const b16 = try std.mem.replaceOwned(u8, a, valid, "\"block_size\":8", "\"block_size\":16");
    defer a.free(b16);
    try std.testing.expectEqual(@as(u32, 16), (try Config.parse(a, b16)).block);

    const l8 = try std.mem.replaceOwned(u8, a, b16, "\"num_hidden_layers\":5", "\"num_hidden_layers\":8");
    defer a.free(l8);
    const c8 = try Config.parse(a, l8);
    try std.testing.expectEqual(@as(u32, 8), c8.layers);
    try std.testing.expectEqual(@as(u32, 16), c8.block);

    for ([_][2][]const u8{
        .{ "\"block_size\":8", "\"block_size\":1" },
        .{ "\"block_size\":8", "\"block_size\":17" },
        .{ "\"num_hidden_layers\":5", "\"num_hidden_layers\":9" },
    }) |pair| {
        const bad = try std.mem.replaceOwned(u8, a, valid, pair[0], pair[1]);
        defer a.free(bad);
        try std.testing.expectError(error.UnsupportedDFlash2Config, Config.parse(a, bad));
    }

    const other = try std.mem.replaceOwned(u8, a, valid, "\"architectures\":[\"DFlash2DraftModel\"]", "\"architectures\":[\"OtherDraftModel\"]");
    defer a.free(other);
    try std.testing.expectError(error.NotDFlash2Config, Config.parse(a, other));
}

test "CUDA DFlash2 target compatibility counts scheduled visits, not physical layers" {
    var why: target_config.Why = .{};
    const target = try target_config.parse(std.testing.allocator, @import("config_test.zig").mini, &why);
    try std.testing.expectEqual(@as(u32, 24), target.text.layers);
    try std.testing.expectEqual(@as(u32, 48), target.text.visitCount());
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "config.json", .data = valid });
    const dir = try std.fmt.allocPrint(std.testing.allocator, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer std.testing.allocator.free(dir);
    const c = try readConfig(std.testing.allocator, std.testing.io, dir, &target);
    try std.testing.expectEqual(engine.tap_layers, c.taps);

    var target_tmp = std.testing.tmpDir(.{});
    defer target_tmp.cleanup();
    try target_tmp.dir.writeFile(std.testing.io, .{ .sub_path = "tokenizer.json", .data = "{\"vocab\":{\"a\":0}}" });
    const target_dir = try std.fmt.allocPrint(std.testing.allocator, ".zig-cache/tmp/{s}", .{target_tmp.sub_path});
    defer std.testing.allocator.free(target_dir);
    var diag: dm.Diagnostic = .{};
    const borrowed = try readConfigForTarget(std.testing.allocator, std.testing.io, target_dir, dir, &target, &diag);
    try std.testing.expectEqual(engine.tap_layers, borrowed.taps);

    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "tokenizer.json", .data = "{\"vocab\":{\"other\":0}}" });
    try std.testing.expectError(error.TokenizerIdentityMismatch, readConfigForTarget(std.testing.allocator, std.testing.io, target_dir, dir, &target, &diag));
    try std.testing.expect(diag.len > 0);

    try tmp.dir.deleteFile(std.testing.io, "tokenizer.json");
    try tmp.dir.createDirPath(std.testing.io, "tokenizer.json");
    try std.testing.expectError(error.TokenizerReadFailed, readConfigForTarget(std.testing.allocator, std.testing.io, target_dir, dir, &target, &diag));
    try tmp.dir.deleteDir(std.testing.io, "tokenizer.json");

    const bad_hidden = try std.mem.replaceOwned(u8, std.testing.allocator, valid, "\"hidden_size\":2304", "\"hidden_size\":4096");
    defer std.testing.allocator.free(bad_hidden);
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "config.json", .data = bad_hidden });
    try std.testing.expectError(error.HiddenSizeMismatch, readConfigForTarget(std.testing.allocator, std.testing.io, target_dir, dir, &target, &diag));
    try std.testing.expect(diag.len > 0);

    // Unsupported rotary declarations (partial rotary, M-RoPE, non-default scaling) fail closed before weights.
    for ([_]struct { repl: []const u8, err: anyerror }{
        .{ .repl = "\"rope_theta\":10000.0,\"partial_rotary_factor\":0.5", .err = error.RopeScalingMismatch },
        .{ .repl = "\"rope_theta\":10000.0,\"mrope_section\":[24,20,20]", .err = error.MropeSectionMismatch },
        .{ .repl = "\"rope_theta\":10000.0,\"rope_type\":\"linear\",\"factor\":2.0", .err = error.RopeScalingMismatch },
    }) |case| {
        const bad_rot = try std.mem.replaceOwned(u8, std.testing.allocator, valid, "\"rope_theta\":10000.0", case.repl);
        defer std.testing.allocator.free(bad_rot);
        try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "config.json", .data = bad_rot });
        try std.testing.expectError(case.err, readConfigForTarget(std.testing.allocator, std.testing.io, target_dir, dir, &target, &diag));
        try std.testing.expect(diag.len > 0);
    }

    // Canonical full-width explicit RoPE declaration remains accepted.
    const full_rot = try std.mem.replaceOwned(u8, std.testing.allocator, valid, "\"rope_theta\":10000.0", "\"rope_theta\":10000.0,\"rope_type\":\"default\",\"factor\":1.0,\"partial_rotary_factor\":1.0");
    defer std.testing.allocator.free(full_rot);
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "config.json", .data = full_rot });
    _ = try readConfigForTarget(std.testing.allocator, std.testing.io, target_dir, dir, &target, &diag);
}
