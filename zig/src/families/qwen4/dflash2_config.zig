//! Qwen4 DFlash2 drafter configuration parser, geometry constants, and FITQ path resolution.
const std = @import("std");
const cfg = @import("config.zig");

pub const layers_n: usize = 5;
pub const q_heads: usize = 16;
pub const kv_heads: usize = 2;
pub const head_dim: usize = 128;
pub const query_width: usize = q_heads * head_dim;
pub const kv_width: usize = kv_heads * head_dim;
pub const hidden_dim: usize = 2048;
pub const intermediate_dim: usize = 6144;
pub const conv_group_size: usize = 16;
pub const conv_groups: usize = hidden_dim / conv_group_size;
pub const dyn_width: usize = 2 * conv_groups * 2;
pub const block_size: usize = 8;
pub const max_depth: usize = block_size - 1;
pub const rank: usize = 256;
pub const top_k: usize = 16;
pub const taps_n: usize = 5;
pub const default_window: usize = 2048;
pub const attend_chunk_size: usize = 128;
pub const part_stride: usize = 132;
pub const max_attend_chunks: usize = (default_window + block_size + attend_chunk_size - 1) / attend_chunk_size;
pub const max_absorb_rows: usize = 16;

pub const default_draft_prior = [_]f64{ 0.88, 0.78, 0.68, 0.58, 0.48, 0.38, 0.30 };

pub const Config = struct {
    layers: u32 = layers_n,
    heads: u32 = q_heads,
    kv_heads: u32 = kv_heads,
    head_dim: u32 = head_dim,
    hidden: u32 = hidden_dim,
    ffn: u32 = intermediate_dim,
    vocab: u32 = 248320,
    window: u32 = default_window,
    block: u32 = block_size,
    mask: u32 = 248077,
    rank: u32 = rank,
    top_k: u32 = top_k,
    conv_group_size: u32 = conv_group_size,
    conv_kernel_size: u32 = 2,
    taps: [taps_n]u32 = .{ 19, 23, 27, 31, 35 },
    is_causal: bool = true,
    theta: f32 = 10000000.0,
    eps: f32 = 1e-6,
    softcap: f32 = 0.0,
    output_multiplier: f32 = 1.0,

    pub fn ring(c: *const Config) u32 {
        return std.mem.alignForward(u32, c.window + c.block, 128);
    }

    pub fn streamBytes(c: *const Config) usize {
        return @as(usize, c.layers) * 2 * @as(usize, c.ring()) * @as(usize, c.kv_heads) * @as(usize, c.head_dim) * 2;
    }

    pub fn parseValue(root_val: std.json.Value, target: *const cfg.Config) !Config {
        if (root_val != .object) return error.BadDFlash2Config;
        const root = root_val.object;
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
            fn optInt(o: std.json.ObjectMap, key: []const u8, fallback: u32) !u32 {
                const v = o.get(key) orelse return fallback;
                if (v == .null) return fallback;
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
            fn optFloat(o: std.json.ObjectMap, key: []const u8, fallback: f32) !f32 {
                const v = o.get(key) orelse return fallback;
                return switch (v) {
                    .null => fallback,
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

        const is_causal: bool = if (root.get("is_causal")) |cv| switch (cv) {
            .bool => |b| b,
            else => return error.BadDFlash2Config,
        } else true;

        var c: Config = .{
            .layers = try read.int(root, "num_hidden_layers"),
            .heads = try read.int(root, "num_attention_heads"),
            .kv_heads = try read.int(root, "num_key_value_heads"),
            .head_dim = try read.optInt(root, "head_dim", head_dim),
            .hidden = try read.int(root, "hidden_size"),
            .ffn = try read.int(root, "intermediate_size"),
            .vocab = try read.int(root, "vocab_size"),
            .window = try read.optInt(root, "sliding_window", default_window),
            .block = try read.optInt(dc, "block_size", try read.optInt(root, "block_size", block_size)),
            .mask = try read.int(dc, "mask_token_id"),
            .rank = try read.int(dc, "selector_rank"),
            .top_k = try read.int(dc, "selector_top_k"),
            .conv_group_size = try read.int(dc, "conv_group_size"),
            .conv_kernel_size = try read.optInt(dc, "conv_kernel_size", 2),
            .is_causal = is_causal,
            .theta = theta,
            .eps = try read.float(root, "rms_norm_eps"),
            .softcap = try read.optFloat(dc, "final_logit_softcapping", 0.0),
            .output_multiplier = try read.optFloat(dc, "output_multiplier", 1.0),
        };

        const ids = dc.get("target_layer_ids") orelse return error.BadDFlash2Config;
        if (ids != .array or ids.array.items.len != taps_n) return error.UnsupportedDFlash2Config;
        for (ids.array.items, 0..) |v, i| {
            if (v != .integer or v.integer < 0 or v.integer >= target.layers) return error.UnsupportedDFlash2Config;
            c.taps[i] = @intCast(v.integer);
            if (i > 0 and c.taps[i] <= c.taps[i - 1]) return error.UnsupportedDFlash2Config;
        }

        if (c.layers != layers_n or c.heads != q_heads or c.kv_heads != kv_heads or c.head_dim != head_dim)
            return error.UnsupportedDFlash2Config;
        if (c.hidden != hidden_dim or c.hidden != target.hidden or c.ffn != intermediate_dim)
            return error.UnsupportedDFlash2Config;
        if (c.vocab != target.vocab or c.mask >= c.vocab) return error.UnsupportedDFlash2Config;
        if (c.block != block_size or c.rank != rank or c.top_k != top_k) return error.UnsupportedDFlash2Config;
        if (c.conv_group_size != conv_group_size or c.conv_kernel_size != 2) return error.UnsupportedDFlash2Config;
        if (c.window == 0 or c.window > default_window) return error.UnsupportedDFlash2Config;
        if (c.output_multiplier != 1.0) return error.UnsupportedDFlash2Config;
        return c;
    }

    /// Parse config from a raw `config.json` document.
    pub fn parse(gpa: std.mem.Allocator, text: []const u8, target: *const cfg.Config) !Config {
        var doc = try std.json.parseFromSlice(std.json.Value, gpa, text, .{});
        defer doc.deinit();
        return parseValue(doc.value, target);
    }

    /// Parse config from a FITQ header JSON (`meta.drafter.source.config`).
    pub fn parseFitqHeader(gpa: std.mem.Allocator, header_text: []const u8, target: *const cfg.Config) !?Config {
        var doc = try std.json.parseFromSlice(std.json.Value, gpa, header_text, .{});
        defer doc.deinit();
        if (doc.value != .object) return null;
        const meta = doc.value.object.get("meta") orelse return null;
        if (meta != .object) return null;
        const dr = meta.object.get("drafter") orelse return null;
        if (dr != .object) return null;
        const src = dr.object.get("source") orelse return null;
        if (src != .object) return null;
        const cfg_val = src.object.get("config") orelse return null;
        return try parseValue(cfg_val, target);
    }
};

/// Resolve `--drafter <path>` to a `.fitq` file path (direct file, `drafter.fitq`, `model.fitq`, or unique `*.fitq`).
pub fn resolveFitqPath(gpa: std.mem.Allocator, io: std.Io, dir_or_file: []const u8) ![]u8 {
    if (std.mem.endsWith(u8, dir_or_file, ".fitq")) {
        std.Io.Dir.cwd().access(io, dir_or_file, .{}) catch return error.DrafterNotFound;
        return gpa.dupe(u8, dir_or_file);
    }
    var d = std.Io.Dir.cwd().openDir(io, dir_or_file, .{ .iterate = true }) catch return error.DrafterNotFound;
    defer d.close(io);
    for ([_][]const u8{ "drafter.fitq", "model.fitq" }) |name| {
        const exists = blk: {
            d.access(io, name, .{}) catch |err| switch (err) {
                error.FileNotFound => break :blk false,
                else => return err,
            };
            break :blk true;
        };
        if (exists) return std.fs.path.join(gpa, &.{ dir_or_file, name });
    }
    var found: ?[]u8 = null;
    errdefer if (found) |f| gpa.free(f);
    var it = d.iterate();
    while (try it.next(io)) |entry| {
        if (entry.kind != .file) continue;
        if (!std.mem.endsWith(u8, entry.name, ".fitq")) continue;
        if (found != null) return error.DrafterFolderAmbiguous;
        found = try std.fs.path.join(gpa, &.{ dir_or_file, entry.name });
    }
    return found orelse error.DrafterNotFound;
}

test "Qwen4 DFlash2 config parses embedded FITQ drafter config and rejects mismatches" {
    const t = std.testing;
    const a = t.allocator;
    var p: cfg.Problem = .{};
    var target = try cfg.parse(a, @embedFile("fixtures/tiny-dense.json"), &p);
    defer target.deinit();
    target.layers = 40;
    target.hidden = 2048;
    target.vocab = 248320;

    const sample_header =
        \\{
        \\  "meta": {
        \\    "drafter": {
        \\      "source": {
        \\        "config": {
        \\          "architectures": ["DFlash2DraftModel"],
        \\          "block_size": 8,
        \\          "head_dim": 128,
        \\          "hidden_size": 2048,
        \\          "intermediate_size": 6144,
        \\          "is_causal": true,
        \\          "num_attention_heads": 16,
        \\          "num_hidden_layers": 5,
        \\          "num_key_value_heads": 2,
        \\          "rms_norm_eps": 1e-6,
        \\          "rope_theta": 10000000,
        \\          "sliding_window": 2048,
        \\          "vocab_size": 248320,
        \\          "dflash_config": {
        \\            "block_size": 8,
        \\            "conv_group_size": 16,
        \\            "conv_kernel_size": 2,
        \\            "final_logit_softcapping": null,
        \\            "mask_token_id": 248077,
        \\            "output_multiplier": 1.0,
        \\            "selector_rank": 256,
        \\            "selector_top_k": 16,
        \\            "target_layer_ids": [19, 23, 27, 31, 35]
        \\          }
        \\        }
        \\      }
        \\    }
        \\  }
        \\}
    ;
    const parsed = (try Config.parseFitqHeader(a, sample_header, &target)).?;
    try t.expectEqual(@as(u32, 5), parsed.layers);
    try t.expectEqual(@as(u32, 16), parsed.heads);
    try t.expectEqual(@as(u32, 2), parsed.kv_heads);
    try t.expectEqual(@as(u32, 248077), parsed.mask);
    try t.expect(parsed.is_causal);
    try t.expectEqualSlices(u32, &.{ 19, 23, 27, 31, 35 }, &parsed.taps);
    try t.expectEqual(@as(u32, 2176), parsed.ring());
    try t.expectEqual(@as(usize, 5 * 2 * 2176 * 2 * 128 * 2), parsed.streamBytes());

    var bad_target = target;
    bad_target.hidden = 4096;
    try t.expectError(error.UnsupportedDFlash2Config, Config.parseFitqHeader(a, sample_header, &bad_target));

    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", a);
    defer a.free(dir);
    try t.expectError(error.DrafterNotFound, resolveFitqPath(a, t.io, dir));
    try tmp.dir.writeFile(t.io, .{ .sub_path = "a.fitq", .data = "x" });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "b.fitq", .data = "y" });
    try t.expectError(error.DrafterFolderAmbiguous, resolveFitqPath(a, t.io, dir));
    try tmp.dir.writeFile(t.io, .{ .sub_path = "drafter.fitq", .data = "z" });
    const resolved = try resolveFitqPath(a, t.io, dir);
    defer a.free(resolved);
    try t.expect(std.mem.endsWith(u8, resolved, "drafter.fitq"));
}
