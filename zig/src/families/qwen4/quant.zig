//! Weight-only format declarations. Activations and caches remain BF16/FP32 in every mode.
const std = @import("std");
const f = @import("fields.zig");
const keys = @import("core").quant.keys;
pub const Format = enum { bf16, mlx4, mlx8, fp8, nvfp4 };
pub const Exl3Codebook = enum { inst3, mcg, mul1 };
pub const Recipe = struct { format: Format = .bf16, group: usize = 0 };
pub const Config = struct {
    block: f.Object = .empty,
    mode: enum { bf16, mlx, modelopt, fp8_block, exl3, utq } = .bf16,
    exl3_codebook: Exl3Codebook = .mul1,
    default: Recipe = .{},

    pub fn validateUsed(c: Config, projections: std.StringHashMapUnmanaged(void), p: *f.Problem) !void {
        if (c.mode == .bf16 or c.mode == .exl3 or c.mode == .fp8_block or c.mode == .utq) return;
        const block = if (c.mode == .modelopt) blk: {
            const v = c.block.get("quantized_layers") orelse return;
            break :blk try f.object(v, "quantized_layers", p);
        } else c.block;
        for (block.keys()) |name| {
            if (c.mode == .mlx and isMetadata(name)) continue;
            if (!hasCanonical(projections, name)) return p.reject(name);
        }
    }

    fn matchesSuffix(name: []const u8, suffix: []const u8) bool {
        if (std.mem.eql(u8, name, suffix)) return true;
        return name.len > suffix.len and name[name.len - suffix.len - 1] == '.' and std.mem.endsWith(u8, name, suffix);
    }

    pub fn of(c: Config, name: []const u8, p: *f.Problem) !Recipe {
        if (c.mode == .bf16 or c.mode == .utq) return .{};
        if (c.mode == .exl3) {
            if (c.default.format == .bf16) return .{};
            const wanted_exl3 = keys.canonical(name);
            // Keep token lookup table and tiny MoE router gates in BF16.
            if (matchesSuffix(wanted_exl3, "embed_tokens") or
                matchesSuffix(wanted_exl3, "mlp.gate") or
                matchesSuffix(wanted_exl3, "mlp.shared_expert_gate"))
                return .{};
            if (c.block.get("backbone_exclude")) |v| {
                if (v != .array) return p.reject("backbone_exclude");
                for (v.array.items) |item| {
                    if (item != .string) return p.reject("backbone_exclude");
                    const s = keys.canonical(item.string);
                    if (matchesSuffix(wanted_exl3, s)) return .{};
                }
            }
            return c.default;
        }
        const wanted = keys.canonical(name);
        if (c.mode == .fp8_block) {
            return if (try isExcluded(c.block, &.{ "modules_to_not_convert", "ignore", "exclude_modules" }, wanted, p)) .{} else c.default;
        }
        const block = if (c.mode == .modelopt and c.block.get("quantized_layers") != null)
            try f.object(c.block.get("quantized_layers").?, "quantized_layers", p)
        else
            c.block;
        var it = block.iterator();
        var found: ?Recipe = null;
        while (it.next()) |e| {
            if (!std.mem.eql(u8, keys.canonical(e.key_ptr.*), wanted)) continue;
            const recipe = if (c.mode == .mlx) blk: {
                const v = e.value_ptr.*;
                if (v == .bool) break :blk if (v.bool) c.default else Recipe{};
                const o = try f.object(v, e.key_ptr.*, p);
                break :blk if (o.count() == 0) Recipe{} else try mlx(o, 4, p);
            } else try perModule(try f.object(e.value_ptr.*, e.key_ptr.*, p), p);
            if (found) |prior| if (!std.meta.eql(prior, recipe)) return p.reject(e.key_ptr.*);
            found = recipe;
        }
        if (found) |recipe| return recipe;
        if (c.mode == .mlx or c.block.get("quantized_layers") != null) return c.default;
        if (try isExcluded(c.block, &.{ "ignore", "exclude_modules" }, wanted, p)) return .{};
        return c.default;
    }
};
fn isExcluded(block: f.Object, lists: []const []const u8, wanted: []const u8, p: *f.Problem) !bool {
    for (lists) |key| if (block.get(key)) |v| {
        if (v == .null) continue;
        if (v != .array) return p.reject(key);
        for (v.array.items) |item| {
            if (item != .string) return p.reject(key);
            const s = keys.canonical(item.string);
            if (std.mem.eql(u8, wanted, s) or (s.len > 0 and s[s.len - 1] == '*' and std.mem.startsWith(u8, wanted, s[0 .. s.len - 1]))) return true;
        }
    };
    return false;
}
fn mlx(o: f.Object, default_bits: ?usize, p: *f.Problem) !Recipe {
    const bits = if (o.get("bits") != null) try f.int(o, "bits", p) else default_bits orelse return p.reject("quantization.bits");
    if (bits != 4 and bits != 8) return p.reject("quantization.bits");
    const group = try f.natural(o, "group_size", 64, p);
    if (group != 32 and group != 64 and group != 128) return p.reject("quantization.group_size");
    if (o.get("mode")) |v| if (v != .null and !f.word(v, "") and !f.word(v, "affine")) return p.reject("quantization.mode");
    return .{ .format = if (bits == 4) .mlx4 else .mlx8, .group = group };
}
fn modelopt(o: f.Object, p: *f.Problem) !Recipe {
    if (o.get("weight_scale_encoding")) |v| if (!f.word(v, "raw")) return p.reject("weight_scale_encoding");

    const algo = o.get("quant_algo") orelse return p.reject("quant_algo");
    if (f.word(algo, "FP8")) {
        if (o.get("group_size")) |v| if (v != .null and (v != .integer or v.integer != 0)) return p.reject("group_size");
        return .{ .format = .fp8 };
    }
    if (f.word(algo, "NVFP4") or f.word(algo, "W4A16_NVFP4")) {
        const group = try f.natural(o, "group_size", 16, p);
        if (group != 16) return p.reject("quantization_config.group_size");
        return .{ .format = .nvfp4, .group = 16 };
    }
    return p.reject("quantization_config.quant_algo");
}
pub fn parse(root: f.Object, text: f.Object, p: *f.Problem) !Config {
    var block: ?f.Object = null;
    for ([_]f.Object{ root, text }) |source| {
        // When text and root are the same object, visit its declarations once.
        if (block != null and source.keys().ptr == root.keys().ptr) continue;
        for ([_][]const u8{ "quantization", "quantization_config" }) |key| if (source.get(key)) |v| {
            if (v == .null) continue;
            const o = try f.object(v, key, p);
            if (o.count() == 0) continue;
            if (block) |prior| {
                if (!equal(.{ .object = prior }, v)) return p.reject("quantization");
                continue;
            }
            block = o;
        };
    }
    const o = block orelse return .{};
    for ([_][]const u8{ "kv_cache_quant_algo", "activation_quantization", "activation_quant_algo" }) |key| if (o.get(key)) |v| {
        if (v != .null) return p.reject(key);
    };
    const method = o.get("quant_method");
    if (method != null and f.word(method.?, "utq")) {
        if (o.get("format")) |v| if (v != .null and !f.word(v, "utq.v1")) return p.reject("quantization_config.format");
        return .{ .mode = .utq };
    }
    if (method != null and f.word(method.?, "exl3")) {
        const cb = o.get("codebook") orelse return p.reject("quantization_config.codebook");
        const codebook: Exl3Codebook = if (f.word(cb, "mul1"))
            .mul1
        else if (f.word(cb, "mcg"))
            .mcg
        else if (f.word(cb, "inst3") or f.word(cb, "3inst"))
            .inst3
        else
            return p.reject("quantization_config.codebook");
        if (o.get("out_scales")) |v| if (v != .null and v != .bool and !f.word(v, "always") and !f.word(v, "auto") and !f.word(v, "never"))
            return p.reject("quantization_config.out_scales");
        var default: Recipe = .{};
        if (o.get("backbone_bits")) |bv| if (bv != .null) {
            const bb = try f.int(o, "backbone_bits", p);
            if (bb != 4 and bb != 8) return p.reject("backbone_bits");
            const bg = try f.natural(o, "backbone_group_size", 64, p);
            if (bg != 32 and bg != 64 and bg != 128) return p.reject("backbone_group_size");
            default = .{ .format = if (bb == 4) .mlx4 else .mlx8, .group = bg };
        };
        return .{ .block = o, .mode = .exl3, .exl3_codebook = codebook, .default = default };
    }
    if (method != null and f.word(method.?, "fp8")) {
        try f.known(o, &.{ "quant_method", "weight_block_size", "activation_scheme", "weight_per_tensor", "act_per_tensor", "modules_to_not_convert", "modules_to_convert", "fmt" }, p);
        try checkBlock128(o, p);
        if (o.get("activation_scheme")) |v| if (v != .null and !f.word(v, "dynamic")) return p.reject("quantization_config.activation_scheme");
        if (o.get("fmt")) |v| if (v != .null and !f.word(v, "e4m3")) return p.reject("quantization_config.fmt");
        for ([_][]const u8{ "weight_per_tensor", "act_per_tensor" }) |key| if (o.get(key)) |v| {
            if (v != .null and (v != .bool or v.bool)) return p.reject(key);
        };
        try checkStringLists(o, &.{ "modules_to_not_convert", "modules_to_convert" }, p);
        return .{ .block = o, .mode = .fp8_block, .default = .{ .format = .fp8, .group = 128 } };
    }
    if (method == null or f.word(method.?, "mlx") or f.word(method.?, "affine")) {
        const default = try mlx(o, null, p);
        return .{ .block = o, .mode = .mlx, .default = default };
    }
    if (!f.word(method.?, "modelopt")) return p.reject("quantization_config.quant_method");
    try f.known(o, &.{ "quant_method", "quant_algo", "quantized_layers", "group_size", "weight_scale_encoding", "kv_cache_quant_algo", "activation_quantization", "activation_quant_algo", "ignore", "exclude_modules", "config_groups", "producer" }, p);
    try checkStringLists(o, &.{ "ignore", "exclude_modules" }, p);
    if (o.get("producer")) |v| if (v != .null and v != .object) return p.reject("quantization_config.producer");
    if (o.get("config_groups")) |v| if (v != .null) {
        const groups = try f.object(v, "quantization_config.config_groups", p);
        for (groups.values()) |group| if (group != .object) return p.reject("quantization_config.config_groups");
    };

    const algo = o.get("quant_algo") orelse return p.reject("quantization_config.quant_algo");
    if (f.word(algo, "MIXED_PRECISION")) {
        const layers = try f.object(o.get("quantized_layers") orelse return p.reject("quantized_layers"), "quantized_layers", p);
        var it = layers.iterator();
        while (it.next()) |e| _ = try perModule(try f.object(e.value_ptr.*, e.key_ptr.*, p), p);
        return .{ .block = o, .mode = .modelopt };
    }
    return .{ .block = o, .mode = .modelopt, .default = try modelopt(o, p) };
}

fn checkBlock128(o: f.Object, p: *f.Problem) !void {
    const v = o.get("weight_block_size") orelse return p.reject("quantization_config.weight_block_size");
    if (v != .array or v.array.items.len != 2) return p.reject("quantization_config.weight_block_size");
    for (v.array.items) |item| if (item != .integer or item.integer != 128) return p.reject("quantization_config.weight_block_size");
}

fn checkStringLists(o: f.Object, lists: []const []const u8, p: *f.Problem) !void {
    for (lists) |key| if (o.get(key)) |v| {
        if (v == .null) continue;
        if (v != .array) return p.reject(key);
        for (v.array.items) |item| if (item != .string) return p.reject(key);
    };
}

fn perModule(o: f.Object, p: *f.Problem) !Recipe {
    try f.known(o, &.{ "quant_algo", "group_size", "weight_scale_encoding" }, p);
    return modelopt(o, p);
}

fn equal(a: std.json.Value, b: std.json.Value) bool {
    if (std.meta.activeTag(a) != std.meta.activeTag(b)) return false;
    return switch (a) {
        .null => true,
        .bool => |v| v == b.bool,
        .integer => |v| v == b.integer,
        .float => |v| v == b.float,
        .string => |v| std.mem.eql(u8, v, b.string),
        .number_string => |v| std.mem.eql(u8, v, b.number_string),
        .array => |v| blk: {
            if (v.items.len != b.array.items.len) break :blk false;
            for (v.items, b.array.items) |left, right| if (!equal(left, right)) break :blk false;
            break :blk true;
        },
        .object => |v| blk: {
            if (v.count() != b.object.count()) break :blk false;
            for (v.keys(), v.values()) |key, value| {
                if (!equal(value, b.object.get(key) orelse break :blk false)) break :blk false;
            }
            break :blk true;
        },
    };
}

fn isMetadata(name: []const u8) bool {
    for ([_][]const u8{ "bits", "group_size", "mode", "quant_method" }) |metadata|
        if (std.mem.eql(u8, name, metadata)) return true;
    return false;
}
fn hasCanonical(projections: std.StringHashMapUnmanaged(void), name: []const u8) bool {
    var it = projections.keyIterator();
    while (it.next()) |known| if (std.mem.eql(u8, keys.canonical(name), keys.canonical(known.*))) return true;
    return false;
}
