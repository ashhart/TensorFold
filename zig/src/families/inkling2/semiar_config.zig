//! Semi-AR block-causal DFlash2: the public five-layer geometry and the config.json read before any weight upload.
const std = @import("std");
const config_fields = @import("config_fields");
const cf = config_fields.Family(error.UnsupportedSemiARConfig);

pub const architecture = "SemiARBlockCausalDFlash2";
pub const hidden: usize = 2304;
pub const layers_n: usize = 5;
pub const q_heads: usize = 32;
pub const kv_heads: usize = 8;
pub const head_dim: usize = 128;
pub const query_width: usize = q_heads * head_dim;
pub const kv_width: usize = kv_heads * head_dim;
pub const intermediate: usize = 6912;
pub const conv_kernel_size: usize = 2;
pub const conv_group_size: usize = 16;
pub const conv_projection: usize = 4 * (hidden / conv_group_size);
pub const window_size: usize = 2048;
pub const rank: usize = 256;
pub const top_k: usize = 16;
pub const padded_vocab: usize = 201024;
pub const valid_vocab: usize = 200058;
pub const mask: u32 = 200056;
pub const block_size: usize = 8;
pub const max_blocks: usize = 3;
pub const eps: f64 = 1e-6;
pub const theta: f64 = 10000.0;
pub const softcap: f64 = 30.0;
pub const taps = [_]u32{ 5, 23, 41, 48 };

pub const Error = error{
    OutOfMemory,
    NotSemiARConfig,
    SemiARArchitectureConflict,
    SemiARConfigConflict,
    UnsupportedSemiARConfig,
};

/// Beyond the geometry: the slot-zero selector bypass, the trained block count and a declared target depth.
pub const Config = struct {
    bypass_slot0_selector: bool = false,
    blocks: u8 = max_blocks,
    /// The target depth the file declares, when it declares one; the shared checks compare it with the target.
    target_layers: ?u32 = null,
};

pub const Named = enum { no, yes };

/// Whether `architecture` and `architectures[0]` name this drafter; two supplied copies that disagree are a conflict.
pub fn recognized(root: std.json.ObjectMap) Error!Named {
    const single: ?[]const u8 = if (root.get("architecture")) |v| (if (v == .string) v.string else null) else null;
    const listed: ?[]const u8 = if (root.get("architectures")) |v| blk: {
        if (v != .array or v.array.items.len == 0 or v.array.items[0] != .string) break :blk null;
        break :blk v.array.items[0].string;
    } else null;
    const here = std.mem.eql(u8, single orelse "", architecture);
    const there = std.mem.eql(u8, listed orelse "", architecture);
    if (here != there and single != null and listed != null) return error.SemiARArchitectureConflict;
    return if (here or there) .yes else .no;
}

/// Parses config.json: the public five-layer payload only, and a field the file gives twice must agree with itself.
pub fn parse(gpa: std.mem.Allocator, text: []const u8) Error!Config {
    var doc = std.json.parseFromSlice(std.json.Value, gpa, text, .{}) catch |err|
        return if (err == error.OutOfMemory) error.OutOfMemory else error.NotSemiARConfig;
    defer doc.deinit();
    if (doc.value != .object) return error.NotSemiARConfig;
    const root = doc.value.object;
    if (try recognized(root) != .yes) return error.NotSemiARConfig;
    const dc: std.json.ObjectMap = if (root.get("dflash_config")) |v| (if (v == .object) v.object else return error.UnsupportedSemiARConfig) else return error.UnsupportedSemiARConfig;
    if (root.get("architecture")) |v| {
        if (v != .string) return error.UnsupportedSemiARConfig;
    }
    if (root.get("architectures")) |v| {
        if (v != .array or v.array.items.len == 0 or v.array.items[0] != .string) return error.UnsupportedSemiARConfig;
    }
    var it = dc.iterator();
    while (it.next()) |kv| {
        if (root.get(kv.key_ptr.*)) |top| {
            if (!same(top, kv.value_ptr.*)) return error.SemiARConfigConflict;
        }
    }
    var c: Config = .{};
    if (try sharedInt(root, dc, "train_num_blocks")) |blocks| {
        if (blocks < 1 or blocks > max_blocks) return error.UnsupportedSemiARConfig;
        c.blocks = @intCast(blocks);
    }
    if (root.get("temet_v8_config")) |v8| {
        if (v8 != .object) return error.UnsupportedSemiARConfig;
        if (v8.object.get("bypass_slot0_selector")) |flag| {
            if (flag != .bool) return error.UnsupportedSemiARConfig;
            c.bypass_slot0_selector = flag.bool;
        }
    }
    if (try sharedInt(root, dc, "num_target_layers")) |depth| {
        if (depth == 0 or depth > std.math.maxInt(u32)) return error.UnsupportedSemiARConfig;
        c.target_layers = @intCast(depth);
    }
    try expectPlainRope(root);
    try expectInt(root, "hidden_size", hidden);
    try expectInt(root, "intermediate_size", intermediate);
    try expectInt(root, "num_hidden_layers", layers_n);
    try expectInt(root, "num_attention_heads", q_heads);
    try expectInt(root, "num_key_value_heads", kv_heads);
    try expectInt(root, "head_dim", head_dim);
    try expectInt(root, "sliding_window", window_size);
    try expectInt(root, "vocab_size", padded_vocab);
    try expectInt(root, "unpadded_vocab_size", valid_vocab);
    try expectShared(root, dc, "block_size", block_size);
    try expectShared(root, dc, "mini_block_size", block_size);
    try expectShared(root, dc, "mask_token_id", mask);
    try expectShared(root, dc, "conv_kernel_size", conv_kernel_size);
    try expectShared(root, dc, "conv_group_size", conv_group_size);
    try expectShared(root, dc, "selector_rank", rank);
    try expectShared(root, dc, "selector_top_k", top_k);
    try expectTaps(shared(root, dc, "target_layer_ids"));
    if (try sharedInt(root, dc, "input_encoder_width")) |width| {
        if (width != hidden * taps.len) return error.UnsupportedSemiARConfig;
    }
    try expectFfnDims(root);
    try expectNear(if (shared(root, dc, "final_logit_softcapping")) |v| try number(v) else null, softcap);
    try expectNear(try num(root, "rms_norm_eps"), eps);
    if (shared(root, dc, "selector_softcap_mode")) |mode| {
        if (mode != .string or !std.mem.eql(u8, mode.string, "after_correction")) return error.UnsupportedSemiARConfig;
    }
    const root_theta = try num(root, "rope_theta");
    const wrapped: ?f64 = if (root.get("rope_parameters")) |rp| blk: {
        if (rp != .object) return error.UnsupportedSemiARConfig;
        try expectPlainRope(rp.object);
        break :blk try num(rp.object, "rope_theta");
    } else null;
    for ([_]?f64{ root_theta, wrapped }) |value| if (value) |theta_value| try expectNear(theta_value, theta);
    if (root_theta == null and wrapped == null) return error.UnsupportedSemiARConfig;
    return c;
}

/// A JSON integer at `key`, or null when the file omits it; a present value that is not a non-negative one is refused.
fn int(o: std.json.ObjectMap, key: []const u8) Error!?i64 {
    return cf.maybeInt(i64, o, key, .refused, .{});
}

/// A JSON number at `key`, or null when the file omits it.
fn num(o: std.json.ObjectMap, key: []const u8) Error!?f64 {
    const out = (try cf.maybeFloat(o, key, .refused)) orelse return null;
    return if (std.math.isFinite(out)) out else error.UnsupportedSemiARConfig;
}

fn number(v: std.json.Value) Error!f64 {
    const out = try cf.float(v);
    return if (std.math.isFinite(out)) out else error.UnsupportedSemiARConfig;
}

/// A field the file may give at the root and under `dflash_config`; `parse` has already matched the two copies.
fn shared(root: std.json.ObjectMap, dc: std.json.ObjectMap, key: []const u8) ?std.json.Value {
    return root.get(key) orelse dc.get(key);
}

const max_json_depth: usize = 64;
const max_rope_depth: usize = 16;

/// Whether two JSON values are the same value, through arrays and objects.
fn same(a: std.json.Value, b: std.json.Value) bool {
    return sameDepth(a, b, 0);
}

fn sameDepth(a: std.json.Value, b: std.json.Value, depth: usize) bool {
    if (depth >= max_json_depth) return false;
    if (std.meta.activeTag(a) != std.meta.activeTag(b)) return false;
    return switch (a) {
        .integer => |x| x == b.integer,
        .float => |x| x == b.float,
        .number_string => |x| std.mem.eql(u8, x, b.number_string),
        .string => |x| std.mem.eql(u8, x, b.string),
        .bool => |x| x == b.bool,
        .null => true,
        .array => |x| blk: {
            if (x.items.len != b.array.items.len) break :blk false;
            for (x.items, b.array.items) |p, q| if (!sameDepth(p, q, depth + 1)) break :blk false;
            break :blk true;
        },
        .object => |x| blk: {
            if (x.count() != b.object.count()) break :blk false;
            var it = x.iterator();
            while (it.next()) |kv| {
                const other = b.object.get(kv.key_ptr.*) orelse break :blk false;
                if (!sameDepth(kv.value_ptr.*, other, depth + 1)) break :blk false;
            }
            break :blk true;
        },
    };
}

fn expectInt(o: std.json.ObjectMap, key: []const u8, want: anytype) Error!void {
    if (try int(o, key) != @as(i64, @intCast(want))) return error.UnsupportedSemiARConfig;
}

/// An integer the file may give at the root and under `dflash_config`, or null when neither does.
fn sharedInt(root: std.json.ObjectMap, dc: std.json.ObjectMap, key: []const u8) Error!?i64 {
    const v = shared(root, dc, key) orelse return null;
    if (v != .integer or v.integer < 0) return error.UnsupportedSemiARConfig;
    return v.integer;
}

fn expectShared(root: std.json.ObjectMap, dc: std.json.ObjectMap, key: []const u8, want: anytype) Error!void {
    if (try sharedInt(root, dc, key) != @as(i64, @intCast(want))) return error.UnsupportedSemiARConfig;
}

/// The RoPE the profile declares beside its theta: only the default, unscaled, full-width kind parses.
fn expectPlainRope(o: std.json.ObjectMap) Error!void {
    return expectPlainRopeDepth(o, 0);
}

fn expectPlainRopeDepth(o: std.json.ObjectMap, depth: usize) Error!void {
    if (depth >= max_rope_depth) return error.UnsupportedSemiARConfig;
    if (o.get("rope_scaling")) |v| {
        if (v != .null) {
            if (v != .object) return error.UnsupportedSemiARConfig;
            try expectPlainRopeDepth(v.object, depth + 1);
        }
    }
    if (o.get("rope_type") orelse o.get("type")) |v| {
        if (v != .string or !std.mem.eql(u8, v.string, "default")) return error.UnsupportedSemiARConfig;
    }
    for ([_][]const u8{ "factor", "partial_rotary_factor" }) |key| {
        const v = o.get(key) orelse continue;
        if (v != .null and try number(v) != 1.0) return error.UnsupportedSemiARConfig;
    }
    if (o.get("mrope_section")) |v| {
        if (v != .null) return error.UnsupportedSemiARConfig;
    }
    if (o.get("mrope_interleaved")) |v| {
        if (v != .bool or v.bool) return error.UnsupportedSemiARConfig;
    }
}

fn expectNear(got: ?f64, want: f64) Error!void {
    const value = got orelse return error.UnsupportedSemiARConfig;
    if (@abs(value - want) > 1e-6 * want) return error.UnsupportedSemiARConfig;
}

fn expectTaps(listed: ?std.json.Value) Error!void {
    const v = listed orelse return error.UnsupportedSemiARConfig;
    if (v != .array or v.array.items.len != taps.len) return error.UnsupportedSemiARConfig;
    for (v.array.items, taps) |item, want| {
        if (item != .integer or item.integer != want) return error.UnsupportedSemiARConfig;
    }
}

fn expectFfnDims(root: std.json.ObjectMap) Error!void {
    const v = root.get("ffn_dims") orelse return;
    if (v != .array or v.array.items.len != layers_n) return error.UnsupportedSemiARConfig;
    for (v.array.items) |item| {
        if (item != .integer or item.integer != intermediate) return error.UnsupportedSemiARConfig;
    }
}

test "semiar_config bounds recursion depth in same and expectPlainRope" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var node: std.json.Value = .{ .integer = 1 };
    for (0..max_json_depth + 4) |_| {
        var arr = std.json.Array.init(a);
        try arr.append(node);
        node = .{ .array = arr };
    }
    try std.testing.expect(!same(node, node));
    var rope_obj: std.json.ObjectMap = .empty;
    for (0..max_rope_depth + 2) |_| {
        var outer: std.json.ObjectMap = .empty;
        try outer.put(a, "rope_scaling", .{ .object = rope_obj });
        rope_obj = outer;
    }
    try std.testing.expectError(error.UnsupportedSemiARConfig, expectPlainRope(rope_obj));
}
