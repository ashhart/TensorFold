//! Validated config.json parser for NemoChonk-Nano-95B DFlash2DraftModel.
const std = @import("std");
const os = @import("os.zig");
const nc_cfg = @import("nemochonk_config.zig");

pub const global_window: u32 = 16384;
pub const max_layers: usize = 8;
pub const max_taps: usize = 8;
pub const head_dim: u32 = 128;
pub const max_block: u32 = 16;
pub const max_top_k: u32 = 32;
pub const max_rank: u32 = 256;
pub const key_block: u32 = 128;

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

    pub fn tapSlice(c: *const Config) []const u32 {
        return c.taps[0..c.tap_count];
    }

    pub fn slotOf(c: *const Config, block_idx: usize) ?u32 {
        for (c.taps[0..c.tap_count], 0..) |t, i| {
            if (t == block_idx) return @intCast(i);
        }
        return null;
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
        return std.mem.alignForward(u32, c.span(l) + c.block, key_block);
    }

    pub fn maxSpan(c: *const Config) u32 {
        var m: u32 = c.window;
        for (0..c.layers) |i| m = @max(m, c.span(i));
        return m;
    }

    pub fn maxKeyBlocks(c: *const Config) u32 {
        return (c.maxSpan() + c.block + key_block - 1) / key_block + 1;
    }
};

fn readU32(o: std.json.ObjectMap, k: []const u8) !u32 {
    const v = o.get(k) orelse return error.NotNemochonkDFlash2;
    if (v != .integer or v.integer < 0) return error.NotNemochonkDFlash2;
    return std.math.cast(u32, v.integer) orelse error.UnsupportedNemochonkDFlash2;
}

fn readF32(o: std.json.ObjectMap, k: []const u8) !f32 {
    const v = o.get(k) orelse return error.NotNemochonkDFlash2;
    return switch (v) {
        .integer => |i| @floatFromInt(i),
        .float => |f| @floatCast(f),
        else => error.NotNemochonkDFlash2,
    };
}

pub fn loadFromDir(a: std.mem.Allocator, dir: []const u8, target: *const nc_cfg.Config) !Config {
    const path = try std.fs.path.join(a, &.{ dir, "config.json" });
    defer a.free(path);
    const bytes = try os.readFileAlloc(a, path);
    defer a.free(bytes);

    var doc = try std.json.parseFromSlice(std.json.Value, a, bytes, .{});
    defer doc.deinit();
    if (doc.value != .object) return error.NotNemochonkDFlash2;
    const o = doc.value.object;
    const arch = o.get("architectures") orelse return error.NotNemochonkDFlash2;
    if (arch != .array or arch.array.items.len == 0 or arch.array.items[0] != .string or
        !std.mem.eql(u8, arch.array.items[0].string, "DFlash2DraftModel")) return error.NotNemochonkDFlash2;

    const d_val = o.get("dflash_config") orelse return error.NotNemochonkDFlash2;
    if (d_val != .object) return error.NotNemochonkDFlash2;
    const dc = d_val.object;

    var c = Config{};
    c.layers = try readU32(o, "num_hidden_layers");
    c.heads = try readU32(o, "num_attention_heads");
    c.kv_heads = try readU32(o, "num_key_value_heads");
    c.hidden = try readU32(o, "hidden_size");
    c.ffn = try readU32(o, "intermediate_size");
    c.vocab = readU32(o, "draft_vocab_size") catch try readU32(o, "vocab_size");
    c.window = readU32(o, "sliding_window") catch 4096;
    c.eps = readF32(o, "rms_norm_eps") catch 1e-6;
    c.theta = if (o.get("rope_parameters")) |rp| blk: {
        if (rp == .object) break :blk readF32(rp.object, "rope_theta") catch (readF32(o, "rope_theta") catch 10000.0);
        break :blk 10000.0;
    } else (readF32(o, "rope_theta") catch 10000.0);

    c.block = try readU32(dc, "block_size");
    c.mask = try readU32(dc, "mask_token_id");
    c.rank = try readU32(dc, "selector_rank");
    c.top = try readU32(dc, "selector_top_k");
    c.group = try readU32(dc, "conv_group_size");
    c.conv = try readU32(dc, "conv_kernel_size");
    if (dc.get("final_logit_softcapping")) |sc| {
        if (sc == .float) c.softcap = @floatCast(sc.float) else if (sc == .integer) c.softcap = @floatFromInt(sc.integer);
    }

    if (c.layers == 0 or c.layers > max_layers or c.block < 2 or c.block > max_block or
        c.hidden != target.hidden or c.vocab != target.vocab or c.top > max_top_k or c.rank > max_rank)
        return error.UnsupportedNemochonkDFlash2;

    if (dc.get("target_layer_ids")) |tids| {
        if (tids != .array or tids.array.items.len == 0 or tids.array.items.len > max_taps)
            return error.UnsupportedNemochonkDFlash2;
        c.tap_count = @intCast(tids.array.items.len);
        for (tids.array.items, 0..) |tv, i| {
            if (tv != .integer or tv.integer < 0 or tv.integer >= target.num_blocks)
                return error.UnsupportedNemochonkDFlash2;
            c.taps[i] = @intCast(tv.integer);
        }
    }

    c.global = @splat(false);
    if (o.get("layer_types")) |lt| {
        if (lt == .array) {
            for (lt.array.items, 0..) |lv, i| {
                if (i < c.layers and lv == .string and std.mem.eql(u8, lv.string, "full_attention")) {
                    c.global[i] = true;
                }
            }
        }
    }

    c.rope = @splat(true);
    if (o.get("no_rope_layers")) |nr| {
        if (nr == .array) {
            for (nr.array.items) |nv| {
                if (nv == .integer and nv.integer >= 0 and nv.integer < c.layers) {
                    c.rope[@intCast(nv.integer)] = false;
                }
            }
        }
    }
    return c;
}
