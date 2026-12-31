//! Ling-3.2-flash and LLaDA3 vision/block-diffusion config helpers for ling/config.zig.
const std = @import("std");
const config = @import("config.zig");

/// The 3D rope for images and video; text takes one position in all three sections, which is the plain rope.
pub fn mropeSection(o: std.json.ObjectMap, c: *const config.Config, why: *config.Why) !void {
    const v = o.get("mrope_section") orelse return;
    if (v == .null) return;
    const pairs = c.rope_dim / 2;
    var sum: i64 = 0;
    const ok = v == .array and v.array.items.len == 3 and for (v.array.items) |x| {
        if (x != .integer or x.integer < 0 or x.integer > pairs) break false;
        sum += x.integer;
    } else true;
    if (!ok or sum != pairs) {
        why.set("mrope_section must be three sections over the {d} rope column pairs", .{pairs});
        return error.RopeScaling;
    }
}

fn optInt(o: std.json.ObjectMap, key: []const u8, why: *config.Why) !?u32 {
    const v = o.get(key) orelse return null;
    if (v == .null) return null;
    if (v != .integer or v.integer < 0 or v.integer > std.math.maxInt(u32)) {
        why.set("config.json's {s} is not a whole number", .{key});
        return error.BadConfig;
    }
    return @intCast(v.integer);
}

/// Parse LLaDA3 metadata: valid_vocab_size, mask_token_id, block_size, RoPE layout, and self-spec heads.
pub fn parseLlada3(root: std.json.ObjectMap, o: std.json.ObjectMap, c: *config.Config, why: *config.Why) !void {
    if (o.get("llada3_mla_rope_semantics")) |rs| if (rs != .null) {
        if (rs != .object) {
            why.set("llada3_mla_rope_semantics must be a JSON object", .{});
            return error.MlaGeometry;
        }
        if (rs.object.get("projection_layout")) |pl| {
            if (pl != .string or !std.mem.eql(u8, pl.string, "pair_interleaved")) {
                why.set("llada3_mla_rope_semantics.projection_layout must be \"pair_interleaved\"", .{});
                return error.MlaGeometry;
            }
        }
    };
    if (o.get("llada3_config")) |lc_val| if (lc_val != .null) {
        if (lc_val != .object) {
            why.set("llada3_config must be a JSON object", .{});
            return error.BadConfig;
        }
        const lc = lc_val.object;
        if (try optInt(lc, "block_size", why)) |bs| {
            if (bs == 0) {
                why.set("llada3_config.block_size must be positive", .{});
                return error.BadConfig;
            }
            c.llada3_block_size = bs;
        }
        if (try optInt(lc, "mask_token_id", why)) |mt| {
            if (mt >= c.vocab) {
                why.set("llada3_config.mask_token_id {d} is past vocab_size {d}", .{ mt, c.vocab });
                return error.BadConfig;
            }
            c.llada3_mask_token = mt;
        }
        if (try optInt(lc, "valid_vocab_size", why)) |vv| {
            if (vv == 0 or vv > c.vocab) {
                why.set("llada3_config.valid_vocab_size {d} must be in 1..{d}", .{ vv, c.vocab });
                return error.BadConfig;
            }
            c.llada3_valid_vocab = vv;
        }
    };
    if (c.llada3_mask_token == null) {
        if (try optInt(o, "mask_token_id", why)) |mt| {
            if (mt >= c.vocab) {
                why.set("mask_token_id {d} is past vocab_size {d}", .{ mt, c.vocab });
                return error.BadConfig;
            }
            c.llada3_mask_token = mt;
        }
    }
    if (root.get("soldiff_config")) |sc| if (sc == .object) {
        c.has_soldiff = true;
    };
    if (root.get("correction_head_config")) |cc| if (cc == .object) {
        c.has_correction_head = true;
    };
}
