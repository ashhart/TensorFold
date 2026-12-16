//! Inkling 2 Mini Base variant EOS parsing and the vision and stop policies; Metal admission is metal/admission.zig.
const std = @import("std");
const config = @import("config.zig");

pub const base_eos_token: u32 = 199999;
pub const instruct_eos_token: u32 = 200006;
pub const max_eos: usize = 4;

pub const EosList = struct {
    ids: [max_eos]u32 = @splat(0),
    len: u8 = 0,
    primary: u32 = 0,

    pub fn slice(self: *const EosList) []const u32 {
        return self.ids[0..self.len];
    }
};

fn parseOneEos(v: std.json.Value, vocab: u32, why: *config.Why) !u32 {
    if (v != .integer or v.integer <= 0 or v.integer > std.math.maxInt(u32)) {
        why.set("config.json's eos_token_id is not a positive whole number", .{});
        return error.BadConfig;
    }
    const id: u32 = @intCast(v.integer);
    if (id >= vocab) {
        why.set("eos_token_id is not a token of the {d}-token vocabulary", .{vocab});
        return error.BadConfig;
    }
    return id;
}

/// Parses scalar or array eos_token_id from root or text_config, deduplicated in order.
pub fn parseEos(
    root: std.json.ObjectMap,
    text_obj: std.json.ObjectMap,
    vocab: u32,
    why: *config.Why,
) !EosList {
    const val = root.get("eos_token_id") orelse text_obj.get("eos_token_id") orelse {
        why.set("config.json has no eos_token_id", .{});
        return error.BadConfig;
    };
    var out: EosList = .{};
    switch (val) {
        .integer => {
            const id = try parseOneEos(val, vocab, why);
            out.ids[0] = id;
            out.len = 1;
            out.primary = id;
            return out;
        },
        .array => |arr| {
            if (arr.items.len == 0 or arr.items.len > max_eos) {
                why.set("config.json's eos_token_id array must hold 1 to {d} tokens", .{max_eos});
                return error.BadConfig;
            }
            for (arr.items) |item| {
                const id = try parseOneEos(item, vocab, why);
                if (std.mem.indexOfScalar(u32, out.ids[0..out.len], id) == null) {
                    out.ids[out.len] = id;
                    out.len += 1;
                }
            }
            out.primary = out.ids[0];
            return out;
        },
        else => {
            why.set("config.json's eos_token_id must be a positive integer or array of integers", .{});
            return error.BadConfig;
        },
    }
}

pub const vision_text_only_refusal =
    "inkling2_loop: --vision requires a checkpoint with vision_config; this text-only Base checkpoint has no vision tower";

/// Refuses --vision cleanly when a Base checkpoint has no vision tower.
pub fn visionAdmissionRefusal(c: *const config.Config, want_vision: bool) ?[]const u8 {
    if (want_vision and !c.has_vision) return vision_text_only_refusal;
    return null;
}

/// A model of the stop policy for tests; served EOS ids come from HfText's shared resolver, not from here.
pub fn shouldStopOnToken(c: *const config.Config, tok: u32, chat_end_token: ?u32, coerce_chat_end: bool) bool {
    if (std.mem.indexOfScalar(u32, c.eosSlice(), tok) != null) return true;
    if (chat_end_token) |end_id| {
        if ((c.variant == .instruct or coerce_chat_end) and tok == end_id) return true;
    }
    return false;
}
