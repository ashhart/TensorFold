//! Mistral 5 / Tekken v11/v15 `tekken.json` loader for engines/vulkan_tf.
const std = @import("std");
const tok_mod = @import("tokenizer.zig");
const Tokenizer = tok_mod.Tokenizer;
const SpecialToken = tok_mod.SpecialToken;

fn bytesToByteLevel(self: *const Tokenizer, a: std.mem.Allocator, raw_bytes: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    for (raw_bytes) |b| {
        const n = self.byte_to_len[b];
        try out.appendSlice(a, self.byte_to_u8[b][0..n]);
    }
    return out.toOwnedSlice(a);
}

/// Load Mistral 5 / Tekken v11/v15 `tekken.json` with BPE merges, byte tokens, and added-token index.
pub fn loadTekkenJson(a: std.mem.Allocator, raw: []const u8) !Tokenizer {
    const parsed = try std.json.parseFromSlice(std.json.Value, a, raw, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.InvalidTokenizer;
    const root = parsed.value.object;
    const cfg_obj = if (root.get("config")) |cv| (if (cv == .object) cv.object else null) else null;
    const num_special: usize = if (cfg_obj) |co| blk: {
        if (co.get("default_num_special_tokens")) |v| if (v == .integer and v.integer > 0) {
            break :blk std.math.cast(usize, v.integer) orelse return error.InvalidTokenizer;
        };
        break :blk 1000;
    } else 1000;
    var vocab_size: usize = if (cfg_obj) |co| blk: {
        if (co.get("default_vocab_size")) |v| if (v == .integer and v.integer > 0) {
            break :blk std.math.cast(usize, v.integer) orelse return error.InvalidTokenizer;
        };
        break :blk 131072;
    } else 131072;
    if (root.get("vocab")) |vv| if (vv == .array) {
        const min_vocab = std.math.add(usize, num_special, vv.array.items.len) catch return error.InvalidTokenizer;
        if (min_vocab > vocab_size) vocab_size = min_vocab;
    };
    if (num_special > Tokenizer.max_vocab_size or vocab_size > Tokenizer.max_vocab_size) return error.InvalidTokenizer;

    var self = Tokenizer{
        .a = a,
        .vocab_size = vocab_size,
        .id_to_bytes = try a.alloc([]u8, vocab_size),
        .piece_to_id = .empty,
        .merges = .empty,
        .specials = .empty,
        .chat_style = .mistral5,
        .is_metaspace = false,
        .add_prefix_space = false,
        .max_digit_run = 3,
    };
    for (self.id_to_bytes) |*slot| slot.* = &.{};
    errdefer self.deinit();
    self.initByteTables();

    if (root.get("special_tokens")) |sv| if (sv == .array) {
        for (sv.array.items) |item| {
            if (item != .object) continue;
            const rk = item.object.get("rank") orelse continue;
            const ts = item.object.get("token_str") orelse continue;
            if (rk != .integer or rk.integer < 0 or ts != .string) continue;
            const id = std.math.cast(usize, rk.integer) orelse continue;
            if (id >= vocab_size) continue;
            const owned_bytes = try a.dupe(u8, ts.string);
            if (self.id_to_bytes[id].len > 0) a.free(self.id_to_bytes[id]);
            self.id_to_bytes[id] = owned_bytes;
            if (std.mem.eql(u8, ts.string, "<s>")) self.bos_id = @intCast(id);
            if (std.mem.eql(u8, ts.string, "</s>")) self.eos_id = @intCast(id);
            if (std.mem.eql(u8, ts.string, "[THINK]")) self.has_think_token = true;
            if (ts.string.len > 0 and !std.mem.startsWith(u8, ts.string, "<SPECIAL_")) {
                const owned = try a.dupe(u8, ts.string);
                self.specials.append(a, .{ .content = owned, .id = @intCast(id) }) catch |err| {
                    a.free(owned);
                    return err;
                };
            }
        }
    };

    if (root.get("vocab")) |vv| if (vv == .array) {
        const dec = std.base64.standard.Decoder;
        for (vv.array.items) |item| {
            if (item != .object) continue;
            const rk = item.object.get("rank") orelse continue;
            const tb = item.object.get("token_bytes") orelse continue;
            if (rk != .integer or rk.integer < 0 or tb != .string) continue;
            const rel_id = std.math.cast(usize, rk.integer) orelse continue;
            const id = std.math.add(usize, num_special, rel_id) catch continue;
            if (id >= vocab_size) continue;
            const dlen = dec.calcSizeForSlice(tb.string) catch continue;
            const decoded = try a.alloc(u8, dlen);
            dec.decode(decoded, tb.string) catch {
                a.free(decoded);
                continue;
            };
            if (self.id_to_bytes[id].len > 0) a.free(self.id_to_bytes[id]);
            self.id_to_bytes[id] = decoded;
            const piece = try bytesToByteLevel(&self, a, decoded);
            if (!self.piece_to_id.contains(piece)) {
                self.piece_to_id.put(a, piece, @intCast(id)) catch |err| {
                    a.free(piece);
                    return err;
                };
            } else {
                a.free(piece);
            }
        }
    };

    try self.indexSpecials();
    for (0..256) |b| {
        const s = self.byte_to_u8[b][0..self.byte_to_len[b]];
        if (self.piece_to_id.get(s)) |id| self.byte_token_id[b] = id;
    }
    try buildTekkenMerges(&self, a, num_special);
    return self;
}

/// Populate Tekken BPE pair-merge ranks from vocab entries in tiktoken rank order.
fn buildTekkenMerges(self: *Tokenizer, a: std.mem.Allocator, num_special: usize) !void {
    var bl_buf: std.ArrayList(u8) = .empty;
    defer bl_buf.deinit(a);
    var bl_offs: std.ArrayList(usize) = .empty;
    defer bl_offs.deinit(a);

    const vocab_start = @min(num_special, self.vocab_size);
    for (vocab_start..self.vocab_size) |id| {
        const raw_bytes = self.id_to_bytes[id];
        if (raw_bytes.len < 2) continue;
        bl_buf.clearRetainingCapacity();
        bl_offs.clearRetainingCapacity();
        try bl_offs.ensureTotalCapacity(a, raw_bytes.len);
        for (raw_bytes) |b| {
            bl_offs.appendAssumeCapacity(bl_buf.items.len);
            const n = self.byte_to_len[b];
            try bl_buf.appendSlice(a, self.byte_to_u8[b][0..n]);
        }
        const bl_slice = bl_buf.items;
        if (self.piece_to_id.get(bl_slice) != @as(u32, @intCast(id))) continue;
        const rank: u32 = @intCast(id - num_special);
        for (1..raw_bytes.len) |split| {
            const cut = bl_offs.items[split];
            const lid = self.piece_to_id.get(bl_slice[0..cut]) orelse continue;
            const rid = self.piece_to_id.get(bl_slice[cut..]) orelse continue;
            const key: u64 = tok_mod.packPair(lid, rid);
            const gop = try self.merges.getOrPut(a, key);
            if (!gop.found_existing or rank < gop.value_ptr.*) gop.value_ptr.* = rank;
        }
    }
}
