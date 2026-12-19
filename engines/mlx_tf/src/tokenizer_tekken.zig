//! Mistral 5 / Tekken v11/v15 `tekken.json` loader for engines/mlx_tf.
const std = @import("std");
const st = @import("safetensors.zig");
const tok_mod = @import("tokenizer.zig");
const special_idx = @import("tokenizer_special.zig");
const Tokenizer = tok_mod.Tokenizer;
const SpecialToken = tok_mod.SpecialToken;

/// Fallback loader used when a model directory ships `tekken.json` instead of `tokenizer.json`.
pub fn loadFallback(a: std.mem.Allocator, model_dir: []const u8, orig_err: anyerror) !Tokenizer {
    const tek_path = try std.fs.path.join(a, &.{ model_dir, "tekken.json" });
    defer a.free(tek_path);
    const tek_raw = st.mapFile(a, tek_path) catch return orig_err;
    defer st.unmapFile(tek_raw);
    return loadTekkenJson(a, tek_raw);
}

/// Look up a special token ID by exact literal string.
pub fn specialId(self: *const Tokenizer, name: []const u8) ?u32 {
    for (self.specials.items) |sp| {
        if (std.mem.eql(u8, sp.content, name)) return sp.id;
    }
    return null;
}

fn bytesToByteLevel(self: *const Tokenizer, a: std.mem.Allocator, raw_bytes: []const u8) ![]u8 {
    var total: usize = 0;
    for (raw_bytes) |b| total += self.byte_to_len[b];
    const out = try a.alloc(u8, total);
    var w: usize = 0;
    for (raw_bytes) |b| {
        const n = self.byte_to_len[b];
        @memcpy(out[w..][0..n], self.byte_to_u8[b][0..n]);
        w += n;
    }
    return out;
}

/// Load Mistral 5 / Tekken v11/v15 `tekken.json` with base64 vocab, special tokens, and dynamic sizes.
pub fn loadTekkenJson(a: std.mem.Allocator, raw: []const u8) !Tokenizer {
    const parsed = try std.json.parseFromSlice(std.json.Value, a, raw, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.InvalidTokenizer;
    const root = parsed.value.object;
    const cfg_obj = if (root.get("config")) |cv| (if (cv == .object) cv.object else null) else null;
    const num_special: usize = if (cfg_obj) |co| blk: {
        if (co.get("default_num_special_tokens")) |v| {
            if (v != .integer or v.integer <= 0) return error.InvalidTokenizer;
            break :blk std.math.cast(usize, v.integer) orelse return error.InvalidTokenizer;
        }
        break :blk 1000;
    } else 1000;
    if (num_special > Tokenizer.max_vocab_entries) return error.InvalidTokenizer;
    var vocab_size: usize = if (cfg_obj) |co| blk: {
        if (co.get("default_vocab_size")) |v| {
            if (v != .integer or v.integer <= 0) return error.InvalidTokenizer;
            break :blk std.math.cast(usize, v.integer) orelse return error.InvalidTokenizer;
        }
        break :blk 131072;
    } else 131072;
    if (root.get("vocab")) |vv| if (vv == .array) {
        const min_vocab = std.math.add(usize, num_special, vv.array.items.len) catch return error.InvalidTokenizer;
        if (min_vocab > vocab_size) vocab_size = min_vocab;
    };
    if (num_special > Tokenizer.max_vocab_entries or vocab_size > Tokenizer.max_vocab_entries) {
        return error.InvalidTokenizer;
    }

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
            const rank_u = std.math.cast(usize, rk.integer) orelse continue;
            const id = std.math.add(usize, num_special, rank_u) catch continue;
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

    std.mem.sort(SpecialToken, self.specials.items, {}, struct {
        fn less(_: void, x: SpecialToken, y: SpecialToken) bool {
            return x.content.len > y.content.len;
        }
    }.less);
    self.special_index = try special_idx.SpecialIndex.build(a, self.specials.items);
    for (0..256) |b| {
        const s = self.byte_to_u8[b][0..self.byte_to_len[b]];
        if (self.piece_to_id.get(s)) |id| self.byte_token_id[b] = id;
    }
    try buildTekkenMerges(&self, a, num_special);
    return self;
}

/// Populate Tekken BPE pair-merge ranks from vocab entries (tiktoken rank order).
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
            const key: u64 = (@as(u64, lid) << 32) | @as(u64, rid);
            const gop = try self.merges.getOrPut(a, key);
            if (!gop.found_existing or rank < gop.value_ptr.*) gop.value_ptr.* = rank;
        }
    }
}

pub fn jsonObj(v: ?std.json.Value) ?std.json.ObjectMap {
    const x = v orelse return null;
    return if (x == .object) x.object else null;
}

pub fn jsonStr(v: ?std.json.Value) ?[]const u8 {
    const x = v orelse return null;
    return if (x == .string) x.string else null;
}

pub fn jsonArr(v: ?std.json.Value) ?[]const std.json.Value {
    const x = v orelse return null;
    return if (x == .array) x.array.items else null;
}

pub fn jsonUint(v: ?std.json.Value, comptime T: type) ?T {
    const x = v orelse return null;
    return switch (x) {
        .integer => |i| std.math.cast(T, i),
        else => null,
    };
}
