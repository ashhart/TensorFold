//! Mistral 5 / Tekken v11/v15 `tekken.json` loader for engines/mlx_tf.
const std = @import("std");
const st = @import("safetensors.zig");
const tok_mod = @import("tokenizer.zig");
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
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    for (raw_bytes) |b| {
        const n = self.byte_to_len[b];
        try out.appendSlice(a, self.byte_to_u8[b][0..n]);
    }
    return out.toOwnedSlice(a);
}

/// Load Mistral 5 / Tekken v11/v15 `tekken.json` with base64 vocab, special tokens, and dynamic sizes.
pub fn loadTekkenJson(a: std.mem.Allocator, raw: []const u8) !Tokenizer {
    const parsed = try std.json.parseFromSlice(std.json.Value, a, raw, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.InvalidTokenizer;
    const root = parsed.value.object;
    const cfg_obj = if (root.get("config")) |cv| (if (cv == .object) cv.object else null) else null;
    const num_special: usize = if (cfg_obj) |co| blk: {
        if (co.get("default_num_special_tokens")) |v| if (v == .integer and v.integer > 0) break :blk @intCast(v.integer);
        break :blk 1000;
    } else 1000;
    var vocab_size: usize = if (cfg_obj) |co| blk: {
        if (co.get("default_vocab_size")) |v| if (v == .integer and v.integer > 0) break :blk @intCast(v.integer);
        break :blk 131072;
    } else 131072;
    if (root.get("vocab")) |vv| if (vv == .array) {
        if (num_special + vv.array.items.len > vocab_size) vocab_size = num_special + vv.array.items.len;
    };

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
            const id: usize = @intCast(rk.integer);
            if (id >= vocab_size) continue;
            if (self.id_to_bytes[id].len > 0) a.free(self.id_to_bytes[id]);
            self.id_to_bytes[id] = try a.dupe(u8, ts.string);
            if (!std.mem.startsWith(u8, ts.string, "<SPECIAL_")) {
                try self.specials.append(a, .{ .content = try a.dupe(u8, ts.string), .id = @intCast(id) });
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
            const id: usize = num_special + @as(usize, @intCast(rk.integer));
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
                try self.piece_to_id.put(a, piece, @intCast(id));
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
    return self;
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
