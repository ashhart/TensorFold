//! Canonical model-level `compat_fingerprint` derivation across eligible `utq.v1` MoE shards.

const std = @import("std");
const fmt = @import("format.zig");
const shard = @import("shard.zig");

const Sha256 = std.crypto.hash.sha2.Sha256;

fn trimPy(s: []const u8) []const u8 {
    return std.mem.trim(u8, s, " \t\r\n\x0b\x0c\x1c\x1d\x1e\x1f");
}

/// Only normalize ASCII names. Unicode word boundaries depend on the producer's Unicode version.
fn normalizeLayerName(a: std.mem.Allocator, name: []const u8) ![]u8 {
    for (name) |c| if (!std.ascii.isAscii(c)) return error.InvalidCompatFingerprint;
    var out: std.ArrayList(u8) = .empty;
    var i: usize = 0;
    while (i < name.len) {
        const boundary = i == 0 or (!std.ascii.isAlphanumeric(name[i - 1]) and name[i - 1] != '_');
        if (boundary and std.mem.startsWith(u8, name[i..], "layers.")) {
            const start = i + "layers.".len;
            var j = start;
            while (j < name.len and std.ascii.isDigit(name[j])) j += 1;
            if (j > start and j < name.len and name[j] == '.') {
                try out.appendSlice(a, "layers.*.");
                i = j + 1;
                continue;
            }
        }
        try out.append(a, name[i]);
        i += 1;
    }
    return out.toOwnedSlice(a);
}

/// Match Python base detection and format the low 64 bits.
fn normalizeSeed(a: std.mem.Allocator, raw: []const u8) ![]u8 {
    const trimmed = trimPy(raw);
    for (trimmed) |c| if (!std.ascii.isAscii(c)) return error.InvalidCompatFingerprint;
    if (trimmed.len == 0) return error.InvalidCompatFingerprint;

    var neg = false;
    var s = trimmed;
    if (s[0] == '-') {
        neg = true;
        s = s[1..];
    } else if (s[0] == '+') {
        s = s[1..];
    }
    if (s.len == 0) return error.InvalidCompatFingerprint;

    var base: u8 = 10;
    var allow_leading_us = false;
    if (s.len >= 2 and s[0] == '0') {
        if (s[1] == 'x' or s[1] == 'X') {
            base = 16;
            s = s[2..];
            allow_leading_us = true;
        } else if (s[1] == 'o' or s[1] == 'O') {
            base = 8;
            s = s[2..];
            allow_leading_us = true;
        } else if (s[1] == 'b' or s[1] == 'B') {
            base = 2;
            s = s[2..];
            allow_leading_us = true;
        } else {
            // Python `int(..., 0)` rejects leading zeros on non-zero decimal integers, `0_`/`0__0`, and >4300 digits.
            var prev_us = false;
            var zero_digits: usize = 0;
            for (s, 0..) |c, idx| {
                if (c == '_') {
                    if (idx == 0 or prev_us) return error.InvalidCompatFingerprint;
                    prev_us = true;
                } else if (c == '0') {
                    prev_us = false;
                    zero_digits += 1;
                    if (zero_digits > 4300) return error.InvalidCompatFingerprint;
                } else return error.InvalidCompatFingerprint;
            }
            if (prev_us) return error.InvalidCompatFingerprint;
            return std.fmt.allocPrint(a, "0x00000000", .{});
        }
    }
    if (s.len == 0) return error.InvalidCompatFingerprint;

    var mag: u64 = 0;
    var digits: usize = 0;
    var prev_us = false;
    for (s) |c| {
        if (c == '_') {
            if (prev_us or (digits == 0 and !allow_leading_us)) return error.InvalidCompatFingerprint;
            allow_leading_us = false;
            prev_us = true;
            continue;
        }
        prev_us = false;
        allow_leading_us = false;
        const d: u8 = switch (c) {
            '0'...'9' => c - '0',
            'a'...'f' => c - 'a' + 10,
            'A'...'F' => c - 'A' + 10,
            else => return error.InvalidCompatFingerprint,
        };
        if (d >= base) return error.InvalidCompatFingerprint;
        digits += 1;
        if (base == 10 and digits > 4300) return error.InvalidCompatFingerprint;
        mag = mag *% base +% d;
    }
    if (digits == 0 or prev_us) return error.InvalidCompatFingerprint;
    const val: u64 = if (neg) (0 -% mag) else mag;
    return std.fmt.allocPrint(a, "0x{X:0>8}", .{val});
}

fn writeJsonStringAscii(out: *std.ArrayList(u8), a: std.mem.Allocator, s: []const u8) !void {
    try out.append(a, '"');
    var i: usize = 0;
    while (i < s.len) {
        const b = s[i];
        if (b < 0x80) {
            switch (b) {
                '"' => try out.appendSlice(a, "\\\""),
                '\\' => try out.appendSlice(a, "\\\\"),
                '\x08' => try out.appendSlice(a, "\\b"),
                '\x0c' => try out.appendSlice(a, "\\f"),
                '\n' => try out.appendSlice(a, "\\n"),
                '\r' => try out.appendSlice(a, "\\r"),
                '\t' => try out.appendSlice(a, "\\t"),
                0x00...0x07, 0x0b, 0x0e...0x1f, 0x7f => {
                    var buf: [6]u8 = undefined;
                    const esc = std.fmt.bufPrint(&buf, "\\u{x:0>4}", .{b}) catch unreachable;
                    try out.appendSlice(a, esc);
                },
                else => try out.append(a, b),
            }
            i += 1;
        } else {
            const clen = std.unicode.utf8ByteSequenceLength(b) catch return error.InvalidCompatFingerprint;
            if (i + clen > s.len) return error.InvalidCompatFingerprint;
            const cp = std.unicode.utf8Decode(s[i .. i + clen]) catch return error.InvalidCompatFingerprint;
            if (cp <= 0xFFFF) {
                var buf: [6]u8 = undefined;
                const esc = std.fmt.bufPrint(&buf, "\\u{x:0>4}", .{cp}) catch unreachable;
                try out.appendSlice(a, esc);
            } else {
                const u = cp - 0x10000;
                const hi: u16 = @intCast(0xD800 + (u >> 10));
                const lo: u16 = @intCast(0xDC00 + (u & 0x3FF));
                var buf: [12]u8 = undefined;
                const esc = std.fmt.bufPrint(&buf, "\\u{x:0>4}\\u{x:0>4}", .{ hi, lo }) catch unreachable;
                try out.appendSlice(a, esc);
            }
            i += clen;
        }
    }
    try out.append(a, '"');
}

const ShapeEntry = struct {
    key: []const u8,
    shape: [2]usize,
};

fn collectMoeScalesShapes(a: std.mem.Allocator, info: *const shard.ShardInfo) ![]ShapeEntry {
    // Collect original `.scales` names in sorted order so collisions overwrite deterministically like Python.
    var orig_names: std.ArrayList([]const u8) = .empty;
    var tit = info.trellis_tensors.iterator();
    while (tit.next()) |kv| {
        const tt = kv.value_ptr.*;
        if (!tt.is_moe) continue;
        try orig_names.append(a, tt.scales.name);
    }
    if (orig_names.items.len == 0) return &.{};
    std.mem.sort([]const u8, orig_names.items, {}, struct {
        fn lt(_: void, x: []const u8, y: []const u8) bool {
            return std.mem.order(u8, x, y) == .lt;
        }
    }.lt);

    var by_norm: std.StringHashMapUnmanaged([2]usize) = .empty;
    for (orig_names.items) |sname| {
        const te = info.tensors.get(sname) orelse continue;
        if (te.rank != 2) continue;
        const norm = try normalizeLayerName(a, sname);
        try by_norm.put(a, norm, .{ te.shape[0], te.shape[1] });
    }
    var out: std.ArrayList(ShapeEntry) = .empty;
    var it = by_norm.iterator();
    while (it.next()) |kv| try out.append(a, .{ .key = kv.key_ptr.*, .shape = kv.value_ptr.* });
    std.mem.sort(ShapeEntry, out.items, {}, struct {
        fn lt(_: void, x: ShapeEntry, y: ShapeEntry) bool {
            return std.mem.order(u8, x.key, y.key) == .lt;
        }
    }.lt);
    return out.toOwnedSlice(a);
}

fn sha256Hex(data: []const u8) [64]u8 {
    var dig: [32]u8 = undefined;
    Sha256.hash(data, &dig, .{});
    const hex = "0123456789abcdef";
    var out: [64]u8 = undefined;
    for (dig, 0..) |b, i| {
        out[i * 2] = hex[b >> 4];
        out[i * 2 + 1] = hex[b & 0x0f];
    }
    return out;
}

fn computeShardCompat(
    a: std.mem.Allocator,
    mf: []const u8,
    bwf: []const u8,
    seed_hex: []const u8,
    geom: []const ShapeEntry,
) ![64]u8 {
    var buf: std.ArrayList(u8) = .empty;
    try buf.appendSlice(a, "{\"base_weights_fingerprint\":");
    try writeJsonStringAscii(&buf, a, bwf);
    try buf.appendSlice(a, ",\"bit_order\":\"" ++ fmt.bit_order ++ "\",\"hadamard_block\":128,\"model_fingerprint\":");
    try writeJsonStringAscii(&buf, a, mf);
    try buf.appendSlice(a, ",\"mul_const\":\"0x6B859E4D\",\"rot_out\":false,\"scale_factor\":128.0,\"scales_shapes\":{");
    for (geom, 0..) |g, idx| {
        if (idx > 0) try buf.append(a, ',');
        try writeJsonStringAscii(&buf, a, g.key);
        const tail = try std.fmt.allocPrint(a, ":[{d},{d}]", .{ g.shape[0], g.shape[1] });
        try buf.appendSlice(a, tail);
    }
    try buf.appendSlice(a, "},\"seed\":");
    try writeJsonStringAscii(&buf, a, seed_hex);
    try buf.appendSlice(a, ",\"signs_dtype\":\"" ++ fmt.signs_dtype ++ "\",\"tail_bite\":true,\"tile_shape\":\"" ++ fmt.tile_shape ++ "\",\"utq_abi_version\":1}");
    return sha256Hex(buf.items);
}

/// Computes canonical model-level `compat_fingerprint` across eligible MoE shards (null if none have provenance).
pub fn computeModelCompatFingerprint(
    a: std.mem.Allocator,
    loaded: *const std.StringHashMapUnmanaged(shard.ShardInfo),
    utq_shards: []const []const u8,
) !?[64]u8 {
    const names = try a.dupe([]const u8, utq_shards);
    std.mem.sort([]const u8, names, {}, struct {
        fn lt(_: void, x: []const u8, y: []const u8) bool {
            return std.mem.order(u8, x, y) == .lt;
        }
    }.lt);

    const ProvRec = struct {
        mf: []const u8,
        bwf: []const u8,
        seed: []const u8,
        fp: [64]u8,
    };
    var with_prov: std.ArrayList(ProvRec) = .empty;
    var missing_prov: usize = 0;

    for (names) |sname| {
        const info = loaded.getPtr(sname) orelse continue;
        const geom = try collectMoeScalesShapes(a, info);
        if (geom.len == 0) continue;

        const mf = if (info.metadata.get("model_fingerprint")) |v| trimPy(v) else "";
        const bwf = if (info.metadata.get("base_weights_fingerprint")) |v| trimPy(v) else "";
        const seed_raw = if (info.metadata.get("seed")) |v| trimPy(v) else "";
        const seed_norm: []const u8 = if (seed_raw.len > 0) try normalizeSeed(a, seed_raw) else "";

        if ((mf.len == 0 and bwf.len == 0) or seed_norm.len == 0) {
            missing_prov += 1;
            continue;
        }
        const fp = try computeShardCompat(a, mf, bwf, seed_norm, geom);
        try with_prov.append(a, .{ .mf = mf, .bwf = bwf, .seed = seed_norm, .fp = fp });
    }

    if (with_prov.items.len == 0) return null;
    if (missing_prov > 0) return error.InvalidCompatFingerprint;

    const ref = with_prov.items[0];
    for (with_prov.items[1..]) |rec| {
        if (!std.mem.eql(u8, rec.mf, ref.mf) or
            !std.mem.eql(u8, rec.bwf, ref.bwf) or
            !std.mem.eql(u8, rec.seed, ref.seed))
        {
            return error.InvalidCompatFingerprint;
        }
    }

    var unique: std.ArrayList([64]u8) = .empty;
    for (with_prov.items) |rec| {
        var dup = false;
        for (unique.items) |u| if (std.mem.eql(u8, &u, &rec.fp)) {
            dup = true;
            break;
        };
        if (!dup) try unique.append(a, rec.fp);
    }
    if (unique.items.len == 1) return unique.items[0];

    std.mem.sort([64]u8, unique.items, {}, struct {
        fn lt(_: void, x: [64]u8, y: [64]u8) bool {
            return std.mem.order(u8, &x, &y) == .lt;
        }
    }.lt);

    var buf: std.ArrayList(u8) = .empty;
    try buf.appendSlice(a, "{\"base_weights_fingerprint\":");
    try writeJsonStringAscii(&buf, a, ref.bwf);
    try buf.appendSlice(a, ",\"bit_order\":\"" ++ fmt.bit_order ++ "\",\"hadamard_block\":128,\"model_fingerprint\":");
    try writeJsonStringAscii(&buf, a, ref.mf);
    try buf.appendSlice(a, ",\"moe_shard_compat_digests\":[");
    for (unique.items, 0..) |u, idx| {
        if (idx > 0) try buf.append(a, ',');
        try buf.append(a, '"');
        try buf.appendSlice(a, &u);
        try buf.append(a, '"');
    }
    try buf.appendSlice(a, "],\"mul_const\":\"0x6B859E4D\",\"rot_out\":false,\"scale_factor\":128.0,\"seed\":");
    try writeJsonStringAscii(&buf, a, ref.seed);
    try buf.appendSlice(a, ",\"signs_dtype\":\"" ++ fmt.signs_dtype ++ "\",\"tail_bite\":true,\"tile_shape\":\"" ++ fmt.tile_shape ++ "\",\"utq_abi_version\":1}");
    return sha256Hex(buf.items);
}

test "utq compat: ASCII normalization and refusal of ambiguous names and seeds" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    try std.testing.expectEqualStrings("0x00000000", try normalizeSeed(a, "0_0"));
    try std.testing.expectEqualStrings("0x0000002A", try normalizeSeed(a, " 0x_2a\t"));
    for ([_][]const u8{ "４２", "0_０", "0x2a\u{a0}", "0_", "0__0", "0x__2a", "0x_" }) |raw| {
        try std.testing.expectError(error.InvalidCompatFingerprint, normalizeSeed(a, raw));
    }
    try std.testing.expectEqualStrings("layers.*.x_layers.2.layers.*.", try normalizeLayerName(a, "layers.15.x_layers.2.layers.3."));
    try std.testing.expectError(error.InvalidCompatFingerprint, normalizeLayerName(a, "élayers.1.e.scales"));
    try std.testing.expectError(error.InvalidCompatFingerprint, normalizeLayerName(a, "model.layers.１.e.scales"));
    var esc: std.ArrayList(u8) = .empty;
    try writeJsonStringAscii(&esc, a, "fp\x7f");
    try std.testing.expectEqualStrings("\"fp\\u007f\"", esc.items);

    // Python 3.12 default 4300-digit decimal conversion limit (binary/octal/hex exempt).
    const z4300 = try a.alloc(u8, 4300);
    @memset(z4300, '0');
    try std.testing.expectEqualStrings("0x00000000", try normalizeSeed(a, z4300));
    const z4301 = try a.alloc(u8, 4301);
    @memset(z4301, '0');
    try std.testing.expectError(error.InvalidCompatFingerprint, normalizeSeed(a, z4301));
    const n4301 = try a.alloc(u8, 4301);
    @memset(n4301, '9');
    try std.testing.expectError(error.InvalidCompatFingerprint, normalizeSeed(a, n4301));
    const hx4301 = try a.alloc(u8, 4303);
    hx4301[0] = '0';
    hx4301[1] = 'x';
    @memset(hx4301[2..], '0');
    try std.testing.expectEqualStrings("0x00000000", try normalizeSeed(a, hx4301));
}
