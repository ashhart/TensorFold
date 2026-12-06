//! Kindling AI's EXLR8 Qwen3-ASR release placed from its headers alone: each stored tensor to one BF16 slot by name.
const std = @import("std");
const cfg = @import("config.zig");
const names = @import("names.zig");

const V = std.json.Value;

/// How a slot's bytes are stored: a matrix decoded from its record, or a plain tensor read as stored.
pub const Form = enum { trellis, int4, fp8, other, plain };
/// The sharded side the stored shapes allow; a square trellis or a row-major int4 allows either, the record decides.
pub const Side = enum { output, input, either };

pub const Entry = struct {
    name: []const u8, // the BF16 checkpoint's name for the slot
    file: []const u8,
    stored: []const u8, // a matrix's base name (`M` of `M.record`), else the tensor's stored name
    form: Form,
    shape: []const usize,
    halves: u8 = 0, // trellis: twice the bits per weight
    side: Side = .either,
    pub fn matrix(e: Entry) bool {
        return e.form != .plain;
    }
};

pub const Plan = struct {
    entries: []const Entry,
    matrices: usize,
    plain: usize,
    pads: usize,
    files: usize,
    pub fn find(p: Plan, name: []const u8) ?Entry {
        for (p.entries) |e| if (std.mem.eql(u8, e.name, name)) return e;
        return null;
    }
};

pub const format = "exlr8-v2";
pub const scheme = "exlr8-e4m3-v2";
pub const profile = "qwen3_asr";
pub const vocab_file = "exlr8-vocab.safetensors";

/// A weight file's place: the vocabulary, or one group's layer (audio and text layers, global the tower's ends).
const Place = struct { group: enum { vocab, audio, text, global }, layer: usize = 0 };

fn place(file: []const u8) ?Place {
    if (std.mem.eql(u8, file, vocab_file)) return .{ .group = .vocab };
    const stem = "exlr8-dense-";
    if (!std.mem.startsWith(u8, file, stem) or !std.mem.endsWith(u8, file, ".safetensors")) return null;
    const rest = file[stem.len .. file.len - ".safetensors".len];
    const dash = std.mem.lastIndexOfScalar(u8, rest, '-') orelse return null;
    const digits = rest[dash + 1 ..];
    if (digits.len != 3) return null;
    const layer = std.fmt.parseInt(usize, digits, 10) catch return null;
    const group = rest[0..dash];
    if (std.mem.eql(u8, group, "audio")) return .{ .group = .audio, .layer = layer };
    if (std.mem.eql(u8, group, "text")) return .{ .group = .text, .layer = layer };
    if (std.mem.eql(u8, group, "global") and layer == 0) return .{ .group = .global };
    return null;
}

fn text(meta: std.json.ObjectMap, key: []const u8) ?[]const u8 {
    const v = meta.get(key) orelse return null;
    return if (v == .string) v.string else null;
}

/// A header entry's shape in `buf`; null when it has none or more than eight dimensions.
fn shapeOf(t: V, buf: *[8]usize) ?[]const usize {
    if (t != .object) return null;
    const s = t.object.get("shape") orelse return null;
    if (s != .array or s.array.items.len > buf.len) return null;
    for (s.array.items, 0..) |x, i| buf[i] = if (x == .integer and x.integer >= 0) @intCast(x.integer) else return null;
    return buf[0..s.array.items.len];
}

fn dtypeIs(t: V, want: []const u8) bool {
    if (t != .object) return false;
    const d = t.object.get("dtype") orelse return false;
    return d == .string and std.mem.eql(u8, d.string, want);
}

fn is(h: std.json.ObjectMap, name: []const u8, dtype: []const u8, shape: []const usize) bool {
    const t = h.get(name) orelse return false;
    var buf: [8]usize = undefined;
    const s = shapeOf(t, &buf) orelse return false;
    return dtypeIs(t, dtype) and std.mem.eql(usize, s, shape);
}

/// The data tensors FORMAT.md names for each dense format; codebook-suffixed trellis and rows names count too.
const parts = [_][]const u8{ "trellis", "suh", "svh", "rows", "q4", "s4", "q8", "s8", "fp8", "e8m0", "scale", "bf16", "fp32" };

fn owned(h: std.json.ObjectMap, base: []const u8, key: []const u8) bool {
    if (key.len <= base.len + 1 or !std.mem.startsWith(u8, key, base) or key[base.len] != '.') return false;
    const rest = key[base.len + 1 ..];
    if (std.mem.eql(u8, rest, "record") or std.mem.eql(u8, rest, "checksum")) return true;
    for (parts) |p| if (std.mem.eql(u8, rest, p)) return true;
    if (std.mem.startsWith(u8, rest, "trellis.") or std.mem.startsWith(u8, rest, "rows.")) return !h.contains(key[0 .. base.len + 1 + std.mem.indexOfScalar(u8, rest, '.').?]);
    return false;
}

/// The header's case for one matrix against its slot's (out, in); null names a shape the record cannot fix.
fn matrixForm(h: std.json.ObjectMap, base: []const u8, out: usize, in: usize) ?Entry {
    var buf: [3][256]u8 = undefined;
    const n = struct {
        fn f(b: *[256]u8, m: []const u8, p: []const u8) []const u8 {
            return std.fmt.bufPrint(b, "{s}.{s}", .{ m, p }) catch "";
        }
    }.f;
    if (!is(h, n(&buf[0], base, "record"), "I64", &.{8})) return null;
    var sb: [8]usize = undefined;
    var tb: [8]usize = undefined;
    const sums = shapeOf(h.get(n(&buf[0], base, "checksum")) orelse return null, &sb) orelse return null;
    if (!dtypeIs(h.get(n(&buf[0], base, "checksum")).?, "U64") or sums.len != 1) return null;
    var e: Entry = .{ .name = "", .file = "", .stored = base, .form = .other, .shape = &.{} };
    var trellis: ?V = h.get(n(&buf[0], base, "trellis"));
    if (trellis == null) for (h.keys()) |key| if (std.mem.startsWith(u8, key, n(&buf[1], base, "trellis.")) and owned(h, base, key)) {
        trellis = h.get(key);
    };
    if (trellis) |t| {
        e.form = .trellis;
        const s = shapeOf(t, &tb) orelse return null;
        if (!dtypeIs(t, "U8") or s.len != 2 or !is(h, n(&buf[1], base, "suh"), "F16", &.{in}) or !is(h, n(&buf[2], base, "svh"), "F16", &.{out})) return null;
        const by_out = s[0] * 128 == out and out % 128 == 0;
        const by_in = s[0] * 128 == in and in % 128 == 0;
        e.side = if (by_out and by_in) .either else if (by_out) .output else if (by_in) .input else return null;
        const other = if (e.side == .input) out else in;
        if (s[1] % (8 * other) != 0 or s[1] / (8 * other) == 0 or s[1] / (8 * other) > 12 or sums[0] != s[0]) return null;
        e.halves = @intCast(s[1] / (8 * other));
    } else if (h.contains(n(&buf[0], base, "q4"))) {
        e.form = .int4;
        if (in % 128 == 0 and is(h, n(&buf[0], base, "q4"), "U8", &.{ in / 128, out, 64 }) and is(h, n(&buf[1], base, "s4"), "F16", &.{ in / 128, out, 4 })) {
            e.side = .input;
            if (sums[0] != in / 128) return null;
        } else if (in % 32 == 0 and is(h, n(&buf[0], base, "q4"), "U8", &.{ out, in / 2 }) and is(h, n(&buf[1], base, "s4"), "F16", &.{ out, in / 32 })) {
            if (sums[0] != (out + 127) / 128) return null;
        } else return null;
    } else if (h.contains(n(&buf[0], base, "fp8")) and h.contains(n(&buf[1], base, "scale"))) {
        e.form = .fp8; // fp8 row or 128 x 128 blocks: the record decides, the core checks the scale's shape
        if (!is(h, n(&buf[0], base, "fp8"), "U8", &.{ out, in })) return null;
    }
    return e;
}

/// Every slot of `c` bound to exactly one stored tensor of `headers` (file name to header), every tensor used once.
pub fn inspect(arena: std.mem.Allocator, headers: std.json.ObjectMap, c: cfg.Config, why: anytype) !Plan {
    const want = try names.all(arena, c);
    var slot: std.StringHashMapUnmanaged(usize) = .empty;
    for (want, 0..) |w, i| try slot.put(arena, w.name, i);
    const bound = try arena.alloc(?Entry, want.len);
    @memset(bound, null);
    var p: Plan = .{ .entries = &.{}, .matrices = 0, .plain = 0, .pads = 0, .files = 0 };
    var files: std.ArrayList([]const u8) = .empty;
    for (headers.keys()) |k| try files.append(arena, k);
    std.mem.sort([]const u8, files.items, {}, struct {
        fn less(_: void, l: []const u8, r: []const u8) bool {
            return std.mem.lessThan(u8, l, r);
        }
    }.less);
    var has_vocab = false;
    for (files.items) |file| {
        const where = place(file) orelse {
            why.set(file, "file", "not a file of the Qwen3-ASR release layout (the card names audio, text, global and vocab files)");
            return error.Qwen3AsrExlr8File;
        };
        const head = headers.get(file).?;
        if (head != .object) return error.Qwen3AsrExlr8Header;
        const h = head.object;
        const meta = if (h.get("__metadata__")) |m| (if (m == .object) m.object else null) else null;
        const m = meta orelse {
            why.set(file, "__metadata__", "missing");
            return error.Qwen3AsrExlr8Metadata;
        };
        const checks = [_][2][]const u8{ .{ "format", format }, .{ "scheme", scheme }, .{ "model_profile", profile }, .{ "contents", if (where.group == .vocab) "vocab" else "dense" } };
        for (checks) |kv| if (!std.mem.eql(u8, text(m, kv[0]) orelse "", kv[1])) {
            why.set(file, kv[0], "metadata is not the card's (exlr8-v2, exlr8-e4m3-v2, qwen3_asr)");
            return error.Qwen3AsrExlr8Metadata;
        };
        var hf_names: ?std.json.ObjectMap = null;
        var prefix: []const u8 = "";
        if (where.group == .vocab) {
            has_vocab = true;
            const v = std.json.parseFromSliceLeaky(V, arena, text(m, "hf_names") orelse "", .{}) catch null;
            hf_names = if (v != null and v.? == .object) v.?.object else {
                why.set(file, "hf_names", "the vocabulary file must name its tensors' checkpoint names");
                return error.Qwen3AsrExlr8Metadata;
            };
        } else {
            const group = @tagName(where.group);
            const layers = switch (where.group) {
                .audio => c.audio.layers,
                .text => c.text.layers,
                else => 1,
            };
            prefix = switch (where.group) {
                .audio => try std.fmt.allocPrint(arena, names.tower ++ "layers.{d}.", .{where.layer}),
                .text => try std.fmt.allocPrint(arena, names.lm ++ "layers.{d}.", .{where.layer}),
                else => "",
            };
            const layer_text = try std.fmt.allocPrint(arena, "{d}", .{where.layer});
            if (where.layer >= layers or !std.mem.eql(u8, text(m, "group") orelse "", group) or !std.mem.eql(u8, text(m, "layer") orelse "", layer_text) or !std.mem.eql(u8, text(m, "hf_prefix") orelse "", prefix)) {
                why.set(file, "hf_prefix", "group, layer or prefix disagrees with the file name and config");
                return error.Qwen3AsrExlr8Metadata;
            }
        }
        p.files += 1;
        const taken = try arena.alloc(bool, h.count());
        @memset(taken, false);
        for (h.keys(), 0..) |key, i| {
            if (std.mem.eql(u8, key, "__metadata__")) {
                taken[i] = true;
            } else if (std.mem.startsWith(u8, key, "__pad.")) {
                var pb: [8]usize = undefined;
                const s = shapeOf(h.get(key).?, &pb) orelse &.{};
                if (!dtypeIs(h.get(key).?, "U8") or s.len != 1) {
                    why.set(file, key, "padding is not a U8 vector");
                    return error.Qwen3AsrExlr8Shape;
                }
                taken[i] = true;
                p.pads += 1;
            }
        }
        for (h.keys(), 0..) |key, i| if (std.mem.endsWith(u8, key, ".record")) {
            const base = key[0 .. key.len - ".record".len];
            const name = try hfName(arena, hf_names, prefix, base, ".weight") orelse {
                why.set(file, base, "the vocabulary's hf_names has no checkpoint name for this matrix");
                return error.Qwen3AsrExlr8UnknownTensor;
            };
            const at = slot.get(name) orelse {
                why.set(file, base, "no Qwen3-ASR slot has this name");
                return error.Qwen3AsrExlr8UnknownTensor;
            };
            const w = &want[at];
            var e = (if (w.rank == 2) matrixForm(h, base, w.shape[0], w.shape[1]) else null) orelse {
                why.set(file, base, "stored shapes disagree with the slot's BF16 shape");
                return error.Qwen3AsrExlr8Shape;
            };
            if (bound[at] != null) {
                why.set(file, base, "a second tensor for one slot");
                return error.Qwen3AsrExlr8Duplicate;
            }
            e.name = name;
            e.file = file;
            e.shape = w.shape[0..w.rank];
            bound[at] = e;
            p.matrices += 1;
            taken[i] = true;
            for (h.keys(), 0..) |other, j| if (owned(h, base, other)) {
                taken[j] = true;
            };
        };
        for (h.keys(), 0..) |key, i| if (!taken[i]) {
            const name = try hfName(arena, hf_names, prefix, key, "") orelse {
                why.set(file, key, "the vocabulary's hf_names has no checkpoint name for this tensor");
                return error.Qwen3AsrExlr8UnknownTensor;
            };
            const at = slot.get(name) orelse {
                why.set(file, key, "no Qwen3-ASR slot has this name");
                return error.Qwen3AsrExlr8UnknownTensor;
            };
            const w = &want[at];
            if (!is(h, key, "BF16", w.shape[0..w.rank])) {
                why.set(file, key, "a plain tensor must be BF16 at the slot's shape");
                return error.Qwen3AsrExlr8Shape;
            }
            if (bound[at] != null) {
                why.set(file, key, "a second tensor for one slot");
                return error.Qwen3AsrExlr8Duplicate;
            }
            bound[at] = .{ .name = name, .file = file, .stored = key, .form = .plain, .shape = w.shape[0..w.rank] };
            p.plain += 1;
        };
    }
    if (!has_vocab) {
        why.set(vocab_file, "file", "missing");
        return error.Qwen3AsrExlr8File;
    }
    const entries = try arena.alloc(Entry, want.len);
    for (bound, want, entries) |b, w, *e| e.* = b orelse {
        why.set("release", w.name, "no stored tensor for this slot");
        return error.Qwen3AsrExlr8MissingTensor;
    };
    p.entries = entries;
    return p;
}

/// A stored name's checkpoint name: the file's prefix, or the vocabulary's `hf_names` entry, then `suffix`.
fn hfName(arena: std.mem.Allocator, hf_names: ?std.json.ObjectMap, prefix: []const u8, stored: []const u8, suffix: []const u8) !?[]const u8 {
    if (hf_names) |map| {
        const v = map.get(stored) orelse return null;
        if (v != .string) return null;
        return try std.mem.concat(arena, u8, &.{ v.string, suffix });
    }
    return try std.mem.concat(arena, u8, &.{ prefix, stored, suffix });
}
