//! Synthetic FITQ 1.0 files for reader tests: valid files of every kind and tamper knobs per refusal rule.

const std = @import("std");
const Sha256 = std.crypto.hash.sha2.Sha256;
const codes = @import("fitq_codes.zig");

/// One member: a key and its value's canonical JSON text.
pub const Field = struct { key: []const u8, text: []const u8 };
pub const Part = struct { name: []const u8, bytes: []u8 };

pub const Tensor = struct {
    name: []const u8,
    fields: std.ArrayList(Field) = .empty,
    parts: std.ArrayList(Part) = .empty,
};

/// Damage knobs applied by `image` to break one SPEC §3.4 rule each.
pub const Tamper = struct {
    magic: []const u8 = "FITQ",
    format: []const u8 = "FITQ",
    container_version: u32 = 1,
    h_delta: i64 = 0,
    pad_extra: usize = 0,
    edit: ?struct { from: []const u8, to: []const u8 } = null,
    drop_meta: ?[]const u8 = null,
    meta_override: ?Field = null,
    flip: ?struct { []const u8, []const u8, usize } = null,
    gap_byte: bool = false,
    trailing: usize = 0,
    truncate: usize = 0,
    upper_hash: bool = false,
    resign: bool = false,
};

pub const Fixture = struct {
    a: std.mem.Allocator,
    tensors: std.ArrayList(Tensor) = .empty,
    meta: std.ArrayList(Field) = .empty,

    pub fn tensor(f: *Fixture, name: []const u8) *Tensor {
        for (f.tensors.items) |*t| if (std.mem.eql(u8, t.name, name)) return t;
        unreachable;
    }

    pub fn set(f: *Fixture, name: []const u8, key: []const u8, text: []const u8) !void {
        const t = f.tensor(name);
        for (t.fields.items) |*x| if (std.mem.eql(u8, x.key, key)) {
            x.text = text;
            return;
        };
        try t.fields.append(f.a, .{ .key = key, .text = text });
    }

    pub fn drop(f: *Fixture, name: []const u8, key: []const u8) void {
        const t = f.tensor(name);
        for (t.fields.items, 0..) |x, i| if (std.mem.eql(u8, x.key, key)) {
            _ = t.fields.orderedRemove(i);
            return;
        };
    }

    pub fn part(f: *Fixture, name: []const u8, part_name: []const u8) []u8 {
        for (f.tensor(name).parts.items) |p| if (std.mem.eql(u8, p.name, part_name)) return p.bytes;
        unreachable;
    }

    pub fn add(f: *Fixture, name: []const u8, kind: []const u8, shape: []const usize, fields: []const Field, parts: []const Part) !void {
        var t: Tensor = .{ .name = name };
        try t.fields.append(f.a, .{ .key = "kind", .text = try std.fmt.allocPrint(f.a, "\"{s}\"", .{kind}) });
        try t.fields.append(f.a, .{ .key = "layer", .text = "-1" });
        try t.fields.append(f.a, .{ .key = "role", .text = "\"test\"" });
        var s: std.ArrayList(u8) = .empty;
        try s.append(f.a, '[');
        for (shape, 0..) |d, i| try s.print(f.a, "{s}{d}", .{ if (i > 0) "," else "", d });
        try s.append(f.a, ']');
        try t.fields.append(f.a, .{ .key = "shape", .text = s.items });
        try t.fields.appendSlice(f.a, fields);
        try t.parts.appendSlice(f.a, parts);
        try f.tensors.append(f.a, t);
    }

    /// Encodes a FITQ 1.0 image (canonical header, SPEC §3.3 parts, weights_sha256, signature) plus `t` damage.
    pub fn image(f: *Fixture, t: Tamper) ![]u8 {
        const a = f.a;
        std.mem.sort(Tensor, f.tensors.items, {}, struct {
            fn lt(_: void, x: Tensor, y: Tensor) bool {
                return std.mem.order(u8, x.name, y.name) == .lt;
            }
        }.lt);
        var payload: std.ArrayList(u8) = .empty;
        var first_gap: ?usize = null;
        var records: std.ArrayList(Field) = .empty;
        var hashes: std.ArrayList(Field) = .empty;
        for (f.tensors.items) |*ten| {
            std.mem.sort(Part, ten.parts.items, {}, struct {
                fn lt(_: void, x: Part, y: Part) bool {
                    return std.mem.order(u8, x.name, y.name) == .lt;
                }
            }.lt);
            var parts: std.ArrayList(Field) = .empty;
            var h = Sha256.init(.{});
            for (ten.parts.items) |p| {
                const at = std.mem.alignForward(usize, payload.items.len, 64);
                if (at > payload.items.len and first_gap == null) first_gap = payload.items.len;
                try payload.appendNTimes(a, 0, at - payload.items.len);
                try payload.appendSlice(a, p.bytes);
                try parts.append(a, .{ .key = p.name, .text = try std.fmt.allocPrint(a, "[{d},{d}]", .{ at, p.bytes.len }) });
                h.update(p.bytes);
            }
            var fields = try ten.fields.clone(a);
            try fields.append(a, .{ .key = "parts", .text = try object(a, parts.items) });
            try records.append(a, .{ .key = ten.name, .text = try object(a, fields.items) });
            const d = h.finalResult();
            const hex = if (t.upper_hash and hashes.items.len == 0) try std.fmt.allocPrint(a, "\"{X}\"", .{&d}) else try std.fmt.allocPrint(a, "\"{x}\"", .{&d});
            try hashes.append(a, .{ .key = ten.name, .text = hex });
        }
        const tensors = try object(a, records.items);
        const hashes_text = try object(a, hashes.items);
        var meta = try f.meta.clone(a);
        try meta.append(a, .{ .key = "tensor_sha256", .text = hashes_text });
        for (meta.items) |x| {
            if (std.mem.eql(u8, x.key, "snapshot")) break;
        } else try meta.append(a, .{ .key = "snapshot", .text = "\"1.0\"" });
        var w = Sha256.init(.{});
        w.update("{\"tensor_sha256\":");
        w.update(hashes_text);
        w.update(",\"tensors\":");
        w.update(tensors);
        w.update("}");
        try meta.append(a, .{ .key = "weights_sha256", .text = try std.fmt.allocPrint(a, "\"{x}\"", .{&w.finalResult()}) });
        const zeros: [64]u8 = @splat('0');
        try meta.append(a, .{ .key = "signature", .text = "\"" ++ zeros ++ "\"" });
        var header: []const u8 = undefined;
        if (t.resign) {
            tamperMeta(&meta, t);
            header = try f.top(t, meta.items, tensors);
            if (t.edit) |e| header = try replace(a, header, e.from, e.to);
            header = try sign(a, header);
        } else {
            const signed = try sign(a, try f.top(t, meta.items, tensors));
            const at = std.mem.indexOf(u8, signed, "\"signature\":\"").? + 13;
            for (meta.items) |*x| if (std.mem.eql(u8, x.key, "signature")) {
                x.text = try std.fmt.allocPrint(a, "\"{s}\"", .{signed[at..][0..64]});
            };
            tamperMeta(&meta, t);
            header = try f.top(t, meta.items, tensors);
            if (t.edit) |e| header = try replace(a, header, e.from, e.to);
        }
        return f.file(t, header, payload, first_gap);
    }

    fn top(f: *Fixture, t: Tamper, meta: []const Field, tensors: []const u8) ![]const u8 {
        const fields = [_]Field{
            .{ .key = "format", .text = try std.fmt.allocPrint(f.a, "\"{s}\"", .{t.format}) },
            .{ .key = "meta", .text = try object(f.a, meta) },
            .{ .key = "tensors", .text = tensors },
            .{ .key = "version", .text = "1" },
        };
        return object(f.a, &fields);
    }

    fn file(f: *Fixture, t: Tamper, header: []const u8, payload_in: std.ArrayList(u8), first_gap: ?usize) ![]u8 {
        const a = f.a;
        var payload = payload_in;
        const hlen = std.mem.alignForward(usize, 16 + header.len, 64) - 16 + 64 * t.pad_extra;
        if (t.flip) |fl| {
            var at: usize = 0;
            for (f.tensors.items) |ten| for (ten.parts.items) |p| {
                at = std.mem.alignForward(usize, at, 64);
                if (std.mem.eql(u8, ten.name, fl[0]) and std.mem.eql(u8, p.name, fl[1])) payload.items[at + fl[2]] ^= 1;
                at += p.bytes.len;
            };
        }
        if (t.gap_byte) payload.items[first_gap.?] = 1;
        try payload.appendNTimes(a, 0x55, t.trailing);
        payload.shrinkRetainingCapacity(payload.items.len - t.truncate);
        const out = try a.alloc(u8, 16 + hlen + payload.items.len);
        @memcpy(out[0..4], t.magic[0..4]);
        std.mem.writeInt(u32, out[4..8], t.container_version, .little);
        std.mem.writeInt(u64, out[8..16], @intCast(@as(i64, @intCast(hlen)) + t.h_delta), .little);
        @memset(out[16..][0..hlen], ' ');
        @memcpy(out[16..][0..header.len], header);
        @memcpy(out[16 + hlen ..], payload.items);
        return out;
    }
};

fn tamperMeta(meta: *std.ArrayList(Field), t: Tamper) void {
    if (t.drop_meta) |k| for (meta.items, 0..) |x, i| if (std.mem.eql(u8, x.key, k)) {
        _ = meta.orderedRemove(i);
        break;
    };
    if (t.meta_override) |o| for (meta.items) |*x| if (std.mem.eql(u8, x.key, o.key)) {
        x.text = o.text;
    };
}

fn replace(a: std.mem.Allocator, text: []const u8, from: []const u8, to: []const u8) ![]const u8 {
    const at = std.mem.indexOf(u8, text, from).?;
    return std.mem.concat(a, u8, &.{ text[0..at], to, text[at + from.len ..] });
}

fn sign(a: std.mem.Allocator, header: []const u8) ![]const u8 {
    var d: [32]u8 = undefined;
    Sha256.hash(header, &d, .{});
    const at = std.mem.indexOf(u8, header, "\"signature\":\"").? + 13;
    const out = try a.dupe(u8, header);
    _ = try std.fmt.bufPrint(out[at..][0..64], "{x}", .{&d});
    return out;
}

/// The canonical JSON object of `fields` (keys sorted; values already canonical).
pub fn object(a: std.mem.Allocator, fields: []const Field) ![]const u8 {
    const sorted = try a.dupe(Field, fields);
    std.mem.sort(Field, sorted, {}, struct {
        fn lt(_: void, x: Field, y: Field) bool {
            return std.mem.order(u8, x.key, y.key) == .lt;
        }
    }.lt);
    var s: std.ArrayList(u8) = .empty;
    try s.append(a, '{');
    for (sorted, 0..) |x, i| try s.print(a, "{s}\"{s}\":{s}", .{ if (i > 0) "," else "", x.key, x.text });
    try s.append(a, '}');
    return s.items;
}

pub fn fill(a: std.mem.Allocator, n: usize, seed: u64) ![]u8 {
    const out = try a.alloc(u8, n);
    var rng: std.Random.DefaultPrng = .init(seed);
    rng.random().bytes(out);
    return out;
}

pub fn scales(a: std.mem.Allocator, n: usize) ![]u8 {
    const out = try a.alloc(u8, 2 * n);
    for (0..n) |i| std.mem.writeInt(u16, out[2 * i ..][0..2], @intCast(0x2C00 + i * 37 % 1024), .little);
    return out;
}

fn signsPart(a: std.mem.Allocator, n: usize, seed: u64) ![]u8 {
    const out = try fill(a, 4 * ((n + 31) / 32), seed);
    if (n % 32 != 0) {
        const last = std.mem.readInt(u32, out[out.len - 4 ..][0..4], .little);
        std.mem.writeInt(u32, out[out.len - 4 ..][0..4], last & ((@as(u32, 1) << @intCast(n % 32)) - 1), .little);
    }
    return out;
}

/// Valid FITQ 1.0 fixture covering all 6 kinds (packed, plain8, int8row, packedrow, exact, signs).
pub fn standard(a: std.mem.Allocator) !Fixture {
    var f: Fixture = .{ .a = a };
    try f.meta.append(a, .{ .key = "activation_route", .text = "\"a8\"" });
    try f.meta.append(a, .{ .key = "model", .text = "{\"config_sha256\":\"1111111111111111111111111111111111111111111111111111111111111111\",\"model_type\":\"test_model\"}" });
    try f.meta.append(a, .{ .key = "names", .text = "{\"embedding\":\"t.int8row\",\"experts\":\"mlp.experts\",\"head\":\"m.plain8\",\"layers\":\"model.layers.\"}" });
    try f.meta.append(a, .{ .key = "partial", .text = "null" });
    const t3f = [_]Field{
        .{ .key = "code", .text = "\"t3\"" },              .{ .key = "effort", .text = "\"1x\"" },
        .{ .key = "unit", .text = "0.02089974470436573" }, .{ .key = "centre", .text = "126.35546875" },
        .{ .key = "L", .text = "32" },                     .{ .key = "kS", .text = "12" },
        .{ .key = "V", .text = "4" },                      .{ .key = "rot_in", .text = "32" },
        .{ .key = "rot_out", .text = "16" },               .{ .key = "sign_in", .text = "\"s.in32\"" },
    };
    try f.add("m.t3", "packed", &.{ 32, 32 }, &t3f, &.{
        .{ .name = "streams", .bytes = try fill(a, 2 * 2 * 24 * 4, 1) },
        .{ .name = "s_row", .bytes = try scales(a, 32) },
        .{ .name = "out_signs", .bytes = try signsPart(a, 32, 2) },
    });
    const t4f = [_]Field{
        .{ .key = "code", .text = "\"t4\"" },              .{ .key = "effort", .text = "\"2x\"" },
        .{ .key = "unit", .text = "0.12019883841276169" }, .{ .key = "centre", .text = "28.5" },
        .{ .key = "L", .text = "32" },                     .{ .key = "kS", .text = "16" },
        .{ .key = "V", .text = "4" },                      .{ .key = "rot_in", .text = "1" },
        .{ .key = "rot_out", .text = "16" },               .{ .key = "sign_in", .text = "null" },
    };
    try f.add("m.t4", "packed", &.{ 16, 32 }, &t4f, &.{
        .{ .name = "streams", .bytes = try fill(a, 2 * 32 * 4, 3) },
        .{ .name = "s_row", .bytes = try scales(a, 16) },
        .{ .name = "out_signs", .bytes = try signsPart(a, 16, 4) },
    });
    const t2f = [_]Field{
        .{ .key = "code", .text = "\"t2\"" },              .{ .key = "effort", .text = "\"1x\"" },
        .{ .key = "unit", .text = "0.01878814958035946" }, .{ .key = "centre", .text = "126.35546875" },
        .{ .key = "L", .text = "32" },                     .{ .key = "kS", .text = "8" },
        .{ .key = "V", .text = "4" },                      .{ .key = "rot_in", .text = "1" },
        .{ .key = "rot_out", .text = "1" },                .{ .key = "sign_in", .text = "null" },
    };
    try f.add("m.t2", "packed", &.{ 16, 16 }, &t2f, &.{
        .{ .name = "streams", .bytes = try fill(a, 16 * 4, 5) },
        .{ .name = "s_row", .bytes = try scales(a, 16) },
    });
    try f.add("m.plain8", "plain8", &.{ 32, 32 }, &.{
        .{ .key = "rot_in", .text = "32" }, .{ .key = "rot_out", .text = "32" }, .{ .key = "sign_in", .text = "\"s.in32\"" },
    }, &.{
        .{ .name = "u8", .bytes = try fill(a, 32 * 32, 6) },
        .{ .name = "s_row", .bytes = try scales(a, 32) },
        .{ .name = "out_signs", .bytes = try signsPart(a, 32, 7) },
    });
    const e8 = try fill(a, 3 * 20, 8);
    e8[0] = 0; // FITQ 1.0 SPEC §5.3: u in [0..255], q = u - 128
    e8[1] = 255;
    try f.add("t.int8row", "int8row", &.{ 3, 20 }, &.{}, &.{ .{ .name = "scale", .bytes = try scales(a, 3) }, .{ .name = "u8", .bytes = e8 } });
    const p3_rb = 4 * codes.rowWords(.t3, 288);
    const p3_buf = try fill(a, 2 * p3_rb, 9);
    codes.clearRowPadBits(.t3, p3_buf[0..p3_rb], 288);
    codes.clearRowPadBits(.t3, p3_buf[p3_rb..], 288);
    try f.add("t.prow", "packedrow", &.{ 2, 288 }, &.{
        .{ .key = "code", .text = "\"t3\"" },              .{ .key = "effort", .text = "\"1x\"" },
        .{ .key = "unit", .text = "0.02089974470436573" }, .{ .key = "centre", .text = "126.35546875" },
        .{ .key = "L", .text = "32" },                     .{ .key = "kS", .text = "12" },
        .{ .key = "V", .text = "4" },
    }, &.{ .{ .name = "scale", .bytes = try scales(a, 2) }, .{ .name = "streams", .bytes = p3_buf } });
    const p4_rb = 4 * codes.rowWords(.t4, 288);
    const p4_buf = try fill(a, 2 * p4_rb, 10);
    codes.clearRowPadBits(.t4, p4_buf[0..p4_rb], 288);
    codes.clearRowPadBits(.t4, p4_buf[p4_rb..], 288);
    try f.add("t.prow4", "packedrow", &.{ 2, 288 }, &.{
        .{ .key = "code", .text = "\"t4\"" },              .{ .key = "effort", .text = "\"2x\"" },
        .{ .key = "unit", .text = "0.12019883841276169" }, .{ .key = "centre", .text = "28.5" },
        .{ .key = "L", .text = "32" },                     .{ .key = "kS", .text = "16" },
        .{ .key = "V", .text = "4" },
    }, &.{ .{ .name = "scale", .bytes = try scales(a, 2) }, .{ .name = "streams", .bytes = p4_buf } });
    const bools = try a.dupe(u8, &.{ 0, 1, 1, 0 });
    try f.add("x.bool", "exact", &.{4}, &.{.{ .key = "dtype", .text = "\"BOOL\"" }}, &.{.{ .name = "data", .bytes = bools }});
    try f.add("x.bf16", "exact", &.{ 2, 3 }, &.{.{ .key = "dtype", .text = "\"BF16\"" }}, &.{.{ .name = "data", .bytes = try fill(a, 12, 11) }});
    try f.add("x.i64", "exact", &.{2}, &.{.{ .key = "dtype", .text = "\"I64\"" }}, &.{.{ .name = "data", .bytes = try fill(a, 16, 12) }});
    const one = try a.alloc(u8, 4);
    std.mem.writeInt(u32, one[0..4], @bitCast(@as(f32, 1.5)), .little);
    try f.add("x.scalar", "exact", &.{}, &.{.{ .key = "dtype", .text = "\"F32\"" }}, &.{.{ .name = "data", .bytes = one }});
    try f.add("s.in32", "signs", &.{32}, &.{ .{ .key = "n", .text = "32" }, .{ .key = "block", .text = "32" } }, &.{.{ .name = "bits", .bytes = try signsPart(a, 32, 13) }});
    try f.add("s.odd", "signs", &.{48}, &.{ .{ .key = "n", .text = "48" }, .{ .key = "block", .text = "16" } }, &.{.{ .name = "bits", .bytes = try signsPart(a, 48, 14) }});
    return f;
}
