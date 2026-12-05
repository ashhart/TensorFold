//! Strict matrix descriptions, legacy-field agreement and rotation names from FORMAT.md 4376bd61.
const std = @import("std");
const meta = @import("exlr8_metadata.zig");
const dense = @import("exlr8_dense.zig");
const st = @import("safetensors.zig");
const T = @import("exlr8_codec.zig").Trellis;

pub fn fields(t: st.Tensor) ![8]i64 {
    if (!t.is(.i64, &.{8})) return error.BadExlr8Record;
    var out: [8]i64 = undefined;
    for (&out, 0..) |*v, i| v.* = std.mem.readInt(i64, t.bytes[8 * i ..][0..8], .little);
    return out;
}
pub fn parse(view: meta.View, arena: std.mem.Allocator, name: []const u8, tensor: st.Tensor) !dense.Record {
    const values = try fields(tensor);
    if (!view.meta.contains("matrices")) return dense.Record.parse(tensor);
    if (!std.mem.eql(u8, try meta.string(view.meta.get("format")), "exlr8-v4")) return error.Exlr8V4DescriptionInV2;
    const descriptions = try meta.object(try view.metadataJson(arena, "matrices"));
    var buf: [512]u8 = undefined;
    for (view.names.keys()) |key| if (std.mem.endsWith(u8, key, ".record")) {
        if (!descriptions.contains(key[0 .. key.len - 7])) return error.MissingExlr8Description;
    };
    var iter = descriptions.iterator();
    while (iter.next()) |entry| {
        const record = view.get(try std.fmt.bufPrint(&buf, "{s}.record", .{entry.key_ptr.*})) orelse
            return error.Exlr8DescriptionWithoutMatrix;
        _ = try reconcile(try description(view, entry.value_ptr.*), try fields(record));
    }
    return reconcile(try description(view, descriptions.get(name) orelse return error.MissingExlr8Description), values);
}
fn reconcile(described: dense.Record, values: [8]i64) !dense.Record {
    var r = described;
    r.out = std.math.cast(usize, values[1]) orelse return error.BadExlr8Record;
    r.in = std.math.cast(usize, values[2]) orelse return error.BadExlr8Record;
    const expected = [8]i64{ if (r.format == .int8) 0 else @backingInt(r.format), values[1], values[2], if (r.halves & 1 != 0 or values[3] < 0) -@as(i64, r.halves) else r.k, @backingInt(r.side), @intCast(r.channels), r.rotation, r.solve };
    for (values, expected, 0..) |actual, wanted, i| {
        if (i != 1 and i != 2 and actual != 0 and actual != wanted) return error.Exlr8LegacyDisagreement;
    }
    if (r.in == 0 or r.out == 0) return error.BadExlr8Record;
    return r;
}
fn description(view: meta.View, value: meta.Value) !dense.Record {
    const obj = try meta.object(value);
    var keys = obj.iterator();
    while (keys.next()) |key| {
        for ([_][]const u8{ "format", "side", "unit", "rotation", "solve" }) |known| {
            if (std.mem.eql(u8, key.key_ptr.*, known)) break;
        } else return error.UnsupportedExlr8DescriptionKey;
    }
    var r: dense.Record = .{ .format = .fp32, .out = 0, .in = 0, .k = 0, .side = .replicated, .channels = 0, .rotation = 0, .solve = 0 };
    const format = try meta.string(obj.get("format"));
    if (std.mem.startsWith(u8, format, "trellis ") or std.mem.startsWith(u8, format, "row-trellis ")) {
        const row = std.mem.startsWith(u8, format, "row-");
        const t = try T.parse(format[if (row) @as(usize, 12) else 8..], .pmcgx_f16);
        r.format = if (row) .row_trellis else .trellis;
        r.halves = t.halves;
        r.k = t.halves / 2;
    } else if (std.mem.startsWith(u8, format, "int8 g")) {
        r.format = .int8;
        r.group = std.fmt.parseInt(u8, format[6..], 10) catch return error.UnsupportedExlr8Format;
        if (r.group < 16 or r.group > 128 or !std.math.isPowerOfTwo(r.group)) return error.UnsupportedExlr8Format;
    } else {
        const names = [_][]const u8{ "int4 g32", "mxfp8", "fp8 b128", "fp8 row", "bf16", "fp32", "fp8 b32" };
        const formats = [_]dense.Format{ .int4, .mxfp8, .fp8_block, .fp8_row, .bf16, .fp32, .fp8_b32 };
        for (names, formats) |text, f| {
            if (std.mem.eql(u8, format, text)) {
                r.format = f;
                break;
            }
        } else return error.UnsupportedExlr8Format;
    }
    const side = try meta.string(obj.get("side"));
    r.side = if (std.mem.eql(u8, side, "replicated")) .replicated else if (std.mem.eql(u8, side, "out")) .output else if (std.mem.eql(u8, side, "in")) .input else return error.UnsupportedExlr8Side;
    if (obj.get("unit")) |unit| {
        if (r.side == .replicated or unit != .integer or unit.integer <= 0) return error.BadExlr8Unit;
        r.channels = std.math.cast(usize, unit.integer) orelse return error.BadExlr8Unit;
    } else if (r.side != .replicated) return error.BadExlr8Unit;
    const solve = try meta.string(obj.get("solve"));
    r.solve = if (std.mem.eql(u8, solve, "hessian")) 1 else if (std.mem.eql(u8, solve, "rtn") or
        std.mem.eql(u8, solve, "copy")) 0 else return error.UnsupportedExlr8Solve;
    if (obj.get("rotation")) |rotation| {
        if (r.format != .trellis and r.format != .row_trellis) return error.BadExlr8Rotation;
        const name = try meta.string(rotation);
        if (!std.mem.eql(u8, name, "own")) {
            var names = std.mem.splitScalar(u8, if (view.meta.get("rotations")) |v| try meta.string(v) else "attn_in,q_resid,mlp_in", ',');
            var index: u8 = 1;
            while (names.next()) |text| : (index = std.math.add(u8, index, 1) catch return error.BadExlr8Rotation) {
                if (std.mem.eql(u8, name, std.mem.trim(u8, text, " "))) {
                    r.rotation = index;
                    break;
                }
            } else return error.BadExlr8Rotation;
        }
    }
    if (r.format == .row_trellis and (r.side != .output or r.channels != 1)) return error.BadExlr8RowTrellis;
    return r;
}
