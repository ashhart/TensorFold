//! Fake EXLR8 release folders for host tests: the releases' file and tensor names on small shapes, and a plain twin.
const std = @import("std");
const st = @import("core").safetensors;
const config = @import("config.zig");
const names = @import("names.zig");
const io = std.testing.io;

pub const Item = struct { name: []const u8, dtype: []const u8, shape: []const usize, bytes: ?[]const u8 = null };

fn bytesOf(item: Item) usize {
    var n = (st.DType.parse(item.dtype) orelse unreachable).size();
    for (item.shape) |d| n *= d;
    return n;
}

/// The 8-byte length and the header text; `meta` is the raw `__metadata__` object.
fn header(mem: std.mem.Allocator, items: []const Item, meta: ?[]const u8) ![]u8 {
    var h: std.ArrayList(u8) = .empty;
    try h.appendNTimes(mem, 0, 8);
    try h.append(mem, '{');
    if (meta) |m| try h.print(mem, "\"__metadata__\":{s}", .{m});
    var at: usize = 0;
    for (items, 0..) |item, i| {
        try h.print(mem, "{s}\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[", .{ if (i > 0 or meta != null) "," else "", item.name, item.dtype });
        for (item.shape, 0..) |d, j| try h.print(mem, "{s}{d}", .{ if (j > 0) "," else "", d });
        try h.print(mem, "],\"data_offsets\":[{d},{d}]}}", .{ at, at + bytesOf(item) });
        at += bytesOf(item);
    }
    try h.append(mem, '}');
    std.mem.writeInt(u64, h.items[0..8], h.items.len - 8, .little);
    return h.items;
}

/// A whole safetensors image; items without bytes read as zeros.
pub fn image(mem: std.mem.Allocator, items: []const Item, meta: ?[]const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    try out.appendSlice(mem, try header(mem, items, meta));
    for (items) |item| if (item.bytes) |b| try out.appendSlice(mem, b) else try out.appendNTimes(mem, 0, bytesOf(item));
    return out.items;
}

/// A file holding only the header; its length covers the data, which reads as zeros without being written.
pub fn sparse(tmp: std.testing.TmpDir, mem: std.mem.Allocator, path: []const u8, items: []const Item, meta: ?[]const u8) !void {
    const h = try header(mem, items, meta);
    var total: u64 = h.len;
    for (items) |item| total += bytesOf(item);
    const file = try tmp.dir.createFile(io, path, .{});
    defer file.close(io);
    try file.writePositionalAll(io, h, 0);
    try file.setLength(io, total);
}

pub fn write(tmp: std.testing.TmpDir, path: []const u8, data: []const u8) !void {
    try tmp.dir.writeFile(io, .{ .sub_path = path, .data = data });
}

/// The tiny Mini config with a 512-token vocabulary and the releases' inherited ModelOpt quantization_config.
pub fn configText(mem: std.mem.Allocator) ![]const u8 {
    var text: []const u8 = @import("config_test.zig").tiny_mini;
    const edits = [_][2][]const u8{
        .{ "\"vocab_size\": 201024", "\"vocab_size\": 512" },
        .{ "\"unpadded_vocab_size\": 200058", "\"unpadded_vocab_size\": 500" },
        .{ "\"eos_token_id\": 200006", "\"eos_token_id\": 499" },
        .{ "\"vision_config\": {", "\"quantization_config\": {\"quant_method\": \"modelopt\", \"quant_algo\": \"NVFP4\"},\n  \"vision_config\": {" },
    };
    for (edits) |e| text = try std.mem.replaceOwned(u8, mem, text, e[0], e[1]);
    return text;
}

/// Every non-expert tensor the map gives `c`, each filled with its own byte pattern.
pub fn nonexperts(mem: std.mem.Allocator, c: *const config.Config) ![]Item {
    const Sink = struct {
        mem: std.mem.Allocator,
        items: std.ArrayList(Item) = .empty,
        pub fn put(s: *@This(), name: []const u8, dtype: st.DType, dims: []const u64) !void {
            const shape = try s.mem.alloc(usize, dims.len);
            for (shape, dims) |*o, d| o.* = @intCast(d);
            var item: Item = .{ .name = try s.mem.dupe(u8, name), .dtype = tag(dtype), .shape = shape };
            const b = try s.mem.alloc(u8, bytesOf(item));
            for (b, 0..) |*x, i| x.* = @truncate(i *% 31 +% s.items.items.len *% 7 +% 1);
            item.bytes = b;
            try s.items.append(s.mem, item);
        }
    };
    var sink: Sink = .{ .mem = mem };
    try names.all(c, &.{}, .nonexperts, &sink);
    return sink.items.items;
}

fn tag(d: st.DType) []const u8 {
    return switch (d) {
        .bf16 => "BF16",
        .f32 => "F32",
        else => unreachable,
    };
}

/// One manifest's JSON for E experts of U units over the layers; digits[l * E + e] is expert e's K in layer l.
pub fn manifest(mem: std.mem.Allocator, name: []const u8, extra: []const u8, experts: usize, units: usize, digits: []const u8) ![]u8 {
    var j: std.ArrayList(u8) = .empty;
    try j.print(mem, "{{\"format\":\"exlr8-v2-manifest\",\"name\":\"{s}\",\"version\":\"1\",\"model\":\"Inkling2LoopForConditionalGeneration\"{s},\"layers\":{{", .{ name, extra });
    for (0..digits.len / experts) |l| {
        try j.print(mem, "{s}\"{d}\":{{", .{ if (l > 0) "," else "", l });
        for ([_][]const u8{ "gate", "up", "down" }) |p| {
            try j.print(mem, "{s}\"{s}\":[", .{ if (p[0] == 'g') "" else ",", p });
            for (0..experts) |e| {
                const k = digits[l * experts + e];
                if (p[0] == 'd') {
                    try j.print(mem, "{s}{c}", .{ if (e > 0) "," else "", k });
                    continue;
                }
                try j.print(mem, "{s}[", .{if (e > 0) "," else ""});
                for (0..units) |u| try j.print(mem, "{s}{c}", .{ if (u > 0) "," else "", k });
                try j.append(mem, ']');
            }
            try j.append(mem, ']');
        }
        try j.append(mem, '}');
    }
    try j.appendSlice(mem, "}}");
    return j.items;
}

pub const trellis_meta = "{{\"format\":\"exlr8-v2\",\"contents\":\"trellis\",\"k\":\"{d}\",\"pad_halves\":\"false\"}}";

/// Layer files on `c`'s geometry: an index with every width's block, and one pmcgx width file per K in `ks`.
pub fn layer(tmp: std.testing.TmpDir, mem: std.mem.Allocator, root: []const u8, c: *const config.Text, l: usize, ks: []const u8) !void {
    const e: usize = c.experts;
    const u: usize = c.expert_inter / 128;
    const h: usize = c.hidden;
    var index: std.ArrayList(Item) = .empty;
    try index.append(mem, .{ .name = "signs.in", .dtype = "I8", .shape = try mem.dupe(usize, &.{h}) });
    try index.append(mem, .{ .name = "signs.out", .dtype = "I8", .shape = try mem.dupe(usize, &.{h}) });
    try index.append(mem, .{ .name = "heldout_tokens", .dtype = "I32", .shape = try mem.dupe(usize, &.{e}) });
    try index.append(mem, .{ .name = "__pad.0", .dtype = "U8", .shape = try mem.dupe(usize, &.{40}) });
    for ([_]u8{ 2, 3, 4 }) |k| {
        const blocks = [_]struct { []const u8, []const u8, []const usize }{
            .{ "index", "I64", &.{ e, 3, u, 2 } },       .{ "checksum", "U64", &.{ e, 3, u } },         .{ "gate.su_block", "F16", &.{ e, h / 128 } },
            .{ "up.su_block", "F16", &.{ e, h / 128 } }, .{ "down.sv_block", "F16", &.{ e, h / 128 } }, .{ "gate.svh", "F16", &.{ e, u * 128 } },
            .{ "up.svh", "F16", &.{ e, u * 128 } },      .{ "down.suh", "F16", &.{ e, u * 128 } },      .{ "err_gate", "F32", &.{ e, u } },
            .{ "err_up", "F32", &.{ e, u } },            .{ "err_down", "F32", &.{e} },
        };
        for (blocks) |b| try index.append(mem, .{ .name = try std.fmt.allocPrint(mem, "k{d}.{s}", .{ k, b[0] }), .dtype = b[1], .shape = try mem.dupe(usize, b[2]) });
    }
    try sparse(tmp, mem, try std.fmt.allocPrint(mem, "{s}/experts/exlr8-layer-{d:0>3}.index.safetensors", .{ root, l }), index.items, null);
    for (ks) |k| {
        var t: [3]Item = undefined;
        for (&t, [_][]const u8{ "gate", "up", "down" }) |*x, p| x.* = .{ .name = try std.fmt.allocPrint(mem, "trellis.{s}.pmcgx", .{p}), .dtype = "U8", .shape = try mem.dupe(usize, &.{e * u * h * 16 * k}) };
        const meta = try std.fmt.allocPrint(mem, trellis_meta, .{k});
        try sparse(tmp, mem, try std.fmt.allocPrint(mem, "{s}/experts/exlr8-layer-{d:0>3}.k{d}.safetensors", .{ root, l, k }), &t, meta);
    }
}

pub const Folders = struct { plain: []const u8, release: []const u8 };

/// plain/: config and model.safetensors. release/: the cards' layout with bit325 (mixed K2/K3) and k2 manifests.
pub fn folders(tmp: std.testing.TmpDir, mem: std.mem.Allocator, c: *const config.Config) !Folders {
    const items = try nonexperts(mem, c);
    const text = try configText(mem);
    for ([_][]const u8{ "plain", "release/manifests", "release/experts" }) |d| try tmp.dir.createDirPath(io, d);
    try write(tmp, "plain/config.json", text);
    try write(tmp, "plain/model.safetensors", try image(mem, items, null));
    try write(tmp, "release/config.json", text);
    try write(tmp, "release/model-nonexperts.safetensors", try image(mem, items, null));
    var map: std.ArrayList(u8) = .empty;
    try map.appendSlice(mem, "{\"metadata\":{},\"weight_map\":{");
    for (items, 0..) |item, i| try map.print(mem, "{s}\"{s}\":\"model-nonexperts.safetensors\"", .{ if (i > 0) "," else "", item.name });
    try map.appendSlice(mem, "}}");
    try write(tmp, "release/model.safetensors.index.json", map.items);
    try write(tmp, "release/dflash2-melded.safetensors", try image(mem, &.{.{ .name = "fc.weight.qs", .dtype = "U8", .shape = &.{4} }}, "{\"format\":\"gr8-ink2-dflash2-melded-v1\"}"));
    const e: usize = c.text.experts;
    const mixed = try mem.alloc(u8, c.text.layers * e);
    for (mixed, 0..) |*d, i| d.* = if ((i / e + i % e) % 2 == 0) '2' else '3';
    const units = c.text.expert_inter / 128;
    try write(tmp, "release/manifests/exlr8-manifest-bit325.json", try manifest(mem, "bit325", "", e, units, mixed));
    const k2 = try mem.alloc(u8, mixed.len);
    @memset(k2, '2');
    try write(tmp, "release/manifests/exlr8-manifest-k2.json", try manifest(mem, "k2", "", e, units, k2));
    const root = try tmp.dir.realPathFileAlloc(io, ".", mem);
    const release = try std.fmt.allocPrint(mem, "{s}/release", .{root});
    for (0..c.text.layers) |l| try layer(tmp, mem, "release", &c.text, l, &.{ 2, 3 });
    return .{ .plain = try std.fmt.allocPrint(mem, "{s}/plain", .{root}), .release = release };
}
