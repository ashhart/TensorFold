//! Sparse synthetic releases keep real expert geometry without allocating all unused expert payloads.
const std = @import("std");
const meta = @import("exlr8_metadata.zig");
const codec = @import("exlr8_codec.zig");
const xxh = @import("xxhash64.zig");
const io = std.testing.io;
pub const Builder = struct {
    a: std.mem.Allocator,
    header: std.ArrayList(u8),
    chunks: std.ArrayList(struct { at: usize, bytes: []const u8 }) = .empty,
    cursor: usize = 0,
    pads: usize = 0,

    pub fn init(a: std.mem.Allocator, metadata: []const u8) !Builder {
        var b: Builder = .{ .a = a, .header = .empty };
        try b.header.print(a, "{{\"__metadata__\":{s}", .{metadata});
        return b;
    }
    fn entry(b: *Builder, name: []const u8, dtype: []const u8, shape: []const usize, bytes: usize) !usize {
        const text = try std.json.Stringify.valueAlloc(b.a, .{ .dtype = dtype, .shape = shape, .data_offsets = .{ b.cursor, b.cursor + bytes } }, .{});
        const quoted = try std.json.Stringify.valueAlloc(b.a, name, .{});
        try b.header.print(b.a, ",{s}:{s}", .{ quoted, text });
        const start = b.cursor;
        b.cursor += bytes;
        return start;
    }
    pub fn add(b: *Builder, name: []const u8, dtype: []const u8, shape: []const usize, data: ?[]const u8, len: usize) !usize {
        const aligned = std.mem.alignForward(usize, b.cursor, 65536);
        if (aligned > b.cursor) {
            const gap = aligned - b.cursor;
            const pad = try std.fmt.allocPrint(b.a, "__pad.{d}", .{b.pads});
            b.pads += 1;
            _ = try b.entry(pad, "U8", &.{gap}, gap);
        }
        const start = try b.entry(name, dtype, shape, len);
        if (data) |bytes| try b.chunks.append(b.a, .{ .at = start, .bytes = bytes });
        return 65536 + start;
    }
    pub fn write(b: *Builder, dir: std.Io.Dir, path: []const u8) !void {
        try b.header.append(b.a, '}');
        if (b.header.items.len > 65528) return error.FixtureHeaderTooLarge;
        const header = try b.a.alloc(u8, 65536);
        @memset(header, ' ');
        std.mem.writeInt(u64, header[0..8], 65528, .little);
        @memcpy(header[8..][0..b.header.items.len], b.header.items);
        const f = try dir.createFile(io, path, .{});
        defer f.close(io);
        try f.setLength(io, 65536 + b.cursor);
        try f.writePositionalAll(io, header, 0);
        for (b.chunks.items) |chunk| try f.writePositionalAll(io, chunk.bytes, 65536 + chunk.at);
    }
};

pub fn layer(a: std.mem.Allocator, dir: std.Io.Dir, hidden: usize, intermediate: usize, experts: usize, t: codec.Trellis) !void {
    return layerBooks(a, dir, hidden, intermediate, experts, t, false);
}
pub fn layerBooks(a: std.mem.Allocator, dir: std.Io.Dir, hidden: usize, intermediate: usize, experts: usize, t: codec.Trellis, mixed: bool) !void {
    return layerFormat(a, dir, hidden, intermediate, experts, t, mixed, 3);
}
pub fn layerFormat(a: std.mem.Allocator, dir: std.Io.Dir, hidden: usize, intermediate: usize, experts: usize, t: codec.Trellis, mixed: bool, projections: usize) !void {
    try dir.createDirPath(io, "experts");
    var key: [16]u8 = undefined;
    const store: meta.Store = .{ .trellis = t.halves };
    const width = try a.dupe(u8, try store.name(&key));
    const value = @as(f64, @floatFromInt(t.halves)) / 2;
    const description = switch (t.book) {
        .mcg => "mcg 0xCBAC1FED, E4M3 rounding",
        .mul1 => "mul1 0x83DCD12D, E4M3 rounding",
        .pmcgx => "pmcgx V2 L20 0xCBAC1FED 0xBCA14C51, E4M3 rounding",
        .pmul1x_f16 => "pmul1x-f16 V2 L20 0x13755EC1 0xF8D9B559, fp16",
        else => return error.FixtureCodebook,
    };
    const wm = try std.json.Stringify.valueAlloc(a, .{ .format = "exlr8-v2", .contents = "trellis", .codebook = if (mixed) "mix" else description, .codebooks = if (mixed) "mcg 0xCBAC1FED, E4M3 rounding; pmcgx V2 L20 0xCBAC1FED 0xBCA14C51, E4M3 rounding" else description, .pad_halves = "false" }, .{});
    var weights = try Builder.init(a, wm);
    const unit_bytes = try store.unitBytes(hidden);
    const units = intermediate / 128;
    const total = experts * units * unit_bytes;
    const seed = try a.alloc(u8, unit_bytes);
    const zeros = try a.alloc(u8, unit_bytes);
    @memset(zeros, 0);
    for (seed, 0..) |*byte, i| byte.* = @truncate(37 * i + 11);
    var offsets: [3]usize = undefined;
    for ([_][]const u8{ "gate", "up", "down" }, 0..) |proj, p| {
        if (projections == 2 and p == 0) continue;
        const name = try std.fmt.allocPrint(a, "trellis.{s}{s}{s}", .{ proj, if (mixed or t.book != .mcg) "." else "", if (mixed) "mix" else if (t.book == .mcg) "" else t.book.name() });
        offsets[p] = try weights.add(name, "U8", &.{total}, null, total);
        try weights.chunks.append(a, .{ .at = offsets[p] - 65536, .bytes = seed });
    }
    if (mixed) {
        const ids = try a.alloc(u8, experts);
        for (ids, 0..) |*id, e| id.* = @intCast(e % 2);
        _ = try weights.add("trellis.codebook", "U8", &.{experts}, ids, ids.len);
    }
    try weights.write(dir, try std.fmt.allocPrint(a, "experts/exlr8-layer-000.{s}.safetensors", .{width}));
    const im = try std.fmt.allocPrint(a, "{{\"format\":\"exlr8-v2\",\"contents\":\"index\",\"widths\":\"{d}\",\"shared_widths\":\"\"}}", .{value});
    var index = try Builder.init(a, im);
    const signs = try a.alloc(u8, hidden);
    @memset(signs, 1);
    _ = try index.add("signs.in", "I8", &.{hidden}, signs, hidden);
    _ = try index.add("signs.out", "I8", &.{hidden}, signs, hidden);
    const pairs = try a.alloc(u8, experts * projections * units * 16);
    const sums = try a.alloc(u8, experts * projections * units * 8);
    const chan = try a.alloc(f16, experts * intermediate);
    const block = try a.alloc(f16, experts * hidden / 128);
    @memset(chan, 1);
    @memset(block, 1);
    var checks: [4]u64 = undefined;
    for (0..2) |id| for ([_][]const u8{ zeros, seed }, 0..) |bytes, which| {
        var h = xxh.Hasher.init(0);
        h.update(bytes);
        h.update(std.mem.sliceAsBytes(chan[0..128]));
        h.update(std.mem.sliceAsBytes(block[0 .. hidden / 128]));
        if (mixed) h.update(&.{@intCast(id)});
        checks[2 * id + which] = h.final();
    };
    for (0..experts) |e| for (0..projections) |p| for (0..units) |u| {
        const at = (e * projections + p) * units + u;
        std.mem.writeInt(u64, pairs[at * 16 ..][0..8], offsets[if (projections == 2) p + 1 else p] + (e * units + u) * unit_bytes, .little);
        std.mem.writeInt(u64, pairs[at * 16 + 8 ..][0..8], unit_bytes, .little);
        std.mem.writeInt(u64, sums[at * 8 ..][0..8], checks[(if (mixed) 2 * (e % 2) else 0) + @intFromBool(e == 0 and u == 0)], .little);
    };
    _ = try index.add(try std.fmt.allocPrint(a, "{s}.index", .{width}), "I64", &.{ experts, projections, units, 2 }, pairs, pairs.len);
    _ = try index.add(try std.fmt.allocPrint(a, "{s}.checksum", .{width}), "U64", &.{ experts, projections, units }, sums, sums.len);
    for ([_][]const u8{ "gate", "up", "down" }) |proj| {
        if (projections == 2 and std.mem.eql(u8, proj, "gate")) continue;
        _ = try index.add(try std.fmt.allocPrint(a, "{s}.{s}.{s}", .{ width, proj, if (std.mem.eql(u8, proj, "down")) "suh" else "svh" }), "F16", &.{ experts, intermediate }, std.mem.sliceAsBytes(chan), chan.len * 2);
        _ = try index.add(try std.fmt.allocPrint(a, "{s}.{s}.{s}", .{ width, proj, if (std.mem.eql(u8, proj, "down")) "sv_block" else "su_block" }), "F16", &.{ experts, hidden / 128 }, std.mem.sliceAsBytes(block), block.len * 2);
    }
    try index.write(dir, "experts/exlr8-layer-000.index.safetensors");
}

/// One MoE layer's routed experts and shared expert, each at its own trellis width and units.
pub const Split = struct {
    hidden: usize,
    experts: usize,
    routed: Group,
    shared: Group,
    /// One index entry written absent (offset -1, no bytes), as a pack that lost that expert-half.
    missing: ?Missing = null,

    pub const Group = struct { intermediate: usize, trellis: codec.Trellis, widths: []const u8 };
    pub const Missing = struct { shared: bool, expert: usize = 0, proj: usize, unit: usize };
};

/// One layer at one trellis width, its routed experts and its shared expert, as `Manifest.loadHome` reads them.
pub fn layerShared(a: std.mem.Allocator, dir: std.Io.Dir, hidden: usize, intermediate: usize, experts: usize, t: codec.Trellis, widths_text: []const u8) !void {
    const g: Split.Group = .{ .intermediate = intermediate, .trellis = t, .widths = widths_text };
    return layerSplit(a, dir, .{ .hidden = hidden, .experts = experts, .routed = g, .shared = g });
}

/// Layer 3's index and weights files; the shared expert's tensors share the routed file when both widths match.
pub fn layerSplit(a: std.mem.Allocator, dir: std.Io.Dir, s: Split) !void {
    try dir.createDirPath(io, "experts");
    if (s.routed.trellis.book != .mcg or s.shared.trellis.book != .mcg) return error.FixtureCodebook;
    const wm = try std.json.Stringify.valueAlloc(a, .{ .format = "exlr8-v2", .contents = "trellis", .codebook = "mcg 0xCBAC1FED, E4M3 rounding", .pad_halves = "false" }, .{});
    var routed_weights = try Builder.init(a, wm);
    var own_shared_weights = try Builder.init(a, wm);
    const same = s.routed.trellis.halves == s.shared.trellis.halves;
    const shared_weights = if (same) &routed_weights else &own_shared_weights;
    const im = try std.fmt.allocPrint(a, "{{\"format\":\"exlr8-v2\",\"contents\":\"index\",\"widths\":\"{s}\",\"shared_widths\":\"{s}\"}}", .{ s.routed.widths, s.shared.widths });
    var index = try Builder.init(a, im);
    const signs = try a.alloc(u8, s.hidden);
    @memset(signs, 1);
    _ = try index.add("signs.in", "I8", &.{s.hidden}, signs, s.hidden);
    _ = try index.add("signs.out", "I8", &.{s.hidden}, signs, s.hidden);
    const routed_width = try group(a, &index, &routed_weights, s, false);
    const shared_width = try group(a, &index, shared_weights, s, true);
    try routed_weights.write(dir, try std.fmt.allocPrint(a, "experts/exlr8-layer-003.{s}.safetensors", .{routed_width}));
    if (!same) try own_shared_weights.write(dir, try std.fmt.allocPrint(a, "experts/exlr8-layer-003.{s}.safetensors", .{shared_width}));
    try index.write(dir, "experts/exlr8-layer-003.index.safetensors");
}

/// One expert group's weights and index tensors (`shared.` names for the shared expert); returns its width's name.
fn group(a: std.mem.Allocator, index: *Builder, weights: *Builder, s: Split, shared: bool) ![]const u8 {
    const g = if (shared) s.shared else s.routed;
    const experts: usize = if (shared) 1 else s.experts;
    const prefix = if (shared) "shared." else "";
    var key: [16]u8 = undefined;
    const store: meta.Store = .{ .trellis = g.trellis.halves };
    const width = try a.dupe(u8, try store.name(&key));
    const unit_bytes = try store.unitBytes(s.hidden);
    const units = g.intermediate / 128;
    const total = experts * units * unit_bytes;
    const seed = try a.alloc(u8, unit_bytes);
    for (seed, 0..) |*byte, i| byte.* = @truncate(37 * i + 11);
    var offsets: [3]usize = undefined;
    for ([_][]const u8{ "gate", "up", "down" }, 0..) |proj, p| {
        offsets[p] = try weights.add(try std.fmt.allocPrint(a, "{s}trellis.{s}", .{ prefix, proj }), "U8", &.{total}, null, total);
        try weights.chunks.append(a, .{ .at = offsets[p] - 65536, .bytes = seed });
    }
    const chan = try a.alloc(f16, experts * g.intermediate);
    const block = try a.alloc(f16, experts * s.hidden / 128);
    @memset(chan, 1);
    @memset(block, 1);
    var h = xxh.Hasher.init(0);
    h.update(seed);
    h.update(std.mem.sliceAsBytes(chan[0..128]));
    h.update(std.mem.sliceAsBytes(block[0 .. s.hidden / 128]));
    const check = h.final();
    const pairs = try a.alloc(u8, experts * 3 * units * 16);
    const sums = try a.alloc(u8, experts * 3 * units * 8);
    for (0..experts) |e| for (0..3) |p| for (0..units) |u| {
        const at = (e * 3 + p) * units + u;
        std.mem.writeInt(u64, pairs[at * 16 ..][0..8], offsets[p] + (e * units + u) * unit_bytes, .little);
        std.mem.writeInt(u64, pairs[at * 16 + 8 ..][0..8], unit_bytes, .little);
        std.mem.writeInt(u64, sums[at * 8 ..][0..8], check, .little);
    };
    if (s.missing) |m| if (m.shared == shared) {
        const at = (m.expert * 3 + m.proj) * units + m.unit;
        std.mem.writeInt(i64, pairs[at * 16 ..][0..8], -1, .little);
        std.mem.writeInt(i64, pairs[at * 16 + 8 ..][0..8], 0, .little);
    };
    _ = try index.add(try std.fmt.allocPrint(a, "{s}{s}.index", .{ prefix, width }), "I64", &.{ experts, 3, units, 2 }, pairs, pairs.len);
    _ = try index.add(try std.fmt.allocPrint(a, "{s}{s}.checksum", .{ prefix, width }), "U64", &.{ experts, 3, units }, sums, sums.len);
    for ([_][]const u8{ "gate", "up", "down" }) |proj| {
        const down = std.mem.eql(u8, proj, "down");
        _ = try index.add(try std.fmt.allocPrint(a, "{s}{s}.{s}.{s}", .{ prefix, width, proj, if (down) "suh" else "svh" }), "F16", &.{ experts, g.intermediate }, std.mem.sliceAsBytes(chan), chan.len * 2);
        _ = try index.add(try std.fmt.allocPrint(a, "{s}{s}.{s}.{s}", .{ prefix, width, proj, if (down) "sv_block" else "su_block" }), "F16", &.{ experts, s.hidden / 128 }, std.mem.sliceAsBytes(block), block.len * 2);
    }
    return width;
}

pub fn native(a: std.mem.Allocator, dir: std.Io.Dir, store: meta.Store) !void {
    try dir.createDirPath(io, "experts");
    const bytes = try a.alloc(u8, try store.unitBytes(128));
    @memset(bytes, 3);
    const metadata = .{ .format = "exlr8-v4", .hidden_size = "128", .moe_intermediate_size = "128", .n_routed_experts = "2", .num_hidden_layers = "1", .first_moe_layer = "0", .pad_halves = "true" };
    const md = try std.json.Stringify.valueAlloc(a, metadata, .{});
    var weights = try Builder.init(a, md);
    var key: [16]u8 = undefined;
    const name = try a.dupe(u8, try store.name(&key));
    var offsets: [3]usize = undefined;
    for ([_][]const u8{ "gate", "up", "down" }, 0..) |proj, p| {
        const joined = try a.alloc(u8, 2 * bytes.len);
        @memcpy(joined[0..bytes.len], bytes);
        @memcpy(joined[bytes.len..], bytes);
        offsets[p] = try weights.add(try std.fmt.allocPrint(a, "{s}.{s}", .{ name, proj }), "U8", &.{joined.len}, joined, joined.len);
    }
    try weights.write(dir, try std.fmt.allocPrint(a, "experts/exlr8-layer-000.{s}.safetensors", .{name}));
    const im = try std.fmt.allocPrint(a, "{{\"format\":\"exlr8-v4\",\"hidden_size\":\"128\",\"moe_intermediate_size\":\"128\",\"n_routed_experts\":\"2\",\"stores\":\"{s}\"}}", .{name});
    var index = try Builder.init(a, im);
    var pairs: [2 * 3 * 2]i64 = undefined;
    var sums: [2 * 3]u64 = @splat(xxh.hash(0, bytes));
    for (0..2) |e| for (0..3) |p| {
        pairs[(e * 3 + p) * 2] = @intCast(offsets[p] + e * bytes.len);
        pairs[(e * 3 + p) * 2 + 1] = @intCast(bytes.len);
    };
    _ = try index.add(try std.fmt.allocPrint(a, "{s}.index", .{name}), "I64", &.{ 2, 3, 1, 2 }, std.mem.sliceAsBytes(&pairs), @sizeOf(@TypeOf(pairs)));
    _ = try index.add(try std.fmt.allocPrint(a, "{s}.checksum", .{name}), "U64", &.{ 2, 3, 1 }, std.mem.sliceAsBytes(&sums), @sizeOf(@TypeOf(sums)));
    try index.write(dir, "experts/exlr8-layer-000.index.safetensors");
}
