//! Deterministic paired checkpoints: common nonzero EXL3 matrices, encoded ngrams and independently expanded BF16.
const std = @import("std");
const cfg = @import("config.zig");
const w = @import("weights.zig");
const f = @import("reader_fixture.zig");
const builder = @import("exl3_checkpoint_test.zig");
const ng = @import("hybrid_ngram");
pub const table = "model.language_model.layers.0.ple.ple_embedding.ngram_embedding";
const prefix = "model.language_model.layers.0.ple.ple_embedding";
pub const width: usize = 128;
pub const heads: usize = 4;
pub const parts: usize = 4;

pub const Pair = struct {
    config: []const u8,
    common: []const f.Item,
    encoded: []const f.Item,
    expanded: []const f.Item,
    expected: []const u16,
    sizes: []const usize,
    offsets: []const usize,
    rows: usize,
    shard_rows: usize,
    k: u8,
    pub fn metadata(p: Pair, a: std.mem.Allocator) ![]u8 {
        return std.fmt.allocPrint(a, "{{\"format\":\"exl3_ngram_trellis\",\"version\":\"1\",\"codebook\":\"mul1\",\"row_dim\":\"128\",\"K\":\"{d}\"}}", .{p.k});
    }
    pub fn sidecar(p: Pair, a: std.mem.Allocator, items: []const f.Item, meta: ?[]const u8) ![]u8 {
        return f.image(a, items, meta orelse try p.metadata(a));
    }
    pub fn write(p: Pair, dir: std.Io.Dir, io: std.Io, a: std.mem.Allocator, encoded: bool) !void {
        try dir.writeFile(io, .{ .sub_path = "config.json", .data = p.config });
        const items = if (encoded) p.common else try std.mem.concat(a, f.Item, &.{ p.common, p.expanded });
        try dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = try f.image(a, items, null) });
        if (encoded) try dir.writeFile(io, .{ .sub_path = "ngram_embedding.safetensors", .data = try p.sidecar(a, p.encoded, null) });
    }
};
fn item(a: std.mem.Allocator, list: *std.ArrayList(f.Item), name: []const u8, dtype: []const u8, dims: []const usize, bytes: []const u8) !void {
    var shape: w.Shape = .{ .rank = @intCast(dims.len) };
    @memcpy(shape.dims[0..dims.len], dims);
    try list.append(a, .{ .name = name, .dtype = dtype, .shape = shape, .bytes = bytes });
}
fn integer(a: std.mem.Allocator, values: []const usize) ![]u8 {
    const bytes = try a.alloc(u8, values.len * 8);
    for (values, 0..) |v, i| std.mem.writeInt(i64, bytes[i * 8 ..][0..8], @intCast(v), .little);
    return bytes;
}
fn half(bytes: []const u8) f32 {
    return @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bytes[0..2], .little))));
}
/// Bit-at-a-time ring read, chronological symbols, literal MUL1 arithmetic; no production codec/conversion calls.
pub fn expand(row: []const u8, bias: []const u8, k: u8, out: []u16) void {
    for (out, 0..) |*value, col| {
        var state: u32 = 0;
        var back: usize = 16 / k;
        while (back > 0) {
            back -= 1;
            const at = (col + width - back) % width;
            var symbol: u32 = 0;
            for (0..k) |bit| {
                const b = at * k + bit;
                symbol |= @as(u32, (row[2 + b / 8] >> @intCast(b % 8)) & 1) << @intCast(bit);
            }
            state = (state << @intCast(k)) | symbol;
        }
        const mixed = state *% @as(u32, 0x83dcd12d);
        var sum: u32 = 1024;
        for (0..4) |i| sum += (mixed >> @intCast(8 * i)) & 255;
        const book: f16 = @floatCast(@as(f64, @floatFromInt(sum)) * @as(f64, half(&.{ 0xee, 0x1e })) + @as(f64, half(&.{ 0x31, 0xc9 })));
        const decoded: f16 = @floatCast(@mulAdd(f32, @as(f32, @floatCast(book)), half(row), half(bias[col * 2 ..])));
        const bits: u32 = @bitCast(@as(f32, @floatCast(decoded)));
        var top: u16 = @truncate(bits >> 16);
        const tail: u16 = @truncate(bits);
        if (tail > 0x8000 or (tail == 0x8000 and top & 1 != 0)) top +%= 1;
        value.* = top;
    }
}

/// Allocate in a caller-owned arena; both model files reuse exactly the same common tensor bytes and config.
pub fn make(a: std.mem.Allocator, k: u8) !Pair {
    if (k != 4 and k != 8) return error.BadFixtureWidth;
    const text = try builder.miaConfig(a, "{\"quant_method\":\"exl3\",\"codebook\":\"mul1\",\"out_scales\":true}");
    const config = try std.mem.replaceOwned(u8, a, text, "\"split_ngram_parts\": 2", "\"split_ngram_parts\": 4");
    var p: cfg.Problem = .{};
    var c = try cfg.parse(a, config, &p);
    defer c.deinit();
    var sink: builder.Exl3Sink = .{ .mem = a, .c = &c, .nonzero = true };
    try w.walkLayout(&c, .conditional, .bf16, .safetensors, &sink, &p);
    var common: std.ArrayList(f.Item) = .empty;
    var encoded: std.ArrayList(f.Item) = .empty;
    var expanded: std.ArrayList(f.Item) = .empty;
    for (sink.items.items) |v| if (!std.mem.startsWith(u8, v.name, prefix ++ ".")) {
        try common.append(a, v);
    } else if (std.mem.endsWith(u8, v.name, "layer_multipliers")) {
        try expanded.append(a, v);
        try item(a, &encoded, table ++ ".layer_multipliers", "I64", &.{c.ngram}, v.bytes);
    };
    const sizes = try a.alloc(usize, heads);
    const offsets = try a.alloc(usize, heads);
    var prime: u64 = c.ngram_vocab - 1;
    var count: usize = 0;
    for (sizes, offsets) |*size, *offset| {
        prime = try ng.nextPrime(prime);
        size.* = @intCast(prime);
        offset.* = count;
        count += size.*;
    }
    const rows = try ng.tableRows(c.ngram_vocab, heads, 0, c.ngram_divisor);
    if (rows != count or rows % parts != 0 or c.ple_dim != heads * width) return error.BadFixtureGeometry;
    const size_bytes = try integer(a, sizes);
    const offset_bytes = try integer(a, offsets);
    try item(a, &encoded, table ++ ".head_vocab_sizes", "I64", &.{heads}, size_bytes);
    try item(a, &encoded, table ++ ".head_offsets", "I64", &.{heads}, offset_bytes);
    try item(a, &expanded, prefix ++ ".ngram_heads_vocab_sizes", "I64", &.{heads}, size_bytes);
    try item(a, &expanded, prefix ++ ".ngram_heads_offsets", "I64", &.{heads}, offset_bytes);
    const biases = try a.alloc(u8, heads * width * 2);
    for (0..heads) |head| for (0..width) |col| {
        const v: f16 = @floatCast(@as(f32, @floatFromInt(head + 1)) / 64 + @as(f32, @floatFromInt(@as(i32, @intCast(col % 9)) - 4)) / 128);
        std.mem.writeInt(u16, biases[(head * width + col) * 2 ..][0..2], @bitCast(v), .little);
    };
    try item(a, &encoded, table ++ ".head_bias", "F16", &.{ heads, width }, biases);
    const expected = try a.alloc(u16, rows * width);
    const stride = 2 + width * k / 8;
    const shard_rows = rows / parts;
    for (0..parts) |shard| {
        const codes = try a.alloc(u8, shard_rows * stride);
        const bf16 = try a.alloc(u8, shard_rows * width * 2);
        @memset(codes, 0);
        for (0..shard_rows) |local| {
            const row = shard * shard_rows + local;
            const bytes = codes[local * stride ..][0..stride];
            const scale: f16 = @floatCast(@as(f32, @floatFromInt(2 + row % 5)) / 64);
            std.mem.writeInt(u16, bytes[0..2], @bitCast(scale), .little);
            for (0..width) |col| {
                const symbol: u8 = @truncate((row * 7 + col * 3 + col / 7 + (col * row) % 11) & ((@as(usize, 1) << @intCast(k)) - 1));
                const bit = col * k;
                bytes[2 + bit / 8] |= symbol << @intCast(bit % 8);
            }
            const head = for (sizes, offsets, 0..) |size, offset, h| {
                if (row >= offset and row < offset + size) break h;
            } else return error.BadFixtureHead;
            const out = expected[row * width ..][0..width];
            expand(bytes, biases[head * width * 2 ..][0 .. width * 2], k, out);
            for (out, 0..) |v, col| std.mem.writeInt(u16, bf16[(local * width + col) * 2 ..][0..2], v, .little);
        }
        try item(a, &encoded, try std.fmt.allocPrint(a, table ++ ".shard_{d}.trellis", .{shard}), "I16", &.{ shard_rows, stride / 2 }, codes);
        try item(a, &expanded, try std.fmt.allocPrint(a, table ++ ".shard_{d}.weight", .{shard}), "BF16", &.{ shard_rows, width }, bf16);
    }
    return .{ .config = config, .common = common.items, .encoded = encoded.items, .expanded = expanded.items, .expected = expected, .sizes = sizes, .offsets = offsets, .rows = rows, .shard_rows = shard_rows, .k = k };
}

/// Own only these generated folders; no checkpoint path or environment setting is consumed.
pub const Files = struct {
    a: std.mem.Allocator,
    io: std.Io,
    root: []const u8,
    encoded: []const u8,
    expanded: []const u8,
    pub fn open(a: std.mem.Allocator, io: std.Io) !Files {
        const root = try std.fmt.allocPrint(a, ".qwen4-k4-{d}", .{std.Io.Clock.real.now(io).toNanoseconds()});
        errdefer a.free(root);
        try std.Io.Dir.cwd().createDir(io, root, .default_dir);
        errdefer std.Io.Dir.cwd().deleteTree(io, root) catch {};
        const encoded = try std.fs.path.join(a, &.{ root, "k4" });
        errdefer a.free(encoded);
        const expanded = try std.fs.path.join(a, &.{ root, "bf16" });
        errdefer a.free(expanded);
        var arena: std.heap.ArenaAllocator = .init(a);
        defer arena.deinit();
        const pair = try make(arena.allocator(), 4);
        for ([_][]const u8{ encoded, expanded }, 0..) |path, i| {
            try std.Io.Dir.cwd().createDir(io, path, .default_dir);
            var dir = try std.Io.Dir.cwd().openDir(io, path, .{});
            defer dir.close(io);
            try pair.write(dir, io, arena.allocator(), i == 0);
        }
        return .{ .a = a, .io = io, .root = root, .encoded = encoded, .expanded = expanded };
    }
    pub fn close(fx: Files) void {
        std.Io.Dir.cwd().deleteTree(fx.io, fx.root) catch {};
        fx.a.free(fx.encoded);
        fx.a.free(fx.expanded);
        fx.a.free(fx.root);
    }
};
