//! EXLR8 file identities, model geometry, store names and tensor-selected codebooks from FORMAT.md 4376bd61.
const std = @import("std");
const st = @import("safetensors.zig");
const T = @import("exlr8_codec.zig").Trellis;
const Book = T.Book;
pub const Value = std.json.Value;

pub fn string(v: ?Value) ![]const u8 {
    const x = v orelse return error.MissingExlr8Metadata;
    return if (x == .string) x.string else error.BadExlr8Metadata;
}
pub fn object(v: ?Value) !std.json.ObjectMap {
    const x = v orelse return error.MissingExlr8Metadata;
    return if (x == .object) x.object else error.BadExlr8Metadata;
}
pub fn array(v: ?Value) ![]const Value {
    const x = v orelse return error.MissingExlr8Metadata;
    return if (x == .array) x.array.items else error.BadExlr8Metadata;
}
pub fn width(v: Value) !u8 {
    const number: f64 = switch (v) {
        .integer => @floatFromInt(v.integer),
        .float => v.float,
        else => return error.UnsupportedExlr8Width,
    };
    if (!std.math.isFinite(number) or number < 0.5 or number > 6 or @trunc(number * 2) != number * 2)
        return error.UnsupportedExlr8Width;
    return @intFromFloat(number * 2);
}

pub const Store = union(enum) {
    trellis: u8,
    mxfp4,
    fp8b32,

    pub fn parse(v: Value) !Store {
        if (v != .string) return .{ .trellis = try width(v) };
        return named(v.string);
    }
    pub fn named(text: []const u8) !Store {
        if (std.mem.eql(u8, text, "mxfp4")) return .mxfp4;
        if (std.mem.eql(u8, text, "fp8b32")) return .fp8b32;
        if (text.len < 2 or text[0] != 'k') return error.UnsupportedExlr8Store;
        return .{ .trellis = (try T.parse(text, .pmcgx_f16)).halves };
    }
    pub fn name(s: Store, buf: []u8) ![]const u8 {
        return switch (s) {
            .mxfp4 => "mxfp4",
            .fp8b32 => "fp8b32",
            .trellis => |h| std.fmt.bufPrint(buf, "k{d}{s}", .{ h / 2, if (h & 1 != 0) "p5" else "" }),
        };
    }
    pub fn unitBytes(s: Store, hidden: usize) !usize {
        if (hidden == 0 or hidden % 128 != 0) return error.BadExlr8Geometry;
        const bytes = std.math.mul(usize, hidden, switch (s) {
            .trellis => |h| 8 * @as(usize, h),
            .mxfp4 => 68,
            .fp8b32 => 128,
        }) catch return error.BadExlr8Geometry;
        return if (s == .fp8b32) std.math.add(usize, bytes, hidden / 8) catch error.BadExlr8Geometry else bytes;
    }
};

pub const Geometry = struct {
    hidden: usize = 6144,
    intermediate: usize = 2048,
    experts: usize = 256,
    layers: usize = 78,
    first_moe: usize = 3,
    shared_intermediate: ?usize = null,

    pub fn parse(meta: std.json.ObjectMap) !Geometry {
        if (meta.get("model")) |model| if (!std.mem.eql(u8, try string(model), "GlmMoeDsaForCausalLM")) {
            for ([_][]const u8{ "hidden_size", "moe_intermediate_size", "n_routed_experts", "num_hidden_layers", "first_moe_layer" }) |key| {
                if (!meta.contains(key)) return error.MissingExlr8Geometry;
            }
        };
        const g: Geometry = .{
            .hidden = try number(meta, "hidden_size", 6144),
            .intermediate = try number(meta, "moe_intermediate_size", 2048),
            .experts = try number(meta, "n_routed_experts", 256),
            .layers = try number(meta, "num_hidden_layers", 78),
            .first_moe = try number(meta, "first_moe_layer", 3),
            .shared_intermediate = if (meta.contains("shared_intermediate_size")) try number(meta, "shared_intermediate_size", 0) else null,
        };
        if (g.hidden == 0 or g.hidden % 128 != 0 or g.intermediate % 128 != 0 or
            g.layers == 0 or g.first_moe > g.layers) return error.BadExlr8Geometry;
        if (g.shared_intermediate) |size| if (size == 0 or size % 128 != 0) return error.BadExlr8Geometry;
        return g;
    }
    fn number(meta: std.json.ObjectMap, key: []const u8, fallback: usize) !usize {
        const text = meta.get(key) orelse return fallback;
        return std.fmt.parseInt(usize, try string(text), 10) catch error.BadExlr8Geometry;
    }
    pub fn units(g: Geometry) usize {
        return g.intermediate / 128;
    }
    /// Routed experts plus the shared row, checked with the block tensor's element and byte counts.
    pub fn blockRows(g: Geometry) !usize {
        const rows = std.math.add(usize, g.experts, 1) catch return error.BadExlr8Geometry;
        const per_row = std.math.mul(usize, 3, g.hidden / 128) catch return error.BadExlr8Geometry;
        const count = std.math.mul(usize, rows, per_row) catch return error.BadExlr8Geometry;
        _ = std.math.mul(usize, count, 2) catch return error.BadExlr8Geometry;
        return rows;
    }
    pub fn owner(g: Geometry, layer: usize, expert: usize, unit: usize, ranks: usize) !usize {
        if (ranks == 0 or expert > g.experts or unit >= (if (expert == g.experts) (g.shared_intermediate orelse g.intermediate) / 128 else g.units())) return error.BadExlr8Shard;
        const offset = std.math.add(usize, try std.math.mul(usize, g.units(), expert), unit) catch
            return error.BadExlr8Shard;
        return try std.math.add(usize, offset, layer) % ranks;
    }
};

pub const View = struct {
    memory: []const u8,
    data: usize,
    names: st.Header,
    meta: std.json.ObjectMap,
    geometry: Geometry,

    pub fn parse(arena: std.mem.Allocator, memory: []const u8) !View {
        if (memory.len < 8) return error.BadSafetensors;
        const size = try st.headerSize(std.mem.readInt(u64, memory[0..8], .little), memory.len);
        const root = try object(try std.json.parseFromSliceLeaky(Value, arena, memory[8 .. 8 + size], .{}));
        const meta = try object(root.get("__metadata__"));
        const format = try string(meta.get("format"));
        const allowed = [_][]const u8{ "exlr8-v2", "exlr8-v4", "exlr8-v2-index-slice", "exlr8-v4-index-slice", "exlr8-v4-manifest" };
        for (allowed) |name| {
            if (std.mem.eql(u8, format, name)) break;
        } else return error.UnsupportedExlr8Version;
        return .{ .memory = memory, .data = 8 + size, .names = try st.parseHeader(arena, memory[8 .. 8 + size], memory.len - 8 - size), .meta = meta, .geometry = try Geometry.parse(meta) };
    }
    pub fn get(v: View, name: []const u8) ?st.Tensor {
        const entry = v.names.get(name) orelse return null;
        return .{ .dtype = entry.dtype, .rank = entry.rank, .shape = entry.shape, .bytes = v.memory[v.data + entry.begin .. v.data + entry.end] };
    }
    pub fn tensor(v: View, name: []const u8, dtype: st.DType, shape: []const usize) !st.Tensor {
        const t = v.get(name) orelse return error.MissingExlr8Tensor;
        if (!t.is(dtype, shape)) return error.BadExlr8Shape;
        return t;
    }
    pub fn metadataJson(v: View, arena: std.mem.Allocator, key: []const u8) !Value {
        return std.json.parseFromSliceLeaky(Value, arena, try string(v.meta.get(key)), .{});
    }
    pub fn resolve(v: View, arena: std.mem.Allocator, base: []const u8, halves: u8, experts: usize) !Selection {
        var buf: [512]u8 = undefined;
        if (v.get(base)) |tensor_| return .{ .tensor = tensor_, .single = try T.init(halves, .mcg) };
        inline for (std.meta.tags(Book)) |book| {
            if (book != .mcg) if (v.get(try std.fmt.bufPrint(&buf, "{s}.{s}", .{ base, book.name() }))) |tensor_| {
                const definitions = if (v.meta.get("codebooks")) |defs| try string(defs) else try string(v.meta.get("codebook"));
                if (!try declares(definitions, book)) return error.MissingExlr8Codebook;
                return .{ .tensor = tensor_, .single = try T.init(halves, book) };
            };
        }
        const tensor_ = v.get(try std.fmt.bufPrint(&buf, "{s}.mix", .{base})) orelse return error.MissingExlr8Codebook;
        if (!std.mem.eql(u8, try string(v.meta.get("codebook")), "mix")) return error.BadExlr8CodebookTable;
        const shared = std.mem.startsWith(u8, base, "shared.");
        const ids = try v.tensor(if (shared) "shared.trellis.codebook" else "trellis.codebook", .u8, &.{experts});
        var books: std.ArrayList(Book) = .empty;
        var iter = std.mem.splitScalar(u8, try string(v.meta.get("codebooks")), ';');
        while (iter.next()) |definition| {
            const book = try definitionBook(definition);
            _ = try T.init(halves, book);
            try books.append(arena, book);
        }
        if (books.items.len == 0 or books.items.len > 256) return error.BadExlr8CodebookTable;
        for (ids.bytes) |id| if (id >= books.items.len) return error.BadExlr8CodebookId;
        return .{ .tensor = tensor_, .single = try T.init(halves, books.items[0]), .ids = ids.bytes, .books = books.items };
    }
};

pub const Selection = struct {
    tensor: st.Tensor,
    single: T,
    ids: ?[]const u8 = null,
    books: []const Book = &.{},

    pub fn trellis(s: Selection, expert: usize) !T {
        const ids = s.ids orelse return s.single;
        if (expert >= ids.len) return error.BadExlr8Expert;
        return T.init(s.single.halves, s.books[ids[expert]]);
    }
};

pub fn definitionBook(definition: []const u8) !Book {
    var words = std.mem.tokenizeAny(u8, definition, " \t\r\n");
    const book = try Book.parse(words.next() orelse return error.BadExlr8CodebookTable);
    const expected: []const u32 = switch (@backingInt(book) & 3) {
        0 => &.{0xCBAC1FED},
        1 => &.{0x83DCD12D},
        2 => &.{ 0xCBAC1FED, 0xBCA14C51 },
        3 => &.{ 0x13755EC1, 0xF8D9B559 },
        else => unreachable,
    };
    var found: usize = 0;
    var cursor: usize = 0;
    while (std.mem.indexOfPos(u8, definition, cursor, "0x")) |start| {
        var end = start + 2;
        while (end < definition.len and std.ascii.isHex(definition[end])) : (end += 1) {}
        if (found >= expected.len or (std.fmt.parseInt(u32, definition[start + 2 .. end], 16) catch
            return error.BadExlr8CodebookDefinition) != expected[found]) return error.BadExlr8CodebookDefinition;
        found += 1;
        cursor = end;
    }
    if (found != expected.len) return error.BadExlr8CodebookDefinition;
    return book;
}
fn declares(definitions: []const u8, wanted: Book) !bool {
    var iter = std.mem.splitScalar(u8, definitions, ';');
    while (iter.next()) |definition| if (try definitionBook(definition) == wanted) return true;
    return false;
}
