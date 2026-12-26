//! compressed-tensors pack-quantized integer weights: config schemes, stored tensors, their exact BF16 values.
const std = @import("std");
const builtin = @import("builtin");
const modelopt = @import("../modelopt.zig");
const bf16_round = @import("bf16_round");
const DType = @import("types.zig").DType;
pub const Why = modelopt.Why;
const object = modelopt.object;
const text = modelopt.text;
const int = modelopt.int;
const matching = @import("pack_quantized_match.zig");
const expand_fast = @import("pack_quantized_expand.zig");

const Allocator = std.mem.Allocator;

/// Codes of `bits` (4 or 8), 32 / bits a word; a BF16 scale every `group` inputs; a zero point unless symmetric.
pub const Scheme = struct {
    bits: u8,
    group: usize,
    symmetric: bool,

    /// Codes an i32 word holds.
    pub fn per(s: Scheme) usize {
        return 32 / @as(usize, s.bits);
    }

    /// What a stored field carries on top of its signed value: 2^(bits - 1).
    pub fn offset(s: Scheme) i32 {
        return @as(i32, 1) << @intCast(s.bits - 1);
    }

    pub fn eql(a: Scheme, b: Scheme) bool {
        return a.bits == b.bits and a.group == b.group and a.symmetric == b.symmetric;
    }
};

/// The Nanbeige4.3 INT4 releases' scheme for every Linear, and the 3B release's for its sensitive projections.
pub const int4_g32_asym: Scheme = .{ .bits = 4, .group = 32, .symmetric = false };
pub const int8_g128_sym: Scheme = .{ .bits = 8, .group = 128, .symmetric = true };

/// One config group: its scheme, whether it targets every Linear, the modules it names, its act order "static".
pub const Group = struct { scheme: Scheme, linear: bool, names: []const []const u8, ordered: bool };

/// A pack-quantized quantization_config after admission.
pub const Config = struct {
    arena: std.heap.ArenaAllocator,
    groups: []const Group = &.{},
    ignore: []const []const u8 = &.{},

    pub fn deinit(c: *Config) void {
        c.arena.deinit();
    }

    /// Whether `ignore` names `module` (stored as the model computes it, not quantized).
    pub fn ignored(c: *const Config, module: []const u8) bool {
        for (c.ignore) |i| if (matching.matches(i, module)) return true;
        return false;
    }

    /// `module`'s scheme: the group naming it, else the group targeting Linear; null when ignored or none targets it.
    pub fn schemeOf(c: *const Config, module: []const u8) ?Scheme {
        if (c.ignored(module)) return null;
        for (c.groups) |g| for (g.names) |n| if (std.mem.eql(u8, n, module)) return g.scheme;
        for (c.groups) |g| if (g.linear) return g.scheme;
        return null;
    }
};

pub const ConfigError = Allocator.Error || error{UnsupportedQuantization};

fn refused(why: *Why, comptime fmt: []const u8, args: anytype) error{UnsupportedQuantization} {
    why.set(fmt, args);
    return error.UnsupportedQuantization;
}

/// `root`'s quantization_config when quant_method is compressed-tensors, else null; other fields refused by name.
pub fn config(gpa: Allocator, root: std.json.ObjectMap, why: *Why) ConfigError!?Config {
    return quantization(gpa, object(root.get("quantization_config")) orelse return null, why);
}

/// `config` over the quantization_config object itself.
pub fn quantization(gpa: Allocator, q: std.json.ObjectMap, why: *Why) ConfigError!?Config {
    const method = text(q.get("quant_method")) orelse return null;
    if (!std.mem.eql(u8, method, "compressed-tensors")) return null;
    try packedFormat(q, "quantization_config", why);
    if (q.get("quantization_status")) |s| if (!is(s, "compressed"))
        return refused(why, "quantization_config.quantization_status: {s}, expected compressed", .{shown(s)});
    if (!absent(q.get("kv_cache_scheme")))
        return refused(why, "quantization_config.kv_cache_scheme: set, this reader keeps the model's KV cache", .{});
    inline for (.{ "sparsity_config", "transform_config" }) |f| if (!empty(q.get(f)))
        return refused(why, "quantization_config." ++ f ++ ": set, this reader reads none", .{});
    var c: Config = .{ .arena = .init(gpa) };
    errdefer c.deinit();
    const a = c.arena.allocator();
    if (q.get("ignore")) |v| c.ignore = try strings(a, v, "quantization_config.ignore", why);
    for (c.ignore) |pattern| if (!matching.valid(pattern))
        return refused(why, "quantization_config.ignore: unsupported pattern {s}", .{pattern});
    const groups = object(q.get("config_groups")) orelse
        return refused(why, "quantization_config.config_groups: absent or not an object", .{});
    if (groups.count() == 0) return refused(why, "quantization_config.config_groups: empty", .{});
    const out = try a.alloc(Group, groups.count());
    var it = groups.iterator();
    var i: usize = 0;
    while (it.next()) |kv| : (i += 1) {
        out[i] = try group(a, kv.key_ptr.*, kv.value_ptr.*, why);
        for (out[0..i]) |prev| {
            if (prev.linear and out[i].linear)
                return refused(why, "quantization_config.config_groups.{s}: a second group targets Linear", .{kv.key_ptr.*});
            for (prev.names) |p| for (out[i].names) |n| if (std.mem.eql(u8, p, n))
                return refused(why, "quantization_config.config_groups.{s}: {s} is named by two groups", .{ kv.key_ptr.*, n });
        }
    }
    c.groups = out;
    return c;
}

/// One group of config_groups: weight-only integer groups in pack-quantized words, its targets Linear or module names.
fn group(a: Allocator, name: []const u8, v: std.json.Value, why: *Why) ConfigError!Group {
    const g = object(v) orelse return refused(why, "quantization_config.config_groups.{s}: not an object", .{name});
    try packedFormat(g, name, why);
    inline for (.{ "input_activations", "output_activations" }) |f| if (!absent(g.get(f)))
        return refused(why, "quantization_config.config_groups.{s}." ++ f ++ ": set, this reader is weight-only", .{name});
    const targets = try strings(a, g.get("targets") orelse .null, name, why);
    var names: std.ArrayList([]const u8) = .empty;
    var linear = false;
    for (targets) |t| {
        if (std.mem.eql(u8, t, "Linear")) {
            linear = true;
        } else if (std.mem.startsWith(u8, t, "re:")) {
            return refused(why, "quantization_config.config_groups.{s}.targets: {s}, a pattern this reader does not match", .{ name, t });
        } else try names.append(a, t);
    }
    if (!linear and names.items.len == 0) return refused(why, "quantization_config.config_groups.{s}.targets: none", .{name});
    const w = object(g.get("weights")) orelse
        return refused(why, "quantization_config.config_groups.{s}.weights: absent or not an object", .{name});
    if (!is(w.get("type") orelse .null, "int"))
        return refused(why, "{s}.weights.type: {s}, expected int", .{ name, shown(w.get("type")) });
    if (!is(w.get("strategy") orelse .null, "group"))
        return refused(why, "{s}.weights.strategy: {s}, expected group", .{ name, shown(w.get("strategy")) });
    const bits = int(w.get("num_bits")) orelse 0;
    if (bits != 4 and bits != 8) return refused(why, "{s}.weights.num_bits: {d}, expected 4 or 8", .{ name, bits });
    const size = int(w.get("group_size")) orelse 0;
    if (size <= 0) return refused(why, "{s}.weights.group_size: {d}, expected a positive group", .{ name, size });
    const sym = w.get("symmetric") orelse .null;
    if (sym != .bool) return refused(why, "{s}.weights.symmetric: {s}, expected a bool", .{ name, shown(sym) });
    if (w.get("dynamic")) |d| if (d != .bool or d.bool)
        return refused(why, "{s}.weights.dynamic: {s}, this reader reads static scales", .{ name, shown(d) });
    if (!absent(w.get("block_structure")))
        return refused(why, "{s}.weights.block_structure: set, this reader reads groups", .{name});
    if (w.get("zp_dtype")) |z| if (!is(z, "torch.int8"))
        return refused(why, "{s}.weights.zp_dtype: {s}, expected torch.int8", .{ name, shown(z) });
    // "static" quantized in act order but stores whole groups in input order, so no group index exists to read
    const order = w.get("actorder") orelse .null;
    if (order != .null and !is(order, "static"))
        return refused(why, "{s}.weights.actorder: {s}, this reader reads no group index", .{ name, shown(order) });
    return .{
        .scheme = .{ .bits = @intCast(bits), .group = @intCast(size), .symmetric = sym.bool },
        .linear = linear,
        .names = names.items,
        .ordered = order != .null,
    };
}

fn packedFormat(o: std.json.ObjectMap, at: []const u8, why: *Why) error{UnsupportedQuantization}!void {
    if (o.get("format")) |f| if (!is(f, "pack-quantized"))
        return refused(why, "{s}.format: {s}, this reader reads pack-quantized", .{ at, shown(f) });
    if (o.get("format") == null and std.mem.eql(u8, at, "quantization_config"))
        return refused(why, "quantization_config.format: absent, this reader reads pack-quantized", .{});
}

fn strings(a: Allocator, v: std.json.Value, at: []const u8, why: *Why) ConfigError![]const []const u8 {
    if (v != .array) return refused(why, "{s}: {s}, expected a list of names", .{ at, shown(v) });
    const out = try a.alloc([]const u8, v.array.items.len);
    for (v.array.items, out) |x, *o| {
        if (x != .string) return refused(why, "{s}: an entry is {s}, expected a name", .{ at, shown(x) });
        o.* = try a.dupe(u8, x.string);
    }
    return out;
}

fn is(v: std.json.Value, want: []const u8) bool {
    return v == .string and std.mem.eql(u8, v.string, want);
}

fn absent(v: ?std.json.Value) bool {
    return v == null or v.? == .null;
}

/// Absent, null or an empty object.
fn empty(v: ?std.json.Value) bool {
    return absent(v) or (v.? == .object and v.?.object.count() == 0);
}

/// A JSON value as a refusal names it.
fn shown(v: ?std.json.Value) []const u8 {
    const x = v orelse return "absent";
    return switch (x) {
        .string => |s| s,
        .null => "null",
        .bool => |b| if (b) "true" else "false",
        .integer, .float, .number_string => "a number",
        .array => "a list",
        .object => "an object",
    };
}

/// One module as stored: codes i32 [n, k / per], scales bf16 [n, k / group], zero points i32 [n / per, k / group].
pub const Host = struct {
    scheme: Scheme,
    n: usize,
    k: usize,
    codes: []const u8,
    scales: []const u8,
    /// Empty for a symmetric scheme.
    zeros: []const u8 = &.{},
};

/// `module`'s tensors from `ck` (has / get, as core.Checkpoint), each checked against `scheme` and [n, k].
pub fn read(ck: anytype, module: []const u8, scheme: Scheme, n: usize, k: usize, why: *Why) !Host {
    const per = scheme.per();
    if (n == 0 or k % scheme.group != 0 or scheme.group % per != 0 or (!scheme.symmetric and n % per != 0))
        return refusedTensor(why, "{s}: [{d}, {d}] is not whole groups of {d} in words of {d} codes", .{ module, n, k, scheme.group, per });
    const groups = k / scheme.group;
    var h: Host = .{ .scheme = scheme, .n = n, .k = k, .codes = undefined, .scales = undefined };
    h.codes = try fetch(ck, module, "weight_packed", .i32, &.{ n, k / per }, why);
    h.scales = try fetch(ck, module, "weight_scale", .bf16, &.{ n, groups }, why);
    var buf: [320]u8 = undefined;
    const zero_name = try std.fmt.bufPrint(&buf, "{s}.weight_zero_point", .{module});
    if (scheme.symmetric) {
        if (ck.has(zero_name)) return refusedTensor(why, "{s}: stored, but the config's scheme is symmetric int{d} g{d}", .{ zero_name, scheme.bits, scheme.group });
    } else h.zeros = try fetch(ck, module, "weight_zero_point", .i32, &.{ n / per, groups }, why);
    const shape_name = try std.fmt.bufPrint(&buf, "{s}.weight_shape", .{module});
    if (!ck.has(shape_name)) return refusedTensor(why, "{s}: absent, a pack-quantized module stores it", .{shape_name});
    const shape = try ck.get(shape_name);
    const dims: [2]i64 = switch (shape.dtype) {
        .i64 => if (shape.is(.i64, &.{2}) and shape.bytes.len == 16)
            .{ std.mem.readInt(i64, shape.bytes[0..8], .little), std.mem.readInt(i64, shape.bytes[8..16], .little) }
        else
            .{ -1, -1 },
        .i32 => if (shape.is(.i32, &.{2}) and shape.bytes.len == 8)
            .{ std.mem.readInt(i32, shape.bytes[0..4], .little), std.mem.readInt(i32, shape.bytes[4..8], .little) }
        else
            .{ -1, -1 },
        else => .{ -1, -1 },
    };
    if (dims[0] != n or dims[1] != k) return refusedTensor(why, "{s}: {any}, expected [{d}, {d}]", .{ shape_name, dims, n, k });
    const index = try std.fmt.bufPrint(&buf, "{s}.weight_g_idx", .{module});
    if (ck.has(index)) return refusedTensor(why, "{s}: stored, act order's group index is not read", .{index});
    return h;
}

fn refusedTensor(why: *Why, comptime fmt: []const u8, args: anytype) error{UnexpectedTensor} {
    why.set(fmt, args);
    return error.UnexpectedTensor;
}

/// `{module}.{tail}`'s bytes, of `dtype` and `shape`; a missing tensor refused by name.
fn fetch(ck: anytype, module: []const u8, tail: []const u8, dtype: DType, shape: []const usize, why: *Why) ![]const u8 {
    var buf: [320]u8 = undefined;
    const name = try std.fmt.bufPrint(&buf, "{s}.{s}", .{ module, tail });
    if (!ck.has(name)) {
        why.set("{s}: absent, its scheme stores it", .{name});
        return error.MissingTensor;
    }
    const t = try ck.get(name);
    var need: usize = dtype.size();
    for (shape) |d| need *= d;
    if (!t.is(dtype, shape) or t.bytes.len != need)
        return refusedTensor(why, "{s}: {t} {any}, expected {t} {any}", .{ name, t.dtype, t.shape[0..t.rank], dtype, shape });
    return t.bytes;
}

fn word(bytes: []const u8, at: usize) u32 {
    return std.mem.readInt(u32, bytes[at * 4 ..][0..4], .little);
}

/// A decoding fault a control plants, so the checks that compare against an independent decode can be seen to fail.
pub const Plant = enum { none, field_order, zeros_transposed, twos_complement };

fn field(s: Scheme, w: u32, e: usize, comptime plant: Plant) i32 {
    const slot = if (plant == .field_order) s.per() - 1 - e else e;
    const raw: u32 = (w >> @intCast(slot * s.bits)) & ((@as(u32, 1) << @intCast(s.bits)) - 1);
    const v: i32 = @intCast(raw);
    if (plant == .twos_complement) return if (v >= s.offset()) v - 2 * s.offset() else v;
    return v - s.offset();
}

/// Row `j`'s zero point in group `g`: field j % per of word [j / per, g].
fn zeroAt(h: Host, j: usize, g: usize, comptime plant: Plant) i32 {
    if (h.scheme.symmetric) return 0;
    const per = h.scheme.per();
    const groups = h.k / h.scheme.group;
    const at = if (plant == .zeros_transposed) (g * (h.n / per) + j / per) % (groups * h.n / per) else (j / per) * groups + g;
    return field(h.scheme, word(h.zeros, at), j % per, plant);
}

fn scaleAt(h: Host, j: usize, g: usize) f32 {
    const at = (j * (h.k / h.scheme.group) + g) * 2;
    return bf16_round.value(std.mem.readInt(u16, h.scales[at..][0..2], .little));
}

/// W[j, i] as the decompressor makes it: bf16((q - z) * scale); the product needs at most 17 bits, so f32 is exact.
pub fn value(h: Host, j: usize, i: usize) f32 {
    const per = h.scheme.per();
    const g = i / h.scheme.group;
    const q = field(h.scheme, word(h.codes, j * (h.k / per) + i / per), i % per, .none);
    return bf16_round.round32(@as(f32, @floatFromInt(q - zeroAt(h, j, g, .none))) * scaleAt(h, j, g));
}

/// Every W[j, i], row-major [n, k], as BF16 bits.
pub fn expand(h: Host, out: []u16) error{BadLength}!void {
    return expandPlanted(h, .none, out);
}

/// `expand` with `plant`'s fault: test controls only.
pub fn expandPlanted(h: Host, comptime plant: Plant, out: []u16) error{BadLength}!void {
    if (out.len != h.n * h.k) return error.BadLength;
    if (plant == .none and comptime builtin.cpu.arch.endian() == .little) {
        if (h.scheme.bits == 4 or h.scheme.bits == 8) {
            expand_fast.expand(h.scheme.bits, h.scheme.group, h.scheme.symmetric, h.n, h.k, h.codes, h.scales, h.zeros, out);
            return;
        }
    }
    const per = h.scheme.per();
    const groups = h.k / h.scheme.group;
    const words = h.scheme.group / per;
    for (0..h.n) |j| for (0..groups) |g| {
        const z = zeroAt(h, j, g, plant);
        const s = scaleAt(h, j, g);
        const first = j * (h.k / per) + g * words;
        for (0..words) |c| {
            const w = word(h.codes, first + c);
            const row = out[j * h.k + g * h.scheme.group + c * per ..][0..per];
            for (row, 0..) |*o, e| o.* = bf16_round.bits(@as(f32, @floatFromInt(field(h.scheme, w, e, plant) - z)) * s);
        }
    };
}

test {
    _ = @import("pack_quantized_test.zig");
    _ = matching;
    _ = expand_fast;
}
