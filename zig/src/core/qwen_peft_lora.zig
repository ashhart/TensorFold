//! Strict PEFT LoRA adapter loader and validator for dense Qwen3.5 layers (shared by Metal and CUDA).
const std = @import("std");
const st = @import("safetensors.zig");
const lm = @import("lora_merge.zig");
const lq = @import("lora_quant.zig");
const bf16 = @import("bf16_round");
const Allocator = std.mem.Allocator;
const Io = std.Io;

pub const max_rank: usize = 256;
pub const max_slots: usize = 12;

/// Dense Qwen3.5 layer linear projections supported by runtime PEFT LoRA overlays.
pub const Slot = enum(u8) {
    gate = 0,
    up = 1,
    down = 2,
    qkv = 3,
    z = 4,
    a = 5,
    b = 6,
    out = 7,
    q = 8,
    k = 9,
    v = 10,
    o = 11,

    pub fn moduleSuffix(s: Slot) []const u8 {
        return switch (s) {
            .gate => "mlp.gate_proj",
            .up => "mlp.up_proj",
            .down => "mlp.down_proj",
            .qkv => "linear_attn.in_proj_qkv",
            .z => "linear_attn.in_proj_z",
            .a => "linear_attn.in_proj_a",
            .b => "linear_attn.in_proj_b",
            .out => "linear_attn.out_proj",
            .q => "self_attn.q_proj",
            .k => "self_attn.k_proj",
            .v => "self_attn.v_proj",
            .o => "self_attn.o_proj",
        };
    }

    pub fn isLinearOnly(s: Slot) bool {
        return switch (s) {
            .qkv, .z, .a, .b, .out => true,
            else => false,
        };
    }

    pub fn isAttentionOnly(s: Slot) bool {
        return switch (s) {
            .q, .k, .v, .o => true,
            else => false,
        };
    }
};

/// Base dense Qwen3.5 geometry used to validate every LoRA matrix shape and layer mixer kind.
pub const Shape = struct {
    layers: usize,
    hidden: usize,
    intermediate: usize,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    k_heads: usize,
    v_heads: usize,
    dk: usize,
    dv: usize,
    linear: []const bool,

    pub fn dims(s: Shape, slot: Slot) [2]usize {
        return switch (slot) {
            .gate, .up => .{ s.intermediate, s.hidden },
            .down => .{ s.hidden, s.intermediate },
            .qkv => .{ 2 * s.k_heads * s.dk + s.v_heads * s.dv, s.hidden },
            .z => .{ s.v_heads * s.dv, s.hidden },
            .a, .b => .{ s.v_heads, s.hidden },
            .out => .{ s.hidden, s.v_heads * s.dv },
            .q => .{ 2 * s.q_heads * s.head_dim, s.hidden },
            .k, .v => .{ s.kv_heads * s.head_dim, s.hidden },
            .o => .{ s.hidden, s.q_heads * s.head_dim },
        };
    }

    pub fn slotAllowed(s: Shape, layer: usize, slot: Slot) bool {
        if (layer >= s.layers or layer >= s.linear.len) return false;
        if (slot.isLinearOnly()) return s.linear[layer];
        if (slot.isAttentionOnly()) return !s.linear[layer];
        return true;
    }
};

/// Target-module matcher parsed from PEFT `adapter_config.json`.
pub const TargetMatcher = union(enum) {
    any,
    list: []const []const u8,
    regex_suffixes: struct {
        must_contain: ?[]const u8 = null,
        requires_layers_digit: bool = false,
        suffixes: []const []const u8,
    },

    pub fn matches(m: TargetMatcher, module: []const u8) bool {
        switch (m) {
            .any => return true,
            .list => |patterns| {
                for (patterns) |pattern| {
                    if (std.mem.eql(u8, module, pattern)) return true;
                    if (module.len > pattern.len + 1 and std.mem.endsWith(u8, module, pattern) and module[module.len - pattern.len - 1] == '.') return true;
                }
                return false;
            },
            .regex_suffixes => |rx| {
                if (rx.must_contain) |needle| if (std.mem.indexOf(u8, module, needle) == null) return false;
                if (rx.requires_layers_digit) {
                    const at = std.mem.indexOf(u8, module, "layers.") orelse return false;
                    const rest = module[at + "layers.".len ..];
                    const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return false;
                    if (dot == 0) return false;
                    for (rest[0..dot]) |ch| if (!std.ascii.isDigit(ch)) return false;
                }
                for (rx.suffixes) |suf| {
                    if (module.len > suf.len + 1 and std.mem.endsWith(u8, module, suf) and module[module.len - suf.len - 1] == '.') return true;
                }
                return false;
            },
        }
    }
};

pub const Config = struct {
    rank: usize,
    alpha: f64,
    scale: f64,
    matcher: TargetMatcher = .any,

    pub fn validate(c: Config) !void {
        if (c.rank == 0 or c.rank > max_rank) return error.LoraInvalidRank;
        const rf: f64 = @floatFromInt(c.rank);
        if (!std.math.isFinite(c.alpha) or c.alpha < 0) return error.LoraInvalidAlpha;
        if (!std.math.isFinite(c.scale) or c.scale != c.alpha / rf) return error.LoraInvalidAlpha;
    }
};

fn number(v: ?std.json.Value) ?f64 {
    return switch (v orelse return null) {
        .integer => |i| @floatFromInt(i),
        .float => |f| f,
        else => null,
    };
}

fn enabled(o: std.json.ObjectMap, key: []const u8) bool {
    const value = o.get(key) orelse return false;
    return value == .bool and value.bool;
}

fn nonEmpty(o: std.json.ObjectMap, key: []const u8) bool {
    const value = o.get(key) orelse return false;
    return switch (value) {
        .object => |m| m.count() != 0,
        .array => |a| a.items.len != 0,
        .null => false,
        else => true,
    };
}

fn validIdent(s: []const u8) bool {
    if (s.len == 0) return false;
    for (s) |ch| if (!std.ascii.isAlphanumeric(ch) and ch != '_') return false;
    return true;
}

/// Parses bounded PEFT suffix-alternation regexes (`.*language_model\.layers\.\d+\..*\.(mod1|mod2)$`).
fn parseRegexMatcher(arena: Allocator, raw: []const u8) !TargetMatcher {
    if (raw.len < 6 or !std.mem.endsWith(u8, raw, ")$")) return error.LoraUnsupportedTargetModules;
    const lparen = std.mem.lastIndexOfScalar(u8, raw, '(') orelse return error.LoraUnsupportedTargetModules;
    if (lparen < 2 or !std.mem.eql(u8, raw[lparen - 2 .. lparen], "\\.")) return error.LoraUnsupportedTargetModules;
    const body = raw[lparen + 1 .. raw.len - 2];
    if (body.len == 0) return error.LoraUnsupportedTargetModules;
    var list: std.ArrayList([]const u8) = .empty;
    var it = std.mem.splitScalar(u8, body, '|');
    while (it.next()) |tok| {
        if (!validIdent(tok)) return error.LoraUnsupportedTargetModules;
        for (list.items) |prev| if (std.mem.eql(u8, prev, tok)) return error.LoraInvalidTargetModules;
        try list.append(arena, try arena.dupe(u8, tok));
    }
    if (list.items.len == 0) return error.LoraInvalidTargetModules;
    const head = raw[0 .. lparen - 2];
    if (std.mem.eql(u8, head, ".*")) {
        return .{ .regex_suffixes = .{ .suffixes = try list.toOwnedSlice(arena) } };
    }
    // Check `.*<prefix>\.layers\.\d+\..*` (e.g. Ajax-9B's `.*language_model\.layers\.\d+\..*`).
    if (!std.mem.startsWith(u8, head, ".*")) return error.LoraUnsupportedTargetModules;
    var mid = head[2..];
    var requires_layers_digit = false;
    if (std.mem.endsWith(u8, mid, "\\.layers\\.\\d+\\..*")) {
        requires_layers_digit = true;
        mid = mid[0 .. mid.len - "\\.layers\\.\\d+\\..*".len];
    } else if (std.mem.endsWith(u8, mid, "layers\\.\\d+\\..*")) {
        requires_layers_digit = true;
        mid = mid[0 .. mid.len - "layers\\.\\d+\\..*".len];
    } else return error.LoraUnsupportedTargetModules;
    // Unescape literal dots in the remaining prefix; refuse any other regex metacharacters.
    var unescaped: std.ArrayList(u8) = .empty;
    var i: usize = 0;
    while (i < mid.len) {
        if (mid[i] == '\\') {
            if (i + 1 >= mid.len or mid[i + 1] != '.') return error.LoraUnsupportedTargetModules;
            try unescaped.append(arena, '.');
            i += 2;
        } else if (std.ascii.isAlphanumeric(mid[i]) or mid[i] == '_') {
            try unescaped.append(arena, mid[i]);
            i += 1;
        } else return error.LoraUnsupportedTargetModules;
    }
    const needle: ?[]const u8 = if (unescaped.items.len > 0) try unescaped.toOwnedSlice(arena) else null;
    return .{ .regex_suffixes = .{
        .must_contain = needle,
        .requires_layers_digit = requires_layers_digit,
        .suffixes = try list.toOwnedSlice(arena),
    } };
}

pub fn parseConfig(arena: Allocator, json: []const u8) !Config {
    const root = std.json.parseFromSliceLeaky(std.json.Value, arena, json, .{}) catch return error.LoraBadConfig;
    if (root != .object) return error.LoraBadConfig;
    const o = root.object;
    if (o.get("peft_type")) |kind| {
        if (kind != .string or !std.mem.eql(u8, kind.string, "LORA")) return error.LoraUnsupportedType;
    } else return error.LoraBadConfig;
    for ([_][]const u8{ "use_dora", "use_rslora", "fan_in_fan_out", "use_qalora", "lora_bias" }) |key| {
        if (enabled(o, key)) return error.LoraUnsupportedVariant;
    }
    for ([_][]const u8{ "rank_pattern", "alpha_pattern", "modules_to_save", "target_parameters" }) |key| {
        if (nonEmpty(o, key)) return error.LoraUnsupportedVariant;
    }
    if (o.get("bias")) |bias| if (bias != .string or !std.mem.eql(u8, bias.string, "none")) return error.LoraUnsupportedVariant;
    const rank_value = number(o.get("r")) orelse return error.LoraInvalidRank;
    const alpha = number(o.get("lora_alpha")) orelse return error.LoraInvalidAlpha;
    if (!std.math.isFinite(rank_value) or rank_value < 1 or rank_value != @floor(rank_value) or rank_value > @as(f64, @floatFromInt(max_rank))) {
        return error.LoraInvalidRank;
    }
    const rank: usize = @intFromFloat(rank_value);
    var matcher: TargetMatcher = .any;
    if (o.get("target_modules")) |value| {
        switch (value) {
            .null => {},
            .array => |arr| {
                if (arr.items.len == 0) return error.LoraInvalidTargetModules;
                const owned = try arena.alloc([]const u8, arr.items.len);
                for (arr.items, owned, 0..) |entry, *dst, idx| {
                    if (entry != .string or entry.string.len == 0) return error.LoraInvalidTargetModules;
                    if (std.mem.eql(u8, entry.string, "all-linear")) return error.LoraUnsupportedTargetModules;
                    for (owned[0..idx]) |prev| if (std.mem.eql(u8, prev, entry.string)) return error.LoraInvalidTargetModules;
                    dst.* = entry.string;
                }
                matcher = .{ .list = owned };
            },
            .string => |raw| matcher = try parseRegexMatcher(arena, raw),
            else => return error.LoraInvalidTargetModules,
        }
    }
    const cfg: Config = .{ .rank = rank, .alpha = alpha, .scale = alpha / rank_value, .matcher = matcher };
    try cfg.validate();
    return cfg;
}

pub const LayerSlot = struct { layer: usize, slot: Slot };

/// Maps a PEFT module path (after stripping `base_model.model.`) onto a Qwen3.5 dense layer and projection slot.
pub fn parseLayerSlot(module: []const u8) ?LayerSlot {
    const prefixes = [_][]const u8{ "model.language_model.", "language_model.model.", "model." };
    var rest = module;
    for (prefixes) |p| {
        if (std.mem.startsWith(u8, rest, p)) {
            rest = rest[p.len..];
            break;
        }
    }
    if (!std.mem.startsWith(u8, rest, "layers.")) return null;
    const after_layers = rest["layers.".len..];
    const dot = std.mem.indexOfScalar(u8, after_layers, '.') orelse return null;
    if (dot == 0) return null;
    const layer = std.fmt.parseInt(usize, after_layers[0..dot], 10) catch return null;
    const submod = after_layers[dot + 1 ..];
    inline for (std.enums.values(Slot)) |slot| {
        if (std.mem.eql(u8, submod, slot.moduleSuffix())) return .{ .layer = layer, .slot = slot };
    }
    return null;
}

/// One pre-transposed BF16 LoRA pair: `a_t [in, rank]` and `b_t [rank, out]` with `scale` folded in.
pub const Pair = struct {
    layer: usize,
    slot: Slot,
    in: usize,
    out: usize,
    a_t: []u16,
    b_t: []u16,
};

pub const Loaded = struct {
    gpa: Allocator,
    rank: usize,
    alpha: f64,
    scale: f64,
    digest: [32]u8,
    pairs: []Pair,

    pub fn deinit(l: *Loaded) void {
        for (l.pairs) |p| {
            l.gpa.free(p.a_t);
            l.gpa.free(p.b_t);
        }
        l.gpa.free(l.pairs);
        l.* = undefined;
    }

    pub fn find(l: *const Loaded, layer: usize, slot: Slot) ?*const Pair {
        for (l.pairs) |*p| if (p.layer == layer and p.slot == slot) return p;
        return null;
    }
};

fn validateFactor(t: st.Tensor, rows: usize, cols: usize) !void {
    if (t.rank != 2 or t.dim(0) != rows or t.dim(1) != cols) return error.LoraMismatchedShape;
    if (t.dtype != .f32 and t.dtype != .bf16 and t.dtype != .f16) return error.LoraUnsupportedDType;
    const count = std.math.mul(usize, rows, cols) catch return error.LoraSizeOverflow;
    const bytes = std.math.mul(usize, count, t.dtype.size()) catch return error.LoraSizeOverflow;
    if (t.bytes.len != bytes) return error.LoraMismatchedShape;
}

fn readF32Checked(gpa: Allocator, t: st.Tensor, rows: usize, cols: usize) ![]f32 {
    try validateFactor(t, rows, cols);
    const out = try gpa.alloc(f32, try std.math.mul(usize, rows, cols));
    errdefer gpa.free(out);
    try lq.toF32(t.dtype, t.bytes, out);
    for (out) |v| if (!std.math.isFinite(v)) return error.LoraNonFinite;
    return out;
}

/// Pack `A` `[rank, in]` f32 into `a_t` `[in, rank]` BF16 (round to nearest even).
pub fn packA(a: []const f32, rank: usize, in: usize, out: []u16) void {
    for (0..in) |i| for (0..rank) |k| {
        out[i * rank + k] = bf16.bits(a[k * in + i]);
    };
}

/// Pack `B` `[out_dim, rank]` f32 times `scale` (in FP64) into `b_t` `[rank, out_dim]` BF16 (RNE).
pub fn packB(b: []const f32, scale: f64, rank: usize, out_dim: usize, out: []u16) !void {
    for (0..out_dim) |j| for (0..rank) |k| {
        const scaled: f32 = @floatCast(@as(f64, b[j * rank + k]) * scale);
        if (!std.math.isFinite(scaled)) return error.LoraNonFinite;
        out[k * out_dim + j] = bf16.bits(scaled);
    };
}

fn pairLess(_: void, lhs: Pair, rhs: Pair) bool {
    if (lhs.layer != rhs.layer) return lhs.layer < rhs.layer;
    return @backingInt(lhs.slot) < @backingInt(rhs.slot);
}

fn hashAdapter(config_bytes: []const u8, weights_bytes: []const u8) [32]u8 {
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    h.update("tensorfold.qwen_peft_lora.v1\x00");
    var lens: [2]u64 = .{ config_bytes.len, weights_bytes.len };
    h.update(std.mem.sliceAsBytes(&lens));
    h.update(config_bytes);
    h.update(weights_bytes);
    return h.finalResult();
}

const SlotPair = struct {
    seen: bool = false,
    a: ?st.Tensor = null,
    b: ?st.Tensor = null,
};

/// Loads, validates, and packs a PEFT LoRA directory (`adapter_config.json` + `adapter_model.safetensors`).
pub fn load(gpa: Allocator, io: Io, adapter_dir: []const u8, shape: Shape) !Loaded {
    const config_path = try std.fs.path.join(gpa, &.{ adapter_dir, "adapter_config.json" });
    defer gpa.free(config_path);
    const weights_path = try std.fs.path.join(gpa, &.{ adapter_dir, "adapter_model.safetensors" });
    defer gpa.free(weights_path);
    const config_bytes = Io.Dir.cwd().readFileAlloc(io, config_path, gpa, .limited(16 << 20)) catch |err| return switch (err) {
        error.FileNotFound, error.NotDir => error.LoraMissingFiles,
        else => err,
    };
    defer gpa.free(config_bytes);
    var scratch: std.heap.ArenaAllocator = .init(gpa);
    defer scratch.deinit();
    const cfg = try parseConfig(scratch.allocator(), config_bytes);
    var file = st.File.open(gpa, io, weights_path) catch |err| return switch (err) {
        error.FileNotFound, error.NotDir => error.LoraMissingFiles,
        else => err,
    };
    defer file.close(io);
    const total_slots = try std.math.mul(usize, shape.layers, max_slots);
    const table = try scratch.allocator().alloc(SlotPair, total_slots);
    @memset(table, .{});
    var pair_count: usize = 0;
    for (file.names.keys()) |name| {
        const key = lm.parseAdapterKey(name) orelse return error.LoraMalformedName;
        if (!cfg.matcher.matches(key.module)) return error.LoraTargetNotAllowed;
        const ls = parseLayerSlot(key.module) orelse return error.LoraUntargetedModule;
        if (!shape.slotAllowed(ls.layer, ls.slot)) return error.LoraUntargetedModule;
        const idx = ls.layer * max_slots + @backingInt(ls.slot);
        const entry = &table[idx];
        if (!entry.seen) {
            entry.seen = true;
            pair_count += 1;
        }
        const tensor = file.get(name) orelse return error.LoraMalformedName;
        switch (key.side) {
            .a => {
                if (entry.a != null) return error.LoraDuplicateFactor;
                entry.a = tensor;
            },
            .b => {
                if (entry.b != null) return error.LoraDuplicateFactor;
                entry.b = tensor;
            },
        }
    }
    if (pair_count == 0) return error.LoraEmptyAdapter;
    const pairs = try gpa.alloc(Pair, pair_count);
    var built: usize = 0;
    errdefer {
        for (pairs[0..built]) |p| {
            gpa.free(p.a_t);
            gpa.free(p.b_t);
        }
        gpa.free(pairs);
    }
    for (0..shape.layers) |layer| {
        for (std.enums.values(Slot)) |slot| {
            const entry = table[layer * max_slots + @backingInt(slot)];
            if (!entry.seen) continue;
            if (entry.a == null or entry.b == null) return error.LoraMissingFactor;
            const nk = shape.dims(slot);
            const n = nk[0];
            const k = nk[1];
            const fa = try readF32Checked(gpa, entry.a.?, cfg.rank, k);
            defer gpa.free(fa);
            const fb = try readF32Checked(gpa, entry.b.?, n, cfg.rank);
            defer gpa.free(fb);
            const a_t = try gpa.alloc(u16, try std.math.mul(usize, k, cfg.rank));
            errdefer gpa.free(a_t);
            const b_t = try gpa.alloc(u16, try std.math.mul(usize, cfg.rank, n));
            errdefer gpa.free(b_t);
            packA(fa, cfg.rank, k, a_t);
            try packB(fb, cfg.scale, cfg.rank, n, b_t);
            pairs[built] = .{ .layer = layer, .slot = slot, .in = k, .out = n, .a_t = a_t, .b_t = b_t };
            built += 1;
        }
    }
    std.mem.sort(Pair, pairs, {}, pairLess);
    return .{
        .gpa = gpa,
        .rank = cfg.rank,
        .alpha = cfg.alpha,
        .scale = cfg.scale,
        .digest = hashAdapter(config_bytes, file.map.memory),
        .pairs = pairs,
    };
}

fn alignedUp(n: usize, alignment: usize) !usize {
    const mask = alignment - 1;
    return (try std.math.add(usize, n, mask)) & ~mask;
}

/// Header-only validation and aligned device-byte accounting without reading tensor payloads.
pub fn deviceBytes(gpa: Allocator, io: Io, adapter_dir: []const u8, shape: Shape, alignment: usize) !struct { bytes: usize, rank: usize, pairs: usize } {
    if (alignment == 0 or (alignment & (alignment - 1)) != 0) return error.LoraSizeOverflow;
    const config_path = try std.fs.path.join(gpa, &.{ adapter_dir, "adapter_config.json" });
    defer gpa.free(config_path);
    const weights_path = try std.fs.path.join(gpa, &.{ adapter_dir, "adapter_model.safetensors" });
    defer gpa.free(weights_path);
    const config_bytes = Io.Dir.cwd().readFileAlloc(io, config_path, gpa, .limited(16 << 20)) catch |err| return switch (err) {
        error.FileNotFound, error.NotDir => error.LoraMissingFiles,
        else => err,
    };
    defer gpa.free(config_bytes);
    var scratch: std.heap.ArenaAllocator = .init(gpa);
    defer scratch.deinit();
    const a = scratch.allocator();
    const cfg = try parseConfig(a, config_bytes);
    const file = Io.Dir.cwd().openFile(io, weights_path, .{}) catch |err| return switch (err) {
        error.FileNotFound, error.NotDir => error.LoraMissingFiles,
        else => err,
    };
    defer file.close(io);
    const size = (try file.stat(io)).size;
    var prefix: [8]u8 = undefined;
    if (size < prefix.len or try file.readPositionalAll(io, &prefix, 0) != prefix.len) return error.LoraBadSafetensors;
    const header_len = st.headerSize(std.mem.readInt(u64, &prefix, .little), size) catch return error.LoraBadSafetensors;
    const json = try a.alloc(u8, header_len);
    if (try file.readPositionalAll(io, json, prefix.len) != header_len) return error.LoraBadSafetensors;
    const data_len = std.math.cast(usize, size - prefix.len - header_len) orelse return error.LoraBadSafetensors;
    const header = st.parseHeader(a, json, data_len) catch return error.LoraBadSafetensors;
    const Seen = struct { a: bool = false, b: bool = false };
    const table = try a.alloc(Seen, try std.math.mul(usize, shape.layers, max_slots));
    @memset(table, .{});
    var pair_count: usize = 0;
    for (header.keys(), header.values()) |name, meta| {
        const key = lm.parseAdapterKey(name) orelse return error.LoraMalformedName;
        if (!cfg.matcher.matches(key.module)) return error.LoraTargetNotAllowed;
        const ls = parseLayerSlot(key.module) orelse return error.LoraUntargetedModule;
        if (!shape.slotAllowed(ls.layer, ls.slot)) return error.LoraUntargetedModule;
        const nk = shape.dims(ls.slot);
        const expected_rows = if (key.side == .a) cfg.rank else nk[0];
        const expected_cols = if (key.side == .a) nk[1] else cfg.rank;
        if (meta.rank != 2 or meta.shape[0] != expected_rows or meta.shape[1] != expected_cols) return error.LoraMismatchedShape;
        if (meta.dtype != .f32 and meta.dtype != .bf16 and meta.dtype != .f16) return error.LoraUnsupportedDType;
        const entry = &table[ls.layer * max_slots + @backingInt(ls.slot)];
        if (!entry.a and !entry.b) pair_count += 1;
        const flag = if (key.side == .a) &entry.a else &entry.b;
        if (flag.*) return error.LoraDuplicateFactor;
        flag.* = true;
    }
    if (pair_count == 0) return error.LoraEmptyAdapter;
    var total: usize = 0;
    for (0..shape.layers) |layer| {
        for (std.enums.values(Slot)) |slot| {
            const entry = table[layer * max_slots + @backingInt(slot)];
            if (!entry.a and !entry.b) continue;
            if (!entry.a or !entry.b) return error.LoraMissingFactor;
            const nk = shape.dims(slot);
            const a_bytes = try alignedUp(try std.math.mul(usize, try std.math.mul(usize, nk[1], cfg.rank), 2), alignment);
            const b_bytes = try alignedUp(try std.math.mul(usize, try std.math.mul(usize, cfg.rank, nk[0]), 2), alignment);
            total = try std.math.add(usize, total, try std.math.add(usize, a_bytes, b_bytes));
        }
    }
    return .{ .bytes = total, .rank = cfg.rank, .pairs = pair_count };
}

fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

/// Scalar reference matching `qwen35_loop_lora_{down,up}` and `qwen27_lora_{down,up}` BF16 arithmetic.
pub fn applyRef(x: []const u16, x_stride: usize, a_t: []const u16, b_t: []const u16, out: []u16, out_stride: usize, col0: usize, rows: usize, in: usize, n: usize, rank: usize, work: []u16) !void {
    if (rows == 0) return;
    if (rank == 0 or rank > max_rank or in == 0 or n == 0) return error.LoraMismatchedShape;
    if (x_stride < in or out_stride < col0 + n) return error.LoraMismatchedShape;
    if (a_t.len < in * rank or b_t.len < rank * n or work.len < rows * rank) return error.LoraMismatchedShape;
    if (x.len < (rows - 1) * x_stride + in or out.len < (rows - 1) * out_stride + col0 + n) return error.LoraMismatchedShape;
    @setFloatMode(.strict);
    for (0..rows) |row| {
        const xr = x[row * x_stride ..][0..in];
        const tr = work[row * rank ..][0..rank];
        for (0..rank) |k| {
            var acc: f32 = 0.0;
            for (0..in) |i| acc += bf16ToF32(xr[i]) * bf16ToF32(a_t[i * rank + k]);
            tr[k] = bf16.bits(acc);
        }
        const orow = out[row * out_stride + col0 ..][0..n];
        for (0..n) |j| {
            var acc: f32 = 0.0;
            for (0..rank) |k| acc += bf16ToF32(tr[k]) * bf16ToF32(b_t[k * n + j]);
            const delta = bf16ToF32(bf16.bits(acc));
            orow[j] = bf16.bits(bf16ToF32(orow[j]) + delta);
        }
    }
}

pub fn explain(err: anyerror) ?[]const u8 {
    return switch (err) {
        error.LoraMissingFiles => "--lora: adapter directory must contain adapter_config.json and adapter_model.safetensors",
        error.LoraBadConfig => "--lora: invalid PEFT adapter_config.json",
        error.LoraBadSafetensors => "--lora: invalid adapter_model.safetensors header",
        error.LoraUnsupportedType => "--lora: only PEFT LORA adapters are supported",
        error.LoraUnsupportedVariant => "--lora: DoRA, rsLoRA, fan_in_fan_out, bias, rank_pattern, alpha_pattern and modules_to_save are not supported",
        error.LoraInvalidRank => "--lora: adapter rank r must be an integer from 1 to 256",
        error.LoraInvalidAlpha => "--lora: adapter lora_alpha must be a finite non-negative number",
        error.LoraInvalidTargetModules => "--lora: invalid target_modules in adapter_config.json",
        error.LoraUnsupportedTargetModules => "--lora: unsupported target_modules pattern in adapter_config.json",
        error.LoraMalformedName => "--lora: unexpected tensor name in adapter_model.safetensors",
        error.LoraTargetNotAllowed => "--lora: adapter contains a tensor outside target_modules",
        error.LoraUntargetedModule => "--lora: adapter targets a layer or module outside this dense Qwen3.5 checkpoint",
        error.LoraDuplicateFactor => "--lora: duplicate lora_A or lora_B tensor in adapter_model.safetensors",
        error.LoraMissingFactor => "--lora: adapter has an unpaired lora_A or lora_B tensor",
        error.LoraEmptyAdapter => "--lora: adapter_model.safetensors has no LoRA pairs",
        error.LoraMismatchedShape => "--lora: adapter tensor shape does not match this checkpoint and rank",
        error.LoraUnsupportedDType => "--lora: adapter tensors must be F32, BF16 or F16",
        error.LoraNonFinite => "--lora: adapter contains NaN or infinite weights",
        error.LoraSizeOverflow => "--lora: adapter size overflow",
        else => null,
    };
}

test {
    _ = @import("qwen_peft_lora_test.zig");
}
