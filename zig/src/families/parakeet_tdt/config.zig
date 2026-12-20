//! Parakeet-TDT admission: encoder, LSTM prediction, TDT joint and the rules a checkpoint must meet.
const std = @import("std");
const Value = std.json.Value;
const Object = std.json.ObjectMap;

pub const max_durations = 32;
pub const max_vocab = 1_000_000;

pub const WeightDType = enum { f32, bf16, f16, quantized, other };

pub fn weightDType(name: []const u8) WeightDType {
    if (eqlAny(name, &.{ "float32", "fp32", "f32", "32" })) return .f32;
    if (eqlAny(name, &.{ "bfloat16", "bf16" })) return .bf16;
    if (eqlAny(name, &.{ "float16", "fp16", "half" })) return .f16;
    for ([_][]const u8{ "int8", "int4", "uint8", "q4", "q8", "fp8", "nf4", "quant", "exl" }) |q| {
        if (containsIgnoreCase(name, q)) return .quantized;
    }
    return .other;
}

/// The durations a TDT head may skip, in frames.
pub const Durations = struct {
    values: [max_durations]usize = undefined,
    len: usize = 0,

    pub fn init(items: []const usize) !Durations {
        if (items.len == 0 or items.len > max_durations) return error.BadDurations;
        var d: Durations = .{};
        for (items) |v| {
            if (v > 64) return error.BadDurations;
            d.values[d.len] = v;
            d.len += 1;
        }
        return d;
    }

    pub fn slice(self: *const Durations) []const usize {
        return self.values[0..self.len];
    }
};

pub const Encoder = struct {
    d: usize,
    layers: usize,
    heads: usize,
    ffn: usize,
    conv_kernel: usize,
    channels: usize, // subsampling_conv_channels
    subsampling: usize, // factor, always 8 for this family
    mels: usize,
    max_positions: usize,

    pub fn headDim(e: Encoder) usize {
        return e.d / e.heads;
    }

    pub fn subsampledLength(e: Encoder, frames: usize) usize {
        _ = e;
        return frames / 8 + @intFromBool(frames % 8 != 0);
    }

    pub fn subsampledMels(e: Encoder) usize {
        return e.mels / e.subsampling;
    }
};

pub const Config = struct {
    encoder: Encoder,
    decoder_hidden: usize,
    decoder_layers: usize,
    joint_hidden: usize,
    vocab: usize,
    blank: usize,
    durations: Durations,
    max_symbols: usize,
    blank_as_pad: bool = false,

    pub fn validate(self: Config) !void {
        const e = self.encoder;
        if (e.d == 0 or e.d > 8192) return error.UnsupportedGeometry;
        if (e.heads == 0 or e.heads > 64 or e.d % e.heads != 0) return error.UnsupportedGeometry;
        const dim = e.headDim();
        if (dim == 0 or dim % 2 != 0 or dim > 512) return error.UnsupportedGeometry;
        if (e.layers == 0 or e.layers > 128) return error.UnsupportedGeometry;
        const want_ffn = std.math.mul(usize, e.d, 4) catch return error.UnsupportedGeometry;
        if (e.ffn != want_ffn or e.ffn > 32768) return error.UnsupportedGeometry;
        if (e.conv_kernel < 3 or e.conv_kernel > 31 or e.conv_kernel % 2 == 0) return error.UnsupportedGeometry;
        if (e.channels == 0 or e.channels > 4096) return error.UnsupportedGeometry;
        if (e.subsampling != 8) return error.UnsupportedGeometry;
        if (e.mels < 8 or e.mels > 512 or e.mels % e.subsampling != 0) return error.UnsupportedGeometry;
        if (e.max_positions == 0 or e.max_positions > 100000) return error.UnsupportedGeometry;
        if (self.decoder_hidden == 0 or self.decoder_hidden > 4096) return error.UnsupportedGeometry;
        if (self.decoder_layers != 2) return error.UnsupportedGeometry;
        if (self.joint_hidden == 0 or self.joint_hidden > 4096) return error.UnsupportedGeometry;
        if (self.vocab < 2 or self.vocab > max_vocab or self.blank >= self.vocab) return error.UnsupportedGeometry;
        if (self.durations.len == 0 or self.durations.len > max_durations) return error.BadDurations;
        var positive = false;
        for (self.durations.slice()) |d| {
            if (d > 64) return error.BadDurations;
            positive = positive or d > 0;
        }
        if (!positive) return error.BadDurations;
        if (self.max_symbols == 0 or self.max_symbols > 64) return error.BadConfig;
    }

    pub fn headDim(self: Config) usize {
        return self.encoder.headDim();
    }

    /// The published checkpoint's geometry.
    pub fn parakeetV3() Config {
        return .{
            .encoder = .{ .d = 1024, .layers = 24, .heads = 8, .ffn = 4096, .conv_kernel = 9, .channels = 256, .subsampling = 8, .mels = 128, .max_positions = 5000 },
            .decoder_hidden = 640,
            .decoder_layers = 2,
            .joint_hidden = 640,
            .vocab = 8193,
            .blank = 8192,
            .durations = Durations.init(&.{ 0, 1, 2, 3, 4 }) catch unreachable,
            .max_symbols = 10,
        };
    }

    /// `config.json` or a NeMo `model_config.yaml`'s text.
    pub fn parse(gpa: std.mem.Allocator, text: []const u8) !Config {
        const first = std.mem.trimStart(u8, text, " \t\r\n");
        if (first.len > 0 and first[0] == '{') return parseJson(gpa, text);
        return parseYaml(gpa, text);
    }

    /// `dir`/config.json, else `dir`/model_config.yaml.
    pub fn read(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !Config {
        for ([_][]const u8{ "config.json", "model_config.yaml" }) |name| {
            const path = try std.fs.path.join(gpa, &.{ dir, name });
            defer gpa.free(path);
            const bytes = std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(if (std.mem.eql(u8, name, "config.json")) 64 << 20 else 1 << 24)) catch |err| {
                if (err == error.FileNotFound) continue;
                return err;
            };
            defer gpa.free(bytes);
            return parse(gpa, bytes);
        }
        return error.ConfigNotFound;
    }
};

fn parseJson(gpa: std.mem.Allocator, text: []const u8) !Config {
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const doc = try std.json.parseFromSliceLeaky(Value, arena.allocator(), text, .{});
    const root = object(doc) orelse return error.BadConfig;
    try checkDtype(root.get("dtype"));
    try checkDtype(root.get("torch_dtype"));
    if (root.get("quantization_config") != null) return error.UnsupportedWeightDType;
    const enc = object(root.get("encoder_config")) orelse return error.BadConfig;
    const d = try size(enc.get("hidden_size"));
    const heads = try size(enc.get("num_attention_heads"));
    const ffn = if (enc.get("intermediate_size")) |v| try size(v) else try mul(d, 4);
    const mels = try size(enc.get("num_mel_bins"));
    const vocab = try size(root.get("vocab_size"));
    const blank = try size(root.get("blank_token_id"));
    if (vocab > max_vocab or blank >= vocab) return error.UnsupportedGeometry;
    const c: Config = .{
        .encoder = .{
            .d = d,
            .layers = try size(enc.get("num_hidden_layers")),
            .heads = heads,
            .ffn = ffn,
            .conv_kernel = try size(enc.get("conv_kernel_size")),
            .channels = try size(enc.get("subsampling_conv_channels")),
            .subsampling = try size(enc.get("subsampling_factor")),
            .mels = mels,
            .max_positions = try size(enc.get("max_position_embeddings")),
        },
        .decoder_hidden = try size(root.get("decoder_hidden_size")),
        .decoder_layers = try size(root.get("num_decoder_layers")),
        .joint_hidden = if (root.get("joint_hidden_size")) |v| try size(v) else try size(root.get("decoder_hidden_size")),
        .vocab = vocab,
        .blank = blank,
        .durations = try jsonDurations(root.get("durations")),
        .max_symbols = try size(root.get("max_symbols_per_step")),
        .blank_as_pad = if (root.get("blank_as_pad")) |v| try boolean(v) else false,
    };
    try c.validate();
    return c;
}

fn jsonDurations(v: ?Value) !Durations {
    const x = v orelse return error.BadDurations;
    if (x != .array) return error.BadDurations;
    var values: [max_durations]usize = undefined;
    if (x.array.items.len == 0 or x.array.items.len > max_durations) return error.BadDurations;
    for (x.array.items, 0..) |item, i| {
        if (item != .integer or item.integer < 0) return error.BadDurations;
        values[i] = std.math.cast(usize, item.integer) orelse return error.BadDurations;
    }
    return Durations.init(values[0..x.array.items.len]);
}

fn checkDtype(v: ?Value) !void {
    const x = v orelse return;
    if (x != .string) return error.BadConfig;
    if (weightDType(x.string) != .f32) return error.UnsupportedWeightDType;
}

fn object(v: ?Value) ?Object {
    const x = v orelse return null;
    return if (x == .object) x.object else null;
}

fn size(v: ?Value) !usize {
    const x = v orelse return error.BadConfig;
    if (x != .integer or x.integer < 0) return error.BadConfig;
    return std.math.cast(usize, x.integer) orelse error.BadConfig;
}

fn boolean(v: Value) !bool {
    if (v != .bool) return error.BadConfig;
    return v.bool;
}

fn mul(a: usize, b: usize) !usize {
    return std.math.mul(usize, a, b) catch error.Overflow;
}

fn add(a: usize, b: usize) !usize {
    return std.math.add(usize, a, b) catch error.Overflow;
}

fn eqlAny(s: []const u8, names: []const []const u8) bool {
    for (names) |n| if (std.ascii.eqlIgnoreCase(s, n)) return true;
    return false;
}

fn containsIgnoreCase(haystack: []const u8, needle: []const u8) bool {
    if (needle.len == 0) return true;
    if (needle.len > haystack.len) return false;
    var i: usize = 0;
    while (i + needle.len <= haystack.len) : (i += 1) {
        if (std.ascii.eqlIgnoreCase(haystack[i .. i + needle.len], needle)) return true;
    }
    return false;
}

// A small YAML reader: nested maps by indentation, scalars and dash lists.
const Node = union(enum) {
    scalar: []const u8,
    list: std.ArrayListUnmanaged([]const u8),
    map: *Map,
};
const Map = std.StringArrayHashMapUnmanaged(Node);

const Frame = struct { indent: usize, map: *Map, key: []const u8 = "" };

fn parseYaml(gpa: std.mem.Allocator, text: []const u8) !Config {
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const root = try yaml(a, text);
    const model = nodeAt(root, &.{"model"}) orelse root;
    const enc = child(model, "encoder") orelse return error.BadConfig;
    const pre = child(model, "preprocessor");
    const d = try usizeAt(enc, "d_model");
    const factor = if (child(enc, "ff_expansion_factor")) |v| try usizeNode(v) else 4;
    const ffn = try mul(d, factor);
    const mels = if (child(enc, "feat_in")) |v| try usizeNode(v) else if (pre) |p| try usizeAt(p, "features") else return error.BadConfig;
    const dec = child(model, "decoder") orelse return error.BadConfig;
    const pred = child(dec, "prednet") orelse dec;
    const joint = child(model, "joint") orelse return error.BadConfig;
    const jointnet = child(joint, "jointnet") orelse joint;
    const labels = child(model, "labels");
    const num_classes = if (child(joint, "num_classes")) |v| try usizeNode(v) else null;
    var vocab: usize = undefined;
    var blank: usize = undefined;
    if (labels) |l| {
        const n = listLen(l);
        if (n == 0 or n >= max_vocab) return error.UnsupportedGeometry;
        if (blankTokenIndex(l)) |at| {
            // The labels list carries the blank itself.
            vocab = n;
            blank = at;
            if (num_classes) |nc| if (try add(nc, 1) != n) return error.BadConfig;
        } else {
            // NeMo lists the non-blank pieces; the blank is the next index.
            if (num_classes) |nc| if (nc != n) return error.BadConfig;
            vocab = try add(n, 1);
            blank = n;
        }
    } else if (num_classes) |nc| {
        if (nc == 0 or nc >= max_vocab) return error.UnsupportedGeometry;
        vocab = try add(nc, 1);
        blank = nc;
    } else return error.BadConfig;
    const max_positions = if (child(enc, "pos_emb_max_len")) |v| try usizeNode(v) else try usizeAt(enc, "max_position_embeddings");
    const decoder_layers = if (child(pred, "pred_rnn_layers")) |v| try usizeNode(v) else if (child(dec, "pred_rnn_layers")) |v| try usizeNode(v) else try usizeAt(pred, "num_layers");
    const blank_as_pad = if (child(pred, "blank_as_pad")) |v| try truthyNode(v) else if (child(dec, "blank_as_pad")) |v| try truthyNode(v) else false;
    const c: Config = .{
        .encoder = .{
            .d = d,
            .layers = try usizeAt(enc, "n_layers"),
            .heads = try usizeAt(enc, "n_heads"),
            .ffn = ffn,
            .conv_kernel = try usizeAt(enc, "conv_kernel_size"),
            .channels = try usizeAt(enc, "subsampling_conv_channels"),
            .subsampling = try usizeAt(enc, "subsampling_factor"),
            .mels = mels,
            .max_positions = max_positions,
        },
        .decoder_hidden = try usizeAt(pred, "pred_hidden"),
        .decoder_layers = decoder_layers,
        .joint_hidden = if (child(jointnet, "joint_hidden")) |v| try usizeNode(v) else try usizeAt(pred, "pred_hidden"),
        .vocab = vocab,
        .blank = blank,
        .durations = try yamlDurations(model),
        .max_symbols = if (child(model, "decoding")) |x| try usizeAtDefault(x, "max_symbols_per_step", 10) else 10,
        .blank_as_pad = blank_as_pad,
    };
    if (child(model, "precision")) |v| {
        const s = switch (v) {
            .scalar => |s| s,
            else => return error.UnsupportedWeightDType,
        };
        if (weightDType(s) != .f32) return error.UnsupportedWeightDType;
    }
    if (child(model, "quantization_config") != null) return error.UnsupportedWeightDType;
    try c.validate();
    return c;
}

fn yaml(a: std.mem.Allocator, text: []const u8) !Node {
    const root = try a.create(Map);
    root.* = .empty;
    var stack: std.ArrayListUnmanaged(Frame) = .empty;
    try stack.append(a, .{ .indent = 0, .map = root });
    var it = std.mem.splitScalar(u8, text, '\n');
    while (it.next()) |raw| {
        const line = stripComment(std.mem.trimEnd(u8, raw, "\r"));
        if (line.len == 0) continue;
        const body = std.mem.trimStart(u8, line, " ");
        if (body.len == 0) continue;
        const indent = line.len - body.len;
        while (stack.items.len > 1 and indent < stack.items[stack.items.len - 1].indent) _ = stack.pop();
        const top = &stack.items[stack.items.len - 1];
        if (std.mem.startsWith(u8, body, "- ")) {
            const item = try a.dupe(u8, std.mem.trim(u8, unquote(body[2..]), " "));
            var fi = stack.items.len;
            while (fi > 0) {
                fi -= 1;
                if (stack.items[fi].key.len != 0) break;
            }
            if (fi >= stack.items.len or stack.items[fi].key.len == 0) return error.BadConfig;
            const owner = &stack.items[fi];
            const existing = owner.map.getPtr(owner.key) orelse return error.BadConfig;
            switch (existing.*) {
                .list => |*l| try l.append(a, item),
                .scalar => |s| {
                    if (s.len != 0) return error.BadConfig;
                    existing.* = .{ .list = .empty };
                    try existing.list.append(a, item);
                },
                .map => {
                    existing.* = .{ .list = .empty };
                    try existing.list.append(a, item);
                },
            }
            continue;
        }
        const colon = std.mem.indexOfScalar(u8, body, ':') orelse continue;
        const key = std.mem.trim(u8, unquote(body[0..colon]), " ");
        const rest = std.mem.trim(u8, body[colon + 1 ..], " ");
        if (key.len == 0) return error.BadConfig;
        if (rest.len == 0) {
            const m = try a.create(Map);
            m.* = .empty;
            try top.map.put(a, try a.dupe(u8, key), .{ .map = m });
            top.key = try a.dupe(u8, key);
            try stack.append(a, .{ .indent = indent + 1, .map = m, .key = "" });
        } else if (rest.len >= 2 and rest[0] == '[' and rest[rest.len - 1] == ']') {
            try top.map.put(a, try a.dupe(u8, key), .{ .list = try inlineList(a, rest) });
            top.key = try a.dupe(u8, key);
        } else {
            try top.map.put(a, try a.dupe(u8, key), .{ .scalar = try a.dupe(u8, unquote(rest)) });
            top.key = try a.dupe(u8, key);
        }
    }
    return .{ .map = root };
}

fn unquote(s: []const u8) []const u8 {
    const t = std.mem.trim(u8, s, " ");
    if (t.len >= 2 and (t[0] == '"' and t[t.len - 1] == '"' or t[0] == '\'' and t[t.len - 1] == '\'')) return t[1 .. t.len - 1];
    return t;
}

/// A line's inline `#` comment cut off, with `#` inside single or double quotes kept.
fn stripComment(line: []const u8) []const u8 {
    var quote: u8 = 0;
    for (line, 0..) |ch, i| {
        if (quote != 0) {
            if (ch == quote) quote = 0;
            continue;
        }
        if (ch == '"' or ch == '\'') {
            quote = ch;
            continue;
        }
        if (ch == '#') return std.mem.trimEnd(u8, line[0..i], " \t");
    }
    return line;
}

fn inlineList(a: std.mem.Allocator, text: []const u8) !std.ArrayListUnmanaged([]const u8) {
    var out: std.ArrayListUnmanaged([]const u8) = .empty;
    const inner = std.mem.trim(u8, text[1 .. text.len - 1], " ");
    if (inner.len == 0) return out;
    var it = std.mem.splitScalar(u8, inner, ',');
    while (it.next()) |raw| try out.append(a, try a.dupe(u8, std.mem.trim(u8, unquote(raw), " ")));
    return out;
}

fn nodeAt(n: Node, path: []const []const u8) ?Node {
    var cur = n;
    for (path) |key| {
        cur = switch (cur) {
            .map => |m| m.get(key) orelse return null,
            else => return null,
        };
    }
    return cur;
}

fn child(n: Node, key: []const u8) ?Node {
    const m = switch (n) {
        .map => |m| m,
        else => return null,
    };
    return m.get(key);
}

fn usizeNode(n: Node) !usize {
    const s = switch (n) {
        .scalar => |s| s,
        else => return error.BadConfig,
    };
    return std.fmt.parseInt(usize, s, 10) catch error.BadConfig;
}

fn usizeAt(n: Node, key: []const u8) !usize {
    return usizeNode(child(n, key) orelse return error.BadConfig);
}

fn usizeAtDefault(n: Node, key: []const u8, d: usize) !usize {
    const v = child(n, key) orelse return d;
    return usizeNode(v);
}

fn truthyNode(n: Node) !bool {
    const s = switch (n) {
        .scalar => |s| s,
        else => return error.BadConfig,
    };
    if (std.ascii.eqlIgnoreCase(s, "true") or std.mem.eql(u8, s, "1")) return true;
    if (std.ascii.eqlIgnoreCase(s, "false") or std.mem.eql(u8, s, "0")) return false;
    return error.BadConfig;
}

fn listLen(n: Node) usize {
    return switch (n) {
        .list => |l| l.items.len,
        else => 0,
    };
}

fn blankTokenIndex(n: Node) ?usize {
    const l = switch (n) {
        .list => |l| l,
        else => return null,
    };
    for (l.items, 0..) |item, i| if (std.mem.eql(u8, item, "<blank>") or std.mem.eql(u8, item, "<blk>")) return i;
    return null;
}

fn yamlDurations(model: Node) !Durations {
    const paths = [_][]const []const u8{
        &.{ "loss", "durations" },
        &.{ "model_defaults", "tdt_durations" },
        &.{ "decoding", "durations" },
        &.{"durations"},
    };
    for (paths) |path| {
        const n = nodeAt(model, path) orelse continue;
        const l = switch (n) {
            .list => |l| l,
            else => return error.BadDurations,
        };
        if (l.items.len == 0 or l.items.len > max_durations) return error.BadDurations;
        var values: [max_durations]usize = undefined;
        for (l.items, 0..) |item, i| values[i] = std.fmt.parseInt(usize, item, 10) catch return error.BadDurations;
        return Durations.init(values[0..l.items.len]);
    }
    return error.BadDurations;
}

test "config: the published checkpoint and named refusals" {
    const c = Config.parakeetV3();
    try c.validate();
    try std.testing.expectEqual(@as(usize, 128), c.headDim());
    try std.testing.expectEqual(@as(usize, 3), c.encoder.subsampledLength(17));
    try std.testing.expectEqual(@as(usize, 16), c.encoder.subsampledMels());
    try std.testing.expectError(error.UnsupportedGeometry, blk: {
        var x = c;
        x.encoder.ffn = 3000;
        break :blk x.validate();
    });
    try std.testing.expectEqual(WeightDType.bf16, weightDType("BF16"));
    try std.testing.expectEqual(WeightDType.quantized, weightDType("q8_0"));
}
