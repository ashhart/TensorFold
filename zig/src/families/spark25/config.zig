//! Spark-X2.5/2.6 (spark2_5) admission: the 4B's geometry exactly, MLX affine widths, its RoPE per layer kind.
const std = @import("std");
const fields = @import("config_fields");
const rope_freq = @import("core").rope_freq;
const Activation = @import("core").geglu_erf.Activation;
const eos_ids = @import("checkpoint_eos");

pub const vocab = 131072;
pub const head_dim = 256;
pub const window = 512;
pub const group = 64;
pub const eps: f32 = 1e-6;
pub const sliding_theta: f64 = 10000.0;
pub const full_theta: f64 = 5000000.0;
/// Dims a full layer rotates: partial_rotary_factor 0.25 of 256, the first 64 (pairs d, d + 32).
pub const full_rotated = 64;
/// 1 / sqrt(head_dim).
pub const scale: f32 = 0.0625;

/// The bits the affine kernels read, every linear and the tied embedding at one width.
pub const bit_widths = [_]u8{ 2, 3, 4, 5, 6, 8 };
/// `bits` of the release as published: bf16 weights, no quantization table (Metal serves them; CUDA refuses).
pub const bf16: u8 = 16;

pub const Geometry = struct {
    hidden: usize,
    layers: usize,
    intermediate: usize,
    query_heads: usize,
    kv_heads: usize,

    pub fn queryWidth(g: Geometry) usize {
        return g.query_heads * head_dim;
    }

    pub fn kvWidth(g: Geometry) usize {
        return g.kv_heads * head_dim;
    }

    /// The fused projection's outputs: q, k, v, then a gate a query head.
    pub fn qkvgWidth(g: Geometry) usize {
        return g.queryWidth() + 2 * g.kvWidth() + g.query_heads;
    }
};

/// Spark-X2.6-4B (and 2.5-4B, the same architecture).
pub const spark4b: Geometry = .{ .hidden = 2560, .layers = 36, .intermediate = 10240, .query_heads = 16, .kv_heads = 4 };

pub const Error = error{
    BadSparkConfig,
    BadSparkContext,
    BadSparkEos,
    UnsupportedSparkGeometry,
    UnsupportedSparkRotary,
    UnsupportedSparkQuantization,
} || std.json.ParseError(std.json.Scanner);

pub const Problem = fields.Problem;
comptime {
    std.debug.assert(eos_ids.spark25.max.? == 4);
}

pub const Config = struct {
    geo: Geometry,
    bits: u8,
    context: usize,
    eos: [4]u32 = .{ 0, 0, 0, 0 },
    eos_count: usize = 0,

    /// Reads via `parse`, which keeps the refusal code and discards `parseWhy`'s field text; callers see only the code.
    pub fn read(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !Config {
        const path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
        defer gpa.free(path);
        const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(64 << 20));
        defer gpa.free(bytes);
        return parse(gpa, bytes);
    }
};

/// Whether layer `index` is a full attention layer: every fourth.
pub fn full(index: usize) bool {
    return index % 4 == 3;
}

/// RoPE inverse frequencies [head_dim / 2] as fp32, HF's 1 / theta^(2i / rot) over the rotated dims; 0 past them.
pub fn inverseFrequencies(is_full: bool, out: []f32) void {
    const rot: usize = if (is_full) full_rotated else head_dim;
    const theta = if (is_full) full_theta else sliding_theta;
    rope_freq.proportional(theta, rot, rot / 2, out);
}

fn say(p: *Problem, comptime fmt: []const u8, args: anytype) void {
    var w: std.Io.Writer = .fixed(&p.bytes);
    w.print(fmt, args) catch {}; // full: the text is cut, not refused
    p.len = w.end;
}

fn refuse(p: *Problem, e: Error, comptime fmt: []const u8, args: anytype) Error {
    say(p, fmt, args);
    return e;
}

fn mapped(e: fields.Error) Error {
    return switch (e) {
        error.BadConfigField => error.BadSparkConfig,
    };
}

fn reqValue(r: fields.Reader, key: []const u8) Error!std.json.Value {
    return r.value(key) catch |e| return mapped(e);
}

/// An integer field, full JSON integer range before narrowing (Spark pins compare exact values).
fn reqInt(r: fields.Reader, key: []const u8) Error!i64 {
    return r.requiredInt(i64, key, .{ .min = std.math.minInt(i64), .max = std.math.maxInt(i64) }) catch |e| mapped(e);
}

fn reqFloat(r: fields.Reader, key: []const u8) Error!f64 {
    return r.requiredFloat(key) catch |e| mapped(e);
}

fn expectText(r: fields.Reader, key: []const u8, want: []const u8, e: Error) Error!void {
    const v = r.value(key) catch return e;
    if (v != .string or !std.mem.eql(u8, v.string, want))
        return refuse(r.problem, e, "{s}: {s} must be \"{s}\"", .{ r.source, key, want });
}

/// The MLP is GEGLU through the exact erf GELU: hidden_act must map to it; tanh, other names, non-strings refuse.
fn expectGegluErf(r: fields.Reader) Error!void {
    const v = r.value("hidden_act") catch return error.UnsupportedSparkGeometry;
    if (v == .string and Activation.fromHiddenAct(v.string) == .gelu_erf) return;
    return refuse(r.problem, error.UnsupportedSparkGeometry, "{s}: hidden_act must be \"gelu\"", .{r.source});
}

/// Spark 2.5 keeps its original flag reading: only a JSON true is true; any other kind or absence reads false.
fn isTrue(r: fields.Reader, key: []const u8) bool {
    const v = r.object.get(key) orelse return false;
    return v == .bool and v.bool;
}

/// One uniform MLX affine table: bits the kernels read, groups of 64, no per-module entries.
fn width(p: *Problem, v: std.json.Value, source: []const u8) Error!u8 {
    if (v != .object) return refuse(p, error.BadSparkConfig, "{s} is not an object", .{source});
    const q: fields.Reader = .{ .object = v.object, .source = source, .problem = p };
    var it = q.object.iterator();
    while (it.next()) |e| {
        const k = e.key_ptr.*;
        if (!std.mem.eql(u8, k, "bits") and !std.mem.eql(u8, k, "group_size") and !std.mem.eql(u8, k, "mode")) {
            return refuse(p, error.UnsupportedSparkQuantization, "{s}: key \"{s}\" is not read", .{ source, k });
        }
    }
    if (q.object.get("mode")) |m| {
        if (m != .string or !std.mem.eql(u8, m.string, "affine"))
            return refuse(p, error.UnsupportedSparkQuantization, "{s}: mode must be \"affine\"", .{source});
    }
    if (try reqInt(q, "group_size") != group)
        return refuse(p, error.UnsupportedSparkQuantization, "{s}: group_size must be {d}", .{ source, group });
    const bits = try reqInt(q, "bits");
    for (bit_widths) |b| if (bits == b) return b;
    return refuse(p, error.UnsupportedSparkQuantization, "{s}: bits is {d}, not a supported width", .{ source, bits });
}

fn rope(p: *Problem, ropes: fields.Object, kind: []const u8, source: []const u8, theta: f64, partial: f64) Error!void {
    const rv = ropes.get(kind) orelse return refuse(p, error.BadSparkConfig, "config.json rope_parameters: {s} is missing", .{kind});
    if (rv != .object) return refuse(p, error.BadSparkConfig, "config.json rope_parameters: {s} is not an object", .{kind});
    const r: fields.Reader = .{ .object = rv.object, .source = source, .problem = p };
    if (r.object.get("rope_type")) |t| {
        if (t != .string or !std.mem.eql(u8, t.string, "default"))
            return refuse(p, error.UnsupportedSparkRotary, "{s}: rope_type must be \"default\"", .{source});
    }
    const theta_value = try reqFloat(r, "rope_theta");
    if (theta_value != theta) return refuse(p, error.UnsupportedSparkRotary, "{s}: rope_theta is {d}, expected {d}", .{ source, theta_value, theta });
    const partial_value = try reqFloat(r, "partial_rotary_factor");
    if (partial_value != partial)
        return refuse(p, error.UnsupportedSparkRotary, "{s}: partial_rotary_factor is {d}, expected {d}", .{ source, partial_value, partial });
}

/// `parseWhy` with a scratch `Problem`: a refusal keeps its code and the field text is discarded.
pub fn parse(gpa: std.mem.Allocator, bytes: []const u8) Error!Config {
    var p: Problem = .{};
    return parseWhy(gpa, bytes, &p);
}

/// `parse`, with `p` naming the field behind a refusal; every refusal keeps its code, JSON errors leave `p` empty.
pub fn parseWhy(gpa: std.mem.Allocator, bytes: []const u8, p: *Problem) Error!Config {
    p.len = 0;
    const parsed = try std.json.parseFromSlice(std.json.Value, gpa, bytes, .{});
    defer parsed.deinit();
    const root = if (parsed.value == .object) parsed.value.object else return refuse(p, error.BadSparkConfig, "config.json: the document is not an object", .{});
    const r: fields.Reader = .{ .object = root, .source = "config.json", .problem = p };
    try expectText(r, "model_type", "spark2_5", error.BadSparkConfig);
    const geo = spark4b;
    if (isTrue(r, "attention_bias")) return refuse(p, error.UnsupportedSparkGeometry, "config.json: attention_bias must be false", .{});
    if (isTrue(r, "mlp_bias")) return refuse(p, error.UnsupportedSparkGeometry, "config.json: mlp_bias must be false", .{});
    if (!isTrue(r, "headwise_attn_output_gate")) return refuse(p, error.UnsupportedSparkGeometry, "config.json: headwise_attn_output_gate must be true", .{});
    try expectText(r, "gate_attn_act_mode", "sigmoid", error.UnsupportedSparkGeometry);
    try expectGegluErf(r);
    if (!isTrue(r, "tie_word_embeddings")) return refuse(p, error.UnsupportedSparkGeometry, "config.json: tie_word_embeddings must be true", .{});
    const dims = .{
        .{ "hidden_size", geo.hidden },             .{ "vocab_size", vocab },                    .{ "num_hidden_layers", geo.layers },
        .{ "intermediate_size", geo.intermediate }, .{ "num_attention_heads", geo.query_heads }, .{ "num_key_value_heads", geo.kv_heads },
        .{ "head_dim", head_dim },                  .{ "sliding_window", window },
    };
    inline for (dims) |d| {
        const got = try reqInt(r, d[0]);
        const want = @as(i64, @intCast(d[1]));
        if (got != want) return refuse(p, error.UnsupportedSparkGeometry, "config.json: {s} is {d}, expected {d}", .{ d[0], got, want });
    }
    const eps_value = try reqFloat(r, "rms_norm_eps");
    if (eps_value != 1e-6) return refuse(p, error.UnsupportedSparkGeometry, "config.json: rms_norm_eps is {d}, expected 1e-06", .{eps_value});
    const types = try reqValue(r, "layer_types");
    if (types != .array or types.array.items.len != geo.layers)
        return refuse(p, error.UnsupportedSparkGeometry, "config.json: layer_types must list {d} layer kinds", .{geo.layers});
    for (types.array.items, 0..) |kind, i| {
        const want = if (full(i)) "full_attention" else "sliding_attention";
        if (kind != .string or !std.mem.eql(u8, kind.string, want))
            return refuse(p, error.UnsupportedSparkGeometry, "config.json: layer_types[{d}] must be \"{s}\"", .{ i, want });
    }
    const ropes_value = try reqValue(r, "rope_parameters");
    if (ropes_value != .object) return refuse(p, error.BadSparkConfig, "config.json: rope_parameters is not an object", .{});
    try rope(p, ropes_value.object, "sliding_attention", "config.json rope_parameters.sliding_attention", sliding_theta, 1.0);
    try rope(p, ropes_value.object, "full_attention", "config.json rope_parameters.full_attention", full_theta, 0.25);
    const bits: u8 = if (root.get("quantization")) |qv| try width(p, qv, "config.json quantization") else bf16;
    if (root.get("quantization_config")) |qv| {
        if (try width(p, qv, "config.json quantization_config") != bits)
            return refuse(p, error.UnsupportedSparkQuantization, "config.json: quantization_config disagrees with quantization", .{});
    }
    const context = try reqInt(r, "max_position_embeddings");
    if (context < 1 or context > 1 << 20)
        return refuse(p, error.BadSparkContext, "config.json: max_position_embeddings is {d}, outside 1..{d}", .{ context, 1 << 20 });
    var c: Config = .{ .geo = geo, .bits = bits, .context = @intCast(context) };
    _ = try reqValue(r, "eos_token_id");
    const ids = eos_ids.collect(&c.eos, eos_ids.spark25, parsed.value, .null, .null, vocab) catch
        return refuse(p, error.BadSparkEos, "config.json: eos_token_id is invalid", .{});
    c.eos_count = ids.len;
    return c;
}

const fixture = @embedFile("fixtures/config.json");

test "the 8-bit 4B's config is admitted with its context and end token" {
    const c = try parse(std.testing.allocator, fixture);
    try std.testing.expectEqual(spark4b, c.geo);
    try std.testing.expectEqual(@as(u8, 8), c.bits);
    try std.testing.expectEqual(@as(usize, 1 << 20), c.context);
    try std.testing.expectEqualSlices(u32, &.{1}, c.eos[0..c.eos_count]);
}

test "the release's config, no quantization table, is admitted as bf16" {
    const gpa = std.testing.allocator;
    const tables =
        \\,
        \\  "quantization": {
        \\    "group_size": 64,
        \\    "bits": 8,
        \\    "mode": "affine"
        \\  },
        \\  "quantization_config": {
        \\    "group_size": 64,
        \\    "bits": 8,
        \\    "mode": "affine"
        \\  }
        \\}
    ;
    try std.testing.expect(std.mem.endsWith(u8, std.mem.trimEnd(u8, fixture, "\n"), tables));
    const stripped = try std.mem.replaceOwned(u8, gpa, fixture, tables, "\n}");
    defer gpa.free(stripped);
    const c = try parse(gpa, stripped);
    try std.testing.expectEqual(bf16, c.bits);
    // one table alone is a mismatch, as two tables that disagree are
    const one = "  \"quantization\": {\n    \"group_size\": 64,\n    \"bits\": 8,\n    \"mode\": \"affine\"\n  },\n";
    const lone = try std.mem.replaceOwned(u8, gpa, fixture, one, "");
    defer gpa.free(lone);
    try std.testing.expect(!std.mem.eql(u8, lone, fixture));
    try std.testing.expectError(error.UnsupportedSparkQuantization, parse(gpa, lone));
}

test "other layouts are refused by name" {
    const gpa = std.testing.allocator;
    const cases = .{
        .{ "\"sliding_window\": 512", "\"sliding_window\": 1024", error.UnsupportedSparkGeometry },
        .{ "\"hidden_act\": \"gelu\"", "\"hidden_act\": \"silu\"", error.UnsupportedSparkGeometry },
        .{ "\"headwise_attn_output_gate\": true", "\"headwise_attn_output_gate\": false", error.UnsupportedSparkGeometry },
        .{ "\"partial_rotary_factor\": 0.25", "\"partial_rotary_factor\": 0.5", error.UnsupportedSparkRotary },
        .{ "\"bits\": 8", "\"bits\": 7", error.UnsupportedSparkQuantization },
        .{ "\"model_type\": \"spark2_5\"", "\"model_type\": \"spark3\"", error.BadSparkConfig },
    };
    inline for (cases) |c| {
        const bytes = try std.mem.replaceOwned(u8, gpa, fixture, c[0], c[1]);
        defer gpa.free(bytes);
        try std.testing.expect(!std.mem.eql(u8, bytes, fixture));
        try std.testing.expectError(c[2], parse(gpa, bytes));
    }
}

test "the RoPE table is transformers' fp32 words, 0 past the rotated dims" {
    var out: [head_dim / 2]f32 = undefined;
    var old: [head_dim / 2]f32 = undefined;
    for ([_]bool{ false, true }) |is_full| {
        inverseFrequencies(is_full, &out);
        const rot: usize = if (is_full) full_rotated else head_dim;
        const theta = if (is_full) full_theta else sliding_theta;
        for (&old, 0..) |*f, i| {
            if (2 * i >= rot) {
                f.* = 0;
                continue;
            }
            const e: f32 = @as(f32, @floatFromInt(2 * i)) / @as(f32, @floatFromInt(rot));
            const p: f32 = @floatCast(std.math.pow(f64, theta, e));
            f.* = 1.0 / p;
        }
        try std.testing.expectEqualSlices(f32, &old, &out);
    }
}

test {
    _ = @import("config_test.zig");
}

test "layer kinds and RoPE tables" {
    try std.testing.expect(!full(0) and full(3) and full(35) and !full(34));
    var f: [head_dim / 2]f32 = undefined;
    inverseFrequencies(true, &f);
    try std.testing.expectEqual(@as(f32, 1), f[0]);
    try std.testing.expect(f[31] > 0 and f[32] == 0 and f[127] == 0);
    var s: [head_dim / 2]f32 = undefined;
    inverseFrequencies(false, &s);
    try std.testing.expect(s[127] > 0 and s[127] < s[1]);
}
