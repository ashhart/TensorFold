//! Qwen3-VL configuration, quantization admission (BF16 and 128x128 FineGrainedFP8), and geometry validation.
const std = @import("std");
const core = @import("core");
const vl = core.qwen_vl;

pub const Quant = enum { bf16, fp8_block128 };

pub const Config = struct {
    hidden: usize,
    intermediate: usize,
    layers: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    vocab: usize,
    eps: f32,
    context: usize,
    theta: f64,
    tie_word_embeddings: bool,
    mrope_section: [3]u32,
    quant: Quant,
    deepstack_len: u32 = 0,
    deepstack: [vl.Config.max_deepstack]u32 = @splat(0),

    pub fn qWidth(c: Config) usize {
        return c.heads * c.head_dim;
    }

    pub fn kvWidth(c: Config) usize {
        return c.kv_heads * c.head_dim;
    }

    pub fn group(c: Config) usize {
        return c.heads / c.kv_heads;
    }

    pub fn parse(gpa: std.mem.Allocator, json_bytes: []const u8) !Config {
        const parsed = std.json.parseFromSlice(std.json.Value, gpa, json_bytes, .{}) catch
            return error.InvalidQwen3VLConfig;
        defer parsed.deinit();
        if (parsed.value != .object) return error.InvalidQwen3VLConfig;
        const root = parsed.value.object;
        const tc_val = root.get("text_config");
        const tc = if (tc_val != null and tc_val.? == .object) tc_val.?.object else root;

        const hidden = try posInt(tc, "hidden_size");
        const intermediate = try posInt(tc, "intermediate_size");
        const layers = try posInt(tc, "num_hidden_layers");
        const heads = try posInt(tc, "num_attention_heads");
        const kv_heads = try posInt(tc, "num_key_value_heads");
        const head_dim = if (tc.get("head_dim") != null) try posInt(tc, "head_dim") else hidden / heads;
        const vocab = try posInt(tc, "vocab_size");
        const context = try posInt(tc, "max_position_embeddings");
        const eps: f32 = if (tc.get("rms_norm_eps")) |v| @floatCast(try numVal(v)) else 1e-6;

        if (tc.get("attention_bias")) |ab| {
            if (ab != .bool or ab.bool) return error.UnsupportedQwen3VLBias;
        }
        if (tc.get("hidden_act")) |act| {
            if (act != .string or !std.mem.eql(u8, act.string, "silu")) return error.UnsupportedQwen3VLActivation;
        }

        const tie = if (tc.get("tie_word_embeddings")) |tv|
            (if (tv == .bool) tv.bool else return error.InvalidQwen3VLConfig)
        else if (root.get("tie_word_embeddings")) |rv|
            (if (rv == .bool) rv.bool else return error.InvalidQwen3VLConfig)
        else
            false;

        const rope = tc.get("rope_parameters") orelse tc.get("rope_scaling") orelse return error.UnsupportedQwen3VLRope;
        if (rope != .object) return error.UnsupportedQwen3VLRope;
        const theta: f64 = if (rope.object.get("rope_theta")) |tv|
            try numVal(tv)
        else if (tc.get("rope_theta")) |tv|
            try numVal(tv)
        else
            5000000.0;
        const inter = rope.object.get("mrope_interleaved") orelse return error.UnsupportedQwen3VLRope;
        const sec = rope.object.get("mrope_section") orelse return error.UnsupportedQwen3VLRope;
        if (inter != .bool or !inter.bool or sec != .array or sec.array.items.len != 3)
            return error.UnsupportedQwen3VLRope;
        var mrope_section: [3]u32 = undefined;
        for (sec.array.items, &mrope_section) |item, *dst| {
            if (item != .integer or item.integer <= 0) return error.UnsupportedQwen3VLRope;
            dst.* = @intCast(item.integer);
        }
        if (!std.mem.eql(u32, &mrope_section, &.{ 24, 20, 20 })) return error.UnsupportedQwen3VLRope;

        if (head_dim != 128) return error.UnsupportedQwen3VLHeadDim;
        if (kv_heads == 0 or heads % kv_heads != 0 or heads / kv_heads > 16) return error.UnsupportedQwen3VLGroup;
        if (hidden % 128 != 0 or intermediate % 128 != 0) return error.UnsupportedQwen3VLAlignment;

        const quant = try parseQuant(root);

        var out: Config = .{
            .hidden = hidden,
            .intermediate = intermediate,
            .layers = layers,
            .heads = heads,
            .kv_heads = kv_heads,
            .head_dim = head_dim,
            .vocab = vocab,
            .eps = eps,
            .context = context,
            .theta = theta,
            .tie_word_embeddings = tie,
            .mrope_section = mrope_section,
            .quant = quant,
        };
        if (root.get("vision_config")) |vc| if (vc == .object) {
            if (vc.object.get("deepstack_visual_indexes")) |ds| if (ds == .array) {
                if (ds.array.items.len > vl.Config.max_deepstack) return error.UnsupportedQwen3VLDeepStack;
                for (ds.array.items, 0..) |idx, k| {
                    if (idx != .integer or idx.integer < 0) return error.UnsupportedQwen3VLDeepStack;
                    out.deepstack[k] = @intCast(idx.integer);
                }
                out.deepstack_len = @intCast(ds.array.items.len);
            };
        };
        return out;
    }

    pub fn read(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !Config {
        const path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
        defer gpa.free(path);
        const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(16 << 20));
        defer gpa.free(bytes);
        return parse(gpa, bytes);
    }
};

fn parseQuant(root: std.json.ObjectMap) !Quant {
    const qv = root.get("quantization_config") orelse return .bf16;
    if (qv == .null) return .bf16;
    if (qv != .object) return error.UnsupportedQwen3VLQuantization;
    const q = qv.object;
    const method = q.get("quant_method") orelse return error.UnsupportedQwen3VLQuantization;
    if (method != .string or !std.mem.eql(u8, method.string, "fp8")) return error.UnsupportedQwen3VLQuantization;
    const wbs = q.get("weight_block_size") orelse return error.UnsupportedQwen3VLQuantization;
    if (wbs != .array or wbs.array.items.len != 2) return error.UnsupportedQwen3VLQuantization;
    for (wbs.array.items) |b| if (b != .integer or b.integer != 128) return error.UnsupportedQwen3VLQuantization;
    if (q.get("scale_fmt")) |sf| {
        if (sf != .string or !std.mem.eql(u8, sf.string, "float")) return error.UnsupportedQwen3VLQuantization;
    }
    if (q.get("activation_scheme")) |ac| {
        if (ac != .string or !std.mem.eql(u8, ac.string, "dynamic")) return error.UnsupportedQwen3VLQuantization;
    }
    return .fp8_block128;
}

fn posInt(obj: std.json.ObjectMap, key: []const u8) !usize {
    const v = obj.get(key) orelse return error.InvalidQwen3VLConfig;
    if (v != .integer or v.integer <= 0) return error.InvalidQwen3VLConfig;
    return @intCast(v.integer);
}

fn numVal(v: std.json.Value) !f64 {
    return switch (v) {
        .float => v.float,
        .integer => @floatFromInt(v.integer),
        else => error.InvalidQwen3VLConfig,
    };
}

test "Qwen3-VL config parses BF16 and FineGrainedFP8 configs and refuses invalid mrope or quant" {
    const a = std.testing.allocator;
    const sample_fp8 =
        \\{"model_type":"qwen3_vl","tie_word_embeddings":true,
        \\"quantization_config":{"activation_scheme":"dynamic","quant_method":"fp8","scale_fmt":"float","weight_block_size":[128,128]},
        \\"text_config":{"hidden_size":2560,"intermediate_size":9728,"num_hidden_layers":36,"num_attention_heads":32,
        \\"num_key_value_heads":8,"head_dim":128,"vocab_size":151936,"max_position_embeddings":262144,"rms_norm_eps":1e-6,
        \\"hidden_act":"silu","attention_bias":false,"rope_parameters":{"mrope_interleaved":true,"mrope_section":[24,20,20],"rope_theta":5000000}},
        \\"vision_config":{"deepstack_visual_indexes":[5,11,17]}}
    ;
    const c = try Config.parse(a, sample_fp8);
    try std.testing.expectEqual(Quant.fp8_block128, c.quant);
    try std.testing.expect(c.tie_word_embeddings);
    try std.testing.expectEqual(@as(usize, 36), c.layers);
    try std.testing.expectEqual(@as(u32, 3), c.deepstack_len);
    try std.testing.expectEqual([3]u32{ 24, 20, 20 }, c.mrope_section);

    const bad_rope = try std.mem.replaceOwned(u8, a, sample_fp8, "[24,20,20]", "[11,11,10]");
    defer a.free(bad_rope);
    try std.testing.expectError(error.UnsupportedQwen3VLRope, Config.parse(a, bad_rope));

    const bad_quant = try std.mem.replaceOwned(u8, a, sample_fp8, "[128,128]", "[64,64]");
    defer a.free(bad_quant);
    try std.testing.expectError(error.UnsupportedQwen3VLQuantization, Config.parse(a, bad_quant));
}
