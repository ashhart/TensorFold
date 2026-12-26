//! Nemotron 3.5 Decision's config.json (a bidirectional Ministral 3) and decision.json, refused with every reason.
const std = @import("std");
const quant = @import("quant.zig");

pub const architecture = "NemotronForDecision";

/// The YaRN rotary settings of `rope_parameters` (the only rope type this family reads).
pub const Rope = struct {
    theta: f64,
    factor: f64,
    original_max: usize,
    beta_fast: f64,
    beta_slow: f64,
    mscale: f64,
    mscale_all_dim: f64,
    llama4_beta: f64, // Ministral 3 query scale past original window: 1 + beta * log(1 + floor(p / original))
    truncate: bool,
};

pub const Config = struct {
    hidden: usize,
    ffn: usize,
    layers: usize,
    heads: usize,
    kv_heads: usize,
    dim: usize,
    eps: f32,
    vocab: usize,
    positions: usize, // max_position_embeddings
    rope: Rope,
    quant: quant.Plan = .{}, // every projection bf16 unless the checkpoint is a ModelOpt export

    pub fn qkv(c: Config) usize {
        return (c.heads + 2 * c.kv_heads) * c.dim;
    }

    /// `dir`'s config.json, or null with `problem` (from `a`) naming every check it fails.
    pub fn load(a: std.mem.Allocator, io: std.Io, dir: []const u8, problem: *[]const u8) !?Config {
        const bytes = try readFile(a, io, dir, "config.json");
        defer a.free(bytes);
        return parse(a, bytes, problem);
    }

    pub fn parse(a: std.mem.Allocator, text: []const u8, problem: *[]const u8) !?Config {
        var arena: std.heap.ArenaAllocator = .init(a);
        defer arena.deinit();
        const doc = try std.json.parseFromSliceLeaky(std.json.Value, arena.allocator(), text, .{});
        if (doc != .object) return error.BadNemotronDecisionConfig;
        const o = doc.object;
        var bad: std.ArrayList([]const u8) = .empty;
        const aa = arena.allocator();
        if (!hasArchitecture(o)) try bad.append(aa, "no NemotronForDecision architecture");
        if (!eqlStr(o.get("model_type"), "ministral3")) try bad.append(aa, "a model_type other than ministral3");
        if (truthy(o.get("attention_bias")) or truthy(o.get("mlp_bias"))) try bad.append(aa, "a projection bias");
        if (truthy(o.get("tie_word_embeddings"))) try bad.append(aa, "a tied head (the checkpoint's lm_head is its own)");
        if (truthy(o.get("is_causal"))) try bad.append(aa, "causal attention (decision reads are bidirectional)");
        if (o.get("sliding_window")) |w| if (w != .null) try bad.append(aa, "a sliding window");
        if (!eqlStr(o.get("hidden_act"), "silu")) try bad.append(aa, "an activation other than silu");
        const rp = if (o.get("rope_parameters")) |r| (if (r == .object) r.object else null) else null;
        if (rp == null or !eqlStr(rp.?.get("rope_type"), "yarn")) try bad.append(aa, "a rope type other than yarn");
        const c: Config = .{
            .hidden = int(o.get("hidden_size")),
            .ffn = int(o.get("intermediate_size")),
            .layers = int(o.get("num_hidden_layers")),
            .heads = int(o.get("num_attention_heads")),
            .kv_heads = int(o.get("num_key_value_heads")),
            .dim = int(o.get("head_dim")),
            .eps = @floatCast(float(o.get("rms_norm_eps"), 0)),
            .vocab = int(o.get("vocab_size")),
            .positions = int(o.get("max_position_embeddings")),
            .rope = if (rp) |r| .{
                .theta = float(r.get("rope_theta"), 0),
                .factor = float(r.get("factor"), 1),
                .original_max = int(r.get("original_max_position_embeddings")),
                .beta_fast = float(r.get("beta_fast"), 32),
                .beta_slow = float(r.get("beta_slow"), 1),
                .mscale = float(r.get("mscale"), 0),
                .mscale_all_dim = float(r.get("mscale_all_dim"), 0),
                .llama4_beta = float(r.get("llama_4_scaling_beta"), 0),
                .truncate = if (r.get("truncate")) |t| t == .bool and t.bool else true,
            } else undefined,
        };
        var c_q = c;
        const has_qcfg = if (o.get("quantization_config")) |q| q != .null else false;
        if (has_qcfg) {
            const q = o.get("quantization_config").?;
            var why: []const u8 = "";
            if (q != .object) try bad.append(aa, "a quantization_config that is not an object") else if (quant.plan(q.object, c.layers, &why)) |p| {
                c_q.quant = p;
            } else try bad.append(aa, why);
        }
        if (c.dim != 128) try bad.append(aa, "a head dim other than 128");
        if (c.layers > quant.max_layers) try bad.append(aa, "more than 128 layers");
        if (has_qcfg and (c.hidden % 16 != 0 or c.ffn % 16 != 0))
            try bad.append(aa, "FP8 or NVFP4 activations over widths that are not multiples of 16");
        if (c.hidden == 0 or c.hidden > 4096 or c.hidden % 8 != 0) try bad.append(aa, "a hidden size outside 8..4096 in steps of 8");
        if (c.heads != 32 or c.kv_heads != 8) try bad.append(aa, "query and key heads other than 32 and 8 (the attention kernels' shape)");
        if (c.hidden != c.heads * c.dim) try bad.append(aa, "a hidden size other than heads times head dim");
        if (c.ffn == 0 or c.layers == 0 or c.vocab == 0 or c.positions == 0) try bad.append(aa, "a missing or out-of-range size");
        if (!(c.eps > 0)) try bad.append(aa, "no rms_norm_eps");
        if (rp != null and (c.rope.theta <= 0 or c.rope.original_max == 0)) try bad.append(aa, "no rope_theta or original_max_position_embeddings");
        if (rp != null and !(c.rope.factor > 0)) try bad.append(aa, "a rope factor that is not positive");
        if (bad.items.len > 0) {
            problem.* = try std.fmt.allocPrint(a, "Nemotron Decision on CUDA cannot read this config: {s}", .{try std.mem.join(aa, "; ", bad.items)});
            return null;
        }
        return c_q;
    }
};

/// decision.json's settings the engine and the server read.
pub const Decision = struct {
    readout: u32,
    state_end: u32,
    max_input_tokens: usize,
    max_questions: usize,
    max_candidates: usize,
    layout_shared: bool, // the default layout is state_sees_no_questions

    pub fn load(a: std.mem.Allocator, io: std.Io, dir: []const u8, problem: *[]const u8) !?Decision {
        const bytes = readFile(a, io, dir, "decision.json") catch |e| {
            if (e == error.OutOfMemory) return e;
            problem.* = "Nemotron Decision needs the checkpoint's decision.json";
            return null;
        };
        defer a.free(bytes);
        return parse(a, bytes, problem);
    }

    pub fn parse(a: std.mem.Allocator, text: []const u8, problem: *[]const u8) !?Decision {
        var arena: std.heap.ArenaAllocator = .init(a);
        defer arena.deinit();
        const doc = try std.json.parseFromSliceLeaky(std.json.Value, arena.allocator(), text, .{});
        if (doc != .object) {
            problem.* = "decision.json is not an object";
            return null;
        }
        const o = doc.object;
        const d: Decision = .{
            .readout = @intCast(int(o.get("readout_token_id"))),
            .state_end = @intCast(int(o.get("state_end_token_id"))),
            .max_input_tokens = int(o.get("max_input_tokens")),
            .max_questions = int(o.get("max_questions")),
            .max_candidates = int(o.get("max_candidates_per_read")),
            .layout_shared = eqlStr(o.get("decision_attention_layout"), "state_sees_no_questions"),
        };
        if (d.readout == 0 or d.state_end == 0 or d.max_input_tokens == 0 or d.max_questions == 0 or d.max_candidates == 0) {
            problem.* = "decision.json lacks a readout or state-end id or a read limit (each a positive integer under 2^32)";
            return null;
        }
        return d;
    }
};

fn readFile(a: std.mem.Allocator, io: std.Io, dir: []const u8, name: []const u8) ![]u8 {
    const path = try std.fs.path.join(a, &.{ dir, name });
    defer a.free(path);
    return std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(if (std.mem.eql(u8, name, "config.json")) 64 << 20 else 1 << 22));
}

fn hasArchitecture(o: std.json.ObjectMap) bool {
    const archs = o.get("architectures") orelse return false;
    if (archs != .array) return false;
    for (archs.array.items) |v| if (eqlStr(v, architecture)) return true;
    return false;
}

fn eqlStr(v: ?std.json.Value, s: []const u8) bool {
    const x = v orelse return false;
    return x == .string and std.mem.eql(u8, x.string, s);
}

fn truthy(v: ?std.json.Value) bool {
    const x = v orelse return false;
    return switch (x) {
        .bool => |b| b,
        .null => false,
        else => true,
    };
}

/// A positive integer under 2^32, else 0 (missing, another JSON type or out of range), which the checks refuse.
fn int(v: ?std.json.Value) usize {
    const x = v orelse return 0;
    return if (x == .integer and x.integer > 0 and x.integer <= std.math.maxInt(u32)) @intCast(x.integer) else 0;
}

fn float(v: ?std.json.Value, default: f64) f64 {
    const x = v orelse return default;
    return switch (x) {
        .float => |f| f,
        .integer => |i| @floatFromInt(i),
        else => default,
    };
}

test "config: the checkpoint's own fields admit; a causal or quantized one is refused with its reasons" {
    const t = std.testing;
    const good =
        \\{"architectures":["NemotronForDecision"],"model_type":"ministral3","hidden_size":4096,"intermediate_size":14336,
        \\"num_hidden_layers":34,"num_attention_heads":32,"num_key_value_heads":8,"head_dim":128,"rms_norm_eps":1e-05,
        \\"vocab_size":131072,"max_position_embeddings":262144,"hidden_act":"silu","is_causal":false,"tie_word_embeddings":false,
        \\"rope_parameters":{"rope_type":"yarn","rope_theta":5000000.0,"factor":16.0,"original_max_position_embeddings":16384,
        \\"beta_fast":32.0,"beta_slow":1.0,"mscale":1.0,"mscale_all_dim":1.0,"llama_4_scaling_beta":0.1}}
    ;
    var problem: []const u8 = "";
    const c = (try Config.parse(t.allocator, good, &problem)).?;
    try t.expectEqual(@as(usize, 6144), c.qkv());
    try t.expectEqual(@as(usize, 16384), c.rope.original_max);
    const good_null =
        \\{"architectures":["NemotronForDecision"],"model_type":"ministral3","hidden_size":4096,"intermediate_size":14336,
        \\"num_hidden_layers":34,"num_attention_heads":32,"num_key_value_heads":8,"head_dim":128,"rms_norm_eps":1e-05,
        \\"vocab_size":131072,"max_position_embeddings":262144,"hidden_act":"silu","is_causal":false,"tie_word_embeddings":false,
        \\"quantization_config":null,"rope_parameters":{"rope_type":"yarn","rope_theta":5000000.0,"factor":16.0,
        \\"original_max_position_embeddings":16384,"beta_fast":32.0,"beta_slow":1.0,"mscale":1.0,"mscale_all_dim":1.0,
        \\"llama_4_scaling_beta":0.1}}
    ;
    const cn = (try Config.parse(t.allocator, good_null, &problem)).?;
    try t.expect(!cn.quant.quantized(cn.layers));
    const bad = "{\"architectures\":[\"NemotronForDecision\"],\"model_type\":\"ministral3\",\"is_causal\":true,\"quantization_config\":{\"quant_method\":\"gptq\"}}";
    try t.expect(try Config.parse(t.allocator, bad, &problem) == null);
    defer t.allocator.free(problem);
    try t.expect(std.mem.indexOf(u8, problem, "causal attention") != null);
    try t.expect(std.mem.indexOf(u8, problem, "ModelOpt") != null);
}

test "config: sizes past u32, other head shapes and a decision.json without its ids are refused, not cast" {
    const t = std.testing;
    const head =
        \\{"architectures":["NemotronForDecision"],"model_type":"ministral3","hidden_size":4096,"intermediate_size":14336,
        \\"num_attention_heads":40,"num_key_value_heads":8,"head_dim":128,"rms_norm_eps":1e-05,"vocab_size":"131072",
        \\"num_hidden_layers":34,"max_position_embeddings":8589934592,"hidden_act":"silu","rope_parameters":{"rope_type":"yarn",
        \\"rope_theta":5000000.0,"original_max_position_embeddings":16384}}
    ;
    var problem: []const u8 = "";
    try t.expect(try Config.parse(t.allocator, head, &problem) == null);
    defer t.allocator.free(problem);
    try t.expect(std.mem.indexOf(u8, problem, "32 and 8") != null);
    try t.expect(std.mem.indexOf(u8, problem, "out-of-range size") != null);
    var why: []const u8 = "";
    const ids = "{\"readout_token_id\":4294967296,\"state_end_token_id\":101,\"max_input_tokens\":32768,\"max_questions\":8,\"max_candidates_per_read\":64}";
    try t.expect(try Decision.parse(t.allocator, ids, &why) == null);
    try t.expect(std.mem.indexOf(u8, why, "readout") != null);
    const ok = "{\"readout_token_id\":100,\"state_end_token_id\":101,\"max_input_tokens\":32768,\"max_questions\":8,\"max_candidates_per_read\":64}";
    try t.expectEqual(@as(u32, 100), (try Decision.parse(t.allocator, ok, &why)).?.readout);
}

test "config: a hidden size the attention output does not fill, or a rope factor of 0, is refused" {
    const t = std.testing;
    const text =
        \\{"architectures":["NemotronForDecision"],"model_type":"ministral3","hidden_size":3072,"intermediate_size":8192,
        \\"num_hidden_layers":26,"num_attention_heads":32,"num_key_value_heads":8,"head_dim":128,"rms_norm_eps":1e-05,
        \\"vocab_size":131072,"max_position_embeddings":262144,"hidden_act":"silu","rope_parameters":{"rope_type":"yarn",
        \\"rope_theta":5000000.0,"factor":0,"original_max_position_embeddings":16384}}
    ;
    var problem: []const u8 = "";
    try t.expect(try Config.parse(t.allocator, text, &problem) == null);
    defer t.allocator.free(problem);
    try t.expect(std.mem.indexOf(u8, problem, "heads times head dim") != null);
    try t.expect(std.mem.indexOf(u8, problem, "rope factor") != null);
}

test "config: past 128 layers is refused for any checkpoint, and a quantized one needs widths in 16s" {
    const t = std.testing;
    const text =
        \\{"architectures":["NemotronForDecision"],"model_type":"ministral3","hidden_size":4096,"intermediate_size":14344,
        \\"num_hidden_layers":129,"num_attention_heads":32,"num_key_value_heads":8,"head_dim":128,"rms_norm_eps":1e-05,
        \\"vocab_size":131072,"max_position_embeddings":262144,"hidden_act":"silu","rope_parameters":{"rope_type":"yarn",
        \\"rope_theta":5000000.0,"factor":16.0,"original_max_position_embeddings":16384},
        \\"quantization_config":{"quant_method":"modelopt"}}
    ;
    var problem: []const u8 = "";
    try t.expect(try Config.parse(t.allocator, text, &problem) == null);
    defer t.allocator.free(problem);
    try t.expect(std.mem.indexOf(u8, problem, "more than 128 layers") != null);
    try t.expect(std.mem.indexOf(u8, problem, "multiples of 16") != null);
}
