//! A Qwen3.5 hybrid's widths (2B, 27B) as the CUDA engine reads them from config.json; what qwen35.cu fixes is checked.
const std = @import("std");
const core = @import("core");
const cuda = @import("cuda");
const layer_pattern = @import("qwen35_layers");
const rules = @import("qwen35_rules");
const cuda_rope = @import("cuda_rope.zig");
const fields = @import("config_fields");

pub const max_layers = 128;
/// qwen35.cu's fixed widths.
pub const dk = 128;
pub const taps = 4;
pub const head_dim = 256;
pub const max_query_heads = 32;
/// The most Sinkhorn iterations the mHC route kernel runs per row.
pub const max_mhc_iterations = 1000;
/// The rotary base the kernels fix (parse checks the config says so).
pub const theta: f32 = 10000000;

/// A layer's projections, each its own MLX width in a mixed checkpoint.
pub const Slot = enum { gate, up, down, qkv, z, a, b, out, q, k, v, o };
/// Each slot's module under its layer (`layers.{i}.` before it), as the config's quantization table names it.
pub const slot_modules = std.enums.EnumArray(Slot, []const u8).init(.{
    .gate = "mlp.gate_proj",
    .up = "mlp.up_proj",
    .down = "mlp.down_proj",
    .qkv = "linear_attn.in_proj_qkv",
    .z = "linear_attn.in_proj_z",
    .a = "linear_attn.in_proj_a",
    .b = "linear_attn.in_proj_b",
    .out = "linear_attn.out_proj",
    .q = "self_attn.q_proj",
    .k = "self_attn.k_proj",
    .v = "self_attn.v_proj",
    .o = "self_attn.o_proj",
});
/// The MLX code width of every quantized module (2 to 8 bits, groups of 64): a uniform checkpoint's are all one.
pub const Widths = struct {
    embed: u8 = 4,
    head: u8 = 4,
    proj: [max_layers][std.enums.values(Slot).len]u8 = @splat(@splat(4)),

    pub fn of(w: *const Widths, layer: usize, slot: Slot) u8 {
        return w.proj[layer][@backingInt(slot)];
    }
    /// Whether any module is not 4 bits: the loader then packs that module from its own width.
    pub fn mixed(w: *const Widths, layers: usize) bool {
        if (w.embed != 4 or w.head != 4) return true;
        for (w.proj[0..layers]) |row| for (row) |b| if (b != 4) return true;
        return false;
    }
};
/// How a projection is stored: MLX affine codes, or a ModelOpt checkpoint's NVFP4, FP8 or bf16 weights.
pub const Kind = enum(u8) { affine, nvfp4, fp8, bf16, nvfp4_w16, fp8c }; // nvfp4_w16: W4A16_NVFP4; fp8c: FP8, a scale a row
/// A ModelOpt checkpoint's kind for every module (cuda_modelopt.zig); an MLX checkpoint's are all affine.
pub const Kinds = struct {
    modelopt: bool = false,
    ct: bool = false, // compressed-tensors: the kinds come from the tensors the index names (cuda_modelopt.ctKinds)
    head: Kind = .affine,
    experts: Kind = .affine, // a MoE's routed and shared experts (one recipe)
    proj: [max_layers][std.enums.values(Slot).len]Kind = @splat(@splat(.affine)),
    pub fn of(k: *const Kinds, layer: usize, slot: Slot) Kind {
        return k.proj[layer][@backingInt(slot)];
    }
};

pub const Geometry = struct {
    pocket: usize = 0,
    hidden: usize,
    intermediate: usize,
    layers: usize,
    vocab: usize,
    k_heads: usize, // linear-attention key heads
    v_heads: usize, // linear-attention value heads
    q_heads: usize, // attention query heads
    kv_heads: usize, // attention key/value heads
    eps: f32,
    tied: bool,
    context: usize, // the window ceiling: max_position_embeddings, or the YaRN window --rope-yarn makes
    rope: cuda_rope.Rope = .plain,
    linear: [max_layers]bool,
    loop: ?@import("loop_config.zig").Config = null,
    loop_deltas: usize = 0,
    loop_attentions: usize = 0,
    bits: Widths = .{},
    kinds: Kinds = .{},
    /// Routed experts (qwen3_5_moe): their count and the picks a row makes; 0: a dense MLP of `intermediate`.
    experts: usize = 0,
    top_k: usize = 0,
    /// The routed experts' code width: 4, or 3 where every layer's switch_mlp overrides say so.
    expert_bits: u8 = 4,
    /// An EXL3 checkpoint (quant_method "exl3", HF tensor names): trellis projections, bf16 or f16 the rest.
    exl3: bool = false,
    /// A TFQ3 checkpoint (pw_v3_tables.bin + .tffpw shards): 3/4/5-bit 2D-FWHT projections, bf16 or MLX residuals.
    tfq3: bool = false,
    /// A plain BF16 checkpoint (no quantization at all, HF tensor names): every projection bf16, decisions only.
    bf16: bool = false,
    /// A pipeline stage's layers: `layers` of them from global layer `first`, of a model of `whole` (0: this one).
    first: usize = 0,
    whole: usize = 0,
    /// Whether the stage holds the embedding, and the final norm and the head (a whole model holds both).
    embeds: bool = true,
    heads: bool = true,
    pub fn read(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !Geometry {
        const path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
        defer gpa.free(path);
        const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(1 << 22));
        defer gpa.free(bytes);
        var why: fields.Problem = .{};
        var g = parseWhy(gpa, bytes, &why) catch |e| {
            if (why.len != 0) std.log.err("{s}: {s}", .{ path, why.text() });
            return e;
        };
        if (g.kinds.ct) g.kinds = try @import("cuda_modelopt.zig").ctKinds(gpa, io, dir, g);
        if (!g.moe() and !g.exl3 and (!g.kinds.modelopt or g.bf16) and cuda.tfq3_format.hasDense(gpa, io, dir)) {
            g.tfq3 = true;
            g.bf16 = false;
            g.kinds = .{};
        }
        return g;
    }

    /// The dense 27B geometry and weight recipes qualified for the Thor product.
    pub fn sm110Product(g: Geometry) bool {
        if (g.hidden != 5120 or g.layers != 64 or g.intermediate != 17408 or g.vocab != 248320 or
            g.q_heads != 24 or g.kv_heads != 4 or g.k_heads != 16 or g.v_heads != 48 or
            g.eps != 1e-6 or g.tied or g.moe() or g.pocket != 0 or g.rope != .plain)
            return false;
        for (g.linear[0..g.layers], 0..) |linear, i|
            if (linear != !layer_pattern.every(layer_pattern.default_interval, i)) return false;
        if (g.exl3 or g.tfq3 or g.bf16 or g.kinds.ct) return false;
        if (!g.kinds.modelopt) return !g.bits.mixed(g.layers);
        if (g.kinds.head != .nvfp4) return false;
        for (0..g.layers) |i| {
            for ([_]Slot{ .gate, .up, .down }) |slot| if (g.kinds.of(i, slot) != .nvfp4) return false;
            if (g.linear[i]) {
                for ([_]Slot{ .qkv, .z, .out }) |slot| if (g.kinds.of(i, slot) != .fp8) return false;
                for ([_]Slot{ .a, .b }) |slot| if (g.kinds.of(i, slot) != .bf16) return false;
            } else {
                for ([_]Slot{ .q, .k, .v, .o }) |slot| if (g.kinds.of(i, slot) != .fp8) return false;
            }
        }
        return true;
    }

    /// Whether the MLPs are routed experts, whose width is `intermediate` (the shared expert's too).
    pub fn moe(g: Geometry) bool {
        return g.experts != 0;
    }
    /// A row's expert slots: its picks, then the shared expert.
    pub fn slots(g: Geometry) usize {
        return g.top_k + 1;
    }
    /// The output and input widths of a layer projection, shared by loading and memory planning.
    pub fn projectionShape(g: Geometry, slot: Slot) [2]usize {
        return switch (slot) {
            .gate, .up => .{ g.intermediate, g.hidden },
            .down => .{ g.hidden, g.intermediate },
            .qkv => .{ g.convWidth(), g.hidden },
            .z => .{ g.valueWidth(), g.hidden },
            .a, .b => .{ g.v_heads, g.hidden },
            .out => .{ g.hidden, g.valueWidth() },
            .q => .{ 2 * g.attnWidth(), g.hidden },
            .k, .v => .{ g.kv_heads * head_dim, g.hidden },
            .o => .{ g.hidden, g.attnWidth() },
        };
    }
    /// Value-head width of the gated delta rule's rows (and of z and the out projection's input).
    pub fn valueWidth(g: Geometry) usize {
        return g.v_heads * dk;
    }
    /// Channels the causal convolution sees: q, k and v.
    pub fn convWidth(g: Geometry) usize {
        return (2 * g.k_heads + g.v_heads) * dk;
    }
    /// Attention output width (q_heads of head_dim), the o projection's input.
    pub fn attnWidth(g: Geometry) usize {
        return g.q_heads * head_dim;
    }
    /// Delta executions in the schedule.
    pub fn deltas(g: Geometry) usize {
        return if (g.loop != null) g.loop_deltas else g.physicalDeltas();
    }
    pub fn physicalDeltas(g: Geometry) usize {
        var n: usize = 0;
        for (g.linear[g.first..][0..g.layers]) |is_delta| n += @intFromBool(is_delta);
        return n;
    }
    pub fn physicalAttentions(g: Geometry) usize {
        return g.layers - g.physicalDeltas();
    }
    pub fn schedule(g: Geometry) @import("loop_schedule.zig").Schedule {
        return @import("loop_schedule.zig").build(g.linear[g.first..][0..g.layers], g.loop) catch unreachable;
    }
    pub fn withLoops(g: Geometry, loops: usize) !Geometry {
        var out = g;
        out.loop = try (g.loop orelse return error.BadLoops).withLoops(loops);
        const s = try @import("loop_schedule.zig").build(out.linear[0..out.layers], out.loop);
        out.loop_deltas = s.deltas;
        out.loop_attentions = s.attentions;
        return out;
    }
    /// The whole model's geometry, of which this may be a stage.
    pub fn model(g: Geometry) Geometry {
        var m = g;
        m.layers = if (g.whole == 0) g.layers else g.whole;
        m.first = 0;
        m.whole = 0;
        m.embeds = true;
        m.heads = true;
        return m;
    }
    /// Layers [first, end) of this whole model as a stage; it holds the embedding when it starts at layer 0.
    pub fn stage(g: Geometry, first: usize, end: usize, heads: bool) error{BadStageRange}!Geometry {
        if (g.loop != null or g.whole != 0 or first >= end or end > g.layers) return error.BadStageRange;
        var s = g;
        s.first = first;
        s.layers = end - first;
        s.whole = g.layers;
        s.embeds = first == 0;
        s.heads = heads;
        return s;
    }
    pub fn attentions(g: Geometry) usize {
        return if (g.loop != null) g.loop_attentions else g.physicalAttentions();
    }
    /// Bytes of one linear layer's recurrence (fp32) and convolution tail (bf16).
    pub fn recBytes(g: Geometry) usize {
        return g.v_heads * dk * dk * 4;
    }
    pub fn convBytes(g: Geometry) usize {
        return (taps - 1) * g.convWidth() * 2;
    }
    /// A stream's recurrences and tails.
    pub fn stateBytes(g: Geometry) usize {
        return g.deltas() * (g.recBytes() + g.convBytes());
    }
    /// A row's record of a linear layer (qwen35.cuh log_bytes): decay and write a value head, key a key head, the tail.
    pub fn logRowBytes(g: Geometry) usize {
        return g.v_heads * 4 + g.v_heads * dk * 4 + g.k_heads * dk * 2 + g.convBytes();
    }
    /// A stream's log of a window's `rows` rows.
    pub fn logBytes(g: Geometry, rows: usize) usize {
        return rows * g.deltas() * g.logRowBytes();
    }
    /// A stream's keys and values at a `cap`-token window: bf16 rows, or with `kv8` e4m3 rows and an fp32 scale each.
    pub fn kvBytes(g: Geometry, cap: usize, kv8: bool) usize {
        const row: usize = if (kv8) head_dim + 4 else head_dim * 2;
        return g.attentions() * 2 * g.kv_heads * cap * row;
    }
};
/// The dense Qwen3.8-27B's shape (hidden 5120, 64 layers, no experts), whatever its checkpoint format.
pub fn dense27(g: anytype) bool {
    return g.hidden == 5120 and g.layers == 64 and g.experts == 0;
}
/// The supported geometry: the prompt tiles take an even group and a chunk's rows; the partials the verify rows.
pub fn supported(g: Geometry, rows: usize, prompt: bool, partial_rows: usize) bool {
    const group = g.q_heads / g.kv_heads;
    if (prompt and group % 2 == 0) return true; // the prompt tiles: an even group, the chunk's rows
    if (group < 2 or group > 16) return false; // the decode partials' groups
    return rows <= partial_rows; // and the rows they hold
}
/// Per-module overrides: routers at 8 bits, switch_mlp at 3 or 4 (one width throughout), others 4; groups of 64.
fn expertBits(q: std.json.ObjectMap, layers: usize, p: *fields.Problem) !struct { bits: u8, count: usize } {
    var bits: ?usize = null;
    var count: usize = 0;
    var seen: [3 * max_layers]bool = @splat(false);
    var it = q.iterator();
    while (it.next()) |kv| {
        if (kv.value_ptr.* != .object) continue; // bits, group_size, mode
        const name = kv.key_ptr.*;
        const o = kv.value_ptr.object;
        if (o.get("mode")) |mode| {
            if (mode != .string or !std.mem.eql(u8, mode.string, "affine")) return error.UnsupportedQwenQuantization;
        }
        const r: fields.Reader = .{ .object = o, .source = name, .problem = p };
        const b = try integer(r, "bits");
        if (try integer(r, "group_size") != 64) return error.UnsupportedQwenQuantization;
        if (std.mem.endsWith(u8, name, ".mlp.gate") or std.mem.endsWith(u8, name, ".mlp.shared_expert_gate")) {
            if (b != 8) return error.UnsupportedQwenQuantization;
        } else if (std.mem.indexOf(u8, name, ".mlp.switch_mlp.") != null) {
            if ((b != 3 and b != 4) or (bits orelse b) != b) return error.UnsupportedQwenQuantization;
            const slot = expected: {
                var buf: [128]u8 = undefined;
                for (0..layers) |i| for ([_][]const u8{ "gate", "up", "down" }, 0..) |projection, pi| {
                    const key = std.fmt.bufPrint(&buf, "language_model.model.layers.{d}.mlp.switch_mlp.{s}_proj", .{ i, projection }) catch unreachable;
                    if (std.mem.eql(u8, key, name)) break :expected 3 * i + pi;
                };
                return error.UnsupportedQwenQuantization;
            };
            if (seen[slot]) return error.UnsupportedQwenQuantization;
            seen[slot] = true;
            bits = b;
            count += 1;
        } else if (b != 4) return error.UnsupportedQwenQuantization;
    }
    return .{ .bits = @intCast(bits orelse 4), .count = count };
}

/// Whether config.json's quantization_config says quant_method "exl3" (Mia-AiLab's HF-layout checkpoints).
fn isExl3(root: std.json.ObjectMap) bool {
    return quantMethod(root, "exl3");
}

/// Whether quantization_config names `method` as its quant_method.
fn quantMethod(root: std.json.ObjectMap, method: []const u8) bool {
    const q = root.get("quantization_config") orelse return false;
    if (q != .object) return false;
    const m = q.object.get("quant_method") orelse return false;
    return m == .string and std.mem.eql(u8, m.string, method);
}

fn object(v: std.json.Value) !std.json.ObjectMap {
    return if (v == .object) v.object else error.BadQwenConfig;
}

/// A required positive integer; the field layer names the field, the refusal stays BadQwenConfig.
fn integer(r: fields.Reader, key: []const u8) !usize {
    return r.requiredInt(usize, key, .{ .min = 1 }) catch error.BadQwenConfig;
}

/// A required number, an integer or a float.
fn number(r: fields.Reader, key: []const u8) !f64 {
    return r.requiredFloat(key) catch error.BadQwenConfig;
}

fn is(o: std.json.ObjectMap, key: []const u8, comptime T: type, want: T) !void {
    const v = o.get(key) orelse return error.UnsupportedQwenConfig;
    const ok = switch (T) {
        bool => v == .bool and v.bool == want,
        []const u8 => v == .string and std.mem.eql(u8, v.string, want),
        usize => v == .integer and v.integer == want,
        else => @compileError("type"),
    };
    if (!ok) return error.UnsupportedQwenConfig;
}

pub fn parse(gpa: std.mem.Allocator, bytes: []const u8) !Geometry {
    var why: fields.Problem = .{};
    return parseWhy(gpa, bytes, &why);
}

/// `parse`, with `p` naming the field behind a BadQwenConfig the field layer refused.
pub fn parseWhy(gpa: std.mem.Allocator, bytes: []const u8, p: *fields.Problem) !Geometry {
    const doc = try std.json.parseFromSlice(std.json.Value, gpa, bytes, .{});
    defer doc.deinit();
    const root = try object(doc.value);
    const type_value = root.get("model_type") orelse return error.UnsupportedQwenConfig;
    const loop_model = type_value == .string and std.mem.eql(u8, type_value.string, "sensenova_loop");
    const moe = blk: {
        const v = root.get("model_type") orelse return error.UnsupportedQwenConfig;
        if (v != .string) return error.UnsupportedQwenConfig;
        if (std.mem.eql(u8, v.string, "qwen3_5") or loop_model) break :blk false;
        if (std.mem.eql(u8, v.string, "qwen3_5_moe")) break :blk true;
        return error.UnsupportedQwenConfig;
    };
    const t = try object(root.get("text_config") orelse return error.BadQwenConfig);
    try is(t, "model_type", []const u8, if (moe) "qwen3_5_moe_text" else "qwen3_5_text");
    try rules.check(t, .cuda);
    try is(t, "head_dim", usize, head_dim);
    try is(t, "linear_key_head_dim", usize, dk);
    try is(t, "linear_value_head_dim", usize, dk);
    try is(t, "linear_conv_kernel_dim", usize, taps);
    const text: fields.Reader = .{ .object = t, .source = "config.json text_config", .problem = p };
    const rope: fields.Reader = .{ .object = try object(t.get("rope_parameters") orelse return error.UnsupportedQwenRotary), .source = "config.json text_config.rope_parameters", .problem = p };
    if (try number(rope, "rope_theta") != cuda_rope.theta or try number(rope, "partial_rotary_factor") != 0.25) return error.UnsupportedQwenRotary;
    // plain rope, or YaRN from the config (rope_parameters or the older rope_scaling); --rope-yarn applies later
    const resolved = cuda_rope.resolve(t, null) catch |e| return if (e == error.BadQwenConfig) error.BadQwenConfig else error.UnsupportedQwenRotary;
    // An MLX table keeps precedence; otherwise the format selects its own loader and BF16 embedding owner.
    const qv = root.get("quantization");
    const exl3 = qv == null and isExl3(root);
    const modelopt = !exl3 and qv == null and root.get("quantization_config") != null;
    // neither table nor config: the publisher's BF16 weights (a decision backbone, dense only)
    const bf16 = !modelopt and !exl3 and qv == null;
    if (bf16 and moe or loop_model and !bf16) return error.UnsupportedQwenQuantization;
    var g: Geometry = .{
        .hidden = try integer(text, "hidden_size"),
        .intermediate = try integer(text, if (moe) "moe_intermediate_size" else "intermediate_size"),
        .layers = try integer(text, "num_hidden_layers"),
        .vocab = try integer(text, "vocab_size"),
        .k_heads = try integer(text, "linear_num_key_heads"),
        .v_heads = try integer(text, "linear_num_value_heads"),
        .q_heads = try integer(text, "num_attention_heads"),
        .kv_heads = try integer(text, "num_key_value_heads"),
        .eps = @floatCast(try number(text, "rms_norm_eps")),
        .tied = try rules.tied(root, t, .cuda),
        .context = resolved.ceiling,
        .rope = resolved.rope,
        .linear = @splat(false),
        .exl3 = exl3,
        .bf16 = bf16,
    };
    if (t.get("tensorfold_learned_neurons")) |pocket| {
        if (loop_model and (pocket != .integer or pocket.integer != 0)) return error.SenseNovaPocket;
        if (pocket != .integer or pocket.integer < 0 or pocket.integer > 128 or @mod(pocket.integer, 64) != 0)
            return error.UnsupportedQwenGeometry;
        g.pocket = @intCast(pocket.integer);
        if (g.pocket >= g.intermediate) return error.UnsupportedQwenGeometry;
        g.intermediate -= g.pocket;
    }
    if (g.layers > max_layers or g.hidden % 256 != 0 or g.hidden > 8192 or g.intermediate % 64 != 0) return error.UnsupportedQwenGeometry;
    if (moe) {
        if (modelopt and !quantMethod(root, "modelopt")) return error.UnsupportedQwenQuantization; // ModelOpt's own only
        g.experts = try integer(text, "num_experts");
        g.top_k = try integer(text, "num_experts_per_tok");
        // the shared expert runs in the routed experts' table, so it needs their width
        if (try integer(text, "shared_expert_intermediate_size") != g.intermediate) return error.UnsupportedQwenGeometry;
        if (g.experts > 256 or g.top_k > 31 or g.top_k >= g.experts) return error.UnsupportedQwenGeometry;
        if (!exl3 and !modelopt) { // an MLX table's widths; ModelOpt's experts come from their recipes
            const w = try expertBits(try object(qv.?), g.layers, p);
            if (w.count != 0 and w.count != 3 * g.layers) return error.UnsupportedQwenQuantization;
            g.expert_bits = w.bits;
        }
    }
    if (g.v_heads % g.k_heads != 0 or g.q_heads % g.kv_heads != 0 or g.q_heads > max_query_heads) return error.UnsupportedQwenGeometry;
    var full: [max_layers]bool = undefined;
    try layer_pattern.read(full[0..g.layers], t);
    for (g.linear[0..g.layers], full[0..g.layers]) |*l, f| l.* = !f;
    if (loop_model) {
        if (t.get("num_experts")) |v| if (v != .integer or v.integer != 0) return error.SenseNovaMoe;
        if (t.get("mtp_num_hidden_layers")) |v| if (v != .integer or v.integer != 0) return error.SenseNovaMtp;
        if (g.pocket != 0) return error.UnsupportedLearningFormat;
        g.loop = try @import("loop_config.zig").parse(root, g.layers);
        if (g.loop.?.mhc) |m| if (m.streams != 2 or m.fixed_identity or m.iterations > max_mhc_iterations or !std.math.isFinite(@as(f32, @floatCast(m.pre_scale))) or @as(f32, @floatCast(m.pre_scale)) == 0) return error.UnsupportedSenseNovaMhc;
        if (g.tied) return error.UnsupportedQwenConfig;
        const plan = try @import("loop_schedule.zig").build(g.linear[0..g.layers], g.loop);
        if (plan.attentions == 0) return error.UnsupportedQwenGeometry;
        g.loop_deltas = plan.deltas;
        g.loop_attentions = plan.attentions;
    }
    if (modelopt or bf16) {
        if (g.pocket > 0) return error.UnsupportedLearningFormat;
        const mo = @import("cuda_modelopt.zig");
        g.kinds = if (bf16) try mo.plain(g) else try mo.kinds(gpa, bytes, g);
        g.bits.embed = 16; // bf16 rows: no MLX width, so learning (4-bit only) refuses it
        g.bits.head = 16;
        return g;
    }
    if (exl3) {
        if (g.pocket != 0) return error.UnsupportedQwenQuantization; // dense (Qwen3.8-27B) and MoE checkpoints alike
        return g;
    }
    g.bits = try widths(gpa, root, try object(qv.?), g);
    if (g.pocket > 0) {
        if (g.moe()) return error.UnsupportedLearningFormat;
        for (0..g.layers) |i| for ([_]Slot{ .gate, .up, .down }) |slot| {
            if (g.bits.of(i, slot) != 4) return error.UnsupportedLearningFormat;
        };
    }
    return g;
}

/// Every module's width from the quantization table, global then per module: MLX affine, groups of 64.
fn widths(gpa: std.mem.Allocator, root: std.json.ObjectMap, q: std.json.ObjectMap, g: Geometry) !Widths {
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const mlx = core.quant.mlx;
    const table = (mlx.detect(arena.allocator(), .{ .root = root, .quantization = q }) catch return error.UnsupportedQwenQuantization) orelse
        return error.UnsupportedQwenQuantization;
    const Look = struct {
        fn bits(t: mlx.Config, key: []const u8) !u8 {
            const w = t.width(key) catch return error.UnsupportedQwenQuantization;
            if (w.group != 64) return error.UnsupportedQwenQuantization;
            return w.bits;
        }
    };
    var out: Widths = .{ .embed = try Look.bits(table, "embed_tokens"), .head = undefined };
    out.head = if (g.tied) out.embed else try Look.bits(table, "lm_head");
    var buf: [96]u8 = undefined;
    for (0..g.layers) |i| for (std.enums.values(Slot)) |slot| {
        const used = switch (slot) {
            .gate, .up, .down => true,
            .qkv, .z, .a, .b, .out => g.linear[i],
            .q, .k, .v, .o => !g.linear[i],
        };
        if (used) out.proj[i][@backingInt(slot)] = try Look.bits(table, try std.fmt.bufPrint(&buf, "layers.{d}.{s}", .{ i, slot_modules.get(slot) }));
    };
    return out;
}

test "the 35B-A3B's routed experts: 256 of width 512, 8 a row, the shared one the same width" {
    const text =
        \\{"model_type":"qwen3_5_moe","quantization":{"group_size":64,"bits":4,"mode":"affine"},"tie_word_embeddings":false,
        \\ "text_config":{"model_type":"qwen3_5_moe_text","attention_bias":false,"attn_output_gate":true,"hidden_act":"silu",
        \\ "head_dim":256,"linear_key_head_dim":128,"linear_value_head_dim":128,"linear_conv_kernel_dim":4,
        \\ "hidden_size":2048,"moe_intermediate_size":512,"shared_expert_intermediate_size":512,"num_experts":256,
        \\ "num_experts_per_tok":8,"num_hidden_layers":4,"vocab_size":248320,"linear_num_key_heads":16,
        \\ "linear_num_value_heads":32,"num_attention_heads":16,"num_key_value_heads":2,"rms_norm_eps":1e-06,
        \\ "max_position_embeddings":262144,
        \\ "layer_types":["linear_attention","linear_attention","linear_attention","full_attention"],
        \\ "rope_parameters":{"rope_type":"default","rope_theta":10000000,"partial_rotary_factor":0.25}}}
    ;
    const g = try parse(std.testing.allocator, text);
    try std.testing.expect(g.moe());
    try std.testing.expectEqual(@as(usize, 256), g.experts);
    try std.testing.expectEqual(@as(usize, 9), g.slots());
    try std.testing.expectEqual(@as(usize, 512), g.intermediate);
    try std.testing.expectEqual(@as(usize, 8192), g.convWidth());
    // a scaled rope, by type or as a rope_scaling block, is refused rather than read as plain rope
    for ([_][2][]const u8{ .{ "\"rope_type\":\"default\"", "\"rope_type\":\"yarn\"" }, .{ "\"max_position_embeddings\"", "\"rope_scaling\":{\"type\":\"yarn\",\"factor\":4.0},\"max_position_embeddings\"" } }) |r| {
        const scaled = try std.mem.replaceOwned(u8, std.testing.allocator, text, r[0], r[1]);
        defer std.testing.allocator.free(scaled);
        if (parse(std.testing.allocator, scaled)) |_| return error.TestUnexpectedResult else |_| {}
    }
    const block = try std.mem.replaceOwned(u8, std.testing.allocator, text, "\"max_position_embeddings\"", "\"rope_scaling\":{\"type\":\"yarn\"},\"max_position_embeddings\"");
    defer std.testing.allocator.free(block);
    try std.testing.expectError(error.UnsupportedQwenRotary, parse(std.testing.allocator, block));
    // SGLang's staged 1M config: YaRN with factor 4 over 262,144, a 1,048,576-token ceiling
    const one = try std.mem.replaceOwned(u8, std.testing.allocator, text, "\"max_position_embeddings\":262144", "\"max_position_embeddings\":1048576");
    defer std.testing.allocator.free(one);
    const staged = try std.mem.replaceOwned(u8, std.testing.allocator, one, "\"rope_type\":\"default\"", "\"rope_type\":\"yarn\",\"factor\":4.0,\"original_max_position_embeddings\":262144");
    defer std.testing.allocator.free(staged);
    const y = try parse(std.testing.allocator, staged);
    try std.testing.expectEqual(@as(usize, 1048576), y.context);
    try std.testing.expectEqual(@as(usize, 262144), y.rope.yarn.trained);
    try std.testing.expect(g.rope == .plain and g.context == 262144);
    const odd = try std.mem.replaceOwned(u8, std.testing.allocator, text, "\"shared_expert_intermediate_size\":512", "\"shared_expert_intermediate_size\":1024");
    defer std.testing.allocator.free(odd);
    try std.testing.expectError(error.UnsupportedQwenGeometry, parse(std.testing.allocator, odd));
    try std.testing.expectEqual(@as(u8, 4), g.expert_bits);
    // every layer's switch_mlp at 3 bits, the routers at 8: 3-bit experts
    var q: std.ArrayList(u8) = .empty;
    defer q.deinit(std.testing.allocator);
    try q.appendSlice(std.testing.allocator, "\"quantization\":{\"group_size\":64,\"bits\":4,\"mode\":\"affine\"");
    for (0..4) |i| {
        try q.print(std.testing.allocator, ",\"language_model.model.layers.{d}.mlp.gate\":{{\"group_size\":64,\"bits\":8}}", .{i});
        for ([_][]const u8{ "gate", "up", "down" }) |n|
            try q.print(std.testing.allocator, ",\"language_model.model.layers.{d}.mlp.switch_mlp.{s}_proj\":{{\"group_size\":64,\"bits\":3}}", .{ i, n });
    }
    try q.append(std.testing.allocator, '}');
    const plain = "\"quantization\":{\"group_size\":64,\"bits\":4,\"mode\":\"affine\"}";
    const three = try std.mem.replaceOwned(u8, std.testing.allocator, text, plain, q.items);
    defer std.testing.allocator.free(three);
    try std.testing.expectEqual(@as(u8, 3), (try parse(std.testing.allocator, three)).expert_bits);
    // one layer's experts left at the default: refused, as is a width the kernels lack
    const short = try std.mem.replaceOwned(u8, std.testing.allocator, three, ",\"language_model.model.layers.3.mlp.switch_mlp.down_proj\":{\"group_size\":64,\"bits\":3}", "");
    defer std.testing.allocator.free(short);
    try std.testing.expectError(error.UnsupportedQwenQuantization, parse(std.testing.allocator, short));
    const two = try std.mem.replaceOwned(u8, std.testing.allocator, three, "\"bits\":3}", "\"bits\":2}");
    defer std.testing.allocator.free(two);
    try std.testing.expectError(error.UnsupportedQwenQuantization, parse(std.testing.allocator, two));
}

test "the 27B's widths: 48 value heads over 16 key heads, 24 query heads over 4" {
    const text =
        \\{"model_type":"qwen3_5","quantization":{"group_size":64,"bits":4,"mode":"affine"},"tie_word_embeddings":false,
        \\ "text_config":{"model_type":"qwen3_5_text","attention_bias":false,"attn_output_gate":true,"hidden_act":"silu",
        \\ "head_dim":256,"linear_key_head_dim":128,"linear_value_head_dim":128,"linear_conv_kernel_dim":4,
        \\ "hidden_size":5120,"intermediate_size":17408,"num_hidden_layers":4,"vocab_size":248320,"linear_num_key_heads":16,
        \\ "linear_num_value_heads":48,"num_attention_heads":24,"num_key_value_heads":4,"rms_norm_eps":1e-06,
        \\ "max_position_embeddings":262144,"tie_word_embeddings":false,
        \\ "layer_types":["linear_attention","linear_attention","linear_attention","full_attention"],
        \\ "rope_parameters":{"rope_type":"default","rope_theta":10000000,"partial_rotary_factor":0.25}}}
    ;
    const g = try parse(std.testing.allocator, text);
    try std.testing.expectEqual(@as(usize, 3), g.deltas());
    try std.testing.expectEqual(@as(usize, 10240), g.convWidth());
    try std.testing.expectEqual(@as(usize, 6144), g.attnWidth());
    try std.testing.expectEqual(@as(usize, 48 * 128 * 128 * 4), g.recBytes());
    try std.testing.expect(!g.tied);
    try std.testing.expect(!g.bits.mixed(g.layers)); // uniform 4-bit: every module the global width
    const wide = try std.mem.replaceOwned(u8, std.testing.allocator, text, "\"head_dim\":256", "\"head_dim\":128");
    defer std.testing.allocator.free(wide);
    try std.testing.expectError(error.UnsupportedQwenConfig, parse(std.testing.allocator, wide));
}

test "a mixed checkpoint's widths by module, under any spelling; other groups and modes refused" {
    const text =
        \\{"model_type":"qwen3_5","quantization":{"group_size":64,"bits":2,"mode":"affine",
        \\   "language_model.model.embed_tokens":{"group_size":64,"bits":8},
        \\   "language_model.model.layers.0.linear_attn.in_proj_a":{"group_size":64,"bits":5},
        \\   "model.layers.1.self_attn.v_proj":{"group_size":64,"bits":6},
        \\   "language_model.model.layers.1.mlp.down_proj":{"group_size":64,"bits":3}},
        \\ "text_config":{"model_type":"qwen3_5_text","attention_bias":false,"attn_output_gate":true,"hidden_act":"silu",
        \\ "head_dim":256,"linear_key_head_dim":128,"linear_value_head_dim":128,"linear_conv_kernel_dim":4,
        \\ "hidden_size":2048,"intermediate_size":6144,"num_hidden_layers":2,"vocab_size":248320,"linear_num_key_heads":16,
        \\ "linear_num_value_heads":16,"num_attention_heads":8,"num_key_value_heads":2,"rms_norm_eps":1e-06,
        \\ "max_position_embeddings":262144,"tie_word_embeddings":true,
        \\ "layer_types":["linear_attention","full_attention"],
        \\ "rope_parameters":{"rope_type":"default","rope_theta":10000000,"partial_rotary_factor":0.25}}}
    ;
    const g = try parse(std.testing.allocator, text);
    try std.testing.expectEqual(@as(u8, 8), g.bits.embed);
    try std.testing.expectEqual(@as(u8, 8), g.bits.head); // tied: the embedding's width
    try std.testing.expectEqual(@as(u8, 5), g.bits.of(0, .a));
    try std.testing.expectEqual(@as(u8, 2), g.bits.of(0, .qkv));
    try std.testing.expectEqual(@as(u8, 6), g.bits.of(1, .v));
    try std.testing.expectEqual(@as(u8, 3), g.bits.of(1, .down));
    try std.testing.expectEqual(@as(u8, 2), g.bits.of(1, .gate));
    try std.testing.expect(g.bits.mixed(g.layers));
    const g32 = try std.mem.replaceOwned(u8, std.testing.allocator, text, "\"group_size\":64,\"bits\":3", "\"group_size\":32,\"bits\":3");
    defer std.testing.allocator.free(g32);
    try std.testing.expectError(error.UnsupportedQwenQuantization, parse(std.testing.allocator, g32));
    const gptq = try std.mem.replaceOwned(u8, std.testing.allocator, text, "\"mode\":\"affine\"", "\"mode\":\"gptq\"");
    defer std.testing.allocator.free(gptq);
    try std.testing.expectError(error.UnsupportedQwenQuantization, parse(std.testing.allocator, gptq));
}
test "fp8 caches take e4m3 rows and a scale each: 520 bytes a position and head against bf16's 1024" {
    var g: Geometry = .{ .hidden = 2048, .intermediate = 6144, .layers = 4, .vocab = 248320, .k_heads = 16, .v_heads = 16, .q_heads = 8, .kv_heads = 2, .eps = 1e-6, .tied = true, .context = 4096, .linear = @splat(true) };
    g.linear[3] = false;
    try std.testing.expectEqual(@as(usize, 2 * 2 * 1000 * 512), g.kvBytes(1000, false));
    try std.testing.expectEqual(@as(usize, 2 * 2 * 1000 * 260), g.kvBytes(1000, true));
}
test {
    _ = @import("cuda_quant_admission_test.zig");
    _ = @import("cuda_modelopt_moe_test.zig");
    _ = @import("cuda_modelopt_experts.zig");
    _ = @import("cuda_modelopt.zig");
    _ = @import("cuda_exl3_admission_test.zig");
    _ = @import("cuda_bf16_admission_test.zig");
    _ = @import("cuda_rope.zig");
    _ = @import("loop_geometry_test.zig");
}
