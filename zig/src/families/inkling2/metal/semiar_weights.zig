//! Semi-AR drafter weights: the BF16 bundle its 84 tensors are read from, verbatim at the shard's payload offsets.
const std = @import("std");
const st = @import("core").safetensors;
const c = @import("../semiar_config.zig");
const manifest = @import("../semiar_manifest.zig");

pub const Error = error{
    SemiARWeightsTensor,
    SemiARWeightsOversize,
};

/// One BF16 tensor of the bundle: its offset and byte length in the shard's payload.
pub const Tensor = struct { offset: u32, bytes: u32 };

/// The nine tensors beside the layers, in the manifest's order.
pub const Globals = struct {
    fc: Tensor,
    hidden_norm: Tensor,
    norm: Tensor,
    tok_proj: Tensor,
    tok_gate: Tensor,
    mask_gate: Tensor,
    selector_hproj: Tensor,
    selector_pred: Tensor,
    selector_succ: Tensor,
};

/// The fifteen tensors of one layer, in the manifest's order.
pub const Layer = struct {
    input_norm: Tensor,
    post_norm: Tensor,
    attn_conv_base: Tensor,
    attn_conv_proj: Tensor,
    mlp_conv_base: Tensor,
    mlp_conv_proj: Tensor,
    q_proj: Tensor,
    k_proj: Tensor,
    v_proj: Tensor,
    o_proj: Tensor,
    q_norm: Tensor,
    k_norm: Tensor,
    gate_proj: Tensor,
    up_proj: Tensor,
    down_proj: Tensor,
};

const Shape = @TypeOf(manifest.globals[0]);

/// A drafter's BF16 weights in one buffer of its own, at the shard's verbatim offsets.
pub const Bundle = struct {
    /// The buffer's bytes: the shard's whole BF16 payload.
    bytes: usize,
    globals: Globals,
    layers: [c.layers_n]Layer,

    /// Places every tensor of a header the manifest accepted, in the manifest's order whatever order the shard lists.
    pub fn plan(names: *const st.Header) Error!Bundle {
        const g = manifest.globals;
        var b: Bundle = .{
            .bytes = manifest.payloadBytes(),
            .globals = .{
                .fc = try placeGlobal(names, named(g, "fc.weight")),
                .hidden_norm = try placeGlobal(names, named(g, "hidden_norm.weight")),
                .norm = try placeGlobal(names, named(g, "norm.weight")),
                .tok_proj = try placeGlobal(names, named(g, "tok_injector.tok_proj.weight")),
                .tok_gate = try placeGlobal(names, named(g, "tok_injector.tok_gate")),
                .mask_gate = try placeGlobal(names, named(g, "tok_injector.mask_gate")),
                .selector_hproj = try placeGlobal(names, named(g, "candidate_selector.hidden_projection.weight")),
                .selector_pred = try placeGlobal(names, named(g, "candidate_selector.predecessor_codebook")),
                .selector_succ = try placeGlobal(names, named(g, "candidate_selector.successor_codebook")),
            },
            .layers = undefined,
        };
        for (&b.layers, 0..) |*layer, li| layer.* = try planLayer(names, li);
        return b;
    }
};

fn planLayer(names: *const st.Header, li: usize) Error!Layer {
    const s = manifest.layer;
    return .{
        .input_norm = try placeLayer(names, li, named(s, "input_layernorm.weight")),
        .post_norm = try placeLayer(names, li, named(s, "post_attention_layernorm.weight")),
        .attn_conv_base = try placeLayer(names, li, named(s, "attention_conv.base_kernel")),
        .attn_conv_proj = try placeLayer(names, li, named(s, "attention_conv.kernel_projection.weight")),
        .mlp_conv_base = try placeLayer(names, li, named(s, "mlp_conv.base_kernel")),
        .mlp_conv_proj = try placeLayer(names, li, named(s, "mlp_conv.kernel_projection.weight")),
        .q_proj = try placeLayer(names, li, named(s, "self_attn.q_proj.weight")),
        .k_proj = try placeLayer(names, li, named(s, "self_attn.k_proj.weight")),
        .v_proj = try placeLayer(names, li, named(s, "self_attn.v_proj.weight")),
        .o_proj = try placeLayer(names, li, named(s, "self_attn.o_proj.weight")),
        .q_norm = try placeLayer(names, li, named(s, "self_attn.q_norm.weight")),
        .k_norm = try placeLayer(names, li, named(s, "self_attn.k_norm.weight")),
        .gate_proj = try placeLayer(names, li, named(s, "mlp.gate_proj.weight")),
        .up_proj = try placeLayer(names, li, named(s, "mlp.up_proj.weight")),
        .down_proj = try placeLayer(names, li, named(s, "mlp.down_proj.weight")),
    };
}

/// The manifest's shape called `name`; a name the manifest does not list does not compile.
fn named(comptime list: anytype, comptime name: []const u8) Shape {
    inline for (list) |s| if (comptime std.mem.eql(u8, s.name, name)) return s;
    @compileError("the manifest lists no tensor named " ++ name);
}

const name_bytes = 96;

comptime {
    var longest: usize = 0;
    for (manifest.layer) |s| longest = @max(longest, s.name.len);
    std.debug.assert(longest + "layers.00.".len < name_bytes);
}

fn placeGlobal(names: *const st.Header, s: Shape) Error!Tensor {
    return place(names, s.name);
}

fn placeLayer(names: *const st.Header, li: usize, s: Shape) Error!Tensor {
    var name: [name_bytes]u8 = undefined;
    const full = std.fmt.bufPrint(&name, "layers.{d}.{s}", .{ li, s.name }) catch unreachable;
    return place(names, full);
}

fn place(names: *const st.Header, full: []const u8) Error!Tensor {
    const e = names.get(full) orelse return error.SemiARWeightsTensor;
    const offset = std.math.cast(u32, e.begin) orelse return error.SemiARWeightsOversize;
    const bytes = std.math.cast(u32, e.end - e.begin) orelse return error.SemiARWeightsOversize;
    return .{ .offset = offset, .bytes = bytes };
}
