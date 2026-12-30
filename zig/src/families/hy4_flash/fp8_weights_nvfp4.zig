//! A ModelOpt NVFP4 build's MLP tensors for the served path: all MLPs or just the routed experts in NVFP4.
const std = @import("std");
const core = @import("core");
const config = @import("config.zig");
const nvfp4_weights = @import("nvfp4_weights.zig");

const Text = config.Text;
const Tensor = core.checkpoint.Tensor;
const Checkpoint = core.checkpoint.Checkpoint;
const slice = core.nvfp4_slice;

/// How a build stores its MLP projections: lossless BF16, official W8A16 FP8, ModelOpt NVFP4, EXL3, or FITQ 2.0.
pub const Stored = enum {
    fp8,
    nvfp4,
    radix41,
    bf16,
    exl3,
    fitq2,

    /// FITQ 2.0 carries fitq_manifest.json; NVFP4 carries hf_quant_config.json; otherwise config.json classifies.
    pub fn read(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !Stored {
        if (try core.fitq.v2.isDir(io, dir)) return .fitq2;
        const path = try std.fs.path.join(gpa, &.{ dir, "hf_quant_config.json" });
        defer gpa.free(path);
        const bytes = std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(1 << 20)) catch |e| switch (e) {
            error.FileNotFound => return readConfigKind(gpa, io, dir),
            else => return e,
        };
        defer gpa.free(bytes);
        return classify(gpa, bytes);
    }

    fn readConfigKind(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !Stored {
        const cfg_path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
        defer gpa.free(cfg_path);
        const text = std.Io.Dir.cwd().readFileAlloc(io, cfg_path, gpa, .limited(64 << 20)) catch |e| switch (e) {
            error.FileNotFound => return .fp8,
            else => return e,
        };
        defer gpa.free(text);
        var parsed = std.json.parseFromSlice(std.json.Value, gpa, text, .{}) catch return .fp8;
        defer parsed.deinit();
        if (parsed.value != .object) return .fp8;
        const top = parsed.value.object;
        const tv = top.get("text_config");
        const qv = (if (tv) |v| (if (v == .object) v.object.get("quantization_config") else null) else null) orelse top.get("quantization_config");
        if (qv == null or qv.? == .null) return .bf16;
        if (qv.? == .object) {
            if (qv.?.object.get("quant_method")) |qm| if (qm == .string) {
                if (std.mem.eql(u8, qm.string, "exl3")) return .exl3;
                if (std.mem.eql(u8, qm.string, "fitq")) return .fitq2;
            };
        }
        return .fp8;
    }

    fn classify(gpa: std.mem.Allocator, bytes: []const u8) !Stored {
        const meta = std.json.parseFromSlice(std.json.Value, gpa, bytes, .{}) catch return error.UnsupportedHy4Quant;
        defer meta.deinit();
        const q = try nvfp4_weights.checkedObject(meta.value);
        return if (try nvfp4_weights.expertsOnly(q, "exclude_modules")) .radix41 else .nvfp4;
    }
};

/// One NVFP4 projection as stored, borrowed from the checkpoint: codes, e4m3 scales a 16 inputs, weight_scale_2.
pub const Proj = slice.Source;

/// A SwiGLU FFN of NVFP4 projections: the dense layer's MLP or the shared expert, and the norm after it.
pub const Ffn = struct { gate: Proj, up: Proj, down: Proj, post_norm: Tensor };

/// A MoE layer: router and latent projections bf16 as released, shared and routed experts NVFP4.
pub const Moe = struct {
    router: Tensor,
    bias: Tensor,
    latent_down: Tensor,
    latent_up: Tensor,
    shared: union(enum) {
        quant: Ffn,
        bf16: @import("fp8_weights.zig").Dense,
    },
    /// The routed experts are read one at a time by `expert` while the checkpoint is open (512 a layer).
    ck: *Checkpoint,
    layer: usize,
    experts: usize,
    width: usize, // moe_intermediate_size
    latent: usize, // routed_expert_hidden_size

    /// Expert `e`'s projection `which` ("gate_proj", "up_proj" or "down_proj"), its shape checked again.
    pub fn expert(m: Moe, e: usize, comptime which: []const u8) !Proj {
        const down = comptime std.mem.eql(u8, which, "down_proj");
        var buf: [96]u8 = undefined;
        const module = try std.fmt.bufPrint(&buf, "model.layers.{d}.mlp.experts.{d}." ++ which, .{ m.layer, e });
        return proj(m.ck, module, if (down) m.latent else m.width, if (down) m.width else m.latent);
    }
};

/// `module`'s NVFP4 tensors at [n, k], read as stored and checked; the input scale is marked used, not kept (W4A16).
pub fn proj(ck: *Checkpoint, module: []const u8, n: usize, k: usize) !Proj {
    const p = try slice.stored(ck, module);
    if (p.scales != .plain or p.input == null) return error.UnexpectedTensor;
    const d = try slice.shapes(p);
    if (d.n != n or d.k != k) return error.UnexpectedTensor;
    return p;
}

fn ffn(ck: *Checkpoint, prefix: []const u8, h: usize, width: usize, norm: Tensor) !Ffn {
    var buf: [96]u8 = undefined;
    return .{
        .gate = try proj(ck, try std.fmt.bufPrint(&buf, "{s}gate_proj", .{prefix}), width, h),
        .up = try proj(ck, try std.fmt.bufPrint(&buf, "{s}up_proj", .{prefix}), width, h),
        .down = try proj(ck, try std.fmt.bufPrint(&buf, "{s}down_proj", .{prefix}), h, width),
        .post_norm = norm,
    };
}

/// Zero-based layer `i`'s dense MLP: gate, up and down NVFP4, post_fc2_norm bf16.
pub fn dense(ck: *Checkpoint, text: Text, i: usize) !Ffn {
    const d: usize = text.hidden_size;
    var buf: [64]u8 = undefined;
    const norm = try ck.expect(try std.fmt.bufPrint(&buf, "model.layers.{d}.mlp.post_fc2_norm.weight", .{i}), .bf16, &.{d});
    var pre: [48]u8 = undefined;
    return ffn(ck, try std.fmt.bufPrint(&pre, "model.layers.{d}.mlp.", .{i}), d, text.intermediate_size, norm);
}

/// Zero-based layer `i`'s MoE: every routed expert's three projections checked here, so the map marks them used.
pub fn moe(ck: *Checkpoint, text: Text, i: usize) !Moe {
    return moeAs(ck, text, i, false);
}

pub fn moeAs(ck: *Checkpoint, text: Text, i: usize, mixed: bool) !Moe {
    const e: usize = text.n_routed_experts;
    const w: usize = text.moe_intermediate_size;
    const l: usize = text.routed_expert_hidden_size;
    const d: usize = text.hidden_size;
    var buf: [96]u8 = undefined;
    const p = "model.layers.{d}.mlp.";
    const norm = try ck.expect(try std.fmt.bufPrint(&buf, p ++ "combine_output_norm.weight", .{i}), .bf16, &.{d});
    var pre: [64]u8 = undefined;
    const m: Moe = .{
        .router = try ck.expect(try std.fmt.bufPrint(&buf, p ++ "gate.weight", .{i}), .bf16, &.{ e, d }),
        .bias = try ck.expect(try std.fmt.bufPrint(&buf, p ++ "gate.e_score_correction_bias", .{i}), .f32, &.{e}),
        .latent_down = try ck.expect(try std.fmt.bufPrint(&buf, p ++ "routed_expert_down_proj.weight", .{i}), .bf16, &.{ l, d }),
        .latent_up = try ck.expect(try std.fmt.bufPrint(&buf, p ++ "routed_expert_up_proj.weight", .{i}), .bf16, &.{ d, l }),
        .shared = if (mixed) .{ .bf16 = .{
            .gate = .{ .bf16 = try ck.expect(try std.fmt.bufPrint(&buf, p ++ "shared_experts.gate_proj.weight", .{i}), .bf16, &.{ w * text.n_shared_experts, d }) },
            .up = .{ .bf16 = try ck.expect(try std.fmt.bufPrint(&buf, p ++ "shared_experts.up_proj.weight", .{i}), .bf16, &.{ w * text.n_shared_experts, d }) },
            .down = .{ .bf16 = try ck.expect(try std.fmt.bufPrint(&buf, p ++ "shared_experts.down_proj.weight", .{i}), .bf16, &.{ d, w * text.n_shared_experts }) },
            .post_norm = norm,
        } } else .{ .quant = try ffn(ck, try std.fmt.bufPrint(&pre, p ++ "shared_experts.", .{i}), d, w * text.n_shared_experts, norm) },
        .ck = ck,
        .layer = i,
        .experts = e,
        .width = w,
        .latent = l,
    };
    for (0..e) |x| {
        _ = try m.expert(x, "gate_proj");
        _ = try m.expert(x, "up_proj");
        _ = try m.expert(x, "down_proj");
    }
    return m;
}

test "the original all-MLP NVFP4 layout needs no experts-only metadata" {
    const a = std.testing.allocator;
    const full =
        \\{"quantization":{"quant_algo":"NVFP4","group_size":16}}
    ;
    try std.testing.expectEqual(Stored.nvfp4, try Stored.classify(a, full));
    try std.testing.expectError(error.UnsupportedHy4Quant, Stored.classify(a, "{}"));
}

test "Hy4.1 refuses a sidecar that contradicts the target precision" {
    const a = std.testing.allocator;
    const valid =
        \\{"quantization":{"quant_algo":"NVFP4","group_size":16,"four_over_six":false,
        \\"input_scale_policy":"calibrated","kv_scale_policy":"forbidden","kv_cache_quant_algo":null,
        \\"exclude_modules":["model.layers.0.mlp*","model.layers.*.mlp.shared_experts*","model.layers.*.engram_layer*","lm_head"]}}
    ;
    try std.testing.expectEqual(Stored.radix41, try Stored.classify(a, valid));
    for ([_][2][]const u8{
        .{ "false", "true" },
        .{ "calibrated", "dynamic" },
        .{ "forbidden", "calibrated" },
        .{ "null", "\"FP8\"" },
        .{ "model.layers.0.mlp*", "other" },
        .{ "lm_head", "other" },
        .{ "engram_layer", "other" },
    }) |pair| {
        const changed = try std.mem.replaceOwned(u8, a, valid, pair[0], pair[1]);
        defer a.free(changed);
        try std.testing.expectError(error.UnsupportedHy4Quant, Stored.classify(a, changed));
    }
}
