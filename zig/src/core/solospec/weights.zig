//! Safetensors validation and host loading for SoloSpec PEFT LoRA adapters and optional tree heads.
const std = @import("std");
const Io = std.Io;
const st = @import("../safetensors.zig");
const bf16 = @import("bf16_round");
const cfg = @import("config.zig");

/// Expected layer geometry for validating an adapter against a target architecture.
pub const LayerSpec = struct {
    is_linear: bool,
    in_dim: usize,
    out_dim: usize,
};

/// Build the 64-layer Qwen3.8-27B hybrid output-projection spec (48 GDN + 16 attention).
pub fn qwen38_27bLayers() [64]LayerSpec {
    var out: [64]LayerSpec = undefined;
    for (&out, 0..) |*spec, i| {
        spec.* = .{ .is_linear = (i % 4 != 3), .in_dim = 6144, .out_dim = 5120 };
    }
    return out;
}

/// Summary produced by header-only adapter validation without reading weight payloads.
pub const AdapterSummary = struct {
    pair_count: usize,
    linear_pairs: usize,
    attention_pairs: usize,
    parameter_count: usize,
};

/// Validate adapter_model.safetensors header against AdapterConfig and target layer specs.
pub fn validateAdapterHeader(
    gpa: std.mem.Allocator,
    adapter: cfg.AdapterConfig,
    header: st.Header,
    layers: []const LayerSpec,
) !AdapterSummary {
    try adapter.validate();
    if (layers.len == 0) return error.InvalidLayerSpec;
    const Seen = struct { a: bool = false, b: bool = false, slot: ?cfg.TargetSlot = null };
    const seen = try gpa.alloc(Seen, layers.len);
    defer gpa.free(seen);
    @memset(seen, .{});
    var params: usize = 0;
    for (header.keys(), header.values()) |name, entry| {
        if (!isFloatDType(entry.dtype)) return error.UnsupportedAdapterDType;
        const parsed = cfg.parseTensorName(name) orelse return error.MalformedAdapterTensorName;
        if (!try adapter.admitsModule(parsed.full_module)) return error.UntargetedAdapterModule;
        if (parsed.layer >= layers.len) return error.LayerOutOfRange;
        const spec = layers[parsed.layer];
        const expected_slot: cfg.TargetSlot = if (spec.is_linear) .linear_out else .attn_o;
        if (parsed.slot != expected_slot) return error.LayerSlotMismatch;
        if (entry.rank != 2) return error.MismatchedAdapterShape;
        const want0 = if (parsed.side == .a) adapter.rank else spec.out_dim;
        const want1 = if (parsed.side == .a) spec.in_dim else adapter.rank;
        if (entry.dim(0) != want0 or entry.dim(1) != want1) return error.MismatchedAdapterShape;
        const slot_seen = &seen[parsed.layer];
        if (slot_seen.slot) |prev| {
            if (prev != parsed.slot) return error.DuplicateAdapterFactor;
        } else {
            slot_seen.slot = parsed.slot;
        }
        switch (parsed.side) {
            .a => {
                if (slot_seen.a) return error.DuplicateAdapterFactor;
                slot_seen.a = true;
            },
            .b => {
                if (slot_seen.b) return error.DuplicateAdapterFactor;
                slot_seen.b = true;
            },
        }
        const elems = try std.math.mul(usize, want0, want1);
        params = try std.math.add(usize, params, elems);
    }
    var pair_count: usize = 0;
    var linear_pairs: usize = 0;
    var attention_pairs: usize = 0;
    for (seen, layers) |s, spec| {
        if (s.a != s.b) return error.MissingAdapterFactor;
        if (s.a) {
            pair_count += 1;
            if (spec.is_linear) linear_pairs += 1 else attention_pairs += 1;
        }
    }
    if (pair_count == 0) return error.EmptyAdapter;
    return .{
        .pair_count = pair_count,
        .linear_pairs = linear_pairs,
        .attention_pairs = attention_pairs,
        .parameter_count = params,
    };
}

/// Summary produced by header-only tree-head validation across all 17 tree-head tensors.
pub const TreeHeadSummary = struct {
    tensor_count: usize,
    parameter_count: usize,
};

const TensorSpec = struct {
    name: []const u8,
    rank: u8,
    shape: [3]usize,
};

fn expectedTreeHeadSpecs(c: cfg.TreeHeadConfig) [17]TensorSpec {
    const k: usize = c.k;
    const d_e: usize = c.d_embed;
    const d_h: usize = c.d_h;
    const dep: usize = c.depth;
    const hid: usize = c.hid;
    const m_h: usize = c.m_h;
    const r: usize = c.r;
    return .{
        .{ .name = "M.weight", .rank = 2, .shape = .{ r, r, 1 } },
        .{ .name = "T", .rank = 3, .shape = .{ dep, k + 1, k } },
        .{ .name = "Wh.weight", .rank = 2, .shape = .{ r, d_h, 1 } },
        .{ .name = "Wm.weight", .rank = 2, .shape = .{ m_h, r, 1 } },
        .{ .name = "Wu.weight", .rank = 2, .shape = .{ r, d_e, 1 } },
        .{ .name = "Wv.weight", .rank = 2, .shape = .{ r, d_e, 1 } },
        .{ .name = "bn", .rank = 1, .shape = .{ dep, 1, 1 } },
        .{ .name = "eq", .rank = 1, .shape = .{ dep, 1, 1 } },
        .{ .name = "g", .rank = 2, .shape = .{ dep, r, 1 } },
        .{ .name = "gh", .rank = 2, .shape = .{ dep, r, 1 } },
        .{ .name = "log_a", .rank = 1, .shape = .{ dep, 1, 1 } },
        .{ .name = "mlp.0.bias", .rank = 1, .shape = .{ hid, 1, 1 } },
        .{ .name = "mlp.0.weight", .rank = 2, .shape = .{ hid, c.mlpIn(), 1 } },
        .{ .name = "mlp.2.bias", .rank = 1, .shape = .{ c.mlpOut(), 1, 1 } },
        .{ .name = "mlp.2.weight", .rank = 2, .shape = .{ c.mlpOut(), hid, 1 } },
        .{ .name = "q.weight", .rank = 2, .shape = .{ 1, c.qWidth(), 1 } },
        .{ .name = "w.weight", .rank = 2, .shape = .{ 1, d_e, 1 } },
    };
}

/// Strictly validate litetree/head.safetensors header against TreeHeadConfig (all 17 tensors).
pub fn validateTreeHeadHeader(c: cfg.TreeHeadConfig, header: st.Header) !TreeHeadSummary {
    try c.validate();
    const specs = expectedTreeHeadSpecs(c);
    if (header.count() != specs.len) return error.UnexpectedTreeHeadTensor;
    var params: usize = 0;
    for (specs) |spec| {
        const entry = header.get(spec.name) orelse return error.MissingTreeHeadTensor;
        if (!isFloatDType(entry.dtype)) return error.UnsupportedTreeHeadDType;
        if (entry.rank != spec.rank) return error.MismatchedTreeHeadShape;
        var elems: usize = 1;
        for (0..spec.rank) |dim_i| {
            if (entry.dim(dim_i) != spec.shape[dim_i]) return error.MismatchedTreeHeadShape;
            elems = try std.math.mul(usize, elems, spec.shape[dim_i]);
        }
        params = try std.math.add(usize, params, elems);
    }
    return .{ .tensor_count = specs.len, .parameter_count = params };
}

/// One layer LoRA pair in row-major FP32 (A: [rank, in_dim], B: [out_dim, rank]).
pub const LayerWeights = struct {
    slot: cfg.TargetSlot,
    in_dim: usize,
    out_dim: usize,
    rank: usize,
    a: []f32,
    b: []f32,
};

/// Owned SoloSpec LoRA adapter weights across all layers of a target model.
pub const LoadedAdapter = struct {
    arena: std.heap.ArenaAllocator,
    config: cfg.AdapterConfig,
    layers: []?LayerWeights,
    pair_count: usize,

    pub fn deinit(self: *LoadedAdapter) void {
        self.arena.deinit();
        self.* = undefined;
    }

    fn narrowFiniteBf16(val: f32) !u16 {
        if (!std.math.isFinite(val)) return error.NonFiniteAdapter;
        const bits = bf16.bits(val);
        if ((bits & 0x7f80) == 0x7f80) return error.NonFiniteAdapter;
        return bits;
    }

    /// Pack layer A [rank, in_dim] into GPU-order A^T [in_dim, rank] BF16 bits, rejecting BF16 infinity.
    pub fn packTransposedABf16(layer: LayerWeights, dst: []u16) !void {
        const total = try std.math.mul(usize, layer.in_dim, layer.rank);
        if (dst.len != total) return error.MismatchedAdapterShape;
        for (0..layer.in_dim) |i| {
            for (0..layer.rank) |k| {
                dst[i * layer.rank + k] = try narrowFiniteBf16(layer.a[k * layer.in_dim + i]);
            }
        }
    }

    /// Pack layer B [out_dim, rank] into pre-scaled GPU-order B^T BF16 bits, rejecting BF16 infinity.
    pub fn packScaledTransposedBBf16(layer: LayerWeights, scale: f64, dst: []u16) !void {
        const total = try std.math.mul(usize, layer.rank, layer.out_dim);
        if (dst.len != total) return error.MismatchedAdapterShape;
        if (!std.math.isFinite(scale)) return error.InvalidAdapterAlpha;
        for (0..layer.rank) |k| {
            for (0..layer.out_dim) |j| {
                const scaled = @as(f64, layer.b[j * layer.rank + k]) * scale;
                if (!std.math.isFinite(scaled)) return error.NonFiniteAdapter;
                dst[k * layer.out_dim + j] = try narrowFiniteBf16(@floatCast(scaled));
            }
        }
    }
};

/// Owned 17-tensor learned tree head loaded in FP32.
pub const LoadedTreeHead = struct {
    arena: std.heap.ArenaAllocator,
    config: cfg.TreeHeadConfig,
    m_weight: []f32,
    t_table: []f32,
    wh_weight: []f32,
    wm_weight: []f32,
    wu_weight: []f32,
    wv_weight: []f32,
    bn: []f32,
    eq: []f32,
    g: []f32,
    gh: []f32,
    log_a: []f32,
    mlp0_bias: []f32,
    mlp0_weight: []f32,
    mlp2_bias: []f32,
    mlp2_weight: []f32,
    q_weight: []f32,
    w_weight: []f32,

    pub fn deinit(self: *LoadedTreeHead) void {
        self.arena.deinit();
        self.* = undefined;
    }
};

/// Load adapter_config.json and adapter_model.safetensors from `dir` with strict validation.
pub fn loadAdapter(
    gpa: std.mem.Allocator,
    io: Io,
    dir: []const u8,
    specs: []const LayerSpec,
) !LoadedAdapter {
    var arena: std.heap.ArenaAllocator = .init(gpa);
    errdefer arena.deinit();
    const a = arena.allocator();
    const cfg_path = try std.fs.path.join(gpa, &.{ dir, cfg.adapter_config_file });
    defer gpa.free(cfg_path);
    const cfg_bytes = try Io.Dir.cwd().readFileAlloc(io, cfg_path, gpa, .limited(cfg.max_config_bytes));
    defer gpa.free(cfg_bytes);
    const adapter_cfg = try cfg.parseAdapterConfig(a, cfg_bytes);
    const w_path = try std.fs.path.join(gpa, &.{ dir, cfg.adapter_weights_file });
    defer gpa.free(w_path);
    var file = try st.File.open(gpa, io, w_path);
    defer file.close(io);
    const summary = try validateAdapterHeader(gpa, adapter_cfg, file.names, specs);
    const layers = try a.alloc(?LayerWeights, specs.len);
    @memset(layers, null);
    for (file.names.keys()) |name| {
        const parsed = cfg.parseTensorName(name).?;
        const spec = specs[parsed.layer];
        const tensor = file.get(name) orelse return error.MissingAdapterFactor;
        if (layers[parsed.layer] == null) {
            const a_buf = try a.alloc(f32, try std.math.mul(usize, adapter_cfg.rank, spec.in_dim));
            const b_buf = try a.alloc(f32, try std.math.mul(usize, spec.out_dim, adapter_cfg.rank));
            layers[parsed.layer] = .{
                .slot = parsed.slot,
                .in_dim = spec.in_dim,
                .out_dim = spec.out_dim,
                .rank = adapter_cfg.rank,
                .a = a_buf,
                .b = b_buf,
            };
        }
        const dst = if (parsed.side == .a) layers[parsed.layer].?.a else layers[parsed.layer].?.b;
        try decodeFloats(tensor, dst);
    }
    return .{
        .arena = arena,
        .config = adapter_cfg,
        .layers = layers,
        .pair_count = summary.pair_count,
    };
}

/// Load litetree/config.json and litetree/head.safetensors from `dir` with strict 17-tensor checks.
pub fn loadTreeHead(gpa: std.mem.Allocator, io: Io, dir: []const u8) !LoadedTreeHead {
    const cfg_path = try std.fs.path.join(gpa, &.{ dir, cfg.tree_head_dir, cfg.tree_head_config_file });
    defer gpa.free(cfg_path);
    const cfg_bytes = try Io.Dir.cwd().readFileAlloc(io, cfg_path, gpa, .limited(cfg.max_config_bytes));
    defer gpa.free(cfg_bytes);
    const head_cfg = try cfg.parseTreeHeadConfig(gpa, cfg_bytes);
    const w_path = try std.fs.path.join(gpa, &.{ dir, cfg.tree_head_dir, cfg.tree_head_weights_file });
    defer gpa.free(w_path);
    var file = try st.File.open(gpa, io, w_path);
    defer file.close(io);
    _ = try validateTreeHeadHeader(head_cfg, file.names);
    var arena: std.heap.ArenaAllocator = .init(gpa);
    errdefer arena.deinit();
    const a = arena.allocator();
    const m_weight = try loadTensorF32(a, &file, "M.weight");
    const t_table = try loadTensorF32(a, &file, "T");
    const wh_weight = try loadTensorF32(a, &file, "Wh.weight");
    const wm_weight = try loadTensorF32(a, &file, "Wm.weight");
    const wu_weight = try loadTensorF32(a, &file, "Wu.weight");
    const wv_weight = try loadTensorF32(a, &file, "Wv.weight");
    const bn = try loadTensorF32(a, &file, "bn");
    const eq = try loadTensorF32(a, &file, "eq");
    const g = try loadTensorF32(a, &file, "g");
    const gh = try loadTensorF32(a, &file, "gh");
    const log_a = try loadTensorF32(a, &file, "log_a");
    const mlp0_bias = try loadTensorF32(a, &file, "mlp.0.bias");
    const mlp0_weight = try loadTensorF32(a, &file, "mlp.0.weight");
    const mlp2_bias = try loadTensorF32(a, &file, "mlp.2.bias");
    const mlp2_weight = try loadTensorF32(a, &file, "mlp.2.weight");
    const q_weight = try loadTensorF32(a, &file, "q.weight");
    const w_weight = try loadTensorF32(a, &file, "w.weight");
    return .{
        .arena = arena,
        .config = head_cfg,
        .m_weight = m_weight,
        .t_table = t_table,
        .wh_weight = wh_weight,
        .wm_weight = wm_weight,
        .wu_weight = wu_weight,
        .wv_weight = wv_weight,
        .bn = bn,
        .eq = eq,
        .g = g,
        .gh = gh,
        .log_a = log_a,
        .mlp0_bias = mlp0_bias,
        .mlp0_weight = mlp0_weight,
        .mlp2_bias = mlp2_bias,
        .mlp2_weight = mlp2_weight,
        .q_weight = q_weight,
        .w_weight = w_weight,
    };
}

/// Bundle combining a loaded SoloSpec adapter and optional learned tree head.
pub const LoadedBundle = struct {
    adapter: LoadedAdapter,
    tree_head: ?LoadedTreeHead,

    pub fn load(gpa: std.mem.Allocator, io: Io, dir: []const u8, specs: []const LayerSpec) !LoadedBundle {
        var adapter = try loadAdapter(gpa, io, dir, specs);
        errdefer adapter.deinit();
        const has_head = try cfg.hasTreeHeadFiles(gpa, io, dir);
        const head: ?LoadedTreeHead = if (has_head) try loadTreeHead(gpa, io, dir) else null;
        return .{ .adapter = adapter, .tree_head = head };
    }

    pub fn deinit(self: *LoadedBundle) void {
        if (self.tree_head) |*h| h.deinit();
        self.adapter.deinit();
        self.* = undefined;
    }
};

fn loadTensorF32(a: std.mem.Allocator, file: *const st.File, name: []const u8) ![]f32 {
    const tensor = file.get(name) orelse return error.MissingTreeHeadTensor;
    const out = try a.alloc(f32, tensor.numel());
    try decodeFloats(tensor, out);
    return out;
}

fn isFloatDType(dtype: st.DType) bool {
    return dtype == .f32 or dtype == .bf16 or dtype == .f16;
}

fn decodeFloats(tensor: st.Tensor, out: []f32) !void {
    if (out.len != tensor.numel()) return error.MismatchedAdapterShape;
    switch (tensor.dtype) {
        .f32 => {
            for (out, 0..) |*dst, i| {
                const bits = std.mem.readInt(u32, tensor.bytes[i * 4 ..][0..4], .little);
                const v: f32 = @bitCast(bits);
                if (!std.math.isFinite(v)) return error.NonFiniteAdapter;
                dst.* = v;
            }
        },
        .bf16 => {
            for (out, 0..) |*dst, i| {
                const bits = std.mem.readInt(u16, tensor.bytes[i * 2 ..][0..2], .little);
                const v = bf16.value(bits);
                if (!std.math.isFinite(v)) return error.NonFiniteAdapter;
                dst.* = v;
            }
        },
        .f16 => {
            for (out, 0..) |*dst, i| {
                const bits = std.mem.readInt(u16, tensor.bytes[i * 2 ..][0..2], .little);
                const v: f32 = @floatCast(@as(f16, @bitCast(bits)));
                if (!std.math.isFinite(v)) return error.NonFiniteAdapter;
                dst.* = v;
            }
        },
        else => return error.UnsupportedAdapterDType,
    }
}
