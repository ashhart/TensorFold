//! Zero-family-code Day-0 Universal Checkpoint Loader: BF16, MLX 4/8-bit affine, QK-Norm, and Top-K MoE.
const std = @import("std");
const mtl = @import("metal");
const st = @import("../safetensors.zig");
const bg = @import("block_graph.zig");
const dk = @import("day0_kernels.zig");
const dpk = @import("day0_prefill_kernels.zig");
const admit = @import("day0_admit.zig");
const dqk = @import("day0_quant_kernels.zig");
const Allocator = std.mem.Allocator;

pub const Ref = struct { buf: mtl.Buffer, off: usize = 0 };

pub const QuantWeight = struct {
    w: Ref,
    scales: Ref,
    biases: Ref,
    bits: u8,
    group: u16,
};

pub const LinearWeight = union(enum) {
    bf16: Ref,
    quant: QuantWeight,
};

pub const MoeBank = struct {
    gate: LinearWeight,
    up: LinearWeight,
    down: LinearWeight,
    gate_w_stride: u64,
    gate_sb_stride: u64,
    down_w_stride: u64,
    down_sb_stride: u64,
};

pub const LayerWeights = struct {
    in_norm: Ref,
    post_norm: Ref,
    q_norm: ?Ref = null,
    k_norm: ?Ref = null,
    q_w: LinearWeight,
    k_w: LinearWeight,
    v_w: LinearWeight,
    o_w: LinearWeight,
    q_b: ?Ref = null,
    k_b: ?Ref = null,
    v_b: ?Ref = null,
    gate_w: ?LinearWeight = null,
    up_w: ?LinearWeight = null,
    down_w: ?LinearWeight = null,
    moe_router: ?LinearWeight = null,
    moe: ?MoeBank = null,
};

pub const Day0Config = struct {
    hidden: u32,
    intermediate: u32,
    moe_intermediate: u32 = 0,
    layers: u32,
    heads: u32,
    kv_heads: u32,
    head_dim: u32,
    vocab: u32,
    max_pos: u32,
    eps: f32,
    rope_theta: f32,
    rope_factor: f32 = 0,
    rope_low_freq: f32 = 1.0,
    rope_high_freq: f32 = 4.0,
    rope_orig_max_pos: f32 = 8192.0,
    tie_embeddings: bool,
    has_qkv_bias: bool,
    has_qk_norm: bool = false,
    experts: u32 = 0,
    active_experts: u32 = 0,
    norm_topk_prob: bool = true,
    quant_bits: u8 = 16,
    quant_group: u16 = 64,
};

const TensorInfo = struct {
    ref: Ref,
    dtype: st.DType,
    rank: u8,
    shape: [st.max_rank]usize,
    bytes: usize,
};

pub const Day0Model = struct {
    gpa: Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    cfg: Day0Config,
    graph: bg.BlockGraph,
    kernels: dk.Kernels,
    quant_kernels: dqk.QuantKernels,
    prefill_kernels: ?dpk.PrefillKernels = null,
    weight_bufs: std.ArrayList(mtl.Buffer) = .empty,
    embed: LinearWeight,
    final_norm: Ref,
    lm_head: LinearWeight,
    zero_bias: mtl.Buffer,
    layers: []LayerWeights,
    weight_bytes: u64 = 0,

    pub fn deinit(m: *Day0Model) void {
        if (m.prefill_kernels) |*pk| pk.deinit();
        m.quant_kernels.deinit();
        m.kernels.deinit();
        m.zero_bias.deinit();
        for (m.weight_bufs.items) |b| b.deinit();
        m.weight_bufs.deinit(m.gpa);
        m.gpa.free(m.layers);
        m.queue.deinit();
        m.device.deinit();
        m.gpa.destroy(m);
    }

    /// The config Day-0 admits for `dir`, or null with `why` naming what it does not implement (day0_admit.zig).
    pub fn admitted(a: Allocator, io: std.Io, dir: []const u8, why: *[]const u8) !?admit.Config {
        const path = try std.fmt.allocPrint(a, "{s}/config.json", .{dir});
        const raw = std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(2 * 1024 * 1024)) catch {
            why.* = "Day-0 cannot read config.json";
            return null;
        };
        return admit.config(a, raw, why);
    }

    /// Loads `admitted`'s checkpoint: every tensor is checked against its config before a byte is copied.
    pub fn load(gpa: Allocator, io: std.Io, dir: []const u8, ac: admit.Config, why: *[]const u8, a: Allocator) !*Day0Model {
        const graph = try bg.buildFromCheckpoint(gpa, io, dir);
        const cfg = config(ac);
        const device = try mtl.Device.init();
        errdefer device.deinit();
        const queue = try device.queue();
        errdefer queue.deinit();
        var kernels = try dk.Kernels.init(device);
        errdefer kernels.deinit();
        var quant_kernels = try dqk.QuantKernels.init(device);
        errdefer quant_kernels.deinit();
        var prefill_kernels: ?dpk.PrefillKernels = if (device.tensorUnits()) dpk.PrefillKernels.init(device) catch null else null;
        errdefer if (prefill_kernels) |*pk| pk.deinit();

        const shard_paths = try collectShards(gpa, io, dir);
        defer {
            for (shard_paths) |p| gpa.free(p);
            gpa.free(shard_paths);
        }
        if (shard_paths.len == 0) return error.NoSafetensors;

        var bufs: std.ArrayList(mtl.Buffer) = .empty;
        errdefer {
            for (bufs.items) |b| b.deinit();
            bufs.deinit(gpa);
        }
        var refs: std.StringHashMapUnmanaged(TensorInfo) = .empty;
        defer {
            var it = refs.keyIterator();
            while (it.next()) |k| gpa.free(k.*);
            refs.deinit(gpa);
        }
        var total_bytes: u64 = 0;
        const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;

        for (shard_paths) |sp| {
            var sf = try st.File.open(gpa, io, sp);
            defer sf.close(io);
            var shard_bytes: usize = 0;
            var it = sf.names.iterator();
            while (it.next()) |e| {
                if (try admit.tensor(a, ac, e.key_ptr.*, admit.dtypeOf(e.value_ptr.dtype), e.value_ptr.shape[0..e.value_ptr.rank])) |no| {
                    why.* = no;
                    return error.UnsupportedDay0Model;
                }
                shard_bytes = std.mem.alignForward(usize, shard_bytes, 64);
                shard_bytes += e.value_ptr.end - e.value_ptr.begin;
            }
            if (shard_bytes == 0) continue;
            const buf = try device.buffer(shard_bytes, opts);
            errdefer buf.deinit();
            try bufs.append(gpa, buf);
            total_bytes += shard_bytes;

            var cursor: usize = 0;
            var it2 = sf.names.iterator();
            while (it2.next()) |e| {
                if (e.value_ptr.dtype != .bf16 and e.value_ptr.dtype != .u32) continue;
                cursor = std.mem.alignForward(usize, cursor, 64);
                const len = e.value_ptr.end - e.value_ptr.begin;
                const src = sf.map.memory[sf.data + e.value_ptr.begin .. sf.data + e.value_ptr.end];
                @memcpy(buf.contents()[cursor..][0..len], src);
                const kcopy = try gpa.dupe(u8, e.key_ptr.*);
                errdefer gpa.free(kcopy);
                try refs.put(gpa, kcopy, .{
                    .ref = .{ .buf = buf, .off = cursor },
                    .dtype = e.value_ptr.dtype,
                    .rank = e.value_ptr.rank,
                    .shape = e.value_ptr.shape,
                    .bytes = len,
                });
                cursor += len;
            }
        }

        const embed = resolveLinear(&refs, "model.embed_tokens", cfg.hidden, cfg.quant_bits, cfg.quant_group) orelse return error.MissingDay0Weight;
        const final_norm = (refs.get("model.norm.weight") orelse return error.MissingDay0Weight).ref;
        const lm_head = if (cfg.tie_embeddings) embed else resolveLinear(&refs, "lm_head", cfg.hidden, cfg.quant_bits, cfg.quant_group) orelse return error.MissingDay0Weight;

        const layers = try gpa.alloc(LayerWeights, cfg.layers);
        errdefer gpa.free(layers);
        var has_bias = false;
        var has_qk_norm = false;
        var kbuf: [160]u8 = undefined;
        const q_dim = cfg.heads * cfg.head_dim;
        const moe_inter = if (cfg.moe_intermediate > 0) cfg.moe_intermediate else cfg.intermediate;

        for (0..cfg.layers) |i| {
            const q_b = getRef(&refs, &kbuf, i, "self_attn.q_proj.bias");
            const k_b = getRef(&refs, &kbuf, i, "self_attn.k_proj.bias");
            const v_b = getRef(&refs, &kbuf, i, "self_attn.v_proj.bias");
            if (!admit.biases(q_b != null, k_b != null, v_b != null) or (i > 0 and (q_b != null) != has_bias)) {
                why.* = "Day-0 needs q, k and v biases in every layer or in none";
                return error.UnsupportedDay0Model;
            }
            if (q_b != null) has_bias = true;
            const q_n = getRef(&refs, &kbuf, i, "self_attn.q_norm.weight");
            const k_n = getRef(&refs, &kbuf, i, "self_attn.k_norm.weight");
            if ((q_n != null) != (k_n != null) or (i > 0 and (q_n != null) != has_qk_norm)) {
                why.* = "Day-0 needs q_norm and k_norm in every layer or in none";
                return error.UnsupportedDay0Model;
            }
            if (q_n != null) has_qk_norm = true;

            const moe_router = getLayerLinear(&refs, &kbuf, i, "mlp.gate", cfg.hidden, cfg.quant_bits, cfg.quant_group) orelse
                getLayerLinear(&refs, &kbuf, i, "block_sparse_moe.gate", cfg.hidden, cfg.quant_bits, cfg.quant_group);
            var moe_bank: ?MoeBank = null;
            var gate_w: ?LinearWeight = null;
            var up_w: ?LinearWeight = null;
            var down_w: ?LinearWeight = null;

            if (cfg.experts > 0 and moe_router == null) {
                why.* = "Day-0 needs a router in every layer of a mixture-of-experts model";
                return error.UnsupportedDay0Model;
            }
            if (cfg.experts > 0) {
                moe_bank = try loadMoeBank(gpa, device, &bufs, &refs, i, cfg.experts, cfg.hidden, moe_inter, cfg.quant_bits, cfg.quant_group, &total_bytes);
            } else {
                gate_w = getLayerLinear(&refs, &kbuf, i, "mlp.gate_proj", cfg.hidden, cfg.quant_bits, cfg.quant_group) orelse return error.MissingDay0Weight;
                up_w = getLayerLinear(&refs, &kbuf, i, "mlp.up_proj", cfg.hidden, cfg.quant_bits, cfg.quant_group) orelse return error.MissingDay0Weight;
                down_w = getLayerLinear(&refs, &kbuf, i, "mlp.down_proj", cfg.intermediate, cfg.quant_bits, cfg.quant_group) orelse return error.MissingDay0Weight;
            }

            layers[i] = .{
                .in_norm = getRef(&refs, &kbuf, i, "input_layernorm.weight") orelse return error.MissingDay0Weight,
                .post_norm = getRef(&refs, &kbuf, i, "post_attention_layernorm.weight") orelse return error.MissingDay0Weight,
                .q_norm = q_n,
                .k_norm = k_n,
                .q_w = getLayerLinear(&refs, &kbuf, i, "self_attn.q_proj", cfg.hidden, cfg.quant_bits, cfg.quant_group) orelse return error.MissingDay0Weight,
                .k_w = getLayerLinear(&refs, &kbuf, i, "self_attn.k_proj", cfg.hidden, cfg.quant_bits, cfg.quant_group) orelse return error.MissingDay0Weight,
                .v_w = getLayerLinear(&refs, &kbuf, i, "self_attn.v_proj", cfg.hidden, cfg.quant_bits, cfg.quant_group) orelse return error.MissingDay0Weight,
                .o_w = getLayerLinear(&refs, &kbuf, i, "self_attn.o_proj", q_dim, cfg.quant_bits, cfg.quant_group) orelse return error.MissingDay0Weight,
                .q_b = q_b,
                .k_b = k_b,
                .v_b = v_b,
                .gate_w = gate_w,
                .up_w = up_w,
                .down_w = down_w,
                .moe_router = moe_router,
                .moe = moe_bank,
            };
        }

        const zb = try device.buffer(64, opts);
        errdefer zb.deinit();
        @memset(zb.contents()[0..64], 0);

        var final_cfg = cfg;
        final_cfg.has_qkv_bias = has_bias;
        final_cfg.has_qk_norm = has_qk_norm;

        const m = try gpa.create(Day0Model);
        m.* = .{
            .gpa = gpa,
            .device = device,
            .queue = queue,
            .cfg = final_cfg,
            .graph = graph,
            .kernels = kernels,
            .quant_kernels = quant_kernels,
            .prefill_kernels = prefill_kernels,
            .weight_bufs = bufs,
            .embed = embed,
            .final_norm = final_norm,
            .lm_head = lm_head,
            .zero_bias = zb,
            .layers = layers,
            .weight_bytes = total_bytes,
        };
        return m;
    }
};

fn resolveLinear(refs: *const std.StringHashMapUnmanaged(TensorInfo), base: []const u8, k_dim: u32, def_bits: u8, def_group: u16) ?LinearWeight {
    var b1: [192]u8 = undefined;
    var b2: [192]u8 = undefined;
    var b3: [192]u8 = undefined;
    const w_key = std.fmt.bufPrint(&b1, "{s}.weight", .{base}) catch return null;
    const w_info = refs.get(w_key) orelse return null;
    if (w_info.dtype == .bf16) return .{ .bf16 = w_info.ref };
    const s_key = std.fmt.bufPrint(&b2, "{s}.scales", .{base}) catch return null;
    const bi_key = std.fmt.bufPrint(&b3, "{s}.biases", .{base}) catch return null;
    const s_info = refs.get(s_key) orelse return null;
    const bi_info = refs.get(bi_key) orelse return null;
    const w_cols = if (w_info.rank >= 2) w_info.shape[w_info.rank - 1] else 0;
    const s_cols = if (s_info.rank >= 2) s_info.shape[s_info.rank - 1] else 0;
    const bits: u8 = if (k_dim > 0 and w_cols > 0) @intCast(@min(@as(usize, 8), @max(@as(usize, 4), (w_cols * 32) / k_dim))) else def_bits;
    const grp: u16 = if (k_dim > 0 and s_cols > 0) @intCast(k_dim / s_cols) else def_group;
    return .{ .quant = .{ .w = w_info.ref, .scales = s_info.ref, .biases = bi_info.ref, .bits = bits, .group = grp } };
}

fn getLayerLinear(refs: *const std.StringHashMapUnmanaged(TensorInfo), buf: *[160]u8, i: usize, suffix: []const u8, k_dim: u32, bits: u8, group: u16) ?LinearWeight {
    const base = std.fmt.bufPrint(buf, "model.layers.{d}.{s}", .{ i, suffix }) catch return null;
    return resolveLinear(refs, base, k_dim, bits, group);
}

fn getRef(refs: *const std.StringHashMapUnmanaged(TensorInfo), buf: *[160]u8, i: usize, suffix: []const u8) ?Ref {
    const key = std.fmt.bufPrint(buf, "model.layers.{d}.{s}", .{ i, suffix }) catch return null;
    return if (refs.get(key)) |ti| ti.ref else null;
}

/// Loads stacked MLX switch_mlp 3D tensors OR packs per-expert HF tensors contiguously into a GPU-indexed MoeBank.
fn loadMoeBank(
    gpa: Allocator,
    device: mtl.Device,
    bufs: *std.ArrayList(mtl.Buffer),
    refs: *const std.StringHashMapUnmanaged(TensorInfo),
    li: usize,
    experts: u32,
    hidden: u32,
    inter: u32,
    def_bits: u8,
    def_group: u16,
    total_bytes: *u64,
) !MoeBank {
    var kbuf: [160]u8 = undefined;
    // Fast path: already-stacked MLX switch_mlp 3D tensors [E, N, K_packed]
    if (getLayerLinear(refs, &kbuf, li, "mlp.switch_mlp.gate_proj", hidden, def_bits, def_group)) |gw| {
        const uw = getLayerLinear(refs, &kbuf, li, "mlp.switch_mlp.up_proj", hidden, def_bits, def_group) orelse return error.MissingDay0Weight;
        const dw = getLayerLinear(refs, &kbuf, li, "mlp.switch_mlp.down_proj", inter, def_bits, def_group) orelse return error.MissingDay0Weight;
        return makeBankStrides(gw, uw, dw, hidden, inter);
    }
    // General path: pack per-expert tensors contiguously so GPU routes directly by expert_id with zero CPU sync
    const gw = try packExpertStack(gpa, device, bufs, refs, li, experts, "mlp.experts", "gate_proj", "w1", hidden, def_bits, def_group, total_bytes);
    const uw = try packExpertStack(gpa, device, bufs, refs, li, experts, "mlp.experts", "up_proj", "w3", hidden, def_bits, def_group, total_bytes);
    const dw = try packExpertStack(gpa, device, bufs, refs, li, experts, "mlp.experts", "down_proj", "w2", inter, def_bits, def_group, total_bytes);
    return makeBankStrides(gw, uw, dw, hidden, inter);
}

fn makeBankStrides(gw: LinearWeight, uw: LinearWeight, dw: LinearWeight, hidden: u32, inter: u32) MoeBank {
    const g_ws: u64 = switch (gw) {
        .bf16 => @as(u64, inter) * hidden,
        .quant => |q| @as(u64, inter) * (if (q.bits == 4) hidden / 8 else hidden / 4),
    };
    const g_sbs: u64 = switch (gw) {
        .bf16 => 0,
        .quant => |q| @as(u64, inter) * (hidden / q.group),
    };
    const d_ws: u64 = switch (dw) {
        .bf16 => @as(u64, hidden) * inter,
        .quant => |q| @as(u64, hidden) * (if (q.bits == 4) inter / 8 else inter / 4),
    };
    const d_sbs: u64 = switch (dw) {
        .bf16 => 0,
        .quant => |q| @as(u64, hidden) * (inter / q.group),
    };
    return .{ .gate = gw, .up = uw, .down = dw, .gate_w_stride = g_ws, .gate_sb_stride = g_sbs, .down_w_stride = d_ws, .down_sb_stride = d_sbs };
}

fn packExpertStack(
    gpa: Allocator,
    device: mtl.Device,
    bufs: *std.ArrayList(mtl.Buffer),
    refs: *const std.StringHashMapUnmanaged(TensorInfo),
    li: usize,
    experts: u32,
    prefix: []const u8,
    name_a: []const u8,
    name_b: []const u8,
    k_dim: u32,
    def_bits: u8,
    def_group: u16,
    total_bytes: *u64,
) !LinearWeight {
    const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
    const first = findExpertBase(refs, li, 0, prefix, name_a, name_b) orelse return error.MissingDay0Weight;
    const w0 = refs.get(first.w_key) orelse return error.MissingDay0Weight;
    const w_step = w0.bytes;
    const w_buf = try device.buffer(w_step * experts, opts);
    errdefer w_buf.deinit();
    try bufs.append(gpa, w_buf);
    total_bytes.* += w_step * experts;

    if (w0.dtype == .bf16) {
        for (0..experts) |e| {
            const ek = findExpertBase(refs, li, e, prefix, name_a, name_b) orelse return error.MissingDay0Weight;
            const ti = refs.get(ek.w_key) orelse return error.MissingDay0Weight;
            @memcpy(w_buf.contents()[e * w_step ..][0..w_step], ti.ref.buf.contents()[ti.ref.off..][0..w_step]);
        }
        return .{ .bf16 = .{ .buf = w_buf, .off = 0 } };
    }
    const s0 = refs.get(first.s_key) orelse return error.MissingDay0Weight;
    const sb_step = s0.bytes;
    const s_buf = try device.buffer(sb_step * experts, opts);
    errdefer s_buf.deinit();
    try bufs.append(gpa, s_buf);
    const b_buf = try device.buffer(sb_step * experts, opts);
    errdefer b_buf.deinit();
    try bufs.append(gpa, b_buf);
    total_bytes.* += sb_step * experts * 2;
    for (0..experts) |e| {
        const ek = findExpertBase(refs, li, e, prefix, name_a, name_b) orelse return error.MissingDay0Weight;
        const wt = refs.get(ek.w_key) orelse return error.MissingDay0Weight;
        const st_i = refs.get(ek.s_key) orelse return error.MissingDay0Weight;
        const bt_i = refs.get(ek.b_key) orelse return error.MissingDay0Weight;
        @memcpy(w_buf.contents()[e * w_step ..][0..w_step], wt.ref.buf.contents()[wt.ref.off..][0..w_step]);
        @memcpy(s_buf.contents()[e * sb_step ..][0..sb_step], st_i.ref.buf.contents()[st_i.ref.off..][0..sb_step]);
        @memcpy(b_buf.contents()[e * sb_step ..][0..sb_step], bt_i.ref.buf.contents()[bt_i.ref.off..][0..sb_step]);
    }
    const w_cols = if (w0.rank >= 2) w0.shape[w0.rank - 1] else 0;
    const s_cols = if (s0.rank >= 2) s0.shape[s0.rank - 1] else 0;
    const bits: u8 = if (k_dim > 0 and w_cols > 0) @intCast(@min(@as(usize, 8), @max(@as(usize, 4), (w_cols * 32) / k_dim))) else def_bits;
    const grp: u16 = if (k_dim > 0 and s_cols > 0) @intCast(k_dim / s_cols) else def_group;
    return .{ .quant = .{ .w = .{ .buf = w_buf }, .scales = .{ .buf = s_buf }, .biases = .{ .buf = b_buf }, .bits = bits, .group = grp } };
}

const ExpertKeys = struct {
    wb: [192]u8 = undefined,
    sb: [192]u8 = undefined,
    bb: [192]u8 = undefined,
    w_key: []const u8 = "",
    s_key: []const u8 = "",
    b_key: []const u8 = "",
};

fn findExpertBase(refs: *const std.StringHashMapUnmanaged(TensorInfo), li: usize, e: usize, prefix: []const u8, a: []const u8, b: []const u8) ?ExpertKeys {
    const prefixes = [_][]const u8{ prefix, "block_sparse_moe.experts" };
    const names = [_][]const u8{ a, b };
    for (prefixes) |px| for (names) |nm| {
        var out: ExpertKeys = .{};
        const wk = std.fmt.bufPrint(&out.wb, "model.layers.{d}.{s}.{d}.{s}.weight", .{ li, px, e, nm }) catch continue;
        if (refs.contains(wk)) {
            out.w_key = wk;
            out.s_key = std.fmt.bufPrint(&out.sb, "model.layers.{d}.{s}.{d}.{s}.scales", .{ li, px, e, nm }) catch "";
            out.b_key = std.fmt.bufPrint(&out.bb, "model.layers.{d}.{s}.{d}.{s}.biases", .{ li, px, e, nm }) catch "";
            return out;
        }
    };
    return null;
}

/// The executor's view of an admitted config; a serving cap of 32,768 positions, not a default.
fn config(c: admit.Config) Day0Config {
    const l3 = c.llama3;
    return .{
        .hidden = c.hidden,
        .intermediate = c.intermediate,
        .layers = c.layers,
        .heads = c.heads,
        .kv_heads = c.kv_heads,
        .head_dim = c.head_dim,
        .vocab = c.vocab,
        .max_pos = @min(c.max_pos, 32768),
        .eps = c.eps,
        .rope_theta = c.rope_theta,
        .rope_factor = if (l3) |r| r.factor else 0,
        .rope_low_freq = if (l3) |r| r.low_freq else 1.0,
        .rope_high_freq = if (l3) |r| r.high_freq else 4.0,
        .rope_orig_max_pos = if (l3) |r| r.orig_max_pos else 8192.0,
        .tie_embeddings = c.tie_embeddings,
        .has_qkv_bias = false,
        .moe_intermediate = if (c.moe) |e| e.width else 0,
        .experts = if (c.moe) |e| e.experts else 0,
        .active_experts = if (c.moe) |e| e.top_k else 0,
        .norm_topk_prob = if (c.moe) |e| e.norm_topk else false,
        .quant_bits = if (c.quant) |q| q.bits else 16,
        .quant_group = if (c.quant) |q| q.group else 64,
    };
}

fn collectShards(gpa: Allocator, io: std.Io, dir: []const u8) ![][]u8 {
    var out: std.ArrayList([]u8) = .empty;
    errdefer {
        for (out.items) |p| gpa.free(p);
        out.deinit(gpa);
    }
    const idx_path = try std.fmt.allocPrint(gpa, "{s}/model.safetensors.index.json", .{dir});
    defer gpa.free(idx_path);
    if (std.Io.Dir.cwd().readFileAlloc(io, idx_path, gpa, .limited(16 * 1024 * 1024))) |raw| {
        defer gpa.free(raw);
        var parsed = try std.json.parseFromSlice(std.json.Value, gpa, raw, .{});
        defer parsed.deinit();
        if (parsed.value == .object) if (parsed.value.object.get("weight_map")) |wm| if (wm == .object) {
            var seen: std.StringHashMapUnmanaged(void) = .empty;
            defer seen.deinit(gpa);
            var it = wm.object.iterator();
            while (it.next()) |e| {
                if (e.value_ptr.* != .string) continue;
                const fname = e.value_ptr.string;
                if (seen.contains(fname)) continue;
                try seen.put(gpa, fname, {});
                try out.append(gpa, try std.fmt.allocPrint(gpa, "{s}/{s}", .{ dir, fname }));
            }
        };
        return out.toOwnedSlice(gpa);
    } else |_| {}
    const single = try std.fmt.allocPrint(gpa, "{s}/model.safetensors", .{dir});
    errdefer gpa.free(single);
    if (std.Io.Dir.cwd().openFile(io, single, .{})) |f| {
        f.close(io);
        try out.append(gpa, single);
    } else |_| gpa.free(single);
    return out.toOwnedSlice(gpa);
}
