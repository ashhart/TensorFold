//! Direct GPU weight loader for Day-0 CUDA: BF16/MLX 2-8b, fused slicing, MoE banks, GatedDeltaNet, NVRTC.
const std = @import("std");
const Driver = @import("../driver.zig").Driver;
const DeviceBuffer = @import("../memory.zig").DeviceBuffer;
const nvrtc = @import("nvrtc.zig");
const admit = @import("day0_cuda_admit.zig");
const st = @import("day0_cuda_safetensors.zig");
const dk = @import("day0_cuda_kernels.zig");
const dq = @import("day0_cuda_quant_kernels.zig");
const dp = @import("day0_cuda_prefill_kernels.zig");
const dd = @import("day0_cuda_deltanet_kernels.zig");
const ldr = @import("day0_cuda_model_load.zig");
const Allocator = std.mem.Allocator;

pub const LinearWeight = struct {
    w: DeviceBuffer,
    scales: ?DeviceBuffer = null,
    biases: ?DeviceBuffer = null,
    bias: ?DeviceBuffer = null,
    out_dim: u32,
    in_dim: u32,
    bits: u8 = 0,
    group: u16 = 0,

    pub fn isQuant(self: *const LinearWeight) bool {
        return self.bits > 0;
    }

    pub fn deinit(self: *LinearWeight) void {
        if (self.bias) |*b| b.free();
        if (self.biases) |*b| b.free();
        if (self.scales) |*s| s.free();
        self.w.free();
    }
};

pub const ExpertBank = struct {
    w: DeviceBuffer,
    scales: ?DeviceBuffer = null,
    biases: ?DeviceBuffer = null,
    out_dim: u32,
    in_dim: u32,
    bits: u8 = 0,
    group: u16 = 0,
    w_stride_elems: u64,
    sb_stride_elems: u64,

    pub fn isQuant(self: *const ExpertBank) bool {
        return self.bits > 0;
    }

    pub fn deinit(self: *ExpertBank) void {
        if (self.biases) |*b| b.free();
        if (self.scales) |*s| s.free();
        self.w.free();
    }
};

pub const DeltaNetWeights = struct {
    in_proj_qkv: LinearWeight,
    in_proj_z: LinearWeight,
    in_proj_a: LinearWeight,
    in_proj_b: LinearWeight,
    conv_w: DeviceBuffer,
    conv_b: ?DeviceBuffer = null,
    a_log: DeviceBuffer,
    dt_bias: DeviceBuffer,
    norm_w: DeviceBuffer,
    out_proj: LinearWeight,

    pub fn deinit(self: *DeltaNetWeights) void {
        self.out_proj.deinit();
        self.norm_w.free();
        self.dt_bias.free();
        self.a_log.free();
        if (self.conv_b) |*b| b.free();
        self.conv_w.free();
        self.in_proj_b.deinit();
        self.in_proj_a.deinit();
        self.in_proj_z.deinit();
        self.in_proj_qkv.deinit();
    }
};

pub const AttnWeights = struct {
    q_proj: LinearWeight,
    k_proj: LinearWeight,
    v_proj: LinearWeight,
    o_proj: LinearWeight,
    gate_proj: ?LinearWeight = null,
    gate_mode: u32 = 0,
    q_norm: ?DeviceBuffer = null,
    k_norm: ?DeviceBuffer = null,
    qk_norm_full: bool = false,

    pub fn deinit(self: *AttnWeights) void {
        if (self.k_norm) |*b| b.free();
        if (self.q_norm) |*b| b.free();
        if (self.gate_proj) |*g| g.deinit();
        self.o_proj.deinit();
        self.v_proj.deinit();
        self.k_proj.deinit();
        self.q_proj.deinit();
    }
};

pub const MoeWeights = struct {
    router: LinearWeight,
    gate: ExpertBank,
    up: ExpertBank,
    down: ExpertBank,
    shared_gate: ?LinearWeight = null,
    shared_up: ?LinearWeight = null,
    shared_down: ?LinearWeight = null,
    shared_expert_gate: ?DeviceBuffer = null,

    pub fn deinit(self: *MoeWeights) void {
        if (self.shared_expert_gate) |*b| b.free();
        if (self.shared_down) |*l| l.deinit();
        if (self.shared_up) |*l| l.deinit();
        if (self.shared_gate) |*l| l.deinit();
        self.down.deinit();
        self.up.deinit();
        self.gate.deinit();
        self.router.deinit();
    }
};

pub const DenseMlpWeights = struct {
    gate: LinearWeight,
    up: LinearWeight,
    down: LinearWeight,

    pub fn deinit(self: *DenseMlpWeights) void {
        self.down.deinit();
        self.up.deinit();
        self.gate.deinit();
    }
};

pub const LayerWeights = struct {
    in_norm: ?DeviceBuffer = null,
    in_norm_b: ?DeviceBuffer = null,
    post_attn_norm: ?DeviceBuffer = null,
    post_attn_norm_b: ?DeviceBuffer = null,
    pre_ff_norm: ?DeviceBuffer = null,
    pre_ff_norm_b: ?DeviceBuffer = null,
    post_ff_norm: ?DeviceBuffer = null,
    post_ff_norm_b: ?DeviceBuffer = null,
    attn: ?AttnWeights = null,
    deltanet: ?DeltaNetWeights = null,
    dense_mlp: ?DenseMlpWeights = null,
    moe: ?MoeWeights = null,
    attn_idx: u32 = 0,
    linear_idx: u32 = 0,

    pub fn deinit(self: *LayerWeights) void {
        if (self.moe) |*m| m.deinit();
        if (self.dense_mlp) |*m| m.deinit();
        if (self.deltanet) |*g| g.deinit();
        if (self.attn) |*a| a.deinit();
        if (self.post_ff_norm_b) |*b| b.free();
        if (self.post_ff_norm) |*b| b.free();
        if (self.pre_ff_norm_b) |*b| b.free();
        if (self.pre_ff_norm) |*b| b.free();
        if (self.post_attn_norm_b) |*b| b.free();
        if (self.post_attn_norm) |*b| b.free();
        if (self.in_norm_b) |*b| b.free();
        if (self.in_norm) |*b| b.free();
    }
};

pub const Day0CudaModel = struct {
    gpa: Allocator,
    arena: std.heap.ArenaAllocator,
    driver: *const Driver,
    cfg: admit.Config,
    attn_layers: u32,
    linear_layers: u32,
    norm_add_one: bool,
    is_layernorm: bool,
    embed: LinearWeight,
    lm_head: ?LinearWeight = null,
    final_norm: DeviceBuffer,
    final_norm_b: ?DeviceBuffer = null,
    layers: []LayerWeights,
    rope_global: DeviceBuffer,
    rope_global_mscale: f32,
    rope_short: ?DeviceBuffer = null,
    rope_short_mscale: f32 = 1.0,
    rope_local: ?DeviceBuffer = null,
    core_mod: dk.CoreModule,
    quant_mod: dq.QuantModule,
    prefill_mod: dp.PrefillModule,
    deltanet_mod: ?dd.DeltaNetModule = null,
    weight_bytes: u64 = 0,

    /// Reads `dir/config.json` and validates it against Day-0 CUDA admission; returns null on refusal.
    pub fn admitted(a: Allocator, io: std.Io, dir: []const u8, why: *[]const u8) !?admit.Config {
        const cfg_path = try std.fs.path.join(a, &.{ dir, "config.json" });
        const raw = std.Io.Dir.cwd().readFileAlloc(io, cfg_path, a, .limited(4 * 1024 * 1024)) catch {
            why.* = "cannot read config.json";
            return null;
        };
        return admit.config(a, raw, why);
    }

    /// Refines `cfg` flags from safetensors metadata (gated Q/QKV projections and LayerNorm biases).
    pub fn refineConfigFromTensors(cfg: *admit.Config, tensors: []const st.TensorInfo) void {
        const q_dim = @as(u64, cfg.heads) * cfg.head_dim;
        const kv_dim = @as(u64, cfg.kv_heads) * cfg.head_dim;
        for (tensors) |*t| {
            if (admit.isIgnoredTensor(t.name)) continue;
            const cn = admit.canonicalName(t.name);
            if (t.rank == 2) {
                if (std.mem.endsWith(u8, cn, ".q_proj.weight") and t.shape[0] == 2 * q_dim) {
                    cfg.attn_output_gate = true;
                } else if (std.mem.endsWith(u8, cn, ".qkv_proj.weight") and t.shape[0] == 2 * q_dim + 2 * kv_dim) {
                    cfg.attn_output_gate = true;
                }
            }
            if (std.mem.endsWith(u8, cn, "layernorm.bias") or std.mem.eql(u8, cn, "norm.bias")) {
                cfg.is_layernorm = true;
            }
        }
    }

    pub fn load(gpa: Allocator, io: std.Io, d: *const Driver, nv: *const nvrtc.Nvrtc, sm: u32, dir: []const u8, cfg_in: admit.Config, why: *[]const u8, why_a: Allocator) !*Day0CudaModel {
        var shards = st.ShardSet.open(gpa, io, dir) catch |e| {
            why.* = try std.fmt.allocPrint(why_a, "Day-0 CUDA cannot open safetensors ({s})", .{@errorName(e)});
            return error.InvalidCheckpoint;
        };
        defer shards.deinit();

        var cfg = cfg_in;
        refineConfigFromTensors(&cfg, shards.tensors.items);
        for (shards.tensors.items) |*t| {
            if (admit.isIgnoredTensor(t.name)) continue;
            var dims_u: [4]usize = undefined;
            for (t.dims(), 0..) |v, di| dims_u[di] = @intCast(v);
            if (try admit.tensor(why_a, cfg, t.name, t.dtype, dims_u[0..t.rank])) |msg| {
                why.* = msg;
                return error.UnsupportedTensor;
            }
        }
        var total_bytes: u64 = 0;
        var core_mod = try dk.CoreModule.init(gpa, d, nv, sm);
        errdefer core_mod.deinit();
        var quant_mod = try dq.QuantModule.init(gpa, d, nv, sm);
        errdefer quant_mod.deinit();
        var prefill_mod = try dp.PrefillModule.init(gpa, d, nv, sm);
        errdefer prefill_mod.deinit();
        var deltanet_mod: ?dd.DeltaNetModule = if (cfg.hasLinearAttn()) try dd.DeltaNetModule.init(gpa, d, nv, sm) else null;
        errdefer if (deltanet_mod) |*dm| dm.deinit();

        var embed = try ldr.loadLinear(gpa, io, d, &shards, "model.embed_tokens", cfg.vocab, cfg.hidden, &total_bytes);
        errdefer embed.deinit();
        var lm_head: ?LinearWeight = if (ldr.findAny(&shards, "lm_head.weight") != null)
            try ldr.loadLinear(gpa, io, d, &shards, "lm_head", cfg.vocab, cfg.hidden, &total_bytes)
        else
            null;
        errdefer if (lm_head) |*lh| lh.deinit();
        if (lm_head == null and !cfg.tie_embeddings) {
            why.* = "Day-0 CUDA: tie_word_embeddings=false but lm_head.weight is absent";
            return error.MissingWeight;
        }

        const fn_info = ldr.findAny(&shards, "model.norm.weight") orelse return error.MissingWeight;
        var norm_add_one = cfg.norm_add_one;
        const fn_host = try shards.loadBf16Rows(gpa, io, fn_info, 0, 1, cfg.hidden);
        defer gpa.free(fn_host);
        if (norm_add_one) norm_add_one = detectRawZeroCentered(fn_host);
        var final_norm = try ldr.uploadSlice(d, std.mem.sliceAsBytes(fn_host), &total_bytes);
        errdefer final_norm.free();
        var final_norm_b: ?DeviceBuffer = if (ldr.findAny(&shards, "model.norm.bias")) |bi|
            try ldr.loadBf16Buf(gpa, io, d, &shards, bi, 1, cfg.hidden, &total_bytes)
        else
            null;
        errdefer if (final_norm_b) |*b| b.free();

        const rot_dim = cfg.rotDim();
        var rt_g = try st.computeRopeTable(gpa, rot_dim, cfg.rope_theta, cfg.rope, cfg.max_pos, false);
        defer rt_g.deinit(gpa);
        var rope_global = try ldr.uploadSlice(d, std.mem.sliceAsBytes(rt_g.inv_freq), &total_bytes);
        errdefer rope_global.free();
        var rope_short: ?DeviceBuffer = null;
        var rope_short_mscale: f32 = 1.0;
        errdefer if (rope_short) |*rs| rs.free();
        if (cfg.rope.kind == .longrope and cfg.rope.short_factor != null and @as(f32, @floatFromInt(cfg.max_pos)) > cfg.rope.orig_max_pos) {
            const orig_len: u32 = @intFromFloat(@max(cfg.rope.orig_max_pos, 1.0));
            var rt_s = try st.computeRopeTable(gpa, rot_dim, cfg.rope_theta, cfg.rope, orig_len, false);
            defer rt_s.deinit(gpa);
            rope_short = try ldr.uploadSlice(d, std.mem.sliceAsBytes(rt_s.inv_freq), &total_bytes);
            rope_short_mscale = rt_s.mscale;
        }
        var rope_local: ?DeviceBuffer = null;
        errdefer if (rope_local) |*rl| rl.free();
        if (cfg.rope.local_rope_theta > 0.0) {
            var rt_l = try st.computeRopeTable(gpa, rot_dim, cfg.rope.local_rope_theta, cfg.rope, cfg.max_pos, true);
            defer rt_l.deinit(gpa);
            rope_local = try ldr.uploadSlice(d, std.mem.sliceAsBytes(rt_l.inv_freq), &total_bytes);
        }

        const layers = try gpa.alloc(LayerWeights, cfg.layers);
        var loaded_layers: usize = 0;
        errdefer {
            for (layers[0..loaded_layers]) |*l| l.deinit();
            gpa.free(layers);
        }
        var attn_cnt: u32 = 0;
        var lin_cnt: u32 = 0;
        for (0..cfg.layers) |li| {
            layers[li] = try ldr.loadLayer(gpa, io, d, &shards, cfg, li, &attn_cnt, &lin_cnt, &total_bytes);
            loaded_layers = li + 1;
        }

        var arena = std.heap.ArenaAllocator.init(gpa);
        errdefer arena.deinit();
        const aa = arena.allocator();
        if (cfg.model_type.len > 0) cfg.model_type = try aa.dupe(u8, cfg.model_type);
        if (cfg.layer_types.len > 0) cfg.layer_types = try aa.dupe(admit.LayerKind, cfg.layer_types);
        if (cfg.no_rope_layers.len > 0) cfg.no_rope_layers = try aa.dupe(bool, cfg.no_rope_layers);

        const m = try gpa.create(Day0CudaModel);
        m.* = .{
            .gpa = gpa,
            .arena = arena,
            .driver = d,
            .cfg = cfg,
            .attn_layers = attn_cnt,
            .linear_layers = lin_cnt,
            .norm_add_one = norm_add_one,
            .is_layernorm = cfg.is_layernorm,
            .embed = embed,
            .lm_head = lm_head,
            .final_norm = final_norm,
            .final_norm_b = final_norm_b,
            .layers = layers,
            .rope_global = rope_global,
            .rope_global_mscale = rt_g.mscale,
            .rope_short = rope_short,
            .rope_short_mscale = rope_short_mscale,
            .rope_local = rope_local,
            .core_mod = core_mod,
            .quant_mod = quant_mod,
            .prefill_mod = prefill_mod,
            .deltanet_mod = deltanet_mod,
            .weight_bytes = total_bytes,
        };
        return m;
    }

    pub fn deinit(self: *Day0CudaModel) void {
        for (self.layers) |*l| l.deinit();
        self.gpa.free(self.layers);
        if (self.rope_local) |*rl| rl.free();
        if (self.rope_short) |*rs| rs.free();
        self.rope_global.free();
        if (self.final_norm_b) |*b| b.free();
        self.final_norm.free();
        if (self.lm_head) |*lh| lh.deinit();
        self.embed.deinit();
        if (self.deltanet_mod) |*dm| dm.deinit();
        self.prefill_mod.deinit();
        self.quant_mod.deinit();
        self.core_mod.deinit();
        self.arena.deinit();
        self.gpa.destroy(self);
    }
};

fn detectRawZeroCentered(norm_bf16: []const u16) bool {
    var sum: f64 = 0.0;
    const n = @min(norm_bf16.len, 256);
    for (norm_bf16[0..n]) |w| sum += st.bf16ToF32(w);
    return (sum / @as(f64, @floatFromInt(@max(n, 1)))) < 0.5;
}
