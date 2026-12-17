//! Mistral 5 CUDA kernel handles, layer/slot descriptors, and BF16 logit sampler.
const std = @import("std");
const config_mod = @import("config.zig");
const cuda_api = @import("cuda_api.zig");
const Cuda = cuda_api.Cuda;
const CUdeviceptr = cuda_api.CUdeviceptr;
const CUfunction = cuda_api.CUfunction;

pub const Fp8Linear = struct {
    w: CUdeviceptr = 0,
    scale: CUdeviceptr = 0,
};

pub const Kernels = struct {
    mod: cuda_api.CUmodule,
    embed_init_indirect: CUfunction,
    wide_read_rms_norm: CUfunction,
    wide_write: CUfunction,
    rms_norm: CUfunction,
    layer_norm: CUfunction,
    clamped_relu2: CUfunction,
    gdp_conv1d_silu: CUfunction,
    gdp_log_decay: CUfunction,
    gdp_decode: CUfunction,
    gdp_gated_rms_norm: CUfunction,
    quantize_bf16_to_fp8: CUfunction,
    fp8_gemv: CUfunction,
    bf16_gemv: CUfunction,
    bf16_gemv_f32out: CUfunction,
    router_topk: CUfunction,
    mxfp4_moe_w1_relu2: CUfunction,
    mxfp4_moe_w2_accum: CUfunction,
    kv_write_fp8_indirect: CUfunction,
    sparse_mqa_decode_fp8_indirect: CUfunction,
    add_bf16: CUfunction,
    argmax_bf16: CUfunction,

    pub fn load(c: *const Cuda, cubin: []const u8) !Kernels {
        const mod = try c.loadModule(cubin);
        return .{
            .mod = mod,
            .embed_init_indirect = try c.getFn(mod, "tf_ml5_embed_init_indirect"),
            .wide_read_rms_norm = try c.getFn(mod, "tf_ml5_wide_read_rms_norm"),
            .wide_write = try c.getFn(mod, "tf_ml5_wide_write"),
            .rms_norm = try c.getFn(mod, "tf_ml5_rms_norm"),
            .layer_norm = try c.getFn(mod, "tf_ml5_layer_norm"),
            .clamped_relu2 = try c.getFn(mod, "tf_ml5_clamped_relu2"),
            .gdp_conv1d_silu = try c.getFn(mod, "tf_ml5_gdp_conv1d_silu"),
            .gdp_log_decay = try c.getFn(mod, "tf_ml5_gdp_log_decay"),
            .gdp_decode = try c.getFn(mod, "tf_ml5_gdp_decode"),
            .gdp_gated_rms_norm = try c.getFn(mod, "tf_ml5_gdp_gated_rms_norm"),
            .quantize_bf16_to_fp8 = try c.getFn(mod, "tf_ml5_quantize_bf16_to_fp8"),
            .fp8_gemv = try c.getFn(mod, "tf_ml5_fp8_gemv"),
            .bf16_gemv = try c.getFn(mod, "tf_ml5_bf16_gemv"),
            .bf16_gemv_f32out = try c.getFn(mod, "tf_ml5_bf16_gemv_f32out"),
            .router_topk = try c.getFn(mod, "tf_ml5_router_topk"),
            .mxfp4_moe_w1_relu2 = try c.getFn(mod, "tf_ml5_mxfp4_moe_w1_relu2"),
            .mxfp4_moe_w2_accum = try c.getFn(mod, "tf_ml5_mxfp4_moe_w2_accum"),
            .kv_write_fp8_indirect = try c.getFn(mod, "tf_ml5_kv_write_fp8_indirect"),
            .sparse_mqa_decode_fp8_indirect = try c.getFn(mod, "tf_ml5_sparse_mqa_decode_fp8_indirect"),
            .add_bf16 = try c.getFn(mod, "tf_ml5_add_bf16"),
            .argmax_bf16 = try c.getFn(mod, "tf_ml5_argmax_bf16"),
        };
    }
};

pub const WideConnWeights = struct {
    read_logit: CUdeviceptr = 0,
    write_logit: CUdeviceptr = 0,
    retention_logit: CUdeviceptr = 0,
};

pub const GdpWeights = struct {
    wq: Fp8Linear = .{},
    wk: Fp8Linear = .{},
    wv: Fp8Linear = .{},
    wo_gate: Fp8Linear = .{},
    wo: Fp8Linear = .{},
    w_decay: CUdeviceptr = 0,
    w_beta: CUdeviceptr = 0,
    q_conv1d: CUdeviceptr = 0,
    k_conv1d: CUdeviceptr = 0,
    v_conv1d: CUdeviceptr = 0,
    a_log: CUdeviceptr = 0,
    dt_bias: CUdeviceptr = 0,
    o_norm: CUdeviceptr = 0,
};

pub const SparseMqaWeights = struct {
    wq: Fp8Linear = .{},
    wk: Fp8Linear = .{},
    wv: Fp8Linear = .{},
    wo: Fp8Linear = .{},
    idx_q_norm_w: CUdeviceptr = 0,
    idx_q_norm_b: CUdeviceptr = 0,
    idx_wq_b: Fp8Linear = .{},
    idx_wk: CUdeviceptr = 0,
    idx_k_norm_w: CUdeviceptr = 0,
    idx_k_norm_b: CUdeviceptr = 0,
    idx_weights_proj: CUdeviceptr = 0,
};

pub const DenseFfnWeights = struct {
    w1: Fp8Linear = .{},
    w2: Fp8Linear = .{},
};

pub const MoeWeights = struct {
    shortcut_read_logit: CUdeviceptr = 0,
    shortcut_pre_norm: CUdeviceptr = 0,
    gate: CUdeviceptr = 0,
    router_biases: CUdeviceptr = 0,
    down_proj: Fp8Linear = .{},
    expert_norm: CUdeviceptr = 0,
    up_proj: Fp8Linear = .{},
    shared_w1: Fp8Linear = .{},
    shared_w2: Fp8Linear = .{},
    w1_codes: CUdeviceptr = 0,
    w1_scales: CUdeviceptr = 0,
    w2_codes: CUdeviceptr = 0,
    w2_scales: CUdeviceptr = 0,
};

pub const LayerWeights = struct {
    spec: config_mod.LayerSpec,
    attn_norm: CUdeviceptr = 0,
    attn_conn: WideConnWeights = .{},
    gdp: GdpWeights = .{},
    mqa: SparseMqaWeights = .{},
    ffn_norm: CUdeviceptr = 0,
    ffn_conn: WideConnWeights = .{},
    dense_ffn: DenseFfnWeights = .{},
    moe: MoeWeights = .{},
    gdp_state_idx: usize = 0,
    mqa_state_idx: usize = 0,
};

pub const GdpState = struct {
    s_mat: CUdeviceptr = 0,
    q_conv: CUdeviceptr = 0,
    k_conv: CUdeviceptr = 0,
    v_conv: CUdeviceptr = 0,
};

pub const MqaCache = struct {
    k_cache: CUdeviceptr = 0,
    k_scale: CUdeviceptr = 0,
    v_cache: CUdeviceptr = 0,
    v_scale: CUdeviceptr = 0,
    k_idx_cache: CUdeviceptr = 0,
    k_idx_scale: CUdeviceptr = 0,
};

pub const Slot = struct {
    gdp_states: []GdpState,
    mqa_caches: []MqaCache,
    decode_graph: ?cuda_api.CUgraphExec = null,
    prefill_graph: ?cuda_api.CUgraphExec = null,
};

pub const Target = union(enum) {
    alloc_into: *CUdeviceptr,
    copy_at: CUdeviceptr,
    quant_fp8: *Fp8Linear,
};

pub fn resolveLayerTarget(cfg: *const config_mod.Config, l: *LayerWeights, sub: []const u8) ?Target {
    if (std.mem.endsWith(u8, sub, ".qscale_weight")) return null;

    if (std.mem.startsWith(u8, sub, "experts.")) {
        const erest = sub["experts.".len..];
        const edot = std.mem.indexOfScalar(u8, erest, '.') orelse return null;
        const e = std.fmt.parseInt(usize, erest[0..edot], 10) catch return null;
        const esub = erest[edot + 1 ..];
        const hidden_e: usize = cfg.moe.expert_hidden_dim;
        const latent: usize = cfg.moe.expert_latent_dim;
        if (std.mem.eql(u8, esub, "w1.weight")) return .{ .copy_at = l.moe.w1_codes + e * hidden_e * (latent / 2) };
        if (std.mem.eql(u8, esub, "w1.weight_scale")) return .{ .copy_at = l.moe.w1_scales + e * hidden_e * (latent / 32) };
        if (std.mem.eql(u8, esub, "w2.weight")) return .{ .copy_at = l.moe.w2_codes + e * latent * (hidden_e / 2) };
        if (std.mem.eql(u8, esub, "w2.weight_scale")) return .{ .copy_at = l.moe.w2_scales + e * latent * (hidden_e / 32) };
        return null;
    }

    if (std.mem.eql(u8, sub, "attention_norm.weight")) return .{ .alloc_into = &l.attn_norm };
    if (std.mem.eql(u8, sub, "attention_connection.reader.read_logit")) return .{ .alloc_into = &l.attn_conn.read_logit };
    if (std.mem.eql(u8, sub, "attention_connection.writer.write_logit")) return .{ .alloc_into = &l.attn_conn.write_logit };
    if (std.mem.eql(u8, sub, "attention_connection.writer.discount.retention_logit")) return .{ .alloc_into = &l.attn_conn.retention_logit };

    if (l.spec.mixer == .gdp) {
        if (std.mem.eql(u8, sub, "attention.wq.weight")) return .{ .quant_fp8 = &l.gdp.wq };
        if (std.mem.eql(u8, sub, "attention.wk.weight")) return .{ .quant_fp8 = &l.gdp.wk };
        if (std.mem.eql(u8, sub, "attention.wv.weight")) return .{ .quant_fp8 = &l.gdp.wv };
        if (std.mem.eql(u8, sub, "attention.wo_gate.weight")) return .{ .quant_fp8 = &l.gdp.wo_gate };
        if (std.mem.eql(u8, sub, "attention.wo.weight")) return .{ .quant_fp8 = &l.gdp.wo };
        if (std.mem.eql(u8, sub, "attention.w_decay.weight")) return .{ .alloc_into = &l.gdp.w_decay };
        if (std.mem.eql(u8, sub, "attention.w_beta.weight")) return .{ .alloc_into = &l.gdp.w_beta };
        if (std.mem.eql(u8, sub, "attention.q_conv1d.weight")) return .{ .alloc_into = &l.gdp.q_conv1d };
        if (std.mem.eql(u8, sub, "attention.k_conv1d.weight")) return .{ .alloc_into = &l.gdp.k_conv1d };
        if (std.mem.eql(u8, sub, "attention.v_conv1d.weight")) return .{ .alloc_into = &l.gdp.v_conv1d };
        if (std.mem.eql(u8, sub, "attention.decay.A_log")) return .{ .alloc_into = &l.gdp.a_log };
        if (std.mem.eql(u8, sub, "attention.decay.dt_bias")) return .{ .alloc_into = &l.gdp.dt_bias };
        if (std.mem.eql(u8, sub, "attention.o_norm.weight")) return .{ .alloc_into = &l.gdp.o_norm };
    } else if (l.spec.mixer == .sparse_mqa) {
        if (std.mem.eql(u8, sub, "attention.wq.weight")) return .{ .quant_fp8 = &l.mqa.wq };
        if (std.mem.eql(u8, sub, "attention.wk.weight")) return .{ .quant_fp8 = &l.mqa.wk };
        if (std.mem.eql(u8, sub, "attention.wv.weight")) return .{ .quant_fp8 = &l.mqa.wv };
        if (std.mem.eql(u8, sub, "attention.wo.weight")) return .{ .quant_fp8 = &l.mqa.wo };
        if (std.mem.eql(u8, sub, "attention.indexer.q_input_norm.weight")) return .{ .alloc_into = &l.mqa.idx_q_norm_w };
        if (std.mem.eql(u8, sub, "attention.indexer.q_input_norm.bias")) return .{ .alloc_into = &l.mqa.idx_q_norm_b };
        if (std.mem.eql(u8, sub, "attention.indexer.wq_b.weight")) return .{ .quant_fp8 = &l.mqa.idx_wq_b };
        if (std.mem.eql(u8, sub, "attention.indexer.wk.weight")) return .{ .alloc_into = &l.mqa.idx_wk };
        if (std.mem.eql(u8, sub, "attention.indexer.k_norm.weight")) return .{ .alloc_into = &l.mqa.idx_k_norm_w };
        if (std.mem.eql(u8, sub, "attention.indexer.k_norm.bias")) return .{ .alloc_into = &l.mqa.idx_k_norm_b };
        if (std.mem.eql(u8, sub, "attention.indexer.weights_proj.weight")) return .{ .alloc_into = &l.mqa.idx_weights_proj };
    }

    if (std.mem.eql(u8, sub, "ffn_norm.weight")) return .{ .alloc_into = &l.ffn_norm };
    if (std.mem.eql(u8, sub, "ffn_connection.reader.read_logit")) return .{ .alloc_into = &l.ffn_conn.read_logit };
    if (std.mem.eql(u8, sub, "ffn_connection.writer.write_logit")) return .{ .alloc_into = &l.ffn_conn.write_logit };
    if (std.mem.eql(u8, sub, "ffn_connection.writer.discount.retention_logit")) return .{ .alloc_into = &l.ffn_conn.retention_logit };

    if (l.spec.ffn == .dense_ffn) {
        if (std.mem.eql(u8, sub, "ffn.ffn.w1.weight")) return .{ .quant_fp8 = &l.dense_ffn.w1 };
        if (std.mem.eql(u8, sub, "ffn.ffn.w2.weight")) return .{ .quant_fp8 = &l.dense_ffn.w2 };
    } else if (l.spec.ffn == .moe) {
        if (std.mem.eql(u8, sub, "shortcut_moe_reader.read_logit")) return .{ .alloc_into = &l.moe.shortcut_read_logit };
        if (std.mem.eql(u8, sub, "shortcut_moe_pre_norm.weight")) return .{ .alloc_into = &l.moe.shortcut_pre_norm };
        if (std.mem.eql(u8, sub, "gate.weight")) return .{ .alloc_into = &l.moe.gate };
        if (std.mem.eql(u8, sub, "router_biases")) return .{ .alloc_into = &l.moe.router_biases };
        if (std.mem.eql(u8, sub, "routed_expert_down_proj.weight")) return .{ .quant_fp8 = &l.moe.down_proj };
        if (std.mem.eql(u8, sub, "routed_expert_norm.weight")) return .{ .alloc_into = &l.moe.expert_norm };
        if (std.mem.eql(u8, sub, "routed_expert_up_proj.weight")) return .{ .quant_fp8 = &l.moe.up_proj };
        if (std.mem.eql(u8, sub, "shared_experts.w1.weight")) return .{ .quant_fp8 = &l.moe.shared_w1 };
        if (std.mem.eql(u8, sub, "shared_experts.w2.weight")) return .{ .quant_fp8 = &l.moe.shared_w2 };
    }
    return null;
}

fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

pub fn sampleBf16Logits(raw: []const u16, temperature: f32, top_p: f32, rng: *std.Random.DefaultPrng) u32 {
    const K = 64;
    var vals: [K]f32 = @splat(-1e30);
    var ids: [K]u32 = @splat(0);
    for (raw, 0..) |b, i| {
        const v = bf16ToF32(b);
        if (v > vals[K - 1]) {
            var p: usize = K - 1;
            while (p > 0 and v > vals[p - 1]) : (p -= 1) {
                vals[p] = vals[p - 1];
                ids[p] = ids[p - 1];
            }
            vals[p] = v;
            ids[p] = @intCast(i);
        }
    }
    const max_v = vals[0];
    const inv_t = 1.0 / @max(temperature, 1e-5);
    var probs: [K]f32 = undefined;
    var sum: f32 = 0.0;
    for (0..K) |i| {
        const p = @exp((vals[i] - max_v) * inv_t);
        probs[i] = p;
        sum += p;
    }
    if (sum <= 0.0) return ids[0];
    for (0..K) |i| probs[i] /= sum;

    const clamped_p = std.math.clamp(top_p, 0.01, 1.0);
    var cum: f32 = 0.0;
    var cutoff: usize = K;
    for (0..K) |i| {
        cum += probs[i];
        if (cum >= clamped_p) {
            cutoff = i + 1;
            break;
        }
    }
    var sub_sum: f32 = 0.0;
    for (0..cutoff) |i| sub_sum += probs[i];
    const r = rng.random().float(f32) * sub_sum;
    var acc: f32 = 0.0;
    for (0..cutoff) |i| {
        acc += probs[i];
        if (r <= acc) return ids[i];
    }
    return ids[cutoff - 1];
}

pub fn allocRuntimeBuffers(self: anytype) !void {
    const cfg = &self.cfg;
    const q_dim: usize = cfg.gdp.n_qk_heads * cfg.gdp.qk_head_dim;
    const k_dim: usize = q_dim * cfg.gdp.num_householder;
    const v_dim: usize = cfg.gdp.n_v_heads * cfg.gdp.v_head_dim * cfg.gdp.num_householder;
    const o_dim: usize = cfg.gdp.n_v_heads * cfg.gdp.v_head_dim;
    const dim: usize = cfg.dim;
    const E: usize = cfg.moe.num_experts;
    const hidden_e: usize = cfg.moe.expert_hidden_dim;
    const latent: usize = cfg.moe.expert_latent_dim;

    for (self.slots) |*sl| {
        for (sl.gdp_states) |*st| {
            st.s_mat = try self.trackAlloc(@as(usize, cfg.gdp.n_qk_heads) * cfg.gdp.qk_head_dim * cfg.gdp.v_head_dim * 4);
            st.q_conv = try self.trackAlloc(q_dim * 3 * 2);
            st.k_conv = try self.trackAlloc(k_dim * 3 * 2);
            st.v_conv = try self.trackAlloc(v_dim * 3 * 2);
        }
        for (sl.mqa_caches) |*mc| {
            mc.k_cache = try self.trackAlloc(@as(usize, self.max_seq) * cfg.head_dim);
            mc.k_scale = try self.trackAlloc(@as(usize, self.max_seq) * 4);
            mc.v_cache = try self.trackAlloc(@as(usize, self.max_seq) * cfg.head_dim);
            mc.v_scale = try self.trackAlloc(@as(usize, self.max_seq) * 4);
            mc.k_idx_cache = try self.trackAlloc(@as(usize, self.max_seq) * cfg.dsa.head_dim);
            mc.k_idx_scale = try self.trackAlloc(@as(usize, self.max_seq) * 4);
        }
    }

    self.d_step_meta = try self.trackAlloc(8);
    self.streams = try self.trackAlloc(cfg.wide_residual.num_residuals * dim * 4);
    self.norm_buf = try self.trackAlloc(dim * 2);
    self.shortcut_buf = try self.trackAlloc(dim * 2);
    self.mixer_out = try self.trackAlloc(dim * 2);
    self.ffn_in = try self.trackAlloc(dim * 2);
    self.ffn_out = try self.trackAlloc(dim * 2);
    self.shared_out = try self.trackAlloc(dim * 2);
    self.routed_out = try self.trackAlloc(dim * 2);
    self.dense_inter = try self.trackAlloc(@as(usize, cfg.hidden_dim) * 2);
    self.gdp_q = try self.trackAlloc(q_dim * 2);
    self.gdp_k = try self.trackAlloc(k_dim * 2);
    self.gdp_v = try self.trackAlloc(v_dim * 2);
    self.gdp_q_c = try self.trackAlloc(q_dim * 2);
    self.gdp_k_c = try self.trackAlloc(k_dim * 2);
    self.gdp_v_c = try self.trackAlloc(v_dim * 2);
    self.gdp_gate = try self.trackAlloc(o_dim * 2);
    self.gdp_decay_logit = try self.trackAlloc(cfg.gdp.n_v_heads * 2);
    self.gdp_beta_logit = try self.trackAlloc(cfg.gdp.n_v_heads * cfg.gdp.num_householder * 2);
    self.gdp_g = try self.trackAlloc(cfg.gdp.n_v_heads * 4);
    self.gdp_out = try self.trackAlloc(o_dim * 2);
    self.gdp_norm_out = try self.trackAlloc(o_dim * 2);
    self.mqa_q = try self.trackAlloc(@as(usize, cfg.n_heads) * cfg.head_dim * 2);
    self.mqa_k = try self.trackAlloc(@as(usize, cfg.head_dim) * 2);
    self.mqa_v = try self.trackAlloc(@as(usize, cfg.head_dim) * 2);
    self.mqa_out = try self.trackAlloc(@as(usize, cfg.n_heads) * cfg.head_dim * 2);
    self.idx_k_raw = try self.trackAlloc(@as(usize, cfg.dsa.head_dim) * 2);
    self.idx_k = try self.trackAlloc(@as(usize, cfg.dsa.head_dim) * 2);
    self.router_logits = try self.trackAlloc(E * 4);
    self.top_ids = try self.trackAlloc(16 * 4);
    self.top_weights = try self.trackAlloc(16 * 4);
    self.latent_in = try self.trackAlloc(latent * 2);
    self.moe_inter = try self.trackAlloc(@as(usize, cfg.moe.num_experts_per_tok) * hidden_e * 2);
    self.latent_out = try self.trackAlloc(latent * 2);
    self.latent_norm = try self.trackAlloc(latent * 2);
    self.logits_buf = try self.trackAlloc(@as(usize, cfg.vocab_size) * 2);
    self.argmax_buf = try self.trackAlloc(4);
}

pub fn loadShards(eng: anytype, io: std.Io, dir: []const u8) !void {
    const idx_path = try std.fs.path.join(eng.a, &.{ dir, "consolidated.safetensors.index.json" });
    defer eng.a.free(idx_path);
    const idx_text = try std.Io.Dir.cwd().readFileAlloc(io, idx_path, eng.a, .limited(64 << 20));
    defer eng.a.free(idx_text);

    const parsed = try std.json.parseFromSlice(std.json.Value, eng.a, idx_text, .{});
    defer parsed.deinit();
    const wm = parsed.value.object.get("weight_map").?.object;

    var shard_set: std.StringHashMapUnmanaged(void) = .empty;
    defer shard_set.deinit(eng.a);
    var it = wm.iterator();
    while (it.next()) |e| {
        if (e.value_ptr.* == .string) try shard_set.put(eng.a, e.value_ptr.string, {});
    }

    var stage: []u8 = &.{};
    defer if (stage.len > 0) eng.a.free(stage);
    var gpu_stage: CUdeviceptr = 0;
    var gpu_stage_cap: usize = 0;
    defer if (gpu_stage != 0) eng.cuda.free(gpu_stage);

    var sit = shard_set.keyIterator();
    while (sit.next()) |shard_name_ptr| {
        const spath = try std.fs.path.join(eng.a, &.{ dir, shard_name_ptr.* });
        defer eng.a.free(spath);

        const file = try std.Io.Dir.cwd().openFile(io, spath, .{});
        defer file.close(io);

        var hdr_len_bytes: [8]u8 = undefined;
        if (try file.readPositionalAll(io, &hdr_len_bytes, 0) != 8) return error.BadSafetensors;
        const hdr_len: usize = @intCast(std.mem.readInt(u64, &hdr_len_bytes, .little));
        const hdr_buf = try eng.a.alloc(u8, hdr_len);
        defer eng.a.free(hdr_buf);
        if (try file.readPositionalAll(io, hdr_buf, 8) != hdr_len) return error.BadSafetensors;

        const data_base: u64 = 8 + hdr_len;
        const hdr_parsed = try std.json.parseFromSlice(std.json.Value, eng.a, hdr_buf, .{});
        defer hdr_parsed.deinit();

        var hit = hdr_parsed.value.object.iterator();
        while (hit.next()) |entry| {
            const name = entry.key_ptr.*;
            if (std.mem.eql(u8, name, "__metadata__")) continue;
            const dest = eng.resolveTarget(name) orelse continue;

            const obj = entry.value_ptr.object;
            const offs = obj.get("data_offsets").?.array.items;
            const off0: u64 = @intCast(offs[0].integer);
            const off1: u64 = @intCast(offs[1].integer);
            const nbytes: usize = @intCast(off1 - off0);

            if (stage.len < nbytes) {
                if (stage.len > 0) eng.a.free(stage);
                stage = try eng.a.alloc(u8, nbytes);
            }
            if (try file.readPositionalAll(io, stage[0..nbytes], data_base + off0) != nbytes) {
                return error.ShortRead;
            }

            switch (dest) {
                .alloc_into => |slot_ptr| {
                    const gpu = try eng.trackAlloc(nbytes);
                    try eng.cuda.htod(gpu, stage[0..nbytes]);
                    slot_ptr.* = gpu;
                },
                .copy_at => |dst_ptr| try eng.cuda.htod(dst_ptr, stage[0..nbytes]),
                .quant_fp8 => |lin_ptr| {
                    const shape = obj.get("shape").?.array.items;
                    const N: i32 = @intCast(shape[0].integer);
                    const K: i32 = @intCast(shape[1].integer);
                    if (gpu_stage_cap < nbytes) {
                        if (gpu_stage != 0) eng.cuda.free(gpu_stage);
                        gpu_stage = try eng.cuda.alloc(nbytes);
                        gpu_stage_cap = nbytes;
                    }
                    try eng.cuda.htod(gpu_stage, stage[0..nbytes]);
                    lin_ptr.w = try eng.trackAlloc(@as(usize, @intCast(N)) * @as(usize, @intCast(K)));
                    lin_ptr.scale = try eng.trackAlloc(@as(usize, @intCast(N)) * 4);
                    var p_src = gpu_stage;
                    var p_dst = lin_ptr.w;
                    var p_sc = lin_ptr.scale;
                    var pn = N;
                    var pk = K;
                    var args = [_]?*anyopaque{ &p_src, &p_dst, &p_sc, &pn, &pk };
                    try eng.cuda.launch(eng.k.quantize_bf16_to_fp8, .{ @intCast(N), 1, 1 }, .{ 256, 1, 1 }, 0, &args);
                    try eng.cuda.sync();
                },
            }
        }
    }
}
