//! Mistral 5 NemoChonk (Nano 95B-A7B & Flash 422B-A24B) configuration and hybrid block planner.
const std = @import("std");
const Allocator = std.mem.Allocator;

pub const MixerKind = enum {
    gdp, // M: Gated DeltaProduct (Householder-3 linear attention)
    dsa, // *: Sparse/Dense MQA (NoPE, FP8 KV cache)
};

pub const FfnKind = enum {
    none,
    dense, // -: Clamped squared-ReLU dense FFN (stored at sublayer mixer_sub + 1)
    moe,   // E: Shortcut latent MXFP4 MoE (stored at sublayer mixer_sub!)
};

pub const RouterBiasSpace = enum {
    score, // Nano: topk on sigmoid(logit) + bias
    logit, // Flash: topk on logit + bias
};

pub const BlockSpec = struct {
    block_idx: usize,
    mixer_sub_idx: usize,
    ffn_sub_idx: usize, // mixer_sub_idx for MoE, mixer_sub_idx + 1 for dense
    mixer: MixerKind,
    ffn: FfnKind,
    gdp_idx: usize, // index into GDP state pool (valid if mixer == .gdp)
    dsa_idx: usize, // index into DSA KV cache pool (valid if mixer == .dsa)
    moe_idx: usize, // index into MoE layer pool (valid if ffn == .moe)
};

pub const ModelConfig = struct {
    dim: usize,
    n_sublayers: usize,
    head_dim: usize,
    hidden_dim: usize,
    n_heads: usize,
    n_kv_heads: usize,
    norm_eps: f32,
    vocab_size: usize,
    clamp_scale: f32,

    // Wide residual
    num_residuals: usize,
    max_forget: f32,

    // GDP
    gdp_n_qk_heads: usize,
    gdp_n_v_heads: usize,
    gdp_qk_head_dim: usize,
    gdp_v_head_dim: usize,
    gdp_conv_kernel: usize,
    gdp_num_householder: usize,
    gdp_has_decay_lb: bool,
    gdp_decay_lb: f32,

    // DSA
    dsa_topk: usize,
    dsa_n_heads: usize,
    dsa_head_dim: usize,
    dsa_norm_eps: f32,

    // MoE
    moe_num_experts: usize,
    moe_topk: usize,
    moe_routed_scale: f32,
    moe_expert_hidden_dim: usize,
    moe_num_shared: usize,
    moe_latent_dim: usize,
    moe_shortcut_pos1: bool,
    moe_bias_space: RouterBiasSpace,

    // MTP
    has_mtp: bool,
    mtp_depth: usize,
    mtp_shortcut_moe: bool,

    // Derived block plan
    blocks: []BlockSpec,
    num_gdp_layers: usize,
    num_dsa_layers: usize,
    num_moe_layers: usize,

    pub fn deinit(self: *ModelConfig, gpa: Allocator) void {
        gpa.free(self.blocks);
        self.* = undefined;
    }

    pub fn loadFromDir(gpa: Allocator, model_dir: []const u8) !ModelConfig {
        const path = try std.fs.path.join(gpa, &.{ model_dir, "params.json" });
        defer gpa.free(path);
        const bytes = try readFileAlloc(gpa, path);
        defer gpa.free(bytes);

        const parsed = try std.json.parseFromSlice(std.json.Value, gpa, bytes, .{});
        defer parsed.deinit();
        const root = parsed.value.object;

        const pat = root.get("hybrid_layer_pattern").?.string;
        const gdp = root.get("gdp").?.object;
        const decay = gdp.get("decay").?.object;
        const dsa = root.get("dsa").?.object;
        const moe = root.get("moe").?.object;
        const res = root.get("residual").?.object;
        const wr = res.get("wide_residual").?.object;
        const ret = wr.get("retention").?.object;

        var has_lb = false;
        var lb_val: f32 = 0.0;
        if (decay.get("lower_bound")) |v| {
            switch (v) {
                .float => |f| {
                    has_lb = true;
                    lb_val = @floatCast(f);
                },
                .integer => |iv| {
                    has_lb = true;
                    lb_val = @floatFromInt(iv);
                },
                else => {},
            }
        }

        const bias_str = moe.get("router_bias_space").?.string;
        const bias_space: RouterBiasSpace = if (std.mem.eql(u8, bias_str, "logit")) .logit else .score;

        var has_mtp = false;
        var mtp_depth: usize = 0;
        var mtp_shortcut_moe = false;
        if (root.get("mtp")) |mv| {
            if (mv == .object) {
                has_mtp = true;
                mtp_depth = getUsize(mv.object, "depth", 3);
                if (mv.object.get("shortcut_moe")) |sm| {
                    if (sm == .bool) mtp_shortcut_moe = sm.bool;
                }
            }
        }

        // Parse hybrid_layer_pattern into BlockSpec[]
        var blocks: std.ArrayListUnmanaged(BlockSpec) = .empty;
        errdefer blocks.deinit(gpa);
        var gdp_count: usize = 0;
        var dsa_count: usize = 0;
        var moe_count: usize = 0;

        for (pat, 0..) |ch, sub_idx| {
            if (ch == 'M' or ch == '*') {
                const mixer: MixerKind = if (ch == 'M') .gdp else .dsa;
                const g_idx = if (mixer == .gdp) gdp_count else 0;
                const d_idx = if (mixer == .dsa) dsa_count else 0;
                if (mixer == .gdp) gdp_count += 1 else dsa_count += 1;
                try blocks.append(gpa, .{
                    .block_idx = blocks.items.len,
                    .mixer_sub_idx = sub_idx,
                    .ffn_sub_idx = sub_idx,
                    .mixer = mixer,
                    .ffn = .none,
                    .gdp_idx = g_idx,
                    .dsa_idx = d_idx,
                    .moe_idx = 0,
                });
            } else if (ch == '-') {
                var last = &blocks.items[blocks.items.len - 1];
                last.ffn = .dense;
                last.ffn_sub_idx = sub_idx;
            } else if (ch == 'E') {
                var last = &blocks.items[blocks.items.len - 1];
                last.ffn = .moe;
                // MoE weights live under mixer_sub_idx in the consolidated checkpoint!
                last.ffn_sub_idx = last.mixer_sub_idx;
                last.moe_idx = moe_count;
                moe_count += 1;
            } else {
                return error.InvalidHybridPattern;
            }
        }

        return .{
            .dim = getUsize(root, "dim", 3072),
            .n_sublayers = pat.len,
            .head_dim = getUsize(root, "head_dim", 256),
            .hidden_dim = getUsize(root, "hidden_dim", 12288),
            .n_heads = getUsize(root, "n_heads", 16),
            .n_kv_heads = getUsize(root, "n_kv_heads", 1),
            .norm_eps = getF32(root, "norm_eps", 1e-5),
            .vocab_size = getUsize(root, "vocab_size", 262144),
            .clamp_scale = getF32(root, "squared_relu_tanh_clamp_scale", 16.0),
            .num_residuals = getUsize(wr, "num_residuals", 3),
            .max_forget = getF32(ret, "max_forget", 0.1),
            .gdp_n_qk_heads = getUsize(gdp, "n_qk_heads", 24),
            .gdp_n_v_heads = getUsize(gdp, "n_v_heads", 24),
            .gdp_qk_head_dim = getUsize(gdp, "qk_head_dim", 128),
            .gdp_v_head_dim = getUsize(gdp, "v_head_dim", 64),
            .gdp_conv_kernel = getUsize(gdp, "conv_kernel_size", 4),
            .gdp_num_householder = getUsize(gdp, "num_householder", 3),
            .gdp_has_decay_lb = has_lb,
            .gdp_decay_lb = lb_val,
            .dsa_topk = getUsize(dsa, "topk", 2048),
            .dsa_n_heads = getUsize(dsa, "n_heads", 4),
            .dsa_head_dim = getUsize(dsa, "head_dim", 128),
            .dsa_norm_eps = getF32(dsa, "norm_eps", 1e-6),
            .moe_num_experts = getUsize(moe, "num_experts", 512),
            .moe_topk = getUsize(moe, "num_experts_per_tok", 10),
            .moe_routed_scale = getF32(moe, "routed_scale", 3.16),
            .moe_expert_hidden_dim = getUsize(moe, "expert_hidden_dim", 4096),
            .moe_num_shared = getUsize(moe, "num_shared_experts", 1),
            .moe_latent_dim = getUsize(moe, "expert_latent_dim", 768),
            .moe_shortcut_pos1 = getBool(moe, "shortcut_moe_pos1", true),
            .moe_bias_space = bias_space,
            .has_mtp = has_mtp,
            .mtp_depth = mtp_depth,
            .mtp_shortcut_moe = mtp_shortcut_moe,
            .blocks = try blocks.toOwnedSlice(gpa),
            .num_gdp_layers = gdp_count,
            .num_dsa_layers = dsa_count,
            .num_moe_layers = moe_count,
        };
    }
};

fn getUsize(obj: std.json.ObjectMap, key: []const u8, default: usize) usize {
    if (obj.get(key)) |v| {
        if (v == .integer) return @intCast(v.integer);
    }
    return default;
}

fn getF32(obj: std.json.ObjectMap, key: []const u8, default: f32) f32 {
    if (obj.get(key)) |v| {
        if (v == .float) return @floatCast(v.float);
        if (v == .integer) return @floatFromInt(v.integer);
    }
    return default;
}

fn getBool(obj: std.json.ObjectMap, key: []const u8, default: bool) bool {
    if (obj.get(key)) |v| {
        if (v == .bool) return v.bool;
    }
    return default;
}

pub fn readFileAlloc(gpa: Allocator, path: []const u8) ![]u8 {
    const c_path = try gpa.dupeSentinel(u8, path, 0);
    defer gpa.free(c_path);
    const fd = std.c.open(c_path.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    if (fd < 0) return error.FileNotFound;
    defer _ = std.c.close(fd);

    const end_pos = std.c.lseek(fd, 0, std.c.SEEK.END);
    if (end_pos < 0) return error.StatFailed;
    const size: usize = @intCast(end_pos);
    const buf = try gpa.alloc(u8, size);
    errdefer gpa.free(buf);

    var off: usize = 0;
    while (off < size) {
        const n = std.c.pread(fd, buf.ptr + off, size - off, @intCast(off));
        if (n <= 0) return error.ReadFailed;
        off += @intCast(n);
    }
    return buf;
}
