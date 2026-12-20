//! Mistral 5 CUDA runtime buffer allocation and consolidated safetensors shard loader (MXFP4 + EXL3 + MTP3).
const std = @import("std");
const config_mod = @import("config.zig");
const weights_mod = @import("weights.zig");
const mtp_mod = @import("mtp.zig");
const cuda_api = @import("cuda_api.zig");
const types = @import("cuda_types.zig");
const CUdeviceptr = cuda_api.CUdeviceptr;

pub fn allocExpertStorage(eng: anytype) !void {
    const cfg = &eng.cfg;
    const E: usize = cfg.moe.num_experts;
    const hidden_e: usize = cfg.moe.expert_hidden_dim;
    const latent: usize = cfg.moe.expert_latent_dim;
    for (eng.layers) |*l| {
        if (l.spec.ffn == .moe) try allocMoeWeights(eng, &l.moe, E, hidden_e, latent);
    }
    if (eng.mtp.enabled and cfg.mtp != null and cfg.mtp.?.is_moe) {
        try allocMoeWeights(eng, &eng.mtp.moe, E, hidden_e, latent);
    }
}

fn allocMoeWeights(eng: anytype, moe: *types.MoeWeights, E: usize, hidden_e: usize, latent: usize) !void {
    if (eng.expert_format == .exl3_tiered) {
        moe.exl3.host_w1_ptrs = try eng.a.alloc(u64, E);
        @memset(moe.exl3.host_w1_ptrs, 0);
        moe.exl3.host_w1_k2 = try eng.a.alloc(i32, E);
        @memset(moe.exl3.host_w1_k2, 0);
        moe.exl3.host_w2_ptrs = try eng.a.alloc(u64, E);
        @memset(moe.exl3.host_w2_ptrs, 0);
        moe.exl3.host_w2_k2 = try eng.a.alloc(i32, E);
        @memset(moe.exl3.host_w2_k2, 0);
        moe.exl3.w1_trellis_ptrs = try eng.trackAlloc(E * 8);
        moe.exl3.w1_k2 = try eng.trackAlloc(E * 4);
        moe.exl3.w1_suh = try eng.trackAlloc(E * latent * 2);
        moe.exl3.w1_svh = try eng.trackAlloc(E * hidden_e * 2);
        moe.exl3.w2_trellis_ptrs = try eng.trackAlloc(E * 8);
        moe.exl3.w2_k2 = try eng.trackAlloc(E * 4);
        moe.exl3.w2_suh = try eng.trackAlloc(E * hidden_e * 2);
        moe.exl3.w2_svh = try eng.trackAlloc(E * latent * 2);
        return;
    }
    moe.w1_codes = try eng.trackAlloc(E * hidden_e * (latent / 2));
    moe.w1_scales = try eng.trackAlloc(E * hidden_e * (latent / 32));
    moe.w2_codes = try eng.trackAlloc(E * latent * (hidden_e / 2));
    moe.w2_scales = try eng.trackAlloc(E * latent * (hidden_e / 32));
}

pub fn finalizeExl3Tables(eng: anytype) !void {
    if (eng.expert_format != .exl3_tiered) return;
    for (eng.layers) |*l| {
        if (l.spec.ffn == .moe) try validateAndUploadExl3Table(eng, &l.moe);
    }
    if (eng.mtp.enabled and eng.cfg.mtp != null and eng.cfg.mtp.?.is_moe) {
        try validateAndUploadExl3Table(eng, &eng.mtp.moe);
    }
}

/// Validates PACK_CONTRACT §3.1 invariant (`router_biases[e] <= -1e20f` whenever `k2 == 0`).
pub fn validatePrunedExperts(w1_k2: []const i32, w2_k2: []const i32, biases: []const f32) !void {
    if (w1_k2.len != w2_k2.len) return error.BadPrunedExpertTable;
    for (w1_k2, w2_k2, 0..) |k1, k2, e| {
        if (k1 == 0 or k2 == 0) {
            if (k1 != 0 or k2 != 0) return error.HalfPrunedExpert;
            if (e >= biases.len or biases[e] > -1.0e20) return error.UnmaskedPrunedExpert;
        }
    }
}

fn validateAndUploadExl3Table(eng: anytype, moe: *types.MoeWeights) !void {
    const t = &moe.exl3;
    try validatePrunedExperts(t.host_w1_k2, t.host_w2_k2, moe.host_router_biases);
    try eng.cuda.htod(t.w1_trellis_ptrs, std.mem.sliceAsBytes(t.host_w1_ptrs));
    try eng.cuda.htod(t.w1_k2, std.mem.sliceAsBytes(t.host_w1_k2));
    try eng.cuda.htod(t.w2_trellis_ptrs, std.mem.sliceAsBytes(t.host_w2_ptrs));
    try eng.cuda.htod(t.w2_k2, std.mem.sliceAsBytes(t.host_w2_k2));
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
    const s_bytes: usize = @as(usize, cfg.gdp.n_qk_heads) * cfg.gdp.qk_head_dim * cfg.gdp.v_head_dim * 4;
    const snap_slots: usize = if (self.mtp.enabled) mtp_mod.max_mtp_depth + 1 else 0;

    for (self.slots) |*sl| {
        for (sl.gdp_states) |*st| {
            st.s_mat = try self.trackAlloc(s_bytes);
            st.q_conv = try self.trackAlloc(q_dim * 3 * 2);
            st.k_conv = try self.trackAlloc(k_dim * 3 * 2);
            st.v_conv = try self.trackAlloc(v_dim * 3 * 2);
            if (snap_slots > 0) {
                st.rollback.s_mat_snaps = try self.trackAlloc(snap_slots * s_bytes);
                st.rollback.q_conv_snaps = try self.trackAlloc(snap_slots * q_dim * 3 * 2);
                st.rollback.k_conv_snaps = try self.trackAlloc(snap_slots * k_dim * 3 * 2);
                st.rollback.v_conv_snaps = try self.trackAlloc(snap_slots * v_dim * 3 * 2);
            }
        }
        for (sl.mqa_caches) |*mc| {
            try allocMqaCache(self, mc, self.max_seq, cfg.head_dim, cfg.dsa.head_dim);
        }
        if (self.mtp.enabled) {
            try allocMqaCache(self, &sl.mtp_mqa_cache, self.max_seq, cfg.head_dim, cfg.dsa.head_dim);
        }
    }

    self.d_step_meta = try self.trackAlloc(16);
    self.vision_override = try self.trackAlloc(dim * 2);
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
    self.idx_q_norm = try self.trackAlloc(dim * 2);
    self.idx_q = try self.trackAlloc(@as(usize, cfg.dsa.n_heads) * cfg.dsa.head_dim * 2);
    self.idx_weights = try self.trackAlloc(@as(usize, cfg.dsa.n_heads) * 4);
    self.idx_k_raw = try self.trackAlloc(@as(usize, cfg.dsa.head_dim) * 2);
    self.idx_k = try self.trackAlloc(@as(usize, cfg.dsa.head_dim) * 2);
    self.idx_scores = try self.trackAlloc(@as(usize, self.max_seq) * 4);
    self.topk_indices_buf = try self.trackAlloc(@as(usize, cfg.dsa.topk) * 4);
    self.router_logits = try self.trackAlloc(E * 4);
    self.top_ids = try self.trackAlloc(16 * 4);
    self.top_weights = try self.trackAlloc(16 * 4);
    self.latent_in = try self.trackAlloc(latent * 2);
    const max_dense_k: usize = @max(@max(@as(usize, cfg.hidden_dim), dim * 2), o_dim);
    self.exl3_dense_xh = try self.trackAlloc(max_dense_k * 2);
    self.exl3_dense_counters = try self.trackAlloc(256 * 4);
    try self.cuda.zero(self.exl3_dense_counters, 256 * 4);
    self.exl3_rot_in = try self.trackAlloc(@as(usize, cfg.moe.num_experts_per_tok) * latent * 2);
    self.moe_inter = try self.trackAlloc(@as(usize, cfg.moe.num_experts_per_tok) * hidden_e * 2);
    self.exl3_inter_rot = try self.trackAlloc(@as(usize, cfg.moe.num_experts_per_tok) * hidden_e * 2);
    self.latent_out = try self.trackAlloc(latent * 2);
    self.latent_norm = try self.trackAlloc(latent * 2);
    self.mtp_embed_buf = try self.trackAlloc(dim * 2);
    self.mtp_hidden_buf = try self.trackAlloc(dim * 2);
    self.mtp_concat_buf = try self.trackAlloc(dim * 4);
    self.logits_f32_buf = try self.trackAlloc(@as(usize, cfg.vocab_size) * 4);
    self.argmax_buf = try self.trackAlloc(4);
}

fn allocMqaCache(self: anytype, mc: *types.MqaCache, max_seq: u32, head_dim: u32, idx_dim: u32) !void {
    mc.k_cache = try self.trackAlloc(@as(usize, max_seq) * head_dim);
    mc.k_scale = try self.trackAlloc(@as(usize, max_seq) * 4);
    mc.v_cache = try self.trackAlloc(@as(usize, max_seq) * head_dim);
    mc.v_scale = try self.trackAlloc(@as(usize, max_seq) * 4);
    mc.k_idx_cache = try self.trackAlloc(@as(usize, max_seq) * idx_dim);
    mc.k_idx_scale = try self.trackAlloc(@as(usize, max_seq) * 4);
}

pub fn loadShards(eng: anytype, io: std.Io, dir: []const u8) !void {
    const idx_text = try weights_mod.Index.loadIndexText(io, eng.a, dir);
    defer eng.a.free(idx_text);

    const parsed = try std.json.parseFromSlice(std.json.Value, eng.a, idx_text, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.BadSafetensors;
    const wm_val = parsed.value.object.get("weight_map") orelse return error.BadSafetensors;
    if (wm_val != .object) return error.BadSafetensors;
    const wm = wm_val.object;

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
        if (hdr_parsed.value != .object) return error.BadSafetensors;

        var hit = hdr_parsed.value.object.iterator();
        while (hit.next()) |entry| {
            const name = entry.key_ptr.*;
            if (std.mem.eql(u8, name, "__metadata__")) continue;
            const dest = eng.resolveTarget(name) orelse continue;
            if (entry.value_ptr.* != .object) return error.BadSafetensors;
            const obj = entry.value_ptr.object;
            const offs_v = obj.get("data_offsets") orelse return error.BadSafetensors;
            if (offs_v != .array or offs_v.array.items.len < 2) return error.BadSafetensors;
            if (offs_v.array.items[0] != .integer or offs_v.array.items[1] != .integer) return error.BadSafetensors;
            const raw0 = offs_v.array.items[0].integer;
            const raw1 = offs_v.array.items[1].integer;
            if (raw0 < 0 or raw1 < raw0) return error.BadSafetensors;
            const off0: u64 = @intCast(raw0);
            const off1: u64 = @intCast(raw1);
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
                .router_biases => |moe| {
                    const gpu = try eng.trackAlloc(nbytes);
                    try eng.cuda.htod(gpu, stage[0..nbytes]);
                    moe.router_biases = gpu;
                    const dtype = if (obj.get("dtype")) |dv| (if (dv == .string) dv.string else "F32") else "F32";
                    try copyRouterBiasesToHost(eng.a, moe, stage[0..nbytes], dtype);
                },
                .quant_fp8 => |lin_ptr| {
                    const shape_v = obj.get("shape") orelse return error.BadSafetensors;
                    if (shape_v != .array or shape_v.array.items.len < 2) return error.BadSafetensors;
                    if (shape_v.array.items[0] != .integer or shape_v.array.items[1] != .integer) return error.BadSafetensors;
                    const s0 = shape_v.array.items[0].integer;
                    const s1 = shape_v.array.items[1].integer;
                    if (s0 <= 0 or s1 <= 0) return error.BadSafetensors;
                    const N: i32 = @intCast(s0);
                    const K: i32 = @intCast(s1);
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
                .exl3_linear => |ex| {
                    const gpu = try eng.trackAlloc(nbytes);
                    try eng.cuda.htod(gpu, stage[0..nbytes]);
                    switch (ex.kind) {
                        .trellis => {
                            const shape_v = obj.get("shape") orelse return error.BadSafetensors;
                            if (shape_v != .array or shape_v.array.items.len != 3) return error.BadSafetensors;
                            const last_dim = shape_v.array.items[2];
                            if (last_dim != .integer or last_dim.integer <= 0 or @mod(last_dim.integer, 8) != 0) {
                                return error.BadSafetensors;
                            }
                            const k2_val = @divExact(last_dim.integer, 8);
                            if (k2_val < 2 or k2_val > 16) return error.UnsupportedExl3K2;
                            ex.lin.exl3_trellis = gpu;
                            ex.lin.exl3_k2 = @intCast(k2_val);
                        },
                        .suh => ex.lin.exl3_suh = gpu,
                        .svh => ex.lin.exl3_svh = gpu,
                    }
                },
                .exl3_expert => |ex| {
                    const hidden_e: usize = eng.cfg.moe.expert_hidden_dim;
                    const latent: usize = eng.cfg.moe.expert_latent_dim;
                    const t = &ex.moe.exl3;
                    switch (ex.kind) {
                        .trellis => {
                            const n_rows = if (ex.is_w2) latent else hidden_e;
                            const k_cols = if (ex.is_w2) hidden_e else latent;
                            const k2 = try weights_mod.inferExl3K2(n_rows, k_cols, nbytes);
                            const gpu = try eng.trackAlloc(nbytes);
                            try eng.cuda.htod(gpu, stage[0..nbytes]);
                            if (ex.is_w2) {
                                t.host_w2_ptrs[ex.expert] = gpu;
                                t.host_w2_k2[ex.expert] = k2;
                            } else {
                                t.host_w1_ptrs[ex.expert] = gpu;
                                t.host_w1_k2[ex.expert] = k2;
                            }
                        },
                        .suh => {
                            const stride = if (ex.is_w2) hidden_e * 2 else latent * 2;
                            const base = if (ex.is_w2) t.w2_suh else t.w1_suh;
                            try eng.cuda.htod(base + ex.expert * stride, stage[0..nbytes]);
                        },
                        .svh => {
                            const stride = if (ex.is_w2) latent * 2 else hidden_e * 2;
                            const base = if (ex.is_w2) t.w2_svh else t.w1_svh;
                            try eng.cuda.htod(base + ex.expert * stride, stage[0..nbytes]);
                        },
                    }
                },
            }
        }
    }
    try finalizeExl3Tables(eng);
}

fn copyRouterBiasesToHost(a: std.mem.Allocator, moe: *types.MoeWeights, raw: []const u8, dtype: []const u8) !void {
    if (moe.host_router_biases.len > 0) a.free(moe.host_router_biases);
    if (std.mem.eql(u8, dtype, "F32")) {
        if (raw.len % 4 != 0) return error.BadSafetensors;
        const count = raw.len / 4;
        const out = try a.alloc(f32, count);
        for (0..count) |i| {
            out[i] = @bitCast(std.mem.readInt(u32, raw[i * 4 ..][0..4], .little));
        }
        moe.host_router_biases = out;
    } else if (std.mem.eql(u8, dtype, "BF16")) {
        if (raw.len % 2 != 0) return error.BadSafetensors;
        const count = raw.len / 2;
        const out = try a.alloc(f32, count);
        for (0..count) |i| {
            const bits = @as(u32, std.mem.readInt(u16, raw[i * 2 ..][0..2], .little)) << 16;
            out[i] = @bitCast(bits);
        }
        moe.host_router_biases = out;
    } else {
        return error.BadSafetensors;
    }
}

test "mistral5 cuda_loader: pruned expert K2==0 router_biases invariant" {
    const ok_w1 = [_]i32{ 4, 0, 3 };
    const ok_w2 = [_]i32{ 4, 0, 4 };
    const masked = [_]f32{ 0.1, -1.0e30, -0.2 };
    try validatePrunedExperts(&ok_w1, &ok_w2, &masked);

    const unmasked = [_]f32{ 0.1, 0.0, -0.2 };
    try std.testing.expectError(error.UnmaskedPrunedExpert, validatePrunedExperts(&ok_w1, &ok_w2, &unmasked));

    const half_w2 = [_]i32{ 4, 4, 4 };
    try std.testing.expectError(error.HalfPrunedExpert, validatePrunedExperts(&ok_w1, &half_w2, &masked));
}
