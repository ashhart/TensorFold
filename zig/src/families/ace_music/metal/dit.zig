//! Metal BF16 Flow-Matching DiT + two 1024-d Qwen3.5 text encoders + AB3/Euler ODE solver for ACE-Music-V1-Flash.
const std = @import("std");
const st = @import("core").safetensors;
const gpu_mod = @import("gpu.zig");
const Gpu = gpu_mod.Gpu;
const k = @import("kernels.zig");
const ql = @import("qwen_layer.zig");
const rel = @import("../release.zig");
const flow = @import("../flow.zig");

pub const text_hidden: usize = 1024;
pub const text_inter: usize = 3584;
pub const dit_hidden: usize = 2048;
pub const dit_inter: usize = 6144;
pub const music_emb_dim: usize = 512;
pub const latent_dim: usize = rel.latent_channels;
pub const num_layers: usize = 24;
pub const max_prompt_tokens: usize = 512;
pub const max_lyric_tokens: usize = 2048;
pub const time_table_len: usize = 4096;

const TextEncoder = struct {
    embed_host: []const u16,
    embed_vocab: usize,
    norm_w: u64,
    layers: [num_layers]ql.LayerWeights,
};

pub const EncodedCondition = struct {
    prompt_h: u64,
    prompt_len: usize,
    lyric_h: u64,
    lyric_len: usize,
};

pub const DiT = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    g: *Gpu,
    file: st.File,
    shift: f32,
    prompt_enc: TextEncoder,
    lyric_enc: TextEncoder,
    layers: [num_layers]ql.LayerWeights,
    final_norm: u64,
    target_w: u64,
    target_b: u64,
    src_w: u64,
    src_b: u64,
    proj_in_w: u64,
    proj_in_b: u64,
    proj_out_wt: u64,
    proj_out_b: u64,
    flow_w: u64,
    flow_b: u64,
    prompt_proj_w: u64,
    prompt_proj_b: u64,
    lyric_proj_w: u64,
    lyric_proj_b: u64,
    t_w0: u64,
    t_b0: u64,
    t_w2: u64,
    t_b2: u64,
    mask_embed: u64,
    time_embed: u64,
    music_embed: u64,
    music_proj_w: u64,
    vocal_null: u64,
    silence_host: []const f32,
    silence_frames: usize,
    text_scratch: ql.LayerScratch,
    text_hidden_buf: u64,
    prompt_h_buf: u64,
    lyric_h_buf: u64,
    time_sin_buf: u64,
    time_mid_buf: u64,
    time_h_buf: u64,
    scratch_owner: u8 = 0,
    bb_scratch: ?ql.LayerScratch = null,
    bb_cap_rows: usize = 0,
    bb_cap_audio: usize = 0,
    packed_buf: u64 = 0,
    audio_4d_buf: u64 = 0,
    src_bf16_buf: u64 = 0,
    src_emb_buf: u64 = 0,
    val_bf16_buf: u64 = 0,
    audio_dyn_buf: u64 = 0,
    music_ids_buf: u64 = 0,
    music_raw_buf: u64 = 0,
    music_h_buf: u64 = 0,
    mask_ids_buf: u64 = 0,
    time_ids_buf: u64 = 0,
    depatch_buf: u64 = 0,
    vel_bf16_buf: u64 = 0,

    pub fn load(gpa: std.mem.Allocator, io: std.Io, g: *Gpu, dir: []const u8, meta: *const rel.Release) !*DiT {
        const self = try gpa.create(DiT);
        errdefer gpa.destroy(self);
        const prev_owner = g.own(self);
        defer _ = g.own(prev_owner);
        errdefer g.release(self);

        const path = try std.fs.path.join(gpa, &.{ dir, "dit", "weights.safetensors" });
        defer gpa.free(path);
        var file = try st.File.open(gpa, io, path);
        errdefer file.close(io);

        self.* = .{
            .gpa = gpa,
            .io = io,
            .g = g,
            .file = file,
            .shift = meta.dit_shift,
            .prompt_enc = undefined,
            .lyric_enc = undefined,
            .layers = undefined,
            .final_norm = undefined,
            .target_w = undefined,
            .target_b = undefined,
            .src_w = undefined,
            .src_b = undefined,
            .proj_in_w = undefined,
            .proj_in_b = undefined,
            .proj_out_wt = undefined,
            .proj_out_b = undefined,
            .flow_w = undefined,
            .flow_b = undefined,
            .prompt_proj_w = undefined,
            .prompt_proj_b = undefined,
            .lyric_proj_w = undefined,
            .lyric_proj_b = undefined,
            .t_w0 = undefined,
            .t_b0 = undefined,
            .t_w2 = undefined,
            .t_b2 = undefined,
            .mask_embed = undefined,
            .time_embed = undefined,
            .music_embed = undefined,
            .music_proj_w = undefined,
            .vocal_null = undefined,
            .silence_host = undefined,
            .silence_frames = 0,
            .text_scratch = undefined,
            .text_hidden_buf = undefined,
            .prompt_h_buf = undefined,
            .lyric_h_buf = undefined,
            .time_sin_buf = undefined,
            .time_mid_buf = undefined,
            .time_h_buf = undefined,
        };

        self.prompt_enc = try loadTextEncoder(g, &self.file, "prompt_encoder");
        self.lyric_enc = try loadTextEncoder(g, &self.file, "lyrics_encoder");
        for (0..num_layers) |i| {
            self.layers[i] = try ql.loadLayer(g, &self.file, "model.transformer.", i, i >= 18);
        }

        self.final_norm = try ql.uploadTensor(g, &self.file, "model.final_norm.weight", .bf16);
        self.target_w = try ql.uploadTensor(g, &self.file, "model.target_proj.weight", .bf16);
        self.target_b = try ql.uploadTensor(g, &self.file, "model.target_proj.bias", .bf16);
        self.src_w = try ql.uploadTensor(g, &self.file, "model.src_proj.weight", .bf16);
        self.src_b = try ql.uploadTensor(g, &self.file, "model.src_proj.bias", .bf16);
        self.proj_in_w = try ql.uploadTensor(g, &self.file, "model.proj_in.weight", .bf16);
        self.proj_in_b = try ql.uploadTensor(g, &self.file, "model.proj_in.bias", .bf16);
        self.proj_out_wt = try uploadTransposed2D(gpa, g, &self.file, "model.proj_out.weight", dit_hidden, dit_hidden);
        self.proj_out_b = try ql.uploadTensor(g, &self.file, "model.proj_out.bias", .bf16);
        self.flow_w = try ql.uploadTensor(g, &self.file, "model.flow_head.weight", .bf16);
        self.flow_b = try ql.uploadTensor(g, &self.file, "model.flow_head.bias", .bf16);
        self.prompt_proj_w = try ql.uploadTensor(g, &self.file, "model.prompt_proj.weight", .bf16);
        self.prompt_proj_b = try ql.uploadTensor(g, &self.file, "model.prompt_proj.bias", .bf16);
        self.lyric_proj_w = try ql.uploadTensor(g, &self.file, "model.lyric_proj.weight", .bf16);
        self.lyric_proj_b = try ql.uploadTensor(g, &self.file, "model.lyric_proj.bias", .bf16);
        self.t_w0 = try ql.uploadTensor(g, &self.file, "model.t_embed.mlp.0.weight", .bf16);
        self.t_b0 = try ql.uploadTensor(g, &self.file, "model.t_embed.mlp.0.bias", .bf16);
        self.t_w2 = try ql.uploadTensor(g, &self.file, "model.t_embed.mlp.2.weight", .bf16);
        self.t_b2 = try ql.uploadTensor(g, &self.file, "model.t_embed.mlp.2.bias", .bf16);
        self.mask_embed = try ql.uploadTensor(g, &self.file, "model.embeddings.mask_embed.weight", .bf16);
        self.time_embed = try ql.uploadTensor(g, &self.file, "model.embeddings.time_embed.weight", .bf16);
        self.music_embed = try ql.uploadTensor(g, &self.file, "model.embeddings.ace_music_token_embed.weight", .bf16);
        self.music_proj_w = try ql.uploadTensor(g, &self.file, "model.embeddings.ace_music_token_proj.weight", .bf16);
        self.vocal_null = try ql.uploadTensor(g, &self.file, "model.vocal_ref_encoder.null_token", .bf16);

        const sil_t = self.file.get("silence_latents") orelse return error.MissingTensor;
        if (sil_t.dtype != .f32 or sil_t.dim(2) != latent_dim) return error.BadTensorShape;
        self.silence_frames = sil_t.dim(1);
        self.silence_host = @as([*]const f32, @ptrCast(@alignCast(sil_t.bytes.ptr)))[0 .. self.silence_frames * latent_dim];

        self.text_scratch = try ql.LayerScratch.alloc(g, max_lyric_tokens, text_hidden, text_inter);
        self.text_hidden_buf = try g.alloc(max_lyric_tokens * text_hidden * 2);
        self.prompt_h_buf = try g.alloc(max_prompt_tokens * dit_hidden * 2);
        self.lyric_h_buf = try g.alloc(max_lyric_tokens * dit_hidden * 2);
        self.time_sin_buf = try g.alloc(256 * 2);
        self.time_mid_buf = try g.alloc(dit_hidden * 2);
        self.time_h_buf = try g.alloc(dit_hidden * 2);
        return self;
    }

    pub fn deinit(self: *DiT) void {
        self.g.release(&self.scratch_owner);
        self.g.release(self);
        self.file.close(self.io);
        self.gpa.destroy(self);
    }

    /// Encodes prompt and lyric token IDs with their respective 1024-d causal Qwen3.5 towers and projects to 2048-d.
    pub fn encodeConditions(self: *DiT, prompt_ids: []const u32, lyric_ids: []const u32) !EncodedCondition {
        const lp = @min(prompt_ids.len, max_prompt_tokens);
        const ll = @min(lyric_ids.len, max_lyric_tokens);
        if (lp == 0 or ll == 0) return error.EmptyCondition;
        try self.runTextEncoder(&self.prompt_enc, prompt_ids[0..lp], self.prompt_proj_w, self.prompt_proj_b, self.prompt_h_buf);
        try self.runTextEncoder(&self.lyric_enc, lyric_ids[0..ll], self.lyric_proj_w, self.lyric_proj_b, self.lyric_h_buf);
        try self.g.flush();
        return .{ .prompt_h = self.prompt_h_buf, .prompt_len = lp, .lyric_h = self.lyric_h_buf, .lyric_len = ll };
    }

    fn runTextEncoder(self: *DiT, enc: *const TextEncoder, ids: []const u32, proj_w: u64, proj_b: u64, out_h: u64) !void {
        const g = self.g;
        try g.flush();
        const dst = g.hostTyped(u16, self.text_hidden_buf, ids.len * text_hidden);
        for (ids, 0..) |id, r| {
            const safe_id = if (id < enc.embed_vocab) id else 0;
            const src = enc.embed_host[@as(usize, safe_id) * text_hidden ..][0..text_hidden];
            @memcpy(dst[r * text_hidden ..][0..text_hidden], src);
        }
        const st_cfg: ql.LayerState = .{ .use_state = false, .causal = true, .kv_len = ids.len };
        for (0..num_layers) |i| {
            ql.runLayer(g, &enc.layers[i], &self.text_scratch, self.text_hidden_buf, ids.len, st_cfg);
        }
        k.rmsnorm(g, self.text_hidden_buf, null, enc.norm_w, self.text_scratch.normed, ids.len, text_hidden, ql.rms_eps);
        k.linearBf16(g, proj_w, self.text_scratch.normed, proj_b, out_h, ids.len, dit_hidden, text_hidden, text_hidden, dit_hidden, false);
    }

    fn ensureBackboneScratch(self: *DiT, need_total: usize, need_audio: usize) !void {
        if (need_total <= self.bb_cap_rows and need_audio <= self.bb_cap_audio) return;
        const cap_rows = @max(need_total, @max(self.bb_cap_rows, 2048));
        const cap_audio = @max(need_audio, @max(self.bb_cap_audio, flow.window_frames));
        const g = self.g;
        g.release(&self.scratch_owner);
        const prev = g.own(&self.scratch_owner);
        defer _ = g.own(prev);
        errdefer g.release(&self.scratch_owner);

        self.bb_scratch = try ql.LayerScratch.alloc(g, cap_rows, dit_hidden, dit_inter);
        self.packed_buf = try g.alloc(cap_rows * dit_hidden * 2);
        self.audio_4d_buf = try g.alloc(cap_audio * 4 * dit_hidden * 2);
        self.src_bf16_buf = try g.alloc(cap_audio * latent_dim * 2);
        self.src_emb_buf = try g.alloc(cap_audio * dit_hidden * 2);
        self.val_bf16_buf = try g.alloc(cap_audio * latent_dim * 2);
        self.audio_dyn_buf = try g.alloc(cap_audio * dit_hidden * 2);
        self.music_ids_buf = try g.alloc(cap_audio * 4);
        self.music_raw_buf = try g.alloc(cap_audio * music_emb_dim * 2);
        self.music_h_buf = try g.alloc(cap_audio * dit_hidden * 2);
        self.mask_ids_buf = try g.alloc(cap_audio * 4);
        self.time_ids_buf = try g.alloc(cap_audio * 4);
        self.depatch_buf = try g.alloc(cap_audio * dit_hidden * 2);
        self.vel_bf16_buf = try g.alloc(cap_audio * latent_dim * 2);
        self.bb_cap_rows = cap_rows;
        self.bb_cap_audio = cap_audio;
    }

    /// Runs the DiT flow-ODE solver for one streaming window or whole song; returns `[frames, 128]` float32 latent.
    pub fn generateWindow(
        self: *DiT,
        a: std.mem.Allocator,
        music_codes: []const u32,
        cond: EncodedCondition,
        reference: []const f32,
        redo: usize,
        seed: u64,
        steps: usize,
        sampler: flow.SamplerKind,
        full_context: bool,
        noise_override: ?[]const f32,
    ) ![]f32 {
        const frames = music_codes.len;
        if (frames == 0) return error.EmptyMusicCodes;
        const ref_frames = reference.len / latent_dim;
        if (reference.len != ref_frames * latent_dim or redo > ref_frames or ref_frames >= frames) {
            return error.InvalidReference;
        }
        const padded = frames + (if (full_context) frames % 2 else 0);
        const total_rows = cond.prompt_len + cond.lyric_len + 2 + padded;
        try self.ensureBackboneScratch(total_rows, padded);

        const source = try a.alloc(f32, padded * latent_dim);
        defer a.free(source);
        for (0..padded) |r| {
            const sr = r % self.silence_frames;
            @memcpy(source[r * latent_dim ..][0..latent_dim], self.silence_host[sr * latent_dim ..][0..latent_dim]);
        }

        try self.prepareStaticAudio(music_codes, source, frames, padded);

        const noise = try a.alloc(f32, frames * latent_dim);
        defer a.free(noise);
        if (noise_override) |ov| {
            if (ov.len < frames * latent_dim) return error.InvalidNoise;
            @memcpy(noise, ov[0 .. frames * latent_dim]);
        } else {
            const rows = if (full_context) frames else flow.window_frames;
            const full_noise = try flow.seededNoise(a, rows, seed);
            defer a.free(full_noise);
            @memcpy(noise, full_noise[0 .. frames * latent_dim]);
        }

        const n_elem = padded * latent_dim;
        const x0 = try a.alloc(f32, n_elem);
        defer a.free(x0);
        @memset(x0, 0);
        const eps = try a.alloc(f32, n_elem);
        defer a.free(eps);
        @memcpy(eps[0 .. frames * latent_dim], noise);
        if (padded > frames) @memcpy(eps[frames * latent_dim ..], source[frames * latent_dim ..]);

        const state = try a.alloc(f32, n_elem);
        defer a.free(state);
        const vel = try a.alloc(f32, n_elem);
        defer a.free(vel);
        const locked = ref_frames - redo;

        const times = try flow.eulerTimes(a, steps, self.shift);
        defer a.free(times);

        if (sampler == .euler) {
            for (0..steps) |idx| {
                const t = times[idx];
                try self.predictVelocity(x0, eps, reference, noise, source, frames, padded, locked, t, cond, state, vel);
                for (0..n_elem) |i| {
                    const s = (1.0 - t) * x0[i] + t * eps[i];
                    x0[i] = s - t * vel[i];
                    eps[i] = s + (1.0 - t) * vel[i];
                }
            }
        } else {
            const mid_x0 = try a.alloc(f32, n_elem);
            defer a.free(mid_x0);
            const mid_eps = try a.alloc(f32, n_elem);
            defer a.free(mid_eps);
            const incr = try a.alloc(f32, n_elem);
            defer a.free(incr);
            var hist_v: [3][]f32 = undefined;
            for (0..3) |h| hist_v[h] = try a.alloc(f32, n_elem);
            defer for (0..3) |h| a.free(hist_v[h]);
            var hist_t: [3]f64 = undefined;
            var hist_len: usize = 0;

            for (0..steps) |idx| {
                const t = times[idx];
                const step = t - times[idx + 1];
                try self.predictVelocity(x0, eps, reference, noise, source, frames, padded, locked, t, cond, state, vel);
                if (hist_len == 3) {
                    const reuse = hist_v[2];
                    hist_v[2] = hist_v[1];
                    hist_v[1] = hist_v[0];
                    hist_v[0] = reuse;
                    hist_t[2] = hist_t[1];
                    hist_t[1] = hist_t[0];
                } else {
                    var j = hist_len;
                    while (j > 0) : (j -= 1) {
                        std.mem.swap([]f32, &hist_v[j], &hist_v[j - 1]);
                        hist_t[j] = hist_t[j - 1];
                    }
                    hist_len += 1;
                }
                @memcpy(hist_v[0], vel);
                hist_t[0] = t;

                if (idx == 0) {
                    for (0..n_elem) |i| {
                        const s = (1.0 - t) * x0[i] + t * eps[i];
                        mid_x0[i] = s - t * vel[i];
                        mid_eps[i] = s + (1.0 - t) * vel[i];
                    }
                    const t_mid: f32 = @floatCast(@as(f64, t) - @as(f64, step) * 0.5);
                    try self.predictVelocity(mid_x0, mid_eps, reference, noise, source, frames, padded, locked, t_mid, cond, state, incr);
                } else {
                    var w: [3]f64 = undefined;
                    flow.abWeights(hist_t[0..hist_len], @as(f64, t), @as(f64, t) - @as(f64, step), w[0..hist_len]);
                    for (0..n_elem) |i| {
                        var sum: f64 = 0;
                        for (0..hist_len) |h| sum += w[h] * @as(f64, hist_v[h][i]);
                        incr[i] = @floatCast(sum);
                    }
                }
                for (0..n_elem) |i| {
                    const s = (1.0 - t) * x0[i] + t * eps[i];
                    x0[i] = s - t * incr[i];
                    eps[i] = s + (1.0 - t) * incr[i];
                }
            }
        }

        const out = try a.alloc(f32, frames * latent_dim);
        @memcpy(out, x0[0 .. frames * latent_dim]);
        if (locked > 0) @memcpy(out[0 .. locked * latent_dim], reference[0 .. locked * latent_dim]);
        if (redo > 0) {
            for (0..redo) |r| {
                const alpha: f32 = if (redo > 1) @as(f32, @floatFromInt(r)) / @as(f32, @floatFromInt(redo - 1)) else 0.0;
                const row = locked + r;
                const dst = out[row * latent_dim ..][0..latent_dim];
                const ref_row = reference[row * latent_dim ..][0..latent_dim];
                for (dst, ref_row) |*o, rv| o.* = rv + alpha * (o.* - rv);
            }
        }
        return out;
    }

    fn prepareStaticAudio(self: *DiT, codes: []const u32, source: []const f32, frames: usize, padded: usize) !void {
        const g = self.g;
        try g.flush();
        const src_b = g.hostTyped(u16, self.src_bf16_buf, padded * latent_dim);
        for (source, src_b) |v, *o| o.* = gpu_mod.f32ToBf16(v);

        const m_ids = g.hostTyped(u32, self.music_ids_buf, padded);
        const mk_ids = g.hostTyped(u32, self.mask_ids_buf, padded);
        const tm_ids = g.hostTyped(u32, self.time_ids_buf, padded);
        for (0..padded) |i| {
            m_ids[i] = if (i < frames) codes[i] else codes[frames - 1];
            mk_ids[i] = if (i < frames) 1 else 0;
            tm_ids[i] = if (i % 5 == 0) @intCast(@min(i / 5 + 1, time_table_len - 1)) else 0;
        }
        k.linearBf16(g, self.src_w, self.src_bf16_buf, self.src_b, self.src_emb_buf, padded, dit_hidden, latent_dim, latent_dim, dit_hidden, false);
        k.ditCat4Static(g, self.src_emb_buf, self.mask_embed, self.time_embed, self.mask_ids_buf, self.time_ids_buf, self.audio_4d_buf, padded, dit_hidden);
        k.embed(g, self.music_ids_buf, self.music_embed, self.music_raw_buf, padded, music_emb_dim);
        k.linearBf16(g, self.music_proj_w, self.music_raw_buf, null, self.music_h_buf, padded, dit_hidden, music_emb_dim, music_emb_dim, dit_hidden, false);
    }

    /// Evaluates one conditional flow velocity step at `raw_t` into `vel_out` ([padded, 128] FP32).
    pub fn predictVelocity(
        self: *DiT,
        x0: []const f32,
        eps: []const f32,
        reference: []const f32,
        noise: []const f32,
        source: []const f32,
        frames: usize,
        padded: usize,
        locked: usize,
        raw_t: f32,
        cond: EncodedCondition,
        state_tmp: []f32,
        vel_out: []f32,
    ) !void {
        const n_elem = padded * latent_dim;
        for (0..n_elem) |i| state_tmp[i] = (1.0 - raw_t) * x0[i] + raw_t * eps[i];
        for (0 .. locked * latent_dim) |i| state_tmp[i] = (1.0 - raw_t) * reference[i] + raw_t * noise[i];
        if (padded > frames) @memcpy(state_tmp[frames * latent_dim ..], source[frames * latent_dim ..]);

        const g = self.g;
        try g.flush();
        const vb = g.hostTyped(u16, self.val_bf16_buf, n_elem);
        for (state_tmp, vb) |v, *o| o.* = gpu_mod.f32ToBf16(v);

        k.linearBf16(g, self.target_w, self.val_bf16_buf, self.target_b, self.audio_4d_buf, padded, dit_hidden, latent_dim, latent_dim, 4 * dit_hidden, false);
        k.linearBf16(g, self.proj_in_w, self.audio_4d_buf, self.proj_in_b, self.audio_dyn_buf, padded, dit_hidden, 4 * dit_hidden, 4 * dit_hidden, dit_hidden, false);

        k.ditTimeSin(g, self.time_sin_buf, raw_t);
        k.linearBf16(g, self.t_w0, self.time_sin_buf, self.t_b0, self.time_mid_buf, 1, dit_hidden, 256, 256, dit_hidden, false);
        k.siluBf16(g, self.time_mid_buf, dit_hidden);
        k.linearBf16(g, self.t_w2, self.time_mid_buf, self.t_b2, self.time_h_buf, 1, dit_hidden, dit_hidden, dit_hidden, dit_hidden, false);

        const audio_start = cond.prompt_len + cond.lyric_len + 2;
        const total_rows = audio_start + padded;
        k.ditPack(g, cond.prompt_h, cond.lyric_h, self.vocal_null, self.time_h_buf, self.music_h_buf, self.audio_dyn_buf, self.packed_buf, cond.prompt_len, cond.lyric_len, padded, dit_hidden);

        const sc = &self.bb_scratch.?;
        for (0..num_layers) |i| {
            ql.runLayer(g, &self.layers[i], sc, self.packed_buf, total_rows, .{
                .kv_len = total_rows,
                .use_state = false,
                .causal = false,
                .reverse_gdn = (i % 2) == 1,
                .audio_start = audio_start,
                .audio_len = padded,
            });
        }
        const audio_out = self.packed_buf + audio_start * dit_hidden * 2;
        k.rmsnorm(g, audio_out, null, self.final_norm, self.audio_dyn_buf, padded, dit_hidden, ql.rms_eps);
        k.linearBf16(g, self.proj_out_wt, self.audio_dyn_buf, self.proj_out_b, self.depatch_buf, padded, dit_hidden, dit_hidden, dit_hidden, dit_hidden, false);
        k.linearBf16(g, self.flow_w, self.depatch_buf, self.flow_b, self.vel_bf16_buf, padded, latent_dim, dit_hidden, dit_hidden, latent_dim, false);

        try g.flush();
        const raw_vel = g.hostTyped(u16, self.vel_bf16_buf, n_elem);
        for (raw_vel, vel_out) |b, *o| o.* = gpu_mod.bf16ToF32(b);
    }
};

fn loadTextEncoder(g: *Gpu, file: *const st.File, prefix: []const u8) !TextEncoder {
    var buf: [128]u8 = undefined;
    const emb_t = file.get(try std.fmt.bufPrint(&buf, "{s}.embed_tokens.weight", .{prefix})) orelse return error.MissingTensor;
    if (emb_t.dtype != .bf16 or emb_t.dim(1) != text_hidden) return error.BadTensorShape;
    const norm_w = try ql.uploadTensor(g, file, try std.fmt.bufPrint(&buf, "{s}.norm.weight", .{prefix}), .bf16);
    const layer_pref = try std.fmt.bufPrint(&buf, "{s}.transformer.", .{prefix});
    var layers: [num_layers]ql.LayerWeights = undefined;
    for (0..num_layers) |i| {
        layers[i] = try ql.loadLayer(g, file, layer_pref, i, false);
    }
    return .{
        .embed_host = @as([*]const u16, @ptrCast(@alignCast(emb_t.bytes.ptr)))[0 .. emb_t.dim(0) * text_hidden],
        .embed_vocab = emb_t.dim(0),
        .norm_w = norm_w,
        .layers = layers,
    };
}

fn uploadTransposed2D(gpa: std.mem.Allocator, g: *Gpu, file: *const st.File, name: []const u8, rows: usize, cols: usize) !u64 {
    const t = file.get(name) orelse return error.MissingTensor;
    if (t.dtype != .bf16 or t.bytes.len != rows * cols * 2) return error.BadTensorShape;
    const src = std.mem.bytesAsSlice(u16, t.bytes);
    const dst = try gpa.alloc(u16, rows * cols);
    defer gpa.free(dst);
    for (0..rows) |r| {
        for (0..cols) |c| {
            dst[c * rows + r] = src[r * cols + c];
        }
    }
    return g.upload(std.mem.sliceAsBytes(dst));
}
