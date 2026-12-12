//! Metal BF16 Looped Qwen3.5-2B language model for ACE-Music-V1-Flash (depths 1..3, orthoinj boundary, GDN rollback).
const std = @import("std");
const st = @import("core").safetensors;
const gpu_mod = @import("gpu.zig");
const Gpu = gpu_mod.Gpu;
const k = @import("kernels.zig");
const ql = @import("qwen_layer.zig");
const rel = @import("../release.zig");
const prompt = @import("../prompt.zig");
const flow = @import("../flow.zig");

pub const hidden_size: usize = 2048;
pub const inter_size: usize = 6144;
pub const num_phys_layers: usize = 24;
pub const core_start: usize = 8;
pub const core_end: usize = 16;
pub const max_depth: usize = 3;
pub const max_visits: usize = 16 + 8 * max_depth;
pub const max_attn_slots: usize = 4 + 2 * max_depth;
pub const max_gdn_slots: usize = 12 + 6 * max_depth;
pub const max_ctx: usize = 24576;
pub const prefill_chunk: usize = 256;
pub const max_verify_rows: usize = 8;
pub const tap_count: usize = 5;
pub const default_taps = [tap_count]usize{ 1, 8, 15, 22, 29 };

pub const MusicVocab = struct {
    ids_host: []u32,
    ids_gpu: u64,
    first_music: u32,
    last_music: u32,
};

pub const LoopLM = struct {
    gpa: std.mem.Allocator,
    g: *Gpu,
    vocab_size: usize,
    embed_w: u64,
    norm_w: u64,
    layers: [num_phys_layers]ql.LayerWeights,
    loop_proj: u64,
    loop_scale: u64,
    loop_decay: u64,
    initial_state: u64,
    orthoinj: bool,
    ortho_eps: f32,
    depth: usize,
    taps: [tap_count]u32,
    pos: usize = 0,
    kv_k: [max_attn_slots]u64,
    kv_v: [max_attn_slots]u64,
    conv_state: [max_gdn_slots]u64,
    gdn_state: [max_gdn_slots]u64,
    conv_snap: [max_gdn_slots]u64,
    gdn_snap: [max_gdn_slots]u64,
    scratch: ql.LayerScratch,
    ids_buf: u64,
    hidden_buf: u64,
    proj_buf: u64,
    write_buf: u64,
    final_buf: u64,
    logits_buf: u64,
    taps_buf: u64,
    music_vocab: MusicVocab,

    pub fn load(gpa: std.mem.Allocator, io: std.Io, g: *Gpu, dir: []const u8, meta: *const rel.Release, vocab: prompt.Vocab, depth: usize) !*LoopLM {
        if (depth < 1 or depth > max_depth) return error.InvalidLoopDepth;
        const self = try gpa.create(LoopLM);
        errdefer gpa.destroy(self);
        const prev_owner = g.own(self);
        defer _ = g.own(prev_owner);
        errdefer g.release(self);

        const lm_path = try std.fs.path.join(gpa, &.{ dir, "lm", "model.safetensors" });
        defer gpa.free(lm_path);
        var lm_file = try st.File.open(gpa, io, lm_path);
        defer lm_file.close(io);

        self.gpa = gpa;
        self.g = g;
        self.vocab_size = meta.lm.vocab_size;
        self.depth = depth;
        self.taps = if (meta.drafter) |dr| dr.taps(@intCast(depth)) else .{ 1, 6, 23, 26, 29 };
        self.pos = 0;
        self.orthoinj = meta.loop.orthoinj;
        self.ortho_eps = @floatCast(meta.loop.ortho_eps);

        self.embed_w = try ql.uploadTensor(g, &lm_file, "model.language_model.embed_tokens.weight", .bf16);
        self.norm_w = try ql.uploadTensor(g, &lm_file, "model.language_model.norm.weight", .bf16);
        for (0..num_phys_layers) |i| {
            self.layers[i] = try ql.loadLayer(g, &lm_file, "model.language_model.", i, false);
        }

        try loadLoopWeights(gpa, io, g, dir, self);

        const kv_bytes = max_ctx * ql.attn_kv_dim * 2;
        for (0..max_attn_slots) |i| {
            self.kv_k[i] = try g.alloc(kv_bytes);
            self.kv_v[i] = try g.alloc(kv_bytes);
        }
        const conv_bytes = ql.gdn_conv_c * 3 * 2;
        const gdn_bytes = ql.gdn_heads * ql.gdn_head_dim * ql.gdn_head_dim * 4;
        for (0..max_gdn_slots) |i| {
            self.conv_state[i] = try g.alloc(conv_bytes);
            self.gdn_state[i] = try g.alloc(gdn_bytes);
            self.conv_snap[i] = try g.alloc(conv_bytes);
            self.gdn_snap[i] = try g.alloc(gdn_bytes);
        }

        self.scratch = try ql.LayerScratch.alloc(g, prefill_chunk, hidden_size, inter_size);
        self.ids_buf = try g.alloc(prefill_chunk * 4);
        self.hidden_buf = try g.alloc(prefill_chunk * hidden_size * 2);
        self.proj_buf = try g.alloc(prefill_chunk * hidden_size * 2);
        self.write_buf = try g.alloc(prefill_chunk * hidden_size * 2);
        self.final_buf = try g.alloc(max_verify_rows * hidden_size * 2);
        self.logits_buf = try g.alloc(max_verify_rows * self.vocab_size * 4);
        self.taps_buf = try g.alloc(prefill_chunk * tap_count * hidden_size * 2);

        self.music_vocab = try buildMusicVocab(gpa, g, vocab);
        errdefer gpa.free(self.music_vocab.ids_host);
        return self;
    }

    pub fn deinit(self: *LoopLM) void {
        self.gpa.free(self.music_vocab.ids_host);
        self.g.release(self);
        self.gpa.destroy(self);
    }

    pub fn setDepth(self: *LoopLM, depth: usize, dr_cfg: ?rel.DrafterConfig) !void {
        if (depth < 1 or depth > max_depth) return error.InvalidLoopDepth;
        self.depth = depth;
        if (dr_cfg) |dr| self.taps = dr.taps(@intCast(depth));
    }

    pub fn reset(self: *LoopLM) void {
        self.pos = 0;
        const conv_bytes = ql.gdn_conv_c * 3 * 2;
        const gdn_bytes = ql.gdn_heads * ql.gdn_head_dim * ql.gdn_head_dim * 4;
        for (0..self.gdnSlotCount()) |i| {
            self.g.fillZero(self.conv_state[i], conv_bytes);
            self.g.fillZero(self.gdn_state[i], gdn_bytes);
        }
    }

    /// Snapshots recurrent GDN and conv states before a speculative verification step.
    pub fn snapshotRecurrent(self: *LoopLM) void {
        const conv_bytes = ql.gdn_conv_c * 3 * 2;
        const gdn_bytes = ql.gdn_heads * ql.gdn_head_dim * ql.gdn_head_dim * 4;
        for (0..self.gdnSlotCount()) |i| {
            self.g.copy(self.conv_snap[i], self.conv_state[i], conv_bytes);
            self.g.copy(self.gdn_snap[i], self.gdn_state[i], gdn_bytes);
        }
    }

    /// Restores recurrent GDN and conv states to the prior snapshot and rewinds position.
    pub fn restoreRecurrent(self: *LoopLM, base_pos: usize) void {
        self.pos = base_pos;
        const conv_bytes = ql.gdn_conv_c * 3 * 2;
        const gdn_bytes = ql.gdn_heads * ql.gdn_head_dim * ql.gdn_head_dim * 4;
        for (0..self.gdnSlotCount()) |i| {
            self.g.copy(self.conv_state[i], self.conv_snap[i], conv_bytes);
            self.g.copy(self.gdn_state[i], self.gdn_snap[i], gdn_bytes);
        }
    }

    pub fn visitCount(self: *const LoopLM) usize {
        return 16 + 8 * self.depth;
    }

    fn gdnSlotCount(self: *const LoopLM) usize {
        return 12 + 6 * self.depth;
    }

    fn physicalOf(self: *const LoopLM, visit: usize) usize {
        if (visit < core_start) return visit;
        const core_visits = 8 * self.depth;
        if (visit < core_start + core_visits) return core_start + ((visit - core_start) % 8);
        return core_end + (visit - core_start - core_visits);
    }

    /// Encodes a chunk of up to `prefill_chunk` tokens, optionally capturing DSpark taps into `self.taps_buf`.
    pub fn forwardChunk(self: *LoopLM, tokens: []const u32, capture_taps: bool) !void {
        if (tokens.len == 0 or tokens.len > prefill_chunk) return error.InvalidChunkSize;
        if (self.pos + tokens.len > max_ctx) return error.ContextOverflow;
        const g = self.g;
        try g.put(self.ids_buf, std.mem.sliceAsBytes(tokens));

        const t = tokens.len;
        const pos0 = self.pos;
        k.embed(g, self.ids_buf, self.embed_w, self.hidden_buf, t, hidden_size);

        var attn_slot: usize = 0;
        var gdn_slot: usize = 0;
        var tap_idx: usize = 0;
        const n_visits = self.visitCount();
        for (0..n_visits) |visit| {
            const phys = self.physicalOf(visit);
            if (visit >= core_start and visit < core_start + 8 * self.depth and ((visit - core_start) % 8 == 0)) {
                const is_first = (visit == core_start);
                if (is_first) {
                    k.linearBf16(g, self.loop_proj, self.hidden_buf, null, self.proj_buf, t, hidden_size, hidden_size, hidden_size, hidden_size, false);
                }
                k.loopBoundary(
                    g,
                    self.hidden_buf,
                    self.proj_buf,
                    self.loop_scale,
                    self.loop_decay,
                    self.initial_state,
                    self.write_buf,
                    t,
                    hidden_size,
                    pos0,
                    is_first,
                    self.orthoinj,
                    self.ortho_eps,
                );
            }
            const is_attn = (phys % 4) == 3;
            const st_cfg: ql.LayerState = if (is_attn) blk: {
                const s = attn_slot;
                attn_slot += 1;
                break :blk .{
                    .kv_k = self.kv_k[s],
                    .kv_v = self.kv_v[s],
                    .pos0 = pos0,
                    .kv_len = pos0 + t,
                    .use_state = true,
                    .causal = true,
                };
            } else blk: {
                const s = gdn_slot;
                gdn_slot += 1;
                break :blk .{
                    .conv_state = self.conv_state[s],
                    .gdn_state = self.gdn_state[s],
                    .pos0 = pos0,
                    .use_state = true,
                    .causal = true,
                };
            };
            ql.runLayer(g, &self.layers[phys], &self.scratch, self.hidden_buf, t, st_cfg);
            if (capture_taps and tap_idx < tap_count and visit == self.taps[tap_idx]) {
                k.copyTap(g, self.hidden_buf, self.taps_buf, t, hidden_size, tap_idx, tap_count);
                tap_idx += 1;
            }
        }
        self.pos += t;
    }

    /// Computes final RMSNorm and FP32 logits for the last `rows` rows of the previous `forwardChunk`.
    pub fn computeLogits(self: *LoopLM, chunk_len: usize, rows: usize, music_subset: bool) ![]f32 {
        if (rows == 0 or rows > max_verify_rows or rows > chunk_len) return error.InvalidLogitsRows;
        const g = self.g;
        const start_row = chunk_len - rows;
        const src = self.hidden_buf + start_row * hidden_size * 2;
        k.rmsnorm(g, src, null, self.norm_w, self.final_buf, rows, hidden_size, ql.rms_eps);
        const n_out = if (music_subset) self.music_vocab.ids_host.len else self.vocab_size;
        if (music_subset) {
            k.logitsSubset(g, self.embed_w, self.final_buf, self.music_vocab.ids_gpu, self.logits_buf, rows, n_out, hidden_size);
        } else {
            k.logitsFull(g, self.embed_w, self.final_buf, self.logits_buf, rows, n_out, hidden_size);
        }
        try g.flush();
        return g.hostTyped(f32, self.logits_buf, rows * n_out);
    }

    /// Prefills an arbitrarily long token prompt in chunks and returns last-token FP32 logits.
    pub fn prefill(self: *LoopLM, tokens: []const u32, music_subset: bool, on_taps: anytype) ![]f32 {
        if (tokens.len == 0) return error.EmptyPrompt;
        const capture = @TypeOf(on_taps) != @TypeOf(null);
        var offset: usize = 0;
        var last_len: usize = 0;
        while (offset < tokens.len) {
            const n = @min(prefill_chunk, tokens.len - offset);
            try self.forwardChunk(tokens[offset .. offset + n], capture);
            if (capture) {
                try on_taps(self.taps_buf, n);
            }
            offset += n;
            last_len = n;
        }
        return self.computeLogits(last_len, 1, music_subset);
    }
};

fn loadLoopWeights(gpa: std.mem.Allocator, io: std.Io, g: *Gpu, dir: []const u8, lm: *LoopLM) !void {
    const wpath = try std.fs.path.join(gpa, &.{ dir, "lm", "loop", "weights.safetensors" });
    defer gpa.free(wpath);
    var wf = try st.File.open(gpa, io, wpath);
    defer wf.close(io);

    lm.loop_proj = try ql.uploadTensor(g, &wf, "projection.weight", .bf16);
    const dt_t = wf.get("dt_bias") orelse return error.MissingTensor;
    const la_t = wf.get("log_a") orelse return error.MissingTensor;
    if (dt_t.dtype != .bf16 or la_t.dtype != .bf16 or dt_t.bytes.len != hidden_size * 2 or la_t.bytes.len != hidden_size * 2) {
        return error.BadTensorShape;
    }

    const scale_host = try gpa.alloc(u16, hidden_size);
    defer gpa.free(scale_host);
    const decay_host = try gpa.alloc(u16, hidden_size);
    defer gpa.free(decay_host);
    const dt_raw = std.mem.bytesAsSlice(u16, dt_t.bytes);
    const la_raw = std.mem.bytesAsSlice(u16, la_t.bytes);
    for (0..hidden_size) |i| {
        const dt = gpu_mod.bf16ToF32(dt_raw[i]);
        const la = gpu_mod.bf16ToF32(la_raw[i]);
        const step: f32 = if (dt > 20.0) dt else @log(1.0 + @exp(dt));
        const dec: f32 = @exp(-step * @exp(la));
        scale_host[i] = gpu_mod.f32ToBf16(step);
        decay_host[i] = gpu_mod.f32ToBf16(dec);
    }
    lm.loop_scale = try g.upload(std.mem.sliceAsBytes(scale_host));
    lm.loop_decay = try g.upload(std.mem.sliceAsBytes(decay_host));

    const ipath = try std.fs.path.join(gpa, &.{ dir, "lm", "loop", "initial_state.safetensors" });
    defer gpa.free(ipath);
    if (st.File.open(gpa, io, ipath)) |ifile_val| {
        var ifile = ifile_val;
        defer ifile.close(io);
        lm.initial_state = try ql.uploadTensor(g, &ifile, "initial_state", .bf16);
    } else |_| {
        const init_buf = try flow.initialLoopStateBf16(gpa, max_ctx, hidden_size);
        defer gpa.free(init_buf);
        lm.initial_state = try g.upload(std.mem.sliceAsBytes(init_buf));
    }
}

fn buildMusicVocab(gpa: std.mem.Allocator, g: *Gpu, vocab: prompt.Vocab) !MusicVocab {
    const first = vocab.first_music;
    const last = vocab.last_music;
    const count = 2 + (last - first + 1);
    const ids = try gpa.alloc(u32, count);
    errdefer gpa.free(ids);
    ids[0] = vocab.endoftext_id;
    ids[1] = vocab.im_end_id;
    for (0..(last - first + 1)) |i| {
        ids[2 + i] = first + @as(u32, @intCast(i));
    }
    const ids_gpu = try g.upload(std.mem.sliceAsBytes(ids));
    return .{
        .ids_host = ids,
        .ids_gpu = ids_gpu,
        .first_music = first,
        .last_music = last,
    };
}
