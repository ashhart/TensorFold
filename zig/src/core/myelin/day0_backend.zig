//! Day-0 Universal Block Graph lanes.Backend: BF16/MLX quant, GQA, GatedDeltaNet, MoE+Shared, GPU Argmax.
const std = @import("std");
const mtl = @import("metal");
const lanes = @import("lanes");
const profile = @import("../gpu_profile.zig");
const dm = @import("day0_model.zig");
const dpk = @import("day0_prefill_kernels.zig");
const dp = @import("day0_prefill.zig");
const ops = @import("day0_ops.zig");
const step = @import("day0_backend_step.zig");
const rt = @import("runtime.zig");
const be = lanes.backend;
const Allocator = std.mem.Allocator;

pub const Cache = struct {
    k_buf: mtl.Buffer,
    v_buf: mtl.Buffer,
    conv_states: ?mtl.Buffer = null,
    delta_states: ?mtl.Buffer = null,
    logits: mtl.Buffer,
    argmax_out: mtl.Buffer,
    capacity: u32,
    len: u32 = 0,
    layer_stride_bytes: usize,
    conv_stride_bytes: usize = 0,
    delta_stride_bytes: usize = 0,

    pub fn init(device: mtl.Device, cfg: dm.Day0Config, capacity: u32) !Cache {
        const layer_bytes = @as(usize, cfg.kv_heads) * capacity * cfg.head_dim * 2;
        const total_kv = @max(@as(usize, 64), layer_bytes * cfg.attn_layers);
        const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
        const kb = try device.buffer(total_kv, opts);
        errdefer kb.deinit();
        const vb = try device.buffer(total_kv, opts);
        errdefer vb.deinit();
        const lb = try device.buffer(@as(usize, cfg.vocab) * 2, opts);
        errdefer lb.deinit();
        const ao = try device.buffer(16, opts);
        errdefer ao.deinit();
        @memset(ao.contents()[0..16], 0);

        var conv_buf: ?mtl.Buffer = null;
        var delta_buf: ?mtl.Buffer = null;
        var conv_stride: usize = 0;
        var delta_stride: usize = 0;
        if (cfg.linear_layers > 0) {
            const la = cfg.linear_attn.?;
            const conv_dim: usize = 2 * @as(usize, la.key_heads) * la.key_dim + @as(usize, la.val_heads) * la.val_dim;
            conv_stride = @as(usize, la.conv_kernel - 1) * conv_dim * 2;
            delta_stride = @as(usize, la.val_heads) * la.val_dim * la.key_dim * 4;
            const c_tot = conv_stride * cfg.linear_layers;
            const d_tot = delta_stride * cfg.linear_layers;
            const cb = try device.buffer(c_tot, opts);
            errdefer cb.deinit();
            @memset(cb.contents()[0..c_tot], 0);
            const db = try device.buffer(d_tot, opts);
            errdefer db.deinit();
            @memset(db.contents()[0..d_tot], 0);
            conv_buf = cb;
            delta_buf = db;
        }

        return .{
            .k_buf = kb,
            .v_buf = vb,
            .conv_states = conv_buf,
            .delta_states = delta_buf,
            .logits = lb,
            .argmax_out = ao,
            .capacity = capacity,
            .layer_stride_bytes = layer_bytes,
            .conv_stride_bytes = conv_stride,
            .delta_stride_bytes = delta_stride,
        };
    }

    pub fn deinit(c: *Cache) void {
        if (c.delta_states) |b| b.deinit();
        if (c.conv_states) |b| b.deinit();
        c.argmax_out.deinit();
        c.logits.deinit();
        c.v_buf.deinit();
        c.k_buf.deinit();
    }

    pub fn asState(c: *const Cache) dp.CacheState {
        return .{
            .k_buf = c.k_buf,
            .v_buf = c.v_buf,
            .conv_states = c.conv_states,
            .delta_states = c.delta_states,
            .logits = c.logits,
            .argmax_out = c.argmax_out,
            .layer_stride_bytes = c.layer_stride_bytes,
            .conv_stride_bytes = c.conv_stride_bytes,
            .delta_stride_bytes = c.delta_stride_bytes,
            .capacity = c.capacity,
        };
    }
};

pub const Day0Backend = struct {
    gpa: Allocator,
    model: *dm.Day0Model,
    myelin: *rt.Myelin,
    capacity: u32,
    caches: std.AutoHashMapUnmanaged(*lanes.Stream, *Cache) = .empty,
    tok_id_buf: mtl.Buffer,
    hidden: mtl.Buffer,
    residual: mtl.Buffer,
    norm_out: mtl.Buffer,
    q_buf: mtl.Buffer,
    q_gate_buf: ?mtl.Buffer = null,
    k_buf: mtl.Buffer,
    v_buf: mtl.Buffer,
    attn_out: mtl.Buffer,
    mlp_gate: mtl.Buffer,
    mlp_up: mtl.Buffer,
    mlp_act: mtl.Buffer,
    moe_logits: mtl.Buffer,
    moe_ids: mtl.Buffer,
    moe_weights: mtl.Buffer,
    moe_exp_out: mtl.Buffer,
    argmax_vals: mtl.Buffer,
    argmax_ids: mtl.Buffer,
    gdn_qkv: ?mtl.Buffer = null,
    gdn_qkv_act: ?mtl.Buffer = null,
    gdn_z: ?mtl.Buffer = null,
    gdn_a: ?mtl.Buffer = null,
    gdn_b: ?mtl.Buffer = null,
    gdn_y: ?mtl.Buffer = null,
    gdn_out: ?mtl.Buffer = null,
    values: []f32,
    tokens: [256]u32 = @splat(0),
    next_tok: u64 = 0,
    decode_steps: u64 = 0,
    auto_profiled: bool = false,
    profile_trace: profile.Trace,
    prefill_scratch: ?dp.PrefillScratch = null,

    pub fn init(gpa: Allocator, model: *dm.Day0Model, myelin: *rt.Myelin, capacity: u32) !*Day0Backend {
        const c = model.cfg;
        const dev = model.device;
        const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
        const h_bytes = @as(usize, c.hidden) * 2;
        const q_bytes = @as(usize, c.heads) * c.head_dim * 2;
        const kv_bytes = @as(usize, c.kv_heads) * c.head_dim * 2;
        const m_dim = @max(@max(c.intermediate, c.moe_intermediate), c.shared_intermediate);
        const m_bytes = @as(usize, m_dim) * 2;
        const e_bytes = @as(usize, @max(c.experts, 16)) * 2;

        var gdn_opt: ?dp.GdnScratch = if (c.linear_layers > 0) try dp.GdnScratch.init(dev, c, 1) else null;
        errdefer if (gdn_opt) |*g| g.deinit();
        const b = try gpa.create(Day0Backend);
        errdefer gpa.destroy(b);

        const tok_id_buf = try dev.buffer(16, opts);
        errdefer tok_id_buf.deinit();
        const hidden = try dev.buffer(h_bytes, opts);
        errdefer hidden.deinit();
        const residual = try dev.buffer(h_bytes, opts);
        errdefer residual.deinit();
        const norm_out = try dev.buffer(h_bytes, opts);
        errdefer norm_out.deinit();
        const q_buf = try dev.buffer(q_bytes, opts);
        errdefer q_buf.deinit();
        const q_gate_buf = if (c.attn_output_gate) try dev.buffer(2 * q_bytes, opts) else null;
        errdefer if (q_gate_buf) |qb| qb.deinit();
        const k_buf = try dev.buffer(kv_bytes, opts);
        errdefer k_buf.deinit();
        const v_buf = try dev.buffer(kv_bytes, opts);
        errdefer v_buf.deinit();
        const attn_out = try dev.buffer(q_bytes, opts);
        errdefer attn_out.deinit();
        const mlp_gate = try dev.buffer(m_bytes, opts);
        errdefer mlp_gate.deinit();
        const mlp_up = try dev.buffer(m_bytes, opts);
        errdefer mlp_up.deinit();
        const mlp_act = try dev.buffer(m_bytes, opts);
        errdefer mlp_act.deinit();
        const moe_logits = try dev.buffer(e_bytes, opts);
        errdefer moe_logits.deinit();
        const moe_ids = try dev.buffer(64, opts);
        errdefer moe_ids.deinit();
        const moe_weights = try dev.buffer(64, opts);
        errdefer moe_weights.deinit();
        const moe_exp_out = try dev.buffer(h_bytes, opts);
        errdefer moe_exp_out.deinit();
        const argmax_vals = try dev.buffer(ops.argmax_blocks * 4, opts);
        errdefer argmax_vals.deinit();
        const argmax_ids = try dev.buffer(ops.argmax_blocks * 4, opts);
        errdefer argmax_ids.deinit();
        const values = try gpa.alloc(f32, c.vocab);

        b.* = .{
            .gpa = gpa,
            .model = model,
            .myelin = myelin,
            .capacity = capacity,
            .tok_id_buf = tok_id_buf,
            .hidden = hidden,
            .residual = residual,
            .norm_out = norm_out,
            .q_buf = q_buf,
            .q_gate_buf = q_gate_buf,
            .k_buf = k_buf,
            .v_buf = v_buf,
            .attn_out = attn_out,
            .mlp_gate = mlp_gate,
            .mlp_up = mlp_up,
            .mlp_act = mlp_act,
            .moe_logits = moe_logits,
            .moe_ids = moe_ids,
            .moe_weights = moe_weights,
            .moe_exp_out = moe_exp_out,
            .argmax_vals = argmax_vals,
            .argmax_ids = argmax_ids,
            .gdn_qkv = if (gdn_opt) |g| g.qkv else null,
            .gdn_qkv_act = if (gdn_opt) |g| g.qkv_act else null,
            .gdn_z = if (gdn_opt) |g| g.z else null,
            .gdn_a = if (gdn_opt) |g| g.a else null,
            .gdn_b = if (gdn_opt) |g| g.b else null,
            .gdn_y = if (gdn_opt) |g| g.y else null,
            .gdn_out = if (gdn_opt) |g| g.out else null,
            .values = values,
            .profile_trace = .{ .queue = model.queue, .enabled = false, .report_every = 0 },
        };
        return b;
    }

    pub fn deinit(b: *Day0Backend) void {
        var it = b.caches.valueIterator();
        while (it.next()) |c| {
            c.*.deinit();
            b.gpa.destroy(c.*);
        }
        b.caches.deinit(b.gpa);
        b.gpa.free(b.values);
        if (b.prefill_scratch) |*ps| ps.deinit();
        inline for (.{ b.gdn_out, b.gdn_y, b.gdn_b, b.gdn_a, b.gdn_z, b.gdn_qkv_act, b.gdn_qkv, b.q_gate_buf }) |opt| if (opt) |buf| buf.deinit();
        inline for (.{ b.argmax_ids, b.argmax_vals, b.moe_exp_out, b.moe_weights, b.moe_ids, b.moe_logits, b.mlp_act, b.mlp_up, b.mlp_gate, b.attn_out, b.v_buf, b.k_buf, b.q_buf, b.norm_out, b.residual, b.hidden, b.tok_id_buf }) |buf| buf.deinit();
        b.gpa.destroy(b);
    }

    pub fn facts(_: *const Day0Backend) lanes.Model {
        return .{
            .exact_width = 1,
            .gpu_tokens = false,
            .hidden_rows = false,
            .batch_rows = 1,
            .mtp = false,
            .speculate = false,
            .speculate_early = false,
            .drafts = 1,
            .max_streams = 1,
            .streams_exact = true,
        };
    }

    pub fn backend(b: *Day0Backend) be.Backend {
        return .{
            .ptr = b,
            .vtable = &.{
                .prefill = prefillFn,
                .first = firstFn,
                .first_masked = firstMaskedFn,
                .queue = queueFn,
                .read = readFn,
                .verify = verifyFn,
                .keep = keepFn,
                .draft = draftFn,
                .release = releaseFn,
                .first_row = firstRowFn,
                .held = heldFn,
            },
        };
    }

    fn cast(ptr: *anyopaque) *Day0Backend {
        return @ptrCast(@alignCast(ptr));
    }

    /// Runs one token at `pos` through Day-0 (GQA, DeltaNet, BF16/MLX 2-8b, MoE+Shared, Sandwich/Post).
    pub fn forwardToken(b: *Day0Backend, cache: *Cache, token_id: u32, pos: u32, compute_logits: bool, is_decode: bool) !void {
        return step.forwardToken(b, cache, token_id, pos, compute_logits, is_decode);
    }

    fn draw(b: *Day0Backend, cache: *const Cache, sampling: ?lanes.Sampling, position: u64, mask: []const u32) !u32 {
        const s_opt = if (sampling) |t| (if (t.temperature > 0) t else null) else null;
        if (s_opt == null) {
            // Fast O(1) GPU argmax when unmasked greedy decode.
            if (mask.len == 0) return cache.argmax_out.slice(u32, 1)[0];
            const logits_u16 = cache.logits.slice(u16, b.model.cfg.vocab);
            var best: usize = 0;
            var best_v: f32 = -std.math.inf(f32);
            for (logits_u16, 0..) |w, id| {
                if (!lanes.grammar.allows(mask, id)) continue;
                const v: f32 = @bitCast(@as(u32, w) << 16);
                if (v > best_v) {
                    best_v = v;
                    best = id;
                }
            }
            return @intCast(best);
        }
        const logits_u16 = cache.logits.slice(u16, b.model.cfg.vocab);
        for (logits_u16, b.values, 0..) |w, *v, id| {
            v.* = @bitCast(@as(u32, w) << 16);
            if (mask.len > 0 and !lanes.grammar.allows(mask, id)) v.* = -std.math.inf(f32);
        }
        return lanes.gpu_full.sample(b.gpa, b.values, s_opt.?, @intCast(position), null);
    }

    fn prefillFn(ptr: *anyopaque, stream: *lanes.Stream) !void {
        const b = cast(ptr);
        const ids = stream.prompt();
        if (ids.len == 0 or ids.len + stream.max_new > b.capacity) return error.InvalidDay0Prompt;
        const cap: u32 = @intCast(@min(b.capacity, ids.len + stream.max_new + 2));
        const cache = try b.gpa.create(Cache);
        errdefer b.gpa.destroy(cache);
        cache.* = try Cache.init(b.model.device, b.model.cfg, cap);
        errdefer cache.deinit();
        if (ids.len > 1) if (b.model.prefill_kernels) |*pk| {
            if (b.prefill_scratch == null) b.prefill_scratch = try dp.PrefillScratch.init(b.model.device, b.model.cfg, dpk.max_prefill_chunk);
            var off: usize = 0;
            while (off < ids.len) {
                if (stream.isCancelled()) return error.Cancelled;
                const take: usize = @min(ids.len - off, dpk.max_prefill_chunk);
                const is_last = off + take == ids.len;
                try dp.forwardChunk(b.model, b.myelin, pk, &b.prefill_scratch.?, cache.asState(), ids[off .. off + take], @intCast(off), is_last);
                off += take;
                cache.len = @intCast(off);
                lanes.prefill_widths.completed(b.gpa, stream, take);
            }
            try insertCache(&b.caches, b.gpa, stream, cache);
            return;
        };
        for (ids, 0..) |tok, i| {
            if (stream.isCancelled()) return error.Cancelled;
            try b.forwardToken(cache, tok, @intCast(i), i + 1 == ids.len, false);
            cache.len = @intCast(i + 1);
            lanes.prefill_widths.completed(b.gpa, stream, 1);
        }
        try insertCache(&b.caches, b.gpa, stream, cache);
    }

    fn insertCache(map: anytype, gpa: Allocator, stream: *lanes.Stream, cache: anytype) !void {
        if (map.fetchRemove(stream)) |old| {
            old.value.deinit();
            gpa.destroy(old.value);
        }
        try map.put(gpa, stream, cache);
    }

    fn firstFn(ptr: *anyopaque, stream: *lanes.Stream, position: u64) !u64 {
        return firstMaskedFn(ptr, stream, position, &.{});
    }

    fn firstMaskedFn(ptr: *anyopaque, stream: *lanes.Stream, position: u64, mask: []const u32) !u64 {
        const b = cast(ptr);
        const cache = b.caches.get(stream) orelse return error.UnknownDay0Stream;
        const h = b.next_tok;
        b.next_tok += 1;
        b.tokens[h % b.tokens.len] = try b.draw(cache, stream.sampling, position, mask);
        return h;
    }

    fn queueFn(ptr: *anyopaque, stream: *lanes.Stream, f: be.Feed, position: u64) !u64 {
        const b = cast(ptr);
        const cache = b.caches.get(stream) orelse return error.UnknownDay0Stream;
        const tok = switch (f) {
            .handle => |h| b.tokens[h % b.tokens.len],
            .value => |v| v,
        };
        try b.forwardToken(cache, tok, cache.len, true, true);
        cache.len += 1;
        const out = b.next_tok;
        b.next_tok += 1;
        b.tokens[out % b.tokens.len] = try b.draw(cache, stream.sampling, position, &.{});
        return out;
    }

    fn readFn(ptr: *anyopaque, handle: u64) !u32 {
        return cast(ptr).tokens[handle % 256];
    }

    fn verifyFn(ptr: *anyopaque, windows: []const be.Window, out: []be.Verified) !void {
        const b = cast(ptr);
        const vocab = b.model.cfg.vocab;
        const words = (vocab + 31) / 32;
        for (windows, out) |w, o| {
            const cache = b.caches.get(w.stream) orelse return error.UnknownDay0Stream;
            try b.forwardToken(cache, w.pending, cache.len, true, true);
            cache.len += 1;
            const mask = if (w.masks.len >= words) w.masks[0..words] else &.{};
            o.sampled[0] = try b.draw(cache, w.stream.sampling, w.positions[0], mask);
        }
    }

    fn keepFn(ptr: *anyopaque, windows: []const be.Window, paths: []const []const u32) !void {
        const b = cast(ptr);
        for (windows, paths) |w, path| {
            const cache = b.caches.get(w.stream) orelse return error.UnknownDay0Stream;
            if (path.len < w.rows() and cache.len >= w.rows() - path.len) cache.len -= @intCast(w.rows() - path.len);
        }
    }

    fn draftFn(_: *anyopaque, requests: []const be.DraftRequest) !void {
        for (requests) |r| if (r.depth != 0) return error.Day0NoDrafter;
    }
    fn heldFn(_: *anyopaque, _: *lanes.Stream, out: []u32) !void {
        if (out.len > 0) return error.Day0NoHeld;
    }

    fn firstRowFn(ptr: *anyopaque, stream: *lanes.Stream) !lanes.LogprobRow {
        const b = cast(ptr);
        const cache = b.caches.get(stream) orelse return error.UnknownDay0Stream;
        return .{ .token = cache.argmax_out.slice(u32, 1)[0], .logprob = 0 };
    }

    fn releaseFn(ptr: *anyopaque, stream: *lanes.Stream) void {
        const b = cast(ptr);
        if (b.caches.fetchRemove(stream)) |e| {
            e.value.deinit();
            b.gpa.destroy(e.value);
        }
    }
};
