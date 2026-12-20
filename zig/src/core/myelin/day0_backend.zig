//! Day-0 Universal Block Graph lanes.Backend: BF16/MLX quant, GQA, GatedDeltaNet, MoE+Shared, GPU Argmax.
const std = @import("std");
const mtl = @import("metal");
const lanes = @import("lanes");
const profile = @import("../gpu_profile.zig");
const dm = @import("day0_model.zig");
const frontier = @import("day0_frontier.zig");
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
    paged_slot: u32 = 0,
    hidden_tap: frontier.HiddenTap,
    conv_snap: ?[]u8 = null,
    delta_snap: ?[]u8 = null,
    has_recurrent_snap: bool = false,

    pub fn init(gpa: Allocator, device: mtl.Device, cfg: dm.Day0Config, capacity: u32) !Cache {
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
        var tap = try frontier.HiddenTap.init(gpa, cfg.hidden);
        errdefer tap.deinit(gpa);

        var conv_buf: ?mtl.Buffer = null;
        var delta_buf: ?mtl.Buffer = null;
        var conv_snap: ?[]u8 = null;
        var delta_snap: ?[]u8 = null;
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
            const cs = try gpa.alloc(u8, c_tot);
            errdefer gpa.free(cs);
            const ds = try gpa.alloc(u8, d_tot);
            errdefer gpa.free(ds);
            conv_buf = cb;
            delta_buf = db;
            conv_snap = cs;
            delta_snap = ds;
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
            .hidden_tap = tap,
            .conv_snap = conv_snap,
            .delta_snap = delta_snap,
        };
    }

    pub fn snapshotRecurrent(c: *Cache) void {
        if (c.conv_states) |cb| if (c.conv_snap) |cs| @memcpy(cs, cb.contents()[0..cs.len]);
        if (c.delta_states) |db| if (c.delta_snap) |ds| @memcpy(ds, db.contents()[0..ds.len]);
        c.has_recurrent_snap = (c.conv_snap != null or c.delta_snap != null);
    }

    pub fn restoreRecurrent(c: *Cache) void {
        if (c.conv_states) |cb| if (c.conv_snap) |cs| @memcpy(cb.contents()[0..cs.len], cs);
        if (c.delta_states) |db| if (c.delta_snap) |ds| @memcpy(db.contents()[0..ds.len], ds);
    }

    pub fn deinit(c: *Cache, gpa: Allocator) void {
        if (c.delta_snap) |s| gpa.free(s);
        if (c.conv_snap) |s| gpa.free(s);
        c.hidden_tap.deinit(gpa);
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
    paged_kv: frontier.PagedKvTable,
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
        const cap_pages: u64 = if (capacity == 0) 0 else (@as(u64, capacity) - 1) / frontier.paged_kv_page_tokens + 1;
        const pool_pages: u32 = @intCast(@min(@as(u64, std.math.maxInt(u32)), @max(@as(u64, 64), cap_pages * 4)));
        var paged_kv = try frontier.PagedKvTable.init(gpa, pool_pages);
        errdefer paged_kv.deinit();
        const values = try gpa.alloc(f32, c.vocab);
        errdefer gpa.free(values);
        const sizes = [_]usize{
            16,                    h_bytes, h_bytes, h_bytes, q_bytes, kv_bytes, kv_bytes, q_bytes,
            m_bytes,               m_bytes, m_bytes, e_bytes, 64,      64,       h_bytes,  ops.argmax_blocks * 4,
            ops.argmax_blocks * 4,
        };
        var bufs: [sizes.len]mtl.Buffer = undefined;
        var built: usize = 0;
        errdefer for (bufs[0..built]) |buf| buf.deinit();
        for (sizes, 0..) |sz, i| {
            bufs[i] = try dev.buffer(sz, opts);
            built += 1;
        }
        const q_gate_buf: ?mtl.Buffer = if (c.attn_output_gate) try dev.buffer(2 * q_bytes, opts) else null;
        errdefer if (q_gate_buf) |buf| buf.deinit();
        const b = try gpa.create(Day0Backend);
        b.* = .{
            .gpa = gpa,
            .model = model,
            .myelin = myelin,
            .capacity = capacity,
            .paged_kv = paged_kv,
            .tok_id_buf = bufs[0],
            .hidden = bufs[1],
            .residual = bufs[2],
            .norm_out = bufs[3],
            .q_buf = bufs[4],
            .q_gate_buf = q_gate_buf,
            .k_buf = bufs[5],
            .v_buf = bufs[6],
            .attn_out = bufs[7],
            .mlp_gate = bufs[8],
            .mlp_up = bufs[9],
            .mlp_act = bufs[10],
            .moe_logits = bufs[11],
            .moe_ids = bufs[12],
            .moe_weights = bufs[13],
            .moe_exp_out = bufs[14],
            .argmax_vals = bufs[15],
            .argmax_ids = bufs[16],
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
            b.paged_kv.releaseStream(c.*.paged_slot);
            c.*.deinit(b.gpa);
            b.gpa.destroy(c.*);
        }
        b.caches.deinit(b.gpa);
        b.paged_kv.deinit();
        b.gpa.free(b.values);
        if (b.prefill_scratch) |*ps| ps.deinit();
        inline for (.{ b.gdn_out, b.gdn_y, b.gdn_b, b.gdn_a, b.gdn_z, b.gdn_qkv_act, b.gdn_qkv, b.q_gate_buf }) |opt| if (opt) |buf| buf.deinit();
        inline for (.{ b.argmax_ids, b.argmax_vals, b.moe_exp_out, b.moe_weights, b.moe_ids, b.moe_logits, b.mlp_act, b.mlp_up, b.mlp_gate, b.attn_out, b.v_buf, b.k_buf, b.q_buf, b.norm_out, b.residual, b.hidden, b.tok_id_buf }) |buf| buf.deinit();
        b.gpa.destroy(b);
    }

    pub fn facts(_: *const Day0Backend) lanes.Model {
        return .{
            .exact_width = frontier.max_verify_rows,
            .gpu_tokens = false,
            .hidden_rows = true,
            .batch_rows = frontier.max_verify_rows,
            .mtp = false,
            .speculate = true,
            .speculate_early = false,
            .drafts = frontier.max_verify_rows,
            .max_streams = frontier.paged_kv_max_streams,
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
                .features = featuresFn,
                .pool_stats = poolStatsFn,
                .stream_pages = streamPagesFn,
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
        if (b.caches.fetchRemove(stream)) |old| {
            b.paged_kv.releaseStream(old.value.paged_slot);
            old.value.deinit(b.gpa);
            b.gpa.destroy(old.value);
        }
        const slot = try b.paged_kv.allocStream(@intFromPtr(stream), @intCast(ids.len));
        errdefer b.paged_kv.releaseStream(slot);
        const cap: u32 = @intCast(@min(b.capacity, ids.len + stream.max_new + frontier.max_verify_rows + 2));
        const cache = try b.gpa.create(Cache);
        errdefer b.gpa.destroy(cache);
        cache.* = try Cache.init(b.gpa, b.model.device, b.model.cfg, cap);
        cache.paged_slot = slot;
        errdefer cache.deinit(b.gpa);
        const h: usize = b.model.cfg.hidden;
        if (ids.len > 1) if (b.model.prefill_kernels) |*pk| {
            if (b.prefill_scratch == null) b.prefill_scratch = try dp.PrefillScratch.init(b.model.device, b.model.cfg, dpk.max_prefill_chunk);
            var off: usize = 0;
            var last_take: usize = 1;
            while (off < ids.len) {
                if (stream.isCancelled()) return error.Cancelled;
                const take: usize = @min(ids.len - off, dpk.max_prefill_chunk);
                const is_last = off + take == ids.len;
                try dp.forwardChunk(b.model, b.myelin, pk, &b.prefill_scratch.?, cache.asState(), ids[off .. off + take], @intCast(off), is_last);
                off += take;
                last_take = take;
                cache.len = @intCast(off);
                lanes.prefill_widths.completed(b.gpa, stream, take);
            }
            cache.hidden_tap.reset(ids.len - 1);
            const h_slice = b.prefill_scratch.?.hidden.slice(u16, last_take * h);
            try cache.hidden_tap.captureRow(0, h_slice[(last_take - 1) * h .. last_take * h]);
            try b.caches.put(b.gpa, stream, cache);
            return;
        };
        for (ids, 0..) |tok, i| {
            if (stream.isCancelled()) return error.Cancelled;
            try b.forwardToken(cache, tok, @intCast(i), i + 1 == ids.len, false);
            cache.len = @intCast(i + 1);
            lanes.prefill_widths.completed(b.gpa, stream, 1);
        }
        cache.hidden_tap.reset(ids.len - 1);
        try cache.hidden_tap.captureRow(0, b.hidden.slice(u16, h));
        try b.caches.put(b.gpa, stream, cache);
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
        try b.paged_kv.growStream(cache.paged_slot, cache.len + 1);
        try b.forwardToken(cache, tok, cache.len, true, true);
        cache.hidden_tap.reset(cache.len);
        try cache.hidden_tap.captureRow(0, b.hidden.slice(u16, b.model.cfg.hidden));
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
        const h: usize = b.model.cfg.hidden;
        const words = (vocab + 31) / 32;
        for (windows, out) |w, o| {
            const n_rows = try frontier.SpecVerifyPlan.validateRows(w.rows());
            if (w.held > 0) return error.Day0NoHeld;
            if (o.sampled.len < n_rows or w.positions.len < n_rows) return error.InvalidVerifyWindow;
            const cache = b.caches.get(w.stream) orelse return error.UnknownDay0Stream;
            if (cache.len + n_rows > cache.capacity) return error.Day0ContextFull;
            try b.paged_kv.growStream(cache.paged_slot, cache.len + n_rows);

            cache.hidden_tap.reset(cache.len);
            cache.has_recurrent_snap = false;
            try b.forwardToken(cache, w.pending, cache.len, true, true);
            try cache.hidden_tap.captureRow(0, b.hidden.slice(u16, h));
            cache.len += 1;
            const m0 = if (w.masks.len >= words) w.masks[0..words] else &.{};
            o.sampled[0] = try b.draw(cache, w.stream.sampling, w.positions[0], m0);

            if (w.tokens.len > 0) {
                cache.snapshotRecurrent();
                for (w.tokens, 0..) |dtok, di| {
                    const row_i: u32 = @intCast(di + 1);
                    try b.forwardToken(cache, dtok, cache.len, true, true);
                    try cache.hidden_tap.captureRow(row_i, b.hidden.slice(u16, h));
                    cache.len += 1;
                    const off_m = @as(usize, row_i) * words;
                    const mr = if (w.masks.len >= off_m + words) w.masks[off_m .. off_m + words] else &.{};
                    o.sampled[row_i] = try b.draw(cache, w.stream.sampling, w.positions[row_i], mr);
                }
            }
        }
    }

    fn keepFn(ptr: *anyopaque, windows: []const be.Window, paths: []const []const u32) !void {
        const b = cast(ptr);
        for (windows, paths) |w, path| {
            const cache = b.caches.get(w.stream) orelse return error.UnknownDay0Stream;
            const drop = try frontier.SpecVerifyPlan.rollbackPrefix(path.len, w.rows(), &cache.len);
            b.paged_kv.truncateStream(cache.paged_slot, cache.len);
            if (drop > 0 and cache.has_recurrent_snap and path.len >= 1) {
                cache.restoreRecurrent();
                const replay_n = path.len - 1;
                if (replay_n > 0) {
                    const replay_start = cache.len - @as(u32, @intCast(replay_n));
                    for (0..replay_n) |ri| {
                        try b.forwardToken(cache, w.tokens[ri], replay_start + @as(u32, @intCast(ri)), false, false);
                    }
                }
            }
            cache.has_recurrent_snap = false;
        }
    }

    fn featuresFn(ptr: *anyopaque, stream: *lanes.Stream, _: []const u32, start: u64, count: u32) !be.Features {
        const b = cast(ptr);
        const cache = b.caches.get(stream) orelse return error.UnknownDay0Stream;
        const v = try cache.hidden_tap.featureView(start, count);
        return .{
            .buffer = v.buffer,
            .offset = v.offset,
            .rows = v.rows,
            .row_bytes = v.row_bytes,
            .space = .host,
            .dtype = .bf16,
            .ready = .none,
        };
    }

    fn poolStatsFn(ptr: *anyopaque) be.PoolStats {
        const st = cast(ptr).paged_kv.stats();
        return .{ .free_pages = st.free_pages, .total_pages = st.total_pages };
    }

    fn streamPagesFn(ptr: *anyopaque, stream: *lanes.Stream) u32 {
        const b = cast(ptr);
        const cache = b.caches.get(stream) orelse return 0;
        return b.paged_kv.streamPageCount(cache.paged_slot);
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
            b.paged_kv.releaseStream(e.value.paged_slot);
            e.value.deinit(b.gpa);
            b.gpa.destroy(e.value);
        }
    }
};
