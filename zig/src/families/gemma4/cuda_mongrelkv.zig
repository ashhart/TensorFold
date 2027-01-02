//! Gemma 4 CUDA MKKV atomic snapshot builder: lossless full-layer BF16 hydration, pinned pool, and GPU LRU.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const mk = core.mongrelkv;
const cfg = @import("config_base.zig").WithWidths(@import("cuda_widths.zig"));
const fwd = @import("cuda_forward.zig");
const be = @import("cuda_backend.zig");
const snap = @import("cuda_snap.zig");

pub const Handle = struct {
    saved: *anyopaque,
    at: u32,
};

pub const default_hydrated_cache_bytes: u64 = 256 * 1024 * 1024;
pub const default_hydrated_cache_entries: usize = 16;

/// Reusable 2-slab event-synced pinned host staging pool (eliminates per-request pageable alloc + sync storm).
pub const PinnedStagePool = struct {
    const Slab = struct {
        buf: ?cuda.HostBuffer = null,
        event: ?cuda.Event = null,
        pending: bool = false,

        fn deinit(self: *Slab) void {
            if (self.pending) if (self.event) |ev| ev.synchronize() catch {};
            if (self.event) |*ev| ev.deinit();
            if (self.buf) |*b| b.free();
            self.* = .{};
        }
    };

    slabs: [2]Slab = .{ .{}, .{} },
    next: usize = 0,

    pub fn deinit(self: *PinnedStagePool) void {
        for (&self.slabs) |*s| s.deinit();
    }

    pub const Acquired = struct {
        bytes: []align(16) u8,
        slab: ?*Slab,
        fallback_gpa: ?std.mem.Allocator = null,

        pub fn markQueuedOrSync(self: *Acquired, s: cuda.Stream) !void {
            if (self.slab) |sl| {
                try sl.event.?.record(s);
                sl.pending = true;
            } else {
                try s.synchronize();
            }
        }

        pub fn releaseFallback(self: *Acquired) void {
            if (self.fallback_gpa) |gpa| {
                gpa.free(self.bytes);
                self.fallback_gpa = null;
            }
        }
    };

    /// Acquire an aligned staging slice of `nbytes` (prefers reusable pinned slab; falls back cleanly on pinned cap).
    pub fn acquire(self: *PinnedStagePool, gpa: std.mem.Allocator, d: *const cuda.Driver, nbytes: usize) !Acquired {
        if (nbytes == 0) return .{ .bytes = &.{}, .slab = null };
        const idx = self.next;
        self.next ^= 1;
        const sl = &self.slabs[idx];
        if (sl.pending) {
            try sl.event.?.synchronize();
            sl.pending = false;
        }
        if (sl.event == null) {
            sl.event = cuda.Event.init(d, false) catch null;
        }
        if (sl.event != null) {
            const need = std.mem.alignForward(usize, @max(nbytes, 4096), 4096);
            if (sl.buf == null or sl.buf.?.bytes.len < need) {
                if (sl.buf) |*old| {
                    old.free();
                    sl.buf = null;
                }
                sl.buf = cuda.HostBuffer.alloc(d, need) catch null;
            }
            if (sl.buf) |*hb| {
                return .{ .bytes = hb.bytes[0..nbytes], .slab = sl };
            }
        }
        const fb = try gpa.alignedAlloc(u8, .@"16", nbytes);
        return .{ .bytes = fb, .slab = null, .fallback_gpa = gpa };
    }
};

/// Engine-lifetime Gemma 4 MongrelKV state: pinned staging pool + bounded refcounted GPU hydrated cache.
pub const State = struct {
    pool: PinnedStagePool = .{},
    cache: mk.HydratedCache(*snap.Saved),

    pub fn init(gpa: std.mem.Allocator, max_bytes: u64, max_entries: usize) State {
        return .{ .cache = mk.HydratedCache(*snap.Saved).init(gpa, max_bytes, max_entries) };
    }

    pub fn deinit(self: *State, gb: *be.Gemma) void {
        self.cache.deinit(gb, dropCachedSnap);
        self.pool.deinit();
    }
};

fn dropCachedSnap(gb: *be.Gemma, saved: *snap.Saved) void {
    gb.dropState(saved);
}

fn isGemma4Global(lid: u32) bool {
    return cfg.global(@intCast(lid));
}

fn buildSpec(m: *const fwd.Model, own_layers: usize, glob_buf: *[cfg.max_layers]bool) mk.Gemma4Spec {
    for (0..own_layers) |i| glob_buf[i] = cfg.global(i);
    return .{
        .n_layers = @intCast(own_layers),
        .global_kv_heads = @intCast(m.geo.global_kv_heads),
        .sliding_kv_heads = @intCast(m.geo.sliding_kv_heads),
        .global_head_dim = cfg.global_dim,
        .sliding_head_dim = cfg.sliding_dim,
        .global_rope_dim = cfg.global_rotated * 2,
        .global_rope_theta = cfg.global_theta,
        .context = @intCast(m.context),
        .v_only = m.v_only,
        .k_eq_v = m.geo.keys_are_values,
        .is_global_fn = isGemma4Global,
        .is_global_slice = glob_buf[0..own_layers],
    };
}

/// Build or reuse a Gemma 4 CUDA snapshot from a validated lossless full-layer BF16 MKKV page.
pub fn stageAndBuild(
    gpa: std.mem.Allocator,
    m: *const fwd.Model,
    gb: *be.Gemma,
    s: cuda.Stream,
    state: *State,
    page: *const mk.StagedPage,
) anyerror!Handle {
    if (page.format != .mkkv) return error.UnsupportedArchitecture;
    if (m.v_only or m.geo.sliding_kv_heads != m.geo.global_kv_heads) return error.UnsupportedArchitecture;
    if (gb.keeper != null or gb.relocated != null) return error.MongrelKvUnsupportedWithDrafter;
    // Standalone hydration without a base prefix snapshot must start at position 0 (preventing left-gap leakage).
    if (page.pos_offset != 0) return error.InvalidRequest;

    const hkey = mk.HydratedKey.fromStaged(page, 0, page.n_tokens);
    if (state.cache.acquire(hkey)) |hit| {
        return .{ .saved = hit.value, .at = hit.at };
    }

    var diag: mk.Diag = .{};
    var materialized: ?mk.StagedPage = null;
    defer if (materialized) |*mp| mp.deinit(gpa);
    const eff_page: *const mk.StagedPage = if (page.metadata_only) blk: {
        materialized = try mk.materializeStagedPage(gpa, page, &diag);
        break :blk &materialized.?;
    } else page;

    const own_layers = fwd.pages.ownLayers(m);
    if (own_layers == 0 or own_layers > cfg.max_layers) return error.GeometryMismatch;

    var glob_buf: [cfg.max_layers]bool = undefined;
    const spec = buildSpec(m, own_layers, &glob_buf);

    const val = try mk.validateGemma4Mkkv(gpa, eff_page, spec, &diag);

    const from_pos: u32 = eff_page.pos_offset;
    const at_pos: u32 = std.math.add(u32, from_pos, val.n_tokens) catch return error.GeometryMismatch;
    if (val.n_tokens == 0 or at_pos >= m.context) return error.GeometryMismatch;
    const unaligned_from = (from_pos != 0);

    const k = try stageSliceIntoSaved(
        gpa,
        m,
        s,
        &state.pool,
        eff_page,
        spec,
        own_layers,
        0,
        val.n_tokens,
        from_pos,
        at_pos,
        unaligned_from,
        null,
        &diag,
    );
    errdefer snap.drop(gpa, s, k);

    _ = state.cache.insertAndAcquire(hkey, k, at_pos, k.buf.len, gb, dropCachedSnap) catch false;
    return .{ .saved = k, .at = at_pos };
}

/// Issue 4 lossless partial-overlap slice-injection (delta_pos == 0) atop borrowed base_saved.
pub fn stageAndBuildSlice(
    gpa: std.mem.Allocator,
    m: *const fwd.Model,
    gb: *be.Gemma,
    s: cuda.Stream,
    state: *State,
    page: *const mk.StagedPage,
    base_saved: *anyopaque,
    plan: mk.MkkvOverlapPlan,
) anyerror!Handle {
    if (page.format != .mkkv) return error.UnsupportedArchitecture;
    if (m.v_only or m.geo.sliding_kv_heads != m.geo.global_kv_heads) return error.UnsupportedArchitecture;
    if (gb.keeper != null or gb.relocated != null) return error.MongrelKvUnsupportedWithDrafter;
    const valid_kind = plan.kind == .partial_slice or (plan.kind == .full_load and page.pos_offset > 0);
    if (!valid_kind or plan.load_tokens == 0 or plan.end_token >= m.context) {
        return error.GeometryMismatch;
    }

    var diag: mk.Diag = .{};
    var materialized: ?mk.StagedPage = null;
    defer if (materialized) |*mp| mp.deinit(gpa);
    const eff_page: *const mk.StagedPage = if (page.metadata_only) blk: {
        materialized = try mk.materializeStagedPage(gpa, page, &diag);
        break :blk &materialized.?;
    } else page;

    const own_layers = fwd.pages.ownLayers(m);
    if (own_layers == 0 or own_layers > cfg.max_layers) return error.GeometryMismatch;

    var glob_buf: [cfg.max_layers]bool = undefined;
    const spec = buildSpec(m, own_layers, &glob_buf);

    _ = try mk.validateGemma4Mkkv(gpa, eff_page, spec, &diag);

    const base_ptr: *const snap.Saved = @ptrCast(@alignCast(base_saved));
    if (base_ptr.at != plan.dst_token_start or base_ptr.from != 0 or base_ptr.blob.len != 0) {
        return error.GeometryMismatch;
    }
    const k = try stageSliceIntoSaved(
        gpa,
        m,
        s,
        &state.pool,
        eff_page,
        spec,
        own_layers,
        plan.src_token_start,
        plan.load_tokens,
        plan.dst_token_start,
        plan.end_token,
        true,
        base_ptr,
        &diag,
    );
    return .{ .saved = k, .at = plan.end_token };
}

fn stageSliceIntoSaved(
    gpa: std.mem.Allocator,
    m: *const fwd.Model,
    s: cuda.Stream,
    pool: *PinnedStagePool,
    eff_page: *const mk.StagedPage,
    spec: mk.Gemma4Spec,
    own_layers: usize,
    src_start: u32,
    load_tokens: u32,
    dst_from: u32,
    dst_at: u32,
    unaligned_from: bool,
    base_saved: ?*const snap.Saved,
    diag: *mk.Diag,
) anyerror!*snap.Saved {
    const mkkv = &eff_page.payload.mkkv;
    var layer_hd: [cfg.max_layers]?u32 = @splat(null);
    for (mkkv.layers) |l| {
        if (l.layer_id >= own_layers) return error.GeometryMismatch;
        layer_hd[l.layer_id] = l.head_dim;
    }

    const total_bytes: usize = @intCast(snap.copyBytesSliced(m, dst_at, dst_from, unaligned_from));
    const swa_first_default: usize = if (unaligned_from)
        @max(@as(usize, dst_at) - snap.tail(dst_at), @as(usize, dst_from))
    else
        @as(usize, dst_at) - snap.tail(dst_at);

    var check_cursor: usize = 0;
    for (0..own_layers) |i| {
        const is_g = cfg.global(i);
        const hd = layer_hd[i] orelse return error.GeometryMismatch;
        const rb = snap.rowBytes(m, i);
        if (rb != @as(usize, mkkv.n_kv_heads) * @as(usize, hd) * 2) return error.GeometryMismatch;
        const rows: usize = if (is_g) load_tokens else @as(usize, dst_at) - swa_first_default;
        check_cursor += 2 * rows * rb;
    }
    if (check_cursor != total_bytes) return error.GeometryMismatch;

    var staged_host = try pool.acquire(gpa, m.d, total_bytes);
    defer staged_host.releaseFallback();

    var targets_buf: [cfg.max_layers]mk.Gemma4LayerTarget = undefined;
    var target_n: usize = 0;
    var cursor: usize = 0;
    for (0..own_layers) |i| {
        const is_g = cfg.global(i);
        const rb = snap.rowBytes(m, i);
        const row_start: u32 = if (is_g)
            src_start
        else
            src_start + @as(u32, @intCast(swa_first_default - @as(usize, dst_from)));
        const row_count: u32 = if (is_g)
            load_tokens
        else
            @intCast(@as(usize, dst_at) - swa_first_default);
        const plane_bytes = @as(usize, row_count) * rb;
        if ((cursor & 1) != 0 or (plane_bytes & 1) != 0) return error.GeometryMismatch;
        const k_bf16: []u16 = @alignCast(std.mem.bytesAsSlice(u16, staged_host.bytes[cursor..][0..plane_bytes]));
        cursor += plane_bytes;
        const v_bf16: []u16 = @alignCast(std.mem.bytesAsSlice(u16, staged_host.bytes[cursor..][0..plane_bytes]));
        cursor += plane_bytes;
        targets_buf[target_n] = .{
            .layer_id = @intCast(i),
            .row_start = row_start,
            .row_count = row_count,
            .k_bf16 = k_bf16,
            .v_bf16 = v_bf16,
        };
        target_n += 1;
    }
    if (cursor != total_bytes) return error.GeometryMismatch;

    try mk.stageGemma4MkkvInto(gpa, eff_page, spec, targets_buf[0..target_n], diag);

    const k = try snap.blankSliced(gpa, m, dst_at, dst_from, unaligned_from, 0);
    errdefer snap.drop(gpa, s, k);
    k.base_saved = base_saved;

    if (total_bytes > 0) {
        try m.d.check(m.d.api.cuMemcpyHtoDAsync_v2(k.buf.ptr, staged_host.bytes.ptr, total_bytes, s.handle), "gemma4 mongrelkv upload");
        try staged_host.markQueuedOrSync(s);
    }
    return k;
}

pub fn dropSnap(state: *State, gb: *be.Gemma, saved: *anyopaque) void {
    const ptr: *snap.Saved = @ptrCast(@alignCast(saved));
    if (state.cache.release(ptr, gb, dropCachedSnap)) return;
    gb.dropState(ptr);
}
