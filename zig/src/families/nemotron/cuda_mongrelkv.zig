//! Nemotron-H CUDA CHSP atomic snapshot builder: pinned staging slab, lazy materialize, and GPU LRU.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const mk = core.mongrelkv;
const reuse = @import("cuda_reuse.zig");
const state = @import("cuda_state.zig");
const config = @import("config.zig");

pub const Handle = struct {
    saved: *anyopaque,
    at: u32,
};

pub const default_hydrated_cache_bytes: u64 = 256 * 1024 * 1024;
pub const default_hydrated_cache_entries: usize = 16;

/// Engine-lifetime Nemotron-H MongrelKV state: pinned staging slab + bounded GPU hydrated cache.
pub const State = struct {
    pin_buf: ?cuda.HostBuffer = null,
    pin_event: ?cuda.Event = null,
    pin_pending: bool = false,
    cache: mk.HydratedCache(*anyopaque),

    pub fn init(gpa: std.mem.Allocator, max_bytes: u64, max_entries: usize) State {
        return .{ .cache = mk.HydratedCache(*anyopaque).init(gpa, max_bytes, max_entries) };
    }

    pub fn deinit(self: *State, target: *reuse.Target) void {
        self.cache.deinit(target, dropCached);
        if (self.pin_pending) if (self.pin_event) |ev| ev.synchronize() catch {};
        if (self.pin_event) |*ev| ev.deinit();
        if (self.pin_buf) |*b| b.free();
        self.pin_buf = null;
        self.pin_event = null;
        self.pin_pending = false;
    }

    fn acquirePinned(self: *State, d: *const cuda.Driver, need: usize) !?[]align(16) u8 {
        if (need == 0) return null;
        if (self.pin_pending) {
            try self.pin_event.?.synchronize();
            self.pin_pending = false;
        }
        if (self.pin_event == null) self.pin_event = cuda.Event.init(d, false) catch null;
        if (self.pin_event == null) return null;
        const aligned = std.mem.alignForward(usize, @max(need, 4096), 4096);
        if (self.pin_buf == null or self.pin_buf.?.bytes.len < aligned) {
            if (self.pin_buf) |*old| {
                old.free();
                self.pin_buf = null;
            }
            self.pin_buf = cuda.HostBuffer.alloc(d, aligned) catch null;
        }
        return if (self.pin_buf) |*hb| hb.bytes[0..need] else null;
    }
};

fn dropCached(target: *reuse.Target, saved: *anyopaque) void {
    reuse.drop(target, saved);
}

/// Build or reuse a Nemotron-H CUDA snapshot from a validated CHSP page; caller frees via dropSnap.
pub fn stageAndBuild(
    gpa: std.mem.Allocator,
    target: *reuse.Target,
    mk_state: *State,
    page: *const mk.StagedPage,
) anyerror!Handle {
    if (page.format != .chsp) return error.UnsupportedArchitecture;
    if (target.head != null) return error.MongrelKvUnsupportedWithMtpHead;
    if (target.e.n_draft_taps != 0) return error.MongrelKvUnsupportedWithDrafter;

    const hkey = mk.HydratedKey.fromStaged(page, 0, page.n_tokens);
    if (mk_state.cache.acquire(hkey)) |hit| {
        return .{ .saved = hit.value, .at = hit.at };
    }

    var diag: mk.Diag = .{};
    var materialized: ?mk.StagedPage = null;
    defer if (materialized) |*mp| mp.deinit(gpa);
    const eff_page: *const mk.StagedPage = if (page.metadata_only) blk: {
        materialized = try mk.materializeStagedPage(gpa, page, &diag);
        break :blk &materialized.?;
    } else page;

    const c = target.e.c;
    const n_mamba: u32 = @intCast(c.count(.mamba));
    const n_attn: u32 = @intCast(c.count(.attention));

    if (c.layers > config.max_layers) return error.GeometryMismatch;
    var kinds_buf: [config.max_layers]mk.NemotronLayerKind = undefined;
    for (0..c.layers) |li| {
        kinds_buf[li] = switch (c.kinds[li]) {
            .mamba => .mamba,
            .moe => .moe,
            .attention => .attention,
        };
    }

    const spec: mk.NemotronSpec = .{
        .hidden = @intCast(c.hidden),
        .layers = @intCast(c.layers),
        .n_mamba = n_mamba,
        .n_attn = n_attn,
        .mamba_heads = @intCast(c.mamba_heads),
        .mamba_head_dim = @intCast(c.mamba_head_dim),
        .groups = @intCast(c.groups),
        .state = @intCast(c.state),
        .conv_kernel = @intCast(c.conv_kernel),
        .heads = @intCast(c.heads),
        .kv_heads = @intCast(c.kv_heads),
        .head_dim = @intCast(c.head_dim),
        .vocab = @intCast(c.vocab),
        .context = @intCast(target.e.max_len),
        .layer_kinds = kinds_buf[0..c.layers],
    };

    const n_pos_u32 = try mk.validateNemotronChsp(eff_page, spec, &diag);
    const n_pos: usize = n_pos_u32;
    if (n_pos == 0 or n_pos >= target.e.max_len) return error.GeometryMismatch;

    const m_planes = state.mambaPlanes(c);
    const row_bytes = state.kvRowBytes(c);
    const layer_kv_bytes = n_pos * row_bytes;
    const total_k_bytes = @as(usize, n_attn) * layer_kv_bytes;
    const total_kv_bytes = total_k_bytes * 2;
    const ssm_bytes_len = m_planes[0];
    const conv_bytes_len = m_planes[1];
    if (ssm_bytes_len != @as(usize, n_mamba) * @as(usize, c.mamba_heads) * c.mamba_head_dim * c.state * 4) return error.GeometryMismatch;
    if (conv_bytes_len != @as(usize, n_mamba) * @as(usize, c.conv_kernel - 1) * spec.convDim() * 2) return error.GeometryMismatch;
    const total_need = total_kv_bytes + ssm_bytes_len + conv_bytes_len;

    const copy = try reuse.blank(target, n_pos);
    errdefer reuse.drop(target, copy);
    reuse.setWords(copy, .{ 0, 0 });

    // Fast path 1: pinned-host snapshot (`copy.host != null`) — stage directly into snapshot's pinned buffer.
    if (copy.host) |h| {
        if (h.bytes.len >= total_need and
            (@intFromPtr(h.bytes.ptr) & 3) == 0 and
            (total_k_bytes & 1) == 0 and
            (total_kv_bytes & 3) == 0 and
            (ssm_bytes_len & 1) == 0)
        {
            const k_dst: []u16 = @alignCast(std.mem.bytesAsSlice(u16, h.bytes[0..total_k_bytes]));
            const v_dst: []u16 = @alignCast(std.mem.bytesAsSlice(u16, h.bytes[total_k_bytes..total_kv_bytes]));
            const ssm_dst: []f32 = @alignCast(std.mem.bytesAsSlice(f32, h.bytes[total_kv_bytes..][0..ssm_bytes_len]));
            const conv_dst: []u16 = @alignCast(std.mem.bytesAsSlice(u16, h.bytes[total_kv_bytes + ssm_bytes_len ..][0..conv_bytes_len]));
            try mk.stageNemotronChspInto(eff_page, spec, .{
                .ssm_f32 = ssm_dst,
                .conv_bf16 = conv_dst,
                .k_bf16 = k_dst,
                .v_bf16 = v_dst,
            }, &diag);
            _ = mk_state.cache.insertAndAcquire(hkey, copy, n_pos_u32, reuse.held(copy), target, dropCached) catch false;
            return .{ .saved = copy, .at = n_pos_u32 };
        }
    }

    // Fast path 2: device-backed snapshot — stage all 4 planes into ONE reusable pinned slab and upload async!
    if (copy.host == null and
        (total_k_bytes & 1) == 0 and
        (total_kv_bytes & 3) == 0 and
        (ssm_bytes_len & 1) == 0)
    {
        if (try mk_state.acquirePinned(target.e.ctx.d, total_need)) |slab| {
            const k_dst: []u16 = @alignCast(std.mem.bytesAsSlice(u16, slab[0..total_k_bytes]));
            const v_dst: []u16 = @alignCast(std.mem.bytesAsSlice(u16, slab[total_k_bytes..total_kv_bytes]));
            const ssm_dst: []f32 = @alignCast(std.mem.bytesAsSlice(f32, slab[total_kv_bytes..][0..ssm_bytes_len]));
            const conv_dst: []u16 = @alignCast(std.mem.bytesAsSlice(u16, slab[total_kv_bytes + ssm_bytes_len ..][0..conv_bytes_len]));
            try mk.stageNemotronChspInto(eff_page, spec, .{
                .ssm_f32 = ssm_dst,
                .conv_bf16 = conv_dst,
                .k_bf16 = k_dst,
                .v_bf16 = v_dst,
            }, &diag);
            const d = target.e.ctx.d;
            const sh = target.e.stream.handle;
            if (total_kv_bytes > 0) {
                if (total_kv_bytes > copy.kv.len) return error.SnapshotSize;
                try d.check(d.api.cuMemcpyHtoDAsync_v2(copy.kv.ptr, slab.ptr, total_kv_bytes, sh), "nemotron mongrelkv kv upload");
            }
            if (ssm_bytes_len + conv_bytes_len > 0) {
                if (ssm_bytes_len + conv_bytes_len > copy.mamba.len) return error.SnapshotSize;
                try d.check(d.api.cuMemcpyHtoDAsync_v2(copy.mamba.ptr, slab.ptr + total_kv_bytes, ssm_bytes_len + conv_bytes_len, sh), "nemotron mongrelkv mamba upload");
            }
            try mk_state.pin_event.?.record(target.e.stream);
            mk_state.pin_pending = true;
            _ = mk_state.cache.insertAndAcquire(hkey, copy, n_pos_u32, reuse.held(copy), target, dropCached) catch false;
            return .{ .saved = copy, .at = n_pos_u32 };
        }
    }

    // Fallback when pinned slab allocation is unavailable.
    var hyd = try mk.stageNemotronChsp(gpa, eff_page, spec, &diag);
    defer hyd.deinit(gpa);
    const ssm_bytes = std.mem.sliceAsBytes(hyd.ssm_f32);
    const conv_bytes = std.mem.sliceAsBytes(hyd.conv_bf16);
    const k_bytes = std.mem.sliceAsBytes(hyd.k_bf16);
    const v_bytes = std.mem.sliceAsBytes(hyd.v_bf16);
    if (ssm_bytes.len != ssm_bytes_len or conv_bytes.len != conv_bytes_len or
        k_bytes.len != total_k_bytes or v_bytes.len != total_k_bytes)
    {
        return error.GeometryMismatch;
    }
    if (total_k_bytes > 0) {
        try reuse.hostCopy(target, copy, false, 0, @constCast(k_bytes), false);
        try reuse.hostCopy(target, copy, false, total_k_bytes, @constCast(v_bytes), false);
    }
    if (ssm_bytes.len > 0) try reuse.hostCopy(target, copy, true, 0, @constCast(ssm_bytes), false);
    if (conv_bytes.len > 0) try reuse.hostCopy(target, copy, true, ssm_bytes.len, @constCast(conv_bytes), false);
    try reuse.settle(target);
    _ = mk_state.cache.insertAndAcquire(hkey, copy, hyd.n_pos, reuse.held(copy), target, dropCached) catch false;
    return .{ .saved = copy, .at = hyd.n_pos };
}

pub fn dropSnap(mk_state: *State, target: *reuse.Target, saved: *anyopaque) void {
    if (mk_state.cache.release(saved, target, dropCached)) return;
    reuse.drop(target, saved);
}
