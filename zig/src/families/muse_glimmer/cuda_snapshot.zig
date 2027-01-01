//! Host-RAM prompt-cache KV snapshot save/restore for Muse-Glimmer-1.5-30B CUDA (pinned async staging).
const std = @import("std");
const cuda = @import("cuda");
const cfg_mod = @import("cuda_config.zig");
const kv_mod = @import("cuda_kv.zig");
const df2_mod = @import("cuda_dflash2.zig");
const fwd = @import("cuda_forward.zig");
const tp = @import("cuda_tp.zig");

const Config = cfg_mod.Config;
const KvCache = kv_mod.KvCache;
const Drafter = df2_mod.Drafter;

pub const RingSpans = struct {
    start_slot: usize,
    first_rows: usize,
    second_rows: usize,
};

/// Compute 1 or 2 contiguous ring-buffer spans holding the `kept` live rows `[at - kept, at)`.
pub fn ringSpans(at: u32, window: usize, ring_slots: usize) RingSpans {
    const kept: usize = @min(@as(usize, at), window);
    if (kept == 0 or ring_slots == 0) return .{ .start_slot = 0, .first_rows = 0, .second_rows = 0 };
    const lo: usize = @as(usize, at) - kept;
    const start_slot: usize = lo % ring_slots;
    const first_rows: usize = @min(kept, ring_slots - start_slot);
    return .{
        .start_slot = start_slot,
        .first_rows = first_rows,
        .second_rows = kept - first_rows,
    };
}

pub const Snap = struct {
    id: u64 = 0,
    at: u32,
    has_drafter: bool,
    kv_bytes: []u8,
    last_logits: ?[]f32 = null,
    last_pick: fwd.Pick = .{ .token = 0, .nonfinite = false },
    tp_id: u64 = 0, // at --tp, the id the other ranks keep their shards of this snapshot under
    link: ?*tp.Link = null,

    pub fn charge(s: *const Snap) u64 {
        const lbytes: u64 = if (s.last_logits) |lg| @as(u64, lg.len) * @sizeOf(f32) else 0;
        return @as(u64, s.kv_bytes.len) + lbytes;
    }

    pub fn deinit(s: *Snap, gpa: std.mem.Allocator) void {
        if (s.link) |l| l.drop(s.tp_id);
        gpa.free(s.kv_bytes);
        if (s.last_logits) |lg| gpa.free(lg);
        gpa.destroy(s);
    }
};

/// Exact byte bound for a host-RAM snapshot at position `at` (target KV, DFlash-2 KV, and logits).
pub fn bound(cfg: *const Config, dr_opt: ?*const Drafter, at: u32) u64 {
    const kv_row: u64 = @as(u64, cfg.kv_heads) * @as(u64, cfg.head_dim) * cfg.dtype.byteSize();
    const slide_kept: u64 = @min(@as(u64, at), @as(u64, cfg.sliding_window));
    var full_layers: u64 = 0;
    var slide_layers: u64 = 0;
    for (0..cfg.layers) |li| {
        if (cfg.isFull(li)) full_layers += 1 else slide_layers += 1;
    }
    var total: u64 = (full_layers * @as(u64, at) + slide_layers * slide_kept) * kv_row * 2;
    if (dr_opt) |dr| {
        const df_row: u64 = @as(u64, dr.c.kvDim()) * 2;
        const df_kept: u64 = @min(@as(u64, at), @as(u64, dr.c.sliding_window));
        total += @as(u64, dr.c.layers) * df_kept * df_row * 2;
    }
    return total + @as(u64, cfg.vocab) * @sizeOf(f32);
}

fn uploadBytes(d: *const cuda.Driver, dst: u64, bytes: []const u8) !void {
    if (bytes.len == 0) return;
    try d.check(d.api.cuMemcpyHtoD_v2(dst, bytes.ptr, bytes.len), "cuMemcpyHtoD");
}

const PinnedSave = struct {
    d: *const cuda.Driver,
    s: cuda.Stream,
    stage: ?[]u8,
    pending_dst: [256][]u8 = undefined,
    pending_off: [256]usize = undefined,
    pending_n: usize = 0,
    used: usize = 0,

    fn abandon(p: *PinnedSave) void {
        if (p.used == 0 and p.pending_n == 0) return;
        p.s.synchronize() catch {};
        p.pending_n = 0;
        p.used = 0;
    }

    fn flush(p: *PinnedSave) !void {
        if (p.pending_n == 0) return;
        const st = p.stage.?;
        try p.s.synchronize();
        for (0..p.pending_n) |i| {
            const dst = p.pending_dst[i];
            @memcpy(dst, st[p.pending_off[i]..][0..dst.len]);
        }
        p.pending_n = 0;
        p.used = 0;
    }

    fn copy(p: *PinnedSave, dev_src: u64, dst: []u8) !void {
        if (dst.len == 0) return;
        const st = p.stage orelse {
            try cuda.memory.download(p.d, dev_src, dst);
            return;
        };
        var at: usize = 0;
        while (at < dst.len) {
            if (p.used == st.len or p.pending_n == p.pending_dst.len) try p.flush();
            const take = @min(dst.len - at, st.len - p.used);
            const off = p.used;
            try p.d.check(
                p.d.api.cuMemcpyDtoHAsync_v2(st.ptr + off, dev_src + @as(u64, at), take, p.s.handle),
                "cuMemcpyDtoHAsync",
            );
            p.pending_dst[p.pending_n] = dst[at..][0..take];
            p.pending_off[p.pending_n] = off;
            p.pending_n += 1;
            p.used += take;
            at += take;
        }
    }
};

const PinnedRestore = struct {
    d: *const cuda.Driver,
    s: cuda.Stream,
    stage: ?[]u8,
    used: usize = 0,

    fn abandon(p: *PinnedRestore) void {
        if (p.used == 0) return;
        p.s.synchronize() catch {};
        p.used = 0;
    }

    fn flush(p: *PinnedRestore) !void {
        if (p.used == 0) return;
        try p.s.synchronize();
        p.used = 0;
    }

    fn copy(p: *PinnedRestore, dev_dst: u64, src: []const u8) !void {
        if (src.len == 0) return;
        const st = p.stage orelse {
            try uploadBytes(p.d, dev_dst, src);
            return;
        };
        var at: usize = 0;
        while (at < src.len) {
            if (p.used == st.len) try p.flush();
            const take = @min(src.len - at, st.len - p.used);
            const off = p.used;
            @memcpy(st[off..][0..take], src[at..][0..take]);
            try p.d.check(
                p.d.api.cuMemcpyHtoDAsync_v2(dev_dst + @as(u64, at), st.ptr + off, take, p.s.handle),
                "cuMemcpyHtoDAsync",
            );
            p.used += take;
            at += take;
        }
    }
};

fn copyRingSave(p: *PinnedSave, dev_base: u64, host_buf: []u8, off: *usize, spans: RingSpans, row_bytes: usize) !void {
    const b1 = spans.first_rows * row_bytes;
    if (b1 > 0) {
        try p.copy(dev_base + @as(u64, spans.start_slot) * @as(u64, row_bytes), host_buf[off.*..][0..b1]);
        off.* += b1;
    }
    const b2 = spans.second_rows * row_bytes;
    if (b2 > 0) {
        try p.copy(dev_base, host_buf[off.*..][0..b2]);
        off.* += b2;
    }
}

fn copyRingRestore(p: *PinnedRestore, dev_base: u64, host_buf: []const u8, off: *usize, spans: RingSpans, row_bytes: usize) !void {
    const b1 = spans.first_rows * row_bytes;
    if (b1 > 0) {
        try p.copy(dev_base + @as(u64, spans.start_slot) * @as(u64, row_bytes), host_buf[off.*..][0..b1]);
        off.* += b1;
    }
    const b2 = spans.second_rows * row_bytes;
    if (b2 > 0) {
        try p.copy(dev_base, host_buf[off.*..][0..b2]);
        off.* += b2;
    }
}

/// Download live target KV (and optional DFlash-2 ring KV + logits) for `slot` at position `at`.
pub fn save(
    gpa: std.mem.Allocator,
    kv: *const KvCache,
    dr_opt: ?*const Drafter,
    s: cuda.Stream,
    slot: usize,
    at: u32,
    last_logits_dev: u64,
    last_pick: fwd.Pick,
    save_logits: bool,
    stage_opt: ?[]u8,
) !*Snap {
    const cfg = &kv.config;
    if (at == 0 or at > kv.plan.context) return error.NotAtMark;
    try s.synchronize();

    const kv_row: usize = cfg.kv_heads * cfg.head_dim * @as(usize, @intCast(cfg.dtype.byteSize()));
    const slide_kept: usize = @min(@as(usize, at), cfg.sliding_window);
    var total_kv: usize = 0;
    for (0..cfg.layers) |li| {
        const rows: usize = if (cfg.isFull(li)) @as(usize, at) else slide_kept;
        total_kv += rows * kv_row * 2;
    }
    if (dr_opt) |dr| {
        const df_row: usize = @as(usize, dr.c.kvDim()) * 2;
        const df_kept: usize = @min(@as(usize, at), @as(usize, dr.c.sliding_window));
        total_kv += @as(usize, dr.c.layers) * df_kept * df_row * 2;
    }

    const snap = try gpa.create(Snap);
    errdefer gpa.destroy(snap);
    const kv_buf = try gpa.alloc(u8, total_kv);
    errdefer gpa.free(kv_buf);
    const logits_opt: ?[]f32 = if (save_logits and last_logits_dev != 0) try gpa.alloc(f32, cfg.vocab) else null;
    errdefer if (logits_opt) |lg| gpa.free(lg);

    var ps: PinnedSave = .{ .d = kv.d, .s = s, .stage = stage_opt };
    errdefer ps.abandon();
    var off: usize = 0;
    const full_bytes: usize = @as(usize, at) * kv_row;
    for (0..cfg.layers) |li| {
        if (cfg.isFull(li)) {
            try ps.copy(kv.kPtr(slot, li), kv_buf[off..][0..full_bytes]);
            off += full_bytes;
            try ps.copy(kv.vPtr(slot, li), kv_buf[off..][0..full_bytes]);
            off += full_bytes;
        } else {
            const spans = ringSpans(at, cfg.sliding_window, @intCast(kv.slotsForLayer(li)));
            try copyRingSave(&ps, kv.kPtr(slot, li), kv_buf, &off, spans, kv_row);
            try copyRingSave(&ps, kv.vPtr(slot, li), kv_buf, &off, spans, kv_row);
        }
    }

    if (dr_opt) |dr| {
        const df_row: usize = @as(usize, dr.c.kvDim()) * 2;
        const slot_bytes: u64 = @as(u64, dr.ring_size) * @as(u64, df_row);
        const spans = ringSpans(at, dr.c.sliding_window, dr.ring_size);
        for (0..dr.c.layers) |li| {
            const k_base = dr.kc[li] + @as(u64, slot) * slot_bytes;
            const v_base = dr.vc[li] + @as(u64, slot) * slot_bytes;
            try copyRingSave(&ps, k_base, kv_buf, &off, spans, df_row);
            try copyRingSave(&ps, v_base, kv_buf, &off, spans, df_row);
        }
    }

    if (logits_opt) |lg| {
        try ps.copy(last_logits_dev, std.mem.sliceAsBytes(lg));
    }
    try ps.flush();

    snap.* = .{
        .at = at,
        .has_drafter = dr_opt != null,
        .kv_bytes = kv_buf,
        .last_logits = logits_opt,
        .last_pick = last_pick,
    };
    if (kv.tp) |t| if (t.rank() == 0) {
        snap.tp_id = try t.saved(slot, at);
        snap.link = t;
    };
    return snap;
}

/// Upload only `last_logits` for a resident VRAM slot hit (0 bytes of KV uploaded).
pub fn restoreLogitsOnly(d: *const cuda.Driver, s: cuda.Stream, snap: *const Snap, last_logits_dev: u64, stage_opt: ?[]u8) !void {
    const lg = snap.last_logits orelse return;
    if (last_logits_dev == 0) return;
    var pr: PinnedRestore = .{ .d = d, .s = s, .stage = stage_opt };
    errdefer pr.abandon();
    try pr.copy(last_logits_dev, std.mem.sliceAsBytes(lg));
    try pr.flush();
}

/// Upload a host-RAM snapshot back into `slot`'s target KV (and optional DFlash-2 ring KV + logits).
pub fn restore(
    kv: *const KvCache,
    dr_opt: ?*const Drafter,
    s: cuda.Stream,
    slot: usize,
    snap: *const Snap,
    last_logits_dev: u64,
    stage_opt: ?[]u8,
) !void {
    const cfg = &kv.config;
    if (snap.at == 0 or snap.at > kv.plan.context) return error.NotAtMark;
    if (dr_opt != null and !snap.has_drafter) return error.NoDrafterState;
    if (kv.tp) |t| if (t.rank() == 0) try t.restored(slot, snap.tp_id);
    try s.synchronize();

    const kv_row: usize = cfg.kv_heads * cfg.head_dim * @as(usize, @intCast(cfg.dtype.byteSize()));
    const full_bytes: usize = @as(usize, snap.at) * kv_row;
    var pr: PinnedRestore = .{ .d = kv.d, .s = s, .stage = stage_opt };
    errdefer pr.abandon();
    var off: usize = 0;

    for (0..cfg.layers) |li| {
        if (cfg.isFull(li)) {
            try pr.copy(kv.kPtr(slot, li), snap.kv_bytes[off..][0..full_bytes]);
            off += full_bytes;
            try pr.copy(kv.vPtr(slot, li), snap.kv_bytes[off..][0..full_bytes]);
            off += full_bytes;
        } else {
            const spans = ringSpans(snap.at, cfg.sliding_window, @intCast(kv.slotsForLayer(li)));
            try copyRingRestore(&pr, kv.kPtr(slot, li), snap.kv_bytes, &off, spans, kv_row);
            try copyRingRestore(&pr, kv.vPtr(slot, li), snap.kv_bytes, &off, spans, kv_row);
        }
    }

    if (dr_opt) |dr| {
        const df_row: usize = @as(usize, dr.c.kvDim()) * 2;
        const slot_bytes: u64 = @as(u64, dr.ring_size) * @as(u64, df_row);
        const spans = ringSpans(snap.at, dr.c.sliding_window, dr.ring_size);
        for (0..dr.c.layers) |li| {
            const k_base = dr.kc[li] + @as(u64, slot) * slot_bytes;
            const v_base = dr.vc[li] + @as(u64, slot) * slot_bytes;
            try copyRingRestore(&pr, k_base, snap.kv_bytes, &off, spans, df_row);
            try copyRingRestore(&pr, v_base, snap.kv_bytes, &off, spans, df_row);
        }
    }

    if (snap.last_logits) |lg| if (last_logits_dev != 0) {
        try pr.copy(last_logits_dev, std.mem.sliceAsBytes(lg));
    };
    try pr.flush();
}

test "muse_glimmer cuda_snapshot: async staging drains stream on D2H/H2D failure before returning" {
    const Mock = struct {
        var syncs: usize = 0;
        var d2h: usize = 0;
        var h2d: usize = 0;
        var fail_at: usize = 2;

        fn sync(_: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
            syncs += 1;
            return cuda.abi.success;
        }
        fn copyD2H(_: ?*anyopaque, _: cuda.abi.DevicePtr, _: usize, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
            d2h += 1;
            return if (d2h == fail_at) cuda.abi.error_not_ready else cuda.abi.success;
        }
        fn copyH2D(_: cuda.abi.DevicePtr, _: ?*const anyopaque, _: usize, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
            h2d += 1;
            return if (h2d == fail_at) cuda.abi.error_not_ready else cuda.abi.success;
        }
    };
    var api: cuda.abi.Api = undefined;
    api.cuStreamSynchronize = Mock.sync;
    api.cuMemcpyDtoHAsync_v2 = Mock.copyD2H;
    api.cuMemcpyHtoDAsync_v2 = Mock.copyH2D;
    const drv: cuda.Driver = .{ .lib = undefined, .api = api };
    const stream: cuda.Stream = .{ .d = &drv, .handle = null };

    var cfg: Config = undefined;
    cfg.layers = 2;
    cfg.kv_heads = 1;
    cfg.head_dim = 4;
    cfg.dtype = .bf16;
    cfg.sliding_window = 4;
    cfg.layer_kind = @splat(.full);
    cfg.vocab = 8;

    const plan = try @import("cuda_layout.zig").kvPlanForChunk(&cfg, 8, 4);
    var bufs = [_]cuda.DeviceBuffer{.{ .d = &drv, .ptr = 0x10000, .len = @intCast(plan.stream_bytes) }};
    const kv: KvCache = .{
        .gpa = std.testing.allocator,
        .d = &drv,
        .config = cfg,
        .plan = plan,
        .streams = 1,
        .max_chunk_rows = 4,
        .stream_bufs = bufs[0..],
    };

    var stage: [256]u8 = @splat(0);
    Mock.syncs = 0;
    Mock.d2h = 0;
    Mock.h2d = 0;
    try std.testing.expectError(error.NotReady, save(std.testing.allocator, &kv, null, stream, 0, 2, 0, .{ .token = 0, .nonfinite = false }, false, stage[0..]));
    // 1 initial entry sync + 1 errdefer abandon() sync draining the 1st queued D2H copy.
    try std.testing.expectEqual(@as(usize, 2), Mock.syncs);

    var kv_data: [64]u8 = @splat(1);
    const snap: Snap = .{ .at = 2, .has_drafter = false, .kv_bytes = kv_data[0..] };
    Mock.syncs = 0;
    Mock.h2d = 0;
    try std.testing.expectError(error.NotReady, restore(&kv, null, stream, 0, &snap, 0, stage[0..]));
    // 1 initial entry sync + 1 errdefer abandon() sync draining the 1st queued H2D copy.
    try std.testing.expectEqual(@as(usize, 2), Mock.syncs);
}
