//! Host-RAM prompt-cache KV snapshot save/restore for Muse-Glimmer-1.5-30B CUDA (target hybrid KV + DFlash-2 KV).
const std = @import("std");
const cuda = @import("cuda");
const cfg_mod = @import("cuda_config.zig");
const kv_mod = @import("cuda_kv.zig");
const df2_mod = @import("cuda_dflash2.zig");
const fwd = @import("cuda_forward.zig");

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
    at: u32,
    has_drafter: bool,
    kv_bytes: []u8,
    last_logits: ?[]f32 = null,
    last_pick: fwd.Pick = .{ .token = 0, .nonfinite = false },

    pub fn charge(s: *const Snap) u64 {
        const lbytes: u64 = if (s.last_logits) |lg| @as(u64, lg.len) * @sizeOf(f32) else 0;
        return @as(u64, s.kv_bytes.len) + lbytes;
    }

    pub fn deinit(s: *Snap, gpa: std.mem.Allocator) void {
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

fn copyRing(
    d: *const cuda.Driver,
    dev_base: u64,
    host_buf: []u8,
    off: *usize,
    spans: RingSpans,
    row_bytes: usize,
    comptime save_dir: bool,
) !void {
    const b1 = spans.first_rows * row_bytes;
    if (b1 > 0) {
        const dev1 = dev_base + @as(u64, spans.start_slot) * @as(u64, row_bytes);
        if (save_dir) {
            try cuda.memory.download(d, dev1, host_buf[off.*..][0..b1]);
        } else {
            try uploadBytes(d, dev1, host_buf[off.*..][0..b1]);
        }
        off.* += b1;
    }
    const b2 = spans.second_rows * row_bytes;
    if (b2 > 0) {
        if (save_dir) {
            try cuda.memory.download(d, dev_base, host_buf[off.*..][0..b2]);
        } else {
            try uploadBytes(d, dev_base, host_buf[off.*..][0..b2]);
        }
        off.* += b2;
    }
}

/// Download live target KV (and optional DFlash-2 ring KV + end-of-prompt logits) for `slot` at position `at`.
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

    var off: usize = 0;
    const full_bytes: usize = @as(usize, at) * kv_row;
    for (0..cfg.layers) |li| {
        if (cfg.isFull(li)) {
            try cuda.memory.download(kv.d, kv.kPtr(slot, li), kv_buf[off..][0..full_bytes]);
            off += full_bytes;
            try cuda.memory.download(kv.d, kv.vPtr(slot, li), kv_buf[off..][0..full_bytes]);
            off += full_bytes;
        } else {
            const spans = ringSpans(at, cfg.sliding_window, @intCast(kv.slotsForLayer(li)));
            try copyRing(kv.d, kv.kPtr(slot, li), kv_buf, &off, spans, kv_row, true);
            try copyRing(kv.d, kv.vPtr(slot, li), kv_buf, &off, spans, kv_row, true);
        }
    }

    if (dr_opt) |dr| {
        const df_row: usize = @as(usize, dr.c.kvDim()) * 2;
        const slot_bytes: u64 = @as(u64, dr.ring_size) * @as(u64, df_row);
        const spans = ringSpans(at, dr.c.sliding_window, dr.ring_size);
        for (0..dr.c.layers) |li| {
            const k_base = dr.kc[li] + @as(u64, slot) * slot_bytes;
            const v_base = dr.vc[li] + @as(u64, slot) * slot_bytes;
            try copyRing(kv.d, k_base, kv_buf, &off, spans, df_row, true);
            try copyRing(kv.d, v_base, kv_buf, &off, spans, df_row, true);
        }
    }

    if (logits_opt) |lg| {
        try cuda.memory.download(kv.d, last_logits_dev, std.mem.sliceAsBytes(lg));
    }

    snap.* = .{
        .at = at,
        .has_drafter = dr_opt != null,
        .kv_bytes = kv_buf,
        .last_logits = logits_opt,
        .last_pick = last_pick,
    };
    return snap;
}

/// Upload a host-RAM snapshot back into `slot`'s target KV (and optional DFlash-2 ring KV + logits).
pub fn restore(
    kv: *const KvCache,
    dr_opt: ?*const Drafter,
    s: cuda.Stream,
    slot: usize,
    snap: *const Snap,
    last_logits_dev: u64,
) !void {
    const cfg = &kv.config;
    if (snap.at == 0 or snap.at > kv.plan.context) return error.NotAtMark;
    if (dr_opt != null and !snap.has_drafter) return error.NoDrafterState;
    try s.synchronize();

    const kv_row: usize = cfg.kv_heads * cfg.head_dim * @as(usize, @intCast(cfg.dtype.byteSize()));
    const full_bytes: usize = @as(usize, snap.at) * kv_row;
    var off: usize = 0;

    for (0..cfg.layers) |li| {
        if (cfg.isFull(li)) {
            try uploadBytes(kv.d, kv.kPtr(slot, li), snap.kv_bytes[off..][0..full_bytes]);
            off += full_bytes;
            try uploadBytes(kv.d, kv.vPtr(slot, li), snap.kv_bytes[off..][0..full_bytes]);
            off += full_bytes;
        } else {
            const spans = ringSpans(snap.at, cfg.sliding_window, @intCast(kv.slotsForLayer(li)));
            try copyRing(kv.d, kv.kPtr(slot, li), snap.kv_bytes, &off, spans, kv_row, false);
            try copyRing(kv.d, kv.vPtr(slot, li), snap.kv_bytes, &off, spans, kv_row, false);
        }
    }

    if (dr_opt) |dr| {
        const df_row: usize = @as(usize, dr.c.kvDim()) * 2;
        const slot_bytes: u64 = @as(u64, dr.ring_size) * @as(u64, df_row);
        const spans = ringSpans(snap.at, dr.c.sliding_window, dr.ring_size);
        for (0..dr.c.layers) |li| {
            const k_base = dr.kc[li] + @as(u64, slot) * slot_bytes;
            const v_base = dr.vc[li] + @as(u64, slot) * slot_bytes;
            try copyRing(kv.d, k_base, snap.kv_bytes, &off, spans, df_row, false);
            try copyRing(kv.d, v_base, snap.kv_bytes, &off, spans, df_row, false);
        }
    }

    if (snap.last_logits) |lg| if (last_logits_dev != 0) {
        try uploadBytes(kv.d, last_logits_dev, std.mem.sliceAsBytes(lg));
    };
}
