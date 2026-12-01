//! One independent cache a visit (48 for Mini's three passes, up to 72 slots) and the GPU buffers
const std = @import("std");
const mtl = @import("metal");
const plan = @import("../plan.zig");
const ap = @import("attention_plan.zig");
const glue = @import("glue.zig");
const df2_tree = @import("../dflash2_tree.zig");

pub const InkConvSeg = extern struct {
    hist0: u64,
    raw0: u64,
    staged0: u64,
    out0: u64,
    hist1: u64,
    raw1: u64,
    staged1: u64,
    out1: u64,
    rows: u32,
    commit: u32,
};
pub const StageConvSegsArgs = extern struct { width: u32, n_segs: u32, pairs: u32 };

pub const window_rows = 16;
pub const batch_rows = 64;
pub const prompt_rows = 512;
pub const wide_prompt_rows = 1024;
pub const ultra_prompt_rows = 2048;
pub const mega_prompt_rows = 4096;
pub const max_rows = mega_prompt_rows;
pub const max_segments = batch_rows;
pub const max_attention_stride = 64;
pub const max_decode_attention_stride: usize = ap.max_decode_stride;
pub const hidden = 2304;
pub const feature_taps = 4;
pub const feature_row_bytes = feature_taps * hidden * 2;

pub fn captureBytes(rows: usize) usize {
    return rows * feature_row_bytes;
}
pub const query_width = 3072;
pub const kv_width = 1024;
pub const rel_width = 384;
pub const experts_per_token = 8;
pub const intermediate = 1152;
pub const vocabulary = 200058;
pub const message_entries = 48;
pub const block_slots = 4;
pub const conv_states = 4;
/// Mini's fixed three passes: 6 prelude, 3 x 12 core and 6 coda visits.
pub const visit_slots = 48;
/// Upper bound on per-visit cache slots reserved by the engine state.
pub const max_visit_slots = 72;
pub const sliding_ring = ap.ringFor(1024, prompt_rows);
pub fn slidingRingFor(chunk_rows: usize) usize {
    return ap.ringFor(1024, @intCast(chunk_rows));
}
pub const conv_widths = [conv_states]usize{ 1024, 1024, 2304, 2304 };
pub const conv_row_values = 1024 + 1024 + 2304 + 2304;
pub const conv_bytes = convBytesFor(visit_slots);
pub const taps_bytes = tapsBytesFor(visit_slots);

/// Three history rows of all four convolution states for each of `visits` visits.
pub fn convBytesFor(visits: usize) usize {
    return visits * 3 * conv_row_values * 2;
}

/// The staged rows (history plus one decode window) of all four states for each of `visits` visits.
pub fn tapsBytesFor(visits: usize) usize {
    return visits * (3 + window_rows) * conv_row_values * 2;
}

/// Every sixth layer attends globally, in the prelude, each core pass and the coda alike.
pub fn globalVisits(visits: usize) usize {
    return visits / 6;
}

pub fn globalSlots(capacity: usize) usize {
    return std.mem.alignForward(usize, capacity, ap.tile_keys);
}

pub fn globalStride(capacity: usize) usize {
    const cap: u32 = @intCast(@min(@max(capacity, 1), 1048576));
    return if (cap > 65536) max_attention_stride else ap.slotsFor(ap.Layer.global(cap), cap);
}

pub fn kvBytes(capacity: usize) usize {
    return kvBytesFor(capacity, visit_slots);
}

/// K and V of a plan of `visits` visits: a ring for each sliding visit, `capacity` keys for each global one.
pub fn kvBytesFor(capacity: usize, visits: usize) usize {
    return kvBytesForRing(capacity, visits, sliding_ring);
}

pub fn globalPlaneBytes(ring_slots: usize) usize {
    return ring_slots * kv_width * 2;
}

pub fn globalTokenBytes(visits: usize) usize {
    return globalVisits(visits) * 2 * kv_width * 2;
}

pub fn kvBytesForRing(capacity: usize, visits: usize, ring_slots: usize) usize {
    const row_bytes = kv_width * 2;
    const global = globalVisits(visits);
    return (visits - global) * ring_slots * 2 * row_bytes + global * 2 * globalPlaneBytes(globalSlots(capacity));
}

pub fn cacheBytes(capacity: usize) usize {
    return cacheBytesFor(capacity, visit_slots);
}

/// A stream's whole state for a plan of `visits` visits.
pub fn cacheBytesFor(capacity: usize, visits: usize) usize {
    return cacheBytesForRing(capacity, visits, sliding_ring);
}

pub fn cacheBytesForRing(capacity: usize, visits: usize, ring_slots: usize) usize {
    return kvBytesForRing(capacity, visits, ring_slots) + convBytesFor(visits) + tapsBytesFor(visits) + convBytesFor(visits) + vocabulary * 4;
}

pub fn convWidth(state: usize) usize {
    std.debug.assert(state < conv_states);
    return conv_widths[state];
}

/// Values before a convolution state's rows in one slot's tightly sized layout.
pub fn convBase(state: usize, tap_rows: usize) usize {
    var out: usize = 0;
    for (0..state) |s| out += tap_rows * conv_widths[s];
    return out;
}

pub fn convByteOffset(slot: usize, state: usize, rows_before: usize, tap_rows: usize) usize {
    std.debug.assert(slot < max_visit_slots and rows_before <= tap_rows);
    return (slot * tap_rows * conv_row_values + convBase(state, tap_rows) + rows_before * convWidth(state)) * 2;
}

pub const Ref = @import("inkling2_metal_ref").Ref;

/// Tap rows cover [start,start+rows); scratch rows carry a generation, unlike the prompt's stable last row.
pub const Tap = struct { buf: ?mtl.Buffer = null, off: usize = 0, start: u64 = 0, rows: usize = 0, gen: ?u64 = null };

/// Byte offset of a requested held feature range, rejecting stale and rejected rows.
pub fn featureOffset(t: Tap, start: u64, count: u32, generation: u64) !usize {
    if (t.gen) |g| if (g != generation) return error.StaleInkling2Taps;
    if (count == 0 or start < t.start) return error.Inkling2TapsNotHeld;
    const delta = start - t.start;
    const held: u64 = @intCast(t.rows);
    if (delta >= held or count > held - delta) return error.Inkling2TapsNotHeld;
    return t.off + @as(usize, @intCast(delta)) * feature_row_bytes;
}

pub const Cache = struct {
    kv: mtl.Buffer,
    conv: mtl.Buffer,
    taps: mtl.Buffer,
    backup: mtl.Buffer,
    logits: mtl.Buffer,
    tap: Tap = .{},
    last_tap: ?mtl.Buffer = null,
    key_at: [max_visit_slots]usize,
    value_at: [max_visit_slots]usize,
    rings: [max_visit_slots]u32,
    globals: [max_visit_slots]bool,
    /// The plan's visits: each owns one slot of every buffer here.
    visits: usize,
    capacity: usize,
    sliding_ring_slots: usize = sliding_ring,
    len: usize = 0,
    pending: ?usize = null,
    first_token: ?u32 = null,
    conv_backed_up: bool = false,
    needs_conv_clear: bool = false,
    /// Accepted row count whose conv-history commit is deferred into the next forward CB under TF_INK_DF2_FUSE_CB.
    deferred_commit: ?usize = null,
    deferred_tree: ?df2_tree.DeferredTreeCommit = null,
    pending_is_tree: bool = false,
    pending_parents: [window_rows]i32 = @splat(-1),
    follow: ?mtl.ResidencySet.Follow = null,

    pub fn init(device: mtl.Device, capacity: usize, schedule: *const plan.Plan) !Cache {
        return initForRing(device, capacity, schedule, sliding_ring);
    }

    pub fn initForRing(device: mtl.Device, capacity: usize, schedule: *const plan.Plan, ring_slots: usize) !Cache {
        const visits: usize = schedule.n_visits;
        if (capacity == 0 or capacity > 1048576 or visits == 0 or visits > max_visit_slots) return error.Inkling2CacheShape;
        const conv_size = convBytesFor(visits);
        var out: Cache = .{
            .kv = undefined,
            .conv = undefined,
            .taps = undefined,
            .backup = undefined,
            .logits = undefined,
            .key_at = undefined,
            .value_at = undefined,
            .rings = undefined,
            .globals = undefined,
            .visits = visits,
            .capacity = capacity,
            .sliding_ring_slots = ring_slots,
        };
        var at: usize = 0;
        for (0..visits) |slot| {
            const global = schedule.at(schedule.visit(@intCast(slot)).layer).kind == .global;
            const ring_size = if (global) globalSlots(capacity) else ring_slots;
            const plane = if (global) globalPlaneBytes(ring_size) else ring_size * kv_width * 2;
            out.globals[slot] = global;
            out.rings[slot] = @intCast(ring_size);
            out.key_at[slot] = at;
            at += plane;
            out.value_at[slot] = at;
            at += plane;
        }
        std.debug.assert(at == kvBytesForRing(capacity, visits, ring_slots));
        out.kv = try device.buffer(@max(at, 16), mtl.ResourceOptions.private);
        errdefer out.kv.deinit();
        out.conv = try device.buffer(conv_size, mtl.ResourceOptions.private);
        errdefer out.conv.deinit();
        out.taps = try device.buffer(tapsBytesFor(visits), mtl.ResourceOptions.private);
        errdefer out.taps.deinit();
        out.backup = try device.buffer(conv_size, mtl.ResourceOptions.private);
        errdefer out.backup.deinit();
        out.logits = try device.buffer(vocabulary * 4, mtl.ResourceOptions.shared);
        errdefer out.logits.deinit();
        out.needs_conv_clear = true;
        return out;
    }

    pub fn setResident(c: *Cache, hook: ?mtl.ResidencySet.Follow) void {
        const buffers = [_]mtl.Buffer{ c.kv, c.conv, c.taps, c.backup, c.logits };
        if (c.follow) |f| {
            for (buffers) |b| f.leave(f.ctx, b);
            if (c.last_tap) |b| f.leave(f.ctx, b);
        }
        c.follow = hook;
        if (hook) |f| {
            for (buffers) |b| f.join(f.ctx, b);
            if (c.last_tap) |b| f.join(f.ctx, b);
        }
    }

    /// Bytes of the convolution state buffer (and of its backup): three rows of four states a visit.
    pub fn convBytes(c: *const Cache) usize {
        return convBytesFor(c.visits);
    }
    pub fn byteSize(c: *const Cache) usize {
        return cacheBytesForRing(c.capacity, c.visits, c.sliding_ring_slots);
    }

    pub fn ring(c: *const Cache, slot: usize) usize {
        return c.rings[slot];
    }

    pub fn keys(c: *const Cache, slot: usize) Ref {
        return .{ .buf = c.kv, .off = c.key_at[slot] };
    }

    pub fn values(c: *const Cache, slot: usize) Ref {
        return .{ .buf = c.kv, .off = c.value_at[slot] };
    }

    pub fn history(c: *const Cache, slot: usize, state: usize) Ref {
        return .{ .buf = c.conv, .off = convByteOffset(slot, state, 0, 3) };
    }

    pub fn staged(c: *const Cache, slot: usize, state: usize, rows_before: usize) Ref {
        return .{ .buf = c.taps, .off = convByteOffset(slot, state, rows_before, 3 + window_rows) };
    }

    pub fn attentionLayer(c: *const Cache, schedule: *const plan.Plan, slot: usize, rows: usize) ap.Layer {
        std.debug.assert(rows <= max_rows);
        var layer = if (schedule.at(schedule.visit(@intCast(slot)).layer).kind == .global) ap.Layer.global(@intCast(c.capacity)) else ap.Layer.sliding(1024, @intCast(rows));
        layer.ring = @intCast(c.ring(slot));
        return layer;
    }

    pub fn beginStage(c: *Cache, rows: usize) !void {
        if (c.pending != null or rows == 0 or rows > window_rows or c.len + rows > c.capacity) return error.Inkling2CacheTransaction;
        c.pending = rows;
        c.pending_is_tree = false;
        c.conv_backed_up = false;
    }

    pub fn backupBlit(c: *const Cache, e: mtl.BlitEncoder) void {
        e.copy(c.conv, 0, c.backup, 0, c.convBytes());
    }

    pub fn beginIn(c: *Cache, e: mtl.BlitEncoder, rows: usize) !void {
        if (c.pending) |p| {
            if (p != rows or c.conv_backed_up) return error.Inkling2CacheTransaction;
        } else {
            if (rows == 0 or rows > window_rows or c.len + rows > c.capacity) return error.Inkling2CacheTransaction;
            c.pending = rows;
            c.pending_is_tree = false;
        }
        c.backupBlit(e);
        c.conv_backed_up = true;
    }

    /// Save all four pre-window three-tap histories before KV/conv speculation.
    pub fn begin(c: *Cache, queue: mtl.Queue, rows: usize) !void {
        if (c.pending != null or rows == 0 or rows > window_rows or c.len + rows > c.capacity) return error.Inkling2CacheTransaction;
        try copyGpu(queue, c.conv, 0, c.backup, 0, c.convBytes(), "begin");
        c.pending = rows;
        c.pending_is_tree = false;
        c.conv_backed_up = true;
    }

    pub fn finishCommitRows(c: *Cache, accepted: usize, tap_rows: usize) void {
        const start = c.len;
        c.len += accepted;
        if (c.tap.buf != null and c.tap.start == start) {
            c.tap.rows = tap_rows;
        } else c.tap = .{};
        c.pending = null;
        c.pending_is_tree = false;
        c.conv_backed_up = false;
    }

    pub fn finishCommit(c: *Cache, accepted: usize) void {
        c.finishCommitRows(accepted, accepted);
    }

    /// Commit accepted rows: staged taps select the new state; rejected KV positions are overwritten on replay.
    pub fn commit(c: *Cache, queue: mtl.Queue, accepted: usize) !void {
        const rows = c.pending orelse return error.Inkling2NoTransaction;
        if (accepted > rows) return error.Inkling2CacheTransaction;
        if (accepted < rows) {
            if (!c.conv_backed_up) return error.Inkling2CacheTransaction;
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = queue.commandBuffer();
            const e = cb.blit();
            e.copy(c.backup, 0, c.conv, 0, c.convBytes());
            for (0..c.visits) |slot| for (0..conv_states) |state| {
                const bytes = 3 * convWidth(state) * 2;
                e.copy(c.taps, convByteOffset(slot, state, accepted, 3 + window_rows), c.conv, convByteOffset(slot, state, 0, 3), bytes);
            };
            e.end();
            cb.commit();
            cb.wait();
            if (cb.failure()) |msg| {
                std.log.err("inkling2_loop cache commit: {s}", .{msg});
                return error.GpuFailed;
            }
        }
        c.finishCommit(accepted);
    }

    pub fn rollback(c: *Cache, queue: mtl.Queue) !void {
        _ = c.pending orelse return error.Inkling2NoTransaction;
        if (c.conv_backed_up) try copyGpu(queue, c.backup, 0, c.conv, 0, c.convBytes(), "rollback");
        c.pending = null;
        c.pending_is_tree = false;
        c.conv_backed_up = false;
        c.tap = .{};
    }

    pub fn deinit(c: *Cache) void {
        c.setResident(null);
        c.logits.deinit();
        if (c.last_tap) |b| b.deinit();
        c.backup.deinit();
        c.taps.deinit();
        c.conv.deinit();
        c.kv.deinit();
        c.* = undefined;
    }
};

fn copyGpu(queue: mtl.Queue, from: mtl.Buffer, from_off: usize, to: mtl.Buffer, to_off: usize, bytes: usize, comptime what: []const u8) !void {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const cb = queue.commandBuffer();
    const e = cb.blit();
    e.copy(from, from_off, to, to_off, bytes);
    e.end();
    cb.commit();
    cb.wait();
    if (cb.failure()) |msg| {
        std.log.err("inkling2_loop cache {s}: {s}", .{ what, msg });
        return error.GpuFailed;
    }
}

pub const argmax_parts: usize = (vocabulary + 7) / 8;

fn isHostScratchField(comptime name: []const u8) bool {
    return std.mem.eql(u8, name, "ids") or std.mem.eql(u8, name, "pos") or
        std.mem.eql(u8, name, "seg_of") or std.mem.eql(u8, name, "segs") or
        std.mem.eql(u8, name, "conv_segs") or std.mem.eql(u8, name, "conv_dyn_segs") or
        std.mem.eql(u8, name, "tree_segs") or std.mem.eql(u8, name, "logits_all") or
        std.mem.eql(u8, name, "argmax_ids");
}

pub const fields = [_][]const u8{
    "ids",     "pos",     "seg_of",   "segs",       "p",             "prelude",    "blocks",     "bank0",         "bank1",           "messages",
    "partial", "ar",      "gated",    "mlp_ar",     "mlp_gated",     "q_norm",     "k_norm",     "v_norm",        "q_raw",           "k_raw",
    "v_raw",   "rel_raw", "sink",     "gate",       "k_conv",        "v_conv",     "conv_stage", "q_prep",        "rel_prep",        "rel_tab",
    "part_o",  "part_ml", "att",      "attn_dense", "attn_conv",     "mlp_normed", "route_ids",  "route_weights", "route_scores",    "gu",
    "down",    "mlp_out", "mlp_conv", "conv_segs",  "conv_dyn_segs", "tree_segs",  "logits_all", "argmax_vals",   "argmax_part_ids", "argmax_ids",
};

pub fn sizesWith(rows: usize, attn_stride: usize, visits: usize, otf_msg: bool, otf_rel: bool) [fields.len]usize {
    const r = rows;
    const h = hidden;
    const q = query_width;
    const kv = kv_width;
    const bf = 2;
    const fp = 4;
    const batch_cap: usize = @min(r, batch_rows);
    const meta_mult: usize = if (r > batch_rows) 2 else 1;
    const msg_bytes: usize = if (r > batch_rows and otf_msg) r * message_entries * 2 * fp else r * message_entries * h * fp;
    const rel_tab_bytes: usize = if (r > batch_rows and otf_rel) 16 else r * 24 * ap.extent * bf;
    return .{
        meta_mult * r * 4,  meta_mult * r * 4,                               meta_mult * r * 4,                                       meta_mult * max_segments * @sizeOf(ap.Seg), r * h * bf,                                r * h * bf,                     r * block_slots * h * bf,
        r * h * bf,         r * h * bf,                                      msg_bytes,                                               r * h * fp,                                 3 * r * h * fp,                            3 * r * h * fp,                 r * h * fp,
        r * h * fp,         r * h * bf,                                      r * h * bf,                                              r * h * bf,                                 r * q * bf,                                r * kv * bf,                    r * kv * bf,
        r * rel_width * bf, r * 24 * bf,                                     r * q * bf,                                              r * kv * bf,                                r * kv * bf,                               (3 + r) * h * bf,               r * q * bf,
        r * rel_width * bf, rel_tab_bytes,                                   r * 24 * attn_stride * ap.head_dim * fp,                 r * 24 * attn_stride * 2 * fp,              r * q * bf,                                r * h * bf,                     r * h * bf,
        r * h * bf,         r * experts_per_token * 4,                       r * experts_per_token * fp,                              r * 128 * fp,                               r * experts_per_token * intermediate * bf, r * experts_per_token * h * bf, r * h * bf,
        r * h * bf,         visits * 3 * max_segments * @sizeOf(InkConvSeg), visits * 2 * max_segments * @sizeOf(glue.InkConvDynSeg), max_segments * @sizeOf(df2_tree.TreeSeg),   batch_cap * vocabulary * fp,               batch_cap * argmax_parts * fp,  batch_cap * argmax_parts * 4,
        batch_cap * 4,
    };
}

pub fn scratchBytes(rows: usize) usize {
    return scratchBytesWithStride(rows, max_attention_stride);
}

pub fn scratchBytesWithStride(rows: usize, attn_stride: usize) usize {
    return scratchBytesFor(rows, attn_stride, visit_slots);
}

/// The scratch of a plan of `visits` visits with explicit OTF message/rel-bias compaction flags.
pub fn scratchBytesWith(rows: usize, attn_stride: usize, visits: usize, otf_msg: bool, otf_rel: bool) usize {
    var out: usize = 0;
    for (sizesWith(rows, attn_stride, visits, otf_msg, otf_rel)) |n| out += n;
    return out;
}

/// The scratch of a plan of `visits` visits: conservative full-size (no OTF compaction).
pub fn scratchBytesFor(rows: usize, attn_stride: usize, visits: usize) usize {
    return scratchBytesWith(rows, attn_stride, visits, false, false);
}

/// A decode flight's own position, segment and convolution tables, one a visit of the widest plan.
pub const Meta = extern struct {
    seg: ap.Seg,
    pos: i32,
    seg_of: i32,
    conv_segs: [max_visit_slots * 3]InkConvSeg = undefined,
    conv_dyn_segs: [max_visit_slots * 2]glue.InkConvDynSeg = undefined,
};

pub const Scratch = struct {
    ids: mtl.Buffer,
    pos: mtl.Buffer,
    seg_of: mtl.Buffer,
    segs: mtl.Buffer,
    p: mtl.Buffer,
    prelude: mtl.Buffer,
    blocks: mtl.Buffer,
    bank0: mtl.Buffer,
    bank1: mtl.Buffer,
    messages: mtl.Buffer,
    partial: mtl.Buffer,
    ar: mtl.Buffer,
    gated: mtl.Buffer,
    mlp_ar: mtl.Buffer,
    mlp_gated: mtl.Buffer,
    q_norm: mtl.Buffer,
    k_norm: mtl.Buffer,
    v_norm: mtl.Buffer,
    q_raw: mtl.Buffer,
    k_raw: mtl.Buffer,
    v_raw: mtl.Buffer,
    rel_raw: mtl.Buffer,
    sink: mtl.Buffer,
    gate: mtl.Buffer,
    k_conv: mtl.Buffer,
    v_conv: mtl.Buffer,
    conv_stage: mtl.Buffer,
    q_prep: mtl.Buffer,
    rel_prep: mtl.Buffer,
    rel_tab: mtl.Buffer,
    part_o: mtl.Buffer,
    part_ml: mtl.Buffer,
    att: mtl.Buffer,
    attn_dense: mtl.Buffer,
    attn_conv: mtl.Buffer,
    mlp_normed: mtl.Buffer,
    route_ids: mtl.Buffer,
    route_weights: mtl.Buffer,
    route_scores: mtl.Buffer,
    gu: mtl.Buffer,
    down: mtl.Buffer,
    mlp_out: mtl.Buffer,
    mlp_conv: mtl.Buffer,
    conv_segs: mtl.Buffer,
    conv_dyn_segs: mtl.Buffer,
    tree_segs: mtl.Buffer,
    logits_all: mtl.Buffer,
    argmax_vals: mtl.Buffer,
    argmax_part_ids: mtl.Buffer,
    argmax_ids: mtl.Buffer,
    /// Opt-in DSpark features [row][tap][H], allocated by prepare_features.
    taps: ?mtl.Buffer = null,
    rows: usize,
    attn_stride: u32,
    /// Visits the convolution tables hold a row for.
    visits: usize,
    messages_bytes: usize,
    rel_tab_bytes: usize,
    meta_bank: u1 = 0,

    pub fn idsOff(s: *const Scratch) usize {
        return if (s.rows > batch_rows) @as(usize, s.meta_bank) * s.rows * 4 else 0;
    }
    pub fn posOff(s: *const Scratch) usize {
        return if (s.rows > batch_rows) @as(usize, s.meta_bank) * s.rows * 4 else 0;
    }
    pub fn segOfOff(s: *const Scratch) usize {
        return if (s.rows > batch_rows) @as(usize, s.meta_bank) * s.rows * 4 else 0;
    }
    pub fn segsOff(s: *const Scratch) usize {
        return if (s.rows > batch_rows) @as(usize, s.meta_bank) * max_segments * @sizeOf(ap.Seg) else 0;
    }

    pub fn init(device: mtl.Device, rows: usize) !Scratch {
        return initWithStride(device, rows, max_attention_stride);
    }

    pub fn initWithStride(device: mtl.Device, rows: usize, attn_stride: usize) !Scratch {
        return initFor(device, rows, attn_stride, visit_slots, false, false);
    }

    /// Scratch for a plan of `visits` visits; compact OTF buffers are allocated only when explicitly requested.
    pub fn initFor(device: mtl.Device, rows: usize, attn_stride: usize, visits: usize, otf_msg: bool, otf_rel: bool) !Scratch {
        @setEvalBranchQuota(10_000);
        const max_stride: usize = if (rows <= batch_rows) max_decode_attention_stride else max_attention_stride;
        if (rows == 0 or rows > max_rows or attn_stride == 0 or attn_stride > max_stride) return error.Inkling2ScratchRows;
        if (visits == 0 or visits > max_visit_slots) return error.Inkling2ScratchVisits;
        const ns = sizesWith(rows, attn_stride, visits, otf_msg, otf_rel);
        var s: Scratch = undefined;
        var made: usize = 0;
        errdefer inline for (fields, 0..) |f, i| if (i < made) @field(s, f).deinit();
        inline for (fields, 0..) |f, i| {
            const opts = if (rows > batch_rows and !isHostScratchField(f)) mtl.ResourceOptions.private else mtl.ResourceOptions.shared;
            const bytes = @max(ns[i], 16);
            @field(s, f) = try device.buffer(bytes, opts);
            if (comptime std.mem.eql(u8, f, "messages")) s.messages_bytes = bytes;
            if (comptime std.mem.eql(u8, f, "rel_tab")) s.rel_tab_bytes = bytes;
            made += 1;
        }
        s.taps = null;
        s.rows = rows;
        s.attn_stride = @intCast(attn_stride);
        s.visits = visits;
        s.meta_bank = 0;
        return s;
    }

    pub fn deinit(s: *Scratch) void {
        inline for (fields) |f| @field(s, f).deinit();
        if (s.taps) |b| b.deinit();
        s.* = undefined;
    }
};

comptime {
    if (sliding_ring != 1536 or conv_bytes != 1916928 or taps_bytes != 12140544) @compileError("Inkling cache geometry drift");
}
