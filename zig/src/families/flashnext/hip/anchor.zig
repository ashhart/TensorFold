//! Deferred anchor GDN replay, rolling conv ring, and in-graph PLE shift across all active slots (exact FP32 state).
const std = @import("std");
const hip = @import("hip");

const pops = hip.plan_ops;
const cache = @import("cache.zig");
const config = @import("../config.zig");
const forward = @import("forward.zig");
const gdn = @import("gdn_replay.zig");
const model = @import("model.zig");
const ngram = @import("ngram.zig");

const Ops = hip.ops.Ops;
const Tensor = hip.ops.Tensor;
const take = forward.take;

pub const max_window = cache.max_window;

/// Slots eagerly allocated at engine load; slots 8..63 allocate on first multi-row window use.
pub const eager_slot_cap: usize = 8;

/// One stream's keep request for batched `Engine.keepWindows`: chain (`path == null`) or tree (`path.len == kept`).
pub const KeepItem = struct {
    caches: *cache.Caches,
    tokens: []const u32,
    kept: usize,
    path: ?[]const u32 = null,
};

/// Whether `d` qualifies for deferred anchor replay, rolling conv ring, and in-graph PLE shift.
pub fn supported(d: model.Dims, layers: usize) bool {
    if (!gdn.supported(d, layers)) return false;
    if (d.ngram * (d.ple_taps - 1) > 16) return false;
    if ((d.wide() * 2) % 4 != 0) return false;
    return true;
}

/// Per-slot ping-pong kept-row buffers (`k, v, gate, beta`) and rolling conv samples for linear layers only.
pub const StreamBuf = struct {
    kept: [2]hip.DeviceBuffer = undefined,
    samples: hip.DeviceBuffer = undefined,
    allocated: bool = false,
    pending_kept: usize = 0,
    pending_idx: [max_window]u32 = std.simd.iota(u32, max_window),
    last_rows: usize = 0,
    write_buf: u1 = 0,

    pub fn init(d: *const hip.Runtime, kept_bytes: usize, samples_bytes: usize) !StreamBuf {
        var k0 = try hip.DeviceBuffer.alloc(d, kept_bytes);
        errdefer k0.free();
        var k1 = try hip.DeviceBuffer.alloc(d, kept_bytes);
        errdefer k1.free();
        var samp = try hip.DeviceBuffer.alloc(d, samples_bytes);
        errdefer samp.free();
        return .{ .kept = .{ k0, k1 }, .samples = samp, .allocated = true };
    }

    pub fn ensure(s: *StreamBuf, d: *const hip.Runtime, kept_bytes: usize, samples_bytes: usize) !void {
        if (s.allocated) return;
        s.* = try StreamBuf.init(d, kept_bytes, samples_bytes);
    }

    pub fn deinit(s: *StreamBuf) void {
        if (!s.allocated) return;
        s.samples.free();
        s.kept[1].free();
        s.kept[0].free();
        s.allocated = false;
    }

    pub fn reset(s: *StreamBuf) void {
        s.pending_kept = 0;
        s.last_rows = 0;
        s.write_buf = 0;
    }
};

const off_first: usize = 0;
const off_count: usize = forward.max_segs * 4;
const off_prev_n: usize = 2 * forward.max_segs * 4;
const off_prev_idx: usize = 3 * forward.max_segs * 4;
const off_slots: usize = std.mem.alignForward(usize, off_prev_idx + forward.max_segs * max_window * 4, 8);

fn ctrlBytes(linear_layers: usize, n_slots: usize) usize {
    return off_slots + linear_layers * n_slots * @sizeOf(pops.AnchorSlot);
}

/// Engine-owned deferred rollback state: lazy per-slot buffers, mapped round control, and fast 1-row `RoundPlan`.
pub const State = struct {
    gpa: std.mem.Allocator,
    driver: *const hip.Runtime,
    slots: []StreamBuf,
    round: gdn.RoundPlan,
    host: hip.HostBuffer,
    dev_base: u64,
    layers: usize,
    linear_layers: usize,
    layer_to_lin: [config.max_layers]u16,
    lin_to_layer: [config.max_layers]u16,
    key_heads: usize,
    value_heads: usize,
    key_dim: usize,
    value_dim: usize,
    conv: usize,
    channels: usize,
    kept_stride: usize,
    samples_stride: usize,
    ple_row_u32s: usize,
    active: bool = false,
    active_slots: usize = 0,

    pub fn bytes(dims: model.Dims, kinds: []const bool, streams: usize) usize {
        var linear_layers: usize = 0;
        for (kinds) |is_lin| linear_layers += @intFromBool(is_lin);
        if (linear_layers == 0) return 0;
        const width = dims.key_heads * dims.key_dim + dims.value_heads * dims.value_dim + 2 * dims.value_heads;
        const per_slot = (2 * 4 * max_window * width + 4 * max_window * dims.convWidth()) * linear_layers;
        const eager_slots = @min(@max(streams, 1), eager_slot_cap);
        return per_slot * eager_slots + ctrlBytes(linear_layers, forward.max_segs) + gdn.RoundPlan.bytes(dims.layers);
    }

    pub fn init(
        gpa: std.mem.Allocator,
        d: *const hip.Runtime,
        dims: model.Dims,
        kinds: []const bool,
        act_size: usize,
        streams: usize,
    ) !State {
        if (!supported(dims, dims.layers)) return error.UnsupportedPlan;
        var layer_to_lin: [config.max_layers]u16 = @splat(0xffff);
        var lin_to_layer: [config.max_layers]u16 = @splat(0);
        var linear_layers: usize = 0;
        for (kinds, 0..) |is_lin, i| {
            if (!is_lin) continue;
            layer_to_lin[i] = @intCast(linear_layers);
            lin_to_layer[linear_layers] = @intCast(i);
            linear_layers += 1;
        }
        if (linear_layers == 0) return error.UnsupportedPlan;
        const width = dims.key_heads * dims.key_dim + dims.value_heads * dims.value_dim + 2 * dims.value_heads;
        const kept_stride = 4 * max_window * width;
        const samples_stride = 4 * max_window * dims.convWidth();
        const n = @max(streams, 1);
        const slots = try gpa.alloc(StreamBuf, n);
        var made: usize = 0;
        errdefer {
            for (slots[0..made]) |*sb| sb.deinit();
            gpa.free(slots);
        }
        const eager = @min(n, eager_slot_cap);
        for (slots, 0..) |*sb, idx| {
            if (idx < eager) {
                sb.* = try StreamBuf.init(d, kept_stride * linear_layers, samples_stride * linear_layers);
            } else {
                sb.* = .{};
            }
            made += 1;
        }
        var round = try gdn.RoundPlan.init(d, dims.layers);
        errdefer round.deinit();
        const ctrl = ctrlBytes(linear_layers, forward.max_segs);
        var host = try hip.HostBuffer.allocMapped(d, ctrl);
        errdefer host.free();
        const dev_base = try host.device();
        @memset(host.bytes, 0);
        return .{
            .gpa = gpa,
            .driver = d,
            .slots = slots,
            .round = round,
            .host = host,
            .dev_base = dev_base,
            .layers = dims.layers,
            .linear_layers = linear_layers,
            .layer_to_lin = layer_to_lin,
            .lin_to_layer = lin_to_layer,
            .key_heads = dims.key_heads,
            .value_heads = dims.value_heads,
            .key_dim = dims.key_dim,
            .value_dim = dims.value_dim,
            .conv = dims.conv,
            .channels = dims.convWidth(),
            .kept_stride = kept_stride,
            .samples_stride = samples_stride,
            .ple_row_u32s = (dims.wide() * act_size) / 4,
        };
    }

    pub fn create(
        gpa: std.mem.Allocator,
        d: *const hip.Runtime,
        dims: model.Dims,
        kinds: []const bool,
        act_size: usize,
        streams: usize,
    ) !*State {
        const st = try gpa.create(State);
        errdefer gpa.destroy(st);
        st.* = try init(gpa, d, dims, kinds, act_size, streams);
        return st;
    }

    pub fn destroy(a: *State) void {
        const gpa = a.gpa;
        a.deinit();
        gpa.destroy(a);
    }

    pub fn deinit(a: *State) void {
        a.host.free();
        a.round.deinit();
        for (a.slots) |*sb| sb.deinit();
        a.gpa.free(a.slots);
    }

    pub fn slotFor(a: *State, id: u32) ?*StreamBuf {
        if (id >= a.slots.len) return null;
        return &a.slots[id];
    }

    pub fn hasPending(a: *const State, id: u32) bool {
        if (id >= a.slots.len) return false;
        return a.slots[id].pending_kept > 0;
    }

    pub fn anyPending(a: *const State, segs: []const forward.Seg) bool {
        for (segs) |g| if (a.hasPending(g.c.id)) return true;
        return false;
    }

    pub fn resetSlot(a: *State, id: u32) void {
        if (a.slotFor(id)) |sb| sb.reset();
    }

    pub fn devPrevN(a: *const State) u64 {
        return a.dev_base + off_prev_n;
    }

    pub fn devPrevIdx(a: *const State) u64 {
        return a.dev_base + off_prev_idx;
    }

    pub fn roundRef(a: *const State) pops.AnchorRound {
        const at = a.dev_base;
        return .{
            .first = at + off_first,
            .count = at + off_count,
            .prev_n = at + off_prev_n,
            .prev_idx = at + off_prev_idx,
            .layer_slots = at + off_slots,
        };
    }

    fn hostInts(a: *State, off: usize, n: usize) []i32 {
        return @as([*]i32, @ptrCast(@alignCast(a.host.bytes[off..].ptr)))[0..n];
    }

    fn hostSlots(a: *State, n: usize) []pops.AnchorSlot {
        return @as([*]pops.AnchorSlot, @ptrCast(@alignCast(a.host.bytes[off_slots..].ptr)))[0..n];
    }

    /// Power-of-two slot bucket for anchored multi-stream decode graphs (collapses 3->4, 5..7->8).
    pub fn slotBucket(n: usize) usize {
        if (n <= 1) return n;
        if (n <= 2) return 2;
        if (n <= 4) return 4;
        if (n <= 8) return 8;
        return n;
    }

    /// Populate host control words and per-(linear_layer, slot) device addresses before a batched window round.
    pub fn fillRound(a: *State, segs: []const forward.Seg) !void {
        if (segs.len == 0 or segs.len > forward.max_segs) return error.TooManyStreams;
        const bucket = slotBucket(segs.len);
        const first = a.hostInts(off_first, forward.max_segs);
        const count = a.hostInts(off_count, forward.max_segs);
        const prev_n = a.hostInts(off_prev_n, forward.max_segs);
        const prev_idx = a.hostInts(off_prev_idx, forward.max_segs * max_window);
        const lslots = a.hostSlots(a.linear_layers * bucket);
        var row0: usize = 0;
        for (segs, 0..) |g, si| {
            const n = g.tokens.len;
            if (n == 0 or n > max_window) return error.TooManyRows;
            const sb = a.slotFor(g.c.id) orelse return error.CachesNotPlanned;
            try sb.ensure(a.driver, a.kept_stride * a.linear_layers, a.samples_stride * a.linear_layers);
            first[si] = @intCast(row0);
            count[si] = @intCast(n);
            prev_n[si] = @intCast(sb.pending_kept);
            for (0..max_window) |k| prev_idx[si * max_window + k] = @intCast(sb.pending_idx[k]);
            const prev_base = sb.kept[sb.write_buf ^ 1].base();
            const cur_base = sb.kept[sb.write_buf].base();
            const samp_base = sb.samples.base();
            for (0..a.linear_layers) |li| {
                const lv = g.c.linearAt(a.lin_to_layer[li]);
                lslots[li * bucket + si] = .{
                    .conv = lv.conv,
                    .state = lv.state,
                    .samples = samp_base + li * a.samples_stride,
                    .prev_kept = prev_base + li * a.kept_stride,
                    .cur_kept = cur_base + li * a.kept_stride,
                };
            }
            sb.last_rows = n;
            row0 += n;
        }
        for (segs.len..bucket) |si| {
            first[si] = 0;
            count[si] = 0;
            prev_n[si] = 0;
            for (0..a.linear_layers) |li| lslots[li * bucket + si] = std.mem.zeroes(pops.AnchorSlot);
        }
        a.active = true;
        a.active_slots = bucket;
    }

    /// Select fast 1-token RoundPlan (when allSingle and no pending deferred keeps) or deferred anchor for `segs`.
    pub fn prepareRound(a: *State, segs: []const forward.Seg) !void {
        if (gdn.allSingle(segs) and !a.anyPending(segs)) {
            a.active = false;
            a.active_slots = 0;
            try a.round.fill(segs);
            for (segs) |g| {
                const sb = a.slotFor(g.c.id) orelse return error.CachesNotPlanned;
                sb.last_rows = 1;
            }
            return;
        }
        a.round.ready = 0;
        try a.fillRound(segs);
    }

    /// Host-only O(1) commit of accepted rows for a batch of streams: 0 GPU launches, 0 stream syncs.
    pub fn keepWindows(a: *State, items: []const KeepItem, index_ratio: usize) !void {
        for (items) |it| {
            if (it.kept == 0 or it.kept > it.tokens.len or it.tokens.len > max_window) return error.BadKeep;
            if (it.path) |p| {
                if (p.len != it.kept) return error.BadKeep;
                for (p) |r| if (r >= it.tokens.len) return error.BadKeep;
            }
            if (a.slotFor(it.caches.id) == null) return error.CachesNotPlanned;
        }
        for (items) |it| {
            const sb = a.slotFor(it.caches.id).?;
            if (sb.last_rows > 1) {
                sb.pending_kept = it.kept;
                if (it.path) |p| {
                    @memcpy(sb.pending_idx[0..it.kept], p);
                } else {
                    for (0..it.kept) |j| sb.pending_idx[j] = @intCast(j);
                }
                sb.write_buf ^= 1;
            } else {
                sb.pending_kept = 0;
            }
            sb.last_rows = 0;
            if (it.path) |p| {
                for (p) |r| it.caches.history = ngram.after(it.caches.history, &.{it.tokens[r]});
            } else {
                it.caches.history = ngram.after(it.caches.history, it.tokens[0..it.kept]);
            }
            it.caches.len += it.kept;
            it.caches.pooled = @min(it.caches.pooled, it.caches.len / index_ratio);
        }
    }

    /// Materialize one slot's deferred GDN, conv, and PLE tail into live caches (snapshots / prompt / tree resume).
    pub fn flushSlot(a: *State, o: Ops, c: *cache.Caches) !void {
        const sb = a.slotFor(c.id) orelse return;
        if (sb.pending_kept == 0) return;
        a.hostInts(off_first, 1)[0] = 0;
        a.hostInts(off_count, 1)[0] = 0;
        a.hostInts(off_prev_n, 1)[0] = @intCast(sb.pending_kept);
        const prev_idx = a.hostInts(off_prev_idx, max_window);
        for (0..max_window) |k| prev_idx[k] = @intCast(sb.pending_idx[k]);
        const lslots = a.hostSlots(a.linear_layers);
        const prev_base = sb.kept[sb.write_buf ^ 1].base();
        const cur_base = sb.kept[sb.write_buf].base();
        const samp_base = sb.samples.base();
        for (0..a.linear_layers) |li| {
            const lv = c.linearAt(a.lin_to_layer[li]);
            lslots[li] = .{
                .conv = lv.conv,
                .state = lv.state,
                .samples = samp_base + li * a.samples_stride,
                .prev_kept = prev_base + li * a.kept_stride,
                .cur_kept = cur_base + li * a.kept_stride,
            };
        }
        const rr = a.roundRef();
        if (a.conv > 1) try pops.convFlushRing(o, rr, 1, a.linear_layers, a.channels, a.conv - 1, max_window);
        try pops.gdnAnchorFlush(o, rr, 1, a.linear_layers, a.key_heads, a.value_heads, a.value_dim, max_window);
        if (c.layout.tail_rows > 0) try o.l.fn_ple_shift(
            c.cin.base(),
            c.tail(),
            a.devPrevN(),
            a.devPrevIdx(),
            0,
            max_window,
            @intCast(c.layout.tail_rows),
            @intCast(a.ple_row_u32s),
            1,
            o.stream,
        );
        sb.pending_kept = 0;
        sb.last_rows = 0;
    }
};

fn plainF16W(p: model.Projection, k: usize, n: usize) ?u64 {
    if (p.partial or p.k != k or p.n != n) return null;
    return switch (p.handle orelse return null) {
        .dense => |d| if (d.dtype == .f16 and d.weight % 16 == 0) d.weight else null,
        else => null,
    };
}

/// Whether `conv_split_ring` / `gdn_conv_anchor` can fuse the fp16 `a`/`b` projections directly from `x`.
pub fn canFuseAb(o: Ops, m: *const model.Model, l: model.Linear, segs: []const forward.Seg, index: usize, x: Tensor, rows: usize, st: *const State) bool {
    const d = m.dims;
    if (!o.fused() or rows == 0 or rows > max_window or x.kind == .f32 or x.ptr % 16 != 0 or d.hidden % 8 != 0) return false;
    if (!st.active and gdn.allSingle(segs) and st.round.ready == segs.len and d.key_dim == 128) return false;
    if (st.layer_to_lin[index] == 0xffff) return false;
    return plainF16W(l.a, d.hidden, d.value_heads) != null and plainF16W(l.b, d.hidden, d.value_heads) != null;
}

/// Batched linear attention for window rounds: fast 1-token RoundPlan when `!st.active`, deferred anchor otherwise.
pub fn linear(
    o: Ops,
    m: *const model.Model,
    l: model.Linear,
    segs: []const forward.Seg,
    index: usize,
    qkv: Tensor,
    z: Tensor,
    a_t: Tensor,
    b_t: Tensor,
    rows: usize,
    st: *const State,
    fuse_ab: bool,
) !Tensor {
    const d = m.dims;
    const ch = d.convWidth();
    const kw = d.key_heads * d.key_dim;
    const vw = d.value_heads * d.value_dim;
    const y = try o.arena.of(f32, rows * vw);
    if (!st.active and gdn.allSingle(segs) and st.round.ready == segs.len and d.key_dim == 128) {
        const qn = try o.arena.of(f32, rows * kw);
        const kn = try o.arena.of(f32, rows * kw);
        const vn = try o.arena.of(f32, rows * vw);
        const gn = try o.arena.of(f32, rows * d.value_heads);
        const bn = try o.arena.of(f32, rows * d.value_heads);
        const rp = st.round.ref(segs.len);
        try pops.convSplit(o, qkv, l.conv, qn, kn, vn, rp, index, ch, d.conv, kw, vw, .{ .q = m.qk.q, .k = m.qk.k, .eps = m.qk.eps }, .{
            .a = a_t,
            .b = b_t,
            .a_log = l.a_log,
            .dt_bias = l.dt_bias,
            .gate = gn,
            .beta = bn,
            .count = rows * d.value_heads,
            .heads = d.value_heads,
        });
        try pops.gatedDeltaSingle(o, qn, kn, vn, gn, bn, y, rp, index, d.key_heads, d.value_heads, d.value_dim);
    } else {
        const li = st.layer_to_lin[index];
        if (li == 0xffff) return error.CachesNotPlanned;
        const rr = st.roundRef();
        const wa = if (fuse_ab) plainF16W(l.a, d.hidden, d.value_heads).? else a_t.ptr;
        const wb = if (fuse_ab) plainF16W(l.b, d.hidden, d.value_heads).? else b_t.ptr;
        var max_steps: usize = 0;
        for (segs) |g| {
            max_steps = @max(max_steps, g.tokens.len);
            if (g.c.id < st.slots.len) max_steps = @max(max_steps, st.slots[g.c.id].pending_kept);
        }
        const can_conv_anchor = o.fused() and d.key_dim == 128 and d.value_dim == 128 and
            o.l.fnx_dec.flags != 0 and st.active_slots * d.key_heads <= hip.launches.flashnext_decode.Fns.flags_cap and
            max_steps <= max_window;
        if (can_conv_anchor) {
            try pops.gdnConvAnchor(o, .{
                .x = qkv.ptr,
                .kind = @backingInt(m.act),
                .weight = l.conv,
                .qw = m.qk.q,
                .kw_w = m.qk.k,
                .eps = m.qk.eps,
                .ga = wa,
                .gb = wb,
                .a_log = l.a_log,
                .dt_bias = l.dt_bias,
                .x_in = if (fuse_ab) a_t.ptr else 0,
                .x_k = if (fuse_ab) @intCast(d.hidden) else 0,
                .y = y,
                .flags = o.l.fnx_dec.flags,
                .round = rr,
                .li = @intCast(li),
                .slots = @intCast(st.active_slots),
                .max_window = max_window,
                .channels = @intCast(ch),
                .kernel = @intCast(d.conv),
                .key_heads = @intCast(d.key_heads),
                .value_heads = @intCast(d.value_heads),
                .dv = @intCast(d.value_dim),
            }, max_steps);
        } else {
            const qn = try o.arena.of(f32, rows * kw);
            try pops.convSplitRing(o, .{
                .x = qkv.ptr,
                .kind = @backingInt(m.act),
                .weight = l.conv,
                .qn = qn,
                .channels = @intCast(ch),
                .kernel = @intCast(d.conv),
                .kw = @intCast(kw),
                .vw = @intCast(vw),
                .qw = m.qk.q,
                .kw_w = m.qk.k,
                .eps = m.qk.eps,
                .norm = 128,
                .ga = wa,
                .gb = wb,
                .a_log = l.a_log,
                .dt_bias = l.dt_bias,
                .heads = @intCast(d.value_heads),
                .li = @intCast(li),
                .slots = @intCast(st.active_slots),
                .max_window = max_window,
                .round = rr,
                .x_in = if (fuse_ab) a_t.ptr else 0,
                .x_k = if (fuse_ab) @intCast(d.hidden) else 0,
            });
            try pops.gdnAnchor(o, qn, y, rr, li, st.active_slots, d.key_heads, d.value_heads, d.value_dim, max_window);
        }
    }
    const out = try take(o, m.act, rows * vw);
    try o.gnormOut(y, l.norm, z, out, rows * d.value_heads, d.value_dim, d.eps, d.gate);
    return o.project(out, l.out, rows, l.out.partial);
}

/// Initialize deferred anchor (preferred) or legacy `gdn.Slots` on `m`, returning both handles.
pub fn initIdxWork(driver: *const hip.Runtime, m: *model.Model) !hip.DeviceBuffer {
    var b = try hip.DeviceBuffer.alloc(driver, forward.max_segs * hip.launches.flashnext_decode.sel_work_bytes);
    errdefer b.free();
    try b.fill8(0);
    m.idx_work = b.base();
    return b;
}

pub fn initRollback(
    gpa: std.mem.Allocator,
    d: *const hip.Runtime,
    m: *model.Model,
    ks: []const bool,
    act_size: usize,
    streams: usize,
) !struct { anchor: ?*State = null, gdn: ?*gdn.Slots = null } {
    if (supported(m.dims, ks.len)) {
        if (State.create(gpa, d, m.dims, ks, act_size, streams)) |st| {
            m.anchor = st;
            return .{ .anchor = st };
        } else |err| if (err != error.UnsupportedPlan) return err;
    }
    if (gdn.supported(m.dims, ks.len)) {
        const slots = try gpa.create(gdn.Slots);
        errdefer gpa.destroy(slots);
        slots.* = try gdn.Slots.init(gpa, d, m.dims, streams);
        m.gdn = slots;
        return .{ .gdn = slots };
    }
    return .{};
}

/// Release deferred anchor or legacy `gdn.Slots` owned by an engine.
pub fn deinitRollback(gpa: std.mem.Allocator, m: *model.Model, st: *?*State, gs: *?*gdn.Slots) void {
    if (st.*) |a| {
        a.destroy();
        st.* = null;
        m.anchor = null;
    }
    if (gs.*) |p| {
        p.deinit();
        gpa.destroy(p);
        gs.* = null;
        m.gdn = null;
    }
}

/// Device bytes reserved for deferred anchor or `gdn.Slots` during scratch fitting.
pub fn rollbackBytes(dims: model.Dims, kinds: []const bool, streams: usize) u64 {
    if (supported(dims, dims.layers)) return @intCast(State.bytes(dims, kinds, streams));
    if (gdn.supported(dims, dims.layers)) return @intCast(gdn.Slots.bytes(dims, streams));
    return 0;
}
