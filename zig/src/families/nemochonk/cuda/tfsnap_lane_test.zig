// Host round trips of NemoChonk CUDA lanes through `.tfsnap` on a memory-backed driver: freeze, clear, thaw.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const config = @import("../config.zig");
const state_mod = @import("state.zig");
const backend = @import("backend.zig");
const lane_mod = @import("tfsnap_lane.zig");
const weights_lbf11 = @import("weights_lbf11.zig");
const dflash2_weights = @import("dflash2_weights.zig");

const t = std.testing;
const A = std.mem.Allocator;
const hib = core.agent_hibernate;

/// Device memory is host memory: every copy and fill lands at the address the driver handed out.
const MemDriver = struct {
    var live: usize = 0;
    var htod_calls: usize = 0;
    var dtoh_calls: usize = 0;
    var dtod_async_calls: usize = 0;
    var dtod_bytes: usize = 0;

    fn resetCounters() void {
        htod_calls = 0;
        dtoh_calls = 0;
        dtod_async_calls = 0;
        dtod_bytes = 0;
    }

    fn bytes(p: cuda.abi.DevicePtr, n: usize) []u8 {
        return @as([*]u8, @ptrFromInt(@as(usize, @intCast(p))))[0..n];
    }
    fn alloc(p: *cuda.abi.DevicePtr, len: usize) callconv(.c) cuda.abi.Result {
        const n = std.mem.alignForward(usize, @max(len, 256), 256) + 256;
        const raw = std.heap.page_allocator.alloc(u8, n) catch return 2;
        @memset(raw, 0);
        std.mem.writeInt(u64, raw[0..8], n, .little);
        p.* = @intFromPtr(raw.ptr) + 256;
        live += 1;
        return cuda.abi.success;
    }
    fn free(p: cuda.abi.DevicePtr) callconv(.c) cuda.abi.Result {
        const base: [*]u8 = @ptrFromInt(@as(usize, @intCast(p - 256)));
        std.heap.page_allocator.free(base[0..std.mem.readInt(u64, base[0..8], .little)]);
        live -= 1;
        return cuda.abi.success;
    }
    fn htod(dst: cuda.abi.DevicePtr, src: ?*const anyopaque, n: usize) callconv(.c) cuda.abi.Result {
        htod_calls += 1;
        @memcpy(bytes(dst, n), @as([*]const u8, @ptrCast(src.?))[0..n]);
        return cuda.abi.success;
    }
    fn dtoh(dst: ?*anyopaque, src: cuda.abi.DevicePtr, n: usize) callconv(.c) cuda.abi.Result {
        dtoh_calls += 1;
        @memcpy(@as([*]u8, @ptrCast(dst.?))[0..n], bytes(src, n));
        return cuda.abi.success;
    }
    fn dtodAsync(dst: cuda.abi.DevicePtr, src: cuda.abi.DevicePtr, n: usize, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        dtod_async_calls += 1;
        dtod_bytes += n;
        @memcpy(bytes(dst, n), bytes(src, n));
        return cuda.abi.success;
    }
    fn set8(p: cuda.abi.DevicePtr, v: u8, n: usize) callconv(.c) cuda.abi.Result {
        @memset(bytes(p, n), v);
        return cuda.abi.success;
    }
    fn set8Async(p: cuda.abi.DevicePtr, v: u8, n: usize, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        return set8(p, v, n);
    }
    fn streamSync(_: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        return cuda.abi.success;
    }
    fn ctxSync() callconv(.c) cuda.abi.Result {
        return cuda.abi.success;
    }
    fn ctxDevice(dev: *cuda.abi.Device) callconv(.c) cuda.abi.Result {
        dev.* = 0;
        return cuda.abi.success;
    }
    fn attribute(v: *c_int, _: cuda.abi.DeviceAttribute, _: cuda.abi.Device) callconv(.c) cuda.abi.Result {
        v.* = 0;
        return cuda.abi.success;
    }

    fn make() cuda.Driver {
        var d: cuda.Driver = .{ .lib = undefined, .api = undefined };
        d.api.cuMemAlloc_v2 = alloc;
        d.api.cuMemFree_v2 = free;
        d.api.cuMemcpyHtoD_v2 = htod;
        d.api.cuMemcpyDtoH_v2 = dtoh;
        d.api.cuMemcpyDtoDAsync_v2 = dtodAsync;
        d.api.cuMemsetD8_v2 = set8;
        d.api.cuMemsetD8Async = set8Async;
        d.api.cuStreamSynchronize = streamSync;
        d.api.cuCtxSynchronize = ctxSync;
        d.api.cuCtxGetDevice = ctxDevice;
        d.api.cuDeviceGetAttribute = attribute;
        return d;
    }
};

/// The parts of `CudaBackend` a lane adapter touches: the device state, per-slot host rows and slot cursors.
const HostBackend = struct {
    a: A,
    state: state_mod.State,
    slots: []Slot,
    last: []f32,
    slot_h_last: []u8,

    const Slot = struct { last_argmax: u32 = 0, mtp_pos: u32 = 0 };

    fn init(a: A, d: *const cuda.Driver, c: config.Config, has_mtp: bool, max_ctx: u32) !HostBackend {
        var st = try state_mod.State.init(a, d, c, .{ .slots = 2, .log_rows = 2, .max_ctx = max_ctx }, has_mtp);
        errdefer st.deinit();
        const slots = try a.alloc(Slot, 2);
        errdefer a.free(slots);
        @memset(slots, .{});
        const last = try a.alloc(f32, 2 * @as(usize, c.vocab));
        errdefer a.free(last);
        @memset(last, 0);
        const h = try a.alloc(u8, 2 * @as(usize, c.hidden) * 2);
        @memset(h, 0);
        return .{ .a = a, .state = st, .slots = slots, .last = last, .slot_h_last = h };
    }
    fn deinit(b: *HostBackend) void {
        b.state.deinit();
        b.a.free(b.slots);
        b.a.free(b.last);
        b.a.free(b.slot_h_last);
    }
    pub fn logits(b: *HostBackend, slot: u32) []f32 {
        const v: usize = b.state.c.vocab;
        return b.last[slot * v ..][0..v];
    }
    pub fn hLastBytes(b: *HostBackend, slot: u32) []u8 {
        const n: usize = @as(usize, b.state.c.hidden) * 2;
        return b.slot_h_last[slot * n ..][0..n];
    }

    /// Every device byte lane `slot` owns (GDP S and conv, KV and IX rows, MTP rows), in a fixed order.
    fn laneBytes(b: *HostBackend, a: A, slot: u32) ![]u8 {
        const st = &b.state;
        const g = lane_mod.Geometry.of(st);
        const l = g.lens(st.limits.max_ctx);
        const s_one = l.gdp_s / g.num_gdp;
        const c_one = l.gdp_conv / g.num_gdp;
        const kv_slot = @as(usize, st.limits.max_ctx) * lane_mod.kv_row;
        const ix_slot = @as(usize, st.limits.max_ctx) * lane_mod.ix_row;
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(a);
        for (st.gdp) |gd| {
            try out.appendSlice(a, try readDev(a, gd.S, slot * s_one, s_one));
            try out.appendSlice(a, try readDev(a, gd.conv, slot * c_one, c_one));
        }
        for (st.dsa) |da| {
            try out.appendSlice(a, try readDev(a, da.kv, slot * kv_slot, kv_slot));
            try out.appendSlice(a, try readDev(a, da.ix, slot * ix_slot, ix_slot));
        }
        if (st.mtp_dsa) |da| {
            try out.appendSlice(a, try readDev(a, da.kv, slot * kv_slot, kv_slot));
            try out.appendSlice(a, try readDev(a, da.ix, slot * ix_slot, ix_slot));
        }
        return out.toOwnedSlice(a);
    }

    /// Lane `slot` after `at` tokens of deterministic, slot-salted state, as a prompt pass would leave it.
    fn prefill(b: *HostBackend, a: A, slot: u32, at: u32, salt: u8) !void {
        const st = &b.state;
        const g = lane_mod.Geometry.of(st);
        const l = g.lens(st.limits.max_ctx);
        const s_one = l.gdp_s / g.num_gdp;
        const c_one = l.gdp_conv / g.num_gdp;
        const used_kv = @as(usize, at) * lane_mod.kv_row;
        const used_ix = @as(usize, at) * lane_mod.ix_row;
        const mtp_rows: usize = g.lens(at).mtp_rows;
        for (st.gdp, 0..) |gd, i| {
            try gd.S.upload(slot * s_one, try pattern(a, s_one, salt +% @as(u8, @intCast(i))));
            try gd.conv.upload(slot * c_one, try pattern(a, c_one, salt +% 40 +% @as(u8, @intCast(i))));
        }
        const kv_slot = @as(usize, st.limits.max_ctx) * lane_mod.kv_row;
        const ix_slot = @as(usize, st.limits.max_ctx) * lane_mod.ix_row;
        for (st.dsa, 0..) |da, i| {
            try da.kv.upload(slot * kv_slot, try pattern(a, used_kv, salt +% 80 +% @as(u8, @intCast(i))));
            try da.ix.upload(slot * ix_slot, try pattern(a, used_ix, salt +% 120 +% @as(u8, @intCast(i))));
        }
        if (st.mtp_dsa) |m| {
            try m.kv.upload(slot * kv_slot, try pattern(a, mtp_rows * lane_mod.kv_row, salt +% 160));
            try m.ix.upload(slot * ix_slot, try pattern(a, mtp_rows * lane_mod.ix_row, salt +% 200));
        }
        for (b.hLastBytes(slot), 0..) |*x, i| x.* = @truncate(i *% 13 +% salt);
        for (b.logits(slot), 0..) |*x, i| x.* = @bitCast(@as(u32, 0x3f80_0000) +% @as(u32, @intCast(i)) *% 977 +% salt);
        b.slots[slot] = .{ .last_argmax = 7 + salt, .mtp_pos = if (at > 0) at - 1 else 0 };
        st.streams[slot] = .{ .pos = at };
    }

    /// The lane as it was before any token: zero recurrent state, zero rows, no cursor.
    fn clear(b: *HostBackend, a: A, slot: u32) !void {
        const st = &b.state;
        try st.reset(slot, null);
        const kv_slot = @as(usize, st.limits.max_ctx) * lane_mod.kv_row;
        const ix_slot = @as(usize, st.limits.max_ctx) * lane_mod.ix_row;
        const zero_kv = try a.alloc(u8, kv_slot);
        @memset(zero_kv, 0);
        const zero_ix = try a.alloc(u8, ix_slot);
        @memset(zero_ix, 0);
        for (st.dsa) |da| {
            try da.kv.upload(slot * kv_slot, zero_kv);
            try da.ix.upload(slot * ix_slot, zero_ix);
        }
        if (st.mtp_dsa) |m| {
            try m.kv.upload(slot * kv_slot, zero_kv);
            try m.ix.upload(slot * ix_slot, zero_ix);
        }
        @memset(b.hLastBytes(slot), 0);
        @memset(b.logits(slot), 0);
        b.slots[slot] = .{};
    }
};

fn readDev(a: A, buf: cuda.DeviceBuffer, off: usize, n: usize) ![]u8 {
    const out = try a.alloc(u8, n);
    try buf.download(off, out);
    return out;
}

fn pattern(a: A, n: usize, salt: u8) ![]u8 {
    const out = try a.alloc(u8, n);
    for (out, 0..) |*x, i| x.* = @truncate((i *% 2654435761) >> 7 ^ salt);
    return out;
}

/// Stand-in next step: every lane byte (device rows, h_last, cursor) folded into f32 logits, equal in, equal out.
fn continuation(b: *HostBackend, a: A, slot: u32) ![]u32 {
    const dev = try b.laneBytes(a, slot);
    const v = b.logits(slot);
    const out = try a.alloc(u32, v.len);
    const h = b.hLastBytes(slot);
    const pos = b.state.streams[slot].pos;
    for (out, 0..) |*o, j| {
        const mix = std.hash.Wyhash.hash(j, dev) ^ std.hash.Wyhash.hash(pos, h);
        const bump: f32 = @floatFromInt(mix & 0xffff);
        o.* = @bitCast(v[j] + bump * 0x1p-12 + @as(f32, @floatFromInt(b.slots[slot].last_argmax)));
    }
    return out;
}

fn smallConfig(has_quant: bool) config.Config {
    var c = config.Config{};
    c.num_gdp = 2;
    c.gdp_heads = 2;
    c.gdp_qk_dim = 8;
    c.gdp_v_dim = 4;
    c.gdp_conv = 4;
    c.gdp_householder = 3;
    c.num_dsa = 2;
    c.hidden = 16;
    c.vocab = 40;
    c.fp8_kv_cache = has_quant;
    return c;
}

const model: [32]u8 = @splat(0x6e);

test "nemochonk tfsnap: live lane freeze -> clear -> thaw is bit-identical in KV, GDP, MTP, cursor and logits" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const d = MemDriver.make();
    var be = try HostBackend.init(t.allocator, &d, smallConfig(true), true, 8);
    defer be.deinit();
    try be.prefill(a, 0, 3, 9);
    try be.prefill(a, 1, 6, 33);
    const other_before = try be.laneBytes(a, 0);
    const dev_before = try be.laneBytes(a, 1);
    const h_before = try a.dupe(u8, be.hLastBytes(1));
    const logits_before = try a.dupe(f32, be.logits(1));
    const next_before = try continuation(&be, a, 1);
    const tokens = [_]u32{ 101, 7, 4093, 12, 12, 650 };
    const metas = [_]lane_mod.Meta{ .{}, .{ .tokens = &tokens, .prompt_len = 4, .sampling = .{ .enabled = true, .seed = 42, .temperature = 0.6, .top_k = 20, .rng_step = 3 } } };

    var lanes = lane_mod.Lanes(HostBackend){ .gpa = t.allocator, .be = &be, .model_digest = model, .meta = &metas };
    var frozen = try lanes.exportLaneSnapshot(1);
    defer frozen.deinit();
    try t.expect(frozen.kv_pages > 0 and frozen.recurrent_pages > 0);

    try be.clear(a, 1);
    try t.expect(!std.mem.eql(u8, dev_before, try be.laneBytes(a, 1)));
    try t.expect(!std.mem.eql(u32, next_before, try continuation(&be, a, 1)));

    var thawed = try lanes.importLaneSnapshot(1, frozen.bytes);
    defer thawed.deinit();
    try t.expectEqualSlices(u8, dev_before, try be.laneBytes(a, 1));
    try t.expectEqualSlices(u8, h_before, be.hLastBytes(1));
    try t.expectEqualSlices(u8, std.mem.sliceAsBytes(logits_before), std.mem.sliceAsBytes(be.logits(1)));
    try t.expectEqualSlices(u32, next_before, try continuation(&be, a, 1));
    try t.expectEqual(@as(u32, 6), be.state.streams[1].pos);
    try t.expectEqual(@as(u32, 7 + 33), be.slots[1].last_argmax);
    try t.expectEqual(@as(u32, 5), be.slots[1].mtp_pos);
    try t.expectEqualSlices(u32, &tokens, thawed.tokens);
    try t.expectEqual(@as(u64, 3), thawed.header.sampling.rng_step);
    try t.expectEqual(@as(u32, 4), thawed.header.prompt_len);
    try t.expectEqualSlices(u8, other_before, try be.laneBytes(a, 0));

    var again = try lanes.exportLaneSnapshot(1);
    defer again.deinit();
    try t.expectEqualSlices(u8, frozen.bytes, again.bytes);

    try lanes.vtable().fork_lane(&lanes, 1, 0);
    try t.expectEqualSlices(u8, dev_before, try be.laneBytes(a, 0));
    try t.expectEqualSlices(u32, next_before, try continuation(&be, a, 0));
}

test "nemochonk tfsnap: thaw refuses model, contract, quant, backend, shape and tampering with the lane untouched" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const d = MemDriver.make();
    var src = try HostBackend.init(t.allocator, &d, smallConfig(true), true, 8);
    defer src.deinit();
    try src.prefill(a, 0, 7, 5);
    var src_lanes = lane_mod.Lanes(HostBackend){ .gpa = t.allocator, .be = &src, .model_digest = model };
    var frozen = try src_lanes.exportLaneSnapshot(0);
    defer frozen.deinit();

    const Target = struct { quant: bool, mtp: bool, ctx: u32, want: anyerror };
    const cases = [_]Target{
        .{ .quant = false, .mtp = true, .ctx = 8, .want = error.ContractDigestMismatch },
        .{ .quant = true, .mtp = false, .ctx = 8, .want = error.ContractDigestMismatch },
        .{ .quant = true, .mtp = true, .ctx = 6, .want = error.LaneShapeMismatch },
    };
    for (cases) |c| {
        var dst = try HostBackend.init(t.allocator, &d, smallConfig(c.quant), c.mtp, c.ctx);
        defer dst.deinit();
        try dst.prefill(a, 0, 2, 66);
        const before = try dst.laneBytes(a, 0);
        var lanes = lane_mod.Lanes(HostBackend){ .gpa = t.allocator, .be = &dst, .model_digest = model };
        try t.expectError(c.want, lanes.importLaneSnapshot(0, frozen.bytes));
        try t.expectEqualSlices(u8, before, try dst.laneBytes(a, 0));
    }

    var dst = try HostBackend.init(t.allocator, &d, smallConfig(true), true, 8);
    defer dst.deinit();
    try dst.prefill(a, 0, 2, 66);
    const before = try dst.laneBytes(a, 0);
    var lanes = lane_mod.Lanes(HostBackend){ .gpa = t.allocator, .be = &dst, .model_digest = model };
    var other = model;
    other[9] ^= 0x20;
    lanes.model_digest = other;
    try t.expectError(error.ModelDigestMismatch, lanes.importLaneSnapshot(0, frozen.bytes));
    lanes.model_digest = model;
    var vt = lanes.vtable();
    vt.backend_kind = .metal_bf16;
    try t.expectError(error.LaneBackendMismatch, hib.importLaneSnapshot(vt, t.allocator, 0, frozen.bytes, lanes.shape(), model));
    vt = lanes.vtable();
    vt.kv_layout = .fp16;
    try t.expectError(error.LaneLayoutMismatch, hib.importLaneSnapshot(vt, t.allocator, 0, frozen.bytes, lanes.shape(), model));
    const bad = try a.dupe(u8, frozen.bytes);
    bad[bad.len / 2] ^= 0x01;
    try t.expectError(error.SnapshotChecksumMismatch, lanes.importLaneSnapshot(0, bad));
    try t.expectError(error.UnknownLane, lanes.importLaneSnapshot(2, frozen.bytes));
    try t.expectEqualSlices(u8, before, try dst.laneBytes(a, 0));

    dst.state.streams[0].kept = 1;
    try t.expectError(error.LaneNotSettled, lanes.exportLaneSnapshot(0));
    dst.state.streams[0].kept = 0;
    dst.state.world = 2;
    try t.expectError(error.LaneTensorParallel, lanes.exportLaneSnapshot(0));
    dst.state.world = 1;
}

test "nemochonk tfsnap: lane parts are checked against the geometry before any device write" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const d = MemDriver.make();
    var be = try HostBackend.init(t.allocator, &d, smallConfig(false), false, 8);
    defer be.deinit();
    try be.prefill(a, 1, 4, 3);
    var lanes = lane_mod.Lanes(HostBackend){ .gpa = t.allocator, .be = &be, .model_digest = model };
    const s = try lanes.vtable().evict_lane(&lanes, 1, a);
    const g = lane_mod.Geometry.of(&be.state);
    var short = s;
    short.kv_bytes = s.kv_bytes[0 .. s.kv_bytes.len - lane_mod.kv_row];
    try t.expectError(error.LanePartShape, lane_mod.snapOfState(a, g, &short, null));
    var cursor_lie = s;
    cursor_lie.seq_len = 3;
    cursor_lie.kv_bytes = s.kv_bytes[0 .. 3 * g.num_dsa * lane_mod.kv_row];
    try t.expectError(error.LanePartShape, lane_mod.snapOfState(a, g, &cursor_lie, null));
    const cur = (try core.agent_hibernate.lane_snapshot.parseParts(s.recurrent_bytes)).get(lane_mod.tags.cursor).?;
    const forged = try a.dupe(u8, s.recurrent_bytes);
    std.mem.writeInt(u32, forged[@intFromPtr(cur.ptr) - @intFromPtr(s.recurrent_bytes.ptr) ..][0..4], 5, .little);
    var cursor_moved = s;
    cursor_moved.recurrent_bytes = forged;
    try t.expectError(error.LanePartShape, lane_mod.snapOfState(a, g, &cursor_moved, null));
    try t.expectError(error.LaneKeyMismatch, lane_mod.snapOfState(a, g, &s, 77));
    var with_logits = s;
    with_logits.logits_bytes = "abcd";
    try t.expectError(error.LanePartsCorrupt, lane_mod.snapOfState(a, g, &with_logits, null));
    const snap = try lane_mod.snapOfState(t.allocator, g, &s, 0);
    defer snap.deinit(t.allocator);
    try t.expectEqual(@as(u32, 4), snap.at);
    try t.expectEqualSlices(u8, s.kv_bytes, snap.dsa_kv);
}

test "nemochonk tfsnap: the lane adapter instantiates over the live CudaBackend" {
    const L = lane_mod.Lanes(backend.CudaBackend);
    _ = &L.vtable;
    _ = &L.exportLaneSnapshot;
    _ = &L.importLaneSnapshot;
}

test "nemochonk tfsnap: fork copies lane state directly on device without host bounce and guards errors" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const d = MemDriver.make();
    var be = try HostBackend.init(t.allocator, &d, smallConfig(true), true, 8);
    defer be.deinit();
    try be.prefill(a, 0, 2, 11);
    try be.prefill(a, 1, 6, 47);

    const src_dev = try be.laneBytes(a, 1);
    const src_h = try a.dupe(u8, be.hLastBytes(1));
    const src_logits = try a.dupe(f32, be.logits(1));
    const src_next = try continuation(&be, a, 1);
    const dst_before = try be.laneBytes(a, 0);

    var lanes = lane_mod.Lanes(HostBackend){ .gpa = t.allocator, .be = &be, .model_digest = model };
    const vt = lanes.vtable();

    be.state.streams[1].kept = 1;
    MemDriver.resetCounters();
    try t.expectError(error.LaneNotSettled, vt.fork_lane(&lanes, 1, 0));
    try t.expectEqual(@as(usize, 0), MemDriver.dtod_async_calls);
    be.state.streams[1].kept = 0;

    try t.expectError(error.UnknownLane, vt.fork_lane(&lanes, 1, 2));
    be.state.world = 2;
    try t.expectError(error.LaneTensorParallel, vt.fork_lane(&lanes, 1, 0));
    be.state.world = 1;
    try t.expectEqualSlices(u8, dst_before, try be.laneBytes(a, 0));

    MemDriver.resetCounters();
    try vt.fork_lane(&lanes, 1, 1);
    try t.expectEqual(@as(usize, 0), MemDriver.dtod_async_calls);

    MemDriver.resetCounters();
    try vt.fork_lane(&lanes, 1, 0);
    const g = lane_mod.Geometry.of(&be.state);
    const l = g.lens(6);
    const want_bytes = l.gdp_s + l.gdp_conv + l.dsa_kv + l.dsa_ix + l.mtp_kv + l.mtp_ix;
    try t.expectEqual(@as(usize, 0), MemDriver.htod_calls);
    try t.expectEqual(@as(usize, 0), MemDriver.dtoh_calls);
    try t.expect(MemDriver.dtod_async_calls > 0);
    try t.expectEqual(want_bytes, MemDriver.dtod_bytes);

    try t.expectEqualSlices(u8, src_dev, try be.laneBytes(a, 0));
    try t.expectEqualSlices(u8, src_h, be.hLastBytes(0));
    try t.expectEqualSlices(u8, std.mem.sliceAsBytes(src_logits), std.mem.sliceAsBytes(be.logits(0)));
    try t.expectEqualSlices(u32, src_next, try continuation(&be, a, 0));
    try t.expectEqual(@as(u32, 6), be.state.streams[0].pos);
    try t.expectEqual(@as(u32, 7 + 47), be.slots[0].last_argmax);
    try t.expectEqual(@as(u32, 5), be.slots[0].mtp_pos);
}

test "nemochonk cuda boot helpers: LBF11 exponent window selection and DFlash2 KV offset math" {
    var empty: [256]u32 = @splat(0);
    try t.expectEqual(@as(u32, 116), weights_lbf11.PackStage.pickBaseExp(&empty));

    var peak: [256]u32 = @splat(0);
    peak[120] = 5;
    peak[126] = 9;
    try t.expectEqual(@as(u32, 120), weights_lbf11.PackStage.pickBaseExp(&peak));

    var edge: [256]u32 = @splat(0);
    edge[249] = 1;
    edge[255] = 4;
    try t.expectEqual(@as(u32, 249), weights_lbf11.PackStage.pickBaseExp(&edge));

    try t.expectEqual(@as(usize, 4096 * 4096 * 2), dflash2_weights.kvFusedByteOffset(4096, 4096));
    try t.expectEqual(@as(usize, 0), dflash2_weights.kvFusedByteOffset(4096, 4096) % 256);
}
