//! Host-RAM prompt-cache snapshots (XPU_HOST_CACHE=1) via a 64-byte-aligned page slab and pinned 32 MiB DMA staging.
const std = @import("std");
const ze = @import("ze");
const ld = @import("xpu_load.zig");
const store = @import("xpu_store.zig");
pub const dma = @import("xpu_host_cache_dma.zig");

const Dev = store.Dev;
const TpShape = ld.TpShape;
const gdn_taps = ld.gdn_taps;
const ple_tail_n = ld.ple_tail_n;
const head_dim = ld.head_dim;
const index_dim = ld.index_dim;

pub const SlabPart = struct { offset: usize, len: usize };

/// Sequential 64-byte-aligned allocator over a contiguous snapshot slab.
pub const SlabCursor = struct {
    pos: usize = 0,

    pub fn take(self: *SlabCursor, len: usize) usize {
        const at = std.mem.alignForward(usize, self.pos, 64);
        self.pos = at + len;
        return at;
    }

    pub fn total(self: SlabCursor) usize {
        return std.mem.alignForward(usize, self.pos, 4096);
    }
};

/// Emit every rank's snapshot byte ranges in exact save/restore order and return the part count.
pub fn slabParts(shp: TpShape, tp: usize, has_mtp: bool, at: u32, out: []SlabPart) usize {
    const conv_b: usize = (gdn_taps - 1) * shp.gdn_conv * 2;
    const st_b: usize = shp.nv * 128 * 128 * 4;
    const kv_b: usize = @as(usize, at) * shp.nkv * head_dim * 2;
    const ik_b: usize = @as(usize, at) * index_dim * 2;
    const pl_b: usize = @as(usize, (at + 3) / 4) * index_dim * 2;
    const ple_b: usize = ple_tail_n * shp.model.wide() * 2;
    const last_b: usize = shp.model.wide() * 2;
    var cur: SlabCursor = .{};
    var n: usize = 0;
    for (0..tp) |_| {
        for (0..shp.model.linear()) |_| {
            out[n] = .{ .offset = cur.take(conv_b), .len = conv_b };
            n += 1;
            out[n] = .{ .offset = cur.take(st_b), .len = st_b };
            n += 1;
        }
        for (0..shp.model.attention()) |_| {
            out[n] = .{ .offset = cur.take(kv_b), .len = kv_b };
            n += 1;
            out[n] = .{ .offset = cur.take(kv_b), .len = kv_b };
            n += 1;
            out[n] = .{ .offset = cur.take(ik_b), .len = ik_b };
            n += 1;
            out[n] = .{ .offset = cur.take(pl_b), .len = pl_b };
            n += 1;
        }
        out[n] = .{ .offset = cur.take(ple_b), .len = ple_b };
        n += 1;
        out[n] = .{ .offset = cur.take(last_b), .len = last_b };
        n += 1;
        if (has_mtp) {
            out[n] = .{ .offset = cur.take(kv_b), .len = kv_b };
            n += 1;
            out[n] = .{ .offset = cur.take(kv_b), .len = kv_b };
            n += 1;
            out[n] = .{ .offset = cur.take(ik_b), .len = ik_b };
            n += 1;
            out[n] = .{ .offset = cur.take(pl_b), .len = pl_b };
            n += 1;
        }
    }
    return n;
}

/// Page-aligned total host-RAM slab size in bytes for one snapshot at `at` tokens.
pub fn slabLayout(shp: TpShape, tp: usize, has_mtp: bool, at: u32) usize {
    var parts: [1024]SlabPart = undefined;
    const n = slabParts(shp, tp, has_mtp, at, &parts);
    const end = if (n > 0) parts[n - 1].offset + parts[n - 1].len else 0;
    return std.mem.alignForward(usize, end, 4096);
}

/// Resolve the prompt-cache byte budget: host mode uses `want_cache` directly, VRAM mode clamps to free device RAM.
pub fn resolveCacheBudget(host_cache: bool, snapshots: bool, want_cache: u64, left_after_streams: u64, margin: u64, tp: usize) u64 {
    if (!snapshots) return 0;
    if (host_cache) return want_cache;
    if (left_after_streams <= margin) return 0;
    return @min(want_cache, left_after_streams - margin) * tp;
}

pub const SaveChunk = struct { off: usize, len: usize };

/// Pure chunk math for streaming `n` bytes through a staging buffer of `staging_len` bytes.
pub fn saveChunks(n: usize, staging_len: usize, out: []SaveChunk) usize {
    std.debug.assert(staging_len > 0);
    var count: usize = 0;
    var done: usize = 0;
    while (done < n) {
        const len = @min(staging_len, n - done);
        out[count] = .{ .off = done, .len = len };
        count += 1;
        done += len;
    }
    return count;
}

/// Lazily allocate the 32 MiB pinned host staging buffer on `d` (callers must mirror `r.gpus[rk] = d.g`).
pub fn snapStaging(d: *Dev) ![]u8 {
    if (d.snap_staging.len == 0) {
        const cap: usize = 32 << 20;
        d.snap_staging = @as([*]u8, @ptrCast(try d.g.hostAlloc(cap)))[0..cap];
        d.snap_staging_used = 0;
    }
    return d.snap_staging;
}

/// Lazily allocate both pinned staging buffers and two non-timestamped host-visible events for `XPU_HOST_CACHE_FAST=1`.
pub fn snapPipeline(d: *Dev) !void {
    const first = try snapStaging(d);
    if (d.snap_staging_b.len == 0) d.snap_staging_b = @as([*]u8, @ptrCast(try d.g.hostAlloc(first.len)))[0..first.len];
    if (d.snap_evs[0] == null) d.snap_evs = try d.g.eventsHost(2);
}

/// Release pinned host staging buffers on `d` after draining its command list.
pub fn deinitStaging(d: *Dev) void {
    for ([_]*[]u8{ &d.snap_staging_b, &d.snap_staging }) |buf| {
        if (buf.*.len > 0) {
            d.sync() catch {};
            d.g.free(buf.*.ptr);
            buf.* = &.{};
        }
    }
    d.snap_staging_used = 0;
}

/// Queue a host -> device copy of `src_host_bytes` into `dst_dev` through `d`'s pinned staging buffer.
pub fn copyFromHost(d: *Dev, dst_dev: *anyopaque, src_host_bytes: []const u8) !void {
    if (src_host_bytes.len == 0) return;
    const staging = try snapStaging(d);
    var done: usize = 0;
    while (done < src_host_bytes.len) {
        const n = @min(staging.len - d.snap_staging_used, src_host_bytes.len - done);
        @memcpy(staging[d.snap_staging_used..][0..n], src_host_bytes[done .. done + n]);
        const dst = store.off(dst_dev, done);
        const s_ptr: *const anyopaque = @ptrCast(staging.ptr + d.snap_staging_used);
        try ze.check(d.g.api.zeCommandListAppendMemoryCopy(d.list, dst, s_ptr, n, null, 0, null));
        d.snap_staging_used = std.mem.alignForward(usize, d.snap_staging_used + n, 64);
        done += n;
        if (d.snap_staging_used + 64 >= staging.len) {
            try d.sync();
            d.snap_staging_used = 0;
        }
    }
}

const SavePending = struct { dst: []u8, off: usize, len: usize };

/// Batched device -> host copy through the pinned staging buffer; flushes on fill or explicit `flush()`.
pub const SaveBatch = struct {
    d: *Dev,
    staging: []u8,
    used: usize = 0,
    pending: [256]SavePending = undefined,
    pending_n: usize = 0,

    pub fn init(d: *Dev, staging: []u8) SaveBatch {
        return .{ .d = d, .staging = staging };
    }

    pub fn add(self: *SaveBatch, dst: []u8, src_dev: *anyopaque, n: usize) !void {
        if (n == 0) return;
        if (n > self.staging.len) {
            try self.flush();
            var done: usize = 0;
            while (done < n) {
                const chunk_n = @min(self.staging.len, n - done);
                const src = store.off(src_dev, done);
                try ze.check(self.d.g.api.zeCommandListAppendMemoryCopy(self.d.list, self.staging.ptr, src, chunk_n, null, 0, null));
                try self.d.sync();
                @memcpy(dst[done .. done + chunk_n], self.staging[0..chunk_n]);
                done += chunk_n;
            }
            return;
        }
        if (self.pending_n >= self.pending.len or self.used + n > self.staging.len) try self.flush();
        const off_at = self.used;
        try ze.check(self.d.g.api.zeCommandListAppendMemoryCopy(self.d.list, self.staging.ptr + off_at, src_dev, n, null, 0, null));
        self.pending[self.pending_n] = .{ .dst = dst, .off = off_at, .len = n };
        self.pending_n += 1;
        self.used = std.mem.alignForward(usize, self.used + n, 64);
    }

    pub fn flush(self: *SaveBatch) !void {
        if (self.pending_n == 0) return;
        try self.d.sync();
        for (self.pending[0..self.pending_n]) |p| @memcpy(p.dst, self.staging[p.off..][0..p.len]);
        self.pending_n = 0;
        self.used = 0;
    }
};

/// Save the bound sequence's GDN, KV and PLE state at `at` into one page-aligned host slab.
pub fn saveHost(r: anytype, sn: anytype, s: anytype, at: u32) !void {
    if (r.host_cache_fast) return dma.saveFast(r, sn, s, at);
    const total = slabLayout(r.shp, r.tp, r.has_mtp, at);
    const slab = try std.heap.page_allocator.alignedAlloc(u8, std.mem.Alignment.fromByteUnits(4096), total);
    errdefer std.heap.page_allocator.free(slab);
    const conv_b = (gdn_taps - 1) * r.shp.gdn_conv * 2;
    const st_b = r.shp.nv * 128 * 128 * 4;
    const kv_b = @as(usize, at) * r.shp.nkv * head_dim * 2;
    const ik_b = @as(usize, at) * index_dim * 2;
    const pl_b = @as(usize, (at + 3) / 4) * index_dim * 2;
    const ple_b = ple_tail_n * r.shp.model.wide() * 2;
    const last_b = r.shp.model.wide() * 2;
    var cur: SlabCursor = .{};
    for (0..r.tp) |rk| {
        const d = &r.devs[rk];
        const rs = &s.ranks[rk];
        const staging = try snapStaging(d);
        r.gpus[rk] = d.g;
        var batch = SaveBatch.init(d, staging);
        for (0..r.shp.model.linear()) |li| {
            try batch.add(slab[cur.take(conv_b)..][0..conv_b], rs.conv[li], conv_b);
            try batch.add(slab[cur.take(st_b)..][0..st_b], rs.state[li], st_b);
        }
        for (0..r.shp.model.attention()) |ai| {
            try batch.add(slab[cur.take(kv_b)..][0..kv_b], rs.kc[ai], kv_b);
            try batch.add(slab[cur.take(kv_b)..][0..kv_b], rs.vc[ai], kv_b);
            try batch.add(slab[cur.take(ik_b)..][0..ik_b], rs.ikc[ai], ik_b);
            try batch.add(slab[cur.take(pl_b)..][0..pl_b], rs.pooled[ai], pl_b);
        }
        try batch.add(slab[cur.take(ple_b)..][0..ple_b], rs.ple_tail, ple_b);
        try batch.add(slab[cur.take(last_b)..][0..last_b], rs.last_streams, last_b);
        if (r.has_mtp) {
            try batch.add(slab[cur.take(kv_b)..][0..kv_b], rs.mtp_kc.?, kv_b);
            try batch.add(slab[cur.take(kv_b)..][0..kv_b], rs.mtp_vc.?, kv_b);
            try batch.add(slab[cur.take(ik_b)..][0..ik_b], rs.mtp_ikc.?, ik_b);
            try batch.add(slab[cur.take(pl_b)..][0..pl_b], rs.mtp_pooled.?, pl_b);
        }
        try batch.flush();
        r.gpus[rk] = d.g;
    }
    try r.syncAll();
    sn.host_slab = slab;
}

/// Restore the bound sequence's GDN, KV and PLE state bit-for-bit from `sn.host_slab`.
pub fn restoreHost(r: anytype, sn: anytype, s: anytype) !void {
    if (r.host_cache_fast) return dma.restoreFast(r, sn, s);
    const slab = sn.host_slab.?;
    const conv_b = (gdn_taps - 1) * r.shp.gdn_conv * 2;
    const st_b = r.shp.nv * 128 * 128 * 4;
    const kv_b = @as(usize, sn.at) * r.shp.nkv * head_dim * 2;
    const ik_b = @as(usize, sn.at) * index_dim * 2;
    const pl_b = @as(usize, (sn.at + 3) / 4) * index_dim * 2;
    const ple_b = ple_tail_n * r.shp.model.wide() * 2;
    const last_b = r.shp.model.wide() * 2;
    var cur: SlabCursor = .{};
    for (0..r.tp) |rk| {
        const d = &r.devs[rk];
        const rs = &s.ranks[rk];
        _ = try snapStaging(d);
        r.gpus[rk] = d.g;
        for (0..r.shp.model.linear()) |li| {
            try copyFromHost(d, rs.conv[li], slab[cur.take(conv_b)..][0..conv_b]);
            try copyFromHost(d, rs.state[li], slab[cur.take(st_b)..][0..st_b]);
        }
        for (0..r.shp.model.attention()) |ai| {
            try copyFromHost(d, rs.kc[ai], slab[cur.take(kv_b)..][0..kv_b]);
            try copyFromHost(d, rs.vc[ai], slab[cur.take(kv_b)..][0..kv_b]);
            try copyFromHost(d, rs.ikc[ai], slab[cur.take(ik_b)..][0..ik_b]);
            try copyFromHost(d, rs.pooled[ai], slab[cur.take(pl_b)..][0..pl_b]);
        }
        try copyFromHost(d, rs.ple_tail, slab[cur.take(ple_b)..][0..ple_b]);
        try copyFromHost(d, rs.last_streams, slab[cur.take(last_b)..][0..last_b]);
        if (r.has_mtp) {
            try copyFromHost(d, rs.mtp_kc.?, slab[cur.take(kv_b)..][0..kv_b]);
            try copyFromHost(d, rs.mtp_vc.?, slab[cur.take(kv_b)..][0..kv_b]);
            try copyFromHost(d, rs.mtp_ikc.?, slab[cur.take(ik_b)..][0..ik_b]);
            try copyFromHost(d, rs.mtp_pooled.?, slab[cur.take(pl_b)..][0..pl_b]);
        }
        r.gpus[rk] = d.g;
    }
    try r.syncAll();
    s.pos = sn.at;
    s.history = sn.history;
    s.win_open = false;
    s.win_rows = 0;
}
