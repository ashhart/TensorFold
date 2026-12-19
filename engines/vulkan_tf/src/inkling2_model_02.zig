//! Inkling2Model's functions, part 2 of 8: savePrefixSnapshot to forwardSpeculativeStep.
const gpu = @import("gpu.zig");
const os = @import("os.zig");
const kink2 = @import("kernels_inkling2.zig");
const kprefill = @import("kernels_inkling2_prefill.zig");
const kdsp = @import("kernels_dspark.zig");
const dspark = @import("dspark.zig");
const ceilDiv = kink2.ceilDiv;
const CacheStreamWriter = @import("inkling2.zig").CacheStreamWriter;
const DEFAULT_DFLASH2_GAMMA = @import("inkling2.zig").DEFAULT_DFLASH2_GAMMA;
const DispatchEnv = @import("inkling2.zig").DispatchEnv;
const HEAD_DIM = @import("inkling2.zig").HEAD_DIM;
const Inkling2Model = @import("inkling2.zig").Inkling2Model;
const NUM_KV_HEADS = @import("inkling2.zig").NUM_KV_HEADS;
const NUM_VISITS = @import("inkling2.zig").NUM_VISITS;
const PrefixChecksum = @import("inkling2.zig").PrefixChecksum;
const PrefixSnapshot = @import("inkling2.zig").PrefixSnapshot;
const SWA_WINDOW = @import("inkling2.zig").SWA_WINDOW;
const SharedPrefixHeader = @import("inkling2.zig").SharedPrefixHeader;
const SpeculativeStepResult = @import("inkling2.zig").SpeculativeStepResult;
const Stats = @import("inkling2.zig").Stats;
const align256 = @import("inkling2.zig").align256;
const computeOptimalDraftCountGamma = @import("inkling2.zig").computeOptimalDraftCountGamma;
const computeSafeReachEarlyExitThresh = @import("inkling2.zig").computeSafeReachEarlyExitThresh;
const readSnapshotBuffer = @import("inkling2.zig").readSnapshotBuffer;
const selectDraftVerifyCountWithGamma = @import("inkling2.zig").selectDraftVerifyCountWithGamma;
const shared_prefix_max_tokens = @import("inkling2.zig").shared_prefix_max_tokens;
const std = @import("inkling2.zig").std;
const useDsparkOverlap = @import("inkling2.zig").useDsparkOverlap;
const visitSchedule = @import("inkling2.zig").visitSchedule;
const writeSnapshotBuffer = @import("inkling2.zig").writeSnapshotBuffer;
const writeSnapshotRange = @import("inkling2.zig").writeSnapshotRange;
const PendingDSparkCommit = Inkling2Model.PendingDSparkCommit;
const deinit = Inkling2Model.deinit;
const ensureGlobalKvCapacity = Inkling2Model.ensureGlobalKvCapacity;
const forwardChunk = Inkling2Model.forwardChunk;
const forwardChunkOpts = Inkling2Model.forwardChunkOpts;
const init = Inkling2Model.init;
const targetRefs = Inkling2Model.targetRefs;

pub fn savePrefixSnapshot(self: *Inkling2Model, a: std.mem.Allocator, tokens: []const u32) !PrefixSnapshot {
    try self.flushPendingDSparkCommit();
    if (self.pos == 0 or tokens.len != @as(usize, self.pos)) return error.InvalidConfig;

    var snap = PrefixSnapshot{
        .tokens = try a.dupe(u32, tokens),
        .pos = self.pos,
        .local_win = @min(self.pos, SWA_WINDOW),
    };
    errdefer snap.deinit(a, self.ctx);

    const g_head_bytes: usize = @as(usize, self.pos) * @as(usize, HEAD_DIM) * 2;
    const g_visit_bytes: usize = align256(@as(usize, NUM_KV_HEADS) * g_head_bytes);
    const l_head_bytes: usize = @as(usize, snap.local_win) * @as(usize, HEAD_DIM) * 2;
    const l_visit_bytes: usize = align256(@as(usize, NUM_KV_HEADS) * l_head_bytes);
    const n_local_visits: usize = NUM_VISITS - 8;

    if (self.global_pages) |pool| {
        snap.global_pages = try pool.snapshot(self.pos);
    } else {
        for (0..8) |gi| {
            snap.global_k_bufs[gi] = try self.ctx.allocDeviceBuffer(g_visit_bytes);
            snap.global_v_bufs[gi] = try self.ctx.allocDeviceBuffer(g_visit_bytes);
        }
    }
    snap.local_kv_buf = try self.ctx.allocDeviceBuffer(n_local_visits * 2 * l_visit_bytes);
    snap.conv_hist_buf = try self.ctx.allocDeviceBuffer(self.conv_hist_buf.len);

    const cb = self.ctx.beginCommandBuffer();
    const g_ring_head_stride: u64 = @as(u64, self.global_ring) * @as(u64, HEAD_DIM) * 2;
    const l_ring_head_stride: u64 = @as(u64, self.local_ring) * @as(u64, HEAD_DIM) * 2;
    const row_bytes: u64 = @as(u64, HEAD_DIM) * 2;
    const start_slot: u32 = (self.pos - snap.local_win) % self.local_ring;
    const first_len: u32 = @min(snap.local_win, self.local_ring - start_slot);
    const second_len: u32 = snap.local_win - first_len;

    var gi: usize = 0;
    var li: usize = 0;
    for (0..NUM_VISITS) |vi| {
        if (visitSchedule(vi).is_global) {
            if (snap.global_pages != null) continue;
            for (0..NUM_KV_HEADS) |kvh| {
                const src_off = @as(u64, kvh) * g_ring_head_stride;
                const dst_off = @as(u64, kvh) * @as(u64, g_head_bytes);
                cb.copyBuffer(snap.global_k_bufs[gi], dst_off, self.visit_k_buf[vi], src_off, g_head_bytes);
                cb.copyBuffer(snap.global_v_bufs[gi], dst_off, self.visit_v_buf[vi], src_off, g_head_bytes);
            }
            gi += 1;
        } else {
            const dst_k_base: u64 = @as(u64, li * 2) * @as(u64, l_visit_bytes);
            const dst_v_base: u64 = @as(u64, li * 2 + 1) * @as(u64, l_visit_bytes);
            for (0..NUM_KV_HEADS) |kvh| {
                const head_base = @as(u64, kvh) * l_ring_head_stride;
                const dst_head = @as(u64, kvh) * @as(u64, l_head_bytes);
                const s1_off = head_base + @as(u64, start_slot) * row_bytes;
                const s1_len = @as(u64, first_len) * row_bytes;
                cb.copyBuffer(snap.local_kv_buf, dst_k_base + dst_head, self.visit_k_buf[vi], self.visit_k_off[vi] + s1_off, s1_len);
                cb.copyBuffer(snap.local_kv_buf, dst_v_base + dst_head, self.visit_v_buf[vi], self.visit_v_off[vi] + s1_off, s1_len);
                if (second_len > 0) {
                    const s2_len = @as(u64, second_len) * row_bytes;
                    cb.copyBuffer(snap.local_kv_buf, dst_k_base + dst_head + s1_len, self.visit_k_buf[vi], self.visit_k_off[vi] + head_base, s2_len);
                    cb.copyBuffer(snap.local_kv_buf, dst_v_base + dst_head + s1_len, self.visit_v_buf[vi], self.visit_v_off[vi] + head_base, s2_len);
                }
            }
            li += 1;
        }
    }
    cb.copyBuffer(snap.conv_hist_buf, 0, self.conv_hist_buf, 0, self.conv_hist_buf.len);
    if (self.dspark_drafter) |*ds| {
        snap.dspark_snap = try ds.saveSnapshot(cb);
    }
    var dma_ops_buf: [192]gpu.Buffer = undefined;
    const dma_ops = snap.collectDmaOperands(self, &dma_ops_buf);
    try self.ctx.reserveTransfer(dma_ops);
    cb.commit() catch |err| {
        if (self.ctx.uncertain_submission) self.ctx.transferSubmitted(dma_ops);
        return err;
    };
    self.ctx.transferSubmitted(dma_ops);
    try self.ctx.waitIdle();
    return snap;
}

pub fn sharedPrefixFingerprint(self: *const Inkling2Model) u64 {
    const source_fingerprint = comptime source: {
        @setEvalBranchQuota(40000000);
        var source = std.hash.Wyhash.init(0);
        for (@import("inkling2.zig").source_files) |text| source.update(text);
        source.update(@embedFile("dspark.zig"));
        source.update(@embedFile("dflash2_ink2.zig"));
        source.update(@embedFile("kernels_inkling2.zig"));
        for (kprefill.source_files) |text| source.update(text);
        for (kdsp.source_files) |text| source.update(text);
        break :source source.final();
    };
    var key = std.hash.Wyhash.init(source_fingerprint);
    const draft_fingerprint = if (self.dspark_drafter) |*d| d.snapshotFingerprint() else 0;
    inline for (.{
        self.w.model_fingerprint, draft_fingerprint,           self.max_context,             self.prefill_chunk_rows,
        self.ctx.caps.vendor_id,  self.ctx.caps.device_id,     self.ctx.caps.driver_version, self.use_wmma,
        self.use_tfq3,            self.dspark_drafter != null,
    }) |value| key.update(std.mem.asBytes(&value));
    const env = self.dispatch_env;
    inline for (@typeInfo(DispatchEnv).@"struct".field_names) |name| {
        key.update(@field(env, name) orelse "");
        key.update("\x00");
    }
    return key.final();
}

pub fn sharedPrefixDiskPath(self: *const Inkling2Model, a: std.mem.Allocator, dir: []const u8) ![]u8 {
    var name: [80]u8 = undefined;
    const file = try std.fmt.bufPrint(&name, "inkling2-shared-{x:0>16}.kv", .{self.w.model_fingerprint});
    return std.fs.path.join(a, &.{ dir, file });
}

pub fn writeSharedPrefixSnapshot(self: *Inkling2Model, path: []const u8, snap: *const PrefixSnapshot) !void {
    if (snap.pos == 0 or snap.pos > shared_prefix_max_tokens or snap.tokens.len != snap.pos) return error.InvalidPrefixSnapshot;
    var writer = try CacheStreamWriter.beginRaw(self.a, path);
    const scratch = self.a.alloc(u8, 8 * 1024 * 1024) catch |err| {
        writer.abort();
        return err;
    };
    defer self.a.free(scratch);
    self.writeSharedPrefixBody(&writer, scratch, snap) catch |err| {
        writer.abort();
        return err;
    };
    try writer.finish();
}

pub fn writeSharedPrefixBody(self: *Inkling2Model, writer: *CacheStreamWriter, scratch: []u8, snap: *const PrefixSnapshot) !void {
    var hash = PrefixChecksum.init(.{});
    const header: SharedPrefixHeader = .{
        .compatibility = self.sharedPrefixFingerprint(),
        .tokens = snap.pos,
        .draft_tokens = if (snap.dspark_snap) |ds| ds.committed else 0,
        .has_draft = @intFromBool(snap.dspark_snap != null),
    };
    const ids_bytes = std.mem.sliceAsBytes(snap.tokens);
    hash.update(std.mem.asBytes(&header));
    hash.update(ids_bytes);
    try writer.writeAll(std.mem.asBytes(&header));
    try writer.writeAll(ids_bytes);
    if (snap.global_pages != null) {
        if (self.pos != snap.pos) return error.InvalidPrefixSnapshot;
        const head_bytes = @as(usize, snap.pos) * HEAD_DIM * 2;
        const head_stride = @as(usize, self.global_ring) * HEAD_DIM * 2;
        for (self.global_pages.?.buffers) |buffer| {
            for (0..NUM_KV_HEADS) |head| {
                try writeSnapshotRange(self.ctx, writer, &hash, scratch, buffer, head * head_stride, head_bytes);
            }
        }
    } else {
        for (snap.global_k_bufs, snap.global_v_bufs) |k, v| {
            try writeSnapshotBuffer(self.ctx, writer, &hash, scratch, k);
            try writeSnapshotBuffer(self.ctx, writer, &hash, scratch, v);
        }
    }
    try writeSnapshotBuffer(self.ctx, writer, &hash, scratch, snap.local_kv_buf);
    try writeSnapshotBuffer(self.ctx, writer, &hash, scratch, snap.conv_hist_buf);
    if (snap.dspark_snap) |ds| {
        try writeSnapshotBuffer(self.ctx, writer, &hash, scratch, ds.local_kv);
        if (ds.global_pages != null) {
            switch (self.dspark_drafter.?) {
                .dspark => |*drafter| {
                    if (drafter.committed != ds.committed) return error.InvalidPrefixSnapshot;
                    const sizes = drafter.snapshotBufferSizes(ds.committed);
                    for (drafter.global_pages.?.buffers, sizes[1..3]) |buffer, bytes| {
                        try writeSnapshotRange(self.ctx, writer, &hash, scratch, buffer, 0, bytes);
                    }
                },
                .dflash2 => return error.InvalidPrefixSnapshot,
            }
        } else {
            try writeSnapshotBuffer(self.ctx, writer, &hash, scratch, ds.global_k);
            try writeSnapshotBuffer(self.ctx, writer, &hash, scratch, ds.global_v);
        }
        try writeSnapshotBuffer(self.ctx, writer, &hash, scratch, ds.newest_f_buf);
    }
    try writer.writeAll(&hash.finalResult());
}

pub fn readSharedPrefixSnapshot(self: *Inkling2Model, path: []const u8) !PrefixSnapshot {
    const mapped = try os.mapFileReadOnly(self.a, path);
    defer os.unmapFile(mapped);
    if (mapped.len < @sizeOf(SharedPrefixHeader) + PrefixChecksum.digest_length) return error.InvalidPrefixSnapshot;
    const h = std.mem.bytesToValue(SharedPrefixHeader, mapped[0..@sizeOf(SharedPrefixHeader)]);
    if (!std.mem.eql(u8, &h.magic, "VKTFKV01") or h.compatibility != self.sharedPrefixFingerprint() or h.reserved != 0 or
        h.tokens == 0 or h.tokens > @min(self.max_context, shared_prefix_max_tokens) or
        h.has_draft != @as(u32, @intFromBool(self.dspark_drafter != null)) or h.draft_tokens > h.tokens or
        (h.has_draft == 0 and h.draft_tokens != 0)) return error.InvalidPrefixSnapshot;

    const local_win = @min(h.tokens, SWA_WINDOW);
    const global_bytes = align256(@as(usize, NUM_KV_HEADS) * h.tokens * HEAD_DIM * 2);
    const local_bytes = 2 * (NUM_VISITS - 8) * align256(@as(usize, NUM_KV_HEADS) * local_win * HEAD_DIM * 2);
    const conv_bytes = self.conv_hist_buf.len;
    const sizes: [4]usize = if (self.dspark_drafter) |*d| d.snapshotBufferSizes(h.draft_tokens) else @splat(0);
    const token_bytes = @as(usize, h.tokens) * @sizeOf(u32);
    const body_len = @sizeOf(SharedPrefixHeader) + token_bytes + 16 * global_bytes + local_bytes +
        conv_bytes + sizes[0] + sizes[1] + sizes[2] + sizes[3];
    if (mapped.len != body_len + PrefixChecksum.digest_length) return error.InvalidPrefixSnapshot;
    const body = mapped[0..body_len];
    var hash: [PrefixChecksum.digest_length]u8 = undefined;
    PrefixChecksum.hash(body, &hash, .{});
    if (!std.mem.eql(u8, &hash, mapped[body_len..])) return error.InvalidPrefixSnapshot;

    var off: usize = @sizeOf(SharedPrefixHeader);
    var snap: PrefixSnapshot = .{
        .pos = h.tokens,
        .local_win = local_win,
        .tokens = try self.a.alloc(u32, h.tokens),
    };
    errdefer snap.deinit(self.a, self.ctx);
    @memcpy(std.mem.sliceAsBytes(snap.tokens), body[off..][0..token_bytes]);
    off += token_bytes;
    for (snap.tokens) |id| if (id >= self.w.vocab_size) return error.InvalidPrefixSnapshot;

    for (&snap.global_k_bufs, &snap.global_v_bufs) |*k, *v| {
        k.* = try readSnapshotBuffer(self.ctx, body, &off, global_bytes);
        v.* = try readSnapshotBuffer(self.ctx, body, &off, global_bytes);
    }
    snap.local_kv_buf = try readSnapshotBuffer(self.ctx, body, &off, local_bytes);
    snap.conv_hist_buf = try readSnapshotBuffer(self.ctx, body, &off, conv_bytes);
    if (h.has_draft != 0) {
        snap.dspark_snap = .{ .committed = h.draft_tokens };
        const ds = &snap.dspark_snap.?;
        ds.local_kv = try readSnapshotBuffer(self.ctx, body, &off, sizes[0]);
        ds.global_k = try readSnapshotBuffer(self.ctx, body, &off, sizes[1]);
        ds.global_v = try readSnapshotBuffer(self.ctx, body, &off, sizes[2]);
        ds.newest_f_buf = try readSnapshotBuffer(self.ctx, body, &off, sizes[3]);
    }
    if (self.global_pages) |pool| {
        try self.restorePrefixSnapshot(&snap);
        snap.global_pages = try pool.snapshot(snap.pos);
        for (&snap.global_k_bufs, &snap.global_v_bufs) |*k, *v| {
            self.ctx.freeBuffer(k.*);
            self.ctx.freeBuffer(v.*);
            k.* = .{};
            v.* = .{};
        }
        if (snap.dspark_snap) |*ds| try self.dspark_drafter.?.retainRestoredPages(ds);
        self.reset();
    }
    return snap;
}

pub fn restorePrefixSnapshot(self: *Inkling2Model, snap: *const PrefixSnapshot) !void {
    if (self.global_pages) |pool| {
        if (self.dspark_drafter) |*ds| {
            if (snap.dspark_snap) |*saved| {
                try ds.prepareSnapshotRestore(saved);
            } else {
                try ds.ensureCapacity(snap.pos);
            }
        }
        if (snap.global_pages) |*saved| {
            try pool.restore(saved);
        } else {
            try pool.prepareWrite(0, snap.pos);
        }
    } else {
        try self.ensureGlobalKvCapacity(snap.pos);
    }
    self.pending_dspark_commit = null;
    self.has_logits = false;
    self.logits_softcapped = false;

    const g_head_bytes: usize = @as(usize, snap.pos) * @as(usize, HEAD_DIM) * 2;
    const l_head_bytes: usize = @as(usize, snap.local_win) * @as(usize, HEAD_DIM) * 2;
    const l_visit_bytes: usize = align256(@as(usize, NUM_KV_HEADS) * l_head_bytes);
    const g_ring_head_stride: u64 = @as(u64, self.global_ring) * @as(u64, HEAD_DIM) * 2;
    const l_ring_head_stride: u64 = @as(u64, self.local_ring) * @as(u64, HEAD_DIM) * 2;
    const row_bytes: u64 = @as(u64, HEAD_DIM) * 2;
    const start_slot: u32 = (snap.pos - snap.local_win) % self.local_ring;
    const first_len: u32 = @min(snap.local_win, self.local_ring - start_slot);
    const second_len: u32 = snap.local_win - first_len;

    const cb = self.ctx.beginCommandBuffer();
    var gi: usize = 0;
    var li: usize = 0;
    for (0..NUM_VISITS) |vi| {
        if (visitSchedule(vi).is_global) {
            if (snap.global_pages != null) continue;
            for (0..NUM_KV_HEADS) |kvh| {
                const dst_off = @as(u64, kvh) * g_ring_head_stride;
                const src_off = @as(u64, kvh) * @as(u64, g_head_bytes);
                cb.copyBuffer(self.visit_k_buf[vi], dst_off, snap.global_k_bufs[gi], src_off, g_head_bytes);
                cb.copyBuffer(self.visit_v_buf[vi], dst_off, snap.global_v_bufs[gi], src_off, g_head_bytes);
            }
            gi += 1;
        } else {
            const src_k_base: u64 = @as(u64, li * 2) * @as(u64, l_visit_bytes);
            const src_v_base: u64 = @as(u64, li * 2 + 1) * @as(u64, l_visit_bytes);
            for (0..NUM_KV_HEADS) |kvh| {
                const head_base = @as(u64, kvh) * l_ring_head_stride;
                const src_head = @as(u64, kvh) * @as(u64, l_head_bytes);
                const s1_off = head_base + @as(u64, start_slot) * row_bytes;
                const s1_len = @as(u64, first_len) * row_bytes;
                cb.copyBuffer(self.visit_k_buf[vi], self.visit_k_off[vi] + s1_off, snap.local_kv_buf, src_k_base + src_head, s1_len);
                cb.copyBuffer(self.visit_v_buf[vi], self.visit_v_off[vi] + s1_off, snap.local_kv_buf, src_v_base + src_head, s1_len);
                if (second_len > 0) {
                    const s2_len = @as(u64, second_len) * row_bytes;
                    cb.copyBuffer(self.visit_k_buf[vi], self.visit_k_off[vi] + head_base, snap.local_kv_buf, src_k_base + src_head + s1_len, s2_len);
                    cb.copyBuffer(self.visit_v_buf[vi], self.visit_v_off[vi] + head_base, snap.local_kv_buf, src_v_base + src_head + s1_len, s2_len);
                }
            }
            li += 1;
        }
    }
    cb.copyBuffer(self.conv_hist_buf, 0, snap.conv_hist_buf, 0, self.conv_hist_buf.len);
    if (self.dspark_drafter) |*ds| {
        if (snap.dspark_snap) |*dsn| {
            ds.restoreSnapshot(cb, dsn);
        }
    }
    try cb.commit();
    try self.ctx.waitIdle();

    self.pos = snap.pos;
    if (self.dspark_drafter) |*ds| {
        ds.reset();
        if (snap.dspark_snap) |dsn| ds.setCommitted(dsn.committed);
        ds.configureForPrompt(snap.tokens);
    }
}

pub fn reset(self: *Inkling2Model) void {
    self.pos = 0;
    self.has_logits = false;
    self.logits_softcapped = false;
    self.pending_dspark_commit = null;
    self.dspark_prof_steps = 0;
    if (self.dspark_drafter) |*ds| ds.reset();
    if (self.conv_hist_buf.len == 0) return;

    if (self.conv_hist_buf.ptr) |ptr| {
        if (self.conv_hist_buf.coherent) {
            @memset(ptr[0..self.conv_hist_buf.len], 0);
            return;
        }
    }

    const cb = self.ctx.beginCommandBuffer();
    var enc = cb.beginCompute();
    const words: u32 = @intCast(self.conv_hist_buf.len / 4);
    enc.setPipeline(self.p.zero_u32);
    enc.setBuffer(self.conv_hist_buf, 0, 0);
    enc.setU32Pair(words, 0, 1);
    enc.dispatchGroups(ceilDiv(words, 256), 1, 1);
    enc.end();
    cb.commit() catch return;
    self.ctx.waitIdle() catch {};
}

pub fn stats(self: *const Inkling2Model) Stats {
    return .{
        .weight_bytes = self.w.weight_bytes,
        .cache_hit = self.w.cache_hit,
        .eos_id = self.w.eos_id,
        .vocab_size = self.w.vocab_size,
        .unpadded_vocab = self.w.unpadded_vocab,
        .max_context = self.max_context,
    };
}

pub fn encodeConvRollback(self: *const Inkling2Model, enc: *gpu.Encoder, pending: PendingDSparkCommit) void {
    if (pending.count < pending.m) {
        enc.setPipeline(self.conv_rollback_pipe.?);
        enc.setBuffer(self.conv_hist_backup.?, 0, 0);
        enc.setBuffer(self.conv_trace_buf.?, 0, 1);
        enc.setBuffer(self.conv_hist_buf, 0, 2);
        enc.setU32Pair(pending.count, kdsp.BLOCK_ROWS, 3);
        enc.dispatchGroups(ceilDiv(NUM_VISITS * kdsp.CONV_VISIT_SITE_COLS, kdsp.VEC_WG_SIZE), 1, 1);
    }
}

pub fn encodePendingDSparkCommit(self: *Inkling2Model, enc: *gpu.Encoder) void {
    const pending = self.pending_dspark_commit orelse return;
    self.pending_dspark_commit = null;
    if (pending.count < pending.m) {
        self.encodeConvRollback(enc, pending);
        enc.barrier();
    }
    self.dspark_drafter.?.absorb(enc, self.taps_buf.?.view(0), pending.pos0, pending.count, self.targetRefs());
}

pub fn flushDSpark(self: *Inkling2Model) !void {
    try self.flushPendingDSparkCommit();
}

pub fn flushPendingDSparkCommit(self: *Inkling2Model) !void {
    if (self.pending_dspark_commit == null) return;
    const cb = self.ctx.beginCommandBuffer();
    var enc = cb.beginCompute();
    self.encodePendingDSparkCommit(&enc);
    enc.end();
    try cb.commit();
    try self.ctx.waitIdle();
}

pub fn prefill(self: *Inkling2Model, tokens: []const u32, need_logits: bool) !void {
    if (tokens.len == 0) return error.EmptyPrompt;
    try self.flushPendingDSparkCommit();
    if (@as(usize, self.pos) + tokens.len > self.max_context) return error.ContextLengthExceeded;
    try self.ensureGlobalKvCapacity(@intCast(@as(usize, self.pos) + tokens.len));
    if (self.dspark_drafter) |*ds| {
        ds.configureForPrompt(tokens);
    }

    var off: usize = 0;
    while (off < tokens.len) {
        const n: usize = @min(tokens.len - off, self.prefill_chunk_rows);
        const is_last = (off + n == tokens.len);
        try self.forwardChunk(tokens[off .. off + n], need_logits and is_last);
        off += n;
    }
}

pub fn decodeStep(self: *Inkling2Model, tok: u32, need_logits: bool) !void {
    try self.flushPendingDSparkCommit();
    try self.ensureGlobalKvCapacity(self.pos + 1);
    const one = [1]u32{tok};
    try self.forwardChunk(&one, need_logits);
}

pub fn forwardSpeculativeStep(self: *Inkling2Model, anchor_tok: u32, draft_depth: u32, out_tokens: []u32) !SpeculativeStepResult {
    if (self.dspark_drafter == null) return error.DSparkNotAttached;
    if (out_tokens.len == 0) return error.InvalidConfig;
    const pos0 = self.pos;
    if (pos0 >= self.max_context) return error.ContextLengthExceeded;
    if (anchor_tok >= self.w.vocab_size) return error.InvalidToken;

    const rem_ctx: u32 = self.max_context - pos0;
    const max_out: u32 = @intCast(@min(out_tokens.len, @as(usize, kdsp.BLOCK_ROWS)));
    const max_emit: u32 = @min(rem_ctx, max_out);
    try self.ensureGlobalKvCapacity(pos0 + max_emit);
    const max_draft: u32 = if (max_emit > 1) @min(draft_depth, @min(kdsp.MAX_DRAFT_DEPTH, max_emit - 1)) else 0;
    const dspark_prof = (self.dspark_prof_steps < 10) and
        (if (os.getEnv("VULKAN_TF_DSPARK_PROFILE")) |v| (v.len > 0 and v[0] == '1') else false);

    const dspark_thresh_env = os.getEnv("VULKAN_TF_DSPARK_THRESH");
    const dspark_gamma_env = os.getEnv("VULKAN_TF_DSPARK_GAMMA");
    const use_dspark_overlap = useDsparkOverlap(os.getEnv("VULKAN_TF_DSPARK_OVERLAP"));
    const reach_thresh = computeSafeReachEarlyExitThresh(dspark_thresh_env, dspark_gamma_env);
    const t0_ns: u64 = if (dspark_prof) os.nowNs() else 0;
    var draft_buf: [kdsp.MAX_DRAFT_DEPTH]u32 = @splat(0);
    var prob_buf: [kdsp.MAX_DRAFT_DEPTH]f32 = @splat(0.0);
    var k: usize = 0;
    if (self.pending_dspark_commit != null or max_draft > 0) {
        if (max_draft > 0) try self.dspark_drafter.?.prepareAnchor(anchor_tok);
        const refs = self.targetRefs();
        const cb = self.ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        if (use_dspark_overlap and self.pending_dspark_commit != null and max_draft > 0) {
            const pending = self.pending_dspark_commit.?;
            self.pending_dspark_commit = null;
            self.encodeConvRollback(&enc, pending);
            if (self.dspark_drafter.?.isDflash2() and pending.count < pending.m) enc.barrier();
            self.dspark_drafter.?.encodeAbsorbAndDraftWithThresh(
                &enc,
                self.taps_buf.?.view(0),
                pending.pos0,
                pending.count,
                anchor_tok,
                pos0,
                max_draft,
                refs,
                reach_thresh,
            );
        } else {
            self.encodePendingDSparkCommit(&enc);
            if (max_draft > 0) {
                self.dspark_drafter.?.encodeDraftBlockWithThresh(&enc, anchor_tok, pos0, max_draft, refs, reach_thresh);
            }
        }
        enc.end();
        try cb.commit();
        try self.ctx.waitIdle();
        if (max_draft > 0) {
            k = try self.dspark_drafter.?.readDraftedTokensWithProbs(max_draft, draft_buf[0..max_draft], prob_buf[0..max_draft]);
        }
    }
    const t1_ns: u64 = if (dspark_prof) os.nowNs() else 0;

    const verify_k: usize = if (self.dspark_drafter.?.isDflash2() and dspark_thresh_env == null and dspark_gamma_env == null)
        computeOptimalDraftCountGamma(prob_buf[0..k], DEFAULT_DFLASH2_GAMMA)
    else
        selectDraftVerifyCountWithGamma(
            prob_buf[0..k],
            dspark_thresh_env,
            dspark_gamma_env,
        );

    var verify_ids: [kdsp.BLOCK_ROWS]u32 = undefined;
    verify_ids[0] = anchor_tok;
    for (0..verify_k) |i| verify_ids[i + 1] = draft_buf[i];
    const m: usize = verify_k + 1;

    try self.forwardChunkOpts(verify_ids[0..m], .{
        .need_logits = false,
        .capture_taps = true,
        .absorb_taps = false,
        .trace_conv = true,
        .all_logits = true,
    });

    var t_next: [kdsp.BLOCK_ROWS]u32 = @splat(0);
    try self.ctx.download(self.out_tok_buf, 0, std.mem.sliceAsBytes(t_next[0..m]));

    var count: usize = 0;
    var matched: usize = 0;
    var all_matched = true;
    for (0..verify_k) |i| {
        out_tokens[count] = t_next[i];
        count += 1;
        if (t_next[i] == draft_buf[i]) {
            matched += 1;
        } else {
            all_matched = false;
            break;
        }
    }
    if (all_matched) {
        out_tokens[count] = t_next[verify_k];
        count += 1;
    }

    const t2_ns: u64 = if (dspark_prof) os.nowNs() else 0;
    if (dspark_prof) {
        var pbuf: [256]u8 = undefined;
        const cd_ms: f64 = if (t1_ns >= t0_ns) @as(f64, @floatFromInt(t1_ns - t0_ns)) / 1_000_000.0 else 0.0;
        const vf_ms: f64 = if (t2_ns >= t1_ns) @as(f64, @floatFromInt(t2_ns - t1_ns)) / 1_000_000.0 else 0.0;
        const p0: f32 = if (k > 0) prob_buf[0] else 0.0;
        const line = std.fmt.bufPrint(&pbuf, "DSPARK_PROF pos={d} commit_draft={d:.2}ms verify={d:.2}ms matched={d}/{d} kept={d}/{d} p0={d:.3}\n", .{
            pos0,
            cd_ms,
            vf_ms,
            matched,
            verify_k,
            verify_k,
            k,
            p0,
        }) catch "";
        os.writeStderr(line);
        self.dspark_prof_steps += 1;
    }

    self.pos = pos0 + @as(u32, @intCast(count));
    self.has_logits = false;
    self.logits_softcapped = false;
    self.pending_dspark_commit = .{ .pos0 = pos0, .count = @intCast(count), .m = @intCast(m) };
    return .{ .count = count, .drafted = verify_k, .accepted = matched };
}
