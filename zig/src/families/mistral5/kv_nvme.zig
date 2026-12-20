//! Mistral 5 500K-context 3-tier Sparse MQA KV cache (kv=device | kv=host | kv=nvme with O_DIRECT + O(1) LRU).
const std = @import("std");
const builtin = @import("builtin");
const Allocator = std.mem.Allocator;

pub const block_tokens: usize = 64;
pub const align_io: usize = 4096;
pub const none_slot: u32 = std.math.maxInt(u32);

pub const KvMode = enum {
    device,
    host,
    nvme,
};

pub const KvTierConfig = struct {
    mode: KvMode = .nvme,
    num_layers: usize,
    max_seq: usize = 512_000,
    head_dim: usize = 256,
    idx_dim: usize = 128,
    hot_blocks_per_layer: usize = 256,
    host_mib: usize = 1536,
    nvme_dir: []const u8 = "/tmp",

    pub fn blocksPerLayer(self: KvTierConfig) usize {
        return (self.max_seq + block_tokens - 1) / block_tokens;
    }

    pub fn rawBlockBytes(self: KvTierConfig) usize {
        return block_tokens * (2 * self.head_dim + 8 + self.idx_dim + 4);
    }

    pub fn alignedBlockBytes(self: KvTierConfig) usize {
        const raw = self.rawBlockBytes();
        return ((raw + align_io - 1) / align_io) * align_io;
    }

    pub fn kOff(self: KvTierConfig) usize { _ = self; return 0; }
    pub fn kScaleOff(self: KvTierConfig) usize { return block_tokens * self.head_dim; }
    pub fn vOff(self: KvTierConfig) usize { return self.kScaleOff() + block_tokens * 4; }
    pub fn vScaleOff(self: KvTierConfig) usize { return self.vOff() + block_tokens * self.head_dim; }
    pub fn kIdxOff(self: KvTierConfig) usize { return self.vScaleOff() + block_tokens * 4; }
    pub fn kIdxScaleOff(self: KvTierConfig) usize { return self.kIdxOff() + block_tokens * self.idx_dim; }
};

/// O(1) doubly-linked LRU over host RAM KV block slots across all MQA layers of one slot.
pub const BlockLru = struct {
    cap: u32,
    used: u32 = 0,
    head: u32 = none_slot,
    tail: u32 = none_slot,
    prev: []u32,
    next: []u32,
    owner_layer: []u16,
    owner_block: []i32,

    pub const AllocResult = struct {
        slot: u32,
        evicted_layer: u16 = 0,
        evicted_block: i32 = -1,
    };

    pub fn init(a: Allocator, cap: usize) !BlockLru {
        if (cap == 0 or cap >= none_slot) return error.InvalidLruCap;
        const prev = try a.alloc(u32, cap);
        errdefer a.free(prev);
        const next = try a.alloc(u32, cap);
        errdefer a.free(next);
        const owner_layer = try a.alloc(u16, cap);
        errdefer a.free(owner_layer);
        const owner_block = try a.alloc(i32, cap);
        errdefer a.free(owner_block);
        @memset(prev, none_slot);
        @memset(next, none_slot);
        @memset(owner_layer, 0);
        @memset(owner_block, -1);
        return .{
            .cap = @intCast(cap),
            .prev = prev,
            .next = next,
            .owner_layer = owner_layer,
            .owner_block = owner_block,
        };
    }

    pub fn deinit(self: *BlockLru, a: Allocator) void {
        a.free(self.owner_block);
        a.free(self.owner_layer);
        a.free(self.next);
        a.free(self.prev);
        self.* = undefined;
    }

    pub fn reset(self: *BlockLru) void {
        self.used = 0;
        self.head = none_slot;
        self.tail = none_slot;
        @memset(self.prev, none_slot);
        @memset(self.next, none_slot);
        @memset(self.owner_block, -1);
    }

    pub fn touch(self: *BlockLru, slot: u32) void {
        if (slot == self.head) return;
        self.unlink(slot);
        self.pushHead(slot);
    }

    pub fn allocSlot(self: *BlockLru, layer: u16, block: i32) AllocResult {
        if (self.used < self.cap) {
            const slot = self.used;
            self.used += 1;
            self.owner_layer[slot] = layer;
            self.owner_block[slot] = block;
            self.pushHead(slot);
            return .{ .slot = slot };
        }
        const slot = self.tail;
        const ev_l = self.owner_layer[slot];
        const ev_b = self.owner_block[slot];
        self.unlink(slot);
        self.owner_layer[slot] = layer;
        self.owner_block[slot] = block;
        self.pushHead(slot);
        return .{ .slot = slot, .evicted_layer = ev_l, .evicted_block = ev_b };
    }

    fn unlink(self: *BlockLru, slot: u32) void {
        const p = self.prev[slot];
        const n = self.next[slot];
        if (p != none_slot) self.next[p] = n else self.head = n;
        if (n != none_slot) self.prev[n] = p else self.tail = p;
        self.prev[slot] = none_slot;
        self.next[slot] = none_slot;
    }

    fn pushHead(self: *BlockLru, slot: u32) void {
        self.prev[slot] = none_slot;
        self.next[slot] = self.head;
        if (self.head != none_slot) self.prev[self.head] = slot else self.tail = slot;
        self.head = slot;
    }
};

var g_nvme_seq: std.atomic.Value(u64) = .init(0);

/// Per-slot 4 KiB-aligned O_DIRECT NVMe block file with automatic buffered fallback and unlink on deinit.
pub const NvmeBlockFile = struct {
    fd: std.posix.fd_t = -1,
    direct: bool = false,
    block_bytes: usize,
    blocks_per_layer: usize,
    path_buf: [256]u8 = @splat(0),
    path_len: usize = 0,

    pub fn open(dir: []const u8, block_bytes: usize, blocks_per_layer: usize) !NvmeBlockFile {
        if ((block_bytes % align_io) != 0) return error.UnalignedBlockBytes;
        const seq = g_nvme_seq.fetchAdd(1, .monotonic);
        const pid = if (builtin.os.tag == .linux) std.os.linux.getpid() else 0;
        var self: NvmeBlockFile = .{
            .block_bytes = block_bytes,
            .blocks_per_layer = blocks_per_layer,
        };
        const base = if (dir.len > 0) dir else "/tmp";
        const path = try std.fmt.bufPrint(self.path_buf[0 .. self.path_buf.len - 1], "{s}/tf_ml5_kv_{d}_{d}.bin", .{ base, pid, seq });
        self.path_buf[path.len] = 0;
        self.path_len = path.len;
        const path_z: [*:0]const u8 = @ptrCast(&self.path_buf);

        const flags_direct: std.c.O = .{
            .ACCMODE = .RDWR,
            .CREAT = true,
            .TRUNC = true,
            .DIRECT = (builtin.os.tag == .linux),
        };
        const fd_direct = std.c.open(path_z, flags_direct, @as(std.c.mode_t, 0o600));
        if (fd_direct >= 0) {
            self.fd = fd_direct;
            self.direct = (builtin.os.tag == .linux);
            return self;
        }
        const flags_buf: std.c.O = .{
            .ACCMODE = .RDWR,
            .CREAT = true,
            .TRUNC = true,
        };
        const fd_buf = std.c.open(path_z, flags_buf, @as(std.c.mode_t, 0o600));
        if (fd_buf < 0) return error.NvmeOpenFailed;
        self.fd = fd_buf;
        self.direct = false;
        return self;
    }

    pub fn close(self: *NvmeBlockFile) void {
        if (self.fd >= 0) {
            _ = std.c.close(self.fd);
            self.fd = -1;
        }
        if (self.path_len > 0) {
            const z: [*:0]const u8 = @ptrCast(&self.path_buf);
            _ = std.c.unlink(z);
            self.path_len = 0;
        }
    }

    fn fileOffset(self: *const NvmeBlockFile, layer: usize, block: usize) i64 {
        const idx = layer * self.blocks_per_layer + block;
        return @intCast(idx * self.block_bytes);
    }

    pub fn writeBlock(self: *const NvmeBlockFile, layer: usize, block: usize, buf: []const u8) !void {
        if (buf.len != self.block_bytes) return error.BadBlockBuffer;
        const off = self.fileOffset(layer, block);
        var done: usize = 0;
        while (done < buf.len) {
            const n = std.c.pwrite(self.fd, buf.ptr + done, buf.len - done, off + @as(i64, @intCast(done)));
            if (n <= 0) return error.NvmeWriteFailed;
            done += @intCast(n);
        }
    }

    pub fn readBlock(self: *const NvmeBlockFile, layer: usize, block: usize, buf: []u8) !void {
        if (buf.len != self.block_bytes) return error.BadBlockBuffer;
        const off = self.fileOffset(layer, block);
        var done: usize = 0;
        while (done < buf.len) {
            const n = std.c.pread(self.fd, buf.ptr + done, buf.len - done, off + @as(i64, @intCast(done)));
            if (n <= 0) return error.NvmeReadFailed;
            done += @intCast(n);
        }
    }
};

pub const BlockLoc = enum(u8) {
    empty = 0,
    host = 1,
    nvme = 2,
};

pub const TierStats = struct {
    host_hits: u64 = 0,
    nvme_reads: u64 = 0,
    nvme_writes: u64 = 0,
};

/// Host-side tiered Sparse MQA KV store managing 4 KiB-aligned Host RAM LRU + O_DIRECT NVMe spill for 500K+ context.
pub const TieredKvStore = struct {
    a: Allocator,
    cfg: KvTierConfig,
    block_bytes: usize,
    blocks_per_layer: usize,
    lru: BlockLru,
    host_pool: []align(align_io) u8,
    slot_table: []u32,
    loc_table: []BlockLoc,
    nvme: ?NvmeBlockFile = null,
    stats: TierStats = .{},

    pub fn init(a: Allocator, cfg: KvTierConfig) !TieredKvStore {
        const block_bytes = cfg.alignedBlockBytes();
        const blocks_per_layer = cfg.blocksPerLayer();
        const total_blocks = cfg.num_layers * blocks_per_layer;

        const host_budget_bytes: usize = @max(cfg.host_mib * 1024 * 1024, block_bytes * 8);
        const cap = @max(@min(host_budget_bytes / block_bytes, total_blocks), 1);

        var lru = try BlockLru.init(a, cap);
        errdefer lru.deinit(a);

        const host_pool = try a.alignedAlloc(u8, .fromByteUnits(align_io), cap * block_bytes);
        errdefer a.free(host_pool);
        @memset(host_pool, 0);

        const slot_table = try a.alloc(u32, total_blocks);
        errdefer a.free(slot_table);
        @memset(slot_table, none_slot);

        const loc_table = try a.alloc(BlockLoc, total_blocks);
        errdefer a.free(loc_table);
        @memset(loc_table, .empty);

        var nvme: ?NvmeBlockFile = null;
        if (cfg.mode == .nvme) {
            nvme = try NvmeBlockFile.open(cfg.nvme_dir, block_bytes, blocks_per_layer);
        }
        errdefer if (nvme) |*f| f.close();

        return .{
            .a = a,
            .cfg = cfg,
            .block_bytes = block_bytes,
            .blocks_per_layer = blocks_per_layer,
            .lru = lru,
            .host_pool = host_pool,
            .slot_table = slot_table,
            .loc_table = loc_table,
            .nvme = nvme,
        };
    }

    pub fn deinit(self: *TieredKvStore) void {
        if (self.nvme) |*f| f.close();
        self.a.free(self.loc_table);
        self.a.free(self.slot_table);
        self.a.free(self.host_pool);
        self.lru.deinit(self.a);
        self.* = undefined;
    }

    pub fn reset(self: *TieredKvStore) void {
        self.lru.reset();
        @memset(self.slot_table, none_slot);
        @memset(self.loc_table, .empty);
        self.stats = .{};
    }

    fn slotBytes(self: *TieredKvStore, slot: u32) []u8 {
        const off = @as(usize, slot) * self.block_bytes;
        return self.host_pool[off .. off + self.block_bytes];
    }

    fn tableIndex(self: *const TieredKvStore, layer: usize, block: usize) usize {
        return layer * self.blocks_per_layer + block;
    }

    fn ensureResidentSlot(self: *TieredKvStore, layer: usize, block: usize, load_existing: bool) !u32 {
        const tidx = self.tableIndex(layer, block);
        if (self.loc_table[tidx] == .host and self.slot_table[tidx] != none_slot) {
            const slot = self.slot_table[tidx];
            self.lru.touch(slot);
            self.stats.host_hits += 1;
            return slot;
        }

        const alloc_res = self.lru.allocSlot(@intCast(layer), @intCast(block));
        if (alloc_res.evicted_block >= 0) {
            const ev_l: usize = alloc_res.evicted_layer;
            const ev_b: usize = @intCast(alloc_res.evicted_block);
            const ev_tidx = self.tableIndex(ev_l, ev_b);
            if (self.nvme) |*nf| {
                try nf.writeBlock(ev_l, ev_b, self.slotBytes(alloc_res.slot));
                self.stats.nvme_writes += 1;
                self.loc_table[ev_tidx] = .nvme;
            } else {
                return error.HostKvPoolExhausted;
            }
            self.slot_table[ev_tidx] = none_slot;
        }

        const dst = self.slotBytes(alloc_res.slot);
        if (self.loc_table[tidx] == .nvme) {
            const nf = &(self.nvme orelse return error.MissingNvmeBackend);
            try nf.readBlock(layer, block, dst);
            self.stats.nvme_reads += 1;
        } else {
            @memset(dst, 0);
        }
        _ = load_existing;

        self.slot_table[tidx] = alloc_res.slot;
        self.loc_table[tidx] = .host;
        return alloc_res.slot;
    }

    /// Writes a single token's FP8 K/V + FP32 scales (and optional indexer K/scale) at `pos`.
    pub fn putToken(self: *TieredKvStore, layer: usize, pos: usize, k_fp8: []const u8, k_scale: f32, v_fp8: []const u8, v_scale: f32) !void {
        return self.putTokenFull(layer, pos, k_fp8, k_scale, v_fp8, v_scale, null, 0.0);
    }

    pub fn putTokenFull(
        self: *TieredKvStore,
        layer: usize,
        pos: usize,
        k_fp8: []const u8,
        k_scale: f32,
        v_fp8: []const u8,
        v_scale: f32,
        ki_fp8: ?[]const u8,
        ki_scale: f32,
    ) !void {
        const block = pos / block_tokens;
        const off_tok = pos % block_tokens;
        const hd = self.cfg.head_dim;
        if (k_fp8.len != hd or v_fp8.len != hd) return error.BadKvHeadDim;

        const slot = try self.ensureResidentSlot(layer, block, false);
        const buf = self.slotBytes(slot);
        const k_base = self.cfg.kOff() + off_tok * hd;
        const ks_base = self.cfg.kScaleOff() + off_tok * 4;
        const v_base = self.cfg.vOff() + off_tok * hd;
        const vs_base = self.cfg.vScaleOff() + off_tok * 4;
        @memcpy(buf[k_base .. k_base + hd], k_fp8);
        std.mem.writeInt(u32, buf[ks_base..][0..4], @bitCast(k_scale), .little);
        @memcpy(buf[v_base .. v_base + hd], v_fp8);
        std.mem.writeInt(u32, buf[vs_base..][0..4], @bitCast(v_scale), .little);
        if (ki_fp8) |ki| {
            const id = self.cfg.idx_dim;
            if (ki.len == id and id > 0) {
                const ki_base = self.cfg.kIdxOff() + off_tok * id;
                const kis_base = self.cfg.kIdxScaleOff() + off_tok * 4;
                @memcpy(buf[ki_base .. ki_base + id], ki);
                std.mem.writeInt(u32, buf[kis_base..][0..4], @bitCast(ki_scale), .little);
            }
        }
    }

    /// Block-batched write of `count` contiguous tokens `[start_pos .. start_pos + count)` (64x fewer LRU ops).
    pub fn putTokensRange(
        self: *TieredKvStore, layer: usize, start_pos: usize, count: usize,
        k_fp8: []const u8, k_scales: []const f32, v_fp8: []const u8, v_scales: []const f32,
        ki_fp8: ?[]const u8, ki_scales: ?[]const f32,
    ) !void {
        if (count == 0) return;
        const hd = self.cfg.head_dim;
        const id = self.cfg.idx_dim;
        if (k_fp8.len < count * hd or v_fp8.len < count * hd or k_scales.len < count or v_scales.len < count) return error.BadKvHeadDim;
        const has_ki = (ki_fp8 != null and ki_scales != null and id > 0 and ki_fp8.?.len >= count * id and ki_scales.?.len >= count);
        var done: usize = 0;
        while (done < count) {
            const p = start_pos + done;
            const off_tok = p % block_tokens;
            const take = @min(block_tokens - off_tok, count - done);
            const buf = self.slotBytes(try self.ensureResidentSlot(layer, p / block_tokens, false));
            @memcpy(buf[self.cfg.kOff() + off_tok * hd ..][0 .. take * hd], k_fp8[done * hd ..][0 .. take * hd]);
            @memcpy(buf[self.cfg.kScaleOff() + off_tok * 4 ..][0 .. take * 4], std.mem.sliceAsBytes(k_scales[done .. done + take]));
            @memcpy(buf[self.cfg.vOff() + off_tok * hd ..][0 .. take * hd], v_fp8[done * hd ..][0 .. take * hd]);
            @memcpy(buf[self.cfg.vScaleOff() + off_tok * 4 ..][0 .. take * 4], std.mem.sliceAsBytes(v_scales[done .. done + take]));
            if (has_ki) {
                @memcpy(buf[self.cfg.kIdxOff() + off_tok * id ..][0 .. take * id], ki_fp8.?[done * id ..][0 .. take * id]);
                @memcpy(buf[self.cfg.kIdxScaleOff() + off_tok * 4 ..][0 .. take * 4], std.mem.sliceAsBytes(ki_scales.?[done .. done + take]));
            }
            done += take;
        }
    }

    /// Reads contiguous indexer K + scales for `[0 .. count)` of `layer` into contiguous host buffers.
    pub fn readIdxRange(self: *TieredKvStore, layer: usize, count: usize, ki_out: []u8, kis_out: []f32) !void {
        const id = self.cfg.idx_dim;
        if (id == 0 or count == 0) return;
        var pos: usize = 0;
        while (pos < count) {
            const block = pos / block_tokens;
            const off_tok = pos % block_tokens;
            const take = @min(block_tokens - off_tok, count - pos);
            const slot = try self.ensureResidentSlot(layer, block, true);
            const buf = self.slotBytes(slot);
            const ki_src = self.cfg.kIdxOff() + off_tok * id;
            const kis_src = self.cfg.kIdxScaleOff() + off_tok * 4;
            @memcpy(ki_out[pos * id .. (pos + take) * id], buf[ki_src .. ki_src + take * id]);
            @memcpy(std.mem.sliceAsBytes(kis_out[pos .. pos + take]), buf[kis_src .. kis_src + take * 4]);
            pos += take;
        }
    }

    /// Stores a completed 64-token block payload (copied from VRAM hot block) into the Host LRU / NVMe tier.
    pub fn putFullBlock(self: *TieredKvStore, layer: usize, block: usize, raw_block: []const u8) !void {
        if (raw_block.len < self.cfg.rawBlockBytes()) return error.ShortBlockCopy;
        const slot = try self.ensureResidentSlot(layer, block, false);
        const dst = self.slotBytes(slot);
        const n = self.cfg.rawBlockBytes();
        @memcpy(dst[0..n], raw_block[0..n]);
        if (n < dst.len) @memset(dst[n..], 0);
    }

    /// Gathers selected `positions` (e.g. DSA top-2048) into compact host buffers for single-DMA GPU upload.
    pub fn gatherPositions(
        self: *TieredKvStore,
        layer: usize,
        positions: []const i32,
        k_out: []u8,
        ks_out: []f32,
        v_out: []u8,
        vs_out: []f32,
    ) !usize {
        const hd = self.cfg.head_dim;
        var count: usize = 0;
        for (positions) |raw_pos| {
            if (raw_pos < 0) continue;
            const pos: usize = @intCast(raw_pos);
            const block = pos / block_tokens;
            const off_tok = pos % block_tokens;
            const slot = try self.ensureResidentSlot(layer, block, true);
            const buf = self.slotBytes(slot);
            const k_base = self.cfg.kOff() + off_tok * hd;
            const ks_base = self.cfg.kScaleOff() + off_tok * 4;
            const v_base = self.cfg.vOff() + off_tok * hd;
            const vs_base = self.cfg.vScaleOff() + off_tok * 4;
            @memcpy(k_out[count * hd .. (count + 1) * hd], buf[k_base .. k_base + hd]);
            ks_out[count] = @bitCast(std.mem.readInt(u32, buf[ks_base..][0..4], .little));
            @memcpy(v_out[count * hd .. (count + 1) * hd], buf[v_base .. v_base + hd]);
            vs_out[count] = @bitCast(std.mem.readInt(u32, buf[vs_base..][0..4], .little));
            count += 1;
        }
        return count;
    }
};

test "kv_nvme: O_DIRECT NVMe eviction and sparse top-k gather round-trips bit-exact up to 512K offsets" {
    const a = std.testing.allocator;
    // Force tiny host LRU (8 blocks) so writing 16 blocks triggers NVMe spills and reloads.
    var store = try TieredKvStore.init(a, .{
        .mode = .nvme,
        .num_layers = 2,
        .max_seq = 512_000,
        .head_dim = 256,
        .host_mib = 0,
        .nvme_dir = "/tmp",
    });
    defer store.deinit();

    var k_in: [256]u8 = undefined;
    var v_in: [256]u8 = undefined;
    const test_positions = [_]usize{
        0, 63, 64, 128, 192, 256, 320, 384, 448, 512, 576, 640, 704, 768, 832, 511_999,
    };
    for (test_positions, 0..) |pos, idx| {
        for (0..256) |d| {
            k_in[d] = @intCast((idx * 13 + d) & 0xff);
            v_in[d] = @intCast((idx * 29 + d * 3) & 0xff);
        }
        try store.putToken(idx % 2, pos, &k_in, @as(f32, @floatFromInt(idx + 1)) * 0.25, &v_in, @as(f32, @floatFromInt(idx + 1)) * 0.5);
    }
    try std.testing.expect(store.stats.nvme_writes > 0);

    var q_pos = [_]i32{ 0, 128, 512, 768, -1 };
    var k_out: [5 * 256]u8 = undefined;
    var v_out: [5 * 256]u8 = undefined;
    var ks_out: [5]f32 = undefined;
    var vs_out: [5]f32 = undefined;
    const got = try store.gatherPositions(0, &q_pos, &k_out, &ks_out, &v_out, &vs_out);
    try std.testing.expectEqual(@as(usize, 4), got);
    try std.testing.expect(store.stats.nvme_reads > 0);
    // Verify position 0 (idx=0) came back bit-exact from NVMe.
    try std.testing.expectEqual(@as(u8, 0), k_out[0]);
    try std.testing.expectEqual(@as(u8, 1), k_out[1]);
    try std.testing.expectApproxEqAbs(@as(f32, 0.25), ks_out[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), vs_out[0], 1e-6);
    // Verify high 512K position (511,999, layer 1, idx 15) came back bit-exact.
    const hi_pos = [_]i32{511_999};
    const got_hi = try store.gatherPositions(1, &hi_pos, &k_out, &ks_out, &v_out, &vs_out);
    try std.testing.expectEqual(@as(usize, 1), got_hi);
    try std.testing.expectEqual(@as(u8, @intCast((15 * 13) & 0xff)), k_out[0]);
    try std.testing.expectApproxEqAbs(@as(f32, 4.0), ks_out[0], 1e-6);

    // Verify indexer K + scale round-trip via putTokenFull + readIdxRange across blocks.
    var ki_in: [128]u8 = @splat(0x5a);
    try store.putTokenFull(0, 65, &k_in, 1.5, &v_in, 2.5, &ki_in, 0.75);
    var ki_out: [66 * 128]u8 = undefined;
    var kis_out: [66]f32 = undefined;
    try store.readIdxRange(0, 66, &ki_out, &kis_out);
    try std.testing.expectEqual(@as(u8, 0x5a), ki_out[65 * 128]);
    try std.testing.expectApproxEqAbs(@as(f32, 0.75), kis_out[65], 1e-6);
}

test "kv_nvme: 1,048,576 (1M) context 64-bit NVMe offsets (>4 GiB) and sparse gather bounds" {
    const a = std.testing.allocator;
    const cfg: KvTierConfig = .{
        .mode = .nvme,
        .num_layers = 9,
        .max_seq = 1_048_576,
        .head_dim = 256,
        .idx_dim = 128,
        .host_mib = 0,
        .nvme_dir = "/tmp",
    };
    try std.testing.expectEqual(@as(usize, 16_384), cfg.blocksPerLayer());
    try std.testing.expectEqual(@as(usize, 45_056), cfg.alignedBlockBytes());
    // Layer 8 last block (pos=1,048,575) exceeds 4 GiB (6.19 GiB) -> verifies 64-bit fileOffset.
    var store = try TieredKvStore.init(a, cfg);
    defer store.deinit();
    const max_off = store.nvme.?.fileOffset(8, cfg.blocksPerLayer() - 1);
    try std.testing.expect(max_off > (@as(i64, 4) << 30));

    var k_in: [256]u8 = @splat(0x3c);
    var v_in: [256]u8 = @splat(0xa5);
    var ki_in: [128]u8 = @splat(0x71);
    const pos_1m: usize = 1_048_575;
    try store.putTokenFull(8, pos_1m, &k_in, 3.25, &v_in, 1.75, &ki_in, 0.5);
    // Force eviction of layer-8 1M block to NVMe via 10 distinct blocks on layer 0.
    for (0..10) |b| {
        k_in[0] = @intCast(b);
        try store.putToken(0, b * block_tokens, &k_in, 1.0, &v_in, 1.0);
    }
    try std.testing.expect(store.stats.nvme_writes > 0);
    var k_out: [256]u8 = undefined;
    var v_out: [256]u8 = undefined;
    var ks_out: [1]f32 = undefined;
    var vs_out: [1]f32 = undefined;
    const q = [_]i32{@intCast(pos_1m)};
    const got = try store.gatherPositions(8, &q, &k_out, &ks_out, &v_out, &vs_out);
    try std.testing.expectEqual(@as(usize, 1), got);
    try std.testing.expectEqual(@as(u8, 0x3c), k_out[0]);
    try std.testing.expectEqual(@as(u8, 0xa5), v_out[255]);
    try std.testing.expectApproxEqAbs(@as(f32, 3.25), ks_out[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 1.75), vs_out[0], 1e-6);
}
