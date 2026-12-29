//! Metal `utq.v1` LUT upload and `CheckpointPlan`-backed shard store with 4-byte alignment and rollback.

const std = @import("std");
const utq = @import("core").utq;

/// Returns true iff `data_start` aligns to 16 KiB on a compatible host page size for `bufferNoCopy`.
pub fn canZeroCopyMmap(data_start: usize, page_size: usize) bool {
    return data_start % utq.format.align_16k == 0 and page_size != 0 and (utq.format.align_16k % page_size) == 0;
}

fn alignUp16(v: usize) !usize {
    const added = std.math.add(usize, v, 15) catch return error.Overflow;
    return added & ~@as(usize, 15);
}

pub const planBytes = @import("store_size.zig").planBytes;

fn readRangeInto(io: std.Io, file: std.Io.File, file_off: u64, dst: []u8) !void {
    var done: usize = 0;
    while (done < dst.len) {
        const chunk = @min(dst.len - done, 1 << 20);
        const n = try file.readPositionalAll(io, dst[done..][0..chunk], file_off + done);
        if (n != chunk) return error.UnexpectedEof;
        done += n;
    }
}

/// Parameterized Metal UTQ shard store holding verified LUTs and aligned shard weight views.
pub fn StoreFor(comptime M: type) type {
    return struct {
        const Self = @This();

        pub const Ref = struct {
            buf: M.Buffer,
            off: usize = 0,
        };

        pub const Weight = struct {
            words: Ref,
            scales: Ref,
            signs: Ref,
            rate: utq.plan.RateLayout,
            experts: usize,
            n_rt: usize,
            n_cb: usize,
            eff_n: usize,
            eff_k: usize,
            signs_per_expert: bool,
            is_zero_copy: bool,

            /// Returns the `(bpw_x2, codebook)` pair for `expert_idx`.
            pub fn expertPair(self: Weight, expert_idx: usize) !struct { bpw_x2: u8, codebook: utq.CodebookId } {
                if (expert_idx >= self.experts) return error.InvalidExpertIndex;
                return switch (self.rate) {
                    .uniform => |u| .{ .bpw_x2 = u.bpw_x2, .codebook = u.codebook },
                    .per_expert => |p| .{ .bpw_x2 = p.bpw_x2[expert_idx], .codebook = p.codebook[expert_idx] },
                };
            }

            /// Returns the 4-byte-aligned words buffer view for `expert_idx`.
            pub fn expertWords(self: Weight, expert_idx: usize) !Ref {
                if (expert_idx >= self.experts) return error.InvalidExpertIndex;
                const delta: usize = switch (self.rate) {
                    .uniform => |u| blk: {
                        const tiles = try std.math.mul(usize, self.n_rt, self.n_cb);
                        const bytes = try std.math.mul(usize, tiles, utq.format.tileWords(u.bpw_x2) * 4);
                        break :blk try std.math.mul(usize, expert_idx, bytes);
                    },
                    .per_expert => |p| std.math.cast(usize, try std.math.mul(u64, p.word_offsets[expert_idx], 4)) orelse return error.Overflow,
                };
                return .{ .buf = self.words.buf, .off = try std.math.add(usize, self.words.off, delta) };
            }

            /// Returns the 4-byte-aligned scales buffer view for `expert_idx`.
            pub fn expertScales(self: Weight, expert_idx: usize) !Ref {
                if (expert_idx >= self.experts) return error.InvalidExpertIndex;
                const rows = try std.math.mul(usize, self.n_rt, utq.format.tile_rows);
                const delta = try std.math.mul(usize, try std.math.mul(usize, expert_idx, rows), 4);
                return .{ .buf = self.scales.buf, .off = try std.math.add(usize, self.scales.off, delta) };
            }

            /// Returns the 4-byte-aligned signs buffer view for `expert_idx` (or shared signs when broadcast).
            pub fn expertSigns(self: Weight, expert_idx: usize) !Ref {
                if (expert_idx >= self.experts) return error.InvalidExpertIndex;
                if (!self.signs_per_expert) return self.signs;
                const k_pad = try std.math.mul(usize, self.n_cb, utq.format.tile_cols);
                const delta = try std.math.mul(usize, expert_idx, (k_pad >> 5) * 4);
                return .{ .buf = self.signs.buf, .off = try std.math.add(usize, self.signs.off, delta) };
            }
        };

        const Backing = union(enum) {
            zero_copy: struct { map: M.MappedFile, buf: M.Buffer },
            buffered: M.Buffer,

            fn deinit(self: Backing) void {
                switch (self) {
                    .zero_copy => |zc| {
                        zc.buf.deinit();
                        zc.map.deinit();
                    },
                    .buffered => |b| b.deinit(),
                }
            }
        };

        const Staged = struct {
            key: []u8,
            weight: Weight,
        };

        gpa: std.mem.Allocator,
        lut_i8: M.Buffer,
        backings: std.ArrayList(Backing) = .empty,
        weights: std.StringHashMapUnmanaged(Weight) = .empty,
        zero_copy_shards: usize = 0,
        buffered_shards: usize = 0,
        aligned_copy_shards: usize = 0,

        /// Verifies the canonical embedded LUT SHA-256 and uploads the 1,664-byte signed-int8 codebook blob.
        pub fn init(gpa: std.mem.Allocator, device: M.Device) !Self {
            try utq.luts.verifyCanonical();
            const lut_buf = try device.buffer(utq.luts.blob_bytes, M.ResourceOptions.shared);
            errdefer lut_buf.deinit();
            @memcpy(lut_buf.contents()[0..utq.luts.blob_bytes], utq.luts.canonical_blob);
            return .{ .gpa = gpa, .lut_i8 = lut_buf };
        }

        fn cloneRate(a: std.mem.Allocator, rate: utq.plan.RateLayout) !utq.plan.RateLayout {
            return switch (rate) {
                .uniform => rate,
                .per_expert => |p| blk: {
                    const bpw = try a.dupe(u8, p.bpw_x2);
                    errdefer a.free(bpw);
                    const cb = try a.dupe(utq.CodebookId, p.codebook);
                    errdefer a.free(cb);
                    const off = try a.dupe(u64, p.word_offsets);
                    break :blk .{ .per_expert = .{ .bpw_x2 = bpw, .codebook = cb, .word_offsets = off, .pair_mask = p.pair_mask } };
                },
            };
        }

        fn deinitRate(a: std.mem.Allocator, rate: utq.plan.RateLayout) void {
            switch (rate) {
                .uniform => {},
                .per_expert => |p| {
                    a.free(p.bpw_x2);
                    a.free(p.codebook);
                    a.free(p.word_offsets);
                },
            }
        }

        pub fn deinit(self: *Self) void {
            var it = self.weights.iterator();
            while (it.next()) |kv| {
                self.gpa.free(kv.key_ptr.*);
                deinitRate(self.gpa, kv.value_ptr.rate);
            }
            self.weights.deinit(self.gpa);
            for (self.backings.items) |b| b.deinit();
            self.backings.deinit(self.gpa);
            self.lut_i8.deinit();
            self.* = undefined;
        }

        /// Loads all planned trellis tensors from `cp` without re-parsing safetensors headers.
        pub fn loadPlan(self: *Self, io: std.Io, device: M.Device, dir: []const u8, cp: *const utq.plan.CheckpointPlan) !void {
            const root_real = std.Io.Dir.cwd().realPathFileAlloc(io, dir, self.gpa) catch return error.MissingConfig;
            defer self.gpa.free(root_real);

            var by_shard: std.StringArrayHashMapUnmanaged(std.ArrayList(utq.plan.TrellisEntry)) = .empty;
            defer {
                for (by_shard.values()) |*lst| lst.deinit(self.gpa);
                by_shard.deinit(self.gpa);
            }

            var tit = cp.trellis.iterator();
            while (tit.next()) |kv| {
                const entry = kv.value_ptr.*;
                if (entry.kind == .embedding) continue;
                const gop = try by_shard.getOrPut(self.gpa, entry.shard_rel);
                if (!gop.found_existing) gop.value_ptr.* = .empty;
                try gop.value_ptr.append(self.gpa, entry);
            }

            for (by_shard.keys(), by_shard.values()) |rel, entries| {
                const full = try utq.paths.resolveContainedRegularFile(self.gpa, io, root_real, dir, rel);
                defer self.gpa.free(full);
                try self.mountShardEntries(io, device, full, entries.items);
            }
        }

        /// Atomically mounts planned trellis entries for one shard with guaranteed 4-byte alignment.
        pub fn mountShardEntries(
            self: *Self,
            io: std.Io,
            device: M.Device,
            path: [:0]const u8,
            entries: []const utq.plan.TrellisEntry,
        ) !void {
            if (entries.len == 0) return;

            // Validate keys and detect duplicates BEFORE allocating any GPU backing.
            var seen_local: std.StringHashMapUnmanaged(void) = .empty;
            defer seen_local.deinit(self.gpa);
            var needs_realign = false;
            const data_start: usize = std.math.cast(usize, entries[0].data_start) orelse return error.Overflow;

            for (entries) |e| {
                const ckey = utq.plan.canonicalPrefix(e.prefix);
                if (self.weights.contains(ckey)) return error.DuplicateUtqTensor;
                const gop = try seen_local.getOrPut(self.gpa, ckey);
                if (gop.found_existing) return error.DuplicateUtqTensor;
                if (e.data_start != entries[0].data_start) return error.ManifestShardMismatch;
                const rel_w = std.math.sub(u64, e.words_off, e.data_start) catch return error.InvalidDataOffsets;
                const rel_s = std.math.sub(u64, e.scales_off, e.data_start) catch return error.InvalidDataOffsets;
                const rel_g = std.math.sub(u64, e.signs_off, e.data_start) catch return error.InvalidDataOffsets;
                if ((rel_w & 3) != 0 or (rel_s & 3) != 0 or (rel_g & 3) != 0) {
                    needs_realign = true;
                }
            }

            const file = try std.Io.Dir.cwd().openFile(io, path, .{});
            defer file.close(io);
            const file_len: usize = std.math.cast(usize, try file.length(io)) orelse return error.Overflow;
            if (data_start > file_len) return error.InvalidDataOffsets;

            var backing: Backing = undefined;
            var buf: M.Buffer = undefined;
            var is_zc = false;
            var is_realigned = false;

            var staged = try self.gpa.alloc(Staged, entries.len);
            var staged_len: usize = 0;
            defer {
                for (staged[0..staged_len]) |st| {
                    self.gpa.free(st.key);
                    deinitRate(self.gpa, st.weight.rate);
                }
                self.gpa.free(staged);
            }

            if (needs_realign) {
                // Pack each tensor component at a 16-byte-aligned offset for Metal buffer alignment.
                var cursor: usize = 0;
                for (entries) |e| {
                    cursor = try alignUp16(try std.math.add(usize, cursor, std.math.cast(usize, e.words_bytes) orelse return error.Overflow));
                    cursor = try alignUp16(try std.math.add(usize, cursor, std.math.cast(usize, e.scales_bytes) orelse return error.Overflow));
                    cursor = try alignUp16(try std.math.add(usize, cursor, std.math.cast(usize, e.signs_bytes) orelse return error.Overflow));
                }
                const aligned_buf = try device.buffer(@max(cursor, 16), M.ResourceOptions.shared);
                errdefer aligned_buf.deinit();
                const dst = aligned_buf.contents();
                var cur: usize = 0;
                for (entries) |e| {
                    const wlen: usize = @intCast(e.words_bytes);
                    const slen: usize = @intCast(e.scales_bytes);
                    const glen: usize = @intCast(e.signs_bytes);
                    const woff = cur;
                    try readRangeInto(io, file, e.words_off, dst[woff..][0..wlen]);
                    cur = try alignUp16(cur + wlen);
                    const soff = cur;
                    try readRangeInto(io, file, e.scales_off, dst[soff..][0..slen]);
                    cur = try alignUp16(cur + slen);
                    const goff = cur;
                    try readRangeInto(io, file, e.signs_off, dst[goff..][0..glen]);
                    cur = try alignUp16(cur + glen);

                    const key = try self.gpa.dupe(u8, utq.plan.canonicalPrefix(e.prefix));
                    errdefer self.gpa.free(key);
                    const rate = try cloneRate(self.gpa, e.rate);
                    staged[staged_len] = .{
                        .key = key,
                        .weight = .{
                            .words = .{ .buf = aligned_buf, .off = woff },
                            .scales = .{ .buf = aligned_buf, .off = soff },
                            .signs = .{ .buf = aligned_buf, .off = goff },
                            .rate = rate,
                            .experts = e.experts,
                            .n_rt = e.n_rt,
                            .n_cb = e.n_cb,
                            .eff_n = e.orig_n,
                            .eff_k = e.orig_k,
                            .signs_per_expert = e.signs_per_expert,
                            .is_zero_copy = false,
                        },
                    };
                    staged_len += 1;
                }
                backing = .{ .buffered = aligned_buf };
                buf = aligned_buf;
                is_realigned = true;
            } else {
                const page = std.heap.pageSize();
                var base_off: usize = 0;
                var buf_len: usize = 0;
                if (canZeroCopyMmap(data_start, page)) {
                    if (M.MappedFile.open(path)) |map| {
                        if (device.bufferNoCopy(map.bytes.ptr, map.bytes.len, M.ResourceOptions.shared)) |nb| {
                            backing = .{ .zero_copy = .{ .map = map, .buf = nb } };
                            buf = nb;
                            base_off = data_start;
                            buf_len = map.bytes.len;
                            is_zc = true;
                        } else |_| {
                            map.deinit();
                        }
                    } else |_| {}
                }
                if (!is_zc) {
                    const payload_len = file_len - data_start;
                    const copy_buf = try device.buffer(@max(payload_len, 16), M.ResourceOptions.shared);
                    errdefer copy_buf.deinit();
                    if (payload_len > 0) try readRangeInto(io, file, @intCast(data_start), copy_buf.contents()[0..payload_len]);
                    backing = .{ .buffered = copy_buf };
                    buf = copy_buf;
                    base_off = 0;
                    buf_len = payload_len;
                }
                var owns_backing = true;
                errdefer if (owns_backing) backing.deinit();

                for (entries) |e| {
                    const rel_w = std.math.sub(u64, e.words_off, e.data_start) catch return error.InvalidDataOffsets;
                    const rel_s = std.math.sub(u64, e.scales_off, e.data_start) catch return error.InvalidDataOffsets;
                    const rel_g = std.math.sub(u64, e.signs_off, e.data_start) catch return error.InvalidDataOffsets;
                    const woff = try std.math.add(usize, base_off, std.math.cast(usize, rel_w) orelse return error.Overflow);
                    const soff = try std.math.add(usize, base_off, std.math.cast(usize, rel_s) orelse return error.Overflow);
                    const goff = try std.math.add(usize, base_off, std.math.cast(usize, rel_g) orelse return error.Overflow);
                    const wlen = std.math.cast(usize, e.words_bytes) orelse return error.Overflow;
                    const slen = std.math.cast(usize, e.scales_bytes) orelse return error.Overflow;
                    const glen = std.math.cast(usize, e.signs_bytes) orelse return error.Overflow;
                    if ((try std.math.add(usize, woff, wlen)) > buf_len) return error.InvalidDataOffsets;
                    if ((try std.math.add(usize, soff, slen)) > buf_len) return error.InvalidDataOffsets;
                    if ((try std.math.add(usize, goff, glen)) > buf_len) return error.InvalidDataOffsets;
                    if ((woff & 3) != 0 or (soff & 3) != 0 or (goff & 3) != 0) return error.UnalignedMetalTensorOffset;
                    const key = try self.gpa.dupe(u8, utq.plan.canonicalPrefix(e.prefix));
                    errdefer self.gpa.free(key);
                    const rate = try cloneRate(self.gpa, e.rate);
                    staged[staged_len] = .{
                        .key = key,
                        .weight = .{
                            .words = .{ .buf = buf, .off = woff },
                            .scales = .{ .buf = buf, .off = soff },
                            .signs = .{ .buf = buf, .off = goff },
                            .rate = rate,
                            .experts = e.experts,
                            .n_rt = e.n_rt,
                            .n_cb = e.n_cb,
                            .eff_n = e.orig_n,
                            .eff_k = e.orig_k,
                            .signs_per_expert = e.signs_per_expert,
                            .is_zero_copy = is_zc,
                        },
                    };
                    staged_len += 1;
                }
                owns_backing = false;
            }

            var owns_final = true;
            errdefer if (owns_final) backing.deinit();

            // Reserve all capacities up front so the final commit cannot fail or leave dangling entries.
            try self.backings.ensureUnusedCapacity(self.gpa, 1);
            try self.weights.ensureUnusedCapacity(self.gpa, @intCast(entries.len));

            self.backings.appendAssumeCapacity(backing);
            owns_final = false;
            for (staged[0..staged_len]) |st| {
                self.weights.putAssumeCapacityNoClobber(st.key, st.weight);
            }
            staged_len = 0;

            if (is_zc) {
                self.zero_copy_shards += 1;
            } else if (is_realigned) {
                self.aligned_copy_shards += 1;
            } else {
                self.buffered_shards += 1;
            }
        }

        pub fn get(self: *const Self, name: []const u8) ?Weight {
            return self.weights.get(utq.plan.canonicalPrefix(name));
        }

        pub fn lutRef(self: *const Self) Ref {
            return .{ .buf = self.lut_i8, .off = 0 };
        }
    };
}

const MockM = struct {
    pub const ResourceOptions = struct {
        pub const shared: u32 = 0;
    };
    pub const Buffer = struct {
        data: []u8,
        gpa: std.mem.Allocator,
        live: *usize,
        live_bytes: *usize,
        pub fn contents(self: Buffer) [*]u8 {
            return self.data.ptr;
        }
        pub fn deinit(self: Buffer) void {
            self.live.* -= 1;
            self.live_bytes.* -= self.data.len;
            self.gpa.free(self.data);
        }
    };
    pub const MappedFile = struct {
        bytes: []u8 = &.{},
        pub fn open(_: [:0]const u8) !MappedFile {
            return error.Unsupported;
        }
        pub fn deinit(_: MappedFile) void {}
    };
    pub const Device = struct {
        gpa: std.mem.Allocator,
        live_buffers: usize = 0,
        live_bytes: usize = 0,
        pub fn buffer(self: *Device, len: usize, _: u32) !Buffer {
            const mem = try self.gpa.alloc(u8, len);
            self.live_buffers += 1;
            self.live_bytes += len;
            return .{ .data = mem, .gpa = self.gpa, .live = &self.live_buffers, .live_bytes = &self.live_bytes };
        }
        pub fn bufferNoCopy(_: *Device, _: [*]u8, _: usize, _: u32) !Buffer {
            return error.Unsupported;
        }
    };
};

test "utq metal store host: alignment guard, realigned copy, expert addressing, and atomic rollback on error/OOM" {
    try std.testing.expect(canZeroCopyMmap(16384, 16384));
    try std.testing.expect(canZeroCopyMmap(32768, 4096));
    try std.testing.expect(!canZeroCopyMmap(16400, 16384));
    try std.testing.expect(!canZeroCopyMmap(4096, 16384));
    try std.testing.expect(!canZeroCopyMmap(16384, 0));

    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    // Write a 2048-byte dummy shard with consistent 2-expert geometry at misaligned bytes 2, 386, 642.
    var payload: [2048]u8 = undefined;
    for (&payload, 0..) |*b, i| b.* = @truncate(i * 37 + 11);
    try tmp.dir.writeFile(io, .{ .sub_path = "misaligned.safetensors", .data = &payload });
    const spath = try tmp.dir.realPathFileAlloc(io, "misaligned.safetensors", std.testing.allocator);
    defer std.testing.allocator.free(spath);
    const spath_z = try std.testing.allocator.allocSentinel(u8, spath.len, 0);
    defer std.testing.allocator.free(spath_z);
    @memcpy(spath_z, spath);

    const base_entry: utq.plan.TrellisEntry = .{
        .prefix = "model.proj",
        .shard_rel = "misaligned.safetensors",
        .data_start = 0,
        .aligned_16kb = false,
        .kind = .moe,
        .rate = .{ .uniform = .{ .bpw_x2 = 6, .codebook = .gauss128_i8 } },
        .is_moe = true,
        .experts = 2,
        .n_rt = 1,
        .n_cb = 16,
        .orig_n = 32,
        .orig_k = 128,
        .words_off = 2,
        .words_bytes = 384,
        .scales_off = 386,
        .scales_bytes = 256,
        .signs_off = 642,
        .signs_bytes = 32,
        .signs_name = "model.proj.signs",
        .signs_alias = null,
        .signs_per_expert = true,
        .tied_weights = null,
    };

    // 1. Misaligned offsets (2, 386, 642) are copy-aligned to 16-byte boundaries with exact payload bytes.
    {
        var dev = MockM.Device{ .gpa = std.testing.allocator };
        const Store = StoreFor(struct {
            pub const ResourceOptions = MockM.ResourceOptions;
            pub const Buffer = MockM.Buffer;
            pub const MappedFile = MockM.MappedFile;
            pub const Device = *MockM.Device;
        });
        var st = try Store.init(std.testing.allocator, &dev);
        defer st.deinit();

        try st.mountShardEntries(io, &dev, spath_z, &.{base_entry});
        try std.testing.expectEqual(@as(usize, 1), st.aligned_copy_shards);
        const w = st.get("proj").?;
        try std.testing.expectEqual(@as(usize, 0), w.words.off & 3);
        try std.testing.expectEqual(@as(usize, 0), w.scales.off & 3);
        try std.testing.expectEqual(@as(usize, 0), w.signs.off & 3);
        try std.testing.expect(std.mem.eql(u8, w.words.buf.contents()[w.words.off..][0..384], payload[2..386]));
        const es1 = try w.expertSigns(1);
        try std.testing.expectEqual(w.signs.off + 16, es1.off);

        // 2. Duplicate canonical key (`model.X` vs `X`) fails atomically with zero leaked buffers or entries.
        var dup1 = base_entry;
        dup1.prefix = "model.dup";
        var dup2 = base_entry;
        dup2.prefix = "dup";
        const before_bufs = dev.live_buffers;
        try std.testing.expectError(error.DuplicateUtqTensor, st.mountShardEntries(io, &dev, spath_z, &.{ dup1, dup2 }));
        try std.testing.expectEqual(before_bufs, dev.live_buffers);
        try std.testing.expectEqual(@as(usize, 1), st.weights.count());

        // 2b. Per-expert routed tensors mount cleanly and expose per-expert rates and word offsets.
        var pe = base_entry;
        pe.prefix = "model.mixed_moe";
        pe.rate = .{ .per_expert = .{
            .bpw_x2 = &.{ 6, 8 },
            .codebook = &.{ .gauss128_i8, .gauss512_i8 },
            .word_offsets = &.{ 0, 16 * 24 },
            .pair_mask = 0x28,
        } };
        try st.mountShardEntries(io, &dev, spath_z, &.{pe});
        const mw = st.get("mixed_moe").?;
        try std.testing.expectEqual(@as(u8, 6), (try mw.expertPair(0)).bpw_x2);
        try std.testing.expectEqual(@as(u8, 8), (try mw.expertPair(1)).bpw_x2);
        try std.testing.expectEqual(mw.words.off + 16 * 24 * 4, (try mw.expertWords(1)).off);

        // 2c. CheckpointPlan consumer boundary + planBytes parity across realigned and buffered-fallback shards.
        const dir_path = try tmp.dir.realPathFileAlloc(io, ".", std.testing.allocator);
        defer std.testing.allocator.free(dir_path);
        const before_emb = dev.live_buffers;
        var emb = base_entry;
        emb.prefix = "model.embed_tokens";
        emb.kind = .embedding;
        emb.is_moe = false;
        emb.experts = 1;
        var cp_emb: utq.plan.CheckpointPlan = undefined;
        cp_emb.trellis = .empty;
        defer cp_emb.trellis.deinit(std.testing.allocator);
        try cp_emb.trellis.put(std.testing.allocator, emb.prefix, emb);
        try st.loadPlan(io, &dev, dir_path, &cp_emb);
        try std.testing.expect(st.get("embed_tokens") == null);
        try std.testing.expectEqual(before_emb, dev.live_buffers);

        // Write an aligned shard with extra trailing bytes (e.g. on-disk tables/passthrough) to test buffered fallback.
        try tmp.dir.writeFile(io, .{ .sub_path = "aligned.safetensors", .data = &payload });
        var aligned = base_entry;
        aligned.prefix = "model.aligned_proj";
        aligned.shard_rel = "aligned.safetensors";
        aligned.data_start = 64;
        aligned.words_off = 64;
        aligned.scales_off = 64 + 384;
        aligned.signs_off = 64 + 384 + 256;
        var cp_sz: utq.plan.CheckpointPlan = undefined;
        cp_sz.shards = &.{ "misaligned.safetensors", "aligned.safetensors" };
        cp_sz.trellis = .empty;
        defer cp_sz.trellis.deinit(std.testing.allocator);
        try cp_sz.trellis.put(std.testing.allocator, base_entry.prefix, base_entry);
        try cp_sz.trellis.put(std.testing.allocator, aligned.prefix, aligned);
        try cp_sz.trellis.put(std.testing.allocator, emb.prefix, emb);
        var dev_sz = MockM.Device{ .gpa = std.testing.allocator };
        var st_sz = try Store.init(std.testing.allocator, &dev_sz);
        defer st_sz.deinit();
        try st_sz.loadPlan(io, &dev_sz, dir_path, &cp_sz);
        try std.testing.expectEqual(dev_sz.live_bytes, try planBytes(std.testing.allocator, io, dir_path, &cp_sz));
    }

    // 3. OOM sweep across mountShardEntries must never leave dangling entries or leaked buffers.
    var fail_index: usize = 0;
    while (fail_index < 12) : (fail_index += 1) {
        var fa = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = fail_index });
        var dev = MockM.Device{ .gpa = fa.allocator() };
        const Store = StoreFor(struct {
            pub const ResourceOptions = MockM.ResourceOptions;
            pub const Buffer = MockM.Buffer;
            pub const MappedFile = MockM.MappedFile;
            pub const Device = *MockM.Device;
        });
        var st = Store.init(fa.allocator(), &dev) catch continue;
        defer st.deinit();
        const res = st.mountShardEntries(io, &dev, spath_z, &.{base_entry});
        if (res) |_| {
            try std.testing.expectEqual(@as(usize, 1), st.weights.count());
            break;
        } else |err| {
            try std.testing.expectEqual(error.OutOfMemory, err);
            try std.testing.expectEqual(@as(usize, 0), st.weights.count());
            try std.testing.expectEqual(@as(usize, 1), dev.live_buffers);
        }
    }
}
