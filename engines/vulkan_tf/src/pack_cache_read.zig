//! Operations moved from pack_cache.zig; bodies are unchanged.
const owner = @import("pack_cache.zig");
const std = @import("std");
const os = @import("os.zig");
const gpu = @import("gpu.zig");
const cfg_mod = @import("config.zig");
const kpack = @import("kernels_pack.zig");
const is_windows = owner.is_windows;
const page_size = owner.page_size;
const cache_magic = owner.cache_magic;
const cache_version = owner.cache_version;
const FileHeader = owner.FileHeader;
const TensorEntry = owner.TensorEntry;
const align4K = owner.align4K;
const ReadStreamFile = owner.ReadStreamFile;
const isDisabled = owner.isDisabled;
const computeFingerprint = owner.computeFingerprint;
const computeGgufFingerprint = owner.computeGgufFingerprint;
const cacheFilePath = owner.cacheFilePath;
const validateMapped = owner.validateMapped;
const PackCache = owner.PackCache;
const cachePlacementError = owner.cachePlacementError;

pub const intel_vendor_id: u32 = 0x8086;

// Route pack cache loads to streaming when zero-copy host-pointer import is unavailable or unsafe.
pub fn shouldUseStreamingCache(is_win: bool, force_zero_copy: bool, caps: gpu.DeviceCaps) bool {
    if (force_zero_copy) return false;
    return is_win or !caps.is_uma or !caps.has_ext_host_mem or caps.vendor_id == intel_vendor_id;
}

pub const Methods = struct {
    pub fn tryLoad(a: std.mem.Allocator, ctx: *gpu.Context, model_dir: []const u8, c: cfg_mod.ModelConfig, force_zero_copy: bool) !?PackCache {
        if (isDisabled()) return null;
        const fp = computeFingerprint(a, model_dir, c);
        const path = cacheFilePath(a, fp) catch return null;
        defer a.free(path);
        return tryLoadPathChecked(a, ctx, path, fp, force_zero_copy);
    }

    pub fn tryLoadGguf(a: std.mem.Allocator, ctx: *gpu.Context, gguf_path: []const u8, file_size: u64, c: cfg_mod.ModelConfig, force_zero_copy: bool) !?PackCache {
        if (isDisabled()) return null;
        const fp = computeGgufFingerprint(gguf_path, file_size, c);
        const path = cacheFilePath(a, fp) catch return null;
        defer a.free(path);
        return tryLoadPathChecked(a, ctx, path, fp, force_zero_copy);
    }

    pub fn tryLoadPath(a: std.mem.Allocator, ctx: *gpu.Context, path: []const u8, expected_fingerprint: ?u64, force_zero_copy: bool) ?PackCache {
        return tryLoadPathChecked(a, ctx, path, expected_fingerprint, force_zero_copy) catch null;
    }

    pub fn tryLoadPathChecked(a: std.mem.Allocator, ctx: *gpu.Context, path: []const u8, expected_fingerprint: ?u64, force_zero_copy: bool) !?PackCache {
        if (shouldUseStreamingCache(is_windows, force_zero_copy, ctx.caps)) {
            return tryLoadPathStreaming(a, ctx, path, expected_fingerprint);
        }
        const mapped = os.mapFile(a, path) catch return null;
        const parsed = validateMapped(mapped, expected_fingerprint) catch {
            os.unmapFile(mapped);
            return null;
        };
        const hdr = parsed.hdr;
        const entries = parsed.entries;

        var cache = PackCache{
            .a = a,
            .ctx = ctx,
            .fingerprint = hdr.fingerprint,
            .mmap_bytes = mapped,
        };
        errdefer cache.deinit();

        if (entries.len == 0 or hdr.data_bytes == 0) {
            os.unmapFile(mapped);
            cache.mmap_bytes = null;
            return cache;
        }

        const data_off: usize = @intCast(hdr.data_offset);
        const data_bytes: usize = @intCast(hdr.data_bytes);
        try ctx.requireDeviceMemory(.cache, ctx.requested_context, data_bytes);
        const max_alloc: usize = if (ctx.caps.max_alloc_bytes > 0)
            @intCast(@min(ctx.caps.max_alloc_bytes, @as(u64, 1024 * 1024 * 1024)))
        else
            1024 * 1024 * 1024;
        const max_slab = @max(page_size, max_alloc & ~(page_size - 1));

        // Group entries into 4 KiB-aligned GPU slabs, preferring zero-copy host import on UMA.
        var used_zero_copy = false;
        var idx: usize = 0;
        while (idx < entries.len) {
            const slab_start: usize = @intCast(entries[idx].data_off);
            var slab_end: usize = align4K(slab_start + @as(usize, @intCast(entries[idx].byte_len)));
            var next_idx = idx + 1;
            while (next_idx < entries.len) : (next_idx += 1) {
                const e_end = align4K(@as(usize, @intCast(entries[next_idx].data_off)) + @as(usize, @intCast(entries[next_idx].byte_len)));
                if (e_end - slab_start > max_slab) break;
                slab_end = @max(slab_end, e_end);
            }
            const slab_len = @min(slab_end, data_bytes) - slab_start;
            const host_ptr = mapped.ptr + data_off + slab_start;

            var buf_opt: ?gpu.Buffer = null;
            if (ctx.caps.is_uma and ctx.caps.has_ext_host_mem) {
                buf_opt = if (force_zero_copy)
                    ctx.tryAllocBufferNoCopy(host_ptr, slab_len)
                else
                    ctx.tryAllocBufferNoCopyDeviceLocal(host_ptr, slab_len);
                if (buf_opt != null) {
                    used_zero_copy = true;
                    cache.zero_copy_bytes += slab_len;
                }
            }
            const buf = buf_opt orelse blk: {
                const db = ctx.allocDeviceBuffer(slab_len) catch |err| {
                    return cachePlacementError(ctx, err, slab_len);
                };
                ctx.upload(db, 0, host_ptr[0..slab_len]) catch |err| {
                    ctx.freeBuffer(db);
                    return cachePlacementError(ctx, err, slab_len);
                };
                break :blk db;
            };
            cache.buffers.append(a, buf) catch |err| {
                ctx.freeBuffer(buf);
                return err;
            };
            cache.total_bytes += buf.len;

            for (entries[idx..next_idx]) |*e| {
                const rel_off: usize = @as(usize, @intCast(e.data_off)) - slab_start;
                const key = try a.dupe(u8, e.nameSlice());
                cache.entries.put(a, key, .{
                    .ref = buf.view(rel_off),
                    .n = e.n,
                    .k = e.k,
                    .byte_len = @intCast(e.byte_len),
                    .format = e.format,
                }) catch |err| {
                    a.free(key);
                    return err;
                };
            }
            idx = next_idx;
        }

        if (!used_zero_copy) {
            os.unmapFile(mapped);
            cache.mmap_bytes = null;
        }
        return cache;
    }

    pub fn tryLoadPathStreaming(a: std.mem.Allocator, ctx: *gpu.Context, path: []const u8, expected_fingerprint: ?u64) !?PackCache {
        var rf = ReadStreamFile.open(a, path) orelse return null;
        defer rf.close();

        if (rf.total_size < @sizeOf(FileHeader)) return null;
        var hdr_raw: [@sizeOf(FileHeader)]u8 = undefined;
        if (!rf.readExact(&hdr_raw)) return null;
        const hdr = std.mem.bytesToValue(FileHeader, &hdr_raw);
        if (!std.mem.eql(u8, &hdr.magic, &cache_magic)) return null;
        if (hdr.version != cache_version) return null;
        if (hdr.tile_elems != kpack.QK4_TILE_ELEMS or hdr.tile_bytes != kpack.QK4_TILE_BYTES) return null;
        if (expected_fingerprint) |fp| {
            if (hdr.fingerprint != fp) return null;
        }
        if (hdr.data_offset % page_size != 0 or hdr.data_bytes % page_size != 0) return null;
        if (hdr.total_file_bytes > rf.total_size) return null;
        if (hdr.data_offset > rf.total_size or hdr.data_bytes > rf.total_size - hdr.data_offset) return null;

        const entries_bytes: usize = @as(usize, hdr.num_entries) * @sizeOf(TensorEntry);
        if (@sizeOf(FileHeader) + entries_bytes > hdr.data_offset) return null;

        const entries_raw = try a.alloc(u8, entries_bytes);
        defer a.free(entries_raw);
        if (entries_bytes > 0 and !rf.readExact(entries_raw)) return null;

        const entries = std.mem.bytesAsSlice(TensorEntry, entries_raw);
        for (entries) |*e| {
            if (e.data_off % page_size != 0) return null;
            if (e.data_off > hdr.data_bytes or e.byte_len > hdr.data_bytes - e.data_off) return null;
            if (e.nameSlice().len == 0) return null;
        }

        var cache = PackCache{
            .a = a,
            .ctx = ctx,
            .fingerprint = hdr.fingerprint,
        };
        errdefer cache.deinit();

        if (entries.len == 0 or hdr.data_bytes == 0) return cache;

        const data_off: u64 = hdr.data_offset;
        const data_bytes: usize = @intCast(hdr.data_bytes);
        try ctx.requireDeviceMemory(.cache, ctx.requested_context, data_bytes);
        const max_alloc: usize = if (ctx.caps.max_alloc_bytes > 0)
            @intCast(@min(ctx.caps.max_alloc_bytes, @as(u64, 1024 * 1024 * 1024)))
        else
            1024 * 1024 * 1024;
        const max_slab = @max(page_size, max_alloc & ~(page_size - 1));

        // Stream 32 MiB sequential ReadFile chunks into HOST_CACHED staging then GPU-copy into DEVICE_LOCAL VRAM.
        const stage_bytes: usize = @min(data_bytes, 32 * 1024 * 1024);
        var staging: ?gpu.Buffer = null;
        defer if (staging) |sb| ctx.freeBuffer(sb);

        var idx: usize = 0;
        while (idx < entries.len) {
            const slab_start: usize = @intCast(entries[idx].data_off);
            var slab_end: usize = align4K(slab_start + @as(usize, @intCast(entries[idx].byte_len)));
            var next_idx = idx + 1;
            while (next_idx < entries.len) : (next_idx += 1) {
                const e_end = align4K(@as(usize, @intCast(entries[next_idx].data_off)) + @as(usize, @intCast(entries[next_idx].byte_len)));
                if (e_end - slab_start > max_slab) break;
                slab_end = @max(slab_end, e_end);
            }
            const slab_len = @min(slab_end, data_bytes) - slab_start;

            const db = ctx.allocDeviceBuffer(slab_len) catch |err| {
                return cachePlacementError(ctx, err, slab_len);
            };
            if (!rf.seek(data_off + @as(u64, slab_start))) {
                ctx.freeBuffer(db);
                cache.deinit();
                return null;
            }
            if (db.ptr != null and db.host_cached) {
                if (!rf.readExact(db.ptr.?[0..slab_len])) {
                    ctx.freeBuffer(db);
                    cache.deinit();
                    return null;
                }
            } else {
                const sb = staging orelse blk: {
                    const allocated = ctx.allocHostBuffer(stage_bytes) catch |err| {
                        ctx.freeBuffer(db);
                        return cachePlacementError(ctx, err, stage_bytes);
                    };
                    if (allocated.ptr == null) {
                        ctx.freeBuffer(allocated);
                        ctx.freeBuffer(db);
                        return cachePlacementError(ctx, error.MapFailed, stage_bytes);
                    }
                    staging = allocated;
                    break :blk allocated;
                };
                const half = (sb.len / 2) & ~@as(usize, 4095);
                if (slab_len > sb.len and half >= 4096) {
                    var slot_tick = [2]u64{ 0, 0 };
                    var slot: usize = 0;
                    var off: usize = 0;
                    while (off < slab_len) {
                        if (slot_tick[slot] != 0) {
                            ctx.waitTick(slot_tick[slot]) catch |err| {
                                ctx.freeBuffer(db);
                                return cachePlacementError(ctx, err, slab_len);
                            };
                        }
                        const chunk = @min(slab_len - off, half);
                        const stg_off = slot * half;
                        if (!rf.readExact(sb.ptr.?[stg_off..][0..chunk])) {
                            ctx.waitIdle() catch |err| {
                                ctx.freeBuffer(db);
                                return err;
                            };
                            ctx.freeBuffer(db);
                            cache.deinit();
                            return null;
                        }
                        slot_tick[slot] = ctx.copyFromHostStagingAsync(db, off, sb, stg_off, chunk) catch |err| {
                            ctx.freeBuffer(db);
                            return cachePlacementError(ctx, err, slab_len);
                        };
                        slot ^= 1;
                        off += chunk;
                    }
                    ctx.waitIdle() catch |err| {
                        ctx.freeBuffer(db);
                        return cachePlacementError(ctx, err, slab_len);
                    };
                } else {
                    var off: usize = 0;
                    while (off < slab_len) {
                        const chunk = @min(slab_len - off, sb.len);
                        if (!rf.readExact(sb.ptr.?[0..chunk])) {
                            ctx.freeBuffer(db);
                            cache.deinit();
                            return null;
                        }
                        ctx.copyFromHostStaging(db, off, sb, chunk) catch |err| {
                            ctx.freeBuffer(db);
                            return cachePlacementError(ctx, err, slab_len);
                        };
                        off += chunk;
                    }
                }
            }

            cache.buffers.append(a, db) catch |err| {
                ctx.freeBuffer(db);
                return err;
            };
            cache.total_bytes += db.len;

            for (entries[idx..next_idx]) |*e| {
                const rel_off: usize = @as(usize, @intCast(e.data_off)) - slab_start;
                const key = try a.dupe(u8, e.nameSlice());
                cache.entries.put(a, key, .{
                    .ref = db.view(rel_off),
                    .n = e.n,
                    .k = e.k,
                    .byte_len = @intCast(e.byte_len),
                    .format = e.format,
                }) catch |err| {
                    a.free(key);
                    return err;
                };
            }
            idx = next_idx;
        }
        return cache;
    }
};
