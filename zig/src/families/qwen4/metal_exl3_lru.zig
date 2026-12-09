//! Streaming mmap-backed GPU LRU cache and layout helpers for Qwen4 Metal EXL3 routed experts.
const std = @import("std");
const builtin = @import("builtin");
const cfg = @import("config.zig");
const moe_quant = @import("moe_quant.zig");
const st = @import("core").safetensors;
const Reader = @import("reader.zig").Reader;

const dispatch_queue_t = ?*anyopaque;
extern "c" fn dispatch_get_global_queue(identifier: isize, flags: usize) dispatch_queue_t;
extern "c" fn dispatch_apply_f(
    iterations: usize,
    queue: dispatch_queue_t,
    context: ?*anyopaque,
    work: *const fn (?*anyopaque, usize) callconv(.c) void,
) void;

pub fn align16(v: usize) usize {
    return std.mem.alignForward(usize, v, 16);
}

pub const ExpertDesc = extern struct { trellis: u64, su: u64, sv: u64, bias: u64 = 0, tile_k_stride: u64, tile_n_stride: u64, halves: u32, codebook: u32, su_signs: u32, sv_signs: u32, has_bias: u32 = 0, reserved: u32 = 0 };
pub const LruStats = struct { slots_used: u64 = 0, slots_total: u64 = 0, cache_bytes: u64 = 0, hits: u64 = 0, misses: u64 = 0, io_ns: u64 = 0, resident_all: bool = true };
pub const ProjInfo = struct { trellis: st.Entry, su: st.Entry, sv: st.Entry, su_name: []const u8, sv_name: []const u8, halves: u32, codebook: u32, su_signs: u32, sv_signs: u32, tile_k_stride: u64, tile_n_stride: u64 };
pub const LayoutStats = struct { weight_bytes: usize, max_expert_bytes: usize, max_proj_bytes: usize };

pub fn defaultCb(c: *const cfg.Config) u32 {
    return switch (c.quant.exl3_codebook) {
        .inst3 => 0,
        .mcg => 1,
        .mul1 => 2,
    };
}

pub fn inspectProj(header: st.Header, stem: []const u8, k: usize, n: usize, default_cb: u32, p: *cfg.Problem) !ProjInfo {
    var b: [256]u8 = undefined;
    const t_name = try std.fmt.bufPrint(&b, "{s}.trellis", .{stem});
    const te = header.get(t_name) orelse return p.reject(t_name);
    if (te.dtype != .i16 or te.rank != 3 or te.shape[0] != k / 16 or te.shape[1] != n / 16 or te.shape[2] == 0 or te.shape[2] % 8 != 0)
        return p.reject(t_name);
    const halves: u32 = @intCast(te.shape[2] / 8);
    if (halves < 2 or halves > 16) return p.reject(t_name);
    var sb_u: [256]u8 = undefined;
    const su_h = try std.fmt.bufPrint(&sb_u, "{s}.suh", .{stem});
    const su_s = try std.fmt.bufPrint(&b, "{s}.su", .{stem});
    const su_info = if (header.get(su_h)) |e| .{ e, su_h, false } else if (header.get(su_s)) |e| .{ e, su_s, true } else return p.reject(su_h);
    var sb_v: [256]u8 = undefined;
    const sv_h = try std.fmt.bufPrint(&sb_v, "{s}.svh", .{stem});
    const sv_s = try std.fmt.bufPrint(&b, "{s}.sv", .{stem});
    const sv_info = if (header.get(sv_h)) |e| .{ e, sv_h, false } else if (header.get(sv_s)) |e| .{ e, sv_s, true } else return p.reject(sv_h);
    const su_ok = if (su_info[2]) (su_info[0].rank == 1 and su_info[0].shape[0] == k / 16) else (su_info[0].dtype == .f16 and su_info[0].rank == 1 and su_info[0].shape[0] == k);
    const sv_ok = if (sv_info[2]) (sv_info[0].rank == 1 and sv_info[0].shape[0] == n / 16) else (sv_info[0].dtype == .f16 and sv_info[0].rank == 1 and sv_info[0].shape[0] == n);
    if (!su_ok) return p.reject(su_info[1]);
    if (!sv_ok) return p.reject(sv_info[1]);
    var cb_buf: [256]u8 = undefined;
    const cb: u32 = if (header.contains(try std.fmt.bufPrint(&cb_buf, "{s}.mul1", .{stem})))
        2
    else if (header.contains(try std.fmt.bufPrint(&cb_buf, "{s}.mcg", .{stem})))
        1
    else
        default_cb;
    const tile_n_stride: u64 = @as(u64, te.shape[2]) * 2;
    const tile_k_stride: u64 = @as(u64, te.shape[1]) * tile_n_stride;
    return .{ .trellis = te, .su = su_info[0], .sv = sv_info[0], .su_name = if (su_info[2]) "su" else "suh", .sv_name = if (sv_info[2]) "sv" else "svh", .halves = halves, .codebook = cb, .su_signs = @intFromBool(su_info[2]), .sv_signs = @intFromBool(sv_info[2]), .tile_k_stride = tile_k_stride, .tile_n_stride = tile_n_stride };
}

pub fn measureLayout(reader: *const Reader, c: *const cfg.Config, p: *cfg.Problem) !LayoutStats {
    try moe_quant.geometry(c);
    const pre = reader.namespace.prefix();
    var weight_bytes: usize = 0;
    var max_expert_bytes: usize = 0;
    var max_proj_bytes: usize = 0;
    for (0..c.layers) |l| {
        var slab: usize = 0;
        for (0..c.experts) |e| {
            var exp_b: usize = 0;
            var stem: [200]u8 = undefined;
            for ([_]struct { []const u8, usize, usize }{
                .{ "gate_proj", c.hidden, c.intermediate },
                .{ "up_proj", c.hidden, c.intermediate },
                .{ "down_proj", c.intermediate, c.hidden },
            }) |spec| {
                const s = try std.fmt.bufPrint(&stem, "{s}layers.{d}.mlp.experts.{d}.{s}", .{ pre, l, e, spec[0] });
                const info = try inspectProj(reader.header, s, spec[1], spec[2], defaultCb(c), p);
                const tlen = info.trellis.end - info.trellis.begin;
                if (tlen > max_proj_bytes) max_proj_bytes = tlen;
                exp_b += align16(tlen) + align16(info.su.end - info.su.begin) + align16(info.sv.end - info.sv.begin);
            }
            exp_b = align16(exp_b);
            if (exp_b > max_expert_bytes) max_expert_bytes = exp_b;
            slab += exp_b;
        }
        weight_bytes = try std.math.add(usize, weight_bytes, align16(slab));
    }
    return .{ .weight_bytes = weight_bytes, .max_expert_bytes = max_expert_bytes, .max_proj_bytes = max_proj_bytes };
}

pub fn bytesBudgeted(reader: *const Reader, c: *const cfg.Config, scratch_bytes: usize, cache_bytes: u64, p: *cfg.Problem) !usize {
    if (c.experts == 0) return 0;
    const m = try measureLayout(reader, c, p);
    const desc_per_layer = align16(try std.math.mul(usize, c.experts * 3, @sizeOf(ExpertDesc)));
    const all_desc = try std.math.mul(usize, c.layers, desc_per_layer);
    if (cache_bytes == 0 or cache_bytes >= m.weight_bytes) {
        return try std.math.add(usize, try std.math.add(usize, m.weight_bytes, all_desc), scratch_bytes);
    }
    const min_pool = try std.math.mul(usize, c.experts, m.max_expert_bytes);
    const pool_bytes: usize = @max(min_pool, @as(usize, @intCast(cache_bytes)));
    return try std.math.add(usize, try std.math.add(usize, pool_bytes, all_desc), scratch_bytes);
}

/// Auto-size streaming EXL3 cache to fill remaining budget slack when `expert_cache_bytes == maxInt(u64)`.
pub fn resolveCacheBytes(c: *const cfg.Config, kind: @import("native_admission.zig").Backend, base_bytes: u64, o: @import("native_admission.zig").Options, emb: @import("input_embedding.zig").Bytes, p: *cfg.Problem) !u64 {
    if (o.expert_cache_bytes != std.math.maxInt(u64)) return o.expert_cache_bytes;
    var probe_opts = o;
    probe_opts.budget = std.math.maxInt(u64);
    probe_opts.embedding = emb;
    const base_plan = try @import("native_admission.zig").Plan.make(c, kind, base_bytes, probe_opts, p);
    const non_expert = base_plan.device + (if (o.shared_pool) emb.pinned else 0);
    const avail = o.budget -| non_expert -| (160 * 1024 * 1024);
    return @max(@as(u64, 256 * 1024 * 1024), avail);
}

pub const ProjLoc = struct { trellis: st.Location, su: st.Location, sv: st.Location, halves: u32, codebook: u32, su_signs: u32, sv_signs: u32, tile_k_stride: u64, tile_n_stride: u64, k_tiles: usize, n_tiles: usize, tile_b: usize, pair_repack: bool };
pub const ExpertEntry = struct { gate: ProjLoc, up: ProjLoc, down: ProjLoc, slot: i32 = -1 };
pub const CacheSlot = struct { owner: i32 = -1, prev: i32 = -1, next: i32 = -1, pinned: bool = false, chunk_idx: u32 = 0, chunk_off: usize = 0 };

pub fn Cache(comptime M: type) type {
    return struct {
        const Self = @This();
        pub const page_bytes: usize = 16384;
        pub const max_io_workers: usize = 10;
        pub const ChunkMap = []align(std.heap.page_size_min) u8;
        const has_m4 = @hasDecl(M, "metal4") and M.metal4.enabled;
        const has_clock = @hasDecl(M, "clock");

        chunks: []M.Buffer,
        chunk_maps: []ChunkMap,
        slots: []CacheSlot,
        entries: []ExpertEntry,
        tmp_trellis: []u8,
        tmp_proj_stride: usize,
        slot_bytes: usize,
        chunk_bytes: usize,
        chunk_alloc_bytes: usize,
        total_bytes: u64,
        suspended: bool = false,
        head: i32 = -1,
        tail: i32 = -1,
        used_count: u64 = 0,
        hits: u64 = 0,
        misses: u64 = 0,
        io_ns: u64 = 0,

        fn allocChunk(device: M.Device, alloc_bytes: usize) !struct { map: ChunkMap, buf: M.Buffer } {
            if (comptime !st.File.Lazy.supported) return error.LazyMapsUnsupported;
            const map = try std.posix.mmap(null, alloc_bytes, .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE, .ANONYMOUS = true }, -1, 0);
            errdefer std.posix.munmap(map);
            const buf = try device.bufferNoCopy(map.ptr, map.len, M.ResourceOptions.shared);
            return .{ .map = map, .buf = buf };
        }

        pub fn init(a: std.mem.Allocator, reader: *Reader, g: anytype, layout: LayoutStats, cache_bytes: u64, layers_out: anytype, p: *cfg.Problem) !Self {
            const device = g.backend.device;
            const slot_bytes = layout.max_expert_bytes;
            if (slot_bytes == 0 or g.c.experts == 0 or g.c.layers == 0) return error.Qwen4RouterShape;
            const want_slots: usize = @max(g.c.experts, @as(usize, @intCast(@min(cache_bytes, std.math.maxInt(usize)))) / slot_bytes);
            const slots_per_chunk: usize = @min(want_slots, @max(@as(usize, 1), (32 * 1024 * 1024) / slot_bytes));
            const num_chunks: usize = (want_slots + slots_per_chunk - 1) / slots_per_chunk;
            const total_slots = num_chunks * slots_per_chunk;

            const chunks = try a.alloc(M.Buffer, num_chunks);
            errdefer a.free(chunks);
            const chunk_maps = try a.alloc(ChunkMap, num_chunks);
            errdefer a.free(chunk_maps);
            var chunks_made: usize = 0;
            errdefer {
                for (chunks[0..chunks_made]) |cb| g.backend.release(cb);
                if (comptime has_m4) M.metal4.purgeDropped();
                if (comptime st.File.Lazy.supported) for (chunk_maps[0..chunks_made]) |cm| std.posix.munmap(cm);
            }
            const chunk_bytes = slots_per_chunk * slot_bytes;
            const chunk_alloc_bytes = std.mem.alignForward(usize, chunk_bytes, page_bytes);
            for (0..num_chunks) |ci| {
                const ch = try allocChunk(device, chunk_alloc_bytes);
                chunk_maps[ci] = ch.map;
                chunks[ci] = ch.buf;
                chunks_made += 1;
            }
            const slots = try a.alloc(CacheSlot, total_slots);
            errdefer a.free(slots);
            for (0..total_slots) |si| {
                slots[si] = .{
                    .owner = -1,
                    .prev = if (si == 0) -1 else @intCast(si - 1),
                    .next = if (si + 1 == total_slots) -1 else @intCast(si + 1),
                    .pinned = false,
                    .chunk_idx = @intCast(si / slots_per_chunk),
                    .chunk_off = (si % slots_per_chunk) * slot_bytes,
                };
            }
            const entries = try a.alloc(ExpertEntry, g.c.layers * g.c.experts);
            errdefer a.free(entries);
            const tmp_proj_stride = align16(@max(layout.max_proj_bytes, 16));
            const tmp_trellis = try a.alloc(u8, tmp_proj_stride * max_io_workers);
            errdefer a.free(tmp_trellis);
            const zero_desc = try a.alloc(ExpertDesc, g.c.experts);
            defer a.free(zero_desc);
            @memset(zero_desc, std.mem.zeroes(ExpertDesc));
            const pre = reader.namespace.prefix();

            for (0..g.c.layers) |l| {
                var nax_cb: u8 = 0;
                var nax_ok = g.c.experts <= 512;
                for (0..g.c.experts) |e| {
                    var stem: [200]u8 = undefined;
                    var tbuf: [256]u8 = undefined;
                    const entry = &entries[l * g.c.experts + e];
                    entry.slot = -1;
                    const specs = [_]struct { []const u8, usize, usize, *ProjLoc }{
                        .{ "gate_proj", g.c.hidden, g.c.intermediate, &entry.gate },
                        .{ "up_proj", g.c.hidden, g.c.intermediate, &entry.up },
                        .{ "down_proj", g.c.intermediate, g.c.hidden, &entry.down },
                    };
                    for (specs) |spec| {
                        const s = try std.fmt.bufPrint(&stem, "{s}layers.{d}.mlp.experts.{d}.{s}", .{ pre, l, e, spec[0] });
                        const info = try inspectProj(reader.header, s, spec[1], spec[2], defaultCb(g.c), p);
                        const loc_t = try reader.locate(try std.fmt.bufPrint(&tbuf, "{s}.trellis", .{s}));
                        const loc_u = try reader.locate(try std.fmt.bufPrint(&tbuf, "{s}.{s}", .{ s, info.su_name }));
                        const loc_v = try reader.locate(try std.fmt.bufPrint(&tbuf, "{s}.{s}", .{ s, info.sv_name }));
                        const k_tiles: usize = spec[1] / 16;
                        const n_tiles: usize = spec[2] / 16;
                        const tile_b: usize = @intCast(info.tile_n_stride);
                        const pair_repack = (n_tiles & 1) == 0;
                        const cb_slot: u8 = if (pair_repack and info.halves == 8 and (info.codebook == 1 or info.codebook == 2))
                            @intCast(info.codebook)
                        else if (pair_repack and info.halves == 16 and info.codebook == 2)
                            3
                        else if (pair_repack and info.halves == 5 and info.codebook == 2)
                            4
                        else
                            0;
                        if (cb_slot == 0 or (nax_cb != 0 and nax_cb != cb_slot)) nax_ok = false else nax_cb = cb_slot;
                        spec[3].* = .{
                            .trellis = loc_t,
                            .su = loc_u,
                            .sv = loc_v,
                            .halves = info.halves,
                            .codebook = info.codebook,
                            .su_signs = info.su_signs,
                            .sv_signs = info.sv_signs,
                            .tile_k_stride = if (pair_repack) @as(u64, tile_b * 2) else info.tile_k_stride,
                            .tile_n_stride = if (pair_repack) @as(u64, k_tiles * tile_b * 2) else info.tile_n_stride,
                            .k_tiles = k_tiles,
                            .n_tiles = n_tiles,
                            .tile_b = tile_b,
                            .pair_repack = pair_repack,
                        };
                    }
                }
                const gb = try g.backend.upload(std.mem.sliceAsBytes(zero_desc));
                errdefer g.backend.release(gb);
                const ub = try g.backend.upload(std.mem.sliceAsBytes(zero_desc));
                errdefer g.backend.release(ub);
                const db = try g.backend.upload(std.mem.sliceAsBytes(zero_desc));
                layers_out.appendAssumeCapacity(.{ .slab = null, .gate = gb, .up = ub, .down = db, .nax_cb = if (nax_ok) nax_cb else 0 });
            }
            return .{
                .chunks = chunks,
                .chunk_maps = chunk_maps,
                .slots = slots,
                .entries = entries,
                .tmp_trellis = tmp_trellis,
                .tmp_proj_stride = tmp_proj_stride,
                .slot_bytes = slot_bytes,
                .chunk_bytes = chunk_bytes,
                .chunk_alloc_bytes = chunk_alloc_bytes,
                .total_bytes = @as(u64, num_chunks) * chunk_alloc_bytes,
                .head = 0,
                .tail = @intCast(total_slots - 1),
            };
        }

        fn moveToHead(c: *Self, id: i32) void {
            if (c.head == id) return;
            const s = &c.slots[@intCast(id)];
            if (s.prev >= 0) c.slots[@intCast(s.prev)].next = s.next;
            if (s.next >= 0) c.slots[@intCast(s.next)].prev = s.prev else c.tail = s.prev;
            s.prev = -1;
            s.next = c.head;
            if (c.head >= 0) c.slots[@intCast(c.head)].prev = id else c.tail = id;
            c.head = id;
        }

        fn findVictim(c: *const Self) ?i32 {
            var cur = c.tail;
            while (cur >= 0) {
                if (!c.slots[@intCast(cur)].pinned) return cur;
                cur = c.slots[@intCast(cur)].prev;
            }
            return null;
        }

        fn projBytes(proj: ProjLoc) usize {
            return align16(align16(align16(proj.trellis.len) + proj.su.len) + proj.sv.len);
        }

        inline fn copyPairTile(comptime N: usize, dst: []u8, src: []const u8, k_tiles: usize, n_pairs: usize, src_ks: usize) void {
            var dst_off: usize = 0;
            for (0..n_pairs) |np| {
                var src_off: usize = np * N;
                for (0..k_tiles) |_| {
                    @memcpy(dst[dst_off..][0..N], src[src_off..][0..N]);
                    dst_off += N;
                    src_off += src_ks;
                }
            }
        }

        fn loadProjInto(proj: ProjLoc, dst: []u8, off: *usize, base_gpu: u64, tmp_buf: []u8) !ExpertDesc {
            const toff = off.*;
            const tlen = proj.trellis.len;
            if (proj.pair_repack) {
                try proj.trellis.readInto(0, tmp_buf[0..tlen]);
                const pair_b = proj.tile_b * 2;
                const n_pairs = proj.n_tiles / 2;
                const src_ks = proj.n_tiles * proj.tile_b;
                const d_slice = dst[toff..][0..tlen];
                if (pair_b == 160) {
                    copyPairTile(160, d_slice, tmp_buf, proj.k_tiles, n_pairs, src_ks);
                } else if (pair_b == 256) {
                    copyPairTile(256, d_slice, tmp_buf, proj.k_tiles, n_pairs, src_ks);
                } else if (pair_b == 512) {
                    copyPairTile(512, d_slice, tmp_buf, proj.k_tiles, n_pairs, src_ks);
                } else {
                    var dst_off: usize = 0;
                    for (0..n_pairs) |np| {
                        var src_off: usize = np * pair_b;
                        for (0..proj.k_tiles) |_| {
                            @memcpy(d_slice[dst_off..][0..pair_b], tmp_buf[src_off..][0..pair_b]);
                            dst_off += pair_b;
                            src_off += src_ks;
                        }
                    }
                }
            } else {
                try proj.trellis.readInto(0, dst[toff..][0..tlen]);
            }
            off.* = align16(toff + tlen);
            const uoff = off.*;
            try proj.su.readInto(0, dst[uoff..][0..proj.su.len]);
            off.* = align16(uoff + proj.su.len);
            const voff = off.*;
            try proj.sv.readInto(0, dst[voff..][0..proj.sv.len]);
            off.* = align16(voff + proj.sv.len);
            return .{ .trellis = base_gpu + toff, .su = base_gpu + uoff, .sv = base_gpu + voff, .tile_k_stride = proj.tile_k_stride, .tile_n_stride = proj.tile_n_stride, .halves = proj.halves, .codebook = proj.codebook, .su_signs = proj.su_signs, .sv_signs = proj.sv_signs, .reserved = @intFromBool(proj.pair_repack) };
        }

        pub fn ensureActive(c: *Self, layer: usize, gate_buf: M.Buffer, up_buf: M.Buffer, down_buf: M.Buffer, picks_buf: M.Buffer, picks_off: usize, pairs: usize, num_experts: usize) !void {
            if (c.suspended) return error.Qwen4MemoryBudget;
            if (num_experts == 0 or layer >= c.entries.len / num_experts) return error.Qwen4RouterShape;
            const need_picks = try std.math.mul(usize, pairs, @sizeOf(i32));
            if ((picks_off & 3) != 0 or picks_off > picks_buf.length() or need_picks > picks_buf.length() - picks_off) return error.Qwen4RouterShape;
            const need_desc = try std.math.mul(usize, num_experts, @sizeOf(ExpertDesc));
            if (gate_buf.length() < need_desc or up_buf.length() < need_desc or down_buf.length() < need_desc) return error.Qwen4RouterShape;
            const picks_ptr: [*]const i32 = @ptrCast(@alignCast(picks_buf.contents() + picks_off));
            var seen: [512]bool = @splat(false);
            var active: [512]u16 = undefined;
            var active_n: usize = 0;
            for (0..pairs) |i| {
                const raw_e = picks_ptr[i];
                if (raw_e < 0) continue;
                const e: usize = @intCast(raw_e);
                if (e >= num_experts or e >= seen.len) continue;
                if (!seen[e]) {
                    seen[e] = true;
                    active[active_n] = @intCast(e);
                    active_n += 1;
                }
            }
            const layer_base = layer * num_experts;
            defer for (active[0..active_n]) |e16| {
                const sid = c.entries[layer_base + e16].slot;
                if (sid >= 0) c.slots[@intCast(sid)].pinned = false;
            };
            for (active[0..active_n]) |e16| {
                const slot_id = c.entries[layer_base + e16].slot;
                if (slot_id >= 0) {
                    c.hits += 1;
                    c.slots[@intCast(slot_id)].pinned = true;
                    c.moveToHead(slot_id);
                }
            }
            const dg: [*]ExpertDesc = @ptrCast(@alignCast(gate_buf.contents()));
            const du: [*]ExpertDesc = @ptrCast(@alignCast(up_buf.contents()));
            const dd: [*]ExpertDesc = @ptrCast(@alignCast(down_buf.contents()));
            const MissJob = struct { e: usize, idx: usize, slot_id: i32, dst: []u8, base_gpu: u64, up_off: usize, down_off: usize };
            var jobs: [512]MissJob = undefined;
            var job_n: usize = 0;
            for (active[0..active_n]) |e16| {
                const e: usize = e16;
                const idx = layer_base + e;
                if (c.entries[idx].slot >= 0) continue;
                const victim_id = c.findVictim() orelse {
                    for (jobs[0..job_n]) |j| {
                        c.entries[j.idx].slot = -1;
                        c.slots[@intCast(j.slot_id)].owner = -1;
                        c.slots[@intCast(j.slot_id)].pinned = false;
                        c.used_count -= 1;
                    }
                    return error.Qwen4MemoryBudget;
                };
                c.misses += 1;
                const victim = &c.slots[@intCast(victim_id)];
                if (victim.owner >= 0) c.entries[@intCast(victim.owner)].slot = -1 else c.used_count += 1;
                const chunk = c.chunks[victim.chunk_idx];
                victim.owner = @intCast(idx);
                victim.pinned = true;
                c.entries[idx].slot = victim_id;
                c.moveToHead(victim_id);
                const entry = &c.entries[idx];
                const up_off = projBytes(entry.gate);
                jobs[job_n] = .{
                    .e = e,
                    .idx = idx,
                    .slot_id = victim_id,
                    .dst = chunk.contents()[victim.chunk_off..][0..c.slot_bytes],
                    .base_gpu = chunk.gpuAddress() + victim.chunk_off,
                    .up_off = up_off,
                    .down_off = up_off + projBytes(entry.up),
                };
                job_n += 1;
            }
            if (job_n > 0) {
                const t0: f64 = if (comptime has_clock) M.clock.seconds() else 0;
                const RunCtx = struct {
                    cache: *Self,
                    jobs: []const MissJob,
                    dg: [*]ExpertDesc,
                    du: [*]ExpertDesc,
                    dd: [*]ExpertDesc,
                    n_workers: usize,
                    failed: std.atomic.Value(u32) = .init(0),
                    fn runWorker(raw_ctx: ?*anyopaque, worker_id: usize) callconv(.c) void {
                        const ctx: *@This() = @ptrCast(@alignCast(raw_ctx.?));
                        const total = ctx.jobs.len * 3;
                        const start = (total * worker_id) / ctx.n_workers;
                        const end = (total * (worker_id + 1)) / ctx.n_workers;
                        const tmp_buf = ctx.cache.tmp_trellis[worker_id * ctx.cache.tmp_proj_stride ..][0..ctx.cache.tmp_proj_stride];
                        for (start..end) |task_idx| {
                            const j = ctx.jobs[task_idx / 3];
                            const kind = task_idx % 3;
                            const entry = &ctx.cache.entries[j.idx];
                            if (kind == 0) {
                                var off: usize = 0;
                                ctx.dg[j.e] = loadProjInto(entry.gate, j.dst, &off, j.base_gpu, tmp_buf) catch {
                                    ctx.failed.store(1, .release);
                                    return;
                                };
                            } else if (kind == 1) {
                                var off: usize = j.up_off;
                                ctx.du[j.e] = loadProjInto(entry.up, j.dst, &off, j.base_gpu, tmp_buf) catch {
                                    ctx.failed.store(1, .release);
                                    return;
                                };
                            } else {
                                var off: usize = j.down_off;
                                ctx.dd[j.e] = loadProjInto(entry.down, j.dst, &off, j.base_gpu, tmp_buf) catch {
                                    ctx.failed.store(1, .release);
                                    return;
                                };
                            }
                        }
                    }
                };
                const total_tasks = job_n * 3;
                const nw: usize = if (comptime builtin.os.tag.isDarwin()) (if (total_tasks >= 2) @min(max_io_workers, total_tasks) else 1) else 1;
                var rctx: RunCtx = .{ .cache = c, .jobs = jobs[0..job_n], .dg = dg, .du = du, .dd = dd, .n_workers = nw };
                if (comptime builtin.os.tag.isDarwin()) {
                    if (nw >= 2) dispatch_apply_f(nw, dispatch_get_global_queue(0x21, 0), &rctx, RunCtx.runWorker) else RunCtx.runWorker(&rctx, 0);
                } else RunCtx.runWorker(&rctx, 0);
                if (comptime has_clock) {
                    const dt_s = M.clock.seconds() - t0;
                    if (dt_s > 0) c.io_ns += @intFromFloat(dt_s * 1e9);
                }
                if (rctx.failed.load(.acquire) != 0) {
                    for (jobs[0..job_n]) |j| {
                        c.entries[j.idx].slot = -1;
                        c.slots[@intCast(j.slot_id)].owner = -1;
                        c.slots[@intCast(j.slot_id)].pinned = false;
                        c.used_count -= 1;
                    }
                    return error.InputOutput;
                }
            }
        }

        pub fn stats(c: *const Self) LruStats {
            return .{
                .slots_used = c.used_count,
                .slots_total = c.slots.len,
                .cache_bytes = c.total_bytes,
                .hits = c.hits,
                .misses = c.misses,
                .io_ns = c.io_ns,
                .resident_all = false,
            };
        }

        pub fn suspendChunks(c: *Self, b: anytype) void {
            if (c.suspended) return;
            for (c.chunks) |buf| b.release(buf);
            if (comptime has_m4) M.metal4.purgeDropped();
            if (comptime st.File.Lazy.supported) for (c.chunk_maps) |map| std.posix.munmap(map);
            for (c.entries) |*e| e.slot = -1;
            c.used_count = 0;
            c.suspended = true;
        }

        pub fn resumeChunks(c: *Self, device: M.Device, b: anytype) !void {
            if (!c.suspended) return;
            var made: usize = 0;
            errdefer {
                for (c.chunks[0..made]) |buf| b.release(buf);
                if (comptime has_m4) M.metal4.purgeDropped();
                if (comptime st.File.Lazy.supported) for (c.chunk_maps[0..made]) |map| std.posix.munmap(map);
            }
            for (0..c.chunks.len) |ci| {
                const ch = try allocChunk(device, c.chunk_alloc_bytes);
                c.chunk_maps[ci] = ch.map;
                c.chunks[ci] = ch.buf;
                made += 1;
            }
            for (c.slots, 0..) |*s, si| {
                s.owner = -1;
                s.prev = if (si == 0) -1 else @intCast(si - 1);
                s.next = if (si + 1 == c.slots.len) -1 else @intCast(si + 1);
                s.pinned = false;
            }
            c.head = 0;
            c.tail = @intCast(c.slots.len - 1);
            c.used_count = 0;
            c.suspended = false;
        }

        pub fn deinit(c: *Self, a: std.mem.Allocator, b: anytype) void {
            if (!c.suspended) c.suspendChunks(b);
            a.free(c.chunks);
            a.free(c.chunk_maps);
            a.free(c.slots);
            a.free(c.entries);
            a.free(c.tmp_trellis);
        }
    };
}
