//! Prompt-cache KV snapshots for Muse Glimmer 1.5 (lossless 0-ULP ExpPack target and DFlash-2 KV).
const std = @import("std");
const config = @import("config.zig");
const State = @import("state.zig").State;
const dflash2 = @import("dflash2.zig");
const ep = @import("snapshot_exppack.zig");
const raw_mod = @import("snapshot_raw.zig");

/// Bind the parallel copy and buffer pool implementation at the backend boundary.
pub fn WithKvCopy(comptime kv_copy: type) type {
    const raw = raw_mod.WithKvCopy(kv_copy);
    return struct {
        pub const chunk_elems = ep.chunk_elems;
        pub const ChunkMode = ep.ChunkMode;
        pub const StorageMode = raw_mod.StorageMode;
        pub const chooseStorageMode = raw_mod.chooseStorageMode;
        pub const rawBytesAny = raw_mod.rawBytesAny;
        pub const BufferPool = kv_copy.BufferPool;

        const max_workers: usize = 8;
        const parallel_min_elems: usize = 512 * 1024; // 1 MiB raw threshold for spawning workers
        const PairConst = ep.PairConst;
        const PairMut = ep.PairMut;
        const subPairConst = ep.subPairConst;
        const subPairMut = ep.subPairMut;
        const ringPairConst = ep.ringPairConst;
        const ringPairMut = ep.ringPairMut;
        const ChunkScratch = ep.ChunkScratch;
        const maxChunkBytes = ep.maxChunkBytes;
        const encodeChunkInto = ep.encodeChunkInto;
        const decodeChunk = ep.decodeChunk;

        pub const Snap = struct {
            at: u32,
            slide_kept: u32,
            df_kept: u32,
            last_argmax: u32,
            mode: StorageMode = .exppack,
            kv_bytes: []u8,
            kv_cap: usize = 0,
            chunk_offs: []u64,
            df_bytes: []u8,
            df_cap: usize = 0,
            df_chunk_offs: []u64,
            logits: []f32,

            fn kvBacking(s: *const Snap) []u8 {
                return s.kv_bytes.ptr[0..if (s.kv_cap > 0) s.kv_cap else s.kv_bytes.len];
            }

            fn dfBacking(s: *const Snap) []u8 {
                return s.df_bytes.ptr[0..if (s.df_cap > 0) s.df_cap else s.df_bytes.len];
            }

            pub fn charge(s: *const Snap) u64 {
                return s.kvBacking().len + s.chunk_offs.len * @sizeOf(u64) + s.dfBacking().len +
                    s.df_chunk_offs.len * @sizeOf(u64) + s.logits.len * @sizeOf(f32);
            }

            pub fn deinit(s: *const Snap, a: std.mem.Allocator) void {
                s.deinitPooled(a, null);
            }

            pub fn deinitPooled(s: *const Snap, a: std.mem.Allocator, pool: ?*kv_copy.BufferPool) void {
                give(a, pool, s.kvBacking());
                give(a, pool, s.dfBacking());
                a.free(s.chunk_offs);
                a.free(s.df_chunk_offs);
                a.free(s.logits);
                a.destroy(s);
            }
        };

        fn ceilChunks(elems: usize) usize {
            return if (elems == 0) 0 else (elems + chunk_elems - 1) / chunk_elems;
        }

        fn chunkMetaBytes(n_chunks: u64) u64 {
            return if (n_chunks > 0) n_chunks + (n_chunks + 1) * @sizeOf(u64) else 0;
        }

        pub fn bound(c: *const config.Config, dr: ?*const dflash2.Drafter, at: u32) u64 {
            return boundAny(c, dr, at);
        }

        pub fn rawBytes(c: *const config.Config, dr: ?*const dflash2.Drafter, at: u32) u64 {
            return rawBytesAny(c, dr, at);
        }

        pub fn boundAny(c: *const config.Config, dr: anytype, at: u32) u64 {
            const kv_row_elems: usize = @as(usize, c.n_kv) * c.head_dim;
            const slide_kept: u32 = @min(at, c.sliding_window);
            const full_chunks: u64 = @as(u64, c.full_count) * 2 * ceilChunks(@as(usize, at) * kv_row_elems);
            const slide_chunks: u64 = @as(u64, c.sliding_count) * 2 * ceilChunks(@as(usize, slide_kept) * kv_row_elems);
            var meta_b = chunkMetaBytes(full_chunks + slide_chunks);
            if (@TypeOf(dr) != @TypeOf(null)) {
                if (dr) |d| {
                    const df_kept: u32 = @min(at, d.c.sliding_window);
                    if (df_kept > 0 and d.c.layers > 0) {
                        const df_chunks_per_t: u64 = ceilChunks(@as(usize, df_kept) * @as(usize, d.c.n_kv) * d.c.head_dim);
                        meta_b += chunkMetaBytes(@as(u64, d.c.layers) * 2 * df_chunks_per_t);
                    }
                }
            }
            return rawBytesAny(c, dr, at) + meta_b;
        }

        const TargetLayout = struct {
            full_count: usize,
            sliding_count: usize,
            kv_row_elems: usize,
            full_slot_elems: usize,
            slide_slot_elems: usize,
            ring_size: u32,
            at: u32,
            slide_kept: u32,
            full_elems: usize,
            slide_elems: usize,
            full_chunks_per_t: usize,
            slide_chunks_per_t: usize,
            n_full_chunks: usize,
            n_total_chunks: usize,

            fn init(st: anytype, at: u32, slide_kept: u32) TargetLayout {
                const c = st.c;
                const kv_row_elems: usize = @as(usize, c.n_kv) * c.head_dim;
                const full_elems = @as(usize, at) * kv_row_elems;
                const slide_elems = @as(usize, slide_kept) * kv_row_elems;
                const fc_per = ceilChunks(full_elems);
                const sc_per = ceilChunks(slide_elems);
                const n_full = @as(usize, c.full_count) * 2 * fc_per;
                const n_slide = @as(usize, c.sliding_count) * 2 * sc_per;
                return .{
                    .full_count = c.full_count,
                    .sliding_count = c.sliding_count,
                    .kv_row_elems = kv_row_elems,
                    .full_slot_elems = @as(usize, st.limits.max_ctx) * kv_row_elems,
                    .slide_slot_elems = @as(usize, st.limits.ring_size) * kv_row_elems,
                    .ring_size = st.limits.ring_size,
                    .at = at,
                    .slide_kept = slide_kept,
                    .full_elems = full_elems,
                    .slide_elems = slide_elems,
                    .full_chunks_per_t = fc_per,
                    .slide_chunks_per_t = sc_per,
                    .n_full_chunks = n_full,
                    .n_total_chunks = n_full + n_slide,
                };
            }

            fn chunkElems(lay: TargetLayout, ci: usize) usize {
                if (ci < lay.n_full_chunks) {
                    const off = (ci % lay.full_chunks_per_t) * chunk_elems;
                    return @min(chunk_elems, lay.full_elems - off);
                }
                const ri = ci - lay.n_full_chunks;
                const off = (ri % lay.slide_chunks_per_t) * chunk_elems;
                return @min(chunk_elems, lay.slide_elems - off);
            }

            fn chunkConst(lay: TargetLayout, st: anytype, slot: u32, ci: usize) PairConst {
                if (ci < lay.n_full_chunks) {
                    const t = ci / lay.full_chunks_per_t;
                    const lc = ci % lay.full_chunks_per_t;
                    const buf = if ((t & 1) != 0) st.full_v[t >> 1] else st.full_k[t >> 1];
                    const base = buf.slice(u16, @as(usize, st.allocated_slots) * lay.full_slot_elems)[@as(usize, slot) * lay.full_slot_elems ..][0..lay.full_elems];
                    const off = lc * chunk_elems;
                    return .{ .a = base[off..][0..@min(chunk_elems, lay.full_elems - off)], .b = &.{} };
                }
                const ri = ci - lay.n_full_chunks;
                const t = ri / lay.slide_chunks_per_t;
                const lc = ri % lay.slide_chunks_per_t;
                const buf = if ((t & 1) != 0) st.slide_v[t >> 1] else st.slide_k[t >> 1];
                const base = buf.slice(u16, @as(usize, st.allocated_slots) * lay.slide_slot_elems)[@as(usize, slot) * lay.slide_slot_elems ..][0..lay.slide_slot_elems];
                const rp = ringPairConst(base, lay.ring_size, lay.kv_row_elems, lay.at, lay.slide_kept);
                const off = lc * chunk_elems;
                return subPairConst(rp.a, rp.b, off, @min(chunk_elems, lay.slide_elems - off));
            }

            fn chunkMut(lay: TargetLayout, st: anytype, slot: u32, ci: usize) PairMut {
                if (ci < lay.n_full_chunks) {
                    const t = ci / lay.full_chunks_per_t;
                    const lc = ci % lay.full_chunks_per_t;
                    const buf = if ((t & 1) != 0) st.full_v[t >> 1] else st.full_k[t >> 1];
                    const base = buf.slice(u16, @as(usize, st.allocated_slots) * lay.full_slot_elems)[@as(usize, slot) * lay.full_slot_elems ..][0..lay.full_elems];
                    const off = lc * chunk_elems;
                    return .{ .a = base[off..][0..@min(chunk_elems, lay.full_elems - off)], .b = &.{} };
                }
                const ri = ci - lay.n_full_chunks;
                const t = ri / lay.slide_chunks_per_t;
                const lc = ri % lay.slide_chunks_per_t;
                const buf = if ((t & 1) != 0) st.slide_v[t >> 1] else st.slide_k[t >> 1];
                const base = buf.slice(u16, @as(usize, st.allocated_slots) * lay.slide_slot_elems)[@as(usize, slot) * lay.slide_slot_elems ..][0..lay.slide_slot_elems];
                const rp = ringPairMut(base, lay.ring_size, lay.kv_row_elems, lay.at, lay.slide_kept);
                const off = lc * chunk_elems;
                return subPairMut(rp.a, rp.b, off, @min(chunk_elems, lay.slide_elems - off));
            }
        };

        const DfLayout = struct {
            row_elems: usize,
            slot_elems: usize,
            ring_size: u32,
            at: u32,
            kept: u32,
            elems: usize,
            chunks_per_t: usize,
            n_total_chunks: usize,

            fn init(dr: anytype, at: u32, kept: u32) DfLayout {
                const row_elems: usize = @as(usize, dr.c.n_kv) * dr.c.head_dim;
                const elems = @as(usize, kept) * row_elems;
                const per_t = ceilChunks(elems);
                return .{
                    .row_elems = row_elems,
                    .slot_elems = @as(usize, dr.ring_size) * row_elems,
                    .ring_size = dr.ring_size,
                    .at = at,
                    .kept = kept,
                    .elems = elems,
                    .chunks_per_t = per_t,
                    .n_total_chunks = @as(usize, dr.c.layers) * 2 * per_t,
                };
            }

            fn chunkElems(lay: DfLayout, ci: usize) usize {
                const off = (ci % lay.chunks_per_t) * chunk_elems;
                return @min(chunk_elems, lay.elems - off);
            }

            fn chunkConst(lay: DfLayout, dr: anytype, slot: u32, ci: usize) PairConst {
                const t = ci / lay.chunks_per_t;
                const lc = ci % lay.chunks_per_t;
                const buf = if ((t & 1) != 0) dr.vc[t >> 1] else dr.kc[t >> 1];
                const base = buf.slice(u16, @as(usize, dr.allocated_slots) * lay.slot_elems)[@as(usize, slot) * lay.slot_elems ..][0..lay.slot_elems];
                const rp = ringPairConst(base, lay.ring_size, lay.row_elems, lay.at, lay.kept);
                const off = lc * chunk_elems;
                return subPairConst(rp.a, rp.b, off, @min(chunk_elems, lay.elems - off));
            }

            fn chunkMut(lay: DfLayout, dr: anytype, slot: u32, ci: usize) PairMut {
                const t = ci / lay.chunks_per_t;
                const lc = ci % lay.chunks_per_t;
                const buf = if ((t & 1) != 0) dr.vc[t >> 1] else dr.kc[t >> 1];
                const base = buf.slice(u16, @as(usize, dr.allocated_slots) * lay.slot_elems)[@as(usize, slot) * lay.slot_elems ..][0..lay.slot_elems];
                const rp = ringPairMut(base, lay.ring_size, lay.row_elems, lay.at, lay.kept);
                const off = lc * chunk_elems;
                return subPairMut(rp.a, rp.b, off, @min(chunk_elems, lay.elems - off));
            }
        };

        pub fn workerCount(total_elems: usize, items: usize) usize {
            if (total_elems < parallel_min_elems or items <= 1) return 1;
            const cpus = std.Thread.getCpuCount() catch 1;
            return @max(1, @min(max_workers, @min(cpus, items)));
        }

        fn runWorkers(comptime Worker: type, workers: []Worker) void {
            var threads: [max_workers]?std.Thread = @splat(null);
            for (1..workers.len) |wi| {
                threads[wi] = std.Thread.spawn(.{}, Worker.run, .{&workers[wi]}) catch blk: {
                    workers[wi].run();
                    break :blk null;
                };
            }
            workers[0].run();
            for (1..workers.len) |wi| if (threads[wi]) |t| t.join();
        }

        const PackedChunks = struct {
            bytes: []u8 = &.{},
            offs: []u64 = &.{},
            cap: usize = 0,
        };

        fn SaveWorker(comptime SourceT: type, comptime LayoutT: type) type {
            return struct {
                src: *const SourceT,
                lay: LayoutT,
                slot: u32,
                c_start: usize,
                c_end: usize,
                chunk_lens: []u32,
                scratch: *ChunkScratch,
                out_buf: []u8,
                out_len: usize = 0,

                fn run(w: *@This()) void {
                    var pos: usize = 0;
                    for (w.c_start..w.c_end) |ci| {
                        const pair = w.lay.chunkConst(w.src, w.slot, ci);
                        const wrote = encodeChunkInto(w.out_buf[pos..], w.scratch, pair);
                        w.chunk_lens[ci] = @intCast(wrote);
                        pos += wrote;
                    }
                    w.out_len = pos;
                }
            };
        }

        fn RestoreWorker(comptime SourceT: type, comptime LayoutT: type) type {
            return struct {
                dst: *SourceT,
                lay: LayoutT,
                slot: u32,
                bytes: []const u8,
                chunk_offs: []const u64,
                c_start: usize,
                c_end: usize,
                err: ?anyerror = null,

                fn run(w: *@This()) void {
                    for (w.c_start..w.c_end) |ci| {
                        const o0 = w.chunk_offs[ci];
                        const o1 = w.chunk_offs[ci + 1];
                        if (o0 > o1 or o1 > w.bytes.len) {
                            w.err = error.CorruptSnapshot;
                            return;
                        }
                        const pair = w.lay.chunkMut(w.dst, w.slot, ci);
                        decodeChunk(w.bytes[@intCast(o0)..@intCast(o1)], pair) catch |e| {
                            w.err = e;
                            return;
                        };
                    }
                }
            };
        }

        fn give(a: std.mem.Allocator, pool: ?*kv_copy.BufferPool, backing: []u8) void {
            if (pool) |p| p.give(a, backing) else a.free(backing);
        }

        fn saveChunks(a: std.mem.Allocator, pool: ?*kv_copy.BufferPool, src: anytype, lay: anytype, slot: u32, total_elems: usize) !PackedChunks {
            if (lay.n_total_chunks == 0) return .{};
            const SourceT = @typeInfo(@TypeOf(src)).pointer.child;
            const LayoutT = @TypeOf(lay);

            const chunk_offs = try a.alloc(u64, lay.n_total_chunks + 1);
            errdefer a.free(chunk_offs);
            const chunk_lens = try a.alloc(u32, lay.n_total_chunks);
            defer a.free(chunk_lens);

            const n_workers = workerCount(total_elems, lay.n_total_chunks);
            const Worker = SaveWorker(SourceT, LayoutT);
            var workers: [max_workers]Worker = undefined;
            const per = (lay.n_total_chunks + n_workers - 1) / n_workers;

            // Pre-allocate all scratch and staging buffers on the calling thread so workers never touch `a`.
            const scratches = try a.alloc(ChunkScratch, n_workers);
            defer a.free(scratches);
            var worker_caps: [max_workers]usize = @splat(0);
            var stage_total: usize = 0;
            for (0..n_workers) |wi| {
                const c_start = @min(wi * per, lay.n_total_chunks);
                const c_end = @min(c_start + per, lay.n_total_chunks);
                var cap: usize = 0;
                for (c_start..c_end) |ci| cap += maxChunkBytes(lay.chunkElems(ci));
                worker_caps[wi] = cap;
                stage_total += cap;
            }
            const stage = try a.alloc(u8, stage_total);
            defer a.free(stage);

            var stage_off: usize = 0;
            for (0..n_workers) |wi| {
                const c_start = @min(wi * per, lay.n_total_chunks);
                const c_end = @min(c_start + per, lay.n_total_chunks);
                const cap = worker_caps[wi];
                workers[wi] = .{
                    .src = src,
                    .lay = lay,
                    .slot = slot,
                    .c_start = c_start,
                    .c_end = c_end,
                    .chunk_lens = chunk_lens,
                    .scratch = &scratches[wi],
                    .out_buf = stage[stage_off .. stage_off + cap],
                };
                stage_off += cap;
            }
            runWorkers(Worker, workers[0..n_workers]);

            var total_bytes: usize = 0;
            for (0..lay.n_total_chunks) |ci| {
                chunk_offs[ci] = @intCast(total_bytes);
                total_bytes += chunk_lens[ci];
            }
            chunk_offs[lay.n_total_chunks] = @intCast(total_bytes);

            const backing = if (pool) |p| try p.takeReuse(a, total_bytes) else try a.alloc(u8, total_bytes);
            const bytes = backing[0..total_bytes];
            var runs: [max_workers]kv_copy.ConstRun = undefined;
            var n_runs: usize = 0;
            var write_off: usize = 0;
            for (workers[0..n_workers]) |worker| {
                const wb = worker.out_buf[0..worker.out_len];
                if (wb.len == 0) continue;
                runs[n_runs] = kv_copy.ConstRun.fromSlice(wb);
                n_runs += 1;
                write_off += wb.len;
            }
            std.debug.assert(write_off == total_bytes);
            kv_copy.saveConstRuns(runs[0..n_runs], bytes);
            return .{ .bytes = bytes, .offs = chunk_offs, .cap = backing.len };
        }

        fn validateChunkOffs(n_total_chunks: usize, bytes: []const u8, chunk_offs: []const u64) !void {
            if (n_total_chunks == 0) {
                if (bytes.len != 0 or chunk_offs.len != 0) return error.CorruptSnapshot;
                return;
            }
            if (chunk_offs.len != n_total_chunks + 1) return error.CorruptSnapshot;
            if (chunk_offs[0] != 0 or chunk_offs[n_total_chunks] != @as(u64, bytes.len)) return error.CorruptSnapshot;
            for (0..n_total_chunks) |ci| {
                if (chunk_offs[ci] > chunk_offs[ci + 1]) return error.CorruptSnapshot;
            }
        }

        fn restoreChunks(dst: anytype, lay: anytype, slot: u32, total_elems: usize, bytes: []const u8, chunk_offs: []const u64) !void {
            if (lay.n_total_chunks == 0) return;
            const SourceT = @typeInfo(@TypeOf(dst)).pointer.child;
            const LayoutT = @TypeOf(lay);
            const n_workers = workerCount(total_elems, lay.n_total_chunks);
            const Worker = RestoreWorker(SourceT, LayoutT);
            var workers: [max_workers]Worker = undefined;
            const per = (lay.n_total_chunks + n_workers - 1) / n_workers;

            for (0..n_workers) |wi| {
                const c_start = @min(wi * per, lay.n_total_chunks);
                const c_end = @min(c_start + per, lay.n_total_chunks);
                workers[wi] = .{
                    .dst = dst,
                    .lay = lay,
                    .slot = slot,
                    .bytes = bytes,
                    .chunk_offs = chunk_offs,
                    .c_start = c_start,
                    .c_end = c_end,
                };
            }
            runWorkers(Worker, workers[0..n_workers]);
            for (0..n_workers) |wi| if (workers[wi].err) |e| return e;
        }

        pub fn save(a: std.mem.Allocator, st: *const State, dr: ?*const dflash2.Drafter, slot: u32, at: u32, last_logits: []const f32, last_argmax: u32) !*Snap {
            return saveAnyPooledMode(a, null, st, dr, slot, at, last_logits, last_argmax, .exppack);
        }

        pub fn savePooled(a: std.mem.Allocator, pool: *kv_copy.BufferPool, st: *const State, dr: ?*const dflash2.Drafter, slot: u32, at: u32, last_logits: []const f32, last_argmax: u32) !*Snap {
            return saveAnyPooledMode(a, pool, st, dr, slot, at, last_logits, last_argmax, .exppack);
        }

        pub fn savePooledMode(a: std.mem.Allocator, pool: *kv_copy.BufferPool, st: *const State, dr: ?*const dflash2.Drafter, slot: u32, at: u32, last_logits: []const f32, last_argmax: u32, mode: StorageMode) !*Snap {
            return saveAnyPooledMode(a, pool, st, dr, slot, at, last_logits, last_argmax, mode);
        }

        pub fn saveAny(a: std.mem.Allocator, st: anytype, dr: anytype, slot: u32, at: u32, last_logits: []const f32, last_argmax: u32) !*Snap {
            return saveAnyPooledMode(a, null, st, dr, slot, at, last_logits, last_argmax, .exppack);
        }

        pub fn saveAnyMode(a: std.mem.Allocator, st: anytype, dr: anytype, slot: u32, at: u32, last_logits: []const f32, last_argmax: u32, mode: StorageMode) !*Snap {
            return saveAnyPooledMode(a, null, st, dr, slot, at, last_logits, last_argmax, mode);
        }

        pub fn saveAnyPooledMode(a: std.mem.Allocator, pool: ?*kv_copy.BufferPool, st: anytype, dr: anytype, slot: u32, at: u32, last_logits: []const f32, last_argmax: u32, mode: StorageMode) !*Snap {
            const c = st.c;
            const slide_kept: u32 = @min(at, c.sliding_window);
            const df_kept: u32 = if (@TypeOf(dr) != @TypeOf(null)) (if (dr) |d| @min(at, d.c.sliding_window) else 0) else 0;
            const lay = TargetLayout.init(st, at, slide_kept);

            const snap = try a.create(Snap);
            errdefer a.destroy(snap);
            const logits = try a.dupe(f32, last_logits);
            errdefer a.free(logits);

            const total_target_elems = @as(usize, c.full_count) * 2 * lay.full_elems + @as(usize, c.sliding_count) * 2 * lay.slide_elems;
            const kv: PackedChunks = if (mode == .raw) blk: {
                const r = try raw.saveTarget(a, pool, st, lay, slot);
                break :blk .{ .bytes = r.bytes, .offs = &.{}, .cap = r.cap };
            } else try saveChunks(a, pool, st, lay, slot, total_target_elems);
            errdefer {
                give(a, pool, kv.bytes.ptr[0..kv.cap]);
                a.free(kv.offs);
            }

            var df = PackedChunks{};
            if (@TypeOf(dr) != @TypeOf(null)) {
                if (dr) |d| {
                    if (df_kept > 0 and d.c.layers > 0) {
                        const df_lay = DfLayout.init(d, at, df_kept);
                        if (mode == .raw) {
                            const r = try raw.saveDf(a, pool, d, df_lay, slot);
                            df = .{ .bytes = r.bytes, .offs = &.{}, .cap = r.cap };
                        } else {
                            const total_df_elems = @as(usize, d.c.layers) * 2 * df_lay.elems;
                            df = try saveChunks(a, pool, d, df_lay, slot, total_df_elems);
                        }
                    }
                }
            }

            snap.* = .{
                .at = at,
                .slide_kept = slide_kept,
                .df_kept = df_kept,
                .last_argmax = last_argmax,
                .mode = mode,
                .kv_bytes = kv.bytes,
                .kv_cap = kv.cap,
                .chunk_offs = kv.offs,
                .df_bytes = df.bytes,
                .df_cap = df.cap,
                .df_chunk_offs = df.offs,
                .logits = logits,
            };
            return snap;
        }

        pub fn restore(st: *State, dr: ?*dflash2.Drafter, slot: u32, snap: *const Snap, dst_logits: []f32) !void {
            return restoreAny(st, dr, slot, snap, dst_logits);
        }

        pub fn restoreAny(st: anytype, dr: anytype, slot: u32, snap: *const Snap, dst_logits: []f32) !void {
            if (snap.at > st.limits.max_ctx) return error.ContextFull;
            const c = st.c;
            if (snap.slide_kept != @min(snap.at, c.sliding_window) or snap.slide_kept > st.limits.ring_size) return error.CorruptSnapshot;
            if (dst_logits.len != snap.logits.len) return error.CorruptSnapshot;
            const lay = TargetLayout.init(st, snap.at, snap.slide_kept);
            switch (snap.mode) {
                .raw => try raw_mod.validateRaw(raw_mod.kvRawBytes(&c, snap.at, snap.slide_kept), snap.kv_bytes, snap.chunk_offs),
                .exppack => try validateChunkOffs(lay.n_total_chunks, snap.kv_bytes, snap.chunk_offs),
            }
            var df_lay: ?DfLayout = null;
            if (@TypeOf(dr) != @TypeOf(null)) {
                if (dr) |d| {
                    if (snap.df_kept != @min(snap.at, d.c.sliding_window) or snap.df_kept > d.ring_size) return error.CorruptSnapshot;
                    const dl = DfLayout.init(d, snap.at, snap.df_kept);
                    switch (snap.mode) {
                        .raw => try raw_mod.validateRaw(raw_mod.dfRawBytes(d.c.layers, snap.df_kept, dl.row_elems), snap.df_bytes, snap.df_chunk_offs),
                        .exppack => try validateChunkOffs(dl.n_total_chunks, snap.df_bytes, snap.df_chunk_offs),
                    }
                    df_lay = dl;
                }
            }

            // Invalidate slot position if any decode fails after destination KV buffers start mutating.
            errdefer st.streams[slot].pos = 0;
            switch (snap.mode) {
                .raw => raw.restoreTarget(st, lay, slot, snap.kv_bytes),
                .exppack => {
                    const total_target_elems = @as(usize, c.full_count) * 2 * lay.full_elems + @as(usize, c.sliding_count) * 2 * lay.slide_elems;
                    try restoreChunks(st, lay, slot, total_target_elems, snap.kv_bytes, snap.chunk_offs);
                },
            }

            if (@TypeOf(dr) != @TypeOf(null)) {
                if (dr) |d| {
                    const dl = df_lay.?;
                    switch (snap.mode) {
                        .raw => raw.restoreDf(d, dl, slot, snap.df_bytes),
                        .exppack => {
                            const total_df_elems = @as(usize, d.c.layers) * 2 * dl.elems;
                            try restoreChunks(d, dl, slot, total_df_elems, snap.df_bytes, snap.df_chunk_offs);
                        },
                    }
                }
            }

            @memcpy(dst_logits, snap.logits);
            st.streams[slot].pos = snap.at;
        }

        /// Encode one chunk into new storage, including a chunk split by the ring wrap.
        pub fn encodeChunkAlloc(a: std.mem.Allocator, part_a: []const u16, part_b: []const u16) ![]u8 {
            const n = part_a.len + part_b.len;
            const sc = try a.create(ChunkScratch);
            defer a.destroy(sc);
            const tmp = try a.alloc(u8, maxChunkBytes(n));
            defer a.free(tmp);
            const wrote = encodeChunkInto(tmp, sc, .{ .a = part_a, .b = part_b });
            return a.dupe(u8, tmp[0..wrote]);
        }

        /// Decode a single compressed chunk into `part_a ++ part_b` (fails closed on truncation/corruption).
        pub fn decodeChunkSlice(src: []const u8, part_a: []u16, part_b: []u16) !void {
            return decodeChunk(src, .{ .a = part_a, .b = part_b });
        }
    };
}
