//! Prompt-cache KV snapshots for Muse Glimmer 1.5 (lossless 0-ULP ExpPack target KV + BF16 DFlash-2 KV).
const std = @import("std");
const config = @import("config.zig");
const State = @import("state.zig").State;
const dflash2 = @import("dflash2.zig");
const ep = @import("snapshot_exppack.zig");

/// Bind the parallel copy and buffer pool implementation at the backend boundary.
pub fn WithKvCopy(comptime kv_copy: type) type {
    return struct {
        pub const chunk_elems = ep.chunk_elems;
        pub const ChunkMode = ep.ChunkMode;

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
            kv_bytes: []u8,
            kv_cap: usize = 0,
            chunk_offs: []u64,
            df_bytes: []u8,
            df_cap: usize = 0,
            logits: []f32,

            fn kvBacking(s: *const Snap) []u8 {
                return s.kv_bytes.ptr[0..if (s.kv_cap > 0) s.kv_cap else s.kv_bytes.len];
            }

            fn dfBacking(s: *const Snap) []u8 {
                return s.df_bytes.ptr[0..if (s.df_cap > 0) s.df_cap else s.df_bytes.len];
            }

            pub fn charge(s: *const Snap) u64 {
                return s.kvBacking().len + s.chunk_offs.len * @sizeOf(u64) + s.dfBacking().len + s.logits.len * @sizeOf(f32);
            }

            pub fn deinit(s: *const Snap, a: std.mem.Allocator) void {
                s.deinitPooled(a, null);
            }

            pub fn deinitPooled(s: *const Snap, a: std.mem.Allocator, pool: ?*kv_copy.BufferPool) void {
                const kv_raw = s.kvBacking();
                const df_raw = s.dfBacking();
                if (pool) |p| {
                    p.give(a, kv_raw);
                    p.give(a, df_raw);
                } else {
                    a.free(kv_raw);
                    a.free(df_raw);
                }
                a.free(s.chunk_offs);
                a.free(s.logits);
                a.destroy(s);
            }
        };

        fn ceilChunks(elems: usize) usize {
            return if (elems == 0) 0 else (elems + chunk_elems - 1) / chunk_elems;
        }

        fn dfBytesFor(layers: u32, df_kept: u32, df_row_elems: usize) u64 {
            return @as(u64, layers) * df_kept * 2 * df_row_elems * 2;
        }

        pub fn bound(c: *const config.Config, dr: ?*const dflash2.Drafter, at: u32) u64 {
            return boundAny(c, dr, at);
        }

        pub fn boundAny(c: *const config.Config, dr: anytype, at: u32) u64 {
            const kv_row_elems: usize = @as(usize, c.n_kv) * c.head_dim;
            const kv_row: u64 = @as(u64, kv_row_elems) * 2;
            const slide_kept: u64 = @min(at, c.sliding_window);
            const full_b: u64 = @as(u64, c.full_count) * at * kv_row * 2;
            const slide_b: u64 = @as(u64, c.sliding_count) * slide_kept * kv_row * 2;
            const full_chunks: u64 = @as(u64, c.full_count) * 2 * ceilChunks(@as(usize, at) * kv_row_elems);
            const slide_chunks: u64 = @as(u64, c.sliding_count) * 2 * ceilChunks(@as(usize, @intCast(slide_kept)) * kv_row_elems);
            const n_chunks: u64 = full_chunks + slide_chunks;
            const meta_b: u64 = if (n_chunks > 0) n_chunks + (n_chunks + 1) * @sizeOf(u64) else 0;
            var df_b: u64 = 0;
            if (@TypeOf(dr) != @TypeOf(null)) {
                if (dr) |d| {
                    const df_row_elems: usize = @as(usize, d.c.n_kv) * d.c.head_dim;
                    const df_kept: u32 = @min(at, d.c.sliding_window);
                    df_b = dfBytesFor(d.c.layers, df_kept, df_row_elems);
                }
            }
            return full_b + slide_b + meta_b + df_b + @as(u64, c.vocab) * @sizeOf(f32);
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
                    const fi = t >> 1;
                    const is_v = (t & 1) != 0;
                    const buf = if (is_v) st.full_v[fi] else st.full_k[fi];
                    const base = buf.slice(u16, @as(usize, st.allocated_slots) * lay.full_slot_elems)[@as(usize, slot) * lay.full_slot_elems ..][0..lay.full_elems];
                    const off = lc * chunk_elems;
                    const len = @min(chunk_elems, lay.full_elems - off);
                    return .{ .a = base[off..][0..len], .b = &.{} };
                }
                const ri = ci - lay.n_full_chunks;
                const t = ri / lay.slide_chunks_per_t;
                const lc = ri % lay.slide_chunks_per_t;
                const si = t >> 1;
                const is_v = (t & 1) != 0;
                const buf = if (is_v) st.slide_v[si] else st.slide_k[si];
                const base = buf.slice(u16, @as(usize, st.allocated_slots) * lay.slide_slot_elems)[@as(usize, slot) * lay.slide_slot_elems ..][0..lay.slide_slot_elems];
                const rp = ringPairConst(base, lay.ring_size, lay.kv_row_elems, lay.at, lay.slide_kept);
                const off = lc * chunk_elems;
                const len = @min(chunk_elems, lay.slide_elems - off);
                return subPairConst(rp.a, rp.b, off, len);
            }

            fn chunkMut(lay: TargetLayout, st: anytype, slot: u32, ci: usize) PairMut {
                if (ci < lay.n_full_chunks) {
                    const t = ci / lay.full_chunks_per_t;
                    const lc = ci % lay.full_chunks_per_t;
                    const fi = t >> 1;
                    const is_v = (t & 1) != 0;
                    const buf = if (is_v) st.full_v[fi] else st.full_k[fi];
                    const base = buf.slice(u16, @as(usize, st.allocated_slots) * lay.full_slot_elems)[@as(usize, slot) * lay.full_slot_elems ..][0..lay.full_elems];
                    const off = lc * chunk_elems;
                    const len = @min(chunk_elems, lay.full_elems - off);
                    return .{ .a = base[off..][0..len], .b = &.{} };
                }
                const ri = ci - lay.n_full_chunks;
                const t = ri / lay.slide_chunks_per_t;
                const lc = ri % lay.slide_chunks_per_t;
                const si = t >> 1;
                const is_v = (t & 1) != 0;
                const buf = if (is_v) st.slide_v[si] else st.slide_k[si];
                const base = buf.slice(u16, @as(usize, st.allocated_slots) * lay.slide_slot_elems)[@as(usize, slot) * lay.slide_slot_elems ..][0..lay.slide_slot_elems];
                const rp = ringPairMut(base, lay.ring_size, lay.kv_row_elems, lay.at, lay.slide_kept);
                const off = lc * chunk_elems;
                const len = @min(chunk_elems, lay.slide_elems - off);
                return subPairMut(rp.a, rp.b, off, len);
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

        fn SaveWorker(comptime StateT: type) type {
            return struct {
                st: *const StateT,
                lay: TargetLayout,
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
                        const pair = w.lay.chunkConst(w.st, w.slot, ci);
                        const wrote = encodeChunkInto(w.out_buf[pos..], w.scratch, pair);
                        w.chunk_lens[ci] = @intCast(wrote);
                        pos += wrote;
                    }
                    w.out_len = pos;
                }
            };
        }

        fn RestoreWorker(comptime StateT: type) type {
            return struct {
                st: *StateT,
                lay: TargetLayout,
                slot: u32,
                kv_bytes: []const u8,
                chunk_offs: []const u64,
                c_start: usize,
                c_end: usize,
                err: ?anyerror = null,

                fn run(w: *@This()) void {
                    for (w.c_start..w.c_end) |ci| {
                        const o0: usize = @intCast(w.chunk_offs[ci]);
                        const o1: usize = @intCast(w.chunk_offs[ci + 1]);
                        if (o0 > o1 or o1 > w.kv_bytes.len) {
                            w.err = error.CorruptSnapshot;
                            return;
                        }
                        const pair = w.lay.chunkMut(w.st, w.slot, ci);
                        decodeChunk(w.kv_bytes[o0..o1], pair) catch |e| {
                            w.err = e;
                            return;
                        };
                    }
                }
            };
        }

        pub fn save(a: std.mem.Allocator, st: *const State, dr: ?*const dflash2.Drafter, slot: u32, at: u32, last_logits: []const f32, last_argmax: u32) !*Snap {
            return saveAnyPooled(a, null, st, dr, slot, at, last_logits, last_argmax);
        }

        pub fn savePooled(a: std.mem.Allocator, pool: *kv_copy.BufferPool, st: *const State, dr: ?*const dflash2.Drafter, slot: u32, at: u32, last_logits: []const f32, last_argmax: u32) !*Snap {
            return saveAnyPooled(a, pool, st, dr, slot, at, last_logits, last_argmax);
        }

        pub fn saveAny(
            a: std.mem.Allocator,
            st: anytype,
            dr: anytype,
            slot: u32,
            at: u32,
            last_logits: []const f32,
            last_argmax: u32,
        ) !*Snap {
            return saveAnyPooled(a, null, st, dr, slot, at, last_logits, last_argmax);
        }

        fn saveAnyPooled(
            a: std.mem.Allocator,
            pool: ?*kv_copy.BufferPool,
            st: anytype,
            dr: anytype,
            slot: u32,
            at: u32,
            last_logits: []const f32,
            last_argmax: u32,
        ) !*Snap {
            const StateT = @typeInfo(@TypeOf(st)).pointer.child;
            const c = st.c;
            const slide_kept: u32 = @min(at, c.sliding_window);
            const df_kept: u32 = if (@TypeOf(dr) != @TypeOf(null)) (if (dr) |d| @min(at, d.c.sliding_window) else 0) else 0;
            const lay = TargetLayout.init(st, at, slide_kept);

            const snap = try a.create(Snap);
            errdefer a.destroy(snap);
            const logits = try a.dupe(f32, last_logits);
            errdefer a.free(logits);

            var kv_raw: []u8 = &.{};
            var kv_bytes: []u8 = &.{};
            var chunk_offs: []u64 = &.{};
            errdefer {
                if (pool) |p| p.give(a, kv_raw) else a.free(kv_raw);
                a.free(chunk_offs);
            }

            if (lay.n_total_chunks > 0) {
                chunk_offs = try a.alloc(u64, lay.n_total_chunks + 1);
                const chunk_lens = try a.alloc(u32, lay.n_total_chunks);
                defer a.free(chunk_lens);

                const total_target_elems = @as(usize, c.full_count) * 2 * lay.full_elems + @as(usize, c.sliding_count) * 2 * lay.slide_elems;
                const n_workers = workerCount(total_target_elems, lay.n_total_chunks);
                const Worker = SaveWorker(StateT);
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
                        .st = st,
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

                kv_raw = if (pool) |p| try p.takeReuse(a, total_bytes) else try a.alloc(u8, total_bytes);
                kv_bytes = kv_raw[0..total_bytes];
                var stage_runs: [max_workers]kv_copy.ConstRun = undefined;
                var n_runs: usize = 0;
                var write_off: usize = 0;
                for (0..n_workers) |wi| {
                    const wb = workers[wi].out_buf[0..workers[wi].out_len];
                    if (wb.len > 0) {
                        stage_runs[n_runs] = kv_copy.ConstRun.fromSlice(wb);
                        n_runs += 1;
                        write_off += wb.len;
                    }
                }
                std.debug.assert(write_off == total_bytes);
                kv_copy.saveConstRuns(stage_runs[0..n_runs], kv_bytes);
            }

            var df_raw: []u8 = &.{};
            var df_bytes: []u8 = &.{};
            errdefer if (pool) |p| p.give(a, df_raw) else a.free(df_raw);
            if (@TypeOf(dr) != @TypeOf(null)) {
                if (dr) |d| {
                    if (df_kept > 0 and d.c.layers > 0) {
                        const df_row_elems: usize = @as(usize, d.c.n_kv) * d.c.head_dim;
                        const total_df: usize = @intCast(dfBytesFor(d.c.layers, df_kept, df_row_elems));
                        df_raw = if (pool) |p| try p.takeReuse(a, total_df) else try a.alloc(u8, total_df);
                        df_bytes = df_raw[0..total_df];
                        const n_tensors: usize = @as(usize, d.c.layers) * 2;
                        const slot_elems = @as(usize, d.ring_size) * df_row_elems;
                        var runs: [256]kv_copy.ConstRun = undefined;
                        var n_runs: usize = 0;
                        var start: usize = 0;
                        var off: usize = 0;
                        for (0..n_tensors) |t| {
                            const li = t >> 1;
                            const buf = if ((t & 1) != 0) d.vc[li] else d.kc[li];
                            const base = buf.slice(u16, @as(usize, d.allocated_slots) * slot_elems)[@as(usize, slot) * slot_elems ..][0..slot_elems];
                            const rp = ringPairConst(base, d.ring_size, df_row_elems, at, df_kept);
                            for ([_][]const u16{ rp.a, rp.b }) |part| if (part.len > 0) {
                                if (n_runs == runs.len) {
                                    kv_copy.saveConstRuns(runs[0..n_runs], df_bytes[start..off]);
                                    n_runs = 0;
                                    start = off;
                                }
                                const bs = std.mem.sliceAsBytes(part);
                                runs[n_runs] = kv_copy.ConstRun.fromSlice(bs);
                                n_runs += 1;
                                off += bs.len;
                            };
                        }
                        if (n_runs > 0) kv_copy.saveConstRuns(runs[0..n_runs], df_bytes[start..off]);
                        std.debug.assert(off == total_df);
                    }
                }
            }

            snap.* = .{
                .at = at,
                .slide_kept = slide_kept,
                .df_kept = df_kept,
                .last_argmax = last_argmax,
                .kv_bytes = kv_bytes,
                .kv_cap = kv_raw.len,
                .chunk_offs = chunk_offs,
                .df_bytes = df_bytes,
                .df_cap = df_raw.len,
                .logits = logits,
            };
            return snap;
        }

        pub fn restore(st: *State, dr: ?*dflash2.Drafter, slot: u32, snap: *const Snap, dst_logits: []f32) !void {
            return restoreAny(st, dr, slot, snap, dst_logits);
        }

        pub fn restoreAny(st: anytype, dr: anytype, slot: u32, snap: *const Snap, dst_logits: []f32) !void {
            const StateT = @typeInfo(@TypeOf(st)).pointer.child;
            if (snap.at > st.limits.max_ctx) return error.ContextFull;
            if (snap.slide_kept > snap.at or snap.slide_kept > st.limits.ring_size) return error.CorruptSnapshot;
            if (dst_logits.len != snap.logits.len) return error.CorruptSnapshot;
            const c = st.c;
            const lay = TargetLayout.init(st, snap.at, snap.slide_kept);

            if (lay.n_total_chunks > 0) {
                if (snap.chunk_offs.len != lay.n_total_chunks + 1) return error.CorruptSnapshot;
                const total_target_elems = @as(usize, c.full_count) * 2 * lay.full_elems + @as(usize, c.sliding_count) * 2 * lay.slide_elems;
                const n_workers = workerCount(total_target_elems, lay.n_total_chunks);
                const Worker = RestoreWorker(StateT);
                var workers: [max_workers]Worker = undefined;
                const per = (lay.n_total_chunks + n_workers - 1) / n_workers;

                for (0..n_workers) |wi| {
                    const c_start = @min(wi * per, lay.n_total_chunks);
                    const c_end = @min(c_start + per, lay.n_total_chunks);
                    workers[wi] = .{
                        .st = st,
                        .lay = lay,
                        .slot = slot,
                        .kv_bytes = snap.kv_bytes,
                        .chunk_offs = snap.chunk_offs,
                        .c_start = c_start,
                        .c_end = c_end,
                    };
                }
                runWorkers(Worker, workers[0..n_workers]);
                for (0..n_workers) |wi| if (workers[wi].err) |e| return e;
            }

            if (@TypeOf(dr) != @TypeOf(null)) {
                if (dr) |d| {
                    if (snap.df_kept > snap.at or snap.df_kept > d.ring_size or snap.df_kept > d.c.sliding_window) return error.CorruptSnapshot;
                    const df_kept = snap.df_kept;
                    if (df_kept == 0) {
                        if (snap.df_bytes.len != 0) return error.CorruptSnapshot;
                    } else if (d.c.layers > 0) {
                        const df_row_elems: usize = @as(usize, d.c.n_kv) * d.c.head_dim;
                        const n_tensors: usize = @as(usize, d.c.layers) * 2;
                        const expected_df: usize = @intCast(dfBytesFor(d.c.layers, df_kept, df_row_elems));
                        if (snap.df_bytes.len != expected_df) return error.CorruptSnapshot;
                        const slot_elems = @as(usize, d.ring_size) * df_row_elems;
                        var runs: [256]kv_copy.Run = undefined;
                        var n_runs: usize = 0;
                        var start: usize = 0;
                        var off: usize = 0;
                        for (0..n_tensors) |t| {
                            const li = t >> 1;
                            const buf = if ((t & 1) != 0) d.vc[li] else d.kc[li];
                            const base = buf.slice(u16, @as(usize, d.allocated_slots) * slot_elems)[@as(usize, slot) * slot_elems ..][0..slot_elems];
                            const rp = ringPairMut(base, d.ring_size, df_row_elems, snap.at, df_kept);
                            for ([_][]u16{ rp.a, rp.b }) |part| if (part.len > 0) {
                                if (n_runs == runs.len) {
                                    kv_copy.restoreRuns(runs[0..n_runs], &.{}, snap.df_bytes[start..off]);
                                    n_runs = 0;
                                    start = off;
                                }
                                const bs = std.mem.sliceAsBytes(part);
                                runs[n_runs] = kv_copy.Run.fromSlice(bs);
                                n_runs += 1;
                                off += bs.len;
                            };
                        }
                        if (off != expected_df) return error.CorruptSnapshot;
                        if (n_runs > 0) kv_copy.restoreRuns(runs[0..n_runs], &.{}, snap.df_bytes[start..off]);
                    }
                }
            }

            @memcpy(dst_logits, snap.logits);
            st.streams[slot].pos = snap.at;
        }

        /// Encode a single chunk into a newly allocated slice. The input may wrap across `a ++ b`.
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
