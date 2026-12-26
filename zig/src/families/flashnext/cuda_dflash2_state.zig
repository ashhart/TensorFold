const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! Scratch and per-stream KV ring/tap state for Flash Next's external DFlash2 CUDA drafter.
        const std = @import("std");
        const cuda = @import("cuda");
        const mtp = @import("cuda_mtp.zig").NS(S);
        const mtp_bytes = @import("cuda_mtp_bytes.zig").NS(S);
        const draw_batch = @import("cuda_draw_batch.zig").NS(S);
        const window_graph = @import("cuda_window_graph.zig").NS(S);
        const cfg = @import("cuda_dflash2_config.zig");
        const ops = @import("cuda_dflash2_ops.zig");
        const weights_mod = @import("cuda_dflash2_weights.zig");

        pub const absorb_rows: usize = 256;
        pub const max_chunks: usize = (cfg.window_size + cfg.block_size + 127) / 128; // 17
        pub const tap_row_bytes: usize = cfg.taps_n * cfg.hidden * 2; // 20,480 B
        pub const layer_ring_bytes: usize = cfg.ring_size * cfg.kv_width * 2;

        const scratch_fields = [_][]const u8{
            "ids",  "meta",    "sample",          "resid",            "x",   "xc",  "dyn",    "q_raw",   "k_raw", "v_raw", "q",   "kb",  "vb",   "part",
            "attn", "y",       "yc",              "gate",             "up",  "act", "logits", "hid",     "tval",  "tid",   "seq", "fcx", "hctx", "ck",
            "cv",   "taps_in", "absorb_rows_dev", "absorb_rings_dev", "tpv", "tpi", "tpnf",   "inv_pow",
        };

        pub fn scratchSizes() [scratch_fields.len]usize {
            const n = cfg.block_size;
            const d = cfg.draft_rows;
            const a = absorb_rows;
            const bf = 2;
            return .{
                n * 4,
                32,
                @sizeOf(ops.SampleParam),
                n * cfg.hidden * 4,
                n * cfg.hidden * bf,
                n * cfg.hidden * bf,
                n * cfg.dyn_width * bf,
                n * cfg.query_width * bf,
                n * cfg.kv_width * bf,
                n * cfg.kv_width * bf,
                n * cfg.query_width * bf,
                n * cfg.kv_width * bf,
                n * cfg.kv_width * bf,
                n * cfg.q_heads * max_chunks * 132 * 4,
                n * cfg.query_width * bf,
                n * cfg.hidden * bf,
                n * cfg.hidden * bf,
                n * cfg.intermediate * bf,
                n * cfg.intermediate * bf,
                n * cfg.intermediate * bf,
                d * cfg.vocab * bf,
                d * cfg.rank * bf,
                d * cfg.top_k * 4,
                d * cfg.top_k * 4,
                n * 4,
                a * cfg.hidden * bf,
                a * cfg.hidden * bf,
                a * cfg.kv_width * bf,
                a * cfg.kv_width * bf,
                a * tap_row_bytes,
                a * @sizeOf(ops.AbsorbRow),
                ops.max_absorb_lanes * @sizeOf(ops.AbsorbRings),
                d * ops.topk_splits * cfg.top_k * 4,
                d * ops.topk_splits * cfg.top_k * 4,
                d * ops.topk_splits * 4,
                64 * 8,
            };
        }

        /// The allocation size for a named DFlash2 scratch buffer.
        pub fn scratchSize(comptime name: []const u8) usize {
            inline for (scratch_fields, 0..) |field, i| {
                if (comptime std.mem.eql(u8, field, name)) return scratchSizes()[i];
            }
            @compileError("unknown Flash Next DFlash2 scratch field");
        }

        /// Absorption workspace used by the key and value projections.
        pub fn absorptionScratchBytes() usize {
            return scratchSize("ck") + scratchSize("cv");
        }

        pub fn scratchBytes() u64 {
            var total: u64 = 0;
            for (scratchSizes()) |size| total += size;
            return total;
        }

        /// Worst-case qmmf slice-reduction scratch on non-cluster SMs (sm_80/86/89: fc at rows < fused_rows, sk = 8).
        pub fn qmmPartBytes() usize {
            return 8 * (absorb_rows - 1) * cfg.hidden * 4;
        }

        /// Fixed device bytes of the drafter weights + scratch + non-cluster qmmf reduction + verify reduction helpers.
        pub fn fixedBytes() u64 {
            return weights_mod.Weights.deviceBytes() + scratchBytes() + qmmPartBytes() + mtp_bytes.split_bytes + draw_batch.bytes;
        }

        /// Per-stream DFlash2 sliding-window KV ring bytes across all 5 layers (K + V).
        pub fn ringBytes() usize {
            return cfg.layers_n * 2 * layer_ring_bytes;
        }

        /// Tap staging rows per stream: covers prompt chunks, block-8 draft, and full verify/copy windows.
        pub fn tapRows(chunk: usize) usize {
            return @max(chunk, @max(mtp.bufferRows(), cfg.block_size));
        }

        /// Per-stream DFlash2 KV ring + tap capture buffer bytes (constant in context length).
        pub fn laneBytes(chunk: usize) usize {
            return ringBytes() + tapRows(chunk) * tap_row_bytes;
        }

        pub const Scratch = struct {
            ids: cuda.DeviceBuffer,
            meta: cuda.DeviceBuffer,
            sample: cuda.DeviceBuffer,
            resid: cuda.DeviceBuffer,
            x: cuda.DeviceBuffer,
            xc: cuda.DeviceBuffer,
            dyn: cuda.DeviceBuffer,
            q_raw: cuda.DeviceBuffer,
            k_raw: cuda.DeviceBuffer,
            v_raw: cuda.DeviceBuffer,
            q: cuda.DeviceBuffer,
            kb: cuda.DeviceBuffer,
            vb: cuda.DeviceBuffer,
            part: cuda.DeviceBuffer,
            attn: cuda.DeviceBuffer,
            y: cuda.DeviceBuffer,
            yc: cuda.DeviceBuffer,
            gate: cuda.DeviceBuffer,
            up: cuda.DeviceBuffer,
            act: cuda.DeviceBuffer,
            logits: cuda.DeviceBuffer,
            hid: cuda.DeviceBuffer,
            tval: cuda.DeviceBuffer,
            tid: cuda.DeviceBuffer,
            seq: cuda.DeviceBuffer,
            fcx: cuda.DeviceBuffer,
            hctx: cuda.DeviceBuffer,
            ck: cuda.DeviceBuffer,
            cv: cuda.DeviceBuffer,
            taps_in: cuda.DeviceBuffer,
            absorb_rows_dev: cuda.DeviceBuffer,
            absorb_rings_dev: cuda.DeviceBuffer,
            tpv: cuda.DeviceBuffer,
            tpi: cuda.DeviceBuffer,
            tpnf: cuda.DeviceBuffer,
            inv_pow: cuda.DeviceBuffer,
            qmm_part: cuda.DeviceBuffer,

            pub fn init(d: *const cuda.Driver, need_qmm_part: bool) !Scratch {
                @setEvalBranchQuota(10_000);
                var s: Scratch = undefined;
                var made: usize = 0;
                errdefer inline for (scratch_fields, 0..) |name, i| if (i < made) @field(s, name).free();
                inline for (scratch_fields, scratchSizes()) |name, size| {
                    @field(s, name) = try cuda.DeviceBuffer.alloc(d, size);
                    made += 1;
                }
                s.qmm_part = if (need_qmm_part) try cuda.DeviceBuffer.alloc(d, qmmPartBytes()) else .{ .d = d, .ptr = 0, .len = 0, .borrowed = true };
                return s;
            }

            pub fn deinit(s: *Scratch) void {
                s.qmm_part.free();
                inline for (scratch_fields) |name| @field(s, name).free();
                s.* = undefined;
            }
        };

        /// Per-stream DFlash2 sliding-window KV ring + tap staging buffer + cached block-8 CUDA graph.
        pub const Lane = struct {
            k: [cfg.layers_n]cuda.DeviceBuffer,
            v: [cfg.layers_n]cuda.DeviceBuffer,
            taps: cuda.DeviceBuffer,
            taps_cap: usize,
            from: u64 = 0,
            end: u64 = 0,
            graph_exec: ?cuda.graph.Exec = null,
            graph_chunks: u32 = 0,

            pub fn init(d: *const cuda.Driver, chunk: usize) !Lane {
                var l: Lane = undefined;
                l.from = 0;
                l.end = 0;
                l.graph_exec = null;
                l.graph_chunks = 0;
                l.taps_cap = tapRows(chunk);
                var made: usize = 0;
                errdefer for (0..made) |i| {
                    l.k[i].free();
                    l.v[i].free();
                };
                for (0..cfg.layers_n) |i| {
                    l.k[i] = try cuda.DeviceBuffer.alloc(d, layer_ring_bytes);
                    errdefer l.k[i].free();
                    l.v[i] = try cuda.DeviceBuffer.alloc(d, layer_ring_bytes);
                    errdefer l.v[i].free();
                    made += 1;
                }
                l.taps = try cuda.DeviceBuffer.alloc(d, l.taps_cap * tap_row_bytes);
                return l;
            }

            pub fn clearGraph(l: *Lane) void {
                if (l.graph_exec) |*g| g.deinit();
                l.graph_exec = null;
                l.graph_chunks = 0;
            }

            pub fn deinit(l: *Lane) void {
                l.clearGraph();
                l.taps.free();
                for (0..cfg.layers_n) |i| {
                    l.k[i].free();
                    l.v[i].free();
                }
                l.* = undefined;
            }

            pub fn resetAt(l: *Lane, pos: u64) void {
                l.from = pos;
                l.end = pos;
            }

            /// Copy all 5 DFlash2 K/V rings into `dst` (ringBytes()) on `stream`.
            pub fn saveRings(l: *const Lane, stream: cuda.Stream, dst: u64) !void {
                var off: u64 = 0;
                for (0..cfg.layers_n) |i| {
                    try stream.d.check(stream.d.api.cuMemcpyDtoDAsync_v2(dst + off, l.k[i].ptr, layer_ring_bytes, stream.handle), "cuMemcpyDtoDAsync");
                    off += layer_ring_bytes;
                    try stream.d.check(stream.d.api.cuMemcpyDtoDAsync_v2(dst + off, l.v[i].ptr, layer_ring_bytes, stream.handle), "cuMemcpyDtoDAsync");
                    off += layer_ring_bytes;
                }
            }

            /// Restore all 5 DFlash2 K/V rings from `src` (ringBytes()) and set `[from, end)`.
            pub fn restoreRings(l: *Lane, stream: cuda.Stream, src: u64, from: u64, end: u64) !void {
                var off: u64 = 0;
                for (0..cfg.layers_n) |i| {
                    try stream.d.check(stream.d.api.cuMemcpyDtoDAsync_v2(l.k[i].ptr, src + off, layer_ring_bytes, stream.handle), "cuMemcpyDtoDAsync");
                    off += layer_ring_bytes;
                    try stream.d.check(stream.d.api.cuMemcpyDtoDAsync_v2(l.v[i].ptr, src + off, layer_ring_bytes, stream.handle), "cuMemcpyDtoDAsync");
                    off += layer_ring_bytes;
                }
                l.from = from;
                l.end = end;
            }
        };

        pub const absorb_max_graphs: usize = 64;
        pub const AbsorbKey = struct { rows: u32, batch: bool = false, moving: u64 = 0 };
        pub const AbsorbGraphs = window_graph.CacheBounded(AbsorbKey, absorb_max_graphs);

        /// Hash the moving pointers and start offset for a single-lane absorb graph key.
        pub fn absorbMoving(taps_ptr: u64, lane: *const Lane, start: u64) u64 {
            var h = std.hash.Wyhash.init(0);
            h.update(std.mem.asBytes(&taps_ptr));
            h.update(std.mem.asBytes(&start));
            for (0..cfg.layers_n) |i| {
                h.update(std.mem.asBytes(&lane.k[i].ptr));
                h.update(std.mem.asBytes(&lane.v[i].ptr));
            }
            return h.final();
        }

        /// Collects per-lane kept tap rows and ring pointers for one batched DFlash2 absorb launch.
        pub const AbsorbBatch = struct {
            arows: [absorb_rows]ops.AbsorbRow = undefined,
            arings: [ops.max_absorb_lanes]ops.AbsorbRings = undefined,
            lanes: [ops.max_absorb_lanes]*Lane = undefined,
            ends: [ops.max_absorb_lanes]u64 = undefined,
            n_rows: usize = 0,
            n_lanes: usize = 0,
            ok: bool = true,

            pub fn add(b: *AbsorbBatch, dl: *Lane, fed0: usize, keep_n: usize) !void {
                const want_end: u64 = @intCast(fed0 + keep_n);
                if (dl.end > want_end) return error.DraftContextGap;
                if (dl.end == want_end) return;
                const start: u64 = if (dl.end > fed0) dl.end else @intCast(fed0);
                const done: usize = if (dl.end > fed0) @intCast(dl.end - fed0) else 0;
                const count: usize = keep_n - done;
                if (start > dl.end) dl.from = start;
                if (b.n_rows + count > absorb_rows) {
                    b.ok = false;
                    return;
                }
                var rg: ops.AbsorbRings = .{};
                for (0..cfg.layers_n) |li| {
                    rg.k[li] = dl.k[li].ptr;
                    rg.v[li] = dl.v[li].ptr;
                }
                b.arings[b.n_lanes] = rg;
                b.lanes[b.n_lanes] = dl;
                b.ends[b.n_lanes] = want_end;
                for (0..count) |j| {
                    b.arows[b.n_rows] = .{ .tap_src = dl.taps.ptr + (done + j) * tap_row_bytes, .lane = @intCast(b.n_lanes), .pos = @intCast(start + j) };
                    b.n_rows += 1;
                }
                b.n_lanes += 1;
            }

            pub fn commit(b: *const AbsorbBatch) void {
                for (b.lanes[0..b.n_lanes], b.ends[0..b.n_lanes]) |dl, end| dl.end = end;
            }
        };

        /// Launch grouped QMMF projections when eligible, falling back to per-weight linear launches.
        pub fn linearGroup(drafter: anytype, e: anytype, stream: cuda.Stream, ws: []const cuda.qmmf.Weight, x: u64, outs: []const u64, rows: usize) !void {
            if (e.batch_k.native_group) |ng| if (cuda.qmmf_group.plan(e.batch_k.native_lane, ws, outs, rows)) |sh| {
                return ng.launch(stream, x, rows, ws[0].k, sh, e.batch_k.native_lane.pdl);
            };
            for (ws, outs) |w, o| try drafter.linear(e, stream, w, x, o, rows);
        }

        /// Execute or graph-replay single-lane (`lane != null`) or batched (`lane == null`) DFlash2 absorb.
        pub fn runAbsorb(drafter: anytype, e: anytype, stream: cuda.Stream, lane: ?*const Lane, taps_ptr: u64, start: u64, rows: usize, graphed: bool) !void {
            const Pass = struct {
                drafter: @TypeOf(drafter),
                e: @TypeOf(e),
                stream: cuda.Stream,
                lane: ?*const Lane,
                taps_ptr: u64,
                start: u64,
                rows: usize,
                pub fn run(p: @This()) !void {
                    const s = &p.drafter.scratch;
                    if (p.lane == null) try ops.gatherTaps(&p.drafter.kernels, p.stream, s.absorb_rows_dev.ptr, p.rows, s.taps_in.ptr);
                    try p.drafter.linear(p.e, p.stream, p.drafter.loaded.fc.native.?, if (p.lane == null) s.taps_in.ptr else p.taps_ptr, s.fcx.ptr, p.rows);
                    try ops.norm16(&p.drafter.kernels, p.stream, s.fcx.ptr, p.drafter.loaded.hidden_norm, s.hctx.ptr, p.rows, &p.drafter.config);
                    for (p.drafter.loaded.layers, 0..) |layer, i| {
                        try linearGroup(p.drafter, p.e, p.stream, &.{ layer.k_proj.native.?, layer.v_proj.native.? }, s.hctx.ptr, &.{ s.ck.ptr, s.cv.ptr }, p.rows);
                        if (p.lane) |ln| {
                            try ops.ctxKv(&p.drafter.kernels, p.stream, s.ck.ptr, s.cv.ptr, layer.k_norm, s.inv_pow.ptr, ln.k[i].ptr, ln.v[i].ptr, p.rows, p.start, &p.drafter.config);
                        } else {
                            try ops.ctxKvBatch(&p.drafter.kernels, p.stream, s.ck.ptr, s.cv.ptr, layer.k_norm, s.absorb_rows_dev.ptr, s.absorb_rings_dev.ptr, p.rows, i, &p.drafter.config);
                        }
                    }
                }
            };
            const pass: Pass = .{ .drafter = drafter, .e = e, .stream = stream, .lane = lane, .taps_ptr = taps_ptr, .start = start, .rows = rows };
            if (!graphed) return pass.run();
            const key: AbsorbKey = if (lane) |ln| .{ .rows = @intCast(rows), .batch = false, .moving = absorbMoving(taps_ptr, ln, start) } else .{ .rows = @intCast(rows), .batch = true };
            try drafter.absorb_graphs.run(drafter.gpa, stream, key, pass);
        }
    };
}
