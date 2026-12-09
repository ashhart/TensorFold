const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! Flash Next (Qwen4-35B-A3B) external DFlash2 drafter on CUDA: 5-layer GQA + dynamic convs + top-16 selector.
        const std = @import("std");
        const core = @import("core");
        const cuda = @import("cuda");
        const lanes = @import("lanes");
        const wt = @import("cuda_prompt_wt.zig").NS(S);
        const batch = @import("cuda_batch.zig").NS(S);
        const parts = @import("cuda_batch_state.zig").NS(S);
        const prompt = @import("cuda_prompt.zig").NS(S);
        const mtp = @import("cuda_mtp.zig").NS(S);
        const mtp_bytes = @import("cuda_mtp_bytes.zig").NS(S);
        const draw_batch = @import("cuda_draw_batch.zig").NS(S);
        const window_graph = @import("cuda_window_graph.zig").NS(S);
        const verify_mod = @import("cuda_dflash2_verify.zig").NS(S);
        const cfg = @import("cuda_dflash2_config.zig");
        const weights_mod = @import("cuda_dflash2_weights.zig");
        const ops = @import("cuda_dflash2_ops.zig");

        pub const config_mod = cfg;
        pub const weights = weights_mod;

        const absorb_rows: usize = 256;
        const max_chunks: usize = (cfg.window_size + cfg.block_size + 127) / 128; // 17
        const tap_row_bytes: usize = cfg.taps_n * cfg.hidden * 2; // 20,480 B
        const keep_window: usize = cfg.window_size + cfg.block_size; // 2056
        pub const max_timed_windows: usize = mtp.base_rows;
        pub const draft_prior = [_]f64{ 0.85, 0.80, 0.75, 0.70, 0.65, 0.60, 0.55 };

        fn nowMs(io: std.Io) f64 {
            return @as(f64, @floatFromInt(std.Io.Clock.awake.now(io).toNanoseconds())) / 1e6;
        }

        const scratch_fields = [_][]const u8{
            "ids",  "meta", "resid", "x",    "xc", "dyn", "q_raw",  "k_raw", "v_raw", "q",   "kb",  "vb",  "part",
            "attn", "y",    "yc",    "gate", "up", "act", "logits", "hid",   "tval",  "tid", "seq", "fcx", "hctx",
            "ck",   "cv",
        };

        fn scratchSizes() [scratch_fields.len]usize {
            const n = cfg.block_size;
            const d = cfg.draft_rows;
            const a = absorb_rows;
            const bf = 2;
            return .{
                n * 4,
                32,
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
            };
        }

        pub fn scratchBytes() u64 {
            var total: u64 = 0;
            for (scratchSizes()) |size| total += size;
            return total;
        }

        /// Fixed device bytes of the drafter weights + scratch + verify reduction helpers.
        pub fn fixedBytes() u64 {
            return weights_mod.Weights.deviceBytes() + scratchBytes() + mtp_bytes.split_bytes + draw_batch.bytes;
        }

        /// Per-stream DFlash2 KV ring + tap capture buffer bytes (constant in context length).
        pub fn laneBytes(chunk: usize) usize {
            const ring_bytes = cfg.layers_n * 2 * cfg.ring_size * cfg.kv_width * 2;
            const tap_rows = @max(chunk, cfg.block_size);
            return ring_bytes + tap_rows * tap_row_bytes;
        }

        const Scratch = struct {
            ids: cuda.DeviceBuffer,
            meta: cuda.DeviceBuffer,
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

            fn init(d: *const cuda.Driver) !Scratch {
                @setEvalBranchQuota(10_000);
                var s: Scratch = undefined;
                var made: usize = 0;
                errdefer inline for (@typeInfo(Scratch).@"struct".field_names, 0..) |name, i| if (i < made) @field(s, name).free();
                inline for (@typeInfo(Scratch).@"struct".field_names, scratchSizes()) |name, size| {
                    @field(s, name) = try cuda.DeviceBuffer.alloc(d, size);
                    made += 1;
                }
                return s;
            }

            fn deinit(s: *Scratch) void {
                inline for (@typeInfo(Scratch).@"struct".field_names) |name| @field(s, name).free();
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
            graph_part: u64 = 0,

            pub fn init(d: *const cuda.Driver, chunk: usize) !Lane {
                var l: Lane = undefined;
                l.from = 0;
                l.end = 0;
                l.graph_exec = null;
                l.graph_chunks = 0;
                l.graph_part = 0;
                l.taps_cap = @max(chunk, cfg.block_size);
                var made: usize = 0;
                errdefer for (0..made) |i| {
                    l.k[i].free();
                    l.v[i].free();
                };
                for (0..cfg.layers_n) |i| {
                    l.k[i] = try cuda.DeviceBuffer.alloc(d, cfg.ring_size * cfg.kv_width * 2);
                    errdefer l.k[i].free();
                    l.v[i] = try cuda.DeviceBuffer.alloc(d, cfg.ring_size * cfg.kv_width * 2);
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
                l.graph_part = 0;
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
        };

        /// Allocate verify-only target state and DFlash2 KV ring for one stream lane.
        pub fn openLane(gpa: std.mem.Allocator, e: *prompt.Engine, stream: cuda.Stream, cap: usize, draft_slot: *?mtp.Draft, dflash_slot: *?Lane) !void {
            draft_slot.* = try mtp.Draft.initVerifyOnly(gpa, e.driver, stream, cap, e.heads);
            dflash_slot.* = try Lane.init(e.driver, e.chunk);
        }

        pub const Drafter = struct {
            gpa: std.mem.Allocator,
            config: cfg.Config,
            loaded: weights_mod.Weights,
            kernels: ops.Kernels,
            scratch: Scratch,
            verify_ops: verify_mod.Verify,
            // Load-time measured costs for core/lanes depth & shared-round pricing.
            step_ms: f64 = 0,
            window_costs: [max_timed_windows]lanes.config.Cost = undefined,
            timed_windows: usize = 0,

            pub fn init(gpa: std.mem.Allocator, io: std.Io, driver: *const cuda.Driver, e: *const prompt.Engine, dir: []const u8) !*Drafter {
                if (wt.dims != cfg.hidden or wt.vocab != cfg.vocab or !e.table.dense or e.head_q.native == null) return error.UnsupportedDFlash2Target;
                const config = try cfg.readConfig(gpa, io, dir);
                var ck = try core.Checkpoint.openModel(gpa, io, dir);
                defer ck.close();
                defer ck.release();
                var loaded = try weights_mod.Weights.load(gpa, driver, &ck);
                errdefer loaded.deinit();
                var kernels = try ops.Kernels.load(driver);
                errdefer kernels.unload();
                var scratch = try Scratch.init(driver);
                errdefer scratch.deinit();
                var verify_ops = try verify_mod.Verify.init(gpa, driver);
                errdefer verify_ops.deinit(gpa);
                const self = try gpa.create(Drafter);
                self.* = .{
                    .gpa = gpa,
                    .config = config,
                    .loaded = loaded,
                    .kernels = kernels,
                    .scratch = scratch,
                    .verify_ops = verify_ops,
                };
                std.log.info("flashnext CUDA DFlash2: loaded {s} (block={d}, top_k={d}, taps={any}, weights={d:.1} MiB)", .{ dir, config.block, config.top_k, config.taps, @as(f64, @floatFromInt(weights_mod.Weights.deviceBytes())) / (1024.0 * 1024.0) });
                return self;
            }

            pub fn deinit(self: *Drafter) void {
                self.verify_ops.deinit(self.gpa);
                self.scratch.deinit();
                self.kernels.unload();
                self.loaded.deinit();
                self.gpa.destroy(self);
            }

            /// Model facts for a Flash Next CUDA engine serving with this DFlash2 drafter.
            pub fn facts(self: *const Drafter, exact_width: usize, batch_rows: usize, max_streams: u32) lanes.Model {
                return .{
                    .exact_width = @intCast(exact_width),
                    .first_copy_rows = cfg.block_size,
                    .gpu_tokens = false,
                    .mtp = true,
                    .speculate = true,
                    .speculate_early = false,
                    .fixed_draft_block = true,
                    .draft_prior = &draft_prior,
                    .window_costs = self.window_costs[0..self.timed_windows],
                    .mtp_step_ms = self.step_ms,
                    .drafts = cfg.draft_rows,
                    .draft_probabilities = false,
                    .streams_exact = true,
                    .hidden_rows = true,
                    .batch_rows = @intCast(batch_rows),
                    .max_streams = max_streams,
                    .draft_streams = false,
                };
            }

            fn linear(e: *const prompt.Engine, stream: cuda.Stream, w: cuda.qmmf.Weight, x: u64, out: u64, rows: usize) !void {
                const part = if (e.batch_s) |*bs| bs.native_part else 0;
                try e.batch_k.nativeMatmul(stream, x, w.k, rows, w, out, part, .bf16);
            }

            fn absorbRows(self: *const Drafter, e: *const prompt.Engine, stream: cuda.Stream, lane: *Lane, taps_ptr: u64, start: u64, rows: usize) !void {
                const s = &self.scratch;
                try linear(e, stream, self.loaded.fc.native.?, taps_ptr, s.fcx.ptr, rows);
                try ops.norm16(&self.kernels, stream, s.fcx.ptr, self.loaded.hidden_norm, s.hctx.ptr, rows, &self.config);
                for (self.loaded.layers, 0..) |layer, i| {
                    try linear(e, stream, layer.k_proj.native.?, s.hctx.ptr, s.ck.ptr, rows);
                    try linear(e, stream, layer.v_proj.native.?, s.hctx.ptr, s.cv.ptr, rows);
                    try ops.ctxKv(&self.kernels, stream, s.ck.ptr, s.cv.ptr, layer.k_norm, lane.k[i].ptr, lane.v[i].ptr, rows, start, &self.config);
                }
            }

            /// Absorb `rows` rows of target taps from `start` (prompts skip before `prompt_len - keep_window`).
            pub fn absorb(self: *const Drafter, e: *const prompt.Engine, stream: cuda.Stream, lane: *Lane, taps_ptr: u64, start: u64, rows: usize, prompt_len: u64, is_prompt: bool) !void {
                if (rows == 0) return;
                if (start < lane.end) return error.DraftContextGap;
                if (start > lane.end) lane.from = start;
                const end = start + rows;
                const keep_from = if (is_prompt) @max(start, prompt_len -| keep_window) else start;
                if (keep_from > lane.from and keep_from > lane.end) lane.from = keep_from;
                var pos = keep_from;
                while (pos < end) {
                    const n: usize = @intCast(@min(absorb_rows, end - pos));
                    const off = @as(usize, @intCast(pos - start)) * tap_row_bytes;
                    try self.absorbRows(e, stream, lane, taps_ptr + off, pos, n);
                    pos += n;
                }
                lane.end = end;
            }

            /// Prefill one prompt chunk `[at, stop)`: captures & absorbs taps when intersecting the trailing window.
            pub fn prefillChunk(self: *const Drafter, comptime Tri: type, tri: Tri, e: *prompt.Engine, stream: cuda.Stream, seq: *prompt.Seq, lane: *Lane, ids: []const u32, at: usize, stop: usize, marks: [parts.max_marks]parts.Mark) !void {
                if (stop <= at or stop - at > lane.taps_cap) return error.PromptTooLong;
                const last = stop == ids.len;
                const keep_from = ids.len -| keep_window;
                const want_taps = stop > keep_from;
                const hooks: batch.Hooks = .{
                    .logits = if (last) .last else .none,
                    .taps = if (want_taps) self.config.tapSpec(lane.taps.ptr) else .{},
                    .prompt = true,
                    .marks = marks,
                };
                try e.forward(Tri, tri, seq, ids[at..stop], hooks);
                if (want_taps) {
                    try self.absorb(e, stream, lane, lane.taps.ptr, @intCast(at), stop - at, @intCast(ids.len), true);
                } else {
                    lane.from = @intCast(stop);
                    lane.end = @intCast(stop);
                }
            }

            /// Prefill one chunk for a lane that may or may not have drafting enabled.
            pub fn prefillLane(self: *const Drafter, comptime Tri: type, tri: Tri, e: *prompt.Engine, stream: cuda.Stream, seq: *prompt.Seq, lane_opt: *?Lane, ids: []const u32, at: usize, stop: usize, marks: [parts.max_marks]parts.Mark, last: bool) !void {
                if (lane_opt.*) |*dl| return self.prefillChunk(Tri, tri, e, stream, seq, dl, ids, at, stop, marks);
                return e.forward(Tri, tri, seq, ids[at..stop], .{ .logits = if (last) .last else .none, .prompt = true, .marks = marks });
            }

            pub fn flushLate(e: *prompt.Engine, stream: cuda.Stream, seq: *prompt.Seq, d: *mtp.Draft) !void {
                return verify_mod.flushLate(e, stream, seq, d);
            }

            pub fn verify(self: *const Drafter, comptime Tri: type, tri: Tri, e: *prompt.Engine, stream: cuda.Stream, seq: *prompt.Seq, d: *mtp.Draft, lane: *Lane, ids: []const u32) !void {
                return verify_mod.verify(Tri, tri, e, stream, seq, d, self.config.tapSpec(lane.taps.ptr), ids);
            }

            pub fn verifyMany(self: *const Drafter, comptime Tri: type, tri: Tri, e: *prompt.Engine, stream: cuda.Stream, seqs: []const *prompt.Seq, ds: []const *mtp.Draft, lanes_in: []const *Lane, idss: []const []const u32, out: u64) !void {
                const taps_ptrs = try e.gpa.alloc(u64, lanes_in.len);
                defer e.gpa.free(taps_ptrs);
                for (lanes_in, taps_ptrs) |lane, *dst| dst.* = lane.taps.ptr;
                return verify_mod.verifyMany(Tri, tri, e, stream, seqs, ds, taps_ptrs, self.config.tapSpec(0), idss, out);
            }

            pub fn rollback(e: *prompt.Engine, st: cuda.Stream, seq: *prompt.Seq, d: *mtp.Draft, keep: usize) !void {
                return verify_mod.rollback(e, st, seq, d, keep);
            }

            pub fn draws(self: *const Drafter, stream: cuda.Stream, d: *mtp.Draft, sm: ?mtp.Sampling, masks: []const u32, out: []u32) !void {
                return self.verify_ops.draws(self.gpa, stream, d, sm, masks, out);
            }

            pub fn drawsMany(self: *const Drafter, stream: cuda.Stream, scores: u64, ds: []const *mtp.Draft, sms: []const ?mtp.Sampling, masks: []const []const u32, outs: []const []u32) !void {
                return self.verify_ops.drawsMany(self.gpa, stream, scores, ds, sms, masks, outs);
            }

            /// Graph-capturable body of the 5-layer block-8 draft pass, target lm_head, and top-16 selector walk.
            fn encodeBlockBody(self: *const Drafter, e: *const prompt.Engine, stream: cuda.Stream, lane: *const Lane, chunk_count: u32) !void {
                const s = &self.scratch;
                try ops.embed(&self.kernels, stream, s.ids.ptr, e.table.w.ptr, s.resid.ptr, cfg.block_size);
                const a: ops.AttendArgs = .{
                    .rows = cfg.block_size,
                    .window = cfg.window_size,
                    .ring = cfg.ring_size,
                    .chunks = chunk_count,
                    .scale = 1.0 / @sqrt(128.0),
                };
                for (self.loaded.layers, 0..) |layer, i| {
                    try ops.norm(&self.kernels, stream, s.resid.ptr, s.yc.ptr, layer.in_norm, s.x.ptr, cfg.block_size, i > 0, &self.config);
                    try linear(e, stream, layer.attn_conv.proj.native.?, s.x.ptr, s.dyn.ptr, cfg.block_size);
                    try ops.conv(&self.kernels, stream, s.x.ptr, s.dyn.ptr, layer.attn_conv.base, s.xc.ptr, cfg.block_size, 0);
                    try linear(e, stream, layer.q_proj.native.?, s.xc.ptr, s.q_raw.ptr, cfg.block_size);
                    try linear(e, stream, layer.k_proj.native.?, s.xc.ptr, s.k_raw.ptr, cfg.block_size);
                    try linear(e, stream, layer.v_proj.native.?, s.xc.ptr, s.v_raw.ptr, cfg.block_size);
                    try ops.blockQkv(&self.kernels, stream, s.q_raw.ptr, s.k_raw.ptr, s.v_raw.ptr, layer.q_norm, layer.k_norm, s.meta.ptr, s.q.ptr, s.kb.ptr, s.vb.ptr, &self.config);
                    try ops.attend(&self.kernels, stream, s.q.ptr, s.kb.ptr, s.vb.ptr, lane.k[i].ptr, lane.v[i].ptr, s.meta.ptr, s.part.ptr, s.attn.ptr, a);
                    try linear(e, stream, layer.o_proj.native.?, s.attn.ptr, s.y.ptr, cfg.block_size);
                    try ops.conv(&self.kernels, stream, s.y.ptr, s.dyn.ptr, layer.attn_conv.base, s.yc.ptr, cfg.block_size, 1);
                    try ops.norm(&self.kernels, stream, s.resid.ptr, s.yc.ptr, layer.post_norm, s.x.ptr, cfg.block_size, true, &self.config);
                    try linear(e, stream, layer.mlp_conv.proj.native.?, s.x.ptr, s.dyn.ptr, cfg.block_size);
                    try ops.conv(&self.kernels, stream, s.x.ptr, s.dyn.ptr, layer.mlp_conv.base, s.xc.ptr, cfg.block_size, 0);
                    try linear(e, stream, layer.gate_proj.native.?, s.xc.ptr, s.gate.ptr, cfg.block_size);
                    try linear(e, stream, layer.up_proj.native.?, s.xc.ptr, s.up.ptr, cfg.block_size);
                    try ops.silu(&self.kernels, stream, s.gate.ptr, s.up.ptr, s.act.ptr, cfg.block_size * cfg.intermediate);
                    try linear(e, stream, layer.down_proj.native.?, s.act.ptr, s.y.ptr, cfg.block_size);
                    try ops.conv(&self.kernels, stream, s.y.ptr, s.dyn.ptr, layer.mlp_conv.base, s.yc.ptr, cfg.block_size, 1);
                }
                try ops.norm(&self.kernels, stream, s.resid.ptr, s.yc.ptr, self.loaded.norm, s.x.ptr, cfg.block_size, true, &self.config);
                const x_draft = s.x.ptr + cfg.hidden * 2;
                try linear(e, stream, e.head_q.native.?, x_draft, s.logits.ptr, cfg.draft_rows);
                try linear(e, stream, self.loaded.hidden_proj.native.?, x_draft, s.hid.ptr, cfg.draft_rows);
                try ops.topk(&self.kernels, stream, s.logits.ptr, s.tval.ptr, s.tid.ptr, cfg.draft_rows);
                try ops.walk(&self.kernels, stream, s.tval.ptr, s.tid.ptr, s.hid.ptr, self.loaded.pred_cb, self.loaded.succ_cb, s.seq.ptr, &self.config);
            }

            /// Run the 5-layer block-8 DFlash2 draft pass, target lm_head, and selector walk (graphed per lane).
            fn encodeBlock(self: *const Drafter, e: *const prompt.Engine, stream: cuda.Stream, lane: *Lane, pending: u32, anchor: u64) !void {
                if (anchor > std.math.maxInt(u32) - cfg.block_size or lane.from > anchor) return error.DraftContextGap;
                const s = &self.scratch;
                var ids: [cfg.block_size]u32 = @splat(self.config.mask);
                ids[0] = pending;
                const lo = @max(lane.from, (anchor + 1) -| cfg.window_size);
                const retained: u32 = @intCast(anchor - lo);
                const keys: u32 = retained + @as(u32, cfg.block_size);
                const chunk_count = try ops.chunks(keys);
                const meta: ops.DraftMeta = .{
                    .anchor = @intCast(anchor),
                    .from = @intCast(lane.from),
                    .lo = @intCast(lo),
                    .retained = retained,
                    .keys = keys,
                };
                try s.ids.uploadAsync(0, std.mem.sliceAsBytes(&ids), stream.handle);
                try s.seq.uploadAsync(0, std.mem.asBytes(&pending), stream.handle);
                try s.meta.uploadAsync(0, std.mem.asBytes(&meta), stream.handle);
                if (!window_graph.enabled()) return self.encodeBlockBody(e, stream, lane, chunk_count);
                const part = if (e.batch_s) |*bs| bs.native_part else 0;
                if (lane.graph_exec == null or lane.graph_chunks != chunk_count or lane.graph_part != part) {
                    lane.clearGraph();
                    try cuda.graph.beginCapture(stream, .thread_local);
                    self.encodeBlockBody(e, stream, lane, chunk_count) catch |err| {
                        if (cuda.graph.endCapture(stream)) |g| {
                            var discarded = g;
                            discarded.deinit();
                        } else |_| {}
                        return err;
                    };
                    var graph = try cuda.graph.endCapture(stream);
                    defer graph.deinit();
                    lane.graph_exec = try graph.instantiate();
                    errdefer lane.clearGraph();
                    try lane.graph_exec.?.upload(stream);
                    lane.graph_chunks = chunk_count;
                    lane.graph_part = part;
                }
                try lane.graph_exec.?.launchOn(stream);
            }

            /// Load-time warmup and timing of block-8 draft + absorb + verify widths for core/lanes depth pricing.
            pub fn warm(self: *Drafter, comptime Tri: type, tri: Tri, e: *prompt.Engine, stream: cuda.Stream) !void {
                const prompt_len: usize = 96;
                const timed = @min(mtp.window(), max_timed_windows);
                const cap: usize = 256;
                var seq = try e.newSeq(cap);
                defer seq.deinit(self.gpa);
                var d = try mtp.Draft.initVerifyOnly(self.gpa, e.driver, stream, cap, e.heads);
                defer d.deinit();
                var lane = try Lane.init(e.driver, e.chunk);
                defer lane.deinit();
                defer {
                    stream.synchronize() catch {};
                    e.graphs.clear(e.gpa);
                    e.round_graph.clear();
                }
                var prompt_ids: [prompt_len]u32 = undefined;
                for (&prompt_ids, 0..) |*t, i| t.* = @intCast(1000 + (i * 7919) % 200_000);
                try self.prefillChunk(Tri, tri, e, stream, &seq, &lane, &prompt_ids, 0, prompt_len, .{ .{}, .{} });
                try stream.synchronize();

                var chain: mtp.Chain = .{};
                var block_ms: f64 = std.math.inf(f64);
                for (0..4) |run| {
                    const t0 = nowMs(e.io);
                    try self.draft(e, stream, &lane, 1000, prompt_len + 1, cfg.draft_rows, &chain);
                    const dt = nowMs(e.io) - t0;
                    if (run > 0) block_ms = @min(block_ms, dt);
                }
                var absorb_ms: f64 = std.math.inf(f64);
                for (0..4) |run| {
                    const t0 = nowMs(e.io);
                    try self.absorbRows(e, stream, &lane, lane.taps.ptr, prompt_len, 4);
                    try stream.synchronize();
                    const dt = nowMs(e.io) - t0;
                    if (run > 0) absorb_ms = @min(absorb_ms, dt);
                }
                self.step_ms = (block_ms + absorb_ms) / @as(f64, @floatFromInt(cfg.draft_rows));

                var probe_ids: [max_timed_windows]u32 = undefined;
                for (&probe_ids, 0..) |*t, i| t.* = @intCast(2000 + i * 13);
                var sampled: [max_timed_windows]u32 = undefined;
                for (0..timed) |wi| {
                    const w = wi + 1;
                    var best_ms: f64 = std.math.inf(f64);
                    for (0..4) |run| {
                        const t0 = nowMs(e.io);
                        try self.verify(Tri, tri, e, stream, &seq, &d, &lane, probe_ids[0..w]);
                        try self.draws(stream, &d, null, &.{}, sampled[0..w]);
                        const dt = nowMs(e.io) - t0;
                        try Drafter.rollback(e, stream, &seq, &d, 1);
                        if (run > 0) best_ms = @min(best_ms, dt);
                    }
                    self.window_costs[wi] = .{ .width = @intCast(w), .ms = best_ms };
                }
                self.timed_windows = timed;
                const c1 = self.window_costs[0].ms;
                const c2 = if (timed >= 2) self.window_costs[1].ms else c1;
                const c4 = if (timed >= 4) self.window_costs[3].ms else c2;
                const c8 = if (timed >= 8) self.window_costs[7].ms else c4;
                const c16 = if (timed >= 16) self.window_costs[15].ms else c8;
                std.log.info("flashnext CUDA DFlash2: timed block={d:.2}ms absorb4={d:.2}ms (step={d:.3}ms); verify+draw 1={d:.2} 2={d:.2} 4={d:.2} 8={d:.2} 16={d:.2}ms", .{ block_ms, absorb_ms, self.step_ms, c1, c2, c4, c8, c16 });
            }

            /// Draft up to `count` tokens (at most 7) into `out` at `position` with anchor `pending`.
            pub fn draft(self: *const Drafter, e: *const prompt.Engine, stream: cuda.Stream, lane: *Lane, pending: u32, position: u64, count: usize, out: *mtp.Chain) !void {
                out.n = 0;
                const depth = @min(count, cfg.draft_rows);
                if (depth == 0 or position == 0) return;
                const anchor = position - 1;
                if (lane.end != anchor) return error.DraftContextGap;
                if (pending >= cfg.vocab) return error.DraftToken;
                try self.encodeBlock(e, stream, lane, pending, anchor);
                try stream.synchronize();
                var seq: [cfg.block_size]u32 = undefined;
                try self.scratch.seq.download(0, std.mem.sliceAsBytes(&seq));
                for (0..depth) |j| {
                    const tok = seq[1 + j];
                    if (tok >= cfg.vocab) break;
                    out.tokens[out.n] = tok;
                    out.probs[out.n] = draft_prior[j];
                    out.n += 1;
                }
            }

            /// Service a batch of lane draft requests: rollback kept prefix, absorb kept taps, and run block-8 draft.
            pub fn draftRequests(self: *const Drafter, owner: anytype, requests: []const lanes.backend.DraftRequest) !void {
                for (requests) |r| {
                    if (r.lanes != null) return error.TreesNotBuilt;
                    const l = try owner.lane(r.stream);
                    const d = if (l.draft) |*x| x else return error.NoDraftHead;
                    const dl = if (l.dflash) |*x| x else return error.NoDraftHead;
                    if (r.rows) |path| try Drafter.rollback(owner.engine, owner.stream, &l.seq, d, path.len) else {
                        if (d.open) try Drafter.rollback(owner.engine, owner.stream, &l.seq, d, d.rows);
                    }
                    if (r.position != l.seq.fed + 1) return error.PositionMismatch;
                    const pending: u32 = if (r.rows) |path| blk: {
                        for (path, 0..) |row, i| if (row != i) return error.TreesNotBuilt;
                        if (r.follow.len < path.len) return error.PositionMismatch;
                        try self.absorb(owner.engine, owner.stream, dl, dl.taps.ptr, @intCast(d.fed0), path.len, 0, false);
                        break :blk r.follow[path.len - 1];
                    } else owner.value(r.first orelse return error.NoFirstToken);
                    const count = @min(@min(r.depth, cfg.draft_rows), l.seq.cap - l.seq.fed - 1);
                    try self.draft(owner.engine, owner.stream, dl, pending, r.position, count, &l.chain);
                }
            }
        };

        test "Flash Next DFlash2 stream and scratch accounting" {
            _ = cfg;
            _ = weights_mod;
            _ = ops;
            _ = verify_mod;
            try std.testing.expectEqual(@as(usize, 2176), cfg.ring_size);
            try std.testing.expectEqual(@as(usize, 17), max_chunks);
            // 5 layers * 2 (K,V) * 2176 * 256 * 2 B = 11,141,120 B (~10.63 MiB) + 512 * 20,480 B (~10.0 MiB)
            try std.testing.expectEqual(@as(usize, 11_141_120 + 512 * 20_480), laneBytes(512));
            var expected: u64 = 0;
            for (scratchSizes()) |size| expected += size;
            try std.testing.expectEqual(expected, scratchBytes());
        }
    };
}
