const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! Flash Next's MTP drafts on CUDA (Python qwen4_exp/cuda/mtp.py).

        const std = @import("std");
        const cuda = @import("cuda");
        const lanes = @import("lanes");
        const wt = @import("cuda_prompt_wt.zig").NS(S);
        const load = @import("cuda_prompt_load.zig").NS(S);
        const batch = @import("cuda_batch.zig").NS(S);
        const prompt = @import("cuda_prompt.zig").NS(S);
        const gdn = @import("cuda_gdn.zig").NS(S);
        const engine_widths = @import("cuda_widths.zig").NS(S);
        const mtp_bytes = @import("cuda_mtp_bytes.zig").NS(S);

        const dims = wt.dims;
        const streams = wt.streams;
        const wide = wt.wide;
        const vocab = wt.vocab;
        const eps = wt.eps;
        const layers_n = wt.layers_n;
        const linear_n = wt.linear_n;
        const state_n = wt.state_n;
        const out_sk = wt.out_sk;
        const kv_heads = wt.kv_heads;
        const head_dim = wt.head_dim;
        const index_dim = wt.index_dim;
        const ple_tail_n = wt.ple_tail_n;
        const Q4 = wt.Q4;
        const HcW = wt.HcW;

        pub const Sampling = lanes.sampling.Sampling;

        /// Drafts an MTP chain holds at most beside its pending token.
        pub const max_chain: usize = 15;
        /// Preserve the existing recipe unless an explicit depth is selected.
        pub const default_depth: usize = 6;
        /// A greedy stream's chain at most (TF_FLASHNEXT_DRAFTS_GREEDY).
        pub const default_depth_greedy: usize = 8;

        /// A drafted stream's first token is sent before its first drafts are asked (core/lanes/open_first.zig).
        pub fn firstEarly() bool {
            // the startup check refused every malformed value already, so a plain default stands here
            return @import("sys").environment.read(bool, "TF_FLASHNEXT_FIRST_EARLY", true) catch true;
        }

        /// The chain a stream drafts at most: `greedy` for greedy streams (no sampling or temperature 0), else `depth`.
        pub fn depthFor(sm: ?Sampling, depth: usize, greedy: usize) usize {
            return if (isSampled(sm)) depth else greedy;
        }
        /// The chain's stop rule (Stop): the running product of the drafts' probabilities.
        pub const default_confidence: f64 = -0.4;

        /// TF_FLASHNEXT_CONFIDENCE: a later draft only at or above c, or while p >= -c.
        pub const Stop = struct {
            c: f64,
            product: f64 = 1.0,

            /// Whether draft j (0-based) with probability `p` is proposed, and whether the chain may go on.
            pub fn take(s: *Stop, j: usize, p: f64) struct { propose: bool, more: bool } {
                if (s.c > 0) {
                    const low = p < s.c;
                    if (low and j > 0) return .{ .propose = false, .more = false };
                    return .{ .propose = true, .more = !low };
                }
                if (s.c < 0) {
                    s.product *= p;
                    // below the line it ends the chain: no later product can reach it again
                    if (s.product < -s.c) return .{ .propose = j == 0, .more = false };
                }
                return .{ .propose = true, .more = true };
            }
        };

        test "the stop rule: per draft above zero, the running product below it, every draft at zero" {
            var per: Stop = .{ .c = 0.6 };
            try std.testing.expect(per.take(0, 0.5).propose and !per.take(0, 0.5).more);
            try std.testing.expect(!per.take(1, 0.5).propose);
            var prod: Stop = .{ .c = -0.4 };
            try std.testing.expect(prod.take(0, 0.8).more); // 0.8
            try std.testing.expect(prod.take(1, 0.6).more); // 0.48
            const t = prod.take(2, 0.8); // 0.384: below 0.4
            try std.testing.expect(!t.propose and !t.more);
            var all: Stop = .{ .c = 0 };
            try std.testing.expect(all.take(5, 0.01).propose and all.take(6, 0.01).more);
        }
        /// A verify window's rows at most: a window's rows are the pending-row log's, and that log holds this many.
        pub const max_rows: usize = batch.late_rows;
        /// The verify window's rows a load serves before the boot check proves more: the width the engine ships.
        pub const base_rows: usize = 32;
        /// The rows a load's window buffers hold: `max_rows` for a load whose boot check runs, else `base_rows`.
        pub var buffer_rows: usize = base_rows;
        /// The window a load serves: the boot check's largest row-exact width past `base_rows`, else `base_rows`.
        pub var served_rows: usize = base_rows;

        pub fn window() usize {
            return served_rows;
        }

        pub fn bufferRows() usize {
            return buffer_rows;
        }

        /// The rows a load's window buffers hold: the pending-row log's `max_rows` only when its boot check runs.
        pub fn bufferWidth(check_runs: bool) usize {
            return if (check_runs) max_rows else base_rows;
        }

        /// Sizes every window buffer a load makes from here on, the check's own first: set before any is sized.
        pub fn sizeWindow(check_runs: bool) void {
            buffer_rows = bufferWidth(check_runs);
        }

        /// Sets the window a load serves from the boot check's outcome (null: it did not run, or it failed).
        pub fn serveWindow(check_on: bool, proved: ?usize) void {
            served_rows = servedWidth(check_on, proved);
        }

        /// The width a load serves: a run past `base_rows` only when the boot check ran.
        pub fn servedWidth(check_on: bool, proved: ?usize) usize {
            if (!check_on) return base_rows;
            const run = proved orelse return base_rows;
            return @min(@max(run, base_rows), buffer_rows);
        }

        /// Whether a verify window of `n` rows is served: one row to the served window's, the engine's one bound.
        pub fn rowsOk(n: usize) bool {
            return n >= 1 and n <= served_rows;
        }

        /// The boot check's widths and the window it measures them in: every width the buffers hold, served meanwhile.
        pub fn probeWidths(rows: *[max_rows]usize) usize {
            served_rows = buffer_rows; // the sweep measures every width its own draft holds, so it serves them all
            for (rows[0..buffer_rows], 0..) |*w, i| w.* = i + 1;
            return buffer_rows;
        }

        /// A drafting round's rows at most: a shared verify's (TF_FLASHNEXT_WINDOW_ROWS lowers it; 0: each alone).
        pub const round_rows: usize = 64;
        /// qmm.split_for(2560, 2560): fc_embedding and fc_hidden sum K in four slices, in order.
        pub const fc_sk: usize = 4;
        /// Head rows one launch takes at most (a prompt's rows go through in pieces).
        pub const piece_rows: usize = 256;

        /// Whether prefill retains only the head's caches and skips unread proposals (default off).
        pub fn prefillLean() bool {
            // the startup check refused every malformed value already, so a plain default stands here
            return @import("sys").environment.read(bool, "TF_FLASHNEXT_PREFILL_MTP_LEAN", false) catch false;
        }
        /// Normed-stream partial sums a row (cuda_batch.zig's pss_n).
        pub const pss_n = (dims / 256) * streams;
        pub const conv_bytes = (gdn.taps - 1) * gdn.conv_dim * 2;
        pub const proj_bytes = gdn.proj_width * 2;

        const core = @import("core");
        const proposal = core.proposal_vocab;

        fn cint(v: usize) c_int {
            return @intCast(v);
        }

        /// The draft vocabulary's ids, sorted: column j of the head is ids[j].
        pub fn draftIds(gpa: std.mem.Allocator) ![]u32 {
            return proposal.legacy.ids(gpa, @import("proposal_table.zig").text, .{ .vocab = vocab, .skip_past_vocab = true, .delimiters = " \t\r\n," });
        }

        // ---- sampling ----

        pub fn promote(bits: u16) f32 {
            return @bitCast(@as(u32, bits) << 16);
        }

        /// A row's first maximum (argmax's choice): its column.
        pub fn argmaxRow(row: []const u16) usize {
            var best = promote(row[0]);
            var at: usize = 0;
            for (row[1..], 1..) |b, i| {
                const v = promote(b);
                if (v > best) {
                    best = v;
                    at = i;
                }
            }
            return at;
        }

        /// Structured output: every token whose bit is clear in `bits` (token i in word i / 32) scores bf16 -inf.
        pub fn maskRow(row: []u16, bits: []const u32) void {
            for (row, 0..) |*v, i| {
                if (i / 32 >= bits.len or (bits[i / 32] >> @intCast(i % 32)) & 1 == 0) v.* = 0xFF80;
            }
        }

        /// The keyed draw over one bf16 score row, column j being token ids[j] (or j), as lanes.sampling.choose draws.
        pub fn drawRow(gpa: std.mem.Allocator, row: []const u16, ids: ?[]const u32, position: u64, sm: ?Sampling) !u32 {
            const id = struct {
                fn of(map: ?[]const u32, col: usize) u64 {
                    return if (map) |m| m[col] else col;
                }
            }.of;
            const s = sm orelse return @intCast(id(ids, argmaxRow(row)));
            if (s.temperature <= 0) return @intCast(id(ids, argmaxRow(row)));
            const n = row.len;
            const k = if (s.top_k == 0 or s.top_k >= n) n else @as(usize, s.top_k);
            const vals = try gpa.alloc(f64, k);
            defer gpa.free(vals);
            const keys = try gpa.alloc(u64, k);
            defer gpa.free(keys);
            if (k == n) {
                for (vals, keys, row, 0..) |*v, *key, b, col| {
                    v.* = promote(b);
                    key.* = id(ids, col);
                }
            } else {
                // the k best columns, best first; a later column with an equal value ranks below (the id order)
                const top_v = try gpa.alloc(f32, k);
                defer gpa.free(top_v);
                const top_c = try gpa.alloc(usize, k);
                defer gpa.free(top_c);
                var held: usize = 0;
                for (row, 0..) |b, col| {
                    const v = promote(b);
                    if (held == k and !(v > top_v[k - 1])) continue;
                    var at: usize = if (held < k) held else k - 1;
                    if (held < k) held += 1;
                    while (at > 0 and v > top_v[at - 1]) : (at -= 1) {
                        top_v[at] = top_v[at - 1];
                        top_c[at] = top_c[at - 1];
                    }
                    top_v[at] = v;
                    top_c[at] = col;
                }
                for (vals, keys, top_v, top_c) |*v, *key, tv, c| {
                    v.* = tv;
                    key.* = id(ids, c);
                }
            }
            return @intCast(try lanes.sampling.choose(gpa, vals, keys, position, s));
        }

        /// Whether a stream's rule draws its drafts rather than each row's best.
        pub fn isSampled(sm: ?Sampling) bool {
            return if (sm) |s| s.temperature > 0 else false;
        }

        /// A draft drawn from a downloaded score row and its probability.
        pub fn drawPick(gpa: std.mem.Allocator, row: []const u16, ids: []const u32, lse: f32, position: u64, sm: ?Sampling) !Pick {
            const tok = try drawRow(gpa, row, ids, position, sm);
            const col = std.sort.binarySearch(u32, ids, tok, struct {
                fn order(t: u32, x: u32) std.math.Order {
                    return std.math.order(t, x);
                }
            }.order) orelse return .{ .token = tok, .prob = 0 };
            return .{ .token = tok, .prob = @exp(@as(f64, promote(row[col])) - @as(f64, lse)) };
        }

        // ---- the head's weights ----

        pub const Head = struct {
            gpa: std.mem.Allocator,
            norm_e: cuda.DeviceBuffer, // [D] fp32
            norm_h: cuda.DeviceBuffer, // [S D] fp32
            fc_e: Q4,
            fc_h: Q4,
            layer: load.Layer,
            mixer: HcW,
            /// lm_head's rows at `ids`, in their order.
            draft: Q4,
            ids: []const u32,
            artifact: proposal.Artifact,
            service: lanes.proposal_head.Service,
            module: cuda.Module,
            best_fn: cuda.Function,
            /// fn_row_best_max and fn_row_best_sum: fn_row_best's passes over 32 blocks.
            split_fns: [2]cuda.Function,
            split: ?cuda.DeviceBuffer,
            draw_batch: @import("cuda_draw_batch.zig").NS(S).Batch,
            topk_fn: cuda.Function, // fn_row_topk: a row's top_k candidates as drawRow ranks them (cuda_mtp_draw.zig)

            pub fn init(
                gpa: std.mem.Allocator,
                io: std.Io,
                driver: *cuda.Driver,
                stream: *cuda.Stream,
                dir: []const u8,
                main: engine_widths.Widths,
            ) !*Head {
                const batch_on = try @import("cuda_draw_batch.zig").NS(S).enabled();
                if (!cuda.kernels.available) return error.BuiltWithoutKernels;
                const h = try gpa.create(Head);
                errdefer gpa.destroy(h);
                h.gpa = gpa;
                var store = try wt.Store.open(gpa, io, dir);
                defer store.deinit();
                try store.detectNorms();
                var buf: [120]u8 = undefined;
                const ne = try store.normScale(gpa, try store.tensor("language_model.mtp.pre_fc_norm_embedding.weight"));
                defer gpa.free(ne);
                const nh = try store.normScale(gpa, try store.tensor("language_model.mtp.pre_fc_norm_hidden.weight"));
                defer gpa.free(nh);
                if (ne.len != dims or nh.len != wide) return error.UnexpectedTensor;
                h.norm_e = try cuda.DeviceBuffer.fromHost(driver, std.mem.sliceAsBytes(ne));
                errdefer h.norm_e.free();
                h.norm_h = try cuda.DeviceBuffer.fromHost(driver, std.mem.sliceAsBytes(nh));
                errdefer h.norm_h.free();
                // the drafter's own weights only: TF_FLASHNEXT_MTP_WEIGHTS names how its BF16 linears are held
                const weights = try @import("mtp_weights.zig").format();
                @import("cuda_projection.zig").recode = weights;
                @import("cuda_projection.zig").recoded = 0;
                @import("cuda_projection.zig").kept = 0;
                defer @import("cuda_projection.zig").recode = .checkpoint;
                h.fc_e = try fc(gpa, driver, &store, &buf, "language_model.mtp.fc_embedding");
                errdefer h.fc_e.free();
                h.fc_h = try fc(gpa, driver, &store, &buf, "language_model.mtp.fc_hidden");
                errdefer h.fc_h.free();
                h.mixer = try wt.loadHc(gpa, driver, &store, "language_model.mtp.hyper_connection_mixer", false);
                errdefer h.mixer.free();
                {
                    var pack_mod = try cuda.Module.load(driver, cuda.kernels.experts_pack);
                    defer pack_mod.unload();
                    var rows_mod = try cuda.Module.load(driver, cuda.kernels.experts_rows);
                    defer rows_mod.unload();
                    h.layer = try load.loadLayerAt(gpa, driver, stream, &store, try pack_mod.function(wt.pack_symbol), try @import("cuda_scale_index.zig").resolve(rows_mod, true), "language_model.mtp.layers.0", false, false);
                }
                store.dropStaging(); // the head's experts are on the device
                // the proposal head carries the checkpoint's own rows through its artifact, so it loads outside the window
                @import("cuda_projection.zig").recode = .checkpoint;
                if (weights != .checkpoint) std.log.info("flashnext: TF_FLASHNEXT_MTP_WEIGHTS={s} re-coded {d} MiB of the drafter's BF16 linears and left {d} MiB as stored", .{ @tagName(weights), @import("cuda_projection.zig").recoded >> 20, @import("cuda_projection.zig").kept >> 20 });
                errdefer h.layer.free(gpa);
                // the MTP layer: the main layers' top-k and the shared width
                if (h.layer.native_experts) |moe| if (engine_widths.mtp(main, moe.shared_width) == null) {
                    std.log.err("flashnext: mtp.layers.0.mlp.shared_expert.gate_proj has {d} rows; neither the main layers' width nor the routed width", .{moe.shared_width});
                    return error.UnexpectedTensor;
                };
                const ids = try draftIds(gpa);
                defer gpa.free(ids);
                const head_load = @import("cuda_mtp_load.zig").NS(S);
                const role = try head_load.mode();
                const head_t = try store.tensor("language_model.lm_head.weight");
                const dense_head = head_t.dtype == .bf16 or (head_t.dtype == .u32 and head_t.rank == 2 and head_t.dim(1) == dims / 4);
                h.artifact = try proposal.legacy.artifact(gpa, ids, .{ .vocab = vocab, .hidden = dims, .format = if (dense_head) "bf16" else "affine4", .group = if (dense_head) 0 else 32, .scale_recipe = if (dense_head) @tagName(role) else "stored affine4 group32" });
                errdefer h.artifact.deinit();
                h.ids = h.artifact.ids();
                h.service = try lanes.proposal_head.Service.legacy(gpa, &h.artifact);
                h.draft = try head_load.draft(gpa, driver, &store, &h.artifact, role);
                errdefer h.draft.free();
                h.module = try cuda.Module.load(driver, cuda.kernels.flashnext_mtp);
                errdefer h.module.unload();
                h.best_fn = try h.module.function("fn_row_best");
                h.split_fns = .{ try h.module.function("fn_row_best_max"), try h.module.function("fn_row_best_sum") };
                const zeros = try gpa.alloc(u8, split_bytes);
                defer gpa.free(zeros);
                @memset(zeros, 0); // the per-row counters start, and are left, at 0
                h.split = try cuda.DeviceBuffer.fromHost(driver, zeros);
                errdefer h.split.?.free();
                h.topk_fn = try h.module.function("fn_row_topk");
                h.draw_batch = try @import("cuda_draw_batch.zig").NS(S).Batch.init(gpa, driver, batch_on, h.ids.len);
                return h;
            }

            fn fc(gpa: std.mem.Allocator, driver: *cuda.Driver, store: *wt.Store, buf: []u8, name: []const u8) !Q4 {
                _ = buf;
                return @import("cuda_projection_load.zig").NS(S).load(gpa, driver, store, name, dims, dims);
            }

            pub fn deinit(h: *Head) void {
                h.draw_batch.deinit(h.gpa);
                if (h.split) |*b| b.free();
                h.module.unload();
                h.draft.free();
                h.artifact.deinit();
                h.layer.free(h.gpa);
                h.mixer.free();
                h.fc_h.free();
                h.fc_e.free();
                h.norm_h.free();
                h.norm_e.free();
                h.gpa.destroy(h);
            }

            pub fn view(h: *const Head) core.proposal_rows.Scores {
                const map = h.service.compact.map.?;
                return .{ .vocab = vocab, .logical = @intCast(map.ids.len), .stride = @intCast(map.ids.len), .ids = map.ids };
            }

            /// The BF16 legacy lane is the same qlinear owner; group-32 affine keeps its existing unqualified callback.
            pub fn project(h: *const Head, pass: anytype, input: u64, sums: u64, out: u64, rows: usize) !void {
                if (h.draft.native) |weight| {
                    const view_: cuda.qlinear.proposal.Head = .{ .weight = .{ .bf16 = weight }, .role = .decode, .vocab = vocab, .logical = @intCast(h.ids.len), .stride = @intCast(h.ids.len), .ids = h.ids, .generation = h.artifact.fingerprint };
                    return view_.project(.{ .lane = &pass.k.native_lane }, pass.stream, .{ .x = input, .sums = sums, .part = pass.s.native_part }, out, rows);
                }
                _ = try pass.lane(input, sums, h.draft, out, pass.s.dummy, rows, 1);
            }

            fn bestSplit(h: *const Head, stream: cuda.Stream, scratch: u64, scores: u64, v: usize, ld: usize, rows: usize, out: u64) !void {
                const part = scratch;
                const sums = part + round_rows * 32 * 8;
                const done = sums + round_rows * 32 * 4;
                const grid: cuda.launch.Dim3 = .{ .x = @intCast(rows), .y = 32 };
                var a: cuda.Args = .{};
                a.add(scores);
                a.add(cint(v));
                a.add(@as(c_longlong, @intCast(ld)));
                a.add(part);
                try cuda.launch.launch(h.split_fns[0], .{ .grid = grid, .block = .{ .x = 32 } }, stream, &a);
                var b: cuda.Args = .{};
                b.add(scores);
                b.add(cint(v));
                b.add(@as(c_longlong, @intCast(ld)));
                b.add(part);
                b.add(sums);
                b.add(done);
                b.add(out);
                try cuda.launch.launch(h.split_fns[1], .{ .grid = grid, .block = .{ .x = 32 } }, stream, &b);
            }

            /// Each of `rows` rows' `k` best of its first `v` values (fn_row_topk).
            pub fn topk(h: *const Head, stream: cuda.Stream, scores: u64, v: usize, ld: usize, rows: usize, k: usize, out_v: u64, out_c: u64) !void {
                var a: cuda.Args = .{};
                a.add(scores);
                a.add(cint(v));
                a.add(@as(c_longlong, @intCast(ld)));
                a.add(cint(k));
                a.add(out_v);
                a.add(out_c);
                try cuda.launch.launch(h.topk_fn, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 1024 } }, stream, &a);
            }

            /// fn_row_best over `rows` rows of `v` scores into [rows, 4] fp32 at `out`.
            pub fn best(h: *const Head, stream: cuda.Stream, scores: u64, v: usize, ld: usize, rows: usize, out: u64) !void {
                if (h.split) |b| if (rows > 0 and rows <= round_rows) return h.bestSplit(stream, b.ptr, scores, v, ld, rows, out);
                var a: cuda.Args = .{};
                a.add(scores);
                a.add(cint(v));
                a.add(@as(c_longlong, @intCast(ld)));
                a.add(out);
                try cuda.launch.launch(h.best_fn, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 1024 } }, stream, &a);
            }
        };

        /// The head's device bytes beyond the main model's, and the split best's scratch (cuda_mtp_bytes.zig).
        pub const split_bytes = mtp_bytes.split_bytes;
        pub const Format = mtp_bytes.Format;
        pub const Shared = mtp_bytes.Shared;
        pub const headBytes = mtp_bytes.headBytes;
        pub const Routed = mtp_bytes.Routed;

        pub const Pick = @import("cuda_mtp_draft.zig").NS(S).Pick;
        pub const Chain = @import("cuda_mtp_draft.zig").NS(S).Chain;
        pub const Draft = @import("cuda_mtp_draft.zig").NS(S).Draft;
        pub const Ops = @import("cuda_mtp_ops.zig").NS(S).Ops;
        pub const check = @import("cuda_mtp_check.zig").NS(S).check;

        test "the draft vocabulary is 79,591 sorted ids under the vocabulary" {
            const ids = try draftIds(std.testing.allocator);
            defer std.testing.allocator.free(ids);
            try std.testing.expectEqual(@as(usize, 79_591), ids.len);
            for (ids[1..], ids[0 .. ids.len - 1]) |b, a| try std.testing.expect(b > a);
        }

        test "a keyed draw over the top-k columns is the draw over every column" {
            const gpa = std.testing.allocator;
            var row: [300]u16 = undefined;
            var prng = std.Random.DefaultPrng.init(3);
            for (&row) |*v| v.* = @as(u16, 0x3f00) + prng.random().int(u8); // values near 0.5..1, many ties
            const all = struct {
                fn draw(a: std.mem.Allocator, r: []const u16, position: u64, s: Sampling) !u64 {
                    const vals = try a.alloc(f64, r.len);
                    defer a.free(vals);
                    const ids = try a.alloc(u64, r.len);
                    defer a.free(ids);
                    for (vals, ids, r, 0..) |*v, *id, b, i| {
                        v.* = promote(b);
                        id.* = i;
                    }
                    return lanes.sampling.choose(a, vals, ids, position, s);
                }
            }.draw;
            for (0..64) |position| {
                const s: Sampling = .{ .seed = 11, .temperature = 1.0, .top_k = 20, .top_p = 0.95 };
                try std.testing.expectEqual(try all(gpa, &row, position, s), try drawRow(gpa, &row, null, position, s));
            }
            try std.testing.expectEqual(@as(u32, @intCast(argmaxRow(&row))), try drawRow(gpa, &row, null, 0, null));
        }

        test "a drawn pick is the row's keyed draw with its probability under the row's log-sum-exp" {
            const gpa = std.testing.allocator;
            var row: [300]u16 = undefined;
            var prng = std.Random.DefaultPrng.init(7);
            for (&row) |*v| v.* = @as(u16, 0x3f00) + prng.random().int(u8);
            var ids: [300]u32 = undefined;
            for (&ids, 0..) |*t, i| t.* = @intCast(3 * i + 1); // a sorted map of columns to tokens, as the draft head's
            var sum: f64 = 0;
            for (row) |b| sum += @exp(@as(f64, promote(b)));
            const lse: f32 = @floatCast(@log(sum));
            for (0..32) |position| {
                const s: Sampling = .{ .seed = 19, .temperature = 1.0, .top_k = 20, .top_p = 0.95 };
                const got = try drawPick(gpa, &row, &ids, lse, position, s);
                try std.testing.expectEqual(try drawRow(gpa, &row, &ids, position, s), got.token);
                const col = (got.token - 1) / 3;
                try std.testing.expectEqual(@exp(@as(f64, promote(row[col])) - @as(f64, lse)), got.prob);
            }
            const best = try drawPick(gpa, &row, &ids, lse, 0, null);
            try std.testing.expectEqual(@as(u32, @intCast(3 * argmaxRow(&row) + 1)), best.token);
            try std.testing.expect(best.prob > 0 and best.prob <= 1);
        }

        test "a masked row draws only allowed tokens, greedy the best of them" {
            const gpa = std.testing.allocator;
            var prng = std.Random.DefaultPrng.init(5);
            for (0..64) |position| {
                var row: [300]u16 = undefined;
                for (&row) |*v| v.* = @as(u16, 0x3f00) + prng.random().int(u8);
                var bits: [10]u32 = @splat(0); // tokens 0..319: three allowed, the vocabulary's best usually not among them
                const allowed = [_]u32{ 7, @intCast(64 + position), 299 };
                for (allowed) |t| bits[t / 32] |= @as(u32, 1) << @intCast(t % 32);
                var best: u32 = allowed[0];
                for (allowed) |t| if (promote(row[t]) > promote(row[best]) or (promote(row[t]) == promote(row[best]) and t < best)) {
                    best = t;
                };
                maskRow(&row, &bits);
                try std.testing.expectEqual(best, try drawRow(gpa, &row, null, position, null));
                const s: Sampling = .{ .seed = 11, .temperature = 1.0, .top_k = 20, .top_p = 0.95 };
                const t = try drawRow(gpa, &row, null, position, s);
                try std.testing.expect(std.mem.indexOfScalar(u32, &allowed, t) != null);
            }
        }

        test "draft chains fit one verify window while the default stays six" {
            try std.testing.expectEqual(@as(usize, 16), max_chain + 1);
            try std.testing.expectEqual(@as(usize, 48), max_rows);
            try std.testing.expectEqual(@as(usize, 32), base_rows);
            try std.testing.expect(max_chain + 1 <= base_rows and base_rows < max_rows and max_rows <= round_rows);
            try std.testing.expectEqual(@as(usize, 6), default_depth);
            try std.testing.expect(default_depth <= max_chain);
        }

        test "the served copy window widens only to a width the boot check proved past the shipped rows" {
            // the widest window is the pending-row log's own rows
            try std.testing.expectEqual(@as(usize, 48), max_rows);
            defer {
                served_rows = base_rows;
                buffer_rows = base_rows;
            }
            // a load whose check runs holds every width the check can prove; with the switch off, the shipped rows
            try std.testing.expectEqual(max_rows, bufferWidth(true));
            try std.testing.expectEqual(base_rows, bufferWidth(false));
            sizeWindow(true);
            const Case = struct { check: bool, proved: ?usize, want: usize };
            for ([_]Case{
                .{ .check = false, .proved = null, .want = base_rows },
                .{ .check = false, .proved = 48, .want = base_rows },
                .{ .check = true, .proved = null, .want = base_rows },
                .{ .check = true, .proved = base_rows, .want = base_rows },
                .{ .check = true, .proved = 40, .want = 40 },
                .{ .check = true, .proved = max_rows, .want = max_rows },
                .{ .check = true, .proved = 8, .want = base_rows },
            }) |c| try std.testing.expectEqual(c.want, servedWidth(c.check, c.proved));
            serveWindow(true, 40);
            try std.testing.expectEqual(@as(usize, 40), window());
            serveWindow(false, 40);
            try std.testing.expectEqual(base_rows, window());
            serveWindow(true, null);
            try std.testing.expectEqual(base_rows, window());
            // no proved width is served past the rows the load's buffers hold
            sizeWindow(false);
            try std.testing.expectEqual(base_rows, servedWidth(true, max_rows));
        }

        test "the boot check's sweep is served every width a window holds, so its own verify accepts each" {
            defer {
                served_rows = base_rows;
                buffer_rows = base_rows;
            }
            // a load whose check runs sizes its buffers for the sweep and serves the shipped width until the sweep ends
            sizeWindow(true);
            serveWindow(false, null);
            try std.testing.expectEqual(base_rows, window());
            try std.testing.expect(rowsOk(1) and rowsOk(base_rows) and !rowsOk(0));
            // there the engine's verify refuses the 33rd row, the deadlock the sweep met
            try std.testing.expect(!rowsOk(base_rows + 1));
            var widths: [max_rows]usize = undefined;
            const n = probeWidths(&widths);
            try std.testing.expectEqual(max_rows, n);
            try std.testing.expectEqual(max_rows, window());
            for (widths[0..n], 0..) |w, i| try std.testing.expectEqual(i + 1, w);
            for (widths[0..n]) |w| try std.testing.expect(rowsOk(w));
            // a sweep that fails afterwards leaves the load at the shipped width, and the guard narrows with it
            serveWindow(true, null);
            try std.testing.expectEqual(base_rows, window());
            try std.testing.expect(!rowsOk(max_rows));
            // buffers of the shipped rows: the sweep holds to them, so it never asks a width its draft cannot hold
            sizeWindow(false);
            try std.testing.expectEqual(base_rows, probeWidths(&widths));
            try std.testing.expectEqual(base_rows, window());
            try std.testing.expect(rowsOk(base_rows) and !rowsOk(base_rows + 1));
        }

        test {
            _ = @import("cuda_mtp_bytes.zig").NS(S);
            _ = @import("cuda_mtp_nonfinite_test.zig").NS(S);
            _ = @import("cuda_mtp_load.zig").NS(S);
            _ = @import("cuda_mtp_prefill_test.zig").NS(S);
        }
    };
}
