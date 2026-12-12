//! CUDA FITQ DFlash2 speculative drafter for Qwen4 over the shared lane drafter contract.
const std = @import("std");
const core = @import("core");
const fitq_file = core.fitq;
const cfg = @import("config.zig");
const dfc = @import("dflash2_config.zig");
const sup_mod = @import("cuda_dflash2_load.zig");

pub fn Drafter(comptime C: type, comptime E: type, comptime A: type, comptime L: type) type {
    const fq = C.fitq;
    const fdense = fq.dense;
    const DeviceBuffer = C.DeviceBuffer;
    const dr = L.drafter;
    const Stream = L.Stream;
    const S = sup_mod.Support(C);

    return struct {
        const Self = @This();
        const Kernels = S.Kernels;
        const LayerTbl = S.LayerTbl;
        const Scratch = S.Scratch;
        const Entry = S.Entry;
        const Uploader = S.Uploader;

        gpa: std.mem.Allocator,
        target: *E,
        adapter: *A,
        config: dfc.Config,
        kernels: Kernels,
        kit: fdense.Kit,
        scratch: Scratch,
        buffers: std.ArrayList(DeviceBuffer),
        fc_tbl: usize,
        hidden_norm: u64,
        norm: u64,
        hidden_proj_tbl: usize,
        pred_cb: u64,
        succ_cb: u64,
        layers: [dfc.layers_n]LayerTbl,
        entries: std.AutoHashMapUnmanaged(*Stream, *Entry) = .empty,
        free_entries: std.ArrayList(*Entry) = .empty,

        fn cast(ptr: *anyopaque) *Self {
            return @ptrCast(@alignCast(ptr));
        }

        fn fqKernels(self: *const Self) *const fq.Kernels {
            return &self.target.gpu.fitq.?.kernels;
        }

        pub fn open(gpa: std.mem.Allocator, io: std.Io, dir_or_file: []const u8, target: *E, adapter: *A, img: []const u8) !*Self {
            if (target.gpu.fitq == null) return error.Qwen4DrafterNeedsFitq;
            if (target.model.head.fitq_index == null) return error.Qwen4DrafterNeedsFitq;
            try target.backend.enter();
            const d = target.backend.driver;
            const s = target.backend.stream;
            const fk = &target.gpu.fitq.?.kernels;

            const fitq_path = try dfc.resolveFitqPath(gpa, io, dir_or_file);
            defer gpa.free(fitq_path);

            var f = try fitq_file.File.open(gpa, io, fitq_path, .{});
            defer f.close(io);
            if (f.partial != null) return error.DrafterFitqPartial;

            const config = if (try dfc.Config.parseFitqHeader(gpa, f.header, &target.c)) |c| c else blk: {
                const cfg_path = try std.fs.path.join(gpa, &.{ dir_or_file, "config.json" });
                defer gpa.free(cfg_path);
                const text = try std.Io.Dir.cwd().readFileAlloc(io, cfg_path, gpa, .limited(1 << 20));
                defer gpa.free(text);
                break :blk try dfc.Config.parse(gpa, text, &target.c);
            };

            var kernels = try Kernels.load(d, img);
            errdefer kernels.unload();

            var scratch = try Scratch.init(d, config.vocab);
            errdefer scratch.deinit();

            var buffers: std.ArrayList(DeviceBuffer) = .empty;
            errdefer {
                for (buffers.items) |*b| b.free();
                buffers.deinit(gpa);
            }

            var calls: std.ArrayList(fdense.Call) = .empty;
            defer calls.deinit(gpa);
            const pushCall = struct {
                fn go(a: std.mem.Allocator, list: *std.ArrayList(fdense.Call), c: fdense.Call) !usize {
                    const idx = list.items.len;
                    try list.append(a, c);
                    return idx;
                }
            }.go;

            var u: Uploader = .{ .gpa = gpa, .d = d, .s = s, .fk = fk, .f = &f, .buffers = &buffers };
            defer u.deinit();

            const fc_m = try u.matrix("fc.weight", dfc.hidden_dim, dfc.taps_n * dfc.hidden_dim);
            const fc_tbl = try pushCall(gpa, &calls, try fdense.Call.of(fc_m, scratch.fcx, dfc.hidden_dim));
            const hidden_norm = try u.raw("hidden_norm.weight", &.{dfc.hidden_dim});
            const norm = try u.raw("norm.weight", &.{dfc.hidden_dim});
            const hp_m = try u.matrix("candidate_selector.hidden_projection.weight", dfc.rank, dfc.hidden_dim);
            const hidden_proj_tbl = try pushCall(gpa, &calls, try fdense.Call.of(hp_m, scratch.hid, dfc.rank));
            const pred_cb = try u.raw("candidate_selector.predecessor_codebook", &.{ config.vocab, dfc.rank });
            const succ_cb = try u.raw("candidate_selector.successor_codebook", &.{ config.vocab, dfc.rank });

            var layers: [dfc.layers_n]LayerTbl = undefined;
            var nb: [128]u8 = undefined;
            const nm = struct {
                fn at(buf: []u8, layer: usize, suf: []const u8) ![]const u8 {
                    return std.fmt.bufPrint(buf, "layers.{d}.{s}", .{ layer, suf });
                }
            }.at;

            for (0..dfc.layers_n) |i| {
                const qm = try u.matrix(try nm(&nb, i, "self_attn.q_proj.weight"), dfc.query_width, dfc.hidden_dim);
                const km = try u.matrix(try nm(&nb, i, "self_attn.k_proj.weight"), dfc.kv_width, dfc.hidden_dim);
                const vm = try u.matrix(try nm(&nb, i, "self_attn.v_proj.weight"), dfc.kv_width, dfc.hidden_dim);
                const om = try u.matrix(try nm(&nb, i, "self_attn.o_proj.weight"), dfc.hidden_dim, dfc.query_width);
                const gm = try u.matrix(try nm(&nb, i, "mlp.gate_proj.weight"), dfc.intermediate_dim, dfc.hidden_dim);
                const um = try u.matrix(try nm(&nb, i, "mlp.up_proj.weight"), dfc.intermediate_dim, dfc.hidden_dim);
                const dm = try u.matrix(try nm(&nb, i, "mlp.down_proj.weight"), dfc.hidden_dim, dfc.intermediate_dim);
                const acm = try u.matrix(try nm(&nb, i, "attention_conv.kernel_projection.weight"), dfc.dyn_width, dfc.hidden_dim);
                const mcm = try u.matrix(try nm(&nb, i, "mlp_conv.kernel_projection.weight"), dfc.dyn_width, dfc.hidden_dim);

                var ckv_call: fdense.Call = .{};
                try ckv_call.add(km, scratch.ckv, 2 * dfc.kv_width);
                try ckv_call.add(vm, scratch.ckv + dfc.kv_width * 2, 2 * dfc.kv_width);

                const qkv_w: u32 = dfc.query_width + 2 * dfc.kv_width;
                var qkv_call: fdense.Call = .{};
                try qkv_call.add(qm, scratch.qkv, qkv_w);
                try qkv_call.add(km, scratch.qkv + dfc.query_width * 2, qkv_w);
                try qkv_call.add(vm, scratch.qkv + (dfc.query_width + dfc.kv_width) * 2, qkv_w);

                var gu_call: fdense.Call = .{};
                try gu_call.add(gm, scratch.gu, 2 * dfc.intermediate_dim);
                try gu_call.add(um, scratch.gu + dfc.intermediate_dim * 2, 2 * dfc.intermediate_dim);

                layers[i] = .{
                    .in_norm = try u.raw(try nm(&nb, i, "input_layernorm.weight"), &.{dfc.hidden_dim}),
                    .post_norm = try u.raw(try nm(&nb, i, "post_attention_layernorm.weight"), &.{dfc.hidden_dim}),
                    .q_norm = try u.raw(try nm(&nb, i, "self_attn.q_norm.weight"), &.{dfc.head_dim}),
                    .k_norm = try u.raw(try nm(&nb, i, "self_attn.k_norm.weight"), &.{dfc.head_dim}),
                    .attn_conv_base = try u.raw(try nm(&nb, i, "attention_conv.base_kernel"), &.{ 2, 2, dfc.hidden_dim }),
                    .mlp_conv_base = try u.raw(try nm(&nb, i, "mlp_conv.base_kernel"), &.{ 2, 2, dfc.hidden_dim }),
                    .ctx_kv_tbl = try pushCall(gpa, &calls, ckv_call),
                    .qkv_tbl = try pushCall(gpa, &calls, qkv_call),
                    .o_tbl = try pushCall(gpa, &calls, try fdense.Call.of(om, scratch.y, dfc.hidden_dim)),
                    .gu_tbl = try pushCall(gpa, &calls, gu_call),
                    .down_tbl = try pushCall(gpa, &calls, try fdense.Call.of(dm, scratch.y, dfc.hidden_dim)),
                    .attn_conv_proj_tbl = try pushCall(gpa, &calls, try fdense.Call.of(acm, scratch.dyn, dfc.dyn_width)),
                    .mlp_conv_proj_tbl = try pushCall(gpa, &calls, try fdense.Call.of(mcm, scratch.dyn, dfc.dyn_width)),
                };
            }

            var kit = try fdense.Kit.init(gpa, d, fk, dfc.max_absorb_rows, calls.items);
            errdefer kit.deinit();

            var mask_emb: [dfc.hidden_dim]u16 = undefined;
            var prob: cfg.Problem = .{};
            try target.model.weights.lookup(target.model.embedding, config.mask, &mask_emb, &prob);
            try d.check(d.api.cuMemcpyHtoD_v2(scratch.mask_emb, @ptrCast(&mask_emb), mask_emb.len * 2), "dflash2 mask emb");

            const self = try gpa.create(Self);
            self.* = .{
                .gpa = gpa,
                .target = target,
                .adapter = adapter,
                .config = config,
                .kernels = kernels,
                .kit = kit,
                .scratch = scratch,
                .buffers = buffers,
                .fc_tbl = fc_tbl,
                .hidden_norm = hidden_norm,
                .norm = norm,
                .hidden_proj_tbl = hidden_proj_tbl,
                .pred_cb = pred_cb,
                .succ_cb = succ_cb,
                .layers = layers,
            };
            return self;
        }

        pub fn close(self: *Self) void {
            self.target.backend.drain() catch {};
            var it = self.entries.valueIterator();
            while (it.next()) |ep| {
                ep.*.deinit();
                self.gpa.destroy(ep.*);
            }
            self.entries.deinit(self.gpa);
            for (self.free_entries.items) |ep| {
                ep.deinit();
                self.gpa.destroy(ep);
            }
            self.free_entries.deinit(self.gpa);
            for (self.buffers.items) |*b| b.free();
            self.buffers.deinit(self.gpa);
            self.kit.deinit();
            self.scratch.deinit();
            self.kernels.unload();
            const gpa = self.gpa;
            gpa.destroy(self);
        }

        pub fn drafter(self: *Self) dr.Drafter {
            return .{
                .kind = "Qwen4 DFlash2 FITQ",
                .ptr = self,
                .vtable = &.{
                    .taps = tapsFn,
                    .facts = factsFn,
                    .open = openFn,
                    .absorb = absorbFn,
                    .hold = holdFn,
                    .held = heldFn,
                    .release = releaseFn,
                },
            };
        }

        fn tapsFn(ptr: *anyopaque) []const u32 {
            return &cast(ptr).config.taps;
        }

        fn factsFn(ptr: *anyopaque) dr.Facts {
            const self = cast(ptr);
            return .{
                .fixed_block = true,
                .depth = dfc.max_depth,
                .step_ms = 0.25,
                .prior = &dfc.default_draft_prior,
                .plain_guard = false,
                .batched = true,
                .stream_bytes = self.config.streamBytes(),
                .prefill_warm_last_row = true,
            };
        }

        fn openFn(ptr: *anyopaque, stream: *Stream) anyerror!void {
            const self = cast(ptr);
            if (self.entries.contains(stream)) return error.DraftStreamOpen;
            try self.target.backend.enter();
            const entry = if (self.free_entries.items.len > 0) blk: {
                const reused = self.free_entries.pop().?;
                reused.reset();
                break :blk reused;
            } else blk: {
                const fresh = try self.gpa.create(Entry);
                errdefer self.gpa.destroy(fresh);
                fresh.* = try Entry.init(self.target.backend.driver, self.config.ring());
                break :blk fresh;
            };
            errdefer {
                entry.deinit();
                self.gpa.destroy(entry);
            }
            try self.entries.put(self.gpa, stream, entry);
        }

        fn releaseFn(ptr: *anyopaque, stream: *Stream) void {
            const self = cast(ptr);
            if (self.entries.fetchRemove(stream)) |kv| {
                self.free_entries.append(self.gpa, kv.value) catch {
                    self.target.backend.drain() catch {};
                    kv.value.deinit();
                    self.gpa.destroy(kv.value);
                };
            }
        }

        fn go(f: C.Function, s: C.Stream, grid: C.Dim3, threads: u32, args: *C.Args) !void {
            try C.launch.launch(f, .{ .grid = grid, .block = .{ .x = threads } }, s, args);
        }

        fn absorbSlice(self: *Self, entry: *Entry, slot: *const E.Slot, start: u64, rows: usize) !void {
            const s = self.target.backend.stream;
            const fk = self.fqKernels();
            const k = &self.kernels;
            const c = &self.config;
            const sc = &self.scratch;
            var done: usize = 0;
            while (done < rows) {
                const n = @min(dfc.max_absorb_rows, rows - done);
                try self.target.copyTaps(slot, @intCast(start + done), n, sc.buf, sc.taps_stage_off);
                try self.kit.run(s, fk, self.kit.at(self.fc_tbl), sc.taps_stage, @intCast(n));
                {
                    var a: C.Args = .{};
                    a.add(sc.fcx);
                    a.add(self.hidden_norm);
                    a.add(sup_mod.NormArgs{ .rows = @intCast(n), .width = dfc.hidden_dim, .eps = c.eps, .add = 0 });
                    a.add(sc.hctx);
                    try go(k.norm16, s, .{ .x = @intCast(n) }, 256, &a);
                }
                for (self.layers, 0..) |lt, i| {
                    try self.kit.run(s, fk, self.kit.at(lt.ctx_kv_tbl), sc.hctx, @intCast(n));
                    var a: C.Args = .{};
                    a.add(sc.ckv);
                    a.add(lt.k_norm);
                    a.add(sup_mod.CtxArgs{ .rows = @intCast(n), .pos0 = @intCast(start + done), .ring = c.ring(), .eps = c.eps, .theta = c.theta });
                    a.add(entry.k[i]);
                    a.add(entry.v[i]);
                    try go(k.ctx_kv, s, .{ .x = dfc.kv_heads, .y = @intCast(n) }, 32, &a);
                }
                done += n;
            }
            if (!entry.started or start < entry.from) {
                entry.from = start;
                entry.started = true;
            }
            entry.end = start + rows;
        }

        fn absorbFn(ptr: *anyopaque, items: []const dr.Absorb) anyerror!void {
            const self = cast(ptr);
            if (items.len == 0) return;
            try self.target.backend.enter();
            for (items) |item| {
                const entry = self.entries.get(item.stream) orelse return error.DraftStreamUnknown;
                if (item.features.space != .device or item.features.dtype != .bf16) return error.DFlash2FeatureSpace;
                if (item.features.row_bytes != dfc.taps_n * dfc.hidden_dim * 2) return error.DFlash2FeatureShape;
                if (item.rows != null) return error.DFlash2TreeUnsupported;
                if (item.features.rows == 0) continue;
                const slot = (try self.adapter.find(item.stream)).slot.?;
                try self.absorbSlice(entry, slot, item.start, item.features.rows);
            }
        }

        fn holdOne(self: *Self, item: dr.Hold) !void {
            if (item.depth == 0 or item.depth > dfc.max_depth) return error.DFlash2Depth;
            const entry = self.entries.get(item.stream) orelse return error.DraftStreamUnknown;
            const d = self.target.backend.driver;
            const s = self.target.backend.stream;
            const fk = self.fqKernels();
            const k = &self.kernels;
            const c = &self.config;
            const sc = &self.scratch;
            const block: u32 = dfc.block_size;
            const slots: u32 = dfc.max_depth;

            var anc_emb: [dfc.hidden_dim]u16 = undefined;
            var prob: cfg.Problem = .{};
            try self.target.model.weights.lookup(self.target.model.embedding, item.pending, &anc_emb, &prob);
            try d.check(d.api.cuMemcpyHtoD_v2(sc.anc_emb, @ptrCast(&anc_emb), anc_emb.len * 2), "dflash2 anc emb");

            const ctx_end: u64 = @min(entry.end, item.position);
            const win_lo: u64 = if (ctx_end > c.window) ctx_end - c.window else 0;
            const lo: u64 = @max(entry.from, win_lo);
            const retained: u32 = if (ctx_end > lo) @intCast(ctx_end - lo) else 0;
            const keys: u32 = retained + block;
            const chunks: u32 = @intCast((keys + dfc.attend_chunk_size - 1) / dfc.attend_chunk_size);

            {
                var a: C.Args = .{};
                a.add(sc.anc_emb);
                a.add(sc.mask_emb);
                a.add(sc.resid);
                a.add(@as(u32, 1));
                a.add(block);
                a.add(@as(u32, dfc.hidden_dim));
                try go(k.build_resid, s, .{ .x = (dfc.hidden_dim + 255) / 256, .y = block, .z = 1 }, 256, &a);
            }

            for (self.layers, 0..) |lt, i| {
                {
                    var a: C.Args = .{};
                    a.add(sc.resid);
                    a.add(sc.yc);
                    a.add(lt.in_norm);
                    a.add(sup_mod.NormArgs{ .rows = block, .width = dfc.hidden_dim, .eps = c.eps, .add = if (i > 0) 1 else 0 });
                    a.add(sc.x);
                    try go(k.norm, s, .{ .x = block }, 256, &a);
                }
                try self.kit.run(s, fk, self.kit.at(lt.attn_conv_proj_tbl), sc.x, block);
                {
                    var a: C.Args = .{};
                    a.add(sc.x);
                    a.add(sc.dyn);
                    a.add(lt.attn_conv_base);
                    a.add(sup_mod.ConvArgs{ .rows = block, .width = dfc.hidden_dim, .block = block, .groups = dfc.conv_groups, .side = 0 });
                    a.add(sc.xc);
                    try go(k.conv, s, .{ .x = (dfc.hidden_dim + 255) / 256, .y = block }, 256, &a);
                }
                try self.kit.run(s, fk, self.kit.at(lt.qkv_tbl), sc.xc, block);
                {
                    var a: C.Args = .{};
                    a.add(sc.qkv);
                    a.add(lt.q_norm);
                    a.add(lt.k_norm);
                    a.add(sup_mod.BlockQkvArgs{ .rows = block, .block = block, .pos0 = @intCast(item.position), .eps = c.eps, .theta = c.theta });
                    a.add(sc.q);
                    a.add(sc.kb);
                    a.add(sc.vb);
                    try go(k.block_qkv, s, .{ .x = dfc.q_heads + dfc.kv_heads, .y = block }, 32, &a);
                }
                const attn_args: sup_mod.AttendArgs = .{
                    .rows = block,
                    .anchor = @intCast(item.position),
                    .from = @intCast(entry.from),
                    .lo = @intCast(lo),
                    .retained = retained,
                    .keys = keys,
                    .window = c.window,
                    .ring = c.ring(),
                    .chunks = chunks,
                    .causal = @intFromBool(c.is_causal),
                    .scale = 1.0 / @sqrt(@as(f32, dfc.head_dim)),
                };
                {
                    var a: C.Args = .{};
                    a.add(sc.q);
                    a.add(sc.kb);
                    a.add(sc.vb);
                    a.add(entry.k[i]);
                    a.add(entry.v[i]);
                    a.add(attn_args);
                    a.add(sc.part);
                    try go(k.attend, s, .{ .x = dfc.kv_heads, .y = block, .z = chunks }, 32, &a);
                }
                {
                    var a: C.Args = .{};
                    a.add(sc.part);
                    a.add(attn_args);
                    a.add(sc.attn);
                    try go(k.attend_merge, s, .{ .x = dfc.q_heads, .y = block }, 32, &a);
                }
                try self.kit.run(s, fk, self.kit.at(lt.o_tbl), sc.attn, block);
                {
                    var a: C.Args = .{};
                    a.add(sc.y);
                    a.add(sc.dyn);
                    a.add(lt.attn_conv_base);
                    a.add(sup_mod.ConvArgs{ .rows = block, .width = dfc.hidden_dim, .block = block, .groups = dfc.conv_groups, .side = 1 });
                    a.add(sc.yc);
                    try go(k.conv, s, .{ .x = (dfc.hidden_dim + 255) / 256, .y = block }, 256, &a);
                }
                {
                    var a: C.Args = .{};
                    a.add(sc.resid);
                    a.add(sc.yc);
                    a.add(lt.post_norm);
                    a.add(sup_mod.NormArgs{ .rows = block, .width = dfc.hidden_dim, .eps = c.eps, .add = 1 });
                    a.add(sc.x);
                    try go(k.norm, s, .{ .x = block }, 256, &a);
                }
                try self.kit.run(s, fk, self.kit.at(lt.mlp_conv_proj_tbl), sc.x, block);
                {
                    var a: C.Args = .{};
                    a.add(sc.x);
                    a.add(sc.dyn);
                    a.add(lt.mlp_conv_base);
                    a.add(sup_mod.ConvArgs{ .rows = block, .width = dfc.hidden_dim, .block = block, .groups = dfc.conv_groups, .side = 0 });
                    a.add(sc.xc);
                    try go(k.conv, s, .{ .x = (dfc.hidden_dim + 255) / 256, .y = block }, 256, &a);
                }
                try self.kit.run(s, fk, self.kit.at(lt.gu_tbl), sc.xc, block);
                {
                    var a: C.Args = .{};
                    a.add(sc.gu);
                    a.add(sc.act);
                    a.add(block);
                    a.add(@as(u32, dfc.intermediate_dim));
                    try go(k.silu_mul_gu, s, .{ .x = (dfc.intermediate_dim + 255) / 256, .y = block }, 256, &a);
                }
                try self.kit.run(s, fk, self.kit.at(lt.down_tbl), sc.act, block);
                {
                    var a: C.Args = .{};
                    a.add(sc.y);
                    a.add(sc.dyn);
                    a.add(lt.mlp_conv_base);
                    a.add(sup_mod.ConvArgs{ .rows = block, .width = dfc.hidden_dim, .block = block, .groups = dfc.conv_groups, .side = 1 });
                    a.add(sc.yc);
                    try go(k.conv, s, .{ .x = (dfc.hidden_dim + 255) / 256, .y = block }, 256, &a);
                }
            }

            {
                var a: C.Args = .{};
                a.add(sc.resid);
                a.add(sc.yc);
                a.add(self.norm);
                a.add(sup_mod.NormArgs{ .rows = block, .width = dfc.hidden_dim, .eps = c.eps, .add = 1 });
                a.add(sc.x);
                try go(k.norm, s, .{ .x = block }, 256, &a);
            }

            const x_draft = sc.x + dfc.hidden_dim * 2;
            const head_idx = self.target.model.head.fitq_index.?;
            try self.target.gpu.fitq.?.projectRaw(s, head_idx, x_draft, sc.logits, c.vocab, slots);
            {
                var a: C.Args = .{};
                a.add(sc.logits);
                a.add(sup_mod.TopkArgs{ .rows = slots, .vocab = c.vocab, .k = dfc.top_k, .stride = c.vocab });
                a.add(sc.uv);
                a.add(sc.ui);
                try go(k.topk16, s, .{ .x = slots }, 256, &a);
            }
            try self.kit.run(s, fk, self.kit.at(self.hidden_proj_tbl), x_draft, slots);

            var seq_host: [dfc.max_depth + 1]u32 = @splat(0);
            seq_host[0] = item.pending;
            try d.check(d.api.cuMemcpyHtoD_v2(sc.seq, @ptrCast(&seq_host[0]), 4), "dflash2 walk seed");
            {
                var a: C.Args = .{};
                a.add(sc.uv);
                a.add(sc.ui);
                a.add(sc.hid);
                a.add(self.pred_cb);
                a.add(self.succ_cb);
                a.add(sup_mod.WalkArgs{ .slots = slots, .rank = dfc.rank, .top = dfc.top_k, .vocab = c.vocab, .softcap = c.softcap });
                a.add(sc.seq);
                try go(k.walk, s, .{ .x = 1 }, 256, &a);
            }
            try d.check(d.api.cuMemcpyDtoHAsync_v2(@ptrCast(&seq_host), sc.seq, seq_host.len * 4, s.handle), "dflash2 walk out");
            try s.synchronize();

            for (0..item.depth) |j| {
                const tok = seq_host[1 + j];
                if (tok >= c.vocab) return error.DraftNonfinite;
                entry.held[j] = tok;
            }
            entry.count = item.depth;
        }

        fn holdFn(ptr: *anyopaque, items: []const dr.Hold) anyerror!void {
            const self = cast(ptr);
            if (items.len == 0) return;
            try self.target.backend.enter();
            for (items) |item| try self.holdOne(item);
        }

        fn heldFn(ptr: *anyopaque, streams: []const *Stream, destinations: []const []u32) anyerror!void {
            const self = cast(ptr);
            if (streams.len != destinations.len) return error.DraftHeldCount;
            for (streams, destinations) |stream, dest| {
                const entry = self.entries.get(stream) orelse return error.DraftStreamUnknown;
                if (dest.len > entry.count) return error.DraftHeldFewer;
                @memcpy(dest, entry.held[0..dest.len]);
            }
        }
    };
}
