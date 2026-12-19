//! Live Metal 1-CB zero-sync MTP7 chain runtime wired directly into mtp_drafter.zig.
const std = @import("std");
const graph = @import("graph.zig");
const hybrid = @import("hybrid_graph");
const host = @import("mtp_host.zig");
const mtp_chain = @import("metal_mtp_chain.zig");
const coupled = @import("metal_coupled_verify.zig");
const input_embedding = @import("input_embedding.zig");

pub fn hasMetalChain(comptime G: type, comptime B: type) bool {
    return @hasDecl(G, "Metal") and @hasDecl(G, "encoder") and @hasDecl(G, "projectArgmax") and @hasDecl(B, "Metal") and @hasField(B, "device");
}

pub fn Runtime(comptime G: type, comptime B: type) type {
    const M = G.Metal;
    const Pipes = mtp_chain.Pipes(M);
    const has_res = @hasDecl(M.ComputeEncoder, "useResources") and @hasField(M.Buffer, "id") and @hasDecl(M, "objc") and @hasDecl(M.objc, "Id");
    const ResIds = if (has_res) []M.objc.Id else void;
    return struct {
        const Self = @This();
        pipes: Pipes,
        plan: mtp_chain.ChainPlan,
        scratch: B.Buffer,
        experts_desc: B.Buffer,
        ones: B.Buffer,
        embed_table: B.Buffer,
        embed_norm_w: B.Buffer,
        owns_embed_table: bool,
        owns_embed_norm_w: bool,
        expert_res_ids: ResIds,
        bytes: u64,

        fn bufOf(t: anytype) Pipes.Buf {
            return .{ .buffer = t.buffer, .offset = t.offset };
        }

        /// Loads all 4 GPU chain pipelines and device buffers with strict budget check and errdefer cleanup.
        pub fn init(a: std.mem.Allocator, d: anytype, budget: u64) !Self {
            const c = &d.c;
            const max_k = @min(d.depth, mtp_chain.max_draft_steps);
            const plan = try mtp_chain.ChainPlan.init(.{
                .depth = max_k,
                .hidden = @intCast(c.hidden),
                .inter = @intCast(c.intermediate),
                .wide = @intCast(c.wide()),
                .streams = @intCast(c.streams),
                .vocab = @intCast(c.vocab),
                .num_experts = @intCast(c.experts),
                .top_k = @intCast(c.top_k),
                .eps = c.eps,
                .fold_residual = false,
                .use_injection = false,
                .round_mid = false,
                .norm_hidden = true,
                .write_concat = true,
            });
            for (d.head.experts) |ex| {
                if (ex.gate.params.format != .bf16 or ex.up.params.format != .bf16 or ex.down.params.format != .bf16) return error.MtpUnsupportedExpertFormat;
                if (ex.gate.weight.gpuAddress() == 0 or ex.up.weight.gpuAddress() == 0 or ex.down.weight.gpuAddress() == 0) return error.MtpInvalidShape;
            }
            var used: u64 = 0;
            var embed_table: B.Buffer = undefined;
            var owns_embed_table = false;
            if (d.e.model.weights.input.buffer) |held_buf| {
                embed_table = held_buf;
            } else if (c.tie_embeddings) {
                embed_table = d.view.head.weight;
            } else {
                const emb_t = try input_embedding.weight(&d.e.reader);
                const want_bytes = try std.math.mul(usize, try std.math.mul(usize, c.vocab, c.hidden), 2);
                if (emb_t.dtype != .bf16 or emb_t.bytes.len != want_bytes) return error.MtpUnsupportedEmbedFormat;
                const emb_alloc = try B.allocationBytes(emb_t.bytes.len);
                used = try std.math.add(u64, used, emb_alloc);
                if (used > budget) return error.Qwen4PathDoesNotFit;
                embed_table = try d.e.backend.upload(emb_t.bytes);
                owns_embed_table = true;
            }
            errdefer if (owns_embed_table) d.e.backend.release(embed_table);

            var embed_norm_w: B.Buffer = undefined;
            var owns_embed_norm_w = false;
            if (d.weights.vectors.get("mtp.pre_fc_norm_embedding.weight")) |vec_buf| {
                embed_norm_w = vec_buf;
            } else {
                const raw = std.mem.sliceAsBytes(d.head.embedding_norm);
                used = try std.math.add(u64, used, try B.allocationBytes(raw.len));
                if (used > budget) return error.Qwen4PathDoesNotFit;
                embed_norm_w = try d.e.backend.upload(raw);
                owns_embed_norm_w = true;
            }
            errdefer if (owns_embed_norm_w) d.e.backend.release(embed_norm_w);

            const descs = try a.alloc(mtp_chain.ExpertDesc, d.head.experts.len);
            defer a.free(descs);
            for (d.head.experts, descs) |ex, *dst| {
                dst.* = .{ .gate = ex.gate.weight.gpuAddress(), .up = ex.up.weight.gpuAddress(), .down = ex.down.weight.gpuAddress() };
            }
            const desc_bytes = std.mem.sliceAsBytes(descs);
            used = try std.math.add(u64, used, try B.allocationBytes(desc_bytes.len));
            if (used > budget) return error.Qwen4PathDoesNotFit;
            const experts_desc = try d.e.backend.upload(desc_bytes);
            errdefer d.e.backend.release(experts_desc);

            const ones_host = try a.alloc(u16, c.streams);
            defer a.free(ones_host);
            @memset(ones_host, host.bf16(1));
            const ones_bytes = std.mem.sliceAsBytes(ones_host);
            used = try std.math.add(u64, used, try B.allocationBytes(ones_bytes.len));
            if (used > budget) return error.Qwen4PathDoesNotFit;
            const ones = try d.e.backend.upload(ones_bytes);
            errdefer d.e.backend.release(ones);

            used = try std.math.add(u64, used, try B.allocationBytes(plan.scratch.total_bytes));
            if (used > budget) return error.Qwen4PathDoesNotFit;
            const scratch = try d.e.backend.allocate(plan.scratch.total_bytes);
            errdefer d.e.backend.release(scratch);

            const expert_res_ids: ResIds = if (comptime has_res) blk: {
                const ids = try a.alloc(M.objc.Id, try std.math.mul(usize, d.head.experts.len, 3));
                for (d.head.experts, 0..) |ex, idx| {
                    ids[idx * 3] = ex.gate.weight.id;
                    ids[idx * 3 + 1] = ex.up.weight.id;
                    ids[idx * 3 + 2] = ex.down.weight.id;
                }
                break :blk ids;
            } else {};
            errdefer if (comptime has_res) a.free(expert_res_ids);

            var pipes = try Pipes.load(d.e.backend.device);
            errdefer pipes.deinit();
            return .{
                .pipes = pipes,
                .plan = plan,
                .scratch = scratch,
                .experts_desc = experts_desc,
                .ones = ones,
                .embed_table = embed_table,
                .embed_norm_w = embed_norm_w,
                .owns_embed_table = owns_embed_table,
                .owns_embed_norm_w = owns_embed_norm_w,
                .expert_res_ids = expert_res_ids,
                .bytes = used,
            };
        }

        pub fn deinit(self: *Self, a: std.mem.Allocator, backend: *B) void {
            self.pipes.deinit();
            if (comptime has_res) a.free(self.expert_res_ids);
            backend.release(self.scratch);
            backend.release(self.ones);
            backend.release(self.experts_desc);
            if (self.owns_embed_norm_w) backend.release(self.embed_norm_w);
            if (self.owns_embed_table) backend.release(self.embed_table);
            self.* = undefined;
        }

        /// Executes greedy depth=1..7 drafting in 1 Metal command buffer, 0 intermediate syncs, 1 80-B drain.
        pub fn holdChain(self: *const Self, d: anytype, lane: anytype, depth: u32) !void {
            const c = &d.c;
            var cfg = self.plan.cfg;
            cfg.depth = depth;
            const step_plan = try mtp_chain.ChainPlan.init(cfg);
            const start_pos = lane.state.pos;
            try d.e.gpu.begin();
            var open_cb = true;
            errdefer {
                if (open_cb) d.e.gpu.discard();
                lane.state.poison();
                lane.absorbed = false;
                lane.count = 0;
            }
            try d.e.backend.zero(self.scratch, self.plan.scratch.verify_result_off, mtp_chain.verify_result_bytes);
            const status_buf: Pipes.Buf = .{ .buffer = self.scratch, .offset = self.plan.scratch.status_off };
            const tokens_buf: Pipes.Buf = .{ .buffer = self.scratch, .offset = self.plan.scratch.draft_tokens_off };
            const OpsT = @TypeOf(d.ops());
            const T = OpsT.Tensor;
            const ChainHead = struct {
                pub const Tensor = T;
                o: *OpsT,
                d_ptr: @TypeOf(d),
                rt: *const Self,
                plan: mtp_chain.ChainPlan,
                input: T,
                lane_last: B.Buffer,
                pub fn embed(m: *@This(), _: []const u32, _: usize, _: usize) !T {
                    m.o.hidden = m.input;
                    m.o.layer_mark = m.o.scratch.used;
                    return m.input;
                }
                pub fn hcNorm(m: *@This(), layer: usize, b: hybrid.Boundary, h: T, hidden: usize, eps: f32) !T {
                    return m.o.hcNorm(layer, b, h, hidden, eps);
                }
                pub fn hcProject(m: *@This(), layer: usize, b: hybrid.Boundary, p: hybrid.Projection, x: T) !T {
                    return m.o.hcProject(layer, b, p, x);
                }
                pub fn hcActivate(m: *@This(), x: T, streams: usize) !T {
                    return m.o.hcActivate(x, streams);
                }
                pub fn hcInjection(m: *@This(), x: T, streams: usize) !T {
                    return m.o.hcInjection(x, streams);
                }
                pub fn hcMix(m: *@This(), up: T, normed: T, streams: usize) !T {
                    return m.o.hcMix(up, normed, streams);
                }
                pub fn writeback(m: *@This(), h: T, branch: T, injection: T) !T {
                    return m.o.writeback(h, branch, injection);
                }
                pub fn indexed(m: *@This(), layer: usize, state: anytype, x: T) !T {
                    return m.o.indexed(layer, state, x);
                }
                pub fn delta(_: *@This(), _: usize, _: anytype, _: T) !T {
                    return error.Qwen4LayerKind;
                }
                pub fn ple(_: *@This(), _: usize, _: anytype, _: []const u32, _: T) !T {
                    return error.Qwen4PleMissing;
                }
                pub fn denseProject(_: *@This(), _: usize, _: hybrid.Projection, _: T) !T {
                    return error.Qwen4ProjectionRole;
                }
                pub fn swiglu(m: *@This(), g_t: T, u_t: T) !T {
                    return m.o.swiglu(g_t, u_t);
                }
                pub fn routed(m: *@This(), _: usize, x: T) !T {
                    const l = m.d_ptr.head.layer;
                    const y = try m.d_ptr.arena().take(x.rows, m.d_ptr.c.hidden, .bf16);
                    const last = try x.row(x.rows - 1);
                    const logits = try m.o.project(l.router.?, last);
                    const gate = try m.o.project(l.shared_router.?, last);
                    const dense = l.dense.?;
                    const shared = try m.o.project(dense.down, try m.o.swiglu(try m.o.project(dense.gate, last), try m.o.project(dense.up, last)));
                    const enc = try m.d_ptr.e.gpu.encoder();
                    if (comptime has_res) enc.useResources(m.rt.expert_res_ids, M.ResourceUsage.read);
                    const s_buf: Pipes.Buf = .{ .buffer = m.rt.scratch, .offset = m.rt.plan.scratch.status_off };
                    const p_buf: Pipes.Buf = .{ .buffer = m.rt.scratch, .offset = m.rt.plan.scratch.picks_off };
                    const w_buf: Pipes.Buf = .{ .buffer = m.rt.scratch, .offset = m.rt.plan.scratch.weights_off };
                    const a_buf: Pipes.Buf = .{ .buffer = m.rt.scratch, .offset = m.rt.plan.scratch.acts_off };
                    const exp_buf: Pipes.Buf = .{ .buffer = m.rt.experts_desc };
                    try m.rt.pipes.encodeRoute(enc, m.plan, .{ .logits = bufOf(logits), .picks = p_buf, .weights = w_buf, .status = s_buf });
                    try m.rt.pipes.encodeGateUpSwiglu(enc, m.plan, .{ .x = bufOf(last), .experts = exp_buf, .picks = p_buf, .acts = a_buf, .status = s_buf });
                    try m.rt.pipes.encodeDownCombine(enc, m.plan, .{ .acts = a_buf, .experts = exp_buf, .picks = p_buf, .weights = w_buf, .shared = bufOf(shared), .shared_gate = bufOf(gate), .residual = .{ .buffer = m.lane_last }, .injection = .{ .buffer = m.rt.ones }, .out = bufOf(y), .status = s_buf });
                    return y;
                }
                pub fn head(_: *@This(), x: T) !T {
                    return x;
                }
                pub fn finishLayer(m: *@This(), h: T) !void {
                    return m.o.finishLayer(h);
                }
            };
            var ls: [1]graph.Layer = undefined;
            const geometry = try graph.geometry(c, try graph.layers(c, &ls));
            for (0..depth) |j| {
                try d.arena().rewind(0);
                var ro = d.ops();
                const h = try d.arena().take(1, c.wide(), .bf16);
                try d.e.backend.copy(h.buffer, h.offset, lane.last, 0, c.wide() * 2);
                const normed = try ro.hcNorm(0, .readout, h, c.hidden, c.eps);
                const low = try ro.hcActivate(try ro.hcProject(0, .readout, hybrid.Projection.down, normed), c.streams);
                const mixed = try ro.hcMix(try ro.hcProject(0, .readout, hybrid.Projection.up, low), normed, c.streams);
                try d.e.gpu.projectArgmax(d.arena(), d.view.head, mixed, self.scratch, self.plan.scratch.draft_tokens_off + j * 4);
                if (j + 1 >= depth) break;
                try lane.state.begin(1);
                try d.arena().rewind(0);
                var po = d.ops();
                const enc = try d.e.gpu.encoder();
                try self.pipes.encodeEmbedIndirect(enc, step_plan, @intCast(j), .{
                    .draft_tokens = tokens_buf,
                    .embed_table = .{ .buffer = self.embed_table },
                    .embed_norm_w = .{ .buffer = self.embed_norm_w },
                    .prev_hidden = .{ .buffer = lane.last },
                    .hidden_norm_w = .{ .buffer = d.head.hidden_norm.buffer },
                    .out_embed = .{ .buffer = self.scratch, .offset = self.plan.scratch.out_embed_off },
                    .out_concat = .{ .buffer = self.scratch, .offset = self.plan.scratch.out_concat_off },
                    .status = status_buf,
                });
                const xe: T = .{ .buffer = self.scratch, .offset = self.plan.scratch.out_embed_off, .rows = 1, .width = c.hidden, .kind = .bf16 };
                const embedded = try po.project(d.head.fc_embedding, xe);
                const normed_streams: T = .{ .buffer = self.scratch, .offset = self.plan.scratch.out_concat_off + c.hidden * 2, .rows = c.streams, .width = c.hidden, .kind = .bf16 };
                const streams = try po.project(d.head.fc_hidden, normed_streams);
                const input: T = .{ .buffer = streams.buffer, .offset = streams.offset, .rows = 1, .width = c.wide(), .kind = .bf16 };
                const ones_t: T = .{ .buffer = self.ones, .offset = 0, .rows = 1, .width = c.streams, .kind = .bf16 };
                try d.e.gpu.writeback(input, embedded, ones_t, input);
                var m: ChainHead = .{ .o = &po, .d_ptr = d, .rt = self, .plan = step_plan, .input = input, .lane_last = lane.last };
                _ = try graph.forward(&m, geometry, &lane.state, &.{0});
                const next_h = po.hidden orelse return error.Qwen4ResidualMissing;
                try d.e.backend.copy(lane.last, 0, next_h.buffer, next_h.offset, c.wide() * 2);
                try lane.state.keep(1);
            }
            try d.e.gpu.submit();
            open_cb = false;
            var vr: coupled.VerifyResult = undefined;
            try d.e.backend.read(self.scratch, self.plan.scratch.verify_result_off, std.mem.asBytes(&vr));
            try mtp_chain.validateStatus(vr.status);
            for (0..depth) |j| {
                const tok = vr.committed_tokens[j];
                if (tok >= c.vocab) return error.MtpTokenOutOfBounds;
                lane.held[j] = tok;
                if (j + 1 < depth) lane.state.tokens[start_pos + j] = tok;
            }
            lane.count = depth;
        }
    };
}
