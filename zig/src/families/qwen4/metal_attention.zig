//! Native QSA uses the inference command session for compute and token-major cache blits in one ordered buffer.
const std = @import("std");
const qsa = @import("cuda_attention.zig");
const generation = @import("metal_attention_source.zig");
const batch_qsa = @import("metal_attention_batch.zig");
const stage = @import("metal_attention_stage.zig");
const clef = @import("metal_attention_clef.zig");
const splitk = @import("metal_qsa_splitk.zig");
const Plan = @import("attention_plan.zig").Plan;
const wo = @import("core").weight_only;
pub const source = generation.source;
pub const flash_nax_source: []const u8 = @embedFile("../../../kernels/metal/qwen4/qsa_flash_nax.metal");
/// Pure-copy QSA cache writer replacing per-row blit encoders on queues without Metal 4 BF16 pipelines.
const default_cache_write_source: []const u8 =
    \\#include <metal_stdlib>
    \\using namespace metal;
    \\struct CacheWriteArgs { uint rows; uint start; uint kv; uint proj_w; uint index_dim; uint v_off; uint ik_off; uint write_k; };
    \\kernel void qwen4_qsa_cache_write_u16(const device ushort* GP [[buffer(0)]],
    \\                                      const device ushort* Kin [[buffer(1)]],
    \\                                      device ushort* Kc [[buffer(2)]],
    \\                                      device ushort* Vc [[buffer(3)]],
    \\                                      device ushort* Ic [[buffer(4)]],
    \\                                      constant CacheWriteArgs& a [[buffer(5)]],
    \\                                      uint3 tgid [[threadgroup_position_in_grid]],
    \\                                      uint tid [[thread_index_in_threadgroup]]) {
    \\    const uint h = tgid.x;
    \\    const uint r = tgid.y;
    \\    if (r >= a.rows) return;
    \\    if (h < a.kv) {
    \\        const ulong dst = (ulong(a.start + r) * a.kv + h) * 256u + tid;
    \\        if (a.write_k != 0u) Kc[dst] = Kin[(ulong(r) * a.kv + h) * 256u + tid];
    \\        Vc[dst] = GP[ulong(r) * a.proj_w + a.v_off + h * 256u + tid];
    \\    } else {
    \\        const ulong src = ulong(r) * a.proj_w + a.ik_off;
    \\        const ulong dst = ulong(a.start + r) * a.index_dim;
    \\        for (uint d = tid; d < a.index_dim; d += 256u) Ic[dst + d] = GP[src + d];
    \\    }
    \\}
;
const FlashArgs = extern struct { rows: u32, start: u32, heads: u32, kv: u32, proj_w: u32, round_mid: u32, scale: f32, pad0: u32 = 0 };
const SparseArgs = extern struct { rows: u32, heads: u32, kv: u32, proj_w: u32, ids_stride: u32, round_mid: u32, scale: f32, row_off: u32 = 0 };
const IdxScoresArgs = extern struct { rows: u32, nb: u32, widest: u32, top: u32 };
pub const Sizes = struct { bytes: [18]usize, score_stride: usize };
pub fn sizes(g: qsa.Geometry, p: qsa.Call) !Sizes {
    return sizesWithAdapt(g, p, try splitk.requested());
}
pub fn sizesWithAdapt(g: qsa.Geometry, p: qsa.Call, adapt: bool) !Sizes {
    if (!adapt) return sizesForParts(g, p, generation.parts);
    try generation.validate(g);
    const z = try qsa.capacitySizes(g, p);
    const base_slots = try std.math.mul(usize, p.rows, generation.parts);
    const adapt_slots = try std.math.mul(usize, @min(p.rows, splitk.max_adapt_rows), splitk.canonical_slots);
    const part = try std.math.mul(usize, @max(base_slots, adapt_slots), g.heads);
    return .{ .score_stride = z.score_stride, .bytes = .{
        z.bytes[0],  1024,                                                                1024,        g.index_dim * 4,                        g.index_dim * 4,                      (3 + g.rotary / 2) * 4,
        z.bytes[7],  try std.math.mul(usize, try std.math.mul(usize, p.rows, g.kv), 512), z.bytes[8],  z.bytes[9],                             z.bytes[10],                          z.bytes[11],
        z.bytes[12], z.bytes[13],                                                         z.bytes[14], try std.math.mul(usize, part, 256 * 4), try std.math.mul(usize, part, 2 * 4), z.bytes[20],
    } };
}
pub fn sizesForParts(g: qsa.Geometry, p: qsa.Call, parts: usize) !Sizes {
    if (parts == 0 or parts > splitk.canonical_slots) return error.Qwen4AttentionShape;
    try generation.validate(g);
    const z = try qsa.capacitySizes(g, p);
    const part = try std.math.mul(usize, try std.math.mul(usize, p.rows, g.heads), parts);
    return .{ .score_stride = z.score_stride, .bytes = .{
        z.bytes[0],  1024,                                                                1024,        g.index_dim * 4,                        g.index_dim * 4,                      (3 + g.rotary / 2) * 4,
        z.bytes[7],  try std.math.mul(usize, try std.math.mul(usize, p.rows, g.kv), 512), z.bytes[8],  z.bytes[9],                             z.bytes[10],                          z.bytes[11],
        z.bytes[12], z.bytes[13],                                                         z.bytes[14], try std.math.mul(usize, part, 256 * 4), try std.math.mul(usize, part, 2 * 4), z.bytes[20],
    } };
}
pub fn Kernels(comptime metal: type) type {
    return struct {
        const Self = @This();
        const has_clef = clef.enabled and @hasDecl(metal, "built");
        const Clef = if (has_clef) clef.Kernels(metal) else void;
        pub fn enableClef(k: *Self) !void {
            if (comptime has_clef) {
                if (k.decision == null) k.decision = try Clef.load(k.device, k.geometry);
            }
        }
        pub const View = struct { buffer: metal.Buffer, offset: usize = 0, len: usize };
        pub const Mrope = struct { pos3: []const i32, block_pos3: []const i32 };
        pub const names = generation.names;
        decision: ?Clef = null,
        device: metal.Device,
        geometry: qsa.Geometry,
        pipes: [6]metal.Pipeline = undefined,
        mrope_pipes: [2]metal.Pipeline = undefined,
        flash_nax: ?metal.Pipeline = null,
        sparse_nax: ?metal.Pipeline = null,
        idx_scores_nax: ?metal.Pipeline = null,
        default_cache_pipe: ?metal.Pipeline = null,
        prep_cache_batch: ?metal.Pipeline = null,
        batch_p16: ?metal.Pipeline = null,
        batch_h1: ?metal.Pipeline = null,
        /// TF_Q4_ROWPAR_QKN: prep that also writes the cache rows; null unless the switch is set.
        stage_pipe: ?metal.Pipeline = null,
        /// TF_QWEN4_QSA_SPLITK_ADAPT: adaptive exact-BF16 32/64 split-K pipelines; null unless opted in.
        splitk_adapt: ?splitk.Pipes(metal) = null,
        gpu_profile: splitk.GpuProfile = .unknown,
        count: usize = 0,
        mrope_count: usize = 0,
        pub fn load(a: std.mem.Allocator, device: metal.Device, g: qsa.Geometry) !Self {
            return loadMetal4(a, device, g, false);
        }
        pub fn loadMetal4(a: std.mem.Allocator, device: metal.Device, g: qsa.Geometry, metal4: bool) !Self {
            const text = try source(a, g);
            defer a.free(text);
            const lib = try metal.Library.fromSource(device, text, metal.CompileOptions.mlx());
            defer lib.deinit();
            var out: Self = .{ .device = device, .geometry = g };
            errdefer out.deinit();
            for (names, 0..) |name, i| {
                out.pipes[i] = try metal.Pipeline.init(device, lib, name, false);
                out.count += 1;
                const n: usize = if (i == 3) 1024 else if (i == 1) 128 else 256;
                if (out.pipes[i].maxThreads() < n or out.pipes[i].simdWidth() != 32) return error.Qwen4AttentionThreads;
            }
            const mrope_text = try generation.mropeSource(a, g);
            defer a.free(mrope_text);
            const mrope_lib = try metal.Library.fromSource(device, mrope_text, metal.CompileOptions.mlx());
            defer mrope_lib.deinit();
            for ([_][]const u8{ "qwen4_attn_prep_mrope", "qwen4_idx_pool_mrope" }, [_]usize{ 256, 128 }, 0..) |name, n, i| {
                out.mrope_pipes[i] = try metal.Pipeline.init(device, mrope_lib, name, false);
                out.mrope_count += 1;
                if (out.mrope_pipes[i].maxThreads() < n or out.mrope_pipes[i].simdWidth() != 32) return error.Qwen4AttentionThreads;
            }
            if (comptime @hasDecl(metal.ComputeEncoder, "useResources") and @hasField(metal.Buffer, "id")) {
                if (batch_qsa.source(a, g)) |bsrc| {
                    defer a.free(bsrc);
                    if (metal.Library.fromSource(device, bsrc, metal.CompileOptions.mlx())) |blib| {
                        defer blib.deinit();
                        if (metal.Pipeline.init(device, blib, batch_qsa.prep_batch_name, false)) |p| {
                            if (p.maxThreads() >= 256 and p.simdWidth() == 32) out.prep_cache_batch = p else p.deinit();
                        } else |_| {}
                        if (metal.Pipeline.init(device, blib, batch_qsa.attn_p16_name, false)) |p| {
                            if (p.maxThreads() >= 256 and p.simdWidth() == 32) out.batch_p16 = p else p.deinit();
                        } else |_| {}
                        if (metal.Pipeline.init(device, blib, batch_qsa.attn_h1_name, false)) |p| {
                            if (p.maxThreads() >= 256 and p.simdWidth() == 32) out.batch_h1 = p else p.deinit();
                        } else |_| {}
                    } else |_| {}
                } else |_| {}
            }
            if (try stage.chosen()) try out.loadStage(a, g);
            if (try splitk.requested()) try out.loadSplitkAdapt();
            if (comptime @hasDecl(metal.Library, "fromSourceNoLog") and @hasDecl(metal.Pipeline, "initOptional")) {
                if (metal.Library.fromSourceNoLog(device, default_cache_write_source, metal.CompileOptions.mlx())) |clib| {
                    defer clib.deinit();
                    if (metal.Pipeline.initOptional(device, clib, "qwen4_qsa_cache_write_u16", false)) |cp| {
                        if (cp.maxThreads() >= 256 and cp.simdWidth() == 32) out.default_cache_pipe = cp else cp.deinit();
                    } else |_| {}
                } else |_| {}
            }
            if (metal4) if (comptime @hasDecl(metal.Device, "tensorUnits") and @hasDecl(metal.Library, "fromSourceNoLog") and @hasDecl(metal.Pipeline, "initOptional")) {
                if (device.tensorUnits()) {
                    if (metal.Library.fromSourceNoLog(device, flash_nax_source, metal.CompileOptions.mlx())) |flib| {
                        defer flib.deinit();
                        if (metal.Pipeline.initOptional(device, flib, "qwen4_qsa_flash_nax", false)) |fp| {
                            if (fp.maxThreads() >= 128) out.flash_nax = fp else fp.deinit();
                        } else |_| {}
                        if (metal.Pipeline.initOptional(device, flib, "qwen4_qsa_sparse_flash_nax", false)) |sp| {
                            if (sp.maxThreads() >= 128) out.sparse_nax = sp else sp.deinit();
                        } else |_| {}
                        if (metal.Pipeline.initOptional(device, flib, "qwen4_qsa_idx_scores_nax", false)) |ip| {
                            if (ip.maxThreads() >= 128) out.idx_scores_nax = ip else ip.deinit();
                        } else |_| {}
                    } else |_| {}
                }
            };
            return out;
        }
        /// Compiles the staged prep for this geometry; a compile failure fails the load, as other prep kernels do.
        pub fn loadStage(k: *Self, a: std.mem.Allocator, g: qsa.Geometry) !void {
            const text = try stage.source(a, g);
            defer a.free(text);
            const lib = try metal.Library.fromSource(k.device, text, metal.CompileOptions.mlx());
            defer lib.deinit();
            const p = try metal.Pipeline.init(k.device, lib, stage.name, false);
            if (p.maxThreads() < stage.threads or p.simdWidth() != 32) {
                p.deinit();
                return error.Qwen4AttentionThreads;
            }
            k.stage_pipe = p;
        }
        /// Compiles opt-in adaptive exact-BF16 split-K (32/64 splits) kernels for long selected KV tails.
        pub fn loadSplitkAdapt(k: *Self) !void {
            k.gpu_profile = splitk.GpuProfile.detect(k.device);
            k.splitk_adapt = try splitk.Pipes(metal).load(k.device);
        }
        /// The owner drains its inference session before releasing pipelines referenced by earlier encoders.
        pub fn deinit(k: *Self) void {
            if (comptime has_clef) if (k.decision) |*c| c.deinit();
            if (k.splitk_adapt) |*sp| sp.deinit();
            if (k.stage_pipe) |p| p.deinit();
            if (k.batch_h1) |p| p.deinit();
            if (k.batch_p16) |p| p.deinit();
            if (k.prep_cache_batch) |p| p.deinit();
            if (k.default_cache_pipe) |cp| cp.deinit();
            if (k.idx_scores_nax) |ip| ip.deinit();
            if (k.sparse_nax) |sp| sp.deinit();
            if (k.flash_nax) |fp| fp.deinit();
            for (k.mrope_pipes[0..k.mrope_count]) |pipe| pipe.deinit();
            for (k.pipes[0..k.count]) |pipe| pipe.deinit();
            k.* = undefined;
        }
        fn bind(e: metal.ComputeEncoder, views: []const View, indices: []const usize) void {
            for (views, indices) |v, i| e.setBuffer(v.buffer, v.offset, i);
        }
        fn ints(e: metal.ComputeEncoder, values: []const i32, index: usize) void {
            e.setBytes(std.mem.sliceAsBytes(values), index);
        }
        fn intsSlot(meta: ?metal.Buffer, stride: usize, e: metal.ComputeEncoder, slot: usize, values: []const i32, index: usize) !void {
            if (values.len <= 1024) {
                e.setBytes(std.mem.sliceAsBytes(values), index);
                return;
            }
            if (comptime !@hasDecl(metal.Buffer, "contents")) return error.Qwen4AttentionBuffer;
            const mb = meta orelse return error.Qwen4AttentionBuffer;
            const off = slot * stride * @sizeOf(i32);
            const src = std.mem.sliceAsBytes(values);
            @memcpy(mb.contents()[off .. off + src.len], src);
            e.setBuffer(mb, off, index);
        }
        const CacheArgs = extern struct { rows: u32, start: u32, kv: u32, proj_w: u32, index_dim: u32, v_off: u32, ik_off: u32, write_k: u32 = 1 };
        const MergeArgs = extern struct { rows: u32, heads: u32, parts: u32, proj_w: u32, round_mid: u32, pad0: u32 = 0 };
        pub fn encode(k: *const Self, session: anytype, p: qsa.Call, v: [18]View) !void {
            return k.encodeFastMrope(session, p, v, null, null, null, 0, false, null);
        }
        pub fn encodeMrope(k: *const Self, session: anytype, p: qsa.Call, v: [18]View, mrope: ?Mrope) !void {
            return k.encodeFastMrope(session, p, v, null, null, null, 0, false, mrope);
        }
        pub fn encodeFast(
            k: *const Self,
            session: anytype,
            p: qsa.Call,
            v: [18]View,
            cache_pipe: ?metal.Pipeline,
            merge_pipe: ?metal.Pipeline,
            gated_out: ?View,
            round_mid: u32,
            need_scores: bool,
        ) !void {
            return k.encodeFastMrope(session, p, v, cache_pipe, merge_pipe, gated_out, round_mid, need_scores, null);
        }
        pub fn encodeFastMrope(
            k: *const Self,
            session: anytype,
            p: qsa.Call,
            v: [18]View,
            cache_pipe: ?metal.Pipeline,
            merge_pipe: ?metal.Pipeline,
            gated_out: ?View,
            round_mid: u32,
            need_scores: bool,
            mrope: ?Mrope,
        ) !void {
            const g = k.geometry;
            const z = try sizesForParts(g, p, generation.parts);
            const plan = try Plan.init(g, p);
            // All range, context and alias admission precedes the first encoder or cache write.
            if (session.queue.deviceId() != k.device.id) return error.Qwen4AttentionContext;
            var ranges: [18]wo.Range = undefined;
            for (v, z.bytes, 0..) |view, need, i| {
                if (view.buffer.deviceId() != k.device.id) return error.Qwen4AttentionContext;
                if (view.offset > view.buffer.length() or view.len > view.buffer.length() - view.offset or view.len < need) return error.Qwen4AttentionBuffer;
                const ptr = try std.math.add(usize, @intCast(view.buffer.gpuAddress()), view.offset);
                const alignment: usize = if (i == 0 or i == 17) 2 else if (i >= 6 and i <= 12) 16 else 4;
                if (ptr == 0 or ptr % alignment != 0) return error.Qwen4AttentionAlignment;
                _ = try std.math.add(usize, ptr, view.len);
                ranges[i] = .{ .address = ptr, .len = view.len };
            }
            for (6..18) |i| for (0..i) |j| {
                const x = ranges[i];
                const y = ranges[j];
                if (if (x.address <= y.address) y.address - x.address < x.len else x.address - y.address < y.len) return error.Qwen4AttentionAlias;
            };
            if (comptime has_clef) if (k.decision) |*c| {
                // The tracer needs 16 softmax partials. Clef's single pass over absolute key tiles has none.
                if (need_scores) return error.Clef2AttentionTraceUnsupported;
                return c.encode(try session.encoder(), k.pipes[3], &plan, z.score_stride, try g.ids(), v, gated_out, mrope);
            };
            const staged = stage.applies(k.stage_pipe != null, cache_pipe != null, mrope != null, need_scores);
            const eff_cache_pipe = cache_pipe orelse k.default_cache_pipe;
            const direct_k = (eff_cache_pipe != null and !need_scores) or staged;
            const k_dst: View = if (direct_k) .{
                .buffer = v[8].buffer,
                .offset = v[8].offset + p.start * g.kv * 256 * 2,
                .len = p.rows * g.kv * 256 * 2,
            } else v[7];
            const meta: ?metal.Buffer = if (comptime @hasDecl(metal.Device, "buffer"))
                if (p.rows > 1024) try k.device.buffer(5 * p.rows * @sizeOf(i32), metal.ResourceOptions.shared) else null
            else
                null;
            defer if (comptime @hasDecl(metal.Buffer, "deinit")) if (meta) |mb| mb.deinit();
            var e = try session.encoder();
            if (mrope) |mr| {
                if (mr.pos3.len < p.rows * 3) return error.Qwen4AttentionBuffer;
                e.setPipeline(k.mrope_pipes[0]);
                bind(e, &.{ v[0], v[1], v[2], v[3], v[5], v[6], k_dst, v[10] }, &.{ 0, 2, 3, 4, 6, 7, 8, 9 });
                ints(e, mr.pos3[0 .. p.rows * 3], 1);
            } else {
                e.setPipeline(if (staged) k.stage_pipe.? else k.pipes[0]);
                bind(e, &.{ v[0], v[1], v[2], v[3], v[5], v[6], k_dst, v[10] }, &.{ 0, 2, 3, 4, 6, 7, 8, 9 });
                try intsSlot(meta, p.rows, e, 0, plan.positions[0..p.rows], 1);
            }
            const extra: usize = if (staged) stage.extraGroups(g) else 0;
            if (staged) {
                const kv_row = g.kv * 256 * 2;
                e.setBuffer(v[9].buffer, v[9].offset + p.start * kv_row, 10);
                e.setBuffer(v[11].buffer, v[11].offset + p.start * g.index_dim * 2, 11);
            }
            e.setBytes(std.mem.asBytes(&p.eps), 5);
            e.dispatchGroups(metal.Size.of(1, g.heads + g.kv + g.index_heads + extra, p.rows), metal.Size.of(256, 1, 1));
            if (!direct_k or staged) e.barrier();
            if (staged) {} else if (eff_cache_pipe) |cp| {
                const ca: CacheArgs = .{
                    .rows = @intCast(p.rows),
                    .start = @intCast(p.start),
                    .kv = @intCast(g.kv),
                    .proj_w = @intCast(g.projectionWidth()),
                    .index_dim = @intCast(g.index_dim),
                    .v_off = @intCast((2 * g.heads + g.kv) * 256),
                    .ik_off = @intCast(2 * (g.heads + g.kv) * 256 + g.index_heads * g.index_dim),
                    .write_k = @intFromBool(!direct_k),
                };
                e.setPipeline(cp);
                bind(e, &.{ v[0], v[7], v[8], v[9], v[11] }, &.{ 0, 1, 2, 3, 4 });
                e.setBytes(std.mem.asBytes(&ca), 5);
                e.dispatchGroups(metal.Size.of(g.kv + 1, p.rows, 1), metal.Size.of(256, 1, 1));
                e.barrier();
            } else {
                const kv_row = g.kv * 256 * 2;
                try session.copy(v[8].buffer, v[8].offset + p.start * kv_row, v[7].buffer, v[7].offset, p.rows * kv_row);
                for (0..p.rows) |r| {
                    const pack_row = v[0].offset + r * g.projectionWidth() * 2;
                    try session.copy(v[9].buffer, v[9].offset + (p.start + r) * kv_row, v[0].buffer, pack_row + (2 * g.heads + g.kv) * 256 * 2, kv_row);
                    try session.copy(v[11].buffer, v[11].offset + (p.start + r) * g.index_dim * 2, v[0].buffer, pack_row + (2 * (g.heads + g.kv) * 256 + g.index_heads * g.index_dim) * 2, g.index_dim * 2);
                }
                e = try session.encoder();
            }
            if (plan.pool_count > 0) {
                if (mrope) |mr| {
                    if (mr.block_pos3.len < plan.pool_count * 3) return error.Qwen4AttentionBuffer;
                    e.setPipeline(k.mrope_pipes[1]);
                    bind(e, &.{ v[11], v[4], v[5] }, &.{ 0, 2, 4 });
                    const first: i32 = @intCast(plan.first_pool);
                    e.setBytes(std.mem.asBytes(&first), 1);
                    e.setBytes(std.mem.asBytes(&p.eps), 3);
                    e.setBuffer(v[12].buffer, v[12].offset + plan.first_pool * g.index_dim * 2, 5);
                    ints(e, mr.block_pos3[0 .. plan.pool_count * 3], 6);
                } else {
                    e.setPipeline(k.pipes[1]);
                    bind(e, &.{ v[11], v[4], v[5] }, &.{ 0, 2, 4 });
                    const first: i32 = @intCast(plan.first_pool);
                    e.setBytes(std.mem.asBytes(&first), 1);
                    e.setBytes(std.mem.asBytes(&p.eps), 3);
                    e.setBuffer(v[12].buffer, v[12].offset + plan.first_pool * g.index_dim * 2, 5);
                }
                e.dispatchGroups(metal.Size.of(1, plan.pool_count, 1), metal.Size.of(128, 1, 1));
                e.barrier();
            }
            // Scores and select write only for rows past top complete blocks, and parts reads ids only there.
            var widest: usize = 0;
            if (need_scores) {
                widest = z.score_stride;
            } else {
                for (plan.complete[0..p.rows], plan.sparse[0..p.rows]) |blocks, sparse| {
                    if (sparse != 0) widest = @max(widest, @as(usize, @intCast(blocks)));
                }
            }
            if (widest > 0) {
                const shape = [_]i32{ @intCast(p.rows), @intCast(z.score_stride) };
                if (p.rows >= 16 and g.index_heads == 4 and g.index_dim == 128 and !need_scores) {
                    if (k.idx_scores_nax) |ip| {
                        const ia: IdxScoresArgs = .{
                            .rows = @intCast(p.rows),
                            .nb = @intCast(z.score_stride),
                            .widest = @intCast(widest),
                            .top = @intCast(g.top),
                        };
                        e.setPipeline(ip);
                        bind(e, &.{ v[10], v[12], v[13] }, &.{ 0, 1, 3 });
                        try intsSlot(meta, p.rows, e, 1, plan.complete[0..p.rows], 2);
                        e.setBytes(std.mem.asBytes(&ia), 4);
                        e.dispatchGroups(metal.Size.of((widest + 63) / 64, (p.rows + 15) / 16, 1), metal.Size.of(128, 1, 1));
                    } else {
                        e.setPipeline(k.pipes[2]);
                        bind(e, &.{ v[10], v[12], v[13] }, &.{ 0, 2, 5 });
                        ints(e, &.{@intCast(p.rows)}, 1);
                        ints(e, &.{@intCast(z.score_stride)}, 3);
                        try intsSlot(meta, p.rows, e, 1, plan.complete[0..p.rows], 4);
                        e.dispatchGroups(metal.Size.of((widest + 7) / 8, (p.rows + 7) / 8, 1), metal.Size.of(256, 1, 1));
                    }
                } else {
                    e.setPipeline(k.pipes[2]);
                    bind(e, &.{ v[10], v[12], v[13] }, &.{ 0, 2, 5 });
                    ints(e, &.{@intCast(p.rows)}, 1);
                    ints(e, &.{@intCast(z.score_stride)}, 3);
                    try intsSlot(meta, p.rows, e, 1, plan.complete[0..p.rows], 4);
                    e.dispatchGroups(metal.Size.of((widest + 7) / 8, (p.rows + 7) / 8, 1), metal.Size.of(256, 1, 1));
                }
                e.barrier();
                e.setPipeline(k.pipes[3]);
                bind(e, &.{ v[13], v[14] }, &.{ 0, 4 });
                ints(e, &shape, 1);
                try intsSlot(meta, p.rows, e, 1, plan.complete[0..p.rows], 2);
                try intsSlot(meta, p.rows, e, 2, plan.ends[0..p.rows], 3);
                e.dispatchGroups(metal.Size.of(p.rows, 1, 1), metal.Size.of(1024, 1, 1));
                e.barrier();
            }
            if (widest == 0 and p.rows >= 32 and !need_scores) if (k.flash_nax) |fp| if (gated_out) |go| {
                const fa: FlashArgs = .{
                    .rows = @intCast(p.rows),
                    .start = @intCast(p.start),
                    .heads = @intCast(g.heads),
                    .kv = @intCast(g.kv),
                    .proj_w = @intCast(g.projectionWidth()),
                    .round_mid = round_mid,
                    .scale = 0.0625,
                };
                e.setPipeline(fp);
                bind(e, &.{ v[6], v[8], v[9], v[0], go }, &.{ 0, 1, 2, 3, 4 });
                e.setBytes(std.mem.asBytes(&fa), 5);
                e.dispatchGroups(metal.Size.of(g.heads, (p.rows + 31) / 32, 1), metal.Size.of(128, 1, 1));
                e.barrier();
                return;
            };
            if (widest > 0 and p.rows >= 32 and !need_scores and g.heads / g.kv <= 8) if (k.sparse_nax) |sp| if (gated_out) |go| {
                var first_sparse: usize = 0;
                while (first_sparse < p.rows and plan.sparse[first_sparse] == 0) : (first_sparse += 1) {}
                var sparse_off: usize = 0;
                if (first_sparse >= 32) if (k.flash_nax) |fp| {
                    const fa: FlashArgs = .{
                        .rows = @intCast(first_sparse),
                        .start = @intCast(p.start),
                        .heads = @intCast(g.heads),
                        .kv = @intCast(g.kv),
                        .proj_w = @intCast(g.projectionWidth()),
                        .round_mid = round_mid,
                        .scale = 0.0625,
                    };
                    e.setPipeline(fp);
                    bind(e, &.{ v[6], v[8], v[9], v[0], go }, &.{ 0, 1, 2, 3, 4 });
                    e.setBytes(std.mem.asBytes(&fa), 5);
                    e.dispatchGroups(metal.Size.of(g.heads, (first_sparse + 31) / 32, 1), metal.Size.of(128, 1, 1));
                    sparse_off = first_sparse;
                };
                if (sparse_off < p.rows) {
                    const sa: SparseArgs = .{
                        .rows = @intCast(p.rows),
                        .heads = @intCast(g.heads),
                        .kv = @intCast(g.kv),
                        .proj_w = @intCast(g.projectionWidth()),
                        .ids_stride = @intCast(try g.ids()),
                        .round_mid = round_mid,
                        .scale = 0.0625,
                        .row_off = @intCast(sparse_off),
                    };
                    e.setPipeline(sp);
                    bind(e, &.{ v[6], v[8], v[9], v[0], v[14], go }, &.{ 0, 1, 2, 3, 4, 7 });
                    try intsSlot(meta, p.rows, e, 3, plan.keys[0..p.rows], 5);
                    try intsSlot(meta, p.rows, e, 4, plan.sparse[0..p.rows], 6);
                    e.setBytes(std.mem.asBytes(&sa), 8);
                    e.dispatchGroups(metal.Size.of(g.kv, p.rows - sparse_off, 1), metal.Size.of(128, 1, 1));
                }
                e.barrier();
                return;
            };
            if (k.splitk_adapt) |*sp| if (!need_scores and p.rows <= splitk.max_adapt_rows) {
                var max_keys: u32 = 0;
                for (plan.keys[0..p.rows]) |nk| if (nk > 0) {
                    max_keys = @max(max_keys, @as(u32, @intCast(nk)));
                };
                if (splitk.SplitkPlan.init(.{
                    .enabled = true,
                    .kv_format = .bf16,
                    .gpu = k.gpu_profile,
                    .rows = @intCast(p.rows),
                    .heads = @intCast(g.heads),
                    .kv = @intCast(g.kv),
                    .max_keys = max_keys,
                    .ids_stride = @intCast(try g.ids()),
                    .capacity = @intCast(p.capacity),
                    .proj_w = @intCast(g.projectionWidth()),
                    .round_mid = round_mid != 0,
                    .scale = 0.0625,
                    .apply_gate = gated_out != null,
                    .max_po_bytes = v[15].len,
                    .max_pm_bytes = v[16].len,
                })) |sp_plan| {
                    if (sp_plan.scratch_layout == .canonical_128 and sp_plan.parts > generation.parts) {
                        e.setPipeline(sp.parts_pipe);
                        bind(e, &.{ v[6], v[8], v[9], v[14], v[15], v[16] }, &.{ 0, 1, 2, 3, 6, 7 });
                        try intsSlot(meta, p.rows, e, 3, plan.keys[0..p.rows], 4);
                        try intsSlot(meta, p.rows, e, 4, plan.sparse[0..p.rows], 5);
                        e.setBytes(std.mem.asBytes(&sp_plan.args), 8);
                        e.dispatchGroups(metal.Size.of(g.heads, p.rows, sp_plan.parts), metal.Size.of(sp_plan.parts_tg_threads, 1, 1));
                        e.barrier();
                        const dst = gated_out orelse v[17];
                        e.setPipeline(sp.merge_pipe);
                        bind(e, &.{ v[15], v[16], v[0], dst }, &.{ 0, 1, 2, 3 });
                        e.setBytes(std.mem.asBytes(&sp_plan.args), 4);
                        e.dispatchGroups(metal.Size.of(g.heads, p.rows, 1), metal.Size.of(splitk.merge_threads, 1, 1));
                        e.barrier();
                        return;
                    }
                } else |_| {}
            };
            e.setPipeline(k.pipes[4]);
            bind(e, &.{ v[6], v[8], v[9], v[14], v[15], v[16] }, &.{ 0, 1, 3, 4, 9, 10 });
            ints(e, &.{ 1, @intCast(g.kv), @intCast(p.capacity), 256 }, 2);
            ints(e, &.{ @intCast(p.rows), @intCast(try g.ids()) }, 5);
            try intsSlot(meta, p.rows, e, 3, plan.keys[0..p.rows], 6);
            try intsSlot(meta, p.rows, e, 4, plan.sparse[0..p.rows], 7);
            const scale: f32 = 0.0625;
            e.setBytes(std.mem.asBytes(&scale), 8);
            e.dispatchGroups(metal.Size.of(g.heads, p.rows, generation.parts), metal.Size.of(256, 1, 1));
            e.barrier();
            if (merge_pipe) |mp| if (gated_out) |go| {
                const ma: MergeArgs = .{
                    .rows = @intCast(p.rows),
                    .heads = @intCast(g.heads),
                    .parts = @intCast(generation.parts),
                    .proj_w = @intCast(g.projectionWidth()),
                    .round_mid = round_mid,
                };
                e.setPipeline(mp);
                bind(e, &.{ v[15], v[16], v[0], go }, &.{ 0, 1, 2, 3 });
                e.setBytes(std.mem.asBytes(&ma), 4);
                e.dispatchGroups(metal.Size.of(g.heads, p.rows, 1), metal.Size.of(256, 1, 1));
                e.barrier();
                return;
            };
            e.setPipeline(k.pipes[5]);
            bind(e, &.{ v[15], v[16], v[0], v[17] }, &.{ 0, 1, 2, 3 });
            e.dispatchGroups(metal.Size.of(1, g.heads, p.rows), metal.Size.of(256, 1, 1));
            e.barrier();
        }
    };
}
