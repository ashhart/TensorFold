//! Sampling and greedy picks reuse the maintained Metal kernels; metadata copies follow the inference queue.
const std = @import("std");
const coupled = @import("metal_coupled_verify.zig");
pub const penalty_source =
    \\#include <metal_stdlib>
    \\using namespace metal;
    \\kernel void q4_penalize_rows(device bfloat* logits [[buffer(0)]], device const uint* row [[buffer(1)]],
    \\    device const uint* tok [[buffer(2)]], device const float* sub [[buffer(3)]],
    \\    constant uint2& c [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    \\  if (i >= c.y) return;
    \\  device bfloat* x = logits + ulong(row[i]) * c.x + tok[i];
    \\  *x = bfloat(float(*x) - sub[i]);
    \\}
;
const fast_argmax_src =
    \\
    \\// bf16 words ordered as integers (#11478): both zeros tie at 0x8000; a NaN poisons its row (0xffffffff)
    \\inline uint q4_key(uint u) { return (u & 0x8000u) ? (0x10000u - u) : (u ^ 0x8000u); }
    \\inline bool q4_nan(uint u) { return (u & 0x7fffu) > 0x7f80u; }
    \\[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_argmax_p1(
    \\    device const bfloat* logits [[buffer(0)]], device uint* pv [[buffer(1)]], device uint* pi [[buffer(2)]],
    \\    constant uint2& vc [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]],
    \\    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    \\    uint lane [[thread_index_in_simdgroup]]) {
    \\  threadgroup uint vb[8]; threadgroup uint va[8];
    \\  const uint V = vc.x, chunks = vc.y;
    \\  const uint ch_sz = ((V + chunks - 1u) / chunks + 3u) & ~3u;
    \\  const uint beg = tg.x * ch_sz, end = min(beg + ch_sz, V);
    \\  device const ushort* x = reinterpret_cast<device const ushort*>(logits) + ulong(tg.y) * V;
    \\  const bool aligned4 = (V & 3u) == 0u;
    \\  uint best = 0u; uint at = 0xffffffffu; bool has_nan = false;
    \\  for (uint i = beg + tid * 4u; i < end; i += 1024u) {
    \\    if (aligned4 && i + 3u < end) {
    \\      const ushort4 w = *(const device ushort4*)(x + i);
    \\      if (q4_nan(w.x) || q4_nan(w.y) || q4_nan(w.z) || q4_nan(w.w)) {
    \\        has_nan = true;
    \\      } else if (!has_nan) {
    \\        const uint4 v = uint4(q4_key(w.x), q4_key(w.y), q4_key(w.z), q4_key(w.w));
    \\        if (v.x > best || (v.x == best && i < at)) { best = v.x; at = i; }
    \\        if (v.y > best || (v.y == best && i + 1u < at)) { best = v.y; at = i + 1u; }
    \\        if (v.z > best || (v.z == best && i + 2u < at)) { best = v.z; at = i + 2u; }
    \\        if (v.w > best || (v.w == best && i + 3u < at)) { best = v.w; at = i + 3u; }
    \\      }
    \\    } else {
    \\      const uint lim = min(i + 4u, end);
    \\      for (uint k = i; k < lim; ++k) {
    \\        const uint s = x[k];
    \\        if (q4_nan(s)) {
    \\          has_nan = true;
    \\        } else if (!has_nan && (q4_key(s) > best || (q4_key(s) == best && k < at))) {
    \\          best = q4_key(s); at = k;
    \\        }
    \\      }
    \\    }
    \\  }
    \\  if (has_nan) { best = 0xffffffffu; at = 0xffffffffu; }
    \\  for (ushort o = 16; o > 0; o >>= 1) {
    \\    const uint ob = simd_shuffle_xor(best, o); const uint oa = simd_shuffle_xor(at, o);
    \\    if (ob == 0xffffffffu) { best = 0xffffffffu; at = 0xffffffffu; }
    \\    else if (best != 0xffffffffu && (ob > best || (ob == best && oa < at))) { best = ob; at = oa; }
    \\  }
    \\  if (lane == 0u) { vb[sg] = best; va[sg] = at; }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  if (sg == 0u && lane < 8u) {
    \\    best = vb[lane]; at = va[lane];
    \\    for (ushort o = 4; o > 0; o >>= 1) {
    \\      const uint ob = simd_shuffle_xor(best, o); const uint oa = simd_shuffle_xor(at, o);
    \\      if (ob == 0xffffffffu) { best = 0xffffffffu; at = 0xffffffffu; }
    \\      else if (best != 0xffffffffu && (ob > best || (ob == best && oa < at))) { best = ob; at = oa; }
    \\    }
    \\    if (lane == 0u) { pv[tg.y * chunks + tg.x] = best; pi[tg.y * chunks + tg.x] = at; }
    \\  }
    \\}
    \\[[kernel, max_total_threads_per_threadgroup(32)]] void qwen4_argmax_p2(
    \\    device const uint* pv [[buffer(0)]], device const uint* pi [[buffer(1)]], device uint* out [[buffer(2)]],
    \\    constant uint& chunks [[buffer(3)]], uint row [[threadgroup_position_in_grid]],
    \\    uint lane [[thread_index_in_simdgroup]]) {
    \\  uint best = 0u; uint at = 0xffffffffu;
    \\  for (uint i = lane; i < chunks; i += 32u) {
    \\    const uint v = pv[row * chunks + i]; const uint id = pi[row * chunks + i];
    \\    if (v == 0xffffffffu) { best = 0xffffffffu; at = 0xffffffffu; }
    \\    else if (best != 0xffffffffu && (v > best || (v == best && id < at))) { best = v; at = id; }
    \\  }
    \\  for (ushort o = 16; o > 0; o >>= 1) {
    \\    const uint ob = simd_shuffle_xor(best, o); const uint oa = simd_shuffle_xor(at, o);
    \\    if (ob == 0xffffffffu) { best = 0xffffffffu; at = 0xffffffffu; }
    \\    else if (best != 0xffffffffu && (ob > best || (ob == best && oa < at))) { best = ob; at = oa; }
    \\  }
    \\  if (lane == 0u) out[row] = best == 0xffffffffu ? 0xffffffffu : at;
    \\}
    \\
;
pub const fast_argmax_source = "#include <metal_stdlib>\nusing namespace metal;\n" ++ fast_argmax_src;
pub fn source(a: std.mem.Allocator, index: usize, replay: []const u8) ![]u8 {
    return sourceWith(@import("flashnext_sources"), a, index, replay);
}
pub fn sourceWith(comptime sources: type, a: std.mem.Allocator, index: usize, replay: []const u8) ![]u8 {
    const geometry = sources.geometry;
    return switch (index) {
        0 => a.dupe(u8, @embedFile("../../../kernels/metal/nemotron/nemotron_sample.metal")),
        1 => std.mem.concat(a, u8, &.{
            "#include <metal_stdlib>\nusing namespace metal;\n",
            try geometry.function(replay, "inline uint fz_key("),
            "\n",
            try geometry.function(replay, "kernel void fz_argmax("),
            fast_argmax_src,
        }),
        2 => a.dupe(u8, @embedFile("../../../kernels/metal/core/grammar_mask.metal")),
        else => error.Qwen4DrawSource,
    };
}
pub fn Drawer(comptime M: type, comptime L: type, comptime B: type) type {
    const Tensor = @import("arena.zig").Arena(B).Tensor;
    return struct {
        const Self = @This();
        backend: *B,
        vocab: usize,
        rows: usize,
        words: usize,
        output: B.Buffer = undefined,
        meta: B.Buffer = undefined,
        pipes: [5]?M.Pipeline = @splat(null),
        pen_pipe: ?M.Pipeline = null,
        pen_rows: ?B.Buffer = null,
        pen_toks: ?B.Buffer = null,
        pen_subs: ?B.Buffer = null,
        coupled_verify: bool = false,
        coupled_pipes: [3]?M.Pipeline = @splat(null),
        coupled_rows: ?B.Buffer = null,
        coupled_pens: ?B.Buffer = null,
        coupled_drafts: ?B.Buffer = null,
        coupled_wins: ?B.Buffer = null,
        coupled_res: ?B.Buffer = null,
        buffers: usize = 0,
        pub const MaskSlice = struct { row_offset: usize, rows: usize, bits: []const u32 };
        pub const bytes = requestedBytes;
        pub fn load(a: std.mem.Allocator, b: *B, vocab: usize, rows: usize, streams: usize) !Self {
            if (b.commands == null) return error.Qwen4CommandSessionMissing;
            _ = try bytes(vocab, rows, streams);
            var out: Self = .{ .backend = b, .vocab = vocab, .rows = rows, .words = (vocab + 31) / 32 };
            errdefer out.deinitDrained();
            const names = [_][]const u8{ "tf_sample_full", "fz_argmax", "tf_grammar_mask" };
            for (names, 0..) |name, i| {
                const text = try source(a, i, @import("core").replay_glue);
                defer a.free(text);
                const lib = try M.Library.fromSource(b.device, text, M.CompileOptions.mlx());
                defer lib.deinit();
                out.pipes[i] = try M.Pipeline.init(b.device, lib, name, false);
                if (out.pipes[i].?.maxThreads() < @as(usize, if (i < 2) 1024 else 256) or out.pipes[i].?.simdWidth() != 32) return error.Qwen4DrawThreads;
                const has_m4 = comptime @hasDecl(M, "Queue") and @hasDecl(M.Queue, "isMetal4") and @hasDecl(M, "Device") and @hasDecl(M.Device, "tensorUnits") and @hasField(B, "metal4_kernels");
                const metal4 = if (has_m4) b.metal4_kernels and b.device.tensorUnits() else false;
                if (i == 1 and metal4) {
                    if (M.Pipeline.init(b.device, lib, "qwen4_argmax_p1", false)) |p1| {
                        if (p1.maxThreads() >= 256) {
                            if (M.Pipeline.init(b.device, lib, "qwen4_argmax_p2", false)) |p2| {
                                if (p2.maxThreads() >= 32) {
                                    out.pipes[3] = p1;
                                    out.pipes[4] = p2;
                                } else {
                                    p2.deinit();
                                    p1.deinit();
                                }
                            } else |_| p1.deinit();
                        } else p1.deinit();
                    } else |_| {}
                }
            }
            out.meta = try b.allocate(rows * (1 + out.words) * 4);
            out.buffers = 1;
            out.output = try b.allocate((rows + streams) * 4);
            out.buffers = 2;
            return out;
        }
        pub fn deinitDrained(d: *Self) void {
            d.deinitCoupledDrained();
            if (d.pen_subs) |b| d.backend.release(b);
            if (d.pen_toks) |b| d.backend.release(b);
            if (d.pen_rows) |b| d.backend.release(b);
            if (d.pen_pipe) |pipe| pipe.deinit();
            if (d.buffers == 2) d.backend.release(d.output);
            if (d.buffers > 0) d.backend.release(d.meta);
            for (d.pipes) |mp| if (mp) |pipe| pipe.deinit();
            d.* = undefined;
        }
        fn deinitCoupledDrained(d: *Self) void {
            if (d.coupled_res) |b| d.backend.release(b);
            if (d.coupled_wins) |b| d.backend.release(b);
            if (d.coupled_drafts) |b| d.backend.release(b);
            if (d.coupled_pens) |b| d.backend.release(b);
            if (d.coupled_rows) |b| d.backend.release(b);
            d.coupled_res = null;
            d.coupled_wins = null;
            d.coupled_drafts = null;
            d.coupled_pens = null;
            d.coupled_rows = null;
            for (&d.coupled_pipes) |*mp| {
                if (mp.*) |pipe| pipe.deinit();
                mp.* = null;
            }
            d.coupled_verify = false;
        }
        pub fn enableCoupledVerify(d: *Self) !void {
            if (d.coupled_verify) return;
            errdefer d.deinitCoupledDrained();
            const lib = try M.Library.fromSource(d.backend.device, coupled.source, M.CompileOptions.mlx());
            defer lib.deinit();
            const names = [_][]const u8{ coupled.kernel_penalties, coupled.kernel_sample, coupled.kernel_accept };
            const min_threads = [_]usize{ coupled.tg_size, coupled.tg_size, 32 };
            for (names, min_threads, 0..) |name, need, i| {
                const pipe = try M.Pipeline.init(d.backend.device, lib, name, false);
                errdefer pipe.deinit();
                if (pipe.maxThreads() < need or pipe.simdWidth() != 32) return error.Qwen4DrawThreads;
                d.coupled_pipes[i] = pipe;
            }
            d.coupled_rows = try d.backend.allocate(d.rows * @sizeOf(coupled.RowParams));
            d.coupled_drafts = try d.backend.allocate(d.rows * 4);
            d.coupled_wins = try d.backend.allocate(d.rows * @sizeOf(coupled.VerifyWindow));
            d.coupled_res = try d.backend.allocate(d.rows * @sizeOf(coupled.VerifyResult));
            d.coupled_verify = true;
        }
        pub fn applyCoupledPenalties(d: *Self, logits: Tensor, entries: []const coupled.PenaltyEntry) !void {
            if (entries.len == 0) return;
            if (!d.coupled_verify) return error.Qwen4DrawShape;
            if (logits.width != d.vocab or logits.kind != .bf16) return error.Qwen4DrawShape;
            const pens_b = try d.stagePenaltyBuf(&d.coupled_pens, std.mem.sliceAsBytes(entries));
            const e = try d.backend.commands.?.encoder();
            const dims = [2]u32{ @intCast(d.vocab), @intCast(entries.len) };
            e.setPipeline(d.coupled_pipes[0].?);
            e.setBuffer(logits.buffer, logits.offset, 0);
            e.setBuffer(pens_b, 0, 1);
            e.setBytes(std.mem.asBytes(&dims), 2);
            e.dispatchThreads(M.Size.of(entries.len, 1, 1), M.Size.of(coupled.tg_size, 1, 1));
            e.barrier();
        }
        pub fn drawCoupledVerify(
            d: *Self,
            logits: Tensor,
            row_params: []const coupled.RowParams,
            windows: []const coupled.VerifyWindow,
            drafts: []const u32,
            penalties: []const coupled.PenaltyEntry,
            masks: []const MaskSlice,
        ) !void {
            if (!d.coupled_verify) return error.Qwen4DrawShape;
            const n = row_params.len;
            if (n == 0 or n > d.rows or logits.rows != n or logits.width != d.vocab or logits.kind != .bf16) return error.Qwen4DrawShape;
            if (windows.len == 0 or windows.len > d.rows or drafts.len > d.rows) return error.Qwen4DrawShape;
            const input = try logits.bytes();
            if (logits.buffer.deviceId() != d.backend.device.id or logits.offset > logits.buffer.length() or input > logits.buffer.length() - logits.offset) return error.Qwen4DrawBuffer;
            if (penalties.len > 0) try d.applyCoupledPenalties(logits, penalties);
            for (masks) |ms| {
                if (ms.bits.len == 0) continue;
                if (ms.bits.len != ms.rows * d.words) return error.Qwen4DrawMask;
                const sub = try logits.subRows(ms.row_offset, ms.rows);
                try d.backend.write(d.meta, d.rows * 4, std.mem.sliceAsBytes(ms.bits));
                const e = try d.backend.commands.?.encoder();
                e.setPipeline(d.pipes[2].?);
                e.setBuffer(sub.buffer, sub.offset, 0);
                e.setBuffer(d.meta, d.rows * 4, 1);
                const dims = [_]u32{ @intCast(d.vocab), @intCast(d.words), @intCast(ms.rows), 0 };
                e.setBytes(std.mem.asBytes(&dims), 2);
                e.dispatchThreads(M.Size.of(d.words, ms.rows, 1), M.Size.of(256, 1, 1));
                e.barrier();
            }
            const v: u32 = @intCast(d.vocab);
            try d.backend.write(d.coupled_rows.?, 0, std.mem.sliceAsBytes(row_params));
            if (drafts.len > 0) try d.backend.write(d.coupled_drafts.?, 0, std.mem.sliceAsBytes(drafts));
            try d.backend.write(d.coupled_wins.?, 0, std.mem.sliceAsBytes(windows));
            const e = try d.backend.commands.?.encoder();
            e.setPipeline(d.coupled_pipes[1].?);
            e.setBuffer(logits.buffer, logits.offset, 0);
            e.setBuffer(d.coupled_rows.?, 0, 1);
            e.setBuffer(d.output, 0, 2);
            e.setBytes(std.mem.asBytes(&v), 3);
            e.dispatchGroups(M.Size.of(n, 1, 1), M.Size.of(coupled.tg_size, 1, 1));
            e.barrier();
            e.setPipeline(d.coupled_pipes[2].?);
            e.setBuffer(d.output, 0, 0);
            e.setBuffer(d.coupled_drafts.?, 0, 1);
            e.setBuffer(d.coupled_wins.?, 0, 2);
            e.setBuffer(d.coupled_res.?, 0, 3);
            e.setBytes(std.mem.asBytes(&v), 4);
            e.dispatchGroups(M.Size.of(windows.len, 1, 1), M.Size.of(32, 1, 1));
            e.barrier();
        }
        pub fn readVerifyResults(d: *Self, out: []coupled.VerifyResult) !void {
            if (!d.coupled_verify) return error.Qwen4DrawShape;
            const res_b = d.coupled_res orelse return error.Qwen4DrawBuffer;
            const byte_len = out.len * @sizeOf(coupled.VerifyResult);
            if (byte_len > res_b.length()) return error.Qwen4DrawBuffer;
            try d.backend.drain();
            @memcpy(std.mem.sliceAsBytes(out), res_b.contents()[0..byte_len]);
            for (out) |res| {
                if (res.status != 0 or res.committed_count == 0 or res.committed_count > coupled.max_window_tokens) return error.Qwen4DrawToken;
                for (res.committed_tokens[0..res.committed_count]) |tok| if (tok >= d.vocab) return error.Qwen4DrawToken;
            }
        }
        fn stagePenaltyBuf(d: *Self, slot: *?B.Buffer, raw: []const u8) !B.Buffer {
            if (slot.* == null or slot.*.?.length() < raw.len) {
                if (slot.*) |old_b| {
                    try d.backend.drain();
                    d.backend.release(old_b);
                    slot.* = null;
                }
                slot.* = try d.backend.allocate(@max(raw.len, 256));
            }
            try d.backend.write(slot.*.?, 0, raw);
            return slot.*.?;
        }
        pub fn penalize(d: *Self, logits: Tensor, entries: *const L.penalty_rows.Entries) !void {
            const n = entries.len();
            if (n == 0) return;
            if (logits.width != d.vocab or logits.kind != .bf16) return error.Qwen4DrawShape;
            if (d.pen_pipe == null) {
                const lib = try M.Library.fromSource(d.backend.device, penalty_source, M.CompileOptions.mlx());
                defer lib.deinit();
                const pipe = try M.Pipeline.init(d.backend.device, lib, "q4_penalize_rows", false);
                errdefer pipe.deinit();
                if (pipe.maxThreads() < 256 or pipe.simdWidth() != 32) return error.Qwen4DrawThreads;
                d.pen_pipe = pipe;
            }
            const rows_b = try d.stagePenaltyBuf(&d.pen_rows, std.mem.sliceAsBytes(entries.rows.items));
            const toks_b = try d.stagePenaltyBuf(&d.pen_toks, std.mem.sliceAsBytes(entries.toks.items));
            const subs_b = try d.stagePenaltyBuf(&d.pen_subs, std.mem.sliceAsBytes(entries.subs.items));
            const e = try d.backend.commands.?.encoder();
            const c = [2]u32{ @intCast(d.vocab), @intCast(n) };
            e.setPipeline(d.pen_pipe.?);
            e.setBuffer(logits.buffer, logits.offset, 0);
            e.setBuffer(rows_b, 0, 1);
            e.setBuffer(toks_b, 0, 2);
            e.setBuffer(subs_b, 0, 3);
            e.setBytes(std.mem.asBytes(&c), 4);
            e.dispatchThreads(M.Size.of(n, 1, 1), M.Size.of(256, 1, 1));
            e.barrier();
        }
        pub fn close(d: *Self) !void {
            try d.backend.drain();
            d.deinitDrained();
        }
        pub fn draw(d: *Self, logits: Tensor, offset: usize, positions: []const u64, sampling: ?L.Sampling, bits: []const u32) !void {
            const n = positions.len;
            if (n == 0 or n > d.rows or logits.rows != n or logits.width != d.vocab or logits.kind != .bf16 or offset % 4 != 0 or offset > d.output.length() or n * 4 > d.output.length() - offset) return error.Qwen4DrawShape;
            const input = try logits.bytes();
            if (logits.buffer.deviceId() != d.backend.device.id or logits.offset > logits.buffer.length() or input > logits.buffer.length() - logits.offset) return error.Qwen4DrawBuffer;
            if (bits.len != 0 and bits.len != n * d.words) return error.Qwen4DrawMask;
            try @import("draw_inputs.zig").check(d.vocab, positions, sampling, bits);
            var pos: [128]u32 = undefined;
            for (positions, 0..) |p, i| {
                if (p > std.math.maxInt(i32)) return error.Qwen4DrawPosition;
                pos[i] = @intCast(p);
            }
            if (bits.len > 0) {
                try d.backend.write(d.meta, d.rows * 4, std.mem.sliceAsBytes(bits));
                const e = try d.backend.commands.?.encoder();
                e.setPipeline(d.pipes[2].?);
                e.setBuffer(logits.buffer, logits.offset, 0);
                e.setBuffer(d.meta, d.rows * 4, 1);
                const dims = [_]u32{ @intCast(d.vocab), @intCast(d.words), @intCast(n), 0 };
                e.setBytes(std.mem.asBytes(&dims), 2);
                e.dispatchThreads(M.Size.of(d.words, n, 1), M.Size.of(256, 1, 1));
                e.barrier();
            }
            const active = if (sampling) |s| s.temperature > 0 else false;
            const v: u32 = @intCast(d.vocab);
            if (d.coupled_verify) {
                var row_params: [128]coupled.RowParams = undefined;
                for (0..n) |i| row_params[i] = coupled.RowParams.fromSampling(sampling, 0, pos[i]);
                try d.backend.write(d.coupled_rows.?, 0, std.mem.sliceAsBytes(row_params[0..n]));
                const e = try d.backend.commands.?.encoder();
                e.setPipeline(d.coupled_pipes[1].?);
                e.setBuffer(logits.buffer, logits.offset, 0);
                e.setBuffer(d.coupled_rows.?, 0, 1);
                e.setBuffer(d.output, offset, 2);
                e.setBytes(std.mem.asBytes(&v), 3);
                e.dispatchGroups(M.Size.of(n, 1, 1), M.Size.of(coupled.tg_size, 1, 1));
                e.barrier();
                return;
            }
            if (!active and d.pipes[3] != null and d.pipes[4] != null and d.vocab >= 8192 and (d.vocab & 3) == 0 and (logits.offset & 7) == 0) {
                const chunks: u32 = 40;
                const pv_bytes: usize = n * chunks * 4;
                const e = try d.backend.commands.?.encoder();
                e.setPipeline(d.pipes[3].?);
                e.setBuffer(logits.buffer, logits.offset, 0);
                e.setBuffer(d.meta, 0, 1);
                e.setBuffer(d.meta, pv_bytes, 2);
                const vc = [_]u32{ v, chunks };
                e.setBytes(std.mem.asBytes(&vc), 3);
                e.dispatchGroups(M.Size.of(chunks, n, 1), M.Size.of(256, 1, 1));
                e.barrier();
                e.setPipeline(d.pipes[4].?);
                e.setBuffer(d.meta, 0, 0);
                e.setBuffer(d.meta, pv_bytes, 1);
                e.setBuffer(d.output, offset, 2);
                e.setBytes(std.mem.asBytes(&chunks), 3);
                e.dispatchGroups(M.Size.of(n, 1, 1), M.Size.of(32, 1, 1));
                e.barrier();
                return;
            }
            if (active) try d.backend.write(d.meta, 0, std.mem.sliceAsBytes(pos[0..n]));
            const e = try d.backend.commands.?.encoder();
            e.setPipeline(d.pipes[if (active) 0 else 1].?);
            e.setBuffer(logits.buffer, logits.offset, 0);
            if (active) {
                const rule = L.gpu_rule.rule(sampling.?);
                var seeds: [256]u32 = undefined;
                var cfgs: [512]f32 = undefined;
                var caps: [128]u32 = undefined;
                for (0..n) |i| {
                    seeds[2 * i ..][0..2].* = rule.seedHalves();
                    cfgs[4 * i ..][0..4].* = rule.cfg();
                    caps[i] = rule.top_k;
                }
                e.setBytes(std.mem.sliceAsBytes(seeds[0 .. 2 * n]), 1);
                e.setBuffer(d.meta, 0, 2);
                e.setBytes(std.mem.sliceAsBytes(cfgs[0 .. 4 * n]), 3);
                e.setBytes(std.mem.sliceAsBytes(caps[0..n]), 4);
                e.setBuffer(d.output, offset, 5);
                e.setBuffer(d.output, offset, 6);
                e.setBytes(std.mem.asBytes(&v), 7);
            } else {
                e.setBuffer(d.output, offset, 1);
                e.setBytes(std.mem.asBytes(&v), 2);
            }
            e.dispatchGroups(M.Size.of(n, 1, 1), M.Size.of(1024, 1, 1));
            e.barrier();
        }
        pub fn read(d: *Self, offset: usize, out: []u32) !void {
            if (offset % 4 != 0 or offset > d.output.length() or out.len * 4 > d.output.length() - offset) return error.Qwen4DrawBuffer;
            try d.backend.drain();
            @memcpy(std.mem.sliceAsBytes(out), d.output.contents()[offset..][0 .. out.len * 4]);
            for (out) |token| if (token >= d.vocab) return error.Qwen4DrawToken;
        }
    };
}

pub fn drawBytes(vocab: usize, rows: usize, streams: usize) !usize {
    if (vocab == 0 or rows == 0 or rows > 128 or streams == 0 or streams > 128 or rows > std.math.maxInt(u32) / vocab) return error.Qwen4DrawShape;
    return std.math.mul(usize, try std.math.add(usize, try std.math.mul(usize, rows, 1 + (vocab + 31) / 32), try std.math.add(usize, rows, streams)), 4);
}

/// Draw bytes plus, on the opt-in coupled-verify path, its fixed row buffers; staged penalties grow on demand.
pub fn drawBytesWith(vocab: usize, rows: usize, streams: usize, coupled_verify: bool) !usize {
    const base = try drawBytes(vocab, rows, streams);
    if (!coupled_verify) return base;
    return std.math.add(usize, base, try std.math.mul(usize, rows, coupled.row_bytes));
}

/// The bytes this process's drawer holds: the default path is exactly `drawBytes`.
pub fn requestedBytes(vocab: usize, rows: usize, streams: usize) !usize {
    return drawBytesWith(vocab, rows, streams, try coupled.requested());
}
