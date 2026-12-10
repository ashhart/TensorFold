//! Fast Metal kernels and Q4 draft-head projection for Qwen4 DFlash2.
const std = @import("std");
const hk = @import("dflash2_host_kernels.zig");
const source_mod = @import("metal_dflash2_source.zig");

pub const source: []const u8 = @embedFile("../../../kernels/metal/qwen4/dflash2_fast_core.metal") ++
    @embedFile("../../../kernels/metal/qwen4/dflash2_fast_fused.metal");

pub fn supported(comptime M: type) bool {
    return @hasDecl(M, "Queue") and @hasDecl(M.Queue, "isMetal4") and @hasDecl(M, "Device") and @hasDecl(M, "Buffer") and @hasDecl(M, "Library") and
        @hasDecl(M, "Pipeline") and @hasDecl(M, "ResourceOptions") and @hasDecl(M.Device, "tensorUnits") and
        @hasDecl(M.Device, "buffer") and @hasDecl(M.Buffer, "contents");
}

pub fn Fast(comptime M: type, comptime Top: type) type {
    if (!supported(M)) {
        return struct {
            pub fn load(_: std.mem.Allocator, _: anytype) @This() {
                return .{};
            }
            pub fn deinit(_: *@This()) void {}
            pub fn hasMegaFused(_: *const @This()) bool {
                return false;
            }
            pub fn hasGatherTaps(_: *const @This()) bool {
                return false;
            }
            pub fn tryRms(_: *@This(), _: anytype, _: anytype, _: u32, _: u32, _: f32, _: anytype) !bool {
                return false;
            }
            pub fn tryAttend(_: *@This(), _: anytype, _: anytype, _: anytype) !bool {
                return false;
            }
            pub fn tryTopkDispatch(_: *@This(), _: anytype, _: anytype, _: anytype, _: Top.contract.Params) bool {
                return false;
            }
            pub fn finishQ4Prepare(_: *@This()) void {}
        };
    }
    const B = @import("metal_storage.zig").Backend(M);
    const Scratch = @import("arena.zig").Arena(B);
    const T = Scratch.Tensor;
    const core = @import("core");
    const has_q4 = @hasDecl(core, "lane_projection") and @hasDecl(core, "affine4") and @hasDecl(core, "dflash_projection");
    return struct {
        const Self = @This();
        pub const NaxEngine = @import("metal_nax_q8.zig").Engine(M);
        const Q4Key = struct { n: u32, k: u32, sk: u32, bits: u8 };
        const Q4Weight = struct { proj_idx: u32, words: M.Buffer, metadata: M.Buffer, n: u32, k: u32 };
        const Q4State = if (has_q4) struct {
            projs: std.ArrayListUnmanaged(core.lane_projection.Projection) = .empty,
            proj_map: std.AutoHashMapUnmanaged(Q4Key, u32) = .empty,
            weights: std.AutoHashMapUnmanaged(usize, Q4Weight) = .empty,
            reg_order: ?core.lane_projection.RegOrder = null,
        } else struct {};
        const AbsorbAll5P = extern struct { rows: u32, cap: u32, kv_heads: u32, dim: u32, eps: f32 };
        const QkvPrepP = extern struct { rows: u32, heads: u32, kv_heads: u32, dim: u32, eps: f32 };
        const Conv1NormP = extern struct { rows: u32, width: u32, group: u32, block: u32, branch: u32, row_start: u32, eps: f32 };
        const GatherTapsP = extern struct {
            count: u32,
            tap_count: u32,
            ring: u32,
            hidden: u32,
            start: u32,
            use_rows: u32 = 0,
            pad1: u32 = 0,
            pad2: u32 = 0,
            row_idx: [16]u32 = @splat(0),
        };

        nax: ?NaxEngine = null,
        enabled: bool = false,
        a: std.mem.Allocator,
        b: *B,
        fast_rms: ?M.Pipeline = null,
        fast_attend: ?M.Pipeline = null,
        fast_attend_split: ?M.Pipeline = null,
        fast_attend_merge: ?M.Pipeline = null,
        fast_attend_1pass: ?M.Pipeline = null,
        fast_gather_taps: ?M.Pipeline = null,
        fast_topk_span: ?M.Pipeline = null,
        fast_topk_merge: ?M.Pipeline = null,
        topk_scratch: ?M.Buffer = null,
        fast_absorb_all5: ?M.Pipeline = null,
        fast_qk_norm_rope: ?M.Pipeline = null,
        fast_conv1_norm: ?M.Pipeline = null,
        q4: Q4State = .{},

        fn initPipe(dev: M.Device, lib: M.Library, name: [:0]const u8, min_threads: usize) ?M.Pipeline {
            const p = M.Pipeline.init(dev, lib, name, false) catch return null;
            if (p.maxThreads() >= min_threads and p.simdWidth() == 32) return p;
            p.deinit();
            return null;
        }

        pub fn load(a: std.mem.Allocator, b: *B) Self {
            var f: Self = .{ .a = a, .b = b };
            if (!b.queue.isMetal4() or !b.device.tensorUnits()) return f;
            f.enabled = true;
            const lib = M.Library.fromSource(b.device, source, M.CompileOptions.mlx()) catch return f;
            defer lib.deinit();
            f.fast_rms = initPipe(b.device, lib, "tf_q4d2_rms_fast", 256);
            f.fast_attend = initPipe(b.device, lib, "tf_q4d2_attend_fast", 32);
            f.fast_attend_split = initPipe(b.device, lib, "tf_q4d2_attend_split", 256);
            f.fast_attend_merge = initPipe(b.device, lib, "tf_q4d2_attend_merge", 32);
            f.fast_attend_1pass = initPipe(b.device, lib, "tf_q4d2_attend_1pass_tg", 256);
            f.fast_gather_taps = initPipe(b.device, lib, "tf_q4d2_gather_taps", 256);
            f.fast_topk_span = initPipe(b.device, lib, "tf_q4d2_topk_span64", 512);
            f.fast_topk_merge = initPipe(b.device, lib, "tf_q4d2_topk_merge64", 1024);
            if (f.fast_topk_span != null and f.fast_topk_merge != null) {
                const opts = M.ResourceOptions.shared | M.ResourceOptions.untracked;
                f.topk_scratch = b.device.buffer(266240, opts) catch null;
            }
            f.fast_absorb_all5 = initPipe(b.device, lib, "tf_q4d2_absorb_scatter_all5", 32);
            f.fast_qk_norm_rope = initPipe(b.device, lib, "tf_q4d2_qk_norm_rope", 32);
            f.fast_conv1_norm = initPipe(b.device, lib, "tf_q4d2_conv1_res_norm", 1024);
            f.nax = NaxEngine.load(b.device) catch null;
            return f;
        }

        pub fn deinit(f: *Self) void {
            if (f.nax) |*engine| engine.deinit();
            if (comptime has_q4) {
                if (f.q4.reg_order) |ro| ro.deinit();
                var wit = f.q4.weights.valueIterator();
                while (wit.next()) |w| {
                    w.words.deinit();
                    w.metadata.deinit();
                }
                f.q4.weights.deinit(f.a);
                for (f.q4.projs.items) |p| p.deinit();
                f.q4.projs.deinit(f.a);
                f.q4.proj_map.deinit(f.a);
            }
            if (f.fast_conv1_norm) |p| p.deinit();
            if (f.fast_qk_norm_rope) |p| p.deinit();
            if (f.fast_absorb_all5) |p| p.deinit();
            if (f.topk_scratch) |buf| buf.deinit();
            if (f.fast_topk_merge) |p| p.deinit();
            if (f.fast_topk_span) |p| p.deinit();
            if (f.fast_gather_taps) |p| p.deinit();
            if (f.fast_attend_1pass) |p| p.deinit();
            if (f.fast_attend_merge) |p| p.deinit();
            if (f.fast_attend_split) |p| p.deinit();
            if (f.fast_attend) |p| p.deinit();
            if (f.fast_rms) |p| p.deinit();
        }

        fn bind(e: M.ComputeEncoder, t: T, index: usize) void {
            e.setBuffer(t.buffer, t.offset, index);
        }

        pub fn naxEngine(f: *const Self) ?*const NaxEngine {
            return if (f.nax) |*engine| engine else null;
        }
        pub fn hasMegaFused(f: *const Self) bool {
            return f.nax != null and f.fast_absorb_all5 != null and f.fast_qk_norm_rope != null and f.fast_conv1_norm != null;
        }

        pub fn hasGatherTaps(f: *const Self) bool {
            return f.fast_gather_taps != null;
        }

        pub fn tryRms(f: *Self, x: T, w: T, heads: u32, dim: u32, eps: f32, y: T) !bool {
            const fp = f.fast_rms orelse return false;
            const p: source_mod.Norm = .{ .rows = @intCast(x.rows), .heads = heads, .dim = dim, .eps = eps };
            const e = try (f.b.commands orelse return error.Qwen4CommandSessionMissing).encoder();
            e.setPipeline(fp);
            bind(e, x, 0);
            bind(e, w, 1);
            e.setValue(p, 2);
            bind(e, y, 3);
            const tg: usize = if (dim >= 256) 256 else 128;
            e.dispatchGroups(M.Size.of(heads, x.rows, 1), M.Size.of(tg, 1, 1));
            e.barrier();
            return true;
        }

        pub fn tryAttend(f: *Self, s: anytype, p: source_mod.Attention, scores_buf: B.Buffer, y: T) !bool {
            if ((s.q.offset & 7) != 0 or (s.k.offset & 7) != 0 or (s.v.offset & 7) != 0 or (y.offset & 7) != 0) return false;
            const kept = p.kept;
            if (kept <= 32) if (f.fast_attend_1pass) |ap1| {
                const e = try (f.b.commands orelse return error.Qwen4CommandSessionMissing).encoder();
                e.setPipeline(ap1);
                bind(e, s.q, 0);
                bind(e, s.k, 1);
                bind(e, s.v, 2);
                e.setBuffer(s.keys, 0, 3);
                e.setBuffer(s.values, 0, 4);
                e.setValue(p, 5);
                bind(e, y, 6);
                e.dispatchGroups(M.Size.of(2, s.q.rows, 1), M.Size.of(256, 1, 1));
                e.barrier();
                return true;
            };
            if (f.fast_attend_split) |sp| if (f.fast_attend_merge) |mp| {
                comptime {
                    if (8 * 16 * 15 * (128 * 4 + 8) > source_mod.score_bytes) @compileError("split-KV scratch exceeds score_bytes");
                }
                const n_parts: u32 = if (kept + s.q.rows <= 128) 8 else 15;
                const ml_off: usize = 8 * 16 * 15 * 128 * 4;
                const rows_u: u32 = @intCast(s.q.rows);
                const e = try (f.b.commands orelse return error.Qwen4CommandSessionMissing).encoder();
                e.setPipeline(sp);
                bind(e, s.q, 0);
                bind(e, s.k, 1);
                bind(e, s.v, 2);
                e.setBuffer(s.keys, 0, 3);
                e.setBuffer(s.values, 0, 4);
                e.setValue(p, 5);
                e.setValue(n_parts, 6);
                e.setBuffer(scores_buf, 0, 7);
                e.setBuffer(scores_buf, ml_off, 8);
                e.dispatchGroups(M.Size.of(2, s.q.rows, n_parts), M.Size.of(256, 1, 1));
                e.barrier();
                e.setPipeline(mp);
                e.setBuffer(scores_buf, 0, 0);
                e.setBuffer(scores_buf, ml_off, 1);
                e.setValue(rows_u, 2);
                e.setValue(n_parts, 3);
                bind(e, y, 4);
                e.dispatchGroups(M.Size.of(16, s.q.rows, 1), M.Size.of(32, 1, 1));
                e.barrier();
                return true;
            };
            if (f.fast_attend) |fp| {
                const e = try (f.b.commands orelse return error.Qwen4CommandSessionMissing).encoder();
                e.setPipeline(fp);
                bind(e, s.q, 0);
                bind(e, s.k, 1);
                bind(e, s.v, 2);
                e.setBuffer(s.keys, 0, 3);
                e.setBuffer(s.values, 0, 4);
                e.setValue(p, 5);
                bind(e, y, 6);
                e.dispatchGroups(M.Size.of(16, s.q.rows, 1), M.Size.of(32, 1, 1));
                e.barrier();
                return true;
            }
            return false;
        }

        pub fn tryTopkDispatch(f: *Self, enc: M.ComputeEncoder, logits: T, result_buf: B.Buffer, p: Top.contract.Params) bool {
            if (p.vocab > 64 * 4096 or p.k > 16 or p.rows > 16 or (logits.offset & 7) != 0) return false;
            const sp = f.fast_topk_span orelse return false;
            const mp = f.fast_topk_merge orelse return false;
            const sc = f.topk_scratch orelse return false;
            enc.setPipeline(sp);
            enc.setBuffer(logits.buffer, logits.offset, 0);
            enc.setBuffer(sc, 0, 1);
            enc.setBuffer(sc, 262144, 2);
            enc.setValue(p, 3);
            enc.dispatchGroups(M.Size.of(64, p.rows, 1), M.Size.of(512, 1, 1));
            enc.barrier();
            enc.setPipeline(mp);
            enc.setBuffer(sc, 0, 0);
            enc.setBuffer(sc, 262144, 1);
            enc.setBuffer(result_buf, 0, 2);
            enc.setValue(p, 3);
            enc.dispatchGroups(M.Size.of(p.rows, 1, 1), M.Size.of(1024, 1, 1));
            enc.barrier();
            return true;
        }

        pub fn gatherTapsRows(
            f: *Self,
            src: B.Buffer,
            dst: B.Buffer,
            start: usize,
            count: usize,
            rows: ?[]const u32,
            tap_count: usize,
            ring: usize,
            hidden: usize,
        ) !void {
            const gp = f.fast_gather_taps orelse return error.DraftOperatorShape;
            if ((hidden & 7) != 0) return error.DraftOperatorShape;
            const e = try (f.b.commands orelse return error.Qwen4CommandSessionMissing).encoder();
            var p: GatherTapsP = .{
                .count = @intCast(count),
                .tap_count = @intCast(tap_count),
                .ring = @intCast(ring),
                .hidden = @intCast(hidden),
                .start = @intCast(start),
            };
            if (rows) |rs| {
                if (rs.len != count or rs.len > 16) return error.DraftOperatorShape;
                p.use_rows = 1;
                @memcpy(p.row_idx[0..rs.len], rs);
            }
            e.setPipeline(gp);
            e.setBuffer(src, 0, 0);
            e.setBuffer(dst, 0, 1);
            e.setValue(p, 2);
            e.dispatchGroups(M.Size.of(tap_count, count, 1), M.Size.of(256, 1, 1));
            e.barrier();
        }

        pub fn absorbScatterAll5(
            f: *Self,
            kv_all5: T,
            positions: []const u64,
            theta: f64,
            cap: usize,
            eps: f32,
            k_norms: [5]T,
            k_rings: []const B.Buffer,
            v_rings: []const B.Buffer,
        ) !void {
            const p = f.fast_absorb_all5 orelse return error.DraftOperatorShape;
            if (positions.len == 0 or positions.len > 128 or k_rings.len < 5 or v_rings.len < 5) return error.DraftOperatorShape;
            var pos: [128]i32 = undefined;
            for (pos[0..positions.len], positions) |*dst, value| dst.* = std.math.cast(i32, value) orelse return error.DraftOperatorShape;
            var inv: [64]f32 = undefined;
            for (inv[0..64], 0..) |*v, i| v.* = hk.inverse(theta, 128, i);
            const e = try (f.b.commands orelse return error.Qwen4CommandSessionMissing).encoder();
            e.setPipeline(p);
            bind(e, kv_all5, 0);
            e.setBytes(std.mem.sliceAsBytes(pos[0..positions.len]), 1);
            e.setBytes(std.mem.sliceAsBytes(inv[0..64]), 2);
            e.setValue(AbsorbAll5P{ .rows = @intCast(positions.len), .cap = @intCast(cap), .kv_heads = 2, .dim = 128, .eps = eps }, 3);
            for (0..5) |l| bind(e, k_norms[l], 4 + l);
            for (0..5) |l| e.setBuffer(k_rings[l], 0, 9 + l);
            for (0..5) |l| e.setBuffer(v_rings[l], 0, 14 + l);
            e.dispatchGroups(M.Size.of(2, positions.len, 5), M.Size.of(32, 1, 1));
            e.barrier();
        }

        pub fn qkNormRope(
            f: *Self,
            qkv: T,
            positions: []const u64,
            theta: f64,
            qw: T,
            kw: T,
            q_out: T,
            k_out: T,
            v_out: T,
            eps: f32,
        ) !void {
            const p = f.fast_qk_norm_rope orelse return error.DraftOperatorShape;
            if (positions.len == 0 or positions.len > 16) return error.DraftOperatorShape;
            var pos: [16]i32 = undefined;
            for (pos[0..positions.len], positions) |*dst, value| dst.* = std.math.cast(i32, value) orelse return error.DraftOperatorShape;
            var inv: [64]f32 = undefined;
            for (inv[0..64], 0..) |*v, i| v.* = hk.inverse(theta, 128, i);
            const e = try (f.b.commands orelse return error.Qwen4CommandSessionMissing).encoder();
            e.setPipeline(p);
            bind(e, qkv, 0);
            e.setBytes(std.mem.sliceAsBytes(pos[0..positions.len]), 1);
            e.setBytes(std.mem.sliceAsBytes(inv[0..64]), 2);
            bind(e, qw, 3);
            bind(e, kw, 4);
            bind(e, q_out, 5);
            bind(e, k_out, 6);
            bind(e, v_out, 7);
            e.setValue(QkvPrepP{ .rows = @intCast(positions.len), .heads = 16, .kv_heads = 2, .dim = 128, .eps = eps }, 8);
            e.dispatchGroups(M.Size.of(18, positions.len, 1), M.Size.of(32, 1, 1));
            e.barrier();
        }

        pub fn conv1ResNorm(
            f: *Self,
            x: T,
            dynamic: T,
            base: T,
            residual: T,
            nw: T,
            hidden_out: T,
            norm_out: T,
            group: u32,
            block: u32,
            branch: u32,
            row_start: u32,
            eps: f32,
        ) !void {
            const p = f.fast_conv1_norm orelse return error.DraftOperatorShape;
            const e = try (f.b.commands orelse return error.Qwen4CommandSessionMissing).encoder();
            e.setPipeline(p);
            bind(e, x, 0);
            bind(e, dynamic, 1);
            bind(e, base, 2);
            bind(e, residual, 3);
            bind(e, nw, 4);
            bind(e, hidden_out, 5);
            bind(e, norm_out, 6);
            e.setValue(Conv1NormP{
                .rows = @intCast(x.rows),
                .width = @intCast(x.width),
                .group = group,
                .block = block,
                .branch = branch,
                .row_start = row_start,
                .eps = eps,
            }, 7);
            e.dispatchGroups(M.Size.of(x.rows, 1, 1), M.Size.of(1024, 1, 1));
            e.barrier();
        }

        fn q4GetProj(f: *Self, n: usize, kk: usize, bits: u8) !u32 {
            const lane = core.lane_projection;
            const sk = try core.dflash_projection.split(n, kk);
            const key: Q4Key = .{ .n = @intCast(n), .k = @intCast(kk), .sk = sk, .bits = bits };
            if (f.q4.proj_map.get(key)) |idx| return idx;
            const layout: lane.Layout = .{
                .n = n,
                .k = kk,
                .format = .{ .bits = bits, .group = 64 },
                .sk = sk,
                .precompute_sums = true,
                .reg = true,
                .inline_sums = true,
            };
            const proj = try lane.Projection.init(f.a, f.b.device, layout);
            errdefer proj.deinit();
            const idx: u32 = @intCast(f.q4.projs.items.len);
            try f.q4.projs.append(f.a, proj);
            try f.q4.proj_map.put(f.a, key, idx);
            return idx;
        }

        fn q4PackPrepared(f: *Self, n: usize, kk: usize, bits: u8, words_src: []const u32, scales_src: []const u16, biases_src: []const u16) !M.Buffer {
            const lane = core.lane_projection;
            if (f.q4.reg_order == null) f.q4.reg_order = try lane.RegOrder.init(f.b.device);
            const proj_idx = try f.q4GetProj(n, kk, bits);
            const sk = try core.dflash_projection.split(n, kk);
            const layout: lane.Layout = .{
                .n = n,
                .k = kk,
                .format = .{ .bits = bits, .group = 64 },
                .sk = sk,
                .precompute_sums = true,
                .reg = true,
                .inline_sums = true,
            };
            const opts = M.ResourceOptions.shared | M.ResourceOptions.untracked;
            const words_buf = try f.b.device.buffer(layout.weightWords() * 4, opts);
            errdefer words_buf.deinit();
            const meta_buf = try f.b.device.buffer(layout.metadataElements() * 2, opts);
            errdefer meta_buf.deinit();
            try lane.pack(layout, words_src, scales_src, biases_src, words_buf.slice(u32, layout.weightWords()), meta_buf.slice(u16, layout.metadataElements()));
            try f.q4.reg_order.?.run(&.{.{ .w = .{ .buf = words_buf }, .n = n, .k = kk, .bits = bits }});
            try f.q4.weights.put(f.a, @intFromPtr(words_buf.id), .{
                .proj_idx = proj_idx,
                .words = words_buf,
                .metadata = meta_buf,
                .n = @intCast(n),
                .k = @intCast(kk),
            });
            return words_buf;
        }

        pub fn prepareQ4FromMlx8Head(f: *Self, head_mat: anytype) !?M.Buffer {
            if (comptime !has_q4) return null;
            if (!f.enabled) return null;
            const p = head_mat.params;
            if (p.format != .mlx8 or p.group != 64 or p.scale_kind != .bf16) return null;
            const n: usize = @intCast(p.n);
            const kk: usize = @intCast(p.k);
            if (n % 32 != 0 or kk % 64 != 0) return null;
            const total_groups = n * (kk / 64);
            const w_bytes = head_mat.weight.contents()[0 .. n * kk];
            const s_bytes = head_mat.scales.contents()[0 .. total_groups * 2];
            const b_bytes = head_mat.biases.contents()[0 .. total_groups * 2];
            const words = try f.a.alloc(u32, total_groups * 8);
            defer f.a.free(words);
            const scales = try f.a.alloc(u16, total_groups);
            defer f.a.free(scales);
            const biases = try f.a.alloc(u16, total_groups);
            defer f.a.free(biases);
            const Worker = struct {
                fn run(wb: []const u8, sb: []const u8, bb: []const u8, out_w: []u32, out_s: []u16, out_b: []u16, first: usize, last: usize) void {
                    for (first..last) |g| {
                        const s8 = core.affine4.asFloat(std.mem.readInt(u16, sb[g * 2 ..][0..2], .little));
                        const b8 = core.affine4.asFloat(std.mem.readInt(u16, bb[g * 2 ..][0..2], .little));
                        var vals: [64]f32 = undefined;
                        var lower: f32 = std.math.inf(f32);
                        var upper: f32 = 0.0;
                        const src = wb[g * 64 ..][0..64];
                        for (src, 0..) |q8, i| {
                            const v = s8 * @as(f32, @floatFromInt(q8)) + b8;
                            vals[i] = v;
                            lower = @min(lower, v);
                            upper = @max(upper, v);
                        }
                        var bias: f32 = if (@abs(lower) > @abs(upper)) lower else upper;
                        var scale: f32 = @max((upper - lower) / 15.0, 1e-7);
                        if (bias >= 0.0) scale = -scale;
                        const zero = @round(bias / scale);
                        if (zero != 0.0) scale = bias / zero else bias = 0.0;
                        out_s[g] = core.affine4.asBf16(scale);
                        out_b[g] = core.affine4.asBf16(bias);
                        @memset(out_w[g * 8 ..][0..8], 0);
                        for (vals, 0..) |v, i| {
                            const code: u32 = @intFromFloat(@min(@as(f32, 15.0), @max(@as(f32, 0.0), @round((v - bias) / scale))));
                            out_w[g * 8 + i / 8] |= code << @as(u5, @intCast(4 * (i % 8)));
                        }
                    }
                }
            };
            const max_w = 16;
            const nworkers = @min(max_w, std.Thread.getCpuCount() catch 1, @max(1, total_groups / 4096));
            const per = (total_groups + nworkers - 1) / nworkers;
            var threads: [max_w]?std.Thread = @splat(null);
            for (1..nworkers) |w_i| {
                const lo = w_i * per;
                const hi = @min(total_groups, lo + per);
                if (lo < hi) threads[w_i] = std.Thread.spawn(.{}, Worker.run, .{ w_bytes, s_bytes, b_bytes, words, scales, biases, lo, hi }) catch null;
            }
            Worker.run(w_bytes, s_bytes, b_bytes, words, scales, biases, 0, @min(total_groups, per));
            for (1..nworkers) |w_i| {
                if (threads[w_i]) |t| t.join() else {
                    const lo = w_i * per;
                    const hi = @min(total_groups, lo + per);
                    if (lo < hi) Worker.run(w_bytes, s_bytes, b_bytes, words, scales, biases, lo, hi);
                }
            }
            return try f.q4PackPrepared(n, kk, 4, words, scales, biases);
        }

        pub fn finishQ4Prepare(f: *Self) void {
            if (comptime has_q4) {
                if (f.q4.reg_order) |ro| {
                    ro.deinit();
                    f.q4.reg_order = null;
                }
            }
        }

        pub fn projectQ4(f: *Self, m: anytype, in: T, scratch: *Scratch, emit_barrier: bool) !?T {
            if (comptime !has_q4) return null;
            const qw = f.q4.weights.get(@intFromPtr(m.weight.id)) orelse return null;
            if (in.kind != .bf16 or in.width != qw.k or in.rows == 0) return error.DraftOperatorShape;
            const y = try scratch.take(in.rows, qw.n, .bf16);
            const enc = try (f.b.commands orelse return error.Qwen4CommandSessionMissing).encoder();
            const proj = &f.q4.projs.items[qw.proj_idx];
            var first: usize = 0;
            while (first < in.rows) : (first += proj.max_rows) {
                const take: u32 = @intCast(@min(in.rows - first, proj.max_rows));
                try proj.encode(
                    enc,
                    .{ .buf = in.buffer, .off = in.offset + first * @as(usize, qw.k) * 2 },
                    .{ .buf = qw.words },
                    .{ .buf = qw.metadata },
                    .{ .buf = y.buffer, .off = y.offset + first * @as(usize, qw.n) * 2 },
                    take,
                );
            }
            if (emit_barrier) enc.barrier();
            return y;
        }
    };
}
