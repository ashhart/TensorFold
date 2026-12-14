//! DFlash2 on the target's Metal storage: shared dynamic conv and top-k; fixed-order norm, RoPE and attention.
const std = @import("std");
const hk = @import("dflash2_host_kernels.zig");
pub const source = @import("metal_dflash2_source.zig");
pub const nax = @import("metal_dflash2_nax.zig");
pub const device_bytes = source.device_bytes;
pub const host = hk;

pub fn Kernels(comptime M: type, comptime Draft: type, comptime Top: type) type {
    const B = @import("metal_storage.zig").Backend(M);
    const Scratch = @import("arena.zig").Arena(B);
    const T = Scratch.Tensor;
    const Q = if (@hasDecl(M, "Pipeline") and @hasDecl(M.Queue, "isMetal4")) nax.Quant(M) else void;
    comptime {
        if (@sizeOf(Top.contract.Row) != 136 or Top.contract.max_rows != 16) @compileError("DFlash2 top-k budget changed");
    }
    return struct {
        const Self = @This();
        pub const Attend_ = hk.Attend(T, B.Buffer);
        a: std.mem.Allocator,
        b: *B,
        pipes: [6]M.Pipeline,
        conv_ops: Draft.Ops,
        top: Top.Ops,
        inverse: B.Buffer,
        result: B.Buffer,
        scores: B.Buffer,
        rope_table: hk.rope_table.DeviceTable(B) = .{},
        quant: if (Q != void) ?Q else void = if (Q != void) null else {},
        pub fn load(a: std.mem.Allocator, b: *B) !*Self {
            const k = try a.create(Self);
            errdefer a.destroy(k);
            const lib = try M.Library.fromSource(b.device, source.text, .{ .language = M.CompileOptions.mlx().language, .math_functions = .precise });
            defer lib.deinit();
            var pipes: [6]M.Pipeline = undefined;
            var count: usize = 0;
            errdefer for (pipes[0..count]) |p| p.deinit();
            for (&pipes, [_][]const u8{ "tf_q4d2_rms_sum", "tf_q4d2_rms", "tf_q4d2_rope", "tf_q4d2_scores", "tf_q4d2_attention", "tf_q4d2_gather_taps" }) |*p, name| {
                p.* = try M.Pipeline.init(b.device, lib, name, false);
                count += 1;
            }
            var conv_ops = try Draft.Ops.init(b.device);
            errdefer conv_ops.deinit();
            var top = try Top.Ops.init(b.device);
            errdefer top.deinit();
            const inverse = try b.allocate(source.inverse_bytes);
            errdefer b.release(inverse);
            const result = try b.allocate(source.result_bytes);
            errdefer b.release(result);
            const scores = try b.allocate(source.score_bytes);
            const quant: if (Q != void) ?Q else void = if (comptime Q != void)
                if (b.queue.isMetal4()) Q.load(a, b) catch null else null
            else {};
            k.* = .{ .scores = scores, .a = a, .b = b, .pipes = pipes, .conv_ops = conv_ops, .top = top, .inverse = inverse, .result = result, .quant = quant };
            return k;
        }
        pub fn deinit(k: *Self) void {
            k.b.drain() catch {};
            if (comptime Q != void) if (k.quant) |*q| q.deinit();
            k.rope_table.deinit(k.b);
            k.b.release(k.scores);
            k.b.release(k.result);
            k.b.release(k.inverse);
            k.top.deinit();
            k.conv_ops.deinit();
            for (k.pipes) |p| p.deinit();
            k.a.destroy(k);
        }
        fn encoder(k: *Self, pipe: usize) !M.ComputeEncoder {
            const e = try (k.b.commands orelse return error.Qwen4CommandSessionMissing).encoder();
            e.setPipeline(k.pipes[pipe]);
            return e;
        }
        pub fn hasGatherTaps(_: *const Self) bool {
            return true;
        }
        pub fn gatherTapsRows(k: *Self, src: B.Buffer, dst: B.Buffer, p: source.gather.Params) !void {
            const e = try (k.b.commands orelse return error.Qwen4CommandSessionMissing).encoder();
            try source.gather.encode(M, e, k.pipes[5], src, dst, p);
        }
        fn dispatch(e: M.ComputeEncoder, n: usize) void {
            e.dispatchThreads(M.Size.of(n, 1, 1), M.Size.of(128, 1, 1));
            e.barrier();
        }
        fn bind(e: M.ComputeEncoder, t: T, index: usize) void {
            e.setBuffer(t.buffer, t.offset, index);
        }
        fn check(t: T) !void {
            const bytes = t.bytes() catch return error.DraftOperatorShape;
            if (t.offset > t.buffer.length() or bytes > t.buffer.length() - t.offset) return error.DraftOperatorShape;
        }
        fn same(x: T, y: T) !void {
            try check(x);
            try check(y);
            if (x.rows == 0 or x.rows > 128 or x.kind != .bf16 or y.kind != .bf16 or x.rows != y.rows or x.width != y.width) return error.DraftOperatorShape;
        }
        pub fn rms(k: *Self, x: T, w: T, heads: u32, dim: u32, eps: f32, y: T) !void {
            try same(x, y);
            if (heads == 0 or dim == 0 or x.width != @as(usize, heads) * dim or w.width != dim or w.kind != .f32 or x.rows * heads * 4 > source.inverse_bytes or !std.math.isFinite(eps) or eps <= 0) return error.DraftOperatorShape;
            try check(w);
            if (comptime Q != void) if (k.quant) |*q| if (try q.rmsFast(x, w, heads, dim, eps, y)) return;
            const p: source.Norm = .{ .rows = @intCast(x.rows), .heads = heads, .dim = dim, .eps = eps };
            var e = try k.encoder(0);
            bind(e, x, 0);
            e.setValue(p, 1);
            e.setBuffer(k.inverse, 0, 2);
            dispatch(e, x.rows * heads);
            e = try k.encoder(1);
            bind(e, x, 0);
            bind(e, w, 1);
            e.setBuffer(k.inverse, 0, 2);
            e.setValue(p, 3);
            bind(e, y, 4);
            dispatch(e, x.rows * x.width);
        }
        pub fn rope(k: *Self, x: T, positions: []const u64, heads: u32, dim: u32, theta: f64, y: T) !void {
            try same(x, y);
            if (heads == 0 or dim == 0 or dim % 2 != 0 or dim > 512 or x.width != @as(usize, heads) * dim or positions.len != x.rows or positions.len > 128 or !std.math.isFinite(theta) or theta <= 0) return error.DraftOperatorShape;
            var pos: [128]i32 = undefined;
            for (pos[0..positions.len], positions) |*p, value| p.* = std.math.cast(i32, value) orelse return error.DraftOperatorShape;
            const table = try k.rope_table.writeCached(k.a, k.b, positions, dim, theta);
            const e = try k.encoder(2);
            bind(e, x, 0);
            e.setBytes(std.mem.sliceAsBytes(pos[0..positions.len]), 1);
            e.setBuffer(table, 0, 2);
            e.setValue(source.Rope{ .rows = @intCast(x.rows), .heads = heads, .dim = dim }, 3);
            bind(e, y, 4);
            dispatch(e, x.rows * heads * (dim / 2));
        }
        pub fn conv(k: *Self, x: T, dynamic: T, base: T, residual: ?T, branch: u32, group: u32, block: u32, y: T) !void {
            try same(x, y);
            try check(dynamic);
            try check(base);
            if (base.kind != .bf16 or base.width != 4 * x.width or dynamic.kind != .bf16 or dynamic.rows != x.rows) return error.DraftOperatorShape;
            if (group == 0 or x.width % group != 0 or dynamic.width != 4 * (x.width / group)) return error.DraftOperatorShape;
            if (residual) |r| try same(x, r);
            const e = try (k.b.commands orelse return error.Qwen4CommandSessionMissing).encoder();
            try k.conv_ops.conv(e, .{ .buf = x.buffer, .off = x.offset }, .{ .buf = dynamic.buffer, .off = dynamic.offset }, .{ .buf = base.buffer, .off = base.offset }, if (residual) |r| .{ .buf = r.buffer, .off = r.offset } else null, .{ .buf = y.buffer, .off = y.offset }, .{ .rows = @intCast(x.rows), .width = @intCast(x.width), .group = group, .block = block, .branch = branch, .residual = @intFromBool(residual != null), .x_stride = @intCast(x.width), .dynamic_stride = @intCast(dynamic.width), .y_stride = @intCast(y.width) });
            e.barrier();
        }
        pub fn attend(k: *Self, s: Attend_, _: *Scratch, y: T) !void {
            try same(s.q, y);
            try check(s.k);
            try check(s.v);
            const valid_heads = (s.heads == 16 and s.kv_heads == 2) or (s.heads == 32 and s.kv_heads == 8);
            const qw = @as(usize, s.heads) * 128;
            const kvw = @as(usize, s.kv_heads) * 128;
            if (!valid_heads or s.dim != 128 or s.q.rows > 8 or s.k.rows != s.q.rows or s.v.rows != s.q.rows or s.q.width != qw or s.k.width != kvw or s.v.width != kvw or s.k.kind != .bf16 or s.v.kind != .bf16 or s.end < s.begin or s.end - s.begin >= s.cap or s.end - s.begin > 2047 or s.end > std.math.maxInt(u64) - s.q.rows or s.window == 0 or !std.math.isFinite(s.scale)) return error.DraftOperatorShape;
            const cache_bytes = std.math.mul(usize, s.cap, kvw * 2) catch return error.DraftOperatorShape;
            if (cache_bytes > s.keys.length() or cache_bytes > s.values.length()) return error.DraftOperatorShape;
            const kept = std.math.cast(u32, s.end - s.begin) orelse return error.DraftOperatorShape;
            const p: source.Attention = .{ .rows = @intCast(s.q.rows), .cap = std.math.cast(u32, s.cap) orelse return error.DraftOperatorShape, .kept = kept, .window = s.window, .causal = @intFromBool(s.causal), .scale = s.scale, .begin = s.begin, .end = s.end, .qh = s.heads, .kvh = s.kv_heads };
            if (comptime Q != void) if (k.quant) |*q| {
                const fa: nax.AttendArgs = .{ .rows = p.rows, .cap = p.cap, .kept = p.kept, .window = p.window, .causal = p.causal, .scale = p.scale, .begin = p.begin, .end = p.end, .qh = p.qh, .kvh = p.kvh };
                if (try q.attendFast(s.q, s.k, s.v, s.keys, s.values, fa, y)) return;
            };
            const scores: T = .{ .buffer = k.scores, .offset = 0, .rows = s.q.rows * s.heads, .width = kept + s.q.rows, .kind = .f32 };
            var e = try k.encoder(3);
            bind(e, s.q, 0);
            bind(e, s.k, 1);
            e.setBuffer(s.keys, 0, 2);
            e.setValue(p, 3);
            bind(e, scores, 4);
            dispatch(e, scores.rows * scores.width);
            e = try k.encoder(4);
            bind(e, scores, 0);
            bind(e, s.v, 1);
            e.setBuffer(s.values, 0, 2);
            e.setValue(p, 3);
            bind(e, y, 4);
            dispatch(e, y.rows * y.width);
        }
        pub fn topk(k: *Self, logits: T, kk: u32, ids: []u32, values: []f32) !void {
            return k.topkBatch(&.{logits}, kk, &.{ids}, &.{values});
        }
        pub fn topkBatch(k: *Self, logits_list: []const T, kk: u32, ids_list: []const []u32, vals_list: []const []f32) !void {
            if (logits_list.len != ids_list.len or logits_list.len != vals_list.len) return error.DraftOperatorShape;
            const commands = k.b.commands orelse return error.Qwen4CommandSessionMissing;
            var start: usize = 0;
            while (start < logits_list.len) {
                var end: usize = start;
                var total_rows: usize = 0;
                while (end < logits_list.len) {
                    const l = logits_list[end];
                    try check(l);
                    if (l.rows == 0 or l.rows > 16 or l.width > std.math.maxInt(u32) or l.kind != .bf16) return error.DraftOperatorShape;
                    if (ids_list[end].len != l.rows * kk or vals_list[end].len != ids_list[end].len) return error.DraftOperatorShape;
                    if (total_rows > 0 and total_rows + l.rows > 16) break;
                    total_rows += l.rows;
                    end += 1;
                }
                try commands.begin();
                errdefer commands.discard();
                const enc = try commands.encoder();
                var row_off: usize = 0;
                for (logits_list[start..end]) |l| {
                    const p: Top.contract.Params = .{ .rows = @intCast(l.rows), .vocab = @intCast(l.width), .k = kk, .stride = @intCast(l.width) };
                    try Top.contract.check(p);
                    try k.top.encode(enc, .{ .buf = l.buffer, .off = l.offset }, .{ .buf = k.result, .off = row_off * @sizeOf(Top.contract.Row) }, p);
                    row_off += l.rows;
                }
                // The caller submits its frame before top-k; this readback owns the short selection frame.
                try commands.submit();
                try k.b.drain();
                const all_rows = k.result.slice(Top.contract.Row, total_rows);
                row_off = 0;
                for (logits_list[start..end], ids_list[start..end], vals_list[start..end]) |l, ids, values| {
                    const p: Top.contract.Params = .{ .rows = @intCast(l.rows), .vocab = @intCast(l.width), .k = kk, .stride = @intCast(l.width) };
                    for (all_rows[row_off..][0..l.rows], 0..) |*row, r| {
                        const entries = Top.contract.decode(row, p) catch return error.DraftLatticeFinite;
                        for (entries, 0..) |entry, j| {
                            ids[r * kk + j] = entry.token;
                            values[r * kk + j] = entry.score;
                        }
                    }
                    row_off += l.rows;
                }
                start = end;
            }
        }
        pub fn quantActive(k: *const Self) bool {
            return if (comptime Q != void) k.quant != null else false;
        }
        pub fn usesNax(k: *const Self) bool {
            return if (comptime Q != void) if (k.quant) |*q| q.usesNax() else false else false;
        }
        pub fn beginQuant(k: *Self) !void {
            if (comptime Q != void) if (k.quant) |*q| return q.beginQuant();
        }
        pub fn abortQuant(k: *Self) void {
            if (comptime Q != void) if (k.quant) |*q| q.abortQuant();
        }
        pub fn finishQuant(k: *Self) !void {
            if (comptime Q != void) if (k.quant) |*q| return q.finishQuant();
        }
        pub fn clearQuant(k: *Self) void {
            if (comptime Q != void) if (k.quant) |*q| q.clear();
        }
        pub fn quantizeMatrix(k: *Self, key: usize, src: B.Buffer, n: u32, cols: u32) !bool {
            return if (comptime Q != void) if (k.quant) |*q| q.quantizeMatrix(key, src, n, cols) else false else false;
        }
        pub fn quantizeHead(k: *Self, src: B.Buffer, n: u32, cols: u32, max_rows: u32, max_topk: u32) !bool {
            return if (comptime Q != void) if (k.quant) |*q| q.quantizeHead(src, n, cols, max_rows, max_topk) else false else false;
        }
        pub fn projectQuant(k: *Self, key: usize, x: T, scratch: *Scratch) !?T {
            return if (comptime Q != void) if (k.quant) |*q| q.project(key, x, scratch) else null else null;
        }
        pub fn headTopk(k: *Self, x: T, kk: u32) !bool {
            return if (comptime Q != void) if (k.quant) |*q| q.headTopk(x, kk) else false else false;
        }
        pub fn readHeadTopk(k: *Self, rows: usize, kk: u32, ids: []u32, values: []f32) !void {
            if (comptime Q != void) if (k.quant) |*q| return q.readHeadTopk(rows, kk, ids, values);
            return error.DraftOperatorShape;
        }
    };
}
