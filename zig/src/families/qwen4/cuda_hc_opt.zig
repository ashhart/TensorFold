//! 0-ULP fused HC norm/writeback-norm, 4-stream embed broadcast, and 128-block BF16 M=1 argmax helpers.
const std = @import("std");

pub const max_pre_norm_rows: usize = 16;
const argmax_blocks: u32 = 128;
const argmax_cand_bytes: usize = 16;

pub fn HcOpt(comptime C: type) type {
    return struct {
        const Self = @This();
        hc_norm: ?C.Function = null,
        hc_wb_norm: ?C.Function = null,
        hc_wb_norm_fast: ?C.Function = null,
        hc_pw_vec: ?C.Function = null,
        embed_bcast: ?C.Function = null,
        argmax_part: ?C.Function = null,
        argmax_final: ?C.Function = null,
        scratch: ?C.DeviceBuffer = null,

        fn optFn(module: *const C.Module, name: [:0]const u8) ?C.Function {
            if (comptime @hasDecl(C.Module, "optionalFunction")) return module.optionalFunction(name) catch null;
            return module.function(name) catch null;
        }

        pub fn init(module: *const C.Module) Self {
            var out: Self = .{};
            if (optFn(module, "tf_qwen4_hc_norm_2048_4")) |f| {
                if ((f.attribute(.max_threads_per_block) catch 0) >= 256) out.hc_norm = f;
            }
            if (optFn(module, "tf_qwen4_hc_writeback_norm_2048_4")) |f| {
                if ((f.attribute(.max_threads_per_block) catch 0) >= 256) out.hc_wb_norm = f;
            }
            if (optFn(module, "tf_qwen4_hc_writeback_norm_2048_4_fast")) |f| {
                if ((f.attribute(.max_threads_per_block) catch 0) >= 256) out.hc_wb_norm_fast = f;
            }
            if (optFn(module, "tf_qwen4_hc_pointwise_vec")) |f| {
                if ((f.attribute(.max_threads_per_block) catch 0) >= 256) out.hc_pw_vec = f;
            }
            if (optFn(module, "tf_qwen4_embed_broadcast")) |f| {
                if ((f.attribute(.max_threads_per_block) catch 0) >= 256) out.embed_bcast = f;
            }
            if (optFn(module, "tf_qwen4_argmax_bf16_part")) |fp| {
                if (optFn(module, "tf_qwen4_argmax_bf16_final")) |ff| {
                    if ((fp.attribute(.max_threads_per_block) catch 0) >= 256 and (ff.attribute(.max_threads_per_block) catch 0) >= 128) {
                        out.argmax_part = fp;
                        out.argmax_final = ff;
                    }
                }
            }
            return out;
        }

        pub fn deinit(self: *Self) void {
            if (self.scratch) |*b| b.free();
            self.scratch = null;
        }

        /// Pre-allocate fixed 256 KiB scratch before graph capture (16 rows x 8192 bf16, also covers argmax parts).
        pub fn ensureScratch(self: *Self, d: *const C.Driver) !C.DeviceBuffer {
            if (self.scratch) |b| return b;
            const need = @max(max_pre_norm_rows * 2048 * 4 * 2, @as(usize, argmax_blocks) * argmax_cand_bytes);
            const b = try C.DeviceBuffer.alloc(d, need);
            self.scratch = b;
            return b;
        }

        fn checkView(t: anytype, rows: usize, width: usize, elem: usize) !u64 {
            if (t.rows != rows or t.width != width) return error.Qwen4HcGeometry;
            const bytes = try std.math.mul(usize, try std.math.mul(usize, rows, width), elem);
            if (t.offset > t.buffer.len or bytes > t.buffer.len - t.offset) return error.Qwen4StateRange;
            return t.buffer.at(t.offset);
        }

        pub fn launchHcNorm(self: *const Self, stream: C.Stream, x: anytype, scale: C.DeviceBuffer, y: anytype, eps: f32) !bool {
            const f = self.hc_norm orelse return false;
            if (x.rows == 0 or x.rows > 8192 or x.width != 8192 or x.kind != .bf16 or y.kind != .bf16) return false;
            if (scale.len < 8192 * 4) return error.Qwen4HcGeometry;
            var a: C.Args = .{};
            a.add(try checkView(x, x.rows, 8192, 2));
            a.add(scale.ptr);
            a.add(try checkView(y, x.rows, 8192, 2));
            a.add(eps);
            try C.launch.launch(f, .{ .grid = .{ .x = @intCast(x.rows) }, .block = .{ .x = 256 } }, stream, &a);
            return true;
        }

        pub fn launchHcWritebackNorm(
            self: *Self,
            driver: *const C.Driver,
            stream: C.Stream,
            h: anytype,
            branch: anytype,
            inj: anytype,
            next_norm: anytype,
            round_mid: c_int,
            eps: f32,
        ) !bool {
            const use_fast = self.hc_wb_norm_fast != null;
            const f = (if (use_fast) self.hc_wb_norm_fast else self.hc_wb_norm) orelse return false;
            if (!next_norm.prepared) return false;
            if (h.rows == 0 or h.rows > max_pre_norm_rows or h.width != 8192 or h.kind != .bf16) return false;
            if (branch.kind != .bf16 or inj.kind != .bf16 or next_norm.buffer.len < 8192 * 4) return false;
            const dst = try self.ensureScratch(driver);
            const out_bytes = try std.math.mul(usize, h.rows, 8192 * 2);
            if (dst.len < out_bytes) return false;
            var a: C.Args = .{};
            a.add(try checkView(h, h.rows, 8192, 2));
            a.add(try checkView(branch, h.rows, 2048, 2));
            a.add(try checkView(inj, h.rows, 4, 2));
            a.add(next_norm.buffer.ptr);
            a.add(dst.ptr);
            a.add(round_mid);
            a.add(eps);
            if (use_fast) {
                try C.launch.launch(f, .{ .grid = .{ .x = 4, .y = @intCast(h.rows) }, .block = .{ .x = 256 } }, stream, &a);
            } else {
                try C.launch.launch(f, .{ .grid = .{ .x = @intCast(h.rows) }, .block = .{ .x = 256 } }, stream, &a);
            }
            return true;
        }

        pub fn takePreNormed(self: *const Self, comptime Tensor: type, rows: usize) !Tensor {
            const dst = self.scratch orelse return error.Qwen4HcGeometry;
            if (rows == 0 or rows > max_pre_norm_rows) return error.Qwen4HcGeometry;
            return .{ .buffer = dst, .offset = 0, .rows = rows, .width = 8192, .kind = .bf16, .allocation_bytes = rows * 8192 * 2 };
        }

        pub fn launchEmbedBroadcast(self: *const Self, stream: C.Stream, src_ptr: u64, dst_ptr: u64, rows: usize) !bool {
            const f = self.embed_bcast orelse return false;
            if (rows == 0 or rows > 8192 or (src_ptr | dst_ptr) % 16 != 0) return false;
            var a: C.Args = .{};
            a.add(src_ptr);
            a.add(dst_ptr);
            try C.launch.launch(f, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 256 } }, stream, &a);
            return true;
        }

        pub fn launchArgmaxTensor(self: *Self, driver: *const C.Driver, stream: C.Stream, logits: anytype, out_buf: C.DeviceBuffer, out_off: usize) !bool {
            if (logits.rows != 1 or logits.kind != .bf16) return false;
            return self.launchArgmax(driver, stream, try logits.buffer.at(logits.offset), logits.width, try out_buf.at(out_off));
        }

        pub fn launchArgmax(self: *Self, driver: *const C.Driver, stream: C.Stream, logits_ptr: u64, vocab: usize, out_ptr: u64) !bool {
            const fp = self.argmax_part orelse return false;
            const ff = self.argmax_final orelse return false;
            if (vocab == 0 or vocab > std.math.maxInt(c_int) or logits_ptr % 16 != 0 or out_ptr % 4 != 0) return false;
            const parts = try self.ensureScratch(driver);
            if (parts.len < @as(usize, argmax_blocks) * argmax_cand_bytes or parts.ptr % 8 != 0) return false;
            const n_blocks: u32 = if (vocab < 2048) 1 else argmax_blocks;
            var ap: C.Args = .{};
            ap.add(logits_ptr);
            ap.add(parts.ptr);
            ap.add(@as(c_int, @intCast(vocab)));
            try C.launch.launch(fp, .{ .grid = .{ .x = n_blocks }, .block = .{ .x = 256 } }, stream, &ap);
            var af: C.Args = .{};
            af.add(parts.ptr);
            af.add(@as(c_int, @intCast(n_blocks)));
            af.add(out_ptr);
            try C.launch.launch(ff, .{ .grid = .{ .x = 1 }, .block = .{ .x = 128 } }, stream, &af);
            return true;
        }

        pub fn launchWideAct(g: anytype, x: anytype, y: anytype, streams: usize, injection: bool) !bool {
            if (g.trace != null or x.rows <= 128 or x.rows > 8192 or x.kind != .bf16 or y.kind != .bf16) return false;
            const act = g.activation orelse return false;
            const count = try std.math.mul(usize, x.rows, x.width);
            var a: C.Args = .{};
            a.add(try x.buffer.at(x.offset));
            a.add(try y.buffer.at(y.offset));
            inline for (.{ x.rows, x.width, streams, @as(usize, @intFromBool(injection)), @as(usize, 0) }) |v| a.add(@as(c_int, @intCast(v)));
            try C.launch.launch(act.fns[0], .{ .grid = .{ .x = @intCast((count + 255) / 256) }, .block = .{ .x = 256 } }, g.backend.stream, &a);
            return true;
        }

        pub fn launchWideMix(g: anytype, up: anytype, x: anytype, y: anytype, sums: anytype) !bool {
            if (g.trace != null or x.rows <= 128 or x.rows > 8192 or x.kind != .bf16 or y.kind != .bf16) return false;
            const hc = g.hc orelse return false;
            var a: C.Args = .{};
            inline for (.{ up, x, y, sums }) |t| a.add(try t.buffer.at(t.offset));
            a.add(@as(c_int, @intCast(g.c.hidden)));
            a.add(@as(c_int, @intCast(g.c.streams)));
            try C.launch.launch(hc.f[2], .{ .grid = .{ .x = @intCast(x.rows), .y = @intCast((g.c.hidden / 32 + 7) / 8) }, .block = .{ .x = 256 } }, g.backend.stream, &a);
            return true;
        }

        pub fn launchWidePointwise(g: anytype, x: anytype, br: anytype, gate_ptr: u64, y: anytype, hidden: usize, streams: usize, op: c_int, gate_stride: usize, gate_dim: usize) !bool {
            if (g.trace != null or x.rows <= 128 or x.rows > 8192 or x.kind != .bf16 or y.kind != .bf16) return false;
            const xp = try x.buffer.at(x.offset);
            const bp = try br.buffer.at(br.offset);
            const yp = try y.buffer.at(y.offset);
            if (g.hc_opt.hc_pw_vec) |vf| {
                if ((hidden & 7) == 0 and (gate_dim == 0 or (gate_dim & 7) == 0) and (gate_stride == 0 or (gate_stride & 7) == 0) and
                    ((xp | bp | yp) & 15) == 0)
                {
                    var va: C.Args = .{};
                    inline for (.{ xp, bp, gate_ptr, yp }) |p| va.add(p);
                    inline for (.{ @as(c_int, @intCast(x.rows)), @as(c_int, @intCast(hidden)), @as(c_int, @intCast(streams)), op, @as(c_int, @intCast(@backingInt(g.rounding))), @as(c_int, @intCast(gate_stride)), @as(c_int, @intCast(gate_dim)) }) |v| va.add(v);
                    const gx: u32 = @intCast(((hidden >> 3) + 255) / 256);
                    const gy: u32 = @intCast(if (op == 0) x.rows * streams else x.rows);
                    try C.launch.launch(vf, .{ .grid = .{ .x = gx, .y = gy }, .block = .{ .x = 256 } }, g.backend.stream, &va);
                    return true;
                }
            }
            const pw = g.pointwise orelse return false;
            const count = try std.math.mul(usize, try std.math.mul(usize, x.rows, hidden), if (op == 0) streams else 1);
            var a: C.Args = .{};
            inline for (.{ xp, bp, gate_ptr, yp }) |p| a.add(p);
            inline for (.{ @as(c_int, @intCast(x.rows)), @as(c_int, @intCast(hidden)), @as(c_int, @intCast(streams)), op, @as(c_int, @intCast(@backingInt(g.rounding))), @as(c_int, @intCast(gate_stride)), @as(c_int, @intCast(gate_dim)), @as(c_int, 0) }) |v| a.add(v);
            try C.launch.launch(pw.f[0], .{ .grid = .{ .x = @intCast((count + 255) / 256) }, .block = .{ .x = 256 } }, g.backend.stream, &a);
            return true;
        }

        pub fn launchWideSwiglu(g: anytype, gate: anytype, up: anytype, y: anytype) !bool {
            if (g.trace != null or gate.rows <= 128 or gate.rows > 8192 or gate.kind != .bf16 or y.kind != .bf16) return false;
            const hc = g.hc orelse return false;
            if (!hc.dense_bound) return false;
            var a: C.Args = .{};
            inline for (.{ gate, up, y }) |t| a.add(try t.buffer.at(t.offset));
            a.add(@as(c_int, @intCast(gate.width)));
            a.add(hc.dense_repeat);
            try C.launch.launch(hc.f[3], .{ .grid = .{ .x = @intCast(gate.rows), .y = @intCast((gate.width + 255) / 256) }, .block = .{ .x = 256 } }, g.backend.stream, &a);
            return true;
        }
    };
}

/// Broadcast pre-staged graph embedding (or host-staged 1-stream rows) into `[rows, 4, 2048]`.
pub fn stageEmbed(g: anytype, hidden: usize, streams: usize, tokens_len: usize, h: anytype) !bool {
    if (hidden != 2048 or streams != 4 or g.hc_opt.embed_bcast == null or tokens_len == 0 or tokens_len > @import("cuda_decode_graph.zig").max_rows) return false;
    if (comptime !@hasField(@TypeOf(g.*), "decode_graph")) return false;
    if (comptime @FieldType(@TypeOf(g.*), "decode_graph") == void) return false;
    const dg = if (g.decode_graph) |*v| v else return false;
    if (!dg.active) return false;
    const dst_addr = try h.buffer.at(h.offset);
    return g.hc_opt.launchEmbedBroadcast(g.backend.stream, dg.d_embed.ptr, dst_addr, tokens_len);
}

/// Copy all projected columns in one launch or fall back to row copies.
pub fn packColumns(comptime C: type, g: anytype, y: anytype, out: anytype, col: usize) !bool {
    if (!g.projection.?.fast_enabled) return false;
    const f = g.pack_columns orelse return false;
    if (y.kind != .bf16 or out.kind != .bf16 or y.rows == 0 or y.rows != out.rows or y.width == 0 or col > out.width or y.width > out.width - col) return error.Qwen4ProjectionShape;
    const from = try g.range(y.buffer, y.offset, try y.bytes());
    const to = try g.range(out.buffer, out.offset, try out.bytes());
    var args: C.Args = .{};
    args.add(@as(u64, @intCast(from.address)));
    args.add(@as(u64, @intCast(to.address)));
    args.add(@as(c_int, @intCast(y.width)));
    args.add(@as(c_int, @intCast(out.width)));
    args.add(@as(c_int, @intCast(col)));
    try C.launch.launch(f, .{ .grid = .{ .x = @intCast((y.width + 255) / 256), .y = @intCast(y.rows) }, .block = .{ .x = 256 } }, g.backend.stream, &args);
    return true;
}
