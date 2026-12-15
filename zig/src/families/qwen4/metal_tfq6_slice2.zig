//! Owns the opt-in Metal 4 resources; the default bridge never compiles or allocates these.
const std = @import("std");
const plan = @import("metal_tfq6_slice2_plan.zig");
const sources = @import("metal_tfq6_sources.zig");
const layout = @import("metal_tfq6_layout.zig");
const emit = @import("metal_tfq6_slice2_emit.zig");

pub fn State(comptime M: type) type {
    return struct {
        const Self = @This();
        pub const RouterWeights = struct { w_router: M.Buffer, w_router_off: usize, w_shared: M.Buffer, w_shared_off: usize };
        pub const WbNorm = struct {
            w_route: M.Buffer,
            w_route_off: usize,
            sh_gate: M.Buffer,
            sh_gate_off: usize,
            h_buf: M.Buffer,
            h_off: usize,
            inj_buf: M.Buffer,
            inj_off: usize,
            nw_buf: M.Buffer,
            out_buf: M.Buffer,
            out_off: usize,
            ss_cur: M.Buffer,
            ss_next: M.Buffer,
            round_mid: bool,
        };
        pub const Pending = struct { layer: usize, rows: usize, out: M.Buffer, offset: usize, x: M.Buffer, x_offset: usize };
        pub const names = [_][]const u8{
            "tfq6_mr_gu_nax_i8_rb1",                "tfq6_mr_gu_reduce_preq_i8_64",
            "tfq6_mr_down_nax_i8_k4",               "tfq6_mr_down_reduce_k4",
            "tfq6_mr_down_reduce_mix_wb_norm_k4",   "q4_s2_bucket",
            "q4_router_bucket_fused_nax16_m8_bf16", "q4_router_bucket_fused_nax16_m16_bf16",
        };
        const threads = [_]usize{ 256, 64, 256, 32, 288, 256, 256, 256 };
        pipes: [names.len]M.Pipeline,
        tiles: M.Buffer,
        slots: M.Buffer,
        counts: M.Buffer,
        indirect: M.Buffer,
        work: [3]M.Buffer,
        pending: ?Pending = null,

        pub fn create(a: std.mem.Allocator, backend: anytype) !*Self {
            const device = backend.device;
            const options = M.CompileOptions.mlx();
            const lib = try M.Library.fromSource(device, sources.slice2_source, options);
            defer lib.deinit();
            const route = try M.Library.fromSource(device, sources.slice2_group_source, options);
            defer route.deinit();
            var pipes: [names.len]M.Pipeline = undefined;
            var made: usize = 0;
            errdefer for (pipes[0..made]) |p| p.deinit();
            for (&pipes, 0..) |*p, i| {
                p.* = try M.Pipeline.init(device, if (i < 5) lib else route, names[i], false);
                made += 1;
                if (p.maxThreads() < threads[i] or p.simdWidth() != 32) return error.Qwen4Tfq6ThreadLimit;
            }
            const sizes = [_]usize{ plan.tiles_bytes, plan.slots_bytes, plan.counts_bytes, plan.indirect_bytes } ++ plan.work_bytes;
            var buffers: [sizes.len]M.Buffer = undefined;
            var allocated: usize = 0;
            errdefer for (buffers[0..allocated]) |b| b.deinit();
            for (&buffers, sizes) |*b, n| {
                b.* = try backend.allocate(n);
                allocated += 1;
            }
            @memset(buffers[2].contents()[0..plan.counts_bytes], 0);
            @memset(buffers[3].contents()[0..plan.indirect_bytes], 0);
            const self = try a.create(Self);
            self.* = .{ .pipes = pipes, .tiles = buffers[0], .slots = buffers[1], .counts = buffers[2], .indirect = buffers[3], .work = buffers[4..7].* };
            return self;
        }

        pub fn destroy(self: *Self, a: std.mem.Allocator) void {
            for (self.pipes) |p| p.deinit();
            self.tiles.deinit();
            self.slots.deinit();
            self.counts.deinit();
            self.indirect.deinit();
            for (self.work) |b| b.deinit();
            a.destroy(self);
        }

        fn range(b: M.Buffer, offset: usize, bytes: usize, alignment: usize) !void {
            if (offset % alignment != 0 or offset > b.length() or bytes > b.length() - offset) return error.Qwen4RouterShape;
        }

        pub fn validateWb(wb: WbNorm, rows: usize) !void {
            if (rows < 2 or rows > 8) return error.Qwen4Slice2Unsupported;
            try range(wb.w_route, wb.w_route_off, rows * 8 * 2, 2);
            try range(wb.sh_gate, wb.sh_gate_off, rows * 2, 2);
            try range(wb.h_buf, wb.h_off, rows * 4 * 2048 * 2, 2);
            try range(wb.inj_buf, wb.inj_off, rows * 4 * 2, 2);
            try range(wb.nw_buf, 0, 4 * 2048 * 4, 4);
            try range(wb.out_buf, wb.out_off, rows * 4 * 2048 * 2, 2);
            try range(wb.ss_cur, 0, rows * 4 * 4, 4);
            try range(wb.ss_next, 0, 32 * 4, 4);
        }

        /// Caller validates tensor shapes first; all refusals precede dispatch and consume no pending pass.
        pub fn run(self: *Self, g: anytype, layer_index: usize, layer: layout.Layer(M), route_pipe: M.Pipeline, route_args: anytype, rw: ?RouterWeights, wb: ?WbNorm, x: anytype, logits: anytype, gate: anytype, shared_out: anytype, picks: anytype, weights: anytype, expert_out: anytype) !bool {
            const rows = x.rows;
            if (!plan.serves(rows) or layer_index >= plan.max_layers or g.c.hidden != 2048 or g.c.intermediate != 512) return error.Qwen4Slice2Unsupported;
            const late = self.pending orelse return error.Qwen4RouterShape;
            if (late.layer != layer_index or late.rows != rows or late.offset != shared_out.offset or !std.meta.eql(late.out, shared_out.buffer) or
                late.x_offset != x.offset or !std.meta.eql(late.x, x.buffer)) return error.Qwen4RouterShape;
            if (rw) |w| {
                try range(x.buffer, x.offset, rows * 2048 * 2, 8);
                try range(w.w_router, w.w_router_off, 256 * 2048 * 2, 8);
                try range(w.w_shared, w.w_shared_off, 2048 * 2, 8);
            }
            if (wb) |w| {
                try validateWb(w, rows);
                if (!std.meta.eql(w.w_route, weights.buffer) or w.w_route_off != weights.offset or
                    !std.meta.eql(w.sh_gate, gate.buffer) or w.sh_gate_off != gate.offset) return error.Qwen4RouterShape;
            }
            const enc = try g.backend.commands.?.encoder();
            self.pending = null;
            emit.router(M, self, enc, layer_index, route_pipe, route_args, rw, x, logits, gate, picks, weights);
            return emit.experts(M, self, enc, layer_index, layer, rows, x, picks, expert_out, shared_out, wb);
        }
    };
}
