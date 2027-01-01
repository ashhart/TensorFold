//! Device greedy row-best reduction for graphed 1-GPU plain decode (same bits as prompt.argmax).
const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        const std = @import("std");
        const cuda = @import("cuda");
        const core = @import("core");
        const lanes = @import("lanes");
        const be = lanes.backend;
        const wt = @import("cuda_prompt_wt.zig").NS(S);
        const prompt = @import("cuda_prompt.zig").NS(S);
        const mtp = @import("cuda_mtp.zig").NS(S);
        const mtp_bytes = @import("cuda_mtp_bytes.zig").NS(S);
        const graph_tail = @import("cuda_graph_tail.zig").NS(S);

        const vocab = wt.vocab;
        const full: core.proposal_rows.Scores = .{ .vocab = vocab, .logical = vocab, .stride = vocab };

        pub const Best = struct {
            mod: cuda.Module,
            split_fns: [2]cuda.Function,
            split: cuda.DeviceBuffer,
            out: cuda.DeviceBuffer,
            waiter: cuda.host_wait.Waiter = .{},

            pub fn init(gpa: std.mem.Allocator, d: *const cuda.Driver) !Best {
                if (!cuda.kernels.available) return error.BuiltWithoutKernels;
                var mod = try cuda.Module.load(d, cuda.kernels.flashnext_mtp);
                errdefer mod.unload();
                const split_fns = .{ try mod.function("fn_row_best_max"), try mod.function("fn_row_best_sum") };
                const zeros = try gpa.alloc(u8, mtp_bytes.split_bytes);
                defer gpa.free(zeros);
                @memset(zeros, 0);
                var split = try cuda.DeviceBuffer.fromHost(d, zeros);
                errdefer split.free();
                const out = try cuda.DeviceBuffer.alloc(d, 16);
                return .{ .mod = mod, .split_fns = split_fns, .split = split, .out = out };
            }

            pub fn deinit(b: *Best) void {
                b.waiter.deinit();
                b.out.free();
                b.split.free();
                b.mod.unload();
                b.* = undefined;
            }

            pub fn launch(ctx: *const anyopaque, s: cuda.Stream, scores: u64, v: usize, ld: usize, rows: usize, out: u64) anyerror!void {
                const b: *const Best = @ptrCast(@alignCast(ctx));
                const part = b.split.ptr;
                const sums = part + mtp.round_rows * 32 * 8;
                const done = sums + mtp.round_rows * 32 * 4;
                const grid: cuda.launch.Dim3 = .{ .x = @intCast(rows), .y = 32 };
                var a: cuda.Args = .{};
                a.add(scores);
                a.add(@as(c_int, @intCast(v)));
                a.add(@as(c_longlong, @intCast(ld)));
                a.add(part);
                try cuda.launch.launch(b.split_fns[0], .{ .grid = grid, .block = .{ .x = 32 } }, s, &a);
                var c: cuda.Args = .{};
                c.add(scores);
                c.add(@as(c_int, @intCast(v)));
                c.add(@as(c_longlong, @intCast(ld)));
                c.add(part);
                c.add(sums);
                c.add(done);
                c.add(out);
                try cuda.launch.launch(b.split_fns[1], .{ .grid = grid, .block = .{ .x = 32 } }, s, &c);
            }

            pub fn read(b: *Best, s: cuda.Stream) !u32 {
                try b.waiter.synchronize(s);
                var host: [4]f32 = undefined;
                try cuda.memory.download(s.d, b.out.ptr, std.mem.sliceAsBytes(&host));
                return full.pickBest(host);
            }
        };

        /// Single-stream 1-GPU plain decode via graphed forward; greedy unmasked/unpenalized draws argmax on GPU.
        pub fn plainOne(comptime Tri: type, self: anytype, q: *prompt.Seq, ids: []const u32, w: be.Window) !u32 {
            const greedy = w.stream.sampling == null and w.masks.len == 0 and !w.stream.penalties.active();
            if (greedy) {
                if (self.greedy_best == null) self.greedy_best = try Best.init(self.gpa, self.engine.driver);
                const gb = &self.greedy_best.?;
                const tail: graph_tail.Tail = .{
                    .best_ctx = gb,
                    .best_fn = Best.launch,
                    .scores = self.logits.ptr,
                    .vocab = prompt.vocabulary,
                    .rows = 1,
                    .best = gb.out.ptr,
                };
                try self.engine.forward(Tri, self.tri(), q, ids, .{ .logits = .all, .logits_out = self.logits.ptr, .host_logits = false, .tail = &tail });
                return gb.read(self.stream);
            }
            try self.engine.forward(Tri, self.tri(), q, ids, .{ .logits = .all, .logits_out = self.logits.ptr, .host_logits = false });
            try self.engine.complete();
            try cuda.memory.download(self.stream.d, self.logits.ptr, std.mem.sliceAsBytes(q.logits)[0 .. prompt.vocabulary * 2]);
            return self.tokenAt(q, w.stream, w.positions[0], w.masks, w);
        }
    };
}
