const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! A pass's shared expert on its own stream beside the routed experts (SHARED_SIDE).
        const std = @import("std");
        const cuda = @import("cuda");
        const wt = @import("cuda_prompt_wt.zig").NS(S);

        const dims = wt.dims;

        /// On by default: its slot rows of y are apart, so the bits match; =0 runs after.
        pub fn on() bool {
            // the startup check refused every malformed value already, so a plain default stands here
            return @import("sys").environment.read(bool, "TF_FLASHNEXT_SHARED_SIDE", true) catch true;
        }

        /// The shared expert's stream and the two points it forks and joins at.
        pub const Side = struct {
            stream: cuda.Stream,
            fork: cuda.Event,
            join: cuda.Event,

            pub fn init(d: *const cuda.Driver) !Side {
                var st = try cuda.Stream.init(d, true);
                errdefer st.deinit();
                var f = try cuda.Event.init(d, false);
                errdefer f.deinit();
                return .{ .stream = st, .fork = f, .join = try cuda.Event.init(d, false) };
            }

            pub fn deinit(x: *Side) void {
                x.join.deinit();
                x.fork.deinit();
                x.stream.deinit();
            }
        };

        /// The shared expert over the pass's `n` rows on `st`: gate, up, SwiGLU, down, into y.
        pub fn run(pass: anytype, st: cuda.Stream, native: anytype, n: usize) !void {
            const s = pass.s;
            const glue = pass.tri.own orelse return error.NativeGlueRequired;
            if (pass.k.forms.shared_fuse) {
                if (native.shared[0].native) |gate_w| if (native.shared[1].native) |up_w| {
                    if (pass.k.native_lane.skinny) |sk_const| {
                        const need = sk_const.sharedSwigluPartBytes(n, gate_w, up_w, dims);
                        const fits = need == 0 or s.native_part == 0 or need <= 8 * n * dims * @sizeOf(f32);
                        if (cuda.qmmf_skinny.sharedSwigluEligible(n, gate_w, up_w, dims) and s.mixed % 16 == 0 and fits) {
                            var sk = sk_const;
                            sk.pdl = pass.k.pdl;
                            try sk.sharedSwiGLU(st, s.mixed, dims, n, gate_w, up_w, s.shared_act, s.native_part);
                            return down(pass, st, s.shared_act, native, n);
                        }
                    }
                };
            }
            if (native.shared[0].native != null and native.shared[1].native != null) {
                const many = [_]cuda.qmmf.Many{
                    .{ .w = native.shared[0].native.?, .out = s.shared_gate },
                    .{ .w = native.shared[1].native.?, .out = s.shared_up },
                };
                const KType = switch (@typeInfo(@TypeOf(pass.k))) {
                    .pointer => |p| p.child,
                    else => @TypeOf(pass.k),
                };
                if (cuda.qmmf.manyEligible(pass.k.native_lane, n, &many)) {
                    try pass.k.native_lane.matmulMany(st, s.mixed, dims, n, &many, s.native_part);
                } else if (comptime @hasField(KType, "native_group")) {
                    if (pass.k.native_group) |ng| {
                        const w_gate = native.shared[0].native.?;
                        const w_up = native.shared[1].native.?;
                        if (cuda.qmmf_group.plan(pass.k.native_lane, &.{ w_gate, w_up }, &.{ s.shared_gate, s.shared_up }, n)) |sh| {
                            try ng.launch(st, s.mixed, n, dims, sh, pass.k.native_lane.pdl);
                        } else {
                            try pass.k.nativeMatmul(st, s.mixed, dims, n, w_gate, s.shared_gate, s.native_part, .bf16);
                            try pass.k.nativeMatmul(st, s.mixed, dims, n, w_up, s.shared_up, s.native_part, .bf16);
                        }
                    } else {
                        try pass.k.nativeMatmul(st, s.mixed, dims, n, native.shared[0].native.?, s.shared_gate, s.native_part, .bf16);
                        try pass.k.nativeMatmul(st, s.mixed, dims, n, native.shared[1].native.?, s.shared_up, s.native_part, .bf16);
                    }
                } else {
                    try pass.k.nativeMatmul(st, s.mixed, dims, n, native.shared[0].native.?, s.shared_gate, s.native_part, .bf16);
                    try pass.k.nativeMatmul(st, s.mixed, dims, n, native.shared[1].native.?, s.shared_up, s.native_part, .bf16);
                }
            } else {
                try pass.k.projectionMatmul(st, s.mixed, dims, n, native.shared[0], s.shared_gate, s.native_part, .bf16);
                try pass.k.projectionMatmul(st, s.mixed, dims, n, native.shared[1], s.shared_up, s.native_part, .bf16);
            }
            try glue.sharedSwiGLU(st, s.shared_gate, s.shared_up, s.shared_act, n, native.shared_width);
            try down(pass, st, s.shared_act, native, n);
        }

        /// The whole shared down into y's slot at eligible rows; else scatter.
        pub fn down(pass: anytype, st: cuda.Stream, input: u64, native: anytype, n: usize) !void {
            const s = pass.s;
            if (native.shared[2].native) |w| {
                if (w.n == dims and cuda.qmmf_shared.eligible(pass.k.native_lane, n, w, native.shared_width, s.slots * dims))
                    return pass.k.native_lane.matmulF32Strided(st, input, native.shared_width, n, w, s.y + (s.slots - 1) * dims * 4, s.slots * dims);
            }
            if (native.shared[2].affine8) |a8| if (a8.n != dims) return error.UnexpectedTensor;
            const glue = pass.tri.own orelse return error.NativeGlueRequired;
            try pass.k.projectionMatmul(st, input, native.shared_width, n, native.shared[2], s.shared_out, s.native_part, .f32);
            try glue.sharedScatter(st, s.shared_out, s.y, n, dims, s.slots);
        }

        /// Whether the shared expert may fork onto its side stream: single GPU, outside graph capture.
        pub fn canFork(has_side: bool, rank: usize, world: usize, capturing: bool) bool {
            return has_side and rank == 0 and world == 1 and !capturing;
        }

        /// Record the fork event before routing so the side stream reads s.mixed without preempting router order.
        pub fn mark(pass: anytype, native: anytype) !?Side {
            const x = pass.s.side orelse return null;
            if (native.rank != 0 or native.world != 1) return null;
            const capturing = (try cuda.graph.captureStatus(pass.stream)) != .none;
            if (!canFork(true, native.rank, native.world, capturing)) return null;
            try x.fork.record(pass.stream);
            return x;
        }

        /// On an error exit after side-stream work was queued, join it to the main stream or drain it directly.
        pub fn ensureJoined(pass: anytype, x: Side, join_recorded: bool) void {
            if (!join_recorded) {
                if (x.join.record(x.stream)) |_| {
                    if (pass.stream.wait(x.join)) |_| return else |_| {}
                } else |_| {}
            } else {
                if (pass.stream.wait(x.join)) |_| return else |_| {}
            }
            cuda.completion.drain(x.stream.d, x.stream, "flashnext: shared side stream did not drain");
        }

        /// Launch the shared expert on a previously marked side stream and record its join event.
        pub fn launch(pass: anytype, x: Side, native: anytype, n: usize) !void {
            var launched = false;
            errdefer if (launched) ensureJoined(pass, x, false);
            try x.stream.wait(x.fork);
            launched = true;
            try run(pass, x.stream, native, n);
            x.join.record(x.stream) catch |err| {
                launched = false;
                cuda.completion.drain(x.stream.d, x.stream, "flashnext: shared side stream did not drain");
                return err;
            };
        }

        /// After y is cleared: the shared expert forked onto the side stream on a single GPU, or null.
        pub fn fork(pass: anytype, native: anytype, n: usize) !?Side {
            const x = (try mark(pass, native)) orelse return null;
            try launch(pass, x, native, n);
            return x;
        }

        /// After the routed experts: the forked shared expert joined, or run here on rank 0 as before.
        pub fn join(pass: anytype, side: ?Side, native: anytype, n: usize) !void {
            if (side) |x| {
                errdefer cuda.completion.drain(x.stream.d, x.stream, "flashnext: shared side stream did not drain");
                return pass.stream.wait(x.join);
            }
            if (native.rank == 0) try run(pass, pass.stream, native, n);
        }
    };
}
