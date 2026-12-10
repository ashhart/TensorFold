const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        // The looped overlay on device: folded tensors, kernels and scratch; cuda_loop_pass.zig runs it.
        const std = @import("std");
        const cuda = @import("cuda");
        const la = @import("loop_adapter.zig");
        const Q4 = @import("cuda_projection.zig").NS(S).Projection;

        pub const layers_n = 48;
        pub const dims = 2560;
        pub const streams = 4;
        pub const wide = dims * streams;

        /// A folded LoRA: A fp32 [rank, in], B fp32 [out, rank] with alpha / rank and its pass gates in.
        pub const Lora = struct { a: cuda.DeviceBuffer, b: cuda.DeviceBuffer, in: usize, out: usize, rank: usize };
        /// One extra pass's HCWorkspaceEntry: its gates for that pass; norms and factors shared by every pass.
        pub const Entry = struct { norm_s: u64, norm_a: u64, a: u64, b: u64, rank: usize, gs: cuda.DeviceBuffer, gm: cuda.DeviceBuffer };
        pub const Mixer = struct { norm: u64, a: u64, b: u64, rank: usize, g: cuda.DeviceBuffer, dk: cuda.DeviceBuffer };
        /// A layer's shared expert again as its own projections: the pass recomputes it when a LoRA sits on it.
        pub const Shared = struct { gate: Q4, up: Q4, down: Q4, width: usize };

        pub const Fns = struct {
            rms: cuda.Function,
            down_bf16: cuda.Function,
            down_f32: cuda.Function,
            up_bf16: cuda.Function,
            up_f32: cuda.Function,
            entry: cuda.Function,
            mixer: cuda.Function,
            swiglu: cuda.Function,
            widen: cuda.Function,
            cd: cuda.Function,
        };

        /// Rows of scratch the adapter's steps write, grown to the pass's rows.
        pub const Scratch = struct {
            rows: usize = 0,
            anchor: ?cuda.DeviceBuffer = null, // bf16 [rows, wide]: the streams entering core_start
            m_prev: ?cuda.DeviceBuffer = null, // bf16 [rows, wide]: the previous pass's output
            norm: ?cuda.DeviceBuffer = null, // fp32 [rows, 2 * wide]: normed m_prev, then normed anchor
            rms: ?cuda.DeviceBuffer = null, // fp32 [rows, streams]
            t: ?cuda.DeviceBuffer = null, // fp32 [rows, max_rank]
            delta: ?cuda.DeviceBuffer = null, // fp32 [rows, wide]
            sh_g: ?cuda.DeviceBuffer = null, // bf16 [rows, width] each
            sh_u: ?cuda.DeviceBuffer = null,
            sh_act: ?cuda.DeviceBuffer = null,
            sh_xs: ?cuda.DeviceBuffer = null, // fp32 [rows, width / 32]
            sh_out: ?cuda.DeviceBuffer = null, // fp32 [rows, dims]
            sh_out16: ?cuda.DeviceBuffer = null, // bf16 [rows, dims]: the down lane's own output at one K slice
            /// LoopCD's m_0 (loop_cd_ref "first" only): the on switch, and bf16 [rows, wide]; not allocated otherwise.
            m0_on: bool = false,
            m0: ?cuda.DeviceBuffer = null,

            fn bufs(s: *Scratch) [12]*?cuda.DeviceBuffer {
                return .{ &s.anchor, &s.m_prev, &s.norm, &s.rms, &s.t, &s.delta, &s.sh_g, &s.sh_u, &s.sh_act, &s.sh_xs, &s.sh_out, &s.sh_out16 };
            }

            pub fn free(s: *Scratch) void {
                for (s.bufs()) |b| if (b.*) |*x| {
                    x.free();
                    b.* = null;
                };
                if (s.m0) |*x| x.free();
                s.m0 = null;
                s.rows = 0;
            }

            pub fn ensure(s: *Scratch, d: *const cuda.Driver, rows: usize, width: usize) !void {
                if (rows <= s.rows) return;
                s.free();
                const sizes = [12]usize{ wide * 2, wide * 2, 2 * wide * 4, streams * 4, la.max_rank * 4, wide * 4, width * 2, width * 2, width * 2, (width / 32) * 4, dims * 4, dims * 2 };
                for (s.bufs(), sizes) |b, n| b.* = try cuda.DeviceBuffer.alloc(d, rows * n);
                if (s.m0_on) s.m0 = try cuda.DeviceBuffer.alloc(d, rows * wide * 2);
                s.rows = rows;
            }

            pub fn ptr(b: ?cuda.DeviceBuffer) u64 {
                return b.?.ptr;
            }
        };

        pub const Loop = struct {
            gpa: std.mem.Allocator,
            driver: *const cuda.Driver,
            cfg: la.Config,
            passes: usize,
            steps: []la.Step,
            /// [slot * layers_n + layer] * Target.count + target; slot 0 the coda's (pass 0), slot p pass p's.
            loras: []?Lora,
            /// The entry's and mixers' pass-independent tensors, then each pass's gates.
            shared_bufs: std.ArrayList(cuda.DeviceBuffer) = .empty,
            entries: []Entry, // [passes - 1]
            mixers: []Mixer, // [(passes - 1) * core_len]
            shared: [layers_n]?Shared = @splat(null),
            mod: cuda.Module,
            f: Fns,
            scratch: Scratch = .{},
            /// Extra DeltaNet and attention slots a sequence holds past linear_n and attn_n.
            slots: struct { linear: usize, attn: usize },
            /// The core's first DeltaNet and attention indices and their counts a pass.
            li0: usize,
            lin_n: usize,
            ai0: usize,
            att_n: usize,

            pub fn lora(l: *const Loop, pass: usize, layer: usize, t: la.Target) ?*const Lora {
                if (pass >= l.passes or layer >= layers_n) return null;
                const at = (pass * layers_n + layer) * la.Target.count + @backingInt(t);
                return if (l.loras[at]) |*x| x else null;
            }

            pub fn entry(l: *const Loop, pass: usize) *const Entry {
                return &l.entries[pass - 1];
            }

            pub fn mixer(l: *const Loop, pass: usize, core_step: usize) *const Mixer {
                return &l.mixers[(pass - 1) * l.cfg.coreLen() + core_step];
            }

            /// Start of pass p's per-layer views: view[li] is its copy of core layer li.
            pub fn linearOffset(l: *const Loop, base_n: usize, pass: usize) usize {
                return base_n + (pass - 1) * l.lin_n - l.li0;
            }
            pub fn attnOffset(l: *const Loop, base_n: usize, pass: usize) usize {
                return base_n + (pass - 1) * l.att_n - l.ai0;
            }

            pub fn deinit(l: *Loop) void {
                l.scratch.free();
                for (l.loras) |*x| if (x.*) |*y| {
                    y.a.free();
                    y.b.free();
                };
                for (l.entries) |*e| {
                    e.gs.free();
                    e.gm.free();
                }
                for (l.mixers) |*m| {
                    m.g.free();
                    m.dk.free();
                }
                for (l.shared_bufs.items) |*b| b.free();
                for (&l.shared) |*s| if (s.*) |*x| {
                    x.gate.free();
                    x.up.free();
                    x.down.free();
                };
                l.mod.unload();
                l.shared_bufs.deinit(l.gpa);
                l.gpa.free(l.loras);
                l.gpa.free(l.entries);
                l.gpa.free(l.mixers);
                l.gpa.free(l.steps);
                l.gpa.destroy(l);
            }
        };

        /// Extra DeltaNet and attention slots a sequence holds for overlay's passes past first (none without it).
        pub fn slotsOf(l: ?*const Loop) [2]usize {
            return if (l) |x| .{ x.slots.linear, x.slots.attn } else .{ 0, 0 };
        }

        /// The hooks' view of the step the pass runs: the overlay, its pass and base layer.
        pub const At = struct { loop: *Loop, pass: usize, layer: usize };
    };
}
