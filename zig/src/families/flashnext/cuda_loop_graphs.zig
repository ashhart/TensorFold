const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! --loop-adapter with window, shared and rollback graphs and pending rows: the switches and what a graph key adds.
        const std = @import("std");
        const parts = @import("cuda_batch_state.zig").NS(S);
        const st = @import("cuda_loop_state.zig");

        /// TF_FLASHNEXT_LOOP_GRAPHS=0: the adapter's verify windows, shared windows and rollback replays run eagerly.
        pub fn graphsOn() bool {
            // the startup check refused every malformed value already, so a plain default stands here
            return @import("sys").environment.read(bool, "TF_FLASHNEXT_LOOP_GRAPHS", true) catch true;
        }

        /// TF_FLASHNEXT_LOOP_LATE=0: drafting streams at two passes or more replay a partial keep, no pending rows.
        pub fn lateOn() bool {
            return @import("sys").environment.read(bool, "TF_FLASHNEXT_LOOP_LATE", true) catch true;
        }

        /// Whether pending DeltaNet rows can serve: one GPU, and at two loop passes or more only with TF_FLASHNEXT_LOOP_LATE.
        pub fn lateFits(tp: usize, loop_adapter: bool, passes: usize, loop_late: bool) bool {
            return tp == 1 and (!loop_adapter or passes <= 1 or loop_late);
        }

        /// Values hashed in one stream (a key's extra moving part).
        pub const Digest = struct {
            h: std.hash.Wyhash = .init(0x1009),

            pub fn add(d: *Digest, v: u64) void {
                d.h.update(std.mem.asBytes(&v));
            }

            /// Every pointer and size of each extra pass's Keep (its slots' saved rows, spare end states and logs).
            pub fn keep(d: *Digest, kp: ?*const parts.Keep) void {
                const k = kp orelse return d.add(0);
                d.add(1);
                d.add(k.loop.len);
                for (k.loop) |*x| d.h.update(std.mem.asBytes(&x.layers));
            }

            /// The adapter's scratch: a pass's kernels take these pointers (grown, they move and the graph must follow).
            pub fn scratch(d: *Digest, lp: *const st.Loop) void {
                const s = &lp.scratch;
                d.add(s.rows);
                inline for (.{ "anchor", "m_prev", "norm", "rms", "t", "delta", "sh_g", "sh_u", "sh_act", "sh_xs", "sh_out", "sh_out16" }) |f| {
                    d.add(if (@field(s, f)) |b| b.ptr else 0);
                }
                if (s.m0) |buffer| d.add(buffer.ptr);
            }

            pub fn final(d: *Digest) u64 {
                return d.h.final();
            }
        };

        /// `key` (window_graph's Key, SharedKey or RollbackKey) with the adapter's values: a slot of its own, `moving` mixed.
        pub fn extend(key: anytype, moving: u64) @TypeOf(key) {
            var k = key;
            var shape: std.hash.Wyhash = .init(0x100b);
            shape.update(std.mem.asBytes(&k.shape));
            k.shape = shape.final();
            var m: std.hash.Wyhash = .init(0x100c);
            m.update(std.mem.asBytes(&k.moving));
            m.update(std.mem.asBytes(&moving));
            k.moving = m.final();
            return k;
        }

        test {
            _ = @import("cuda_loop_graphs_test.zig").NS(S);
        }
    };
}
