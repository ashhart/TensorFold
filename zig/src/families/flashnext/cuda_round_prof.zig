const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! A pass's parts on the stream's clock: one round's attribution, and the totals across rounds, when profiling.
        const std = @import("std");
        const cuda = @import("cuda");
        const wt = @import("cuda_prompt_wt.zig").NS(S);

        /// The parts of a pass, in the order a chunk runs them.
        pub const Part = enum { input, attn, readout, moe, head };

        const names = [_][]const u8{ "input", "attn", "readout", "moe", "head" };

        /// Boundaries a round may record: one an input block, three a layer, and the last closes the head.
        pub const max_marks = 3 * wt.layers_n + 4;

        /// A round's or a run's per-part time in microseconds.
        pub const Times = struct {
            us: [names.len]u64 = @splat(0),
            /// Segments attributed: 0 when nothing was timed.
            marks: usize = 0,
            dropped: usize = 0,

            pub fn add(t: *Times, part: Part, us: u64) void {
                t.us[@backingInt(part)] += us;
                t.marks += 1;
            }

            pub fn total(t: Times) u64 {
                var sum: u64 = 0;
                for (t.us) |v| sum += v;
                return sum;
            }

            /// `part`'s share of the time measured, 0 when nothing was.
            pub fn share(t: Times, part: Part) f64 {
                const all = t.total();
                return if (all == 0) 0 else @as(f64, @floatFromInt(t.us[@backingInt(part)])) / @as(f64, @floatFromInt(all));
            }
        };

        /// The engine's profiler: timing events on its stream, a round's marks, and the totals it prints at release.
        pub const Prof = struct {
            d: *const cuda.Driver,
            stream: cuda.Stream,
            ev: [max_marks]cuda.Event = undefined,
            closing: [max_marks]Part = undefined,
            /// Index of the last boundary recorded.
            at: usize = 0,
            open: bool = false,
            round: Times = .{},
            total: Times = .{},
            rounds: usize = 0,

            pub fn init(d: *const cuda.Driver, stream: cuda.Stream) !Prof {
                var p: Prof = .{ .d = d, .stream = stream };
                var initialized: usize = 0;
                errdefer for (p.ev[0..initialized]) |*event| event.deinit();
                for (&p.ev) |*event| {
                    event.* = try cuda.Event.init(d, true);
                    initialized += 1;
                }
                return p;
            }

            /// Prints the totals (nothing before a round was timed) and releases the events.
            pub fn deinit(p: *Prof) void {
                _ = p.report();
                for (&p.ev) |*e| e.deinit();
            }

            /// Starts a round: the first boundary on the stream. A failed record leaves the round unprofiled.
            pub fn begin(p: *Prof) void {
                p.round = .{};
                p.at = 0;
                p.open = p.record(0);
            }

            /// Records the boundary that closes `part`'s segment; the times are read when the round ends.
            pub fn mark(p: *Prof, part: Part) void {
                if (!p.open or p.at + 1 >= max_marks) return;
                if (!p.record(p.at + 1)) return;
                p.closing[p.at] = part;
                p.at += 1;
            }

            /// Closes the round on `part` after the stream has drained, prints its line and adds it to the totals.
            pub fn finish(p: *Prof, part: Part, rows: usize, wall_ms: f64) void {
                if (!p.open) return;
                p.mark(part);
                p.open = false;
                // Elapsed refuses an event still pending: wait on the closing one first; if that fails, drop only its segment.
                const closed = if (p.ev[p.at].synchronize()) |_| true else |_| false;
                for (0..p.at) |i| {
                    if (!closed and i + 1 == p.at) {
                        p.round.dropped += 1;
                        continue;
                    }
                    const ms = cuda.Event.elapsedMs(p.ev[i], p.ev[i + 1]) catch {
                        p.round.dropped += 1;
                        continue;
                    };
                    p.round.add(p.closing[i], @intFromFloat(ms * 1000.0));
                }
                if (p.round.marks == 0 and p.round.dropped == 0) return;
                printRound(p.round, rows, wall_ms);
                for (p.round.us, 0..) |us, i| p.total.us[i] += us;
                p.total.marks += p.round.marks;
                p.total.dropped += p.round.dropped;
                p.rounds += 1;
            }

            /// The totals line: false before any round has timing results or dropped segments.
            pub fn report(p: *const Prof) bool {
                if (p.rounds == 0) return false;
                std.debug.print("profile: {d} rounds, {d:.1} ms |", .{ p.rounds, @as(f64, @floatFromInt(p.total.total())) / 1000.0 });
                for (p.total.us, 0..) |us, i| std.debug.print(" {s} {d:.1} ({d:.1}%)", .{ names[i], @as(f64, @floatFromInt(us)) / 1000.0, p.total.share(@fromBackingInt(@intCast(i))) * 100.0 });
                std.debug.print(" | dropped {d}\n", .{p.total.dropped});
                return true;
            }

            fn record(p: *Prof, i: usize) bool {
                p.ev[i].record(p.stream) catch {
                    p.open = false;
                    return false;
                };
                return true;
            }

            fn printRound(t: Times, rows: usize, wall_ms: f64) void {
                std.debug.print("profile: {d} rows {d:.1} ms wall {d:.1} ms timed", .{ rows, wall_ms, @as(f64, @floatFromInt(t.total())) / 1000.0 });
                for (t.us, 0..) |us, i| std.debug.print(" | {s} {d:.1} ({d:.1}%)", .{ names[i], @as(f64, @floatFromInt(us)) / 1000.0, t.share(@fromBackingInt(@intCast(i))) * 100.0 });
                std.debug.print(" | dropped {d}\n", .{t.dropped});
            }
        };

        test {
            _ = @import("cuda_round_prof_test.zig").NS(S);
        }
    };
}

comptime {
    _ = NS(flashnext_geom.flashnext);
}
