const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! The window graphs' cache on a driver that counts calls.
        const std = @import("std");
        const t = std.testing;
        const cuda = @import("cuda");
        const abi = cuda.abi;
        const wg = @import("cuda_window_graph.zig").NS(S);
        const parts = @import("cuda_batch_state.zig").NS(S);

        const Fake = struct {
            var capturing = false;
            var records: usize = 0;
            var instantiates: usize = 0;
            var updates: usize = 0;
            var launches: usize = 0;
            var eager: usize = 0;
            var destroyed: usize = 0;
            var graph_destroyed: usize = 0;
            var verdict: abi.ExecUpdateResult = .success;
            var launch_fails = false;
            var instantiate_fails = false;
            var upload_fails = false;
            var current: [2]u64 = .{ 0, 0 };
            var graphs: [16][2]u64 = @splat(.{ 0, 0 });
            var execs: [16][2]u64 = @splat(.{ 0, 0 });
            var out: [16][2]u64 = undefined;
            var emitted: usize = 0;

            fn reset() void {
                capturing = false;
                records = 0;
                instantiates = 0;
                updates = 0;
                launches = 0;
                eager = 0;
                destroyed = 0;
                graph_destroyed = 0;
                verdict = .success;
                launch_fails = false;
                instantiate_fails = false;
                upload_fails = false;
                current = .{ 0, 0 };
                graphs = @splat(.{ 0, 0 });
                execs = @splat(.{ 0, 0 });
                emitted = 0;
            }

            fn install(d: *cuda.Driver) void {
                d.api.cuStreamBeginCapture_v2 = begin;
                d.api.cuStreamEndCapture = end;
                d.api.cuStreamIsCapturing = status;
                d.api.cuGraphInstantiateWithFlags = instantiate;
                d.api.cuGraphExecUpdate_v2 = update;
                d.api.cuGraphDestroy = graphDestroy;
                d.api.cuGraphUpload = upload;
                d.api.cuGraphLaunch = launch;
                d.api.cuGraphExecDestroy = execDestroy;
                d.api.cuStreamSynchronize = sync;
                d.api.cuCtxSynchronize = ctxSync;
            }

            fn emit(payload: [2]u64) void {
                std.debug.assert(emitted < out.len);
                out[emitted] = payload;
                emitted += 1;
            }

            fn begin(_: abi.Stream, _: abi.CaptureMode) callconv(.c) abi.Result {
                capturing = true;
                return 0;
            }
            fn end(_: abi.Stream, out_graph: *abi.Graph) callconv(.c) abi.Result {
                capturing = false;
                records += 1;
                out_graph.* = @ptrFromInt(1);
                graphs[@intFromPtr(out_graph.*)] = current;
                return 0;
            }
            fn status(_: abi.Stream, s: *abi.CaptureStatus) callconv(.c) abi.Result {
                s.* = if (capturing) .active else .none;
                return 0;
            }
            fn instantiate(e: *abi.GraphExec, graph: abi.Graph, _: u64) callconv(.c) abi.Result {
                if (instantiate_fails) return 800; // CUDA_ERROR_NOT_PERMITTED -> GraphNotPermitted
                instantiates += 1;
                e.* = @ptrFromInt(instantiates);
                execs[@intFromPtr(e.*)] = graphs[@intFromPtr(graph)];
                return 0;
            }
            fn update(exec: abi.GraphExec, graph: abi.Graph, info: *abi.ExecUpdateResultInfo) callconv(.c) abi.Result {
                updates += 1;
                execs[@intFromPtr(exec)] = graphs[@intFromPtr(graph)];
                info.result = verdict;
                return if (verdict == .success) 0 else 910; // CUDA_ERROR_GRAPH_EXEC_UPDATE_FAILURE
            }
            fn graphDestroy(_: abi.Graph) callconv(.c) abi.Result {
                graph_destroyed += 1;
                return 0;
            }
            fn upload(_: abi.GraphExec, _: abi.Stream) callconv(.c) abi.Result {
                if (upload_fails) return 600; // CUDA_ERROR_NOT_READY -> NotReady
                return 0;
            }
            fn launch(exec: abi.GraphExec, _: abi.Stream) callconv(.c) abi.Result {
                if (launch_fails) return 600;
                launches += 1;
                emit(execs[@intFromPtr(exec)]);
                return 0;
            }
            fn execDestroy(_: abi.GraphExec) callconv(.c) abi.Result {
                destroyed += 1;
                return 0;
            }
            fn sync(_: abi.Stream) callconv(.c) abi.Result {
                return 0;
            }
            fn ctxSync() callconv(.c) abi.Result {
                return 0;
            }
        };

        /// A pass whose argument pair is kept in its graph; eager runs emit it directly.
        const Pass = struct {
            payload: [2]u64 = .{ 0, 0 },
            pub fn run(p: Pass) !void {
                Fake.current = p.payload;
                if (!Fake.capturing) {
                    Fake.eager += 1;
                    Fake.emit(p.payload);
                }
            }
        };

        /// A window of `rows` rows whose kernels launch as `shape` says, at the host values `moving` hashes.
        fn key(moving: u64, rows: u32, shape: u64) wg.Key {
            return .{ .rows = rows, .shape = shape, .moving = moving };
        }

        /// After one more run: these counts of recordings, instantiations, updates, eager runs and graph launches.
        fn expectAfter(c: *wg.Cache(wg.Key), stream: cuda.Stream, k: wg.Key, counts: [5]usize) !void {
            try c.run(t.allocator, stream, k, Pass{});
            try t.expectEqual(counts, [5]usize{ Fake.records, Fake.instantiates, Fake.updates, Fake.eager, Fake.launches });
        }

        test "window graphs: a held graph takes a new length or sequence in place; new launches get a new executable" {
            Fake.reset();
            var d: cuda.Driver = undefined;
            Fake.install(&d);
            const previous = cuda.copy_source.current();
            cuda.copy_source.setCurrent(@ptrFromInt(0x3254));
            defer cuda.copy_source.setCurrent(previous);
            const stream: cuda.Stream = .{ .d = &d, .handle = @ptrFromInt(1) };
            var c: wg.Cache(wg.Key) = .{};

            try expectAfter(&c, stream, key(1, 3, 7), .{ 0, 0, 0, 1, 0 }); // a new slot runs eagerly once
            try expectAfter(&c, stream, key(1, 3, 7), .{ 1, 1, 0, 1, 1 }); // then is captured
            try expectAfter(&c, stream, key(1, 3, 7), .{ 1, 1, 0, 1, 2 }); // and replayed
            try expectAfter(&c, stream, key(2, 3, 7), .{ 2, 1, 1, 1, 3 }); // new values (a length, a request, a lane): updated
            try expectAfter(&c, stream, key(3, 3, 7), .{ 3, 1, 2, 1, 4 });
            try expectAfter(&c, stream, key(3, 3, 7), .{ 3, 1, 2, 1, 5 });
            Fake.verdict = .topology_changed;
            try expectAfter(&c, stream, key(4, 3, 7), .{ 4, 2, 3, 1, 6 }); // other launches: a new executable, the old freed
            try t.expectEqual(@as(usize, 1), Fake.destroyed);
            Fake.verdict = .success;
            try expectAfter(&c, stream, key(4, 3, 7), .{ 4, 2, 3, 1, 7 });
            try expectAfter(&c, stream, key(4, 4, 7), .{ 4, 2, 3, 2, 7 }); // another row count is another slot
            try expectAfter(&c, stream, key(4, 3, 8), .{ 4, 2, 3, 3, 7 }); // and another shape
            try t.expectEqual([4]u64{ 10, 1, 3, 3 }, [4]u64{ c.calls, c.captures, c.updates, c.replays });
            c.clear(t.allocator);
            try t.expectEqual(@as(usize, 2), Fake.destroyed);
        }

        const Buf = struct { ptr: u64 };
        const Pg = @import("cuda_glue.zig").NS(S).Pg;
        const Seq = struct {
            gen: u64,
            cap: usize = 262144,
            conv: [linear_n]Buf = @splat(.{ .ptr = 0 }),
            state: [linear_n]Buf = @splat(.{ .ptr = 0 }),
            kc: [attn_n]Buf = @splat(.{ .ptr = 0 }),
            vc: [attn_n]Buf = @splat(.{ .ptr = 0 }),
            ikc: [attn_n]Buf = @splat(.{ .ptr = 0 }),
            pooled: [attn_n]Buf = @splat(.{ .ptr = 0 }),
            tail: Buf = .{ .ptr = 0 },
            pg: Pg = .{},

            /// A sequence whose buffers start at `base`, each the next 64 KiB.
            fn at(gen: u64, base: u64) Seq {
                var q: Seq = .{ .gen = gen };
                var a = base;
                inline for (.{ "conv", "state", "kc", "vc", "ikc", "pooled" }) |f| {
                    for (&@field(q, f)) |*b| {
                        b.ptr = a;
                        a += 0x10000;
                    }
                }
                q.tail.ptr = a;
                return q;
            }
        };
        const linear_n = @import("cuda_prompt_wt.zig").NS(S).linear_n;
        const attn_n = @import("cuda_prompt_wt.zig").NS(S).attn_n;

        fn windowKey(seq: Seq, pos0: usize, rows: usize, hooks: parts.Hooks) wg.Key {
            var s: parts.Scratch = undefined;
            s.h = 0x3000;
            s.cap = 64;
            return .init(seq, pos0, rows, &s, 0x5000, 0x4000, hooks);
        }

        test "window graph keys: a length, a request or a lane moves in place; the score grid and outputs are slots" {
            const lane0: Seq = .at(1, 0x1000_0000);
            const lane1: Seq = .at(2, 0x2000_0000);
            const hooks: parts.Hooks = .{ .logits = .all, .logits_out = 0x6000, .host_logits = false };
            const base = windowKey(lane0, 9000, 3, hooks);
            const same = [_]wg.Key{
                windowKey(lane0, 9000 + 256, 3, hooks), // 256 tokens on: another score grid size
                windowKey(lane1, 9000, 3, hooks), // the next request, on another lane's buffers
                windowKey(lane0, 9000, 3, .{ .logits = .all, .logits_out = 0x7000, .host_logits = false }),
            };
            for (same) |k| {
                try t.expect(!std.meta.eql(k, base));
                try t.expectEqual(wg.slotOf(base), wg.slotOf(k));
            }
            try t.expectEqual(base, windowKey(lane0, 9000, 3, hooks));
            const other = [_]wg.Key{
                windowKey(lane0, 100, 3, hooks), // no score grid yet: other kernels
                windowKey(lane0, 9000, 4, hooks),
                windowKey(lane0, 9000, 3, .{ .logits = .all, .logits_out = 0x6000, .streams = 0x8000, .host_logits = false }),
            };
            for (other) |k| try t.expect(!std.meta.eql(wg.slotOf(base), wg.slotOf(k)));
            var kept: parts.Keep = .{};
            kept.layers[0].proj = 0x9000;
            const with_keep = windowKey(lane0, 9000, 3, .{ .logits = .all, .logits_out = 0x6000, .keep = &kept, .host_logits = false });
            try t.expect(!std.meta.eql(wg.slotOf(base), wg.slotOf(with_keep)));
            kept.layers[0].proj = 0xa000;
            try t.expectEqual(wg.slotOf(with_keep), wg.slotOf(windowKey(lane0, 9000, 3, .{ .logits = .all, .logits_out = 0x6000, .keep = &kept, .host_logits = false })));
        }

        const hooks0: parts.Hooks = .{ .logits = .all, .logits_out = 0x6000, .host_logits = false };

        /// The key's value of `seq` after `f` moved one of its buffers: another key, the same slot.
        fn expectMoves(seq: Seq, comptime f: []const u8, i: usize) !void {
            const base = windowKey(seq, 9000, 3, hooks0);
            var moved = seq;
            if (comptime std.mem.eql(u8, f, "tail")) moved.tail.ptr += 0x100 else @field(moved, f)[i].ptr += 0x100;
            const k = windowKey(moved, 9000, 3, hooks0);
            try t.expect(!std.meta.eql(k, base));
            try t.expectEqual(wg.slotOf(base), wg.slotOf(k));
        }

        test "window graph keys: any layer's state, conv window or cache at a new address is a new key on the same slot" {
            const q: Seq = .at(7, 0x1000_0000);
            for (0..linear_n) |i| {
                try expectMoves(q, "state", i);
                try expectMoves(q, "conv", i);
            }
            for (0..attn_n) |i| {
                inline for (.{ "kc", "vc", "ikc", "pooled" }) |f| try expectMoves(q, f, i);
            }
            try expectMoves(q, "tail", 0);
            var paged = q;
            paged.pg = .{ .pt = 0x7000_0000, .ps = 4, .ptok = 256 };
            const own_k = windowKey(q, 9000, 3, hooks0);
            const paged_k = windowKey(paged, 9000, 3, hooks0);
            try t.expect(!std.meta.eql(own_k, paged_k));
            try t.expect(!std.meta.eql(wg.slotOf(own_k), wg.slotOf(paged_k)));
        }

        test "window graph keys: equal tables give equal keys; a kept window's swapped states another, swapped back the first" {
            const a: Seq = .at(7, 0x1000_0000);
            var b: Seq = .at(7, 0x1000_0000);
            try t.expectEqual(windowKey(a, 9000, 3, hooks0), windowKey(b, 9000, 3, hooks0));
            // the states and a draft's spares trade places (Draft.settle), all layers at once
            var spare: [linear_n]Buf = undefined;
            for (&spare, 0..) |*x, i| x.ptr = 0x3000_0000 + i * 0x10000;
            for (&b.state, &spare) |*x, *y| std.mem.swap(Buf, x, y);
            const swapped = windowKey(b, 9000, 3, hooks0);
            try t.expect(!std.meta.eql(windowKey(a, 9000, 3, hooks0), swapped));
            for (&b.state, &spare) |*x, *y| std.mem.swap(Buf, x, y);
            try t.expectEqual(windowKey(a, 9000, 3, hooks0), windowKey(b, 9000, 3, hooks0));
        }

        const SettleOutcome = struct {
            args: [6][2]u64,
            tokens: [18]u32,
            kept: [6]usize,
            counts: [4]u64, // calls, captures, replays, updates
            fake: [5]usize,
            held: usize,
        };

        /// Six whole-window accepts: each direction repeats after one intervening settle of the other direction.
        fn runSettles() !SettleOutcome {
            const accept = @import("lanes").accept;
            Fake.reset();
            var d: cuda.Driver = undefined;
            Fake.install(&d);
            const previous = cuda.copy_source.current();
            cuda.copy_source.setCurrent(@ptrFromInt(0x3254));
            defer cuda.copy_source.setCurrent(previous);
            const stream: cuda.Stream = .{ .d = &d, .handle = @ptrFromInt(1) };
            var c: wg.Cache(wg.Key) = .{};
            defer c.clear(t.allocator);
            var q: Seq = .at(7, 0x1000_0000);
            var spare: [linear_n]Buf = undefined;
            for (&spare, 0..) |*x, i| x.ptr = 0x3000_0000 + i * 0x10000;
            var out: SettleOutcome = undefined;
            var keys: [2]?wg.Key = .{ null, null };
            for (0..6) |round| {
                var keep: parts.Keep = .{};
                keep.layers[0].state_out = spare[0].ptr;
                const hooks: parts.Hooks = .{ .logits = .all, .logits_out = 0x6000, .keep = &keep, .host_logits = false };
                const k = windowKey(q, 9000, 3, hooks);
                const parity = round % 2;
                if (keys[parity]) |old| try t.expectEqual(old, k) else keys[parity] = k;
                const payload = [2]u64{ q.state[0].ptr, spare[0].ptr };
                try c.run(t.allocator, stream, k, Pass{ .payload = payload });
                const base: u32 = @intCast(40 + 3 * round);
                const drafts = [3]u32{ base, base + 1, base + 2 };
                const picks = [3]u32{ base + 1, base + 2, base + 3 };
                const parents = try accept.rowParents(t.allocator, 3, null);
                defer t.allocator.free(parents);
                const path = try accept.acceptPath(t.allocator, &drafts, parents, &picks);
                defer t.allocator.free(path);
                out.kept[round] = path.len;
                var emitted: usize = 0;
                for (path[1..]) |row| {
                    out.tokens[3 * round + emitted] = accept.targetPick(&picks, parents, row);
                    emitted += 1;
                }
                out.tokens[3 * round + emitted] = picks[path[path.len - 1]];
                out.args[round] = Fake.out[round];
                for (&q.state, &spare) |*a, *b| std.mem.swap(Buf, a, b);
            }
            out.counts = .{ c.calls, c.captures, c.replays, c.updates };
            out.fake = .{ Fake.records, Fake.instantiates, Fake.updates, Fake.eager, Fake.launches };
            out.held = c.map.count();
            return out;
        }

        test "window graph parity: both settle directions replay identical payload bytes, tokens and full accepts" {
            const env = @import("sys").env;
            const name = "TF_FLASHNEXT_WINDOW_GRAPH_PARITY";
            _ = env.unsetenv(name);
            defer _ = env.unsetenv(name);
            try t.expect(!wg.retainSettleGraphs());
            const off = try runSettles();
            try t.expectEqual([4]u64{ 6, 1, 0, 4 }, off.counts);
            try t.expectEqual([5]usize{ 5, 1, 4, 1, 5 }, off.fake);
            try t.expectEqual(@as(usize, 1), off.held);

            try t.expectEqual(@as(c_int, 0), env.setenv(name, "1", 1));
            try t.expect(wg.retainSettleGraphs());
            const on = try runSettles();
            try t.expectEqual([4]u64{ 6, 2, 2, 0 }, on.counts);
            try t.expectEqual([5]usize{ 2, 2, 0, 2, 4 }, on.fake);
            try t.expectEqual(@as(usize, 2), on.held);

            try t.expectEqualSlices(u8, std.mem.asBytes(&off.args), std.mem.asBytes(&on.args));
            try t.expectEqualSlices(u32, &off.tokens, &on.tokens);
            try t.expectEqualSlices(usize, &off.kept, &on.kept);
            for (off.tokens, 0..) |token, i| try t.expectEqual(@as(u32, @intCast(41 + i)), token);
            for (off.kept) |kept| try t.expectEqual(@as(usize, 3), kept);
            for (1..6) |i| try t.expect(!std.meta.eql(off.args[i - 1], off.args[i]));
            var off_hash: [32]u8 = undefined;
            var on_hash: [32]u8 = undefined;
            std.crypto.hash.sha2.Sha256.hash(std.mem.asBytes(&off.tokens), &off_hash, .{});
            std.crypto.hash.sha2.Sha256.hash(std.mem.asBytes(&on.tokens), &on_hash, .{});
            try t.expectEqualSlices(u8, &off_hash, &on_hash);
        }

        var history: [2]i64 = .{ 0, 0 };

        /// A shared pass's lane over device buffers at `seq`'s addresses (a fake driver: nothing is called).
        fn laneOf(d: *const cuda.Driver, seq: *const Seq, bufs: *[2 * linear_n + 4 * attn_n]cuda.DeviceBuffer) parts.Lane {
            var n: usize = 0;
            inline for (.{ "conv", "state", "kc", "vc", "ikc", "pooled" }) |f| {
                for (@field(seq, f)) |b| {
                    bufs[n] = .{ .d = d, .ptr = b.ptr, .len = 0, .borrowed = true };
                    n += 1;
                }
            }
            const tail: cuda.DeviceBuffer = .{ .d = d, .ptr = seq.tail.ptr, .len = 0, .borrowed = true };
            const l, const s, const kv = .{ linear_n, 2 * linear_n, 2 * linear_n + attn_n };
            return .{ .seq = .{ .gen = seq.gen, .conv = bufs[0..l], .state = bufs[l..s], .kc = bufs[s..kv], .vc = bufs[kv..][0..attn_n], .ikc = bufs[kv + attn_n ..][0..attn_n], .pooled = bufs[kv + 2 * attn_n ..][0..attn_n], .tail = tail, .history = &history, .cap = seq.cap, .scores = 0, .pg = seq.pg }, .pos = 9000, .rows = 3 };
        }

        fn sharedKey(lanes: []const parts.Lane) wg.SharedKey {
            var s: parts.Scratch = undefined;
            s.h = 0x3000;
            s.cap = 64;
            return .init(lanes, &s, 0x5000, 0x4000, 0x6000, false);
        }

        test "shared window keys: any lane's layer at a new address is a new key on the same slot; equal tables equal keys" {
            var d: cuda.Driver = undefined;
            const q0: Seq = .at(1, 0x1000_0000);
            const q1: Seq = .at(2, 0x2000_0000);
            var b0: [2 * linear_n + 4 * attn_n]cuda.DeviceBuffer = undefined;
            var b1: [2 * linear_n + 4 * attn_n]cuda.DeviceBuffer = undefined;
            var lanes = [_]parts.Lane{ laneOf(&d, &q0, &b0), laneOf(&d, &q1, &b1) };
            const base = sharedKey(&lanes);
            var c0: [2 * linear_n + 4 * attn_n]cuda.DeviceBuffer = undefined;
            var c1: [2 * linear_n + 4 * attn_n]cuda.DeviceBuffer = undefined;
            try t.expectEqual(base, sharedKey(&[_]parts.Lane{ laneOf(&d, &q0, &c0), laneOf(&d, &q1, &c1) }));
            for ([_]*[2 * linear_n + 4 * attn_n]cuda.DeviceBuffer{ &b0, &b1 }) |bufs| {
                for (bufs) |*b| {
                    b.ptr += 0x100;
                    const k = sharedKey(&lanes);
                    b.ptr -= 0x100;
                    try t.expect(!std.meta.eql(k, base));
                    try t.expectEqual(wg.slotOf(base), wg.slotOf(k));
                }
            }
            try t.expectEqual(base, sharedKey(&lanes));
            var paged_q = q0;
            paged_q.pg = .{ .pt = 0x7000_0000, .ps = 4, .ptok = 256 };
            const paged_lanes = [_]parts.Lane{ laneOf(&d, &paged_q, &c0), laneOf(&d, &q1, &c1) };
            try t.expect(!std.meta.eql(wg.slotOf(base), wg.slotOf(sharedKey(&paged_lanes))));
        }

        test "SharedKey.initStaged is slot-agnostic across lane pointers and <=8-row shapes, and separates distinct grids/taps/keeps" {
            const windows = @import("cuda_prompt_windows.zig").NS(S);
            // canGraphShared: non-pocket rounds graph even with taught streams (reads == .all); pockets/TP/media refuse
            try t.expect(windows.canGraphShared(true, false, false, false, false, false));
            try t.expect(!windows.canGraphShared(false, false, false, false, false, false));
            try t.expect(!windows.canGraphShared(true, true, false, false, false, false));
            try t.expect(!windows.canGraphShared(true, false, true, false, false, false));
            try t.expect(!windows.canGraphShared(true, false, false, true, false, false));
            try t.expect(!windows.canGraphShared(true, false, false, false, true, false));
            try t.expect(windows.canGraphShared(true, false, false, false, true, true));

            var d: cuda.Driver = undefined;
            const q0: Seq = .at(1, 0x1000_0000);
            const q1: Seq = .at(2, 0x2000_0000);
            const q2: Seq = .at(9, 0x9000_0000);
            var b0: [2 * linear_n + 4 * attn_n]cuda.DeviceBuffer = undefined;
            var b1: [2 * linear_n + 4 * attn_n]cuda.DeviceBuffer = undefined;
            var b2: [2 * linear_n + 4 * attn_n]cuda.DeviceBuffer = undefined;
            var l_a = [_]parts.Lane{ laneOf(&d, &q0, &b0), laneOf(&d, &q1, &b1) };
            l_a[0].rows = 4;
            l_a[1].rows = 4;
            l_a[0].taps = 0xAAAA_0000;
            l_a[1].taps = 0xBBBB_0000;
            var l_b = [_]parts.Lane{ laneOf(&d, &q2, &b2), laneOf(&d, &q0, &b0) };
            l_b[0].rows = 2;
            l_b[1].rows = 6;
            l_b[0].taps = 0xCCCC_0000;
            l_b[1].taps = 0xDDDD_0000;
            var s: parts.Scratch = undefined;
            s.h = 0x3000;
            s.cap = 64;
            const taps: parts.Taps = .{ .count = 2, .layers = .{ 1, 5, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff } };
            const ka = wg.SharedKey.initStaged(&l_a, &s, 0x5000, 0x4000, 0x6000, taps, 0);
            const kb = wg.SharedKey.initStaged(&l_b, &s, 0x5000, 0x4000, 0x6000, taps, 0);
            // different gens, buffer addresses, and <=8 lane row splits (4+4 vs 2+6) produce the exact same key
            try t.expectEqual(ka, kb);
            // distinct from per-lane SharedKey.initTaps
            try t.expect(!std.meta.eql(ka, wg.SharedKey.initTaps(&l_a, &s, 0x5000, 0x4000, 0x6000, true, taps)));
            // negative controls: keeps_mask, taps, grid_rows > 8, or out pointer must change key
            try t.expect(!std.meta.eql(ka, wg.SharedKey.initStaged(&l_a, &s, 0x5000, 0x4000, 0x6000, taps, 1)));
            try t.expect(!std.meta.eql(ka, wg.SharedKey.initStaged(&l_a, &s, 0x5000, 0x4000, 0x6000, .{}, 0)));
            try t.expect(!std.meta.eql(ka, wg.SharedKey.initStaged(&l_a, &s, 0x5000, 0x4000, 0x7000, taps, 0)));
            l_b[1].rows = 9;
            l_b[0].rows = 1;
            const k_wide = wg.SharedKey.initStaged(&l_b, &s, 0x5000, 0x4000, 0x6000, taps, 0);
            try t.expect(!std.meta.eql(ka, k_wide));
            try t.expect(!std.meta.eql(wg.slotOf(ka), wg.slotOf(k_wide)));
        }

        test "canStageAll and gdnKeepsMask: positive and negative eligibility controls" {
            const windows = @import("cuda_prompt_windows.zig").NS(S);
            const Layer = @import("cuda_prompt_load.zig").NS(S).Layer;
            const env = @import("sys").env;
            _ = env.unsetenv("TF_FLASHNEXT_GDN_LANES");
            var d: cuda.Driver = undefined;
            const f: cuda.Function = .{ .d = &d, .handle = @ptrFromInt(1) };
            var lw: Layer = undefined;
            @memset(std.mem.asBytes(&lw), 0);
            lw.linear = true;
            lw.heads = .full;
            const layers = [_]Layer{lw};
            var conv = [_]cuda.DeviceBuffer{ .{ .d = &d, .ptr = 0x10000, .len = 0 }, .{ .d = &d, .ptr = 0x20000, .len = 0 } };
            var st = [_]cuda.DeviceBuffer{ .{ .d = &d, .ptr = 0x30000, .len = 0 }, .{ .d = &d, .ptr = 0x40000, .len = 0 } };
            var ls = [_]parts.Lane{
                .{ .seq = .{ .conv = conv[0..1], .state = st[0..1], .kc = &.{}, .vc = &.{}, .ikc = &.{}, .pooled = &.{}, .tail = .{ .d = &d, .ptr = 0x50000, .len = 0 }, .history = &history, .cap = 4096, .scores = 0 }, .pos = 0, .rows = 4 },
                .{ .seq = .{ .conv = conv[1..2], .state = st[1..2], .kc = &.{}, .vc = &.{}, .ikc = &.{}, .pooled = &.{}, .tail = .{ .d = &d, .ptr = 0x60000, .len = 0 }, .history = &history, .cap = 4096, .scores = 0 }, .pos = 0, .rows = 4 },
            };
            const FakeTri = struct {
                fn_opt: ?cuda.Function,
                pub fn pleConvLanesFn(tr: @This()) ?cuda.Function {
                    return tr.fn_opt;
                }
            };
            var sc: parts.Scratch = undefined;
            sc.proj = 0x100000;
            const FakePass = struct {
                tri: FakeTri,
                s: *parts.Scratch,
                m: struct { collective: ?*const u8 = null, loop: ?*const u8 = null, layers: []const Layer },
            };
            var p: FakePass = .{ .tri = .{ .fn_opt = f }, .s = &sc, .m = .{ .layers = &layers } };
            try t.expect(windows.canStageAll(&p, &ls));
            try t.expectEqual(@as(u64, 0), windows.gdnKeepsMask(&p, &ls));
            var keep: parts.Keep = .{};
            keep.layers[0] = .{ .proj = 0x80000, .hist = 0x90000, .state_out = 0xA0000 };
            ls[1].keep = &keep;
            try t.expect(windows.canStageAll(&p, &ls));
            try t.expectEqual(@as(u64, 1), windows.gdnKeepsMask(&p, &ls));
            // negative controls
            ls[0].streams = 0x1000;
            try t.expect(!windows.canStageAll(&p, &ls));
            ls[0].streams = 0;
            ls[0].logits = 0x1000;
            try t.expect(!windows.canStageAll(&p, &ls));
            ls[0].logits = 0;
            ls[0].rows = 64;
            try t.expect(!windows.canStageAll(&p, &ls));
            ls[0].rows = 4;
            p.tri.fn_opt = null;
            try t.expect(!windows.canStageAll(&p, &ls));
            p.tri.fn_opt = f;
            const dummy: u8 = 0;
            p.m.loop = &dummy;
            try t.expect(!windows.canStageAll(&p, &ls));
            p.m.loop = null;
            p.m.collective = &dummy;
            try t.expect(!windows.canStageAll(&p, &ls));
        }

        test "shared graph cache: failed first launch, OOM insert, and capture/upload failures leave no stale or leaked handles" {
            Fake.reset();
            var d: cuda.Driver = undefined;
            Fake.install(&d);
            const previous = cuda.copy_source.current();
            cuda.copy_source.setCurrent(@ptrFromInt(0x3254));
            defer cuda.copy_source.setCurrent(previous);
            const stream: cuda.Stream = .{ .d = &d, .handle = @ptrFromInt(1) };
            const k: wg.SharedKey = .{ .lanes = 2, .rows = 8, .attn = true, .shape = 0x57A6_ED01, .moving = 0x11 };

            // 1. Failed first launch evicts the entry and destroys exec once; later capture/replay stay clean.
            {
                var c: wg.Cache(wg.SharedKey) = .{};
                defer c.clear(t.allocator);
                try c.run(t.allocator, stream, k, Pass{}); // eager warmup
                Fake.launch_fails = true;
                try t.expectError(error.NotReady, c.run(t.allocator, stream, k, Pass{}));
                Fake.launch_fails = false;
                try t.expectEqual(@as(usize, 1), Fake.destroyed);
                try t.expectEqual(@as(u32, 0), c.map.count());
                try t.expect(!c.off);
                try c.run(t.allocator, stream, k, Pass{}); // recaptures and launches cleanly
                try c.run(t.allocator, stream, k, Pass{}); // replays cleanly
                try t.expectEqual(@as(usize, 2), Fake.launches);
                c.clear(t.allocator);
                try t.expectEqual(@as(usize, 2), Fake.destroyed); // first handle not destroyed twice
                try t.expectEqual(Fake.records, Fake.graph_destroyed);
            }

            // 2. OOM during map reservation fails before capture and leaves map and pending empty.
            {
                Fake.reset();
                var c: wg.Cache(wg.SharedKey) = .{};
                defer c.clear(t.allocator);
                try c.run(t.allocator, stream, k, Pass{}); // warm seen with real allocator
                var fail_alloc = t.FailingAllocator.init(t.allocator, .{ .fail_index = 0 });
                try t.expectError(error.OutOfMemory, c.run(fail_alloc.allocator(), stream, k, Pass{}));
                try t.expectEqual(@as(usize, 0), Fake.records);
                try t.expectEqual(@as(usize, 0), Fake.destroyed);
                try t.expect(c.pending == null);
                try t.expectEqual(@as(u32, 0), c.map.count());
                try t.expectEqual(Fake.records, Fake.graph_destroyed);
            }

            // 3. Instantiate or upload failure frees temporary handles, flips off=true, and falls back eagerly.
            inline for (.{ "instantiate", "upload" }) |where| {
                Fake.reset();
                var c: wg.Cache(wg.SharedKey) = .{};
                defer c.clear(t.allocator);
                try c.run(t.allocator, stream, k, Pass{}); // eager warmup
                if (comptime std.mem.eql(u8, where, "instantiate")) Fake.instantiate_fails = true else Fake.upload_fails = true;
                try c.run(t.allocator, stream, k, Pass{}); // fails capture, runs eagerly
                Fake.instantiate_fails = false;
                Fake.upload_fails = false;
                try t.expect(c.off);
                try t.expectEqual(@as(u32, 0), c.map.count());
                try t.expectEqual(Fake.records, Fake.graph_destroyed);
                try t.expectEqual(Fake.instantiates, Fake.destroyed);
                try c.run(t.allocator, stream, k, Pass{}); // subsequent pass stays eager
                try t.expectEqual(@as(usize, 3), Fake.eager);
                try t.expectEqual(@as(usize, 0), Fake.launches);
            }
        }
    };
}
