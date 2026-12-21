//! The real engine, GPU drawer and queued logit capture share one gate on Metal, CUDA and the host instrument.
const std = @import("std");
const fixture = @import("device_fixture.zig");
const cfg = @import("config.zig");
pub fn Gate(comptime G: type, comptime D: type, comptime L: type, comptime read: anytype) type {
    const E = @import("engine.zig").Engine(G);
    const B = G.Storage;
    return struct {
        const Self = @This();
        pub const Output = struct { logits: []u16, picks: []u32 };
        a: std.mem.Allocator,
        e: *E,
        d: *D,
        buffer: B.Buffer,
        const Capture = struct {
            gate: *Self,
            pub fn encode(c: @This(), _: *G, x: E.Tensor, items: []const E.Segment) !void {
                const s = c.gate;
                if (x.rows > 32 or x.kind != .bf16) return error.Qwen4DeviceCapture;
                try s.e.backend.copy(s.buffer, 0, x.buffer, x.offset, try x.bytes());
                var positions: [32]u64 = undefined;
                var at: usize = 0;
                for (items) |item| for (0..item.tokens.len) |r| {
                    positions[at] = item.state.pos + r;
                    at += 1;
                };
                if (at != x.rows) return error.Qwen4DeviceCapture;
                try s.d.draw(x, 0, positions[0..at], null, &.{});
            }
        };
        pub fn run(s: *Self, items: []const E.Segment) !Output {
            var count: usize = 0;
            for (items) |item| count += item.tokens.len;
            const logits = try s.a.alloc(u16, count * s.e.c.vocab);
            const picks = try s.a.alloc(u32, count);
            var p: cfg.Problem = .{};
            try s.e.forward(items, Capture{ .gate = s }, &p);
            try s.e.backend.drain();
            try read(s.e.backend, s.buffer, std.mem.sliceAsBytes(logits));
            try s.d.read(0, picks);
            return .{ .logits = logits, .picks = picks };
        }
        pub fn one(s: *Self, slot: *E.Slot, tokens: []const u32) !Output {
            return s.run(&.{.{ .state = &slot.state, .tokens = tokens }});
        }
        pub fn equal(name: []const u8, want: Output, got: Output) !void {
            try fixture.same(u16, name, want.logits, got.logits);
            try fixture.same(u32, name, want.picks, got.picks);
        }
        pub fn sameCommittedState(s: *Self, name: []const u8, left: *E.Slot, right: *E.Slot) !void {
            if (left.state.pos != right.state.pos) return error.Qwen4DeviceStatePosition;
            try fixture.same(u32, name, left.state.history(), right.state.history());
            const Snapshot = @import("snapshot.zig").Snapshot(B);
            var left_snapshot = try Snapshot.open(s.a, &left.state, @splat(0x56), std.math.maxInt(u64));
            defer left_snapshot.close() catch {};
            var right_snapshot = try Snapshot.open(s.a, &right.state, @splat(0x56), std.math.maxInt(u64));
            defer right_snapshot.close() catch {};
            try left_snapshot.capture(&left.state, @splat(0x56));
            try right_snapshot.capture(&right.state, @splat(0x56));
            if (left_snapshot.payload_bytes != right_snapshot.payload_bytes) return error.Qwen4DeviceStateLayout;
            const left_bytes = try s.a.alloc(u8, left_snapshot.payload_bytes);
            defer s.a.free(left_bytes);
            const right_bytes = try s.a.alloc(u8, right_snapshot.payload_bytes);
            defer s.a.free(right_bytes);
            try s.e.backend.read(left_snapshot.buffer, 0, left_bytes);
            try s.e.backend.read(right_snapshot.buffer, 0, right_bytes);
            try fixture.same(u8, name, left_bytes, right_bytes);
        }
        pub fn sameSnapshotPayload(s: *Self, name: []const u8, slot: *E.Slot, expected: anytype, key: [32]u8) !void {
            const Snapshot = @import("snapshot.zig").Snapshot(B);
            if (!expected.ready or expected.at != slot.state.pos) {
                if (fixture.say != .nothing) std.debug.print("FAIL qwen4 {s}: saved_ready={any} saved_at={d} state_pos={d}\n", .{ name, expected.ready, expected.at, slot.state.pos });
                return error.Qwen4DeviceSnapshotShape;
            }
            var actual = Snapshot.open(s.a, &slot.state, key, std.math.maxInt(u64)) catch |err| {
                if (fixture.say != .nothing) std.debug.print("FAIL qwen4 {s}: snapshot open refused: {t}\n", .{ name, err });
                return err;
            };
            defer actual.close() catch {};
            actual.capture(&slot.state, key) catch |err| {
                if (fixture.say != .nothing) std.debug.print("FAIL qwen4 {s}: snapshot capture refused: {t} at={d} pos={d}\n", .{ name, err, actual.at, slot.state.pos });
                return err;
            };
            if (actual.payload_bytes != expected.payload_bytes) {
                if (fixture.say != .nothing) std.debug.print("FAIL qwen4 {s}: snapshot payload bytes saved={d} actual={d}\n", .{ name, expected.payload_bytes, actual.payload_bytes });
                return error.Qwen4DeviceSnapshotShape;
            }
            const expected_bytes = try s.a.alloc(u8, expected.payload_bytes);
            defer s.a.free(expected_bytes);
            const actual_bytes = try s.a.alloc(u8, actual.payload_bytes);
            defer s.a.free(actual_bytes);
            try s.e.backend.read(expected.buffer, 0, expected_bytes);
            try s.e.backend.read(actual.buffer, 0, actual_bytes);
            try fixture.same(u8, name, expected_bytes, actual_bytes);
        }
        pub fn slice(s: *const Self, out: Output, start: usize, end: usize) !Output {
            const vocab = s.e.c.vocab;
            const first = std.math.mul(usize, start, vocab) catch return error.Qwen4DeviceSliceShape;
            const last = std.math.mul(usize, end, vocab) catch return error.Qwen4DeviceSliceShape;
            if (start > end or end > out.picks.len or last > out.logits.len) {
                if (fixture.say != .nothing) std.debug.print("FAIL qwen4 device slice: start={d} end={d} vocab={d} picks={d} logits={d}\n", .{ start, end, vocab, out.picks.len, out.logits.len });
                return error.Qwen4DeviceSliceShape;
            }
            return .{ .logits = out.logits[first..last], .picks = out.picks[start..end] };
        }
        pub fn runAll(a: std.mem.Allocator, io: std.Io, b: *B, loader: anytype, d: *D) !void {
            var arena: std.heap.ArenaAllocator = .init(a);
            defer arena.deinit();
            const mem = arena.allocator();
            const file = try fixture.Fixture.open(a, io);
            defer file.close();
            var p: cfg.Problem = .{};
            const e = @import("engine.zig").Engine(G).open(a, io, file.path, b, .{ .capacity = 32, .window = 16, .streams = 2, .budget = std.math.maxInt(u64), .frame_rotation = .disabled, .frame_rotation_metrics = true }, &p, loader) catch |err| {
                if (fixture.say != .nothing) std.debug.print("FAIL qwen4 engine open: {s}: {t}\n", .{ p.name(), err });
                return err;
            };
            var closed = false;
            defer if (!closed) e.close() catch {};
            const buffer = try b.allocate(32 * e.c.vocab * 2);
            var released = false;
            defer if (!released) {
                if (b.drain()) |_| b.release(buffer) else |_| {}
            };
            var s: Self = .{ .a = mem, .e = e, .d = d, .buffer = buffer };
            const doc = try std.json.parseFromSlice(fixture.Oracle, mem, if (@hasDecl(@TypeOf(loader), "reference")) @TypeOf(loader).reference else fixture.reference, .{});
            const ids = doc.value.tokens;
            const left = try e.lease();
            const right = try e.lease();
            const baseline = try s.one(left, ids);
            try fixture.oracle(doc.value, baseline.logits, baseline.picks);
            try e.keep(left, ids.len);
            if (fixture.say == .all) std.debug.print("PASS qwen4 binary64: {d} logits and {d} GPU token picks\n", .{
                baseline.logits.len, baseline.picks.len,
            });
            for (0..5) |_| {
                try left.state.reset();
                try equal("repeat", baseline, try s.one(left, ids));
                try e.keep(left, ids.len);
            }
            for (1..ids.len) |cut| {
                try left.state.reset();
                const first = try s.one(left, ids[0..cut]);
                try e.keep(left, cut);
                try equal("prompt cut prefix", try s.slice(baseline, 0, cut), first);
                try equal("prompt cut suffix", try s.slice(baseline, cut, ids.len), try s.one(left, ids[cut..]));
                try e.keep(left, ids.len - cut);
                try left.state.reset();
                _ = try s.one(left, ids[0..cut]);
                try e.keep(left, cut);
                var saved = try @import("snapshot.zig").Snapshot(B).open(a, &left.state, @splat(17), std.math.maxInt(u64));
                defer saved.close() catch {};
                try saved.capture(&left.state, @splat(17));
                try right.state.reset();
                try saved.restore(&right.state, @splat(17));
                try equal("resumed suffix", try s.slice(baseline, cut, ids.len), try s.one(right, ids[cut..]));
                try e.keep(right, ids.len - cut);
            }
            if (fixture.say == .all) std.debug.print(
                "PASS qwen4 prompt cuts and resumed == fresh: {d} cuts, every logit and token\n",
                .{ids.len - 1},
            );
            const other = [_]u32{ 19, 1, 4, 17, 9, 6, 12, 24, 8, 3, 5, 11, 20, 23, 25, 26 };
            try right.state.reset();
            const other_baseline = try s.one(right, &other);
            try e.keep(right, other.len);
            try left.state.reset();
            try right.state.reset();
            for (0..ids.len) |r| {
                const shared = try s.run(&.{ .{ .state = &left.state, .tokens = ids[r..][0..1] }, .{ .state = &right.state, .tokens = other[r..][0..1] } });
                try equal("concurrent left", try s.slice(baseline, r, r + 1), try s.slice(shared, 0, 1));
                try equal("concurrent right", try s.slice(other_baseline, r, r + 1), try s.slice(shared, 1, 2));
                try e.keep(left, 1);
                try e.keep(right, 1);
            }
            try left.state.reset();
            try right.state.reset();
            const paired = try s.run(&.{ .{ .state = &left.state, .tokens = ids }, .{ .state = &right.state, .tokens = &other } });
            try equal("concurrent packed left", baseline, try s.slice(paired, 0, ids.len));
            try equal("concurrent packed right", other_baseline, try s.slice(paired, ids.len, ids.len + other.len));
            try e.keep(left, ids.len);
            try e.keep(right, other.len);
            if (fixture.say == .all) std.debug.print(
                "PASS qwen4 concurrent == solo: unequal histories, single rows and packed prompts\n",
                .{},
            );
            for (0..ids.len) |accepted| {
                try left.state.reset();
                _ = try s.one(left, ids);
                try e.keep(left, accepted);
                try equal("partial acceptance", try s.slice(baseline, accepted, ids.len), try s.one(left, ids[accepted..]));
                try e.keep(left, ids.len - accepted);
            }
            try left.state.reset();
            _ = try s.one(left, ids[0..7]);
            try left.state.abort();
            try equal("abort retry", baseline, try s.one(left, ids));
            try e.keep(left, ids.len);
            try e.release(left);
            try e.release(right);
            try @import("device_lanes.zig").run(E, D, L, a, io, e, d, ids);
            try b.drain();
            b.release(buffer);
            released = true;
            try e.close();
            closed = true;
            if (fixture.say != .all) return;
            std.debug.print("N/A qwen4 MTP head: this gate checks the target; the head only proposes drafts the target verifies\n", .{});
            std.debug.print(
                "PASS qwen4 device: binary64, tokens, repeats, cuts, resume, concurrency, rollback and copied drafts\n",
                .{},
            );
        }
        /// Runs a distinct resident reference, split replay engine and split-trace refusal control.
        pub const runFrameRotation = @import("device_rotation_gate.zig").Gate(Self, E, B, D, L).runFrameRotation;
    };
}
