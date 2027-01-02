//! Exact paired native inference on the packed K4 table and its independent inline-BF16 expansion.
const std = @import("std");
const fx = @import("exl3_ngram_fixture.zig");
const same = @import("device_fixture.zig").same;
const cfg = @import("config.zig");
const ids = [_]u32{ 1, 7, 3, 11, 5, 19, 2, 23, 13, 29, 17, 31 };
const other = [_]u32{ 19, 1, 4, 17, 9, 6, 12, 24 };
const steps = 4;

pub fn run(comptime G: type, comptime D: type, comptime L: type, comptime read: anytype, a: std.mem.Allocator, io: std.Io, b: *G.Storage, loader: anytype) !void {
    if (comptime !G.has_exl3) @compileError("the K4 ngram gate opens EXL3 packs: build its Gpu over a core with exl3_projection");
    const E = @import("engine.zig").Engine(G);
    const Gate = @import("device_gate.zig").Gate(G, D, L, read);
    const S = struct {
        const Self = @This();
        k: Gate,
        ref: Gate,
        io: std.Io,
        output_pairs: usize = 0,
        state_pairs: usize = 0,
        prefill_ns: [2]i128 = .{ 0, 0 },
        decode_ns: [2]i128 = .{ 0, 0 },
        fn output(out: Gate.Output) !void {
            var nonzero = false;
            var distinct = false;
            for (out.logits) |v| {
                if (v & 0x7f80 == 0x7f80) return error.K4NonfiniteLogit;
                nonzero = nonzero or v & 0x7fff != 0;
                distinct = distinct or v != out.logits[0];
            }
            if (!nonzero or !distinct) return error.K4VacuousLogits;
            for (out.picks) |v| if (v >= 256) return error.K4BadToken;
        }
        fn pair(s: *Self, left: []const E.Segment, right: []const E.Segment) !Gate.Output {
            const start = std.Io.Clock.awake.now(s.io).toNanoseconds();
            const k = try s.k.run(left);
            const middle = std.Io.Clock.awake.now(s.io).toNanoseconds();
            const r = try s.ref.run(right);
            const end = std.Io.Clock.awake.now(s.io).toNanoseconds();
            var decode = true;
            for (left) |seg| decode = decode and seg.tokens.len == 1;
            const times = if (decode) &s.decode_ns else &s.prefill_ns;
            times[0] += middle - start;
            times[1] += end - middle;
            try output(k);
            try output(r);
            try Gate.equal("K4 vs independent BF16 logits and token IDs", r, k);
            s.output_pairs += 1;
            return k;
        }
        fn one(s: *Self, k: *E.Slot, r: *E.Slot, tokens: []const u32) !Gate.Output {
            return s.pair(&.{.{ .state = &k.state, .tokens = tokens }}, &.{.{ .state = &r.state, .tokens = tokens }});
        }
        fn keep(s: *Self, k: *E.Slot, r: *E.Slot, n: usize) !void {
            try s.k.e.keep(k, n);
            try s.ref.e.keep(r, n);
            try s.state(k, r);
        }
        fn state(s: *Self, k: *E.Slot, r: *E.Slot) !void {
            const Snapshot = @import("snapshot.zig").Snapshot(G.Storage);
            var x = try Snapshot.open(s.k.a, &k.state, @splat(0x63), std.math.maxInt(u64));
            defer x.close() catch {};
            var y = try Snapshot.open(s.k.a, &r.state, @splat(0x63), std.math.maxInt(u64));
            defer y.close() catch {};
            try x.capture(&k.state, @splat(0x63));
            try y.capture(&r.state, @splat(0x63));
            if (x.at != y.at or x.payload_bytes != y.payload_bytes) return error.K4StateShape;
            try s.k.e.backend.drain();
            const xb = try s.k.a.alloc(u8, x.payload_bytes);
            const yb = try s.k.a.alloc(u8, y.payload_bytes);
            try read(s.k.e.backend, x.buffer, xb);
            try read(s.ref.e.backend, y.buffer, yb);
            try same(u8, "K4 kept persistent state bytes", yb, xb);
            try same(u32, "K4 kept token history", y.tokens, x.tokens);
            s.state_pairs += 1;
        }
        fn hash(bytes: []const u8) [64]u8 {
            var h: [32]u8 = undefined;
            std.crypto.hash.sha2.Sha256.hash(bytes, &h, .{});
            return std.fmt.bytesToHex(h, .lower);
        }
        fn reset(k: *E.Slot, r: *E.Slot) !void {
            try k.state.reset();
            try r.state.reset();
        }
        fn restoreKept(s: *Self, slot: *E.Slot) !void {
            var saved = try @import("snapshot.zig").Snapshot(G.Storage).open(s.k.a, &slot.state, @splat(0x63), std.math.maxInt(u64));
            defer saved.close() catch {};
            try saved.capture(&slot.state, @splat(0x63));
            try slot.state.reset();
            try saved.restore(&slot.state, @splat(0x63));
        }
        fn lookups(s: *Self) !void {
            if (s.k.e.reader.ngram_k != 4 or s.k.e.reader.stats.packed_ple != .exl3 or s.ref.e.reader.stats.packed_ple != .bf16) return error.K4WrongLoadedLayout;
            const codes = try s.k.e.reader.get(fx.table ++ ".shard_0.trellis");
            if (codes.shape[0] != 22 or codes.shape[1] != 33 or codes.bytes.len != 22 * 66) return error.K4WrongRowStride;
            var p: cfg.Problem = .{};
            var x: [fx.width]u16 = undefined;
            var y: [fx.width]u16 = undefined;
            for (0..88) |id| {
                try s.k.e.weights.lookup(fx.table, id, &x, &p);
                try s.ref.e.weights.lookup(fx.table, id, &y, &p);
                try same(u16, "K4 every real lookup row", &y, &x);
            }
            var all: [88]usize = undefined;
            for (&all, 0..) |*v, i| v.* = i;
            var xb: [88 * fx.width]u16 = undefined;
            var yb: [88 * fx.width]u16 = undefined;
            try s.k.e.weights.lookupPleBatch(fx.table, &all, 22, fx.heads, fx.width, &xb, &p);
            try s.ref.e.weights.lookupPleBatch(fx.table, &all, 22, fx.heads, fx.width, &yb, &p);
            try same(u16, "K4 real batch lookup", &yb, &xb);
        }
    };
    const Tap = struct {
        backend: *G.Storage,
        buffer: G.Storage.Buffer,
        rows: usize = 0,
        fn emit(ctx: *anyopaque, name: []const u8, buffer: G.Storage.Buffer, offset: usize, rows: usize, width: usize, kind: @import("node_trace.zig").Kind, _: usize) !void {
            if (!std.mem.eql(u8, name, "model.layers.0.ple.embedding")) return;
            const self: *@This() = @ptrCast(@alignCast(ctx));
            if (self.rows != 0 or rows > 32 or width != fx.heads * fx.width or kind != .bf16) return error.K4PleTapShape;
            self.rows = rows;
            try self.backend.copy(self.buffer, 0, buffer, offset, rows * width * 2);
        }
    };
    const files = try fx.Files.open(a, io);
    defer files.close();
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const mem = arena.allocator();
    const begin = std.Io.Clock.awake.now(io).toNanoseconds();
    var p: cfg.Problem = .{};
    const options: @import("native_admission.zig").Options = .{ .capacity = 32, .window = 16, .streams = 2, .budget = std.math.maxInt(u64) };
    const k = try E.open(a, io, files.encoded, b, options, &p, loader);
    var k_closed = false;
    defer if (!k_closed) k.close() catch {};
    const middle = std.Io.Clock.awake.now(io).toNanoseconds();
    const ref = try E.open(a, io, files.expanded, b, options, &p, loader);
    var ref_closed = false;
    defer if (!ref_closed) ref.close() catch {};
    const loaded = std.Io.Clock.awake.now(io).toNanoseconds();
    var drawer = try D.load(a, b, k.c.vocab, 32, 2);
    var drawer_closed = false;
    defer if (!drawer_closed) drawer.close() catch {};
    const kb = try b.allocate(32 * k.c.vocab * 2);
    defer if (b.drain()) |_| b.release(kb) else |_| {};
    const rb = try b.allocate(32 * ref.c.vocab * 2);
    defer if (b.drain()) |_| b.release(rb) else |_| {};
    var s: S = .{ .k = .{ .a = mem, .e = k, .d = &drawer, .buffer = kb }, .ref = .{ .a = mem, .e = ref, .d = &drawer, .buffer = rb }, .io = io };
    try s.lookups();
    const looked = std.Io.Clock.awake.now(io).toNanoseconds();
    const kl = try k.lease();
    const kr = try k.lease();
    const rl = try ref.lease();
    const rr = try ref.lease();
    const tb = try b.allocate(32 * fx.heads * fx.width * 2);
    defer if (b.drain()) |_| b.release(tb) else |_| {};
    const ub = try b.allocate(32 * fx.heads * fx.width * 2);
    defer if (b.drain()) |_| b.release(ub) else |_| {};
    var tap: Tap = .{ .backend = b, .buffer = tb };
    var ref_tap: Tap = .{ .backend = b, .buffer = ub };
    k.trace = .{ .ctx = &tap, .emit = Tap.emit };
    ref.trace = .{ .ctx = &ref_tap, .emit = Tap.emit };
    defer {
        if (!k_closed) k.trace = null;
        if (!ref_closed) ref.trace = null;
    }
    const first = try s.one(kl, rl, &ids);
    k.trace = null;
    ref.trace = null;
    if (tap.rows != ids.len or ref_tap.rows != ids.len) return error.K4PleNotUsed;
    const staged = try mem.alloc(u16, ids.len * fx.heads * fx.width);
    const ref_staged = try mem.alloc(u16, staged.len);
    try read(b, tb, std.mem.sliceAsBytes(staged));
    try read(b, ub, std.mem.sliceAsBytes(ref_staged));
    try same(u16, "K4 actual forward PLE staged rows", ref_staged, staged);
    var nonzero: usize = 0;
    for (staged) |v| {
        if (v & 0x7f80 == 0x7f80) return error.K4NonfinitePle;
        nonzero += @intFromBool(v & 0x7fff != 0);
    }
    if (nonzero == 0) return error.K4ZeroPle;
    try s.keep(kl, rl, ids.len);
    try S.reset(kl, rl);
    try Gate.equal("K4 untapped forward == observed forward", first, try s.one(kl, rl, &ids));
    try s.keep(kl, rl, ids.len);
    const second = try s.one(kr, rr, &other);
    try s.keep(kr, rr, other.len);
    // Every input row is equal in one prompt call and in independent decode calls.
    try S.reset(kl, rl);
    for (ids, 0..) |_, i| {
        try Gate.equal("K4 prefill == decode", try s.k.slice(first, i, i + 1), try s.one(kl, rl, ids[i..][0..1]));
        try s.keep(kl, rl, 1);
    }
    try S.reset(kl, rl);
    _ = try s.one(kl, rl, ids[0..5]);
    try s.keep(kl, rl, 5);
    try s.restoreKept(kl);
    try s.restoreKept(rl);
    try Gate.equal("K4 saved/resumed suffix == fresh", try s.k.slice(first, 5, ids.len), try s.one(kl, rl, ids[5..]));
    try s.keep(kl, rl, ids.len - 5);
    // Retain actual free-running solo continuations, then demand identical tokens/logits with both streams active.
    var solo_left: [steps]Gate.Output = undefined;
    var solo_right: [steps]Gate.Output = undefined;
    var next_left = first.picks[first.picks.len - 1];
    var next_right = second.picks[second.picks.len - 1];
    for (0..steps) |i| {
        solo_left[i] = try s.one(kl, rl, &.{next_left});
        next_left = solo_left[i].picks[0];
        try s.keep(kl, rl, 1);
        solo_right[i] = try s.one(kr, rr, &.{next_right});
        next_right = solo_right[i].picks[0];
        try s.keep(kr, rr, 1);
    }
    for ([_]bool{ false, true }) |resumed| {
        try S.reset(kl, rl);
        try S.reset(kr, rr);
        const cut_a: usize = if (resumed) 5 else 0;
        const cut_b: usize = if (resumed) 3 else 0;
        if (resumed) {
            _ = try s.pair(&.{ .{ .state = &kl.state, .tokens = ids[0..cut_a] }, .{ .state = &kr.state, .tokens = other[0..cut_b] } }, &.{ .{ .state = &rl.state, .tokens = ids[0..cut_a] }, .{ .state = &rr.state, .tokens = other[0..cut_b] } });
            try s.keep(kl, rl, cut_a);
            try s.keep(kr, rr, cut_b);
            for ([_]*E.Slot{ kl, kr, rl, rr }) |slot| try s.restoreKept(slot);
        }
        const both = try s.pair(&.{ .{ .state = &kl.state, .tokens = ids[cut_a..] }, .{ .state = &kr.state, .tokens = other[cut_b..] } }, &.{ .{ .state = &rl.state, .tokens = ids[cut_a..] }, .{ .state = &rr.state, .tokens = other[cut_b..] } });
        const na = ids.len - cut_a;
        const nb = other.len - cut_b;
        try Gate.equal("K4 concurrent left == solo", try s.k.slice(first, cut_a, ids.len), try s.k.slice(both, 0, na));
        try Gate.equal("K4 concurrent right == solo", try s.k.slice(second, cut_b, other.len), try s.k.slice(both, na, na + nb));
        try s.keep(kl, rl, na);
        try s.keep(kr, rr, nb);
        next_left = first.picks[first.picks.len - 1];
        next_right = second.picks[second.picks.len - 1];
        for (0..steps) |i| {
            const out = try s.pair(&.{ .{ .state = &kl.state, .tokens = &.{next_left} }, .{ .state = &kr.state, .tokens = &.{next_right} } }, &.{ .{ .state = &rl.state, .tokens = &.{next_left} }, .{ .state = &rr.state, .tokens = &.{next_right} } });
            try Gate.equal("K4 concurrent generated left == solo", solo_left[i], try s.k.slice(out, 0, 1));
            try Gate.equal("K4 concurrent generated right == solo", solo_right[i], try s.k.slice(out, 1, 2));
            next_left = out.picks[0];
            next_right = out.picks[1];
            try s.keep(kl, rl, 1);
            try s.keep(kr, rr, 1);
        }
    }
    try b.drain();
    try drawer.close();
    drawer_closed = true;
    try ref.close();
    ref_closed = true;
    try k.close();
    k_closed = true;
    std.debug.print("PASS Qwen4 K4 paired Metal: K=4/66-byte rows, 88 scalar/batch rows, finite nonzero PLE/logits, IDs, persistent bytes, prefill/decode, fresh/resumed, solo/2 streams; load_ns={d}/{d} lookup_ns={d} prefill_ns={d}/{d} decode_ns={d}/{d}\n", .{ middle - begin, loaded - middle, looked - loaded, s.prefill_ns[0], s.prefill_ns[1], s.decode_ns[0], s.decode_ns[1] });
    std.debug.print("K4 receipt: output_pairs={d} state_pairs={d} nonzero_staged_ple={d} promptA={d}/{s}/{s} promptB={d}/{s}/{s} (rows/logit-sha256/token-sha256)\n", .{ s.output_pairs, s.state_pairs, nonzero, first.picks.len, S.hash(std.mem.sliceAsBytes(first.logits)), S.hash(std.mem.sliceAsBytes(first.picks)), second.picks.len, S.hash(std.mem.sliceAsBytes(second.logits)), S.hash(std.mem.sliceAsBytes(second.picks)) });
    std.debug.print("K4 generated solo IDs left=", .{});
    for (solo_left) |v| std.debug.print("{d},", .{v.picks[0]});
    std.debug.print(" right=", .{});
    for (solo_right) |v| std.debug.print("{d},", .{v.picks[0]});
    std.debug.print("\n", .{});
}
