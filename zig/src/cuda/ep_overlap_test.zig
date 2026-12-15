//! EP shared overlap on a two-lane host simulator: real arithmetic, adversarial interleavings and planted faults.
const std = @import("std");
const ep = @import("ep_overlap.zig");
const t = std.testing;

const H = 16; // hidden width
const I = 8; // the shared expert's intermediate width
const E = 4; // routed experts
const batches = [_]usize{ 1, 2, 4, 8, 32 };

const Weights = struct {
    router: [E][H]f32,
    norm: [H]f32,
    gate: [I][H]f32,
    up: [I][H]f32,
    down: [H][I]f32,
    experts: [E][H][H]f32,
    fn init(seed: u64) Weights {
        var prng = std.Random.DefaultPrng.init(seed);
        const r = prng.random();
        var w: Weights = undefined;
        inline for (.{ &w.router, &w.norm, &w.gate, &w.up, &w.down, &w.experts }) |p| {
            for (std.mem.bytesAsSlice(f32, std.mem.asBytes(p))) |*v| v.* = (r.float(f32) - 0.5) * 0.75;
        }
        return w;
    }
};

pub const Policy = enum { side_first, main_first, alternate };
const Item = union(enum) { launch: struct { work: ep.Work, step: usize }, wait: ?Target };
const Target = struct { lane: usize, at: usize };

/// Two in-order lanes; a wait holds its lane until the record it saw at issue has run, as a CUDA stream wait does.
pub fn Sim(comptime T: type) type {
    return struct {
        w: Weights,
        rows: usize,
        order: [3]ep.Operand = ep.merge_order,
        alias: bool = false, // planted: the shared output written over the routed sum
        residual_alias: bool = false, // planted: the routed sum written over the residual the side chain reads
        fail_at: ?usize = null, // planted: the driver call at this issue index fails
        issued: usize = 0,
        lanes: [2]std.ArrayList(Item) = .{ .empty, .empty },
        ran: [2]usize = .{ 0, 0 },
        signals: [2]?Target = .{ null, null },
        x: [ep.max_rows * H]T = undefined,
        picks: [ep.max_rows]struct { e: usize, w: f32 } = undefined,
        shared: [ep.max_rows * H]T = undefined,
        routed: [ep.max_rows * H]T = undefined,
        merges: std.ArrayList(u8) = .empty, // each merge's residual bytes, in execution order
        log: std.ArrayList(struct { work: ep.Work, step: usize }) = .empty,
        step_no: usize = 0,
        const Self = @This();

        pub fn init(rows: usize, seed: u64) Self {
            var s: Self = .{ .w = Weights.init(seed), .rows = rows };
            var prng = std.Random.DefaultPrng.init(seed ^ 0x5eed);
            for (&s.x) |*v| v.* = ep.store(T, (prng.random().float(f32) - 0.5) * 4);
            @memset(&s.shared, ep.store(T, std.math.nan(f32))); // a merge that reads it unwritten turns NaN
            @memset(&s.routed, ep.store(T, std.math.nan(f32)));
            return s;
        }
        pub fn deinit(s: *Self) void {
            for (&s.lanes) |*l| l.deinit(t.allocator);
            s.merges.deinit(t.allocator);
            s.log.deinit(t.allocator);
        }
        fn issue(s: *Self) !void {
            defer s.issued += 1;
            if (s.fail_at == s.issued) return error.CudaFailed;
        }
        pub fn launch(s: *Self, lane: ep.Lane, work: ep.Work, _: usize) !void {
            try s.issue();
            if (work == .route) s.step_no += 1;
            try s.lanes[@backingInt(lane)].append(t.allocator, .{ .launch = .{ .work = work, .step = s.step_no } });
        }
        pub fn record(s: *Self, lane: ep.Lane, signal: ep.Signal) !void {
            try s.issue();
            const l = @backingInt(lane);
            s.signals[@backingInt(signal)] = .{ .lane = l, .at = s.lanes[l].items.len };
        }
        pub fn wait(s: *Self, lane: ep.Lane, signal: ep.Signal) !void {
            try s.issue();
            try s.lanes[@backingInt(lane)].append(t.allocator, .{ .wait = s.signals[@backingInt(signal)] });
        }

        fn ready(s: *Self, lane: usize) bool {
            if (s.ran[lane] == s.lanes[lane].items.len) return false;
            return switch (s.lanes[lane].items[s.ran[lane]]) {
                .launch => true,
                .wait => |target| if (target) |g| s.ran[g.lane] >= g.at else true,
            };
        }
        /// Runs every issued item under `policy`; the side lane first, last, or in turn when both may run.
        pub fn drain(s: *Self, policy: Policy) !void {
            var turn: usize = 0;
            while (s.ran[0] < s.lanes[0].items.len or s.ran[1] < s.lanes[1].items.len) {
                const prefer: usize = switch (policy) {
                    .side_first => 1,
                    .main_first => 0,
                    .alternate => turn % 2,
                };
                turn += 1;
                const lane = if (s.ready(prefer)) prefer else if (s.ready(1 - prefer)) 1 - prefer else return error.Deadlock;
                const item = s.lanes[lane].items[s.ran[lane]];
                s.ran[lane] += 1;
                if (item == .launch) try s.exec(item.launch.work, item.launch.step);
            }
        }

        fn exec(s: *Self, work: ep.Work, step: usize) !void {
            try s.log.append(t.allocator, .{ .work = work, .step = step });
            const n = s.rows * H;
            const routed: []T = if (s.alias) s.shared[0..n] else if (s.residual_alias) s.x[0..n] else s.routed[0..n];
            switch (work) {
                .route => for (0..s.rows) |r| {
                    var best: usize = 0;
                    var top: f32 = -std.math.inf(f32);
                    for (0..E) |e| {
                        const v = dot(T, &s.w.router[e], s.x[r * H ..][0..H]);
                        if (v > top) {
                            top = v;
                            best = e;
                        }
                    }
                    s.picks[r] = .{ .e = best, .w = 1 / (1 + @exp(-top)) };
                },
                .shared => for (0..s.rows) |r| {
                    const row = s.x[r * H ..][0..H];
                    var ss: f32 = 0;
                    for (row) |v| ss += ep.load(T, v) * ep.load(T, v);
                    const inv = 1 / @sqrt(ss / H + 1e-6);
                    var normed: [H]T = undefined;
                    for (&normed, row, s.w.norm) |*o, v, g| o.* = ep.store(T, ep.load(T, v) * inv * g);
                    var h: [I]T = undefined;
                    for (&h, s.w.gate, s.w.up) |*o, g, u| {
                        const a = dot(T, &g, &normed);
                        o.* = ep.store(T, a / (1 + @exp(-a)) * dot(T, &u, &normed));
                    }
                    for (0..H) |d| s.shared[r * H + d] = ep.store(T, dot(T, &s.w.down[d], &h));
                },
                .routed => for (0..s.rows) |r| {
                    const p = s.picks[r];
                    for (0..H) |d| routed[r * H + d] = ep.store(T, p.w * dot(T, &s.w.experts[p.e][d], s.x[r * H ..][0..H]));
                },
                .merge => {
                    ep.mergeIn(T, s.order, s.x[0..n], s.x[0..n], s.shared[0..n], routed);
                    try s.merges.appendSlice(t.allocator, std.mem.sliceAsBytes(s.x[0..n]));
                },
            }
        }
    };
}

fn dot(comptime T: type, w: []const f32, v: []const T) f32 {
    var sum: f32 = 0;
    for (w, v) |a, b| sum += a * ep.load(T, b);
    return sum;
}

const steps = 3;

/// Every merge's bytes after `steps` issued steps of `ops`, drained under `policy`.
fn outcome(comptime T: type, rows: usize, ops: []const ep.Op, policy: Policy, plant: anytype) ![]u8 {
    var s = Sim(T).init(rows, 0x7f00 + rows);
    defer s.deinit();
    if (@hasField(@TypeOf(plant), "order")) s.order = plant.order;
    if (@hasField(@TypeOf(plant), "alias")) s.alias = plant.alias;
    if (@hasField(@TypeOf(plant), "residual_alias")) s.residual_alias = plant.residual_alias;
    var r = ep.Runner(*Sim(T)){ .dev = &s, .m = .on };
    for (0..steps) |_| try r.issue(ops, rows);
    try s.drain(policy);
    return t.allocator.dupe(u8, s.merges.items);
}

/// The planted change's merges differ from the default order's under at least one interleaving at every batch.
fn caught(comptime T: type, ops: []const ep.Op, plant: anytype) !void {
    for (batches) |rows| {
        const want = try outcome(T, rows, &ep.serial, .main_first, .{});
        defer t.allocator.free(want);
        var differs = false;
        for (std.enums.values(Policy)) |policy| {
            const got = try outcome(T, rows, ops, policy, plant);
            defer t.allocator.free(got);
            differs = differs or !std.mem.eql(u8, want, got);
        }
        try t.expect(differs);
    }
}

test "EP shared overlap: merges equal the serial path's bytes at batches 1, 2, 4, 8 and 32 under every interleaving" {
    inline for (.{ f32, u16 }) |T| for (batches) |rows| {
        const want = try outcome(T, rows, &ep.serial, .main_first, .{});
        defer t.allocator.free(want);
        try t.expectEqual(steps * rows * H * @sizeOf(T), want.len);
        for (std.enums.values(Policy)) |policy| {
            const got = try outcome(T, rows, &ep.overlapped, policy, .{});
            defer t.allocator.free(got);
            try t.expectEqualSlices(u8, want, got);
        }
    };
}

test "EP shared overlap: the fork follows the router and the previous merge, the join precedes the merge" {
    try ep.check(&ep.overlapped, 8);
    try ep.check(&ep.serial, 8);
    for (std.enums.values(Policy)) |policy| for (batches) |rows| {
        var s = Sim(f32).init(rows, 1);
        defer s.deinit();
        var r = ep.Runner(*Sim(f32)){ .dev = &s, .m = .on };
        for (0..steps) |_| try r.step(rows);
        try s.drain(policy);
        var at: [steps + 1][4]usize = undefined;
        for (s.log.items, 0..) |e, i| at[e.step][@backingInt(e.work)] = i;
        for (1..steps + 1) |n| {
            const a = at[n];
            try t.expect(a[@backingInt(ep.Work.shared)] > a[@backingInt(ep.Work.route)]);
            try t.expect(a[@backingInt(ep.Work.merge)] > a[@backingInt(ep.Work.shared)]);
            try t.expect(a[@backingInt(ep.Work.merge)] > a[@backingInt(ep.Work.routed)]);
            if (n > 1) try t.expect(a[@backingInt(ep.Work.shared)] > at[n - 1][@backingInt(ep.Work.merge)]);
        }
    };
}

fn without(comptime drop: usize) [ep.overlapped.len - 1]ep.Op {
    var out: [ep.overlapped.len - 1]ep.Op = undefined;
    var n: usize = 0;
    for (ep.overlapped, 0..) |op, i| if (i != drop) {
        out[n] = op;
        n += 1;
    };
    return out;
}

fn find(comptime want: ep.Op) usize {
    for (ep.overlapped, 0..) |op, i| if (std.meta.eql(op, want)) return i;
    unreachable;
}

test "EP shared overlap planted: a missing join wait merges before the shared output lands" {
    const ops = comptime without(find(.{ .wait = .{ .lane = .main, .signal = .join } }));
    try t.expectError(error.ReadAfterWrite, ep.check(&ops, steps));
    try caught(f32, &ops, .{});
}

test "EP shared overlap planted: a missing join record leaves the merge's wait unordered" {
    const ops = comptime without(find(.{ .record = .{ .lane = .side, .signal = .join } }));
    try t.expectError(error.WaitBeforeRecord, ep.check(&ops, steps));
    try caught(f32, &ops, .{});
}

test "EP shared overlap planted: a missing fork wait reads the residual before the previous merge" {
    const ops = comptime without(find(.{ .wait = .{ .lane = .side, .signal = .fork } }));
    try t.expectError(error.ReadAfterWrite, ep.check(&ops, steps));
    try caught(f32, &ops, .{});
}

test "EP shared overlap planted: a missing fork record lets the shared chain run unforked" {
    const ops = comptime without(find(.{ .record = .{ .lane = .main, .signal = .fork } }));
    try t.expectError(error.WaitBeforeRecord, ep.check(&ops, steps));
    try caught(f32, &ops, .{});
}

test "EP shared overlap planted: a join recorded before the shared chain is a premature combine" {
    const ops = comptime blk: {
        var o = ep.overlapped;
        std.mem.swap(ep.Op, &o[find(.{ .launch = .{ .lane = .side, .work = .shared } })], &o[find(.{ .record = .{ .lane = .side, .signal = .join } })]);
        break :blk o;
    };
    try t.expectError(error.ReadAfterWrite, ep.check(&ops, steps));
    try caught(f32, &ops, .{});
}

test "EP shared overlap planted: a merge in another order changes bytes and is refused" {
    const wrong = [_][3]ep.Operand{ .{ .residual, .routed, .shared }, .{ .shared, .routed, .residual }, .{ .routed, .shared, .residual } };
    for (wrong) |order| {
        try t.expectError(error.MergeOrder, ep.checkMergeOrder(order));
        // bf16 storage rounds the FP32 sum once, so its bytes rarely move: the order check refuses it instead
        try caught(f32, &ep.overlapped, .{ .order = order });
    }
    try ep.checkMergeOrder(ep.merge_order);
    var out: [1]f32 = undefined;
    const one = [_]f32{1};
    const tiny = [_]f32{0x1p-24};
    ep.merge(f32, &out, &one, &tiny, &tiny);
    try t.expectEqual(@as(f32, 1), out[0]); // (1 + 2^-24) rounds to 1 before the routed term
    ep.mergeIn(f32, .{ .residual, .routed, .shared }, &out, &one, &tiny, &tiny);
    try t.expectEqual(@as(f32, 1), out[0]);
    ep.mergeIn(f32, .{ .shared, .routed, .residual }, &out, &one, &tiny, &tiny);
    try t.expectEqual(@as(f32, 1 + 0x1p-23), out[0]);
    try t.expectEqualSlices(ep.Operand, &.{ .residual, .shared, .routed }, &ep.merge_order);
    const half = [_]f32{0x1p-23};
    ep.merge(f32, &out, &one, &tiny, &half); // (1 + 2^-24) + 2^-23: the shipped order
    try t.expectEqual(@as(f32, 1 + 0x1p-23), out[0]);
    ep.mergeIn(f32, .{ .residual, .routed, .shared }, &out, &one, &tiny, &half); // a tie that rounds up instead
    try t.expectEqual(@as(f32, 1 + 0x1p-22), out[0]);
    var bf: [1]u16 = undefined;
    ep.merge(u16, &bf, &.{ep.store(u16, 256)}, &.{ep.store(u16, 1)}, &.{ep.store(u16, 0.5)});
    try t.expectEqual(ep.store(u16, 258), bf[0]); // 257.5 in FP32, then one bf16 rounding (2 apart here)
}

test "EP shared overlap planted: a shared output aliasing the routed sum is refused and corrupts the merge" {
    try caught(f32, &ep.overlapped, .{ .alias = true });
    const n = 4 * H * 2;
    const x: ep.Span = .{ .ptr = 0x10000, .len = n };
    const routed: ep.Span = .{ .ptr = 0x20000, .len = n };
    try ep.admit(.{ .x = x, .routed = routed, .shared = .{ .ptr = 0x30000, .len = n } }, 4, H, 2);
    try t.expectError(error.SharedBufferAlias, ep.admit(.{ .x = x, .routed = routed, .shared = .{ .ptr = 0x20000 + n - 2, .len = n } }, 4, H, 2));
    try t.expectError(error.SharedBufferAlias, ep.admit(.{ .x = x, .routed = routed, .shared = .{ .ptr = 0x10000 - n + 2, .len = n } }, 4, H, 2));
    const adjacent: ep.Span = .{ .ptr = 0x10000 + n, .len = n }; // touching the residual, not overlapping it
    try ep.admit(.{ .x = x, .routed = routed, .shared = adjacent }, 4, H, 2);
}

test "EP shared overlap planted: a routed sum aliasing the residual is refused and corrupts the merge" {
    try caught(f32, &ep.overlapped, .{ .residual_alias = true });
    const n = 4 * H * 2;
    const x: ep.Span = .{ .ptr = 0x10000, .len = n };
    const shared: ep.Span = .{ .ptr = 0x30000, .len = n };
    for ([_]u64{ 0x10000, 0x10000 + n - 2, 0x10000 - n + 2, 0x10000 + 2 }) |at| {
        const routed: ep.Span = .{ .ptr = at, .len = n };
        try t.expectError(error.ResidualRoutedAlias, ep.admit(.{ .x = x, .routed = routed, .shared = shared }, 4, H, 2));
    }
    for ([_]u64{ 0x10000 + n, 0x10000 - n }) |at| { // touching the residual on either side, not overlapping it
        try ep.admit(.{ .x = x, .routed = .{ .ptr = at, .len = n }, .shared = shared }, 4, H, 2);
    }
    const spans = [_]ep.Span{ x, .{ .ptr = 0x20000, .len = n }, shared };
    for (0..3) |a| for (0..3) |b| if (a != b) { // every concurrently read or written pair, each way round
        var s = spans;
        s[b] = .{ .ptr = s[a].ptr + 2, .len = n };
        const want: anyerror = if (a != 2 and b != 2) error.ResidualRoutedAlias else error.SharedBufferAlias;
        try t.expectError(want, ep.admit(.{ .x = s[0], .routed = s[1], .shared = s[2] }, 4, H, 2));
    };
}

test "EP shared overlap planted: overflowing sizes and a short shared output are refused" {
    const max = std.math.maxInt(usize);
    try t.expectError(error.Overflow, ep.cost(.on, max / 16, 2));
    try t.expectEqual(ep.Cost{ .streams = 0, .events = 0, .bytes = 0 }, try ep.cost(.off, max, max));
    const big: ep.Span = .{ .ptr = 0x1000, .len = 1 << 20 };
    try t.expectError(error.Overflow, ep.admit(.{ .x = big, .routed = big, .shared = big }, 2, max / 2, 2));
    try t.expectError(error.Overflow, ep.admit(.{ .x = big, .routed = .{ .ptr = std.math.maxInt(u64) - 8, .len = 1 << 20 }, .shared = .{ .ptr = 0x900000, .len = 1 << 20 } }, 2, 64, 2));
    const top: ep.Span = .{ .ptr = std.math.maxInt(u64) - 8, .len = 1 << 20 };
    try t.expectError(error.Overflow, ep.admit(.{ .x = big, .routed = .{ .ptr = 0x200000, .len = 1 << 20 }, .shared = top }, 2, 64, 2));
    const short: ep.Span = .{ .ptr = 0x900000, .len = 8 * 64 * 2 - 1 };
    try t.expectError(error.SharedBufferOverflow, ep.admit(.{ .x = big, .routed = .{ .ptr = 0x200000, .len = 1 << 20 }, .shared = short }, 8, 64, 2));
    try t.expectError(error.SpanTooShort, ep.admit(.{ .x = short, .routed = big, .shared = .{ .ptr = 0x700000, .len = 1 << 20 } }, 8, 64, 2));
    try t.expectError(error.RowsOverCap, ep.admit(.{ .x = big, .routed = big, .shared = big }, ep.max_rows + 1, 1, 1));
    try t.expectEqual(ep.Cost{ .streams = 1, .events = 2, .bytes = ep.max_rows * 4096 * 2 }, try ep.cost(.on, 4096, 2));
}

test "EP shared overlap: above the row cap and when off, a step is the serial plan on the main lane alone" {
    for ([_]usize{ ep.max_rows + 1, 64, 4096 }) |rows| try t.expect(!ep.overlaps(.on, rows));
    for (batches) |rows| try t.expect(ep.overlaps(.on, rows) and !ep.overlaps(.off, rows));
    try t.expect(!ep.overlaps(.on, 0));
    for ([_]ep.Mode{ .on, .off }) |m| for ([_]usize{ ep.max_rows + 1, 1 }) |rows| {
        if (m == .on and rows == 1) continue;
        var s = Sim(f32).init(1, 2);
        defer s.deinit();
        var r = ep.Runner(*Sim(f32)){ .dev = &s, .m = m };
        try r.step(rows);
        try t.expectEqual(@as(usize, 0), s.lanes[1].items.len);
        try t.expect(s.signals[0] == null and s.signals[1] == null);
        try t.expectEqual(@as(usize, ep.serial.len), s.lanes[0].items.len);
    };
}

test "EP shared overlap: a failed record, wait or launch issues nothing after it and refuses every later step" {
    for (0..ep.overlapped.len) |at| {
        var s = Sim(f32).init(4, 3);
        defer s.deinit();
        s.fail_at = ep.overlapped.len + at; // the second step fails
        var r = ep.Runner(*Sim(f32)){ .dev = &s, .m = .on };
        try r.step(4);
        try t.expectError(error.CudaFailed, r.step(4));
        try t.expect(r.failed);
        try t.expectEqual(ep.overlapped.len + at + 1, s.issued);
        var merges: usize = 0;
        for (s.lanes[0].items) |item| merges += @intFromBool(item == .launch and item.launch.work == .merge);
        try t.expectEqual(@as(usize, 1), merges); // the failed step queued no merge
        try t.expectError(error.OverlapFailed, r.step(4));
        try t.expectEqual(ep.overlapped.len + at + 1, s.issued);
        try s.drain(.alternate);
    }
}

test {
    _ = @import("ep_overlap_cuda_test.zig");
}
