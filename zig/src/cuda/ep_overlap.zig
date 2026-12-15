//! Opt-in shared-expert overlap beside expert-parallel dispatch: switch, row gate, buffer rules, plans and fixed merge.
const std = @import("std");

/// The switch's reading (the startup gate lives with its registry row in platform/environment_ep_overlap_rules.zig).
pub const Mode = enum { off, on };

/// Rows above this keep the serial order: a wide prompt's routed work leaves no idle stream time to fill.
pub const max_rows = 32;

pub fn overlaps(m: Mode, rows: usize) bool {
    return m == .on and rows > 0 and rows <= max_rows;
}

/// What a mode holds beside the default path: off holds no stream, event or byte.
pub const Cost = struct { streams: usize, events: usize, bytes: usize };

pub fn cost(m: Mode, hidden: usize, elem: usize) error{Overflow}!Cost {
    if (m == .off) return .{ .streams = 0, .events = 0, .bytes = 0 };
    return .{ .streams = 1, .events = 2, .bytes = try std.math.mul(usize, try std.math.mul(usize, max_rows, hidden), elem) };
}

pub const Span = struct { ptr: u64, len: usize };
/// One step's device spans: the residual stream (merged in place), the routed sum and the dedicated shared output.
pub const Spans = struct { x: Span, routed: Span, shared: Span };

pub const SpanError = error{ Overflow, RowsOverCap, SpanTooShort, SharedBufferOverflow, SharedBufferAlias, ResidualRoutedAlias };

/// An overlapped step's spans: `rows` within the cap, each span wide enough, all three pairwise apart.
pub fn admit(s: Spans, rows: usize, hidden: usize, elem: usize) SpanError!void {
    if (rows == 0 or rows > max_rows) return error.RowsOverCap;
    const need = try std.math.mul(usize, try std.math.mul(usize, rows, hidden), elem);
    if (s.x.len < need or s.routed.len < need) return error.SpanTooShort;
    if (s.shared.len < need) return error.SharedBufferOverflow;
    if (try overlap(s.shared, s.x) or try overlap(s.shared, s.routed)) return error.SharedBufferAlias;
    if (try overlap(s.x, s.routed)) return error.ResidualRoutedAlias; // routed writes while the side chain reads x
}

fn overlap(a: Span, b: Span) error{Overflow}!bool {
    const a_end = try std.math.add(u64, a.ptr, a.len);
    const b_end = try std.math.add(u64, b.ptr, b.len);
    return a.len != 0 and b.len != 0 and a.ptr < b_end and b.ptr < a_end;
}

pub const Lane = enum { main, side };
pub const Signal = enum { fork, join };
/// route: the router's picks; shared: RMSNorm, gate/up, SwiGLU, down; routed: dispatch, experts, combine; merge.
pub const Work = enum { route, shared, routed, merge };
pub const Op = union(enum) {
    launch: struct { lane: Lane, work: Work },
    record: struct { lane: Lane, signal: Signal },
    wait: struct { lane: Lane, signal: Signal },
};

fn run(lane: Lane, work: Work) Op {
    return .{ .launch = .{ .lane = lane, .work = work } };
}
fn record(lane: Lane, signal: Signal) Op {
    return .{ .record = .{ .lane = lane, .signal = signal } };
}
fn wait(lane: Lane, signal: Signal) Op {
    return .{ .wait = .{ .lane = lane, .signal = signal } };
}

/// The default path's order on one stream.
pub const serial = [_]Op{ run(.main, .route), run(.main, .shared), run(.main, .routed), run(.main, .merge) };
/// The fork follows the router's output; the join precedes the merge, which still reads residual, shared, routed.
pub const overlapped = [_]Op{
    run(.main, .route),
    record(.main, .fork),
    wait(.side, .fork),
    run(.side, .shared),
    record(.side, .join),
    run(.main, .routed),
    wait(.main, .join),
    run(.main, .merge),
};

pub fn plan(m: Mode, rows: usize) []const Op {
    return if (overlaps(m, rows)) &overlapped else &serial;
}

pub const Buffer = enum { x, picks, shared, routed };

pub fn reads(w: Work) []const Buffer {
    return switch (w) {
        .route, .shared => &.{.x},
        .routed => &.{ .x, .picks },
        .merge => &.{ .x, .shared, .routed },
    };
}

pub fn writes(w: Work) Buffer {
    return switch (w) {
        .route => .picks,
        .shared => .shared,
        .routed => .routed,
        .merge => .x,
    };
}

pub const Hazard = error{ ReadAfterWrite, WriteAfterRead, WriteAfterWrite, WaitBeforeRecord, IncompletePlan };

const Clock = [2]u32;
const Access = struct { lane: usize, tick: u32 };

/// Proves `ops`, issued `steps` times in host order, orders every buffer access across both lanes (vector clocks).
pub fn check(ops: []const Op, steps: usize) Hazard!void {
    try complete(ops);
    var lanes: [2]Clock = .{ .{ 0, 0 }, .{ 0, 0 } };
    var signals: [2]?Clock = .{ null, null };
    var written: [4]?Access = @splat(null);
    var read: [4][2]?u32 = @splat(@splat(null)); // each lane's latest read of a buffer since its last write
    for (0..steps) |_| for (ops) |op| switch (op) {
        .record => |r| signals[@backingInt(r.signal)] = lanes[@backingInt(r.lane)],
        .wait => |w| {
            const s = signals[@backingInt(w.signal)] orelse return error.WaitBeforeRecord;
            const l = &lanes[@backingInt(w.lane)];
            for (l, s) |*mine, theirs| mine.* = @max(mine.*, theirs);
        },
        .launch => |l| {
            const me = @backingInt(l.lane);
            lanes[me][me] += 1;
            const now = lanes[me];
            for (reads(l.work)) |b| if (written[@backingInt(b)]) |w| if (now[w.lane] < w.tick) return error.ReadAfterWrite;
            const out = @backingInt(writes(l.work));
            if (written[out]) |w| if (now[w.lane] < w.tick) return error.WriteAfterWrite;
            for (read[out], 0..) |tick, lane| if (tick) |at| if (now[lane] < at) return error.WriteAfterRead;
            for (reads(l.work)) |b| read[@backingInt(b)][me] = now[me];
            written[out] = .{ .lane = me, .tick = now[me] };
            read[out] = .{ null, null };
        },
    };
}

/// Each work once a step, the merge last.
fn complete(ops: []const Op) Hazard!void {
    var seen: [4]usize = @splat(0);
    var last: ?Work = null;
    for (ops) |op| if (op == .launch) {
        seen[@backingInt(op.launch.work)] += 1;
        last = op.launch.work;
    };
    if (!std.mem.allEqual(usize, &seen, 1) or last != .merge) return error.IncompletePlan;
}

comptime {
    @setEvalBranchQuota(20000);
    check(&serial, 3) catch @compileError("the serial plan must order every access");
    check(&overlapped, 3) catch @compileError("the overlapped plan must order every access");
}

pub const Operand = enum { residual, shared, routed };
/// The one merge order every path keeps: (residual + shared) + routed, left to right, rounded once to the stored type.
pub const merge_order = [3]Operand{ .residual, .shared, .routed };

pub fn checkMergeOrder(order: [3]Operand) error{MergeOrder}!void {
    if (!std.mem.eql(Operand, &order, &merge_order)) return error.MergeOrder;
}

/// The merge contract at `order` (only `merge_order` ships): FP32 sums from f32 or bf16 (u16 bits) storage.
pub fn mergeIn(comptime T: type, order: [3]Operand, out: []T, residual: []const T, shared: []const T, routed: []const T) void {
    for (out, 0..) |*o, i| {
        var sum: f32 = 0;
        for (order, 0..) |which, k| {
            const v = load(T, switch (which) {
                .residual => residual[i],
                .shared => shared[i],
                .routed => routed[i],
            });
            sum = if (k == 0) v else sum + v;
        }
        o.* = store(T, sum);
    }
}

pub fn merge(comptime T: type, out: []T, residual: []const T, shared: []const T, routed: []const T) void {
    mergeIn(T, merge_order, out, residual, shared, routed);
}

pub fn load(comptime T: type, v: T) f32 {
    return if (T == f32) v else @bitCast(@as(u32, v) << 16);
}

/// f32 as is; bf16 by round-to-nearest-even, NaN kept quiet.
pub fn store(comptime T: type, v: f32) T {
    if (T == f32) return v;
    const bits: u32 = @bitCast(v);
    if (std.math.isNan(v)) return @intCast((bits >> 16) | 0x40);
    return @intCast((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
}

/// Issues a plan on `dev` and fails closed: after any error no later op is issued and every later step is refused.
pub fn Runner(comptime Dev: type) type {
    return struct {
        dev: Dev,
        m: Mode,
        failed: bool = false,
        const Self = @This();

        pub fn step(self: *Self, rows: usize) !void {
            return self.issue(plan(self.m, rows), rows);
        }

        pub fn issue(self: *Self, ops: []const Op, rows: usize) !void {
            if (self.failed) return error.OverlapFailed;
            errdefer self.failed = true;
            for (ops) |op| switch (op) {
                .launch => |l| try self.dev.launch(l.lane, l.work, rows),
                .record => |r| try self.dev.record(r.lane, r.signal),
                .wait => |w| try self.dev.wait(w.lane, w.signal),
            };
        }
    };
}
