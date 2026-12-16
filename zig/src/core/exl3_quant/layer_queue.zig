//! Deterministic parallel EXL3 layer quantization plan: contiguous node ranges, FIFO workers, one in-order commit.
const std = @import("std");
const params = @import("params.zig");

pub const max_workers = 4;
pub const max_nodes = 4;

pub const Error = error{
    BadWorkers,
    BadNodes,
    TooManyJobs,
    BudgetTooSmall,
    BadTransition,
    Overflow,
} || std.mem.Allocator.Error;

/// A quantized linear takes a worker and the next seed; a copied tensor keeps its place in the write order.
pub const Kind = enum { quant, copy };

/// A tensor of the converter's write order: `in` held while it runs, `out` from its start until it is written.
pub const Job = struct { kind: Kind = .quant, in: u64, out: u64, cost: u64 };

/// The host buffers `emitOneLinear` holds for a k x n linear: W fp32, the optional fp64 Hessian, the packed layer.
pub fn linear(k: u64, n: u64, halves: u16, hessian: bool) Error!Job {
    const kn = try mul(k, n);
    const h = if (hessian) try mul(try mul(k, k), 8) else 0;
    // the packed layer is the quantizer's: trellis and scales over k and n padded to 128 (pad128)
    const kp = try pad(k);
    const np = try pad(n);
    const out = try add(try mul(try mul(kp, np), halves) / 16, try mul(try add(kp, np), 2));
    return .{ .in = try add(try mul(kn, 4), h), .out = out, .cost = try mul(kn, halves) };
}

/// `d` rounded up to the quantizer's Hadamard block (params.pad128), checked.
fn pad(d: u64) Error!u64 {
    const block: u64 = params.hadamard_dim;
    return add(d, (block - d % block) % block);
}

/// A tensor the writer copies from the mapped checkpoint as it is.
pub fn copy() Job {
    return .{ .kind = .copy, .in = 0, .out = 0, .cost = 0 };
}

/// Jobs [start, end) of the write order.
pub const Range = struct { start: u32, end: u32 };

pub const Input = struct {
    jobs: []const Job,
    /// workers a node runs at once, 1 to max_workers
    workers: u32 = 1,
    /// nodes, 1 to max_nodes; each takes a contiguous range, so their outputs meet in the serial order
    nodes: u32 = 1,
    /// host bytes one node may hold at once
    ceiling: u64,
    /// bytes each worker holds whatever it runs (its quantizer's workspace)
    worker_bytes: u64 = 0,
    /// the converter's seed: quantized linear q takes seed ^ q, as the serial loop does
    seed: u64,
};

pub const Plan = struct {
    jobs: []const Job,
    workers: u32,
    nodes: u32,
    ceiling: u64,
    /// every worker's fixed bytes on one node
    fixed: u64,
    ranges: [max_nodes]Range,
    /// each job's seed (0 for a copy)
    seeds: []u64,
    /// the least ceiling that runs the plan: the fixed bytes and the largest job
    need: u64,

    pub fn deinit(p: *Plan, a: std.mem.Allocator) void {
        a.free(p.seeds);
        p.* = undefined;
    }

    pub fn nodeOf(p: *const Plan, j: u32) u32 {
        for (p.ranges[0..p.nodes], 0..) |r, i| if (j >= r.start and j < r.end) return @intCast(i);
        unreachable;
    }
};

/// Ranges cut where the running cost first reaches each node's share; refuses a ceiling no node can run within.
pub fn plan(a: std.mem.Allocator, in: Input) Error!Plan {
    if (in.workers == 0 or in.workers > max_workers) return error.BadWorkers;
    if (in.nodes == 0 or in.nodes > max_nodes) return error.BadNodes;
    if (in.jobs.len > std.math.maxInt(u32)) return error.TooManyJobs;
    const fixed = try mul(in.worker_bytes, in.workers);
    var need = fixed;
    var total: u128 = 0;
    for (in.jobs) |j| {
        need = @max(need, try add(fixed, try add(j.in, j.out)));
        total += j.cost;
    }
    if (need > in.ceiling) return error.BudgetTooSmall;
    var ranges: [max_nodes]Range = @splat(.{ .start = 0, .end = 0 });
    var at: u32 = 0;
    var sum: u128 = 0;
    for (0..in.nodes) |i| {
        ranges[i].start = at;
        if (i + 1 == in.nodes) {
            at = @intCast(in.jobs.len);
        } else {
            const goal = total * (i + 1);
            while (at < in.jobs.len and sum * in.nodes < goal) : (at += 1) sum += in.jobs[at].cost;
        }
        ranges[i].end = at;
    }
    const seeds = try a.alloc(u64, in.jobs.len);
    var q: u64 = 0;
    for (in.jobs, seeds) |j, *s| {
        s.* = if (j.kind == .quant) in.seed ^ q else 0;
        if (j.kind == .quant) q += 1;
    }
    return .{
        .jobs = in.jobs,
        .workers = in.workers,
        .nodes = in.nodes,
        .ceiling = in.ceiling,
        .fixed = fixed,
        .ranges = ranges,
        .seeds = seeds,
        .need = need,
    };
}

pub const State = enum(u3) { waiting, running, done, committed, failed, dropped };

/// The queue a plan runs by: a node starts its jobs in order while a worker is free and its bytes fit.
pub const Queue = struct {
    p: *const Plan,
    states: []State,
    next: [max_nodes]u32,
    running: [max_nodes]u32 = @splat(0),
    held: [max_nodes]u64,
    peak: [max_nodes]u64,
    /// the next job to write
    at: u32 = 0,
    /// the first job that failed: nothing starts after a failure and nothing from it on is written
    failed: ?u32 = null,

    pub fn init(a: std.mem.Allocator, p: *const Plan) Error!Queue {
        const states = try a.alloc(State, p.jobs.len);
        @memset(states, .waiting);
        var q: Queue = .{ .p = p, .states = states, .next = undefined, .held = @splat(0), .peak = @splat(0) };
        for (0..p.nodes) |i| {
            q.next[i] = p.ranges[i].start;
            q.held[i] = p.fixed;
            q.peak[i] = p.fixed;
        }
        return q;
    }

    pub fn deinit(q: *Queue, a: std.mem.Allocator) void {
        a.free(q.states);
        q.* = undefined;
    }

    /// The job `node` starts next, if any: its range's next, a free worker, and its bytes within the ceiling.
    pub fn take(q: *Queue, node: u32) ?u32 {
        const j = q.next[node];
        if (q.failed != null or j == q.p.ranges[node].end or q.running[node] == q.p.workers) return null;
        const job = q.p.jobs[j];
        // against the room left, so held + in + out never wraps: admission bounds each job, not the sum
        const extra = std.math.add(u64, job.in, job.out) catch return null;
        if (extra > q.p.ceiling -| q.held[node]) return null;
        const held = q.held[node] + extra;
        q.states[j] = .running;
        q.running[node] += 1;
        q.held[node] = held;
        q.peak[node] = @max(q.peak[node], held);
        q.next[node] += 1;
        return j;
    }

    /// Job j's output is ready; its input is freed and its output waits for its turn.
    pub fn finish(q: *Queue, j: u32) Error!void {
        if (j >= q.states.len or q.states[j] != .running) return error.BadTransition;
        const node = q.p.nodeOf(j);
        q.states[j] = .done;
        q.running[node] -= 1;
        q.held[node] -= q.p.jobs[j].in;
    }

    /// Job j failed: its bytes are freed and no job starts again.
    pub fn fail(q: *Queue, j: u32) Error!void {
        if (j >= q.states.len or q.states[j] != .running) return error.BadTransition;
        const node = q.p.nodeOf(j);
        q.states[j] = .failed;
        q.running[node] -= 1;
        q.held[node] -= q.p.jobs[j].in + q.p.jobs[j].out;
        q.failed = @min(q.failed orelse j, j);
    }

    /// The job to write now, if its output is ready: always the next of the serial order, never past a failed job.
    pub fn commit(q: *Queue) ?u32 {
        const j = q.at;
        if (j == q.states.len or q.states[j] != .done) return null;
        q.states[j] = .committed;
        q.held[q.p.nodeOf(j)] -= q.p.jobs[j].out;
        q.at += 1;
        return j;
    }

    /// After a failure, once nothing runs: frees every ready output that will never be written.
    pub fn drop(q: *Queue) void {
        if (q.failed == null or !q.idle()) return;
        for (q.states, 0..) |*s, j| if (s.* == .done) {
            s.* = .dropped;
            q.held[q.p.nodeOf(@intCast(j))] -= q.p.jobs[j].out;
        };
    }

    pub fn idle(q: *const Queue) bool {
        for (q.running[0..q.p.nodes]) |r| if (r != 0) return false;
        return true;
    }

    /// Every job written.
    pub fn complete(q: *const Queue) bool {
        return q.at == q.states.len;
    }
};

fn add(x: u64, y: u64) Error!u64 {
    return std.math.add(u64, x, y) catch error.Overflow;
}

fn mul(x: u64, y: u64) Error!u64 {
    return std.math.mul(u64, x, y) catch error.Overflow;
}
