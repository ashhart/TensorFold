//! A deterministic breadth-first model checker: every reachable state of a small model, shortest counterexamples.
const std = @import("std");

// A model is a type with `State` (hashable by `std.AutoHashMapUnmanaged`), `Action` and two functions.

// `next(state, out: *Successors(State, Action)) !void` emits each enabled action with the state it leads to.

// `invariant(state) ?[]const u8` names the broken invariant, or returns null when the state is sound.

// An optional `isTerminalAllowed(state) bool` marks a state with no successors as a proper end, not a deadlock.

pub const Config = struct {
    max_states: usize = 65_536,
    max_depth: usize = 64,
};

pub const Stats = struct {
    states_visited: usize = 0,
    transitions_checked: usize = 0,
    max_depth_reached: usize = 0,
    /// States left unexpanded at `max_depth`: zero means the search covered every reachable state.
    depth_cut: usize = 0,
};

pub fn Step(comptime State: type, comptime Action: type) type {
    return struct { action: Action, state: State };
}

pub fn Counterexample(comptime Action: type) type {
    return struct {
        /// Every action from the initial state to the failing one; no shorter path reaches a failure.
        actions: []const Action,
    };
}

pub fn Failure(comptime Action: type) type {
    return struct { reason: []const u8, trace: Counterexample(Action), stats: Stats };
}

pub fn Outcome(comptime Action: type) type {
    return union(enum) {
        ok: Stats,
        invariant_failed: Failure(Action),
        deadlock: Failure(Action),
        state_limit_exceeded: Stats,

        pub fn deinit(self: @This(), gpa: std.mem.Allocator) void {
            switch (self) {
                .invariant_failed, .deadlock => |f| gpa.free(f.trace.actions),
                .ok, .state_limit_exceeded => {},
            }
        }
    };
}

/// One state's successors; the order of `emit` calls fixes the search order and so which shortest trace is kept.
pub fn Successors(comptime State: type, comptime Action: type) type {
    return struct {
        gpa: std.mem.Allocator,
        steps: std.ArrayList(Step(State, Action)) = .empty,

        pub fn emit(self: *@This(), action: Action, state: State) !void {
            try self.steps.append(self.gpa, .{ .action = action, .state = state });
        }
    };
}

/// Visits every state reachable from `initial` in breadth-first order and stops at the first failure found.
pub fn explore(comptime Model: type, gpa: std.mem.Allocator, initial: Model.State, cfg: Config) !Outcome(Model.Action) {
    const State = Model.State;
    const Action = Model.Action;
    const Node = struct { state: State, parent: usize, action: Action, depth: usize };
    var nodes: std.ArrayList(Node) = .empty;
    defer nodes.deinit(gpa);
    var seen: std.AutoHashMapUnmanaged(State, void) = .empty;
    defer seen.deinit(gpa);
    var out: Successors(State, Action) = .{ .gpa = gpa };
    defer out.steps.deinit(gpa);
    var stats: Stats = .{ .states_visited = 1 };
    try nodes.append(gpa, .{ .state = initial, .parent = 0, .action = undefined, .depth = 0 });
    try seen.put(gpa, initial, {});
    var head: usize = 0;
    while (head < nodes.items.len) : (head += 1) {
        const node = nodes.items[head];
        // A state is judged as it leaves the queue, invariant first: failures of both kinds come out by depth.
        if (Model.invariant(node.state)) |reason| {
            const trace = try traceTo(Node, Action, gpa, nodes.items, head);
            return .{ .invariant_failed = .{ .reason = reason, .trace = trace, .stats = stats } };
        }
        if (node.depth >= cfg.max_depth) {
            stats.depth_cut += 1;
            continue;
        }
        out.steps.clearRetainingCapacity();
        try Model.next(node.state, &out);
        if (out.steps.items.len == 0 and !terminalAllowed(Model, node.state)) {
            const trace = try traceTo(Node, Action, gpa, nodes.items, head);
            return .{ .deadlock = .{ .reason = "deadlock", .trace = trace, .stats = stats } };
        }
        for (out.steps.items) |step| {
            stats.transitions_checked += 1;
            if (seen.contains(step.state)) continue;
            if (stats.states_visited >= cfg.max_states) return .{ .state_limit_exceeded = stats };
            try seen.put(gpa, step.state, {});
            try nodes.append(gpa, .{ .state = step.state, .parent = head, .action = step.action, .depth = node.depth + 1 });
            stats.states_visited += 1;
            stats.max_depth_reached = @max(stats.max_depth_reached, node.depth + 1);
        }
    }
    return .{ .ok = stats };
}

fn terminalAllowed(comptime Model: type, state: Model.State) bool {
    return if (@hasDecl(Model, "isTerminalAllowed")) Model.isTerminalAllowed(state) else false;
}

fn traceTo(comptime Node: type, comptime Action: type, gpa: std.mem.Allocator, nodes: []const Node, index: usize) !Counterexample(Action) {
    const actions = try gpa.alloc(Action, nodes[index].depth);
    var at = index;
    var k = actions.len;
    while (k > 0) : (at = nodes[at].parent) {
        k -= 1;
        actions[k] = nodes[at].action;
    }
    return .{ .actions = actions };
}

/// Re-runs `actions` from `initial`, taking at each state the first successor emitted under that action.
pub fn replay(comptime Model: type, gpa: std.mem.Allocator, initial: Model.State, actions: []const Model.Action) !Model.State {
    var out: Successors(Model.State, Model.Action) = .{ .gpa = gpa };
    defer out.steps.deinit(gpa);
    var state = initial;
    for (actions) |action| {
        out.steps.clearRetainingCapacity();
        try Model.next(state, &out);
        for (out.steps.items) |step| {
            if (std.meta.eql(step.action, action)) {
                state = step.state;
                break;
            }
        } else return error.ActionNotEnabled;
    }
    return state;
}

/// One numbered line per action: an enum prints its tag, a type with `format` prints through it.
pub fn formatTrace(w: *std.Io.Writer, trace: anytype) std.Io.Writer.Error!void {
    const Action = @typeInfo(@TypeOf(trace.actions)).pointer.child;
    for (trace.actions, 1..) |action, i| switch (@typeInfo(Action)) {
        .@"struct", .@"union", .@"enum" => if (@hasDecl(Action, "format"))
            try w.print("{d}: {f}\n", .{ i, action })
        else if (@typeInfo(Action) == .@"enum")
            try w.print("{d}: {s}\n", .{ i, @tagName(action) })
        else
            try w.print("{d}: {any}\n", .{ i, action }),
        else => try w.print("{d}: {any}\n", .{ i, action }),
    };
}

test {
    _ = @import("kv_lifecycle_model_test.zig");
    _ = @import("cpu_pool_model_test.zig");
    _ = @import("radix_evict_model_test.zig");
    _ = @import("kv_fork_model_test.zig");
}

// From 1, `inc` adds one and `dbl` doubles; 10 is the bad state and 1-2-4-5-10 is the shortest way there.
const Arith = struct {
    pub const State = u16;
    pub const Action = enum { inc, dbl };
    pub fn next(n: State, out: *Successors(State, Action)) !void {
        if (n >= 100) return;
        try out.emit(.inc, n + 1);
        try out.emit(.dbl, n * 2);
    }
    pub fn invariant(n: State) ?[]const u8 {
        return if (n == 10) "reached_ten" else null;
    }
    pub fn isTerminalAllowed(n: State) bool {
        return n >= 100;
    }
};

test "the counterexample is the shortest path, in emit order, and replays to the failing state" {
    const gpa = std.testing.allocator;
    const result = try explore(Arith, gpa, 1, .{});
    defer result.deinit(gpa);
    const failure = result.invariant_failed;
    try std.testing.expectEqualStrings("reached_ten", failure.reason);
    try std.testing.expectEqualSlices(Arith.Action, &.{ .inc, .dbl, .inc, .dbl }, failure.trace.actions);
    try std.testing.expectEqual(@as(u16, 10), try replay(Arith, gpa, 1, failure.trace.actions));
    var buf: [64]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    try formatTrace(&w, failure.trace);
    try std.testing.expectEqualStrings("1: inc\n2: dbl\n3: inc\n4: dbl\n", w.buffered());
}

test "a state with no successors is a deadlock unless the model allows it as an end" {
    const Line = struct {
        pub const State = u8;
        pub const Action = enum { step };
        pub fn next(n: State, out: *Successors(State, Action)) !void {
            if (n < 3) try out.emit(.step, n + 1);
        }
        pub fn invariant(_: State) ?[]const u8 {
            return null;
        }
    };
    const gpa = std.testing.allocator;
    const stuck = try explore(Line, gpa, 0, .{});
    defer stuck.deinit(gpa);
    try std.testing.expectEqualStrings("deadlock", stuck.deadlock.reason);
    try std.testing.expectEqualSlices(Line.Action, &.{ .step, .step, .step }, stuck.deadlock.trace.actions);
    const Ended = struct {
        pub const State = Line.State;
        pub const Action = Line.Action;
        pub const next = Line.next;
        pub const invariant = Line.invariant;
        pub fn isTerminalAllowed(n: State) bool {
            return n == 3;
        }
    };
    const ended = try explore(Ended, gpa, 0, .{});
    try std.testing.expectEqual(Stats{ .states_visited = 4, .transitions_checked = 3, .max_depth_reached = 3 }, ended.ok);
}

test "the search stops at max_states and leaves states past max_depth unexpanded" {
    const Count = struct {
        pub const State = u16;
        pub const Action = enum { inc };
        pub fn next(n: State, out: *Successors(State, Action)) !void {
            try out.emit(.inc, n +% 1);
        }
        pub fn invariant(_: State) ?[]const u8 {
            return null;
        }
    };
    const gpa = std.testing.allocator;
    const full = try explore(Count, gpa, 0, .{ .max_states = 10 });
    try std.testing.expectEqual(@as(usize, 10), full.state_limit_exceeded.states_visited);
    const cut = try explore(Count, gpa, 0, .{ .max_depth = 5 });
    try std.testing.expectEqual(Stats{ .states_visited = 6, .transitions_checked = 5, .max_depth_reached = 5, .depth_cut = 1 }, cut.ok);
    const broken = try explore(Arith, gpa, 10, .{});
    defer broken.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), broken.invariant_failed.trace.actions.len);
}

const MixedState = enum { start, branch, stuck, bad };

// `start` emits `branch` (whose `violate` leads to `bad`) before `deadlock`, which leads to the dead end `stuck`.
fn Mixed(comptime broken: []const MixedState) type {
    return struct {
        pub const State = MixedState;
        pub const Action = enum { branch, deadlock, violate };
        pub fn next(s: State, out: *Successors(State, Action)) !void {
            switch (s) {
                .start => {
                    try out.emit(.branch, .branch);
                    try out.emit(.deadlock, .stuck);
                },
                .branch => try out.emit(.violate, .bad),
                .stuck, .bad => {},
            }
        }
        pub fn invariant(s: State) ?[]const u8 {
            return if (std.mem.indexOfScalar(State, broken, s) != null) "broken" else null;
        }
    };
}

test "a deadlock at depth 1 beats an invariant failure at depth 2 that the search discovers first" {
    const M = Mixed(&.{.bad});
    const gpa = std.testing.allocator;
    const result = try explore(M, gpa, .start, .{});
    defer result.deinit(gpa);
    try std.testing.expect(result == .deadlock);
    const failure = result.deadlock;
    try std.testing.expectEqualStrings("deadlock", failure.reason);
    try std.testing.expectEqualSlices(M.Action, &.{.deadlock}, failure.trace.actions);
    try std.testing.expectEqual(MixedState.stuck, try replay(M, gpa, .start, failure.trace.actions));
    try std.testing.expectEqual(Stats{ .states_visited = 4, .transitions_checked = 3, .max_depth_reached = 2 }, failure.stats);
}

test "failures at the same depth come out in queue order, and a state's invariant comes before its deadlock" {
    const gpa = std.testing.allocator;
    const Both = Mixed(&.{.stuck});
    const both = try explore(Both, gpa, .start, .{});
    defer both.deinit(gpa);
    try std.testing.expect(both == .invariant_failed);
    try std.testing.expectEqualStrings("broken", both.invariant_failed.reason);
    try std.testing.expectEqualSlices(Both.Action, &.{.deadlock}, both.invariant_failed.trace.actions);
    const First = Mixed(&.{.branch});
    const first = try explore(First, gpa, .start, .{});
    defer first.deinit(gpa);
    try std.testing.expect(first == .invariant_failed);
    try std.testing.expectEqualSlices(First.Action, &.{.branch}, first.invariant_failed.trace.actions);
}

test "a broken initial state fails with an empty trace before any deadlock, transition or depth cut" {
    const gpa = std.testing.allocator;
    const Stuck = Mixed(&.{.stuck});
    for ([_]usize{ 0, 64 }) |max_depth| {
        const result = try explore(Stuck, gpa, .stuck, .{ .max_depth = max_depth });
        defer result.deinit(gpa);
        try std.testing.expect(result == .invariant_failed);
        try std.testing.expectEqual(@as(usize, 0), result.invariant_failed.trace.actions.len);
        try std.testing.expectEqual(Stats{ .states_visited = 1 }, result.invariant_failed.stats);
    }
    const Start = Mixed(&.{ .start, .bad });
    const start = try explore(Start, gpa, .start, .{});
    defer start.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), start.invariant_failed.trace.actions.len);
    try std.testing.expectEqual(Stats{ .states_visited = 1 }, start.invariant_failed.stats);
}
