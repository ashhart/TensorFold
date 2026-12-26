//! A family's decode round as data: its stops in order, and the steps of the kernel table each stop runs.
const std = @import("std");
const arch = @import("arch_desc");

/// One stop of a round. An engine call may run several that stand next to each other.
pub const Role = enum {
    /// Token rows into the residual.
    embed,
    /// An n-gram memory's rows, gated and added to the residual.
    memory,
    /// The residual mixed and normed into a block's input.
    read,
    /// Queries, keys, values and gates from a block's input.
    qkv,
    /// Queries and keys turned to their positions, keys and values stored.
    positions,
    /// The sparse index scored, and the keys a query may read.
    index,
    /// Softmax attention, its shares joined.
    attend,
    /// A linear-attention state moved by a row and read.
    delta,
    /// A mixer's or the experts' result taken back to the residual's width.
    project_out,
    /// The router's score of every expert.
    router,
    /// A row's experts and their weights, and the rows grouped by expert when there are several.
    route,
    /// The picked experts' two projections.
    experts,
    /// The experts' results weighted and added.
    mix,
    /// The feed-forward's first projections.
    gate_up,
    /// The feed-forward's activation.
    act,
    /// The feed-forward's last projection.
    down,
    /// A block's result added to the residual.
    write,
    /// The logits.
    head,
    /// Tokens a grammar forbids set to minus infinity.
    mask,
    /// The most likely token.
    greedy,
    /// A token drawn by its position's key.
    draw,
};

/// Where a stop stands: at an end of the round, or in a block of one kind.
pub const Part = enum { open, memory, attention, indexed, delta, dense, experts, close };

/// No steps means a kernel the table does not list.
pub const Stop = struct { role: Role, ops: []const arch.Op = &.{} };

/// Steps the architecture asks for that no decode round runs, and what does.
pub const Aside = struct { ops: []const arch.Op, why: []const u8 };

pub const Fault = struct {
    kind: enum {
        /// The architecture has no CUDA engine.
        no_cuda,
        /// The architecture never asks for this step.
        not_asked,
        /// No CUDA kernel runs the step, and the architecture does not say what does.
        no_kernel,
        /// The step is neither in the round nor set aside.
        not_placed,
        /// The step is in the round and set aside.
        placed_twice,
    },
    op: ?arch.Op = null,
};

/// A block reads the residual, runs its part's stops and writes back; a memory block does both itself.
pub const Program = struct {
    arch: arch.ArchDesc,
    read: []const arch.Op,
    write: []const arch.Op,
    open: []const Stop,
    memory: []const Stop = &.{},
    attention: []const Stop = &.{},
    indexed: []const Stop = &.{},
    delta: []const Stop = &.{},
    dense: []const Stop = &.{},
    experts: []const Stop = &.{},
    /// What may follow the last read; a round takes the stops its caller asks for.
    close: []const Stop,
    aside: []const Aside = &.{},

    pub fn stops(p: Program, part: Part) []const Stop {
        return switch (part) {
            .open => p.open,
            .memory => p.memory,
            .attention => p.attention,
            .indexed => p.indexed,
            .delta => p.delta,
            .dense => p.dense,
            .experts => p.experts,
            .close => p.close,
        };
    }

    /// Whether a stop of the round runs the step.
    pub fn runs(p: Program, op: arch.Op) bool {
        if (has(p.read, op) or has(p.write, op)) return true;
        for (std.enums.values(Part)) |part| for (p.stops(part)) |stop| if (has(stop.ops, op)) return true;
        return false;
    }

    /// The first disagreement between the round and the kernel table, or null.
    pub fn fault(p: Program) ?Fault {
        if (!p.arch.runs(.cuda)) return .{ .kind = .no_cuda };
        for (std.enums.values(arch.Op)) |op| {
            const placed = p.runs(op);
            const aside = for (p.aside) |a| {
                if (has(a.ops, op)) break true;
            } else false;
            const need = for (p.arch.needs) |n| {
                if (n.op == op) break n;
            } else {
                if (placed or aside) return .{ .kind = .not_asked, .op = op };
                continue;
            };
            if (placed and aside) return .{ .kind = .placed_twice, .op = op };
            if (aside or p.arch.gap(.cuda, op) != null) continue;
            if (!placed) return .{ .kind = .not_placed, .op = op };
            if (arch.kernel(op, .cuda, need.like) == null) return .{ .kind = .no_kernel, .op = op };
        }
        return null;
    }
};

fn has(ops: []const arch.Op, op: arch.Op) bool {
    return std.mem.indexOfScalar(arch.Op, ops, op) != null;
}
