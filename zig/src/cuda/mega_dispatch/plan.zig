//! A round laid out step by step, split once into engine calls, and the loop that makes those calls.
const std = @import("std");
const program = @import("program.zig");

const Part = program.Part;
const Program = program.Program;
const Role = program.Role;

/// One block of a round. A layer's mixer and its feed-forward are two.
pub const Block = struct { part: Part, layer: u16 };

/// The layer is zero at the ends of the round.
pub const Step = struct { part: Part, role: Role, layer: u16 = 0 };

/// Roles one engine call runs together wherever they stand next to each other.
pub const Fusion = []const Role;

/// Every step of a round in order. The tail names the stops wanted after the last read, in the program's order.
pub fn round(gpa: std.mem.Allocator, p: Program, blocks: []const Block, tail: []const Role) ![]Step {
    var out: std.ArrayList(Step) = .empty;
    errdefer out.deinit(gpa);
    for (p.open) |stop| try out.append(gpa, .{ .part = .open, .role = stop.role });
    for (blocks) |b| {
        const stops = p.stops(b.part);
        if (b.part == .open or b.part == .close or stops.len == 0) return error.NoSuchBlock;
        const wrapped = b.part != .memory;
        if (wrapped) try out.append(gpa, .{ .part = b.part, .role = .read, .layer = b.layer });
        for (stops) |stop| try out.append(gpa, .{ .part = b.part, .role = stop.role, .layer = b.layer });
        if (wrapped) try out.append(gpa, .{ .part = b.part, .role = .write, .layer = b.layer });
    }
    try out.append(gpa, .{ .part = .close, .role = .read });
    var from: usize = 0;
    for (tail) |role| {
        while (from < p.close.len and p.close[from].role != role) from += 1;
        if (from == p.close.len) return error.NoSuchStop;
        try out.append(gpa, .{ .part = .close, .role = role });
        from += 1;
    }
    return out.toOwnedSlice(gpa);
}

/// The steps up to and including one, for a pass that stops early.
pub fn through(steps: []const Step, last: Step) ?[]const Step {
    for (steps, 1..) |step, n| if (std.meta.eql(step, last)) return steps[0..n];
    return null;
}

/// A round split into the calls one engine makes. It is made once and run for every token.
pub const Plan = struct {
    /// The caller's; they outlive the plan.
    steps: []const Step,
    /// Steps per call. They add up to all of them.
    spans: []const u8,

    /// Takes the longest fusion that matches at each step, and one step where none does.
    pub fn init(gpa: std.mem.Allocator, steps: []const Step, fusions: []const Fusion) !Plan {
        var spans: std.ArrayList(u8) = .empty;
        errdefer spans.deinit(gpa);
        var at: usize = 0;
        while (at < steps.len) {
            const n = longest(steps[at..], fusions);
            try spans.append(gpa, n);
            at += n;
        }
        return .{ .steps = steps, .spans = try spans.toOwnedSlice(gpa) };
    }

    pub fn deinit(p: *Plan, gpa: std.mem.Allocator) void {
        gpa.free(p.spans);
        p.* = undefined;
    }

    /// Hands the engine every step once, in order, a span at a time. The first error ends the round.
    pub fn run(p: Plan, engine: anytype) !void {
        var at: usize = 0;
        for (p.spans) |n| {
            try engine.launch(p.steps[at..][0..n]);
            at += n;
        }
    }
};

fn longest(steps: []const Step, fusions: []const Fusion) u8 {
    var best: u8 = 1;
    for (fusions) |f| {
        if (f.len <= best or f.len > steps.len) continue;
        const same = for (f, steps[0..f.len]) |role, step| {
            if (step.role != role) break false;
        } else true;
        if (same) best = @intCast(f.len);
    }
    return best;
}
