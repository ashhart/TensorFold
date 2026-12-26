const std = @import("std");
const arch = @import("arch_desc");
const mega = @import("root.zig");

const testing = std.testing;
const programs = mega.programs;
const Block = mega.Block;
const Role = mega.Role;
const Step = mega.Step;

/// The fusions the four engines use today, and longer ones that a new kernel could add.
const joins = [_][]const mega.Fusion{
    &.{},
    &.{&.{ .write, .read }},
    &.{ &.{ .write, .read }, &.{ .positions, .attend } },
    &.{ &.{ .gate_up, .act }, &.{ .write, .read }, &.{ .head, .greedy } },
    &.{ &.{ .write, .read }, &.{ .write, .read, .qkv }, &.{ .route, .experts, .mix }, &.{ .experts, .gate_up, .act, .down, .mix } },
};

/// Keeps every step it is handed, and refuses the call it is told to.
const Recorder = struct {
    steps: std.ArrayList(Step) = .empty,
    calls: usize = 0,
    fail_at: usize = std.math.maxInt(usize),

    pub fn launch(r: *Recorder, span: []const Step) !void {
        if (r.calls == r.fail_at) return error.Refused;
        r.calls += 1;
        try r.steps.appendSlice(testing.allocator, span);
    }
};

/// Two layers of every kind of block a family has, a memory before the second.
fn blocksOf(p: mega.Program, out: []Block) []Block {
    var n: usize = 0;
    for (0..2) |layer| for (std.enums.values(mega.Part)) |part| {
        if (part == .open or part == .close or p.stops(part).len == 0) continue;
        if (part == .memory and layer == 0) continue;
        out[n] = .{ .part = part, .layer = @intCast(layer) };
        n += 1;
    };
    return out[0..n];
}

fn tailOf(p: mega.Program, out: []Role) []Role {
    for (p.close, out[0..p.close.len]) |stop, *role| role.* = stop.role;
    return out[0..p.close.len];
}

fn expectRoles(want: []const Role, steps: []const Step) !void {
    try testing.expectEqual(want.len, steps.len);
    for (want, steps) |role, step| try testing.expectEqual(role, step.role);
}

test "every released program agrees with the kernel table" {
    try testing.expectEqual(4, programs.all.len);
    for (programs.all) |p| try testing.expect(p.fault() == null);
}

test "each way a program can disagree with the table is named" {
    var p = programs.muse_glimmer;
    p.arch = arch.families.glm_loop;
    try testing.expectEqual(.no_cuda, p.fault().?.kind);

    p = programs.muse_glimmer;
    p.attention = &.{.{ .role = .attend, .ops = &.{.attend} }};
    try testing.expectEqual(.not_placed, p.fault().?.kind);
    try testing.expectEqual(.positions, p.fault().?.op.?);

    p = programs.muse_glimmer;
    p.aside = &.{.{ .ops = &.{.greedy}, .why = "the host" }};
    try testing.expectEqual(.placed_twice, p.fault().?.kind);
    try testing.expectEqual(.greedy, p.fault().?.op.?);

    p = programs.muse_glimmer;
    p.delta = programs.nemochonk.delta;
    try testing.expectEqual(.not_asked, p.fault().?.kind);
    try testing.expectEqual(.delta_step, p.fault().?.op.?);

    p = programs.muse_glimmer;
    p.aside = p.aside[1..];
    try testing.expectEqual(.not_placed, p.fault().?.kind);
    try testing.expectEqual(.draft_norm, p.fault().?.op.?);
}

test "a step only Metal has a kernel for cannot join a CUDA round without a reason" {
    var p = programs.muse_glimmer;
    p.arch.needs = &.{ .{ .op = .norm, .like = .muse_glimmer }, .{ .op = .latent_query, .like = .glm_loop } };
    p.read = &.{.norm};
    p.write = &.{.latent_query};
    p.open = &.{};
    p.attention = &.{};
    p.dense = &.{};
    p.close = &.{};
    p.aside = &.{};
    try testing.expectEqual(.no_kernel, p.fault().?.kind);
    try testing.expectEqual(.latent_query, p.fault().?.op.?);

    p.arch.gaps = &.{.{ .on = .cuda, .op = .latent_query, .why = "the host projects it" }};
    try testing.expect(p.fault() == null);
}

test "Muse's round alternates attention and a feed-forward, each read from the residual and written back" {
    const blocks = [_]Block{ .{ .part = .attention, .layer = 0 }, .{ .part = .dense, .layer = 0 } };
    const steps = try mega.round(testing.allocator, programs.muse_glimmer, &blocks, &.{ .head, .greedy });
    defer testing.allocator.free(steps);
    try expectRoles(&.{
        .embed,  .read,    .qkv, .positions, .attend, .project_out, .write,
        .read,   .gate_up, .act, .down,      .write,  .read,        .head,
        .greedy,
    }, steps);
    try testing.expectEqual(Step{ .part = .open, .role = .embed }, steps[0]);
    try testing.expectEqual(Step{ .part = .attention, .role = .read }, steps[1]);
    try testing.expectEqual(Step{ .part = .dense, .role = .read }, steps[7]);
    try testing.expectEqual(Step{ .part = .close, .role = .read }, steps[12]);
}

test "a released Muse round is 576 steps in 420 calls" {
    const layers = programs.muse_glimmer.arch.shape.layers;
    var blocks: [2 * layers]Block = undefined;
    for (0..layers) |i| {
        blocks[2 * i] = .{ .part = .attention, .layer = @intCast(i) };
        blocks[2 * i + 1] = .{ .part = .dense, .layer = @intCast(i) };
    }
    const steps = try mega.round(testing.allocator, programs.muse_glimmer, &blocks, &.{ .head, .greedy });
    defer testing.allocator.free(steps);
    var plan = try mega.Plan.init(testing.allocator, steps, joins[2]);
    defer plan.deinit(testing.allocator);
    try testing.expectEqual(576, steps.len);
    try testing.expectEqual(420, plan.spans.len);
}

test "a write joins the next read unless a memory stands between them" {
    const blocks = [_]Block{
        .{ .part = .delta, .layer = 0 },  .{ .part = .dense, .layer = 0 },
        .{ .part = .memory, .layer = 1 }, .{ .part = .indexed, .layer = 1 },
    };
    const steps = try mega.round(testing.allocator, programs.qwen4_moe, &blocks, &.{});
    defer testing.allocator.free(steps);
    var plan = try mega.Plan.init(testing.allocator, steps, joins[1]);
    defer plan.deinit(testing.allocator);
    var at: usize = 0;
    var alone: usize = 0;
    for (plan.spans) |n| {
        if (n == 1 and steps[at].role == .write) {
            alone += 1;
            try testing.expectEqual(Step{ .part = .dense, .role = .write, .layer = 0 }, steps[at]);
            try testing.expectEqual(.memory, steps[at + 1].role);
        }
        at += n;
    }
    try testing.expectEqual(1, alone);
}

test "every family's steps run once each and in order, however the calls join them" {
    for (programs.all) |p| {
        var blocks: [16]Block = undefined;
        var tail: [4]Role = undefined;
        const steps = try mega.round(testing.allocator, p, blocksOf(p, &blocks), tailOf(p, &tail));
        defer testing.allocator.free(steps);
        for (joins) |fusions| {
            var plan = try mega.Plan.init(testing.allocator, steps, fusions);
            defer plan.deinit(testing.allocator);
            var seen: Recorder = .{};
            defer seen.steps.deinit(testing.allocator);
            for (0..2) |_| {
                seen.steps.clearRetainingCapacity();
                seen.calls = 0;
                try plan.run(&seen);
                try testing.expectEqualSlices(Step, steps, seen.steps.items);
                try testing.expectEqual(plan.spans.len, seen.calls);
            }
        }
    }
}

test "the longest join wins, and one that needs more steps than are left is passed over" {
    const steps = [_]Step{
        .{ .part = .dense, .role = .write },               .{ .part = .attention, .role = .read, .layer = 1 },
        .{ .part = .attention, .role = .qkv, .layer = 1 }, .{ .part = .attention, .role = .write, .layer = 1 },
        .{ .part = .close, .role = .read },
    };
    var plan = try mega.Plan.init(testing.allocator, &steps, joins[4]);
    defer plan.deinit(testing.allocator);
    try testing.expectEqualSlices(u8, &.{ 3, 2 }, plan.spans);
}

test "a round refuses a block its family lacks, and a tail its engine cannot run" {
    const gpa = testing.allocator;
    const muse = programs.muse_glimmer;
    try testing.expectError(error.NoSuchBlock, mega.round(gpa, muse, &.{.{ .part = .experts, .layer = 0 }}, &.{}));
    try testing.expectError(error.NoSuchBlock, mega.round(gpa, muse, &.{.{ .part = .open, .layer = 0 }}, &.{}));
    try testing.expectError(error.NoSuchBlock, mega.round(gpa, muse, &.{.{ .part = .close, .layer = 0 }}, &.{}));
    try testing.expectError(error.NoSuchStop, mega.round(gpa, muse, &.{}, &.{ .head, .draw }));
    try testing.expectError(error.NoSuchStop, mega.round(gpa, muse, &.{}, &.{ .greedy, .head }));
    try testing.expectError(error.NoSuchStop, mega.round(gpa, programs.nemochonk, &.{}, &.{ .head, .mask }));
    const masked = try mega.round(gpa, programs.qwen4_moe, &.{}, &.{ .head, .mask, .draw });
    defer gpa.free(masked);
    try expectRoles(&.{ .embed, .read, .head, .mask, .draw }, masked);
}

test "a pass that stops early keeps the steps before its last one and nothing after it" {
    const blocks = [_]Block{ .{ .part = .attention, .layer = 0 }, .{ .part = .attention, .layer = 1 } };
    const steps = try mega.round(testing.allocator, programs.muse_glimmer, &blocks, &.{.head});
    defer testing.allocator.free(steps);
    const keys = mega.through(steps, .{ .part = .attention, .role = .positions, .layer = 1 }).?;
    try testing.expectEqual(10, keys.len);
    try testing.expectEqual(.positions, keys[9].role);
    try testing.expect(mega.through(steps, .{ .part = .dense, .role = .down }) == null);

    var plan = try mega.Plan.init(testing.allocator, keys, joins[2]);
    defer plan.deinit(testing.allocator);
    try testing.expectEqual(1, plan.spans[plan.spans.len - 1]);
}

test "an engine's error ends the round at the call that raised it" {
    const steps = try mega.round(testing.allocator, programs.muse_glimmer, &.{.{ .part = .dense, .layer = 0 }}, &.{});
    defer testing.allocator.free(steps);
    var plan = try mega.Plan.init(testing.allocator, steps, &.{});
    defer plan.deinit(testing.allocator);
    var seen: Recorder = .{ .fail_at = 3 };
    defer seen.steps.deinit(testing.allocator);
    try testing.expectError(error.Refused, plan.run(&seen));
    try testing.expectEqualSlices(Step, steps[0..3], seen.steps.items);
}

fn build(gpa: std.mem.Allocator) !void {
    const steps = try mega.round(gpa, programs.muse_glimmer, &.{.{ .part = .attention, .layer = 0 }}, &.{ .head, .greedy });
    defer gpa.free(steps);
    var plan = try mega.Plan.init(gpa, steps, joins[2]);
    plan.deinit(gpa);
}

test "running out of memory at any allocation leaks nothing" {
    try testing.checkAllAllocationFailures(testing.allocator, build, .{});
}
