const std = @import("std");
const root = @import("root.zig");

// Micro-bench for FairScheduler.admit scaling: Q queued, R running, distinct non-zero prefix hashes.
fn mix(seq: u64, id: u64, granted: u64) u64 {
    var h = seq ^ (id +% 0x9e3779b97f4a7c15);
    h = std.math.rotl(u64, h, 13);
    h = (h ^ granted) *% 0xbf58476d1ce4e5b9;
    return h;
}

pub fn main(init: std.process.Init) !void {
    const arena = init.arena.allocator();
    const args = try init.minimal.args.toSlice(arena);
    const alloc = init.gpa;

    const queued: usize = if (args.len > 1) try std.fmt.parseInt(usize, args[1], 10) else 16384;
    const running: usize = if (args.len > 2) try std.fmt.parseInt(usize, args[2], 10) else 32;
    const iters: usize = if (args.len > 3) try std.fmt.parseInt(usize, args[3], 10) else 64;

    var s = try root.FairScheduler.init(alloc, .{
        .max_queued = queued + running,
        .max_running = running,
        .step_token_budget = 1 << 30,
    });
    defer s.deinit();

    for (0..queued + running) |i| {
        try s.enqueue(.{
            .id = @intCast(i + 1),
            .class = .batch_prefill,
            .prompt_tokens = 1024,
            .prefix_hash = @intCast(i + 1),
            .warm_prefix_tokens = 128,
        });
    }

    var seq: u64 = 0xcbf29ce484222325;
    var last_admitted: ?u64 = null;
    for (0..running) |_| {
        const a = (try s.admit()).?;
        seq = mix(seq, a.id, a.granted_tokens);
        last_admitted = a.id;
    }

    var total_ns: u64 = 0;
    for (0..iters) |_| {
        if (last_admitted) |id| _ = try s.preempt(id);
        const started = std.Io.Clock.awake.now(init.io);
        const a = (try s.admit()).?;
        total_ns += @intCast(started.durationTo(std.Io.Clock.awake.now(init.io)).toNanoseconds());
        seq = mix(seq, a.id, a.granted_tokens);
        last_admitted = a.id;
    }

    std.debug.print("queued={d} running={d} iters={d} ns/admit={d} seq={x}\n", .{
        queued, running, iters, total_ns / iters, seq,
    });
}
