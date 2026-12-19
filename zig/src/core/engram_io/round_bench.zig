const std = @import("std");
const io = @import("engram_io.zig");
const s = io.scheduler;

// Micro-bench for the engram planner: B branches x 4 rows over L layers, then nextRead drain.
fn mix(seq: u64, a: u64, b: u64) u64 {
    var h = seq ^ (a +% 0x9e3779b97f4a7c15);
    h = std.math.rotl(u64, h, 13);
    h = (h ^ b) *% 0xbf58476d1ce4e5b9;
    return h;
}

pub fn main(init: std.process.Init) !void {
    const arena = init.arena.allocator();
    const args = try init.minimal.args.toSlice(arena);
    const alloc = init.gpa;

    const branches: usize = if (args.len > 1) try std.fmt.parseInt(usize, args[1], 10) else 128;
    const layers: usize = if (args.len > 2) try std.fmt.parseInt(usize, args[2], 10) else 8;
    const drain: usize = if (args.len > 3) try std.fmt.parseInt(usize, args[3], 10) else 256;

    var planner = try s.Scheduler.init(alloc, .{ .max_inflight = drain });
    defer planner.deinit();
    const gen = try planner.beginRound();

    const batch = try arena.alloc(s.Candidate, branches * 4);
    var seq: u64 = 0xcbf29ce484222325;
    var plan_ns: u64 = 0;
    for (0..layers) |li| {
        const layer: u8 = @intCast(li + 1);
        var n: usize = 0;
        for (0..branches) |b| {
            batch[n] = .{ .branch_id = @intCast(b), .key = .{ .table_layer = layer, .row_id = 1 } };
            batch[n + 1] = .{ .branch_id = @intCast(b), .key = .{ .table_layer = layer, .row_id = 2 } };
            batch[n + 2] = .{ .branch_id = @intCast(b), .key = .{ .table_layer = layer, .row_id = @intCast(1000 + b * 2) } };
            batch[n + 3] = .{ .branch_id = @intCast(b), .key = .{ .table_layer = layer, .row_id = @intCast(1001 + b * 2) } };
            n += 4;
        }
        const started = std.Io.Clock.awake.now(init.io);
        try planner.plan(gen, batch[0..n]);
        plan_ns += @intCast(started.durationTo(std.Io.Clock.awake.now(init.io)).toNanoseconds());
    }
    try planner.seal(gen);

    var read_ns: u64 = 0;
    var emitted: usize = 0;
    while (emitted < drain) {
        const started = std.Io.Clock.awake.now(init.io);
        const ticket = try planner.nextRead(gen) orelse break;
        read_ns += @intCast(started.durationTo(std.Io.Clock.awake.now(init.io)).toNanoseconds());
        seq = mix(seq, ticket.request_id, ticket.key.row_id);
        emitted += 1;
    }

    std.debug.print("branches={d} layers={d} ns/plan={d} emitted={d} ns/nextRead={d} rows={d} refs={d} seq={x}\n", .{
        branches, layers, plan_ns / layers, emitted, read_ns / @max(1, emitted), planner.rows.items.len, planner.refs.items.len, seq,
    });
}
