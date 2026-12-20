const std = @import("std");
const ip = @import("root.zig");
const keys = ip.keys;

// Micro-bench for Coordinator: shared-prefix registrations, per-block claim/commit, cancels, evictions.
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

    const block_tokens: usize = 16;
    const requests: usize = if (args.len > 1) try std.fmt.parseInt(usize, args[1], 10) else 16;
    const shared_blocks: usize = if (args.len > 2) try std.fmt.parseInt(usize, args[2], 10) else 64;
    const private_blocks: usize = if (args.len > 3) try std.fmt.parseInt(usize, args[3], 10) else 128;
    const max_blocks: usize = if (args.len > 4) try std.fmt.parseInt(usize, args[4], 10) else 4096;

    const cfg: ip.Config = .{
        .block_tokens = block_tokens,
        .max_requests = 64,
        .max_blocks = max_blocks,
        .max_request_blocks = shared_blocks + private_blocks + 1,
    };
    const rev: keys.Revision = .{
        .weights_revision = "bench-w",
        .model_arch = "bench-a",
        .kv_dtype = "bf16",
        .kv_layout = "paged",
        .rope_settings = "none",
        .loop_settings = "none",
    };
    const seal = rev.seal();
    const shared = try arena.alloc(u32, shared_blocks * block_tokens);
    for (shared, 0..) |*t, i| t.* = @intCast(i);
    const tail = try arena.alloc(u32, private_blocks * block_tokens + block_tokens / 2);

    var seq: u64 = 0;
    var ns_total: u64 = 0;
    var count: u64 = 0;
    const removed = try arena.alloc(keys.Key, max_blocks);
    const prng = std.Random.DefaultPrng.init(12345);
    var ids = try arena.alloc(ip.RequestId, requests);

    var c = try ip.Coordinator.init(alloc, cfg);
    defer c.deinit();
    for (0..requests) |r| {
        for (tail, 0..) |*t, i| t.* = @intCast(r * 65537 + i + (r * 97) % 251);
        const prompt = try std.mem.concat(arena, u32, &.{ shared, tail });
        const started = std.Io.Clock.awake.now(init.io);
        const reg = try c.registerRequest(seal, prompt, false);
        ns_total += @intCast(started.durationTo(std.Io.Clock.awake.now(init.io)).toNanoseconds());
        count += 1;
        ids[r] = reg.request_id;
        seq = mix(seq, reg.request_id, (@as(u64, reg.plan.cached_blocks) << 32) | @as(u64, reg.plan.private_blocks));
    }

    for (ids) |id| {
        var done: usize = 0;
        while (done < shared_blocks + private_blocks) {
            const started = std.Io.Clock.awake.now(init.io);
            const work = try c.claimNext(id);
            ns_total += @intCast(started.durationTo(std.Io.Clock.awake.now(init.io)).toNanoseconds());
            count += 1;
            const w = work orelse break;
            seq = mix(seq, w.block_index, @intCast(w.key[0]));
            try c.commitBlock(w);
            done += 1;
        }
    }

    var i: usize = 0;
    while (i < requests) : (i += 4) {
        const started = std.Io.Clock.awake.now(init.io);
        try c.cancelRequest(ids[i]);
        ns_total += @intCast(started.durationTo(std.Io.Clock.awake.now(init.io)).toNanoseconds());
        count += 1;
    }
    const started = std.Io.Clock.awake.now(init.io);
    const n_evicted = c.evictCommitted(removed);
    ns_total += @intCast(started.durationTo(std.Io.Clock.awake.now(init.io)).toNanoseconds());
    count += 1;
    for (removed[0..n_evicted]) |k| seq = mix(seq, std.mem.readInt(u64, k[0..8], .little), @intCast(k[31]));
    _ = prng;
    std.debug.print("requests={d} shared={d} private={d} max_blocks={d} ops={d} ns/op={d} evicted={d} seq={x}\n", .{ requests, shared_blocks, private_blocks, max_blocks, count, @divTrunc(ns_total, @max(count, 1)), n_evicted, seq });
}
