const std = @import("std");
const root = @import("root.zig");

// Micro-bench for PrefixIndex insert-at-capacity: evict-on-insert cost vs index size.
fn mix(seq: u64, id: u64, n: u64) u64 {
    var h = seq ^ (id +% 0x9e3779b97f4a7c15);
    h = std.math.rotl(u64, h, 13);
    h = (h ^ n) *% 0xbf58476d1ce4e5b9;
    return h;
}

fn fillTokens(buf: []u32, seed: u64) void {
    var x = seed;
    for (buf) |*t| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        t.* = @truncate(x);
    }
}

pub fn main(init: std.process.Init) !void {
    const arena = init.arena.allocator();
    const args = try init.minimal.args.toSlice(arena);
    const alloc = init.gpa;

    const max_entries: usize = if (args.len > 1) try std.fmt.parseInt(usize, args[1], 10) else 65536;
    const prompt_blocks: usize = if (args.len > 2) try std.fmt.parseInt(usize, args[2], 10) else 8;
    const iters: usize = if (args.len > 3) try std.fmt.parseInt(usize, args[3], 10) else 256;
    const block_tokens: u32 = 64;

    var index = try root.PrefixIndex.init(alloc, .{
        .block_tokens = block_tokens,
        .max_entries = @intCast(max_entries),
        .evict_on_insert = true,
    });
    defer index.deinit(alloc);

    const rev: root.Digest = @splat(0x11);
    const tokens = try alloc.alloc(u32, prompt_blocks * block_tokens);
    defer alloc.free(tokens);
    const ids = try alloc.alloc(u64, prompt_blocks);
    defer alloc.free(ids);

    var seq: u64 = 0xcbf29ce484222325;
    var next_phys: u64 = 1;

    // Fill to capacity with prompt_blocks-sized inserts.
    var seed: u64 = 0xabcdef;
    while (index.stats().live_entries + prompt_blocks <= max_entries) {
        fillTokens(tokens, seed);
        seed +%= 0x9e3779b9;
        for (ids) |*id| {
            id.* = next_phys;
            next_phys += 1;
        }
        const r = try index.insertPrefix(.{
            .tokens = tokens,
            .weight_revision_sha = rev,
            .kv_format_id = 1,
            .physical_block_ids = ids,
        });
        seq = mix(seq, r.inserted_blocks, r.evicted_blocks);
    }

    // Steady state: every insert evicts prompt_blocks entries from a full index.
    var total_ns: u64 = 0;
    for (0..iters) |_| {
        fillTokens(tokens, seed);
        seed +%= 0x9e3779b9;
        for (ids) |*id| {
            id.* = next_phys;
            next_phys += 1;
        }
        const started = std.Io.Clock.awake.now(init.io);
        const r = try index.insertPrefix(.{
            .tokens = tokens,
            .weight_revision_sha = rev,
            .kv_format_id = 1,
            .physical_block_ids = ids,
        });
        total_ns += @intCast(started.durationTo(std.Io.Clock.awake.now(init.io)).toNanoseconds());
        seq = mix(seq, r.inserted_blocks, r.evicted_blocks);
    }

    std.debug.print("entries={d} prompt_blocks={d} iters={d} ns/insert={d} seq={x}\n", .{
        max_entries, prompt_blocks, iters, total_ns / iters, seq,
    });
}
