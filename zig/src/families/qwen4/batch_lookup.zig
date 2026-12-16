//! Parallel host lookup workers for Qwen4 BF16 token embeddings and sharded PLE n-gram tables.
const std = @import("std");

pub const CachedPle = struct {
    shards: []const []const u8,
    rows_per_shard: usize,
    cols: usize,
    is_bf16: bool,
    fp8_lut: [256]u16,
};

pub const CachedEmbed = struct {
    bytes: []const u8,
    rows: usize,
    cols: usize,
};

pub fn runPleBatch(cached: CachedPle, ids_all: []const usize, rows: usize, heads: usize, width: usize, out: []u16) !void {
    return gatherPle(cached, ids_all, rows, heads, width, out, true);
}

/// A prefetch worker already runs alongside the input gather. It must not spawn a second pool.
pub fn gatherPle(cached: CachedPle, ids_all: []const usize, rows: usize, heads: usize, width: usize, out: []u16, comptime parallel: bool) !void {
    if (cached.cols != width) return error.Qwen4MoeTableShardShape;
    for (ids_all) |id| if (id / cached.rows_per_shard >= cached.shards.len) return error.Qwen4LookupShape;
    const ple_dim = heads * width;
    const Worker = struct {
        cached: CachedPle,
        ids: []const usize,
        out: []u16,
        heads: usize,
        width: usize,
        ple_dim: usize,
        r0: usize,
        r1: usize,
        fn run(ctx: @This()) void {
            const esz: usize = if (ctx.cached.is_bf16) 2 else 1;
            const row_b = ctx.width * esz;
            const rps = ctx.cached.rows_per_shard;
            const lut = &ctx.cached.fp8_lut;
            for (ctx.r0..ctx.r1) |r| {
                const id_row = ctx.ids[r * ctx.heads ..][0..ctx.heads];
                const dst_row = ctx.out[r * ctx.ple_dim ..][0..ctx.ple_dim];
                for (id_row, 0..) |id, j| {
                    if (j + 2 < ctx.heads) {
                        const nid = id_row[j + 2];
                        const nsh = ctx.cached.shards[nid / rps];
                        @prefetch(nsh.ptr + (nid % rps) * row_b, .{ .rw = .read, .locality = 0, .cache = .data });
                    }
                    const shard_id = id / rps;
                    const start = (id % rps) * row_b;
                    const src = ctx.cached.shards[shard_id][start..][0..row_b];
                    const dst = dst_row[j * ctx.width ..][0..ctx.width];
                    if (ctx.cached.is_bf16) {
                        @memcpy(std.mem.sliceAsBytes(dst), src);
                    } else {
                        var k: usize = 0;
                        while (k + 4 <= ctx.width) : (k += 4) {
                            dst[k] = lut[src[k]];
                            dst[k + 1] = lut[src[k + 1]];
                            dst[k + 2] = lut[src[k + 2]];
                            dst[k + 3] = lut[src[k + 3]];
                        }
                        while (k < ctx.width) : (k += 1) dst[k] = lut[src[k]];
                    }
                }
            }
        }
    };
    if (parallel and rows >= 256) {
        var threads: [23]std.Thread = undefined;
        var spawned: usize = 0;
        const n_workers: usize = @min(@as(usize, 24), @max(@as(usize, 8), std.Thread.getCpuCount() catch 8));
        const chunk = (rows + n_workers - 1) / n_workers;
        for (1..n_workers) |wi| {
            const r0 = wi * chunk;
            if (r0 >= rows) break;
            const r1 = @min(rows, r0 + chunk);
            threads[spawned] = std.Thread.spawn(.{}, Worker.run, .{Worker{
                .cached = cached,
                .ids = ids_all,
                .out = out,
                .heads = heads,
                .width = width,
                .ple_dim = ple_dim,
                .r0 = r0,
                .r1 = r1,
            }}) catch break;
            spawned += 1;
        }
        const first_end = if (spawned > 0) @min(rows, chunk) else rows;
        Worker.run(.{ .cached = cached, .ids = ids_all, .out = out, .heads = heads, .width = width, .ple_dim = ple_dim, .r0 = 0, .r1 = first_end });
        if (spawned < n_workers - 1 and first_end < rows) {
            const tail_start = (spawned + 1) * chunk;
            if (tail_start < rows) Worker.run(.{ .cached = cached, .ids = ids_all, .out = out, .heads = heads, .width = width, .ple_dim = ple_dim, .r0 = tail_start, .r1 = rows });
        }
        for (threads[0..spawned]) |t| t.join();
        return;
    }
    Worker.run(.{ .cached = cached, .ids = ids_all, .out = out, .heads = heads, .width = width, .ple_dim = ple_dim, .r0 = 0, .r1 = rows });
}

pub fn runEmbedBatch(cached: CachedEmbed, tokens: []const u32, hidden: usize, streams: usize, out: []u16) !void {
    for (tokens) |tok| if (tok >= cached.rows) return error.TokenOutOfRange;
    const Worker = struct {
        bytes: []const u8,
        tokens: []const u32,
        out: []u16,
        hidden: usize,
        streams: usize,
        r0: usize,
        r1: usize,
        fn run(ctx: @This()) void {
            const row_b = ctx.hidden * 2;
            for (ctx.r0..ctx.r1) |r| {
                const src = ctx.bytes[ctx.tokens[r] * row_b ..][0..row_b];
                const dst0 = ctx.out[r * ctx.streams * ctx.hidden ..][0..ctx.hidden];
                @memcpy(std.mem.sliceAsBytes(dst0), src);
                for (1..ctx.streams) |s| @memcpy(ctx.out[(r * ctx.streams + s) * ctx.hidden ..][0..ctx.hidden], dst0);
            }
        }
    };
    if (tokens.len >= 256) {
        var threads: [7]std.Thread = undefined;
        var spawned: usize = 0;
        const n_workers: usize = 8;
        const chunk = (tokens.len + n_workers - 1) / n_workers;
        for (1..n_workers) |wi| {
            const r0 = wi * chunk;
            if (r0 >= tokens.len) break;
            const r1 = @min(tokens.len, r0 + chunk);
            threads[spawned] = std.Thread.spawn(.{}, Worker.run, .{Worker{
                .bytes = cached.bytes,
                .tokens = tokens,
                .out = out,
                .hidden = hidden,
                .streams = streams,
                .r0 = r0,
                .r1 = r1,
            }}) catch break;
            spawned += 1;
        }
        const first_end = if (spawned > 0) @min(tokens.len, chunk) else tokens.len;
        Worker.run(.{ .bytes = cached.bytes, .tokens = tokens, .out = out, .hidden = hidden, .streams = streams, .r0 = 1, .r1 = first_end });
        if (spawned < n_workers - 1 and first_end < tokens.len) {
            const tail_start = (spawned + 1) * chunk;
            if (tail_start < tokens.len) Worker.run(.{ .bytes = cached.bytes, .tokens = tokens, .out = out, .hidden = hidden, .streams = streams, .r0 = tail_start, .r1 = tokens.len });
        }
        for (threads[0..spawned]) |t| t.join();
        return;
    }
    Worker.run(.{ .bytes = cached.bytes, .tokens = tokens, .out = out, .hidden = hidden, .streams = streams, .r0 = 1, .r1 = tokens.len });
}
