//! Parallel host lookup workers for Qwen4 BF16 token embeddings and sharded PLE n-gram tables.
const std = @import("std");

pub const PleKind = enum { bf16, fp8, nf4_row };

pub const nf4_lut = [16]f32{
    -1.0000000000000000,  -0.6961928009986877,  -0.5250730514526367,  -0.39491748809814453,
    -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0000000000000000,
    0.07958029955625534,  0.16093020141124725,  0.24611230194568634,  0.33791524171829224,
    0.44070982933044434,  0.5626170039176941,   0.7229568362236023,   1.0000000000000000,
};

pub const sioq_ple_magic = "SIOQPLE1";
pub const sioq_ple_header_bytes: usize = 64;
const Crc32c = std.hash.crc.@"CRC-32/ISCSI";

pub fn f32ToBf16Rne(x: f32) u16 {
    var u: u32 = @bitCast(x);
    if ((u & 0x7FFF_FFFF) > 0x7F80_0000) return @intCast((u >> 16) | 0x0040);
    const lsb: u32 = (u >> 16) & 1;
    u +%= 0x7FFF + lsb;
    return @intCast(u >> 16);
}

/// Validates a 64-byte SIOQPLE1 header (encoding=2 NF4_ROW, CRC32C) and returns the payload slice.
pub fn validateSioqPleBlob(blob: []const u8, expected_dim: usize) !struct { rows: usize, stride: usize, data: []const u8 } {
    if (blob.len < sioq_ple_header_bytes or expected_dim == 0 or (expected_dim & 1) != 0)
        return error.Qwen4MoeTableShardShape;
    if (!std.mem.eql(u8, blob[0..8], sioq_ple_magic)) return error.Qwen4MoeTableShardShape;
    const version = std.mem.readInt(u32, blob[8..12], .little);
    const encoding = std.mem.readInt(u32, blob[12..16], .little);
    const num_rows = std.mem.readInt(u64, blob[16..24], .little);
    const row_dim = std.mem.readInt(u32, blob[24..28], .little);
    const row_stride = std.mem.readInt(u32, blob[28..32], .little);
    const data_offset = std.mem.readInt(u64, blob[32..40], .little);
    const stored_crc = std.mem.readInt(u32, blob[44..48], .little);
    var copy: [64]u8 = blob[0..64].*;
    @memset(copy[44..48], 0);
    if (Crc32c.hash(&copy) != stored_crc) return error.Qwen4MoeTableShardShape;
    const min_stride = 2 + expected_dim / 2;
    if (version != 1 or encoding != 2 or num_rows == 0 or row_dim != expected_dim or row_stride < min_stride)
        return error.Qwen4MoeTableShardShape;
    if (data_offset < sioq_ple_header_bytes or (data_offset & 63) != 0)
        return error.Qwen4MoeTableShardShape;
    const payload_bytes = std.math.mul(usize, @intCast(num_rows), row_stride) catch return error.Qwen4MoeTableShardShape;
    const off: usize = std.math.cast(usize, data_offset) orelse return error.Qwen4MoeTableShardShape;
    if (off > blob.len or payload_bytes > blob.len - off) return error.Qwen4MoeTableShardShape;
    return .{ .rows = @intCast(num_rows), .stride = row_stride, .data = blob[off..][0..payload_bytes] };
}

/// Decodes one SIOQPLE1 nf4_row (2B BF16 absmax + dim/2 packed NF4 nibbles) into dst BF16 words.
pub fn decodeNf4Row(src: []const u8, dst: []u16) void {
    const scale_bf16 = std.mem.readInt(u16, src[0..2], .little);
    const scale: f32 = @bitCast(@as(u32, scale_bf16) << 16);
    const nibs = src[2..];
    var j: usize = 0;
    const half_n = dst.len >> 1;
    while (j < half_n) : (j += 1) {
        const b = nibs[j];
        dst[2 * j] = f32ToBf16Rne(scale * nf4_lut[b & 0x0F]);
        dst[2 * j + 1] = f32ToBf16Rne(scale * nf4_lut[b >> 4]);
    }
}

pub const CachedPle = struct {
    shards: []const []const u8,
    rows_per_shard: usize,
    cols: usize,
    kind: PleKind,
    row_stride: usize,
    fp8_lut: [256]u16,
};

pub const CachedEmbed = struct {
    bytes: []const u8,
    rows: usize,
    cols: usize,
};

pub fn runPleBatch(cached: CachedPle, ids_all: []const usize, rows: usize, heads: usize, width: usize, out: []u16) !void {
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
            const row_b = ctx.cached.row_stride;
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
                    switch (ctx.cached.kind) {
                        .bf16 => @memcpy(std.mem.sliceAsBytes(dst), src),
                        .nf4_row => decodeNf4Row(src, dst),
                        .fp8 => {
                            var k: usize = 0;
                            while (k + 4 <= ctx.width) : (k += 4) {
                                dst[k] = lut[src[k]];
                                dst[k + 1] = lut[src[k + 1]];
                                dst[k + 2] = lut[src[k + 2]];
                                dst[k + 3] = lut[src[k + 3]];
                            }
                            while (k < ctx.width) : (k += 1) dst[k] = lut[src[k]];
                        },
                    }
                }
            }
        }
    };
    if (rows >= 256) {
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

test "SIOQPLE1 nf4_row header CRC validation and decodeNf4Row" {
    const t = std.testing;
    const dim: usize = 8;
    const stride: usize = 2 + dim / 2;
    var blob: [64 + stride]u8 = @splat(0);
    @memcpy(blob[0..8], sioq_ple_magic);
    std.mem.writeInt(u32, blob[8..12], 1, .little);
    std.mem.writeInt(u32, blob[12..16], 2, .little);
    std.mem.writeInt(u64, blob[16..24], 1, .little);
    std.mem.writeInt(u32, blob[24..28], dim, .little);
    std.mem.writeInt(u32, blob[28..32], stride, .little);
    std.mem.writeInt(u64, blob[32..40], 64, .little);
    std.mem.writeInt(u32, blob[44..48], Crc32c.hash(blob[0..64]), .little);
    // BF16 scale = 2.0 (0x4000)
    std.mem.writeInt(u16, blob[64..66], 0x4000, .little);
    // nibbles: (0,15), (7,15), (0,7), (15,0) -> (-2, 2, 0, 2, -2, 0, 2, -2)
    blob[66] = 0xF0;
    blob[67] = 0xF7;
    blob[68] = 0x70;
    blob[69] = 0x0F;
    const p = try validateSioqPleBlob(&blob, dim);
    try t.expectEqual(@as(usize, 1), p.rows);
    try t.expectEqual(stride, p.stride);
    const cached: CachedPle = .{ .shards = &.{p.data}, .rows_per_shard = 1, .cols = dim, .kind = .nf4_row, .row_stride = stride, .fp8_lut = @splat(0) };
    const ids = [_]usize{0};
    var out: [dim]u16 = undefined;
    try runPleBatch(cached, &ids, 1, 1, dim, &out);
    const want = [_]u16{ 0xC000, 0x4000, 0x0000, 0x4000, 0xC000, 0x0000, 0x4000, 0xC000 };
    try t.expectEqualSlices(u16, &want, &out);
    blob[12] ^= 1;
    try t.expectError(error.Qwen4MoeTableShardShape, validateSioqPleBlob(&blob, dim));
}
