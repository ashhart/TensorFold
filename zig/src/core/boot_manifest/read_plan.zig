//! Deterministic coalesced parallel shard read planner preserving exact tensor-to-chunk offsets.
const std = @import("std");
const mf = @import("manifest.zig");
const vf = @import("verify.zig");
const Allocator = std.mem.Allocator;
const Io = std.Io;

pub const Config = struct {
    merge_gap_bytes: u64 = 64 * 1024,
    max_chunk_bytes: u64 = 16 * 1024 * 1024,
};

pub const ReadChunk = struct {
    shard_idx: u32,
    file_offset: u64,
    byte_len: u64,
    useful_bytes: u64,
    tensor_count: u32,
};

pub const TensorSlice = struct {
    tensor_idx: u32,
    shard_idx: u32,
    chunk_idx: u32,
    chunk_offset: u64,
    byte_len: u64,
};

pub const ReadPlan = struct {
    chunks: []ReadChunk,
    slices: []TensorSlice,
    total_read_bytes: u64,
    total_tensor_bytes: u64,

    pub fn deinit(self: *ReadPlan, a: Allocator) void {
        a.free(self.chunks);
        a.free(self.slices);
        self.* = undefined;
    }
};

pub const PlanError = error{
    InvalidConfig,
    ShardOutOfRange,
    TensorOutOfBounds,
    OverlappingTensors,
    SizeOverflow,
};

const Entry = struct {
    tensor_idx: u32,
    shard_idx: u32,
    offset: u64,
    len: u64,
};

fn entryLess(_: void, lhs: Entry, rhs: Entry) bool {
    if (lhs.shard_idx != rhs.shard_idx) return lhs.shard_idx < rhs.shard_idx;
    if (lhs.offset != rhs.offset) return lhs.offset < rhs.offset;
    return lhs.tensor_idx < rhs.tensor_idx;
}

/// Coalesces nearby tensor reads per shard up to `max_chunk_bytes` with exact scatter mappings.
pub fn planShardReads(a: Allocator, m: mf.Manifest, cfg: Config) (PlanError || Allocator.Error)!ReadPlan {
    if (cfg.max_chunk_bytes == 0) return error.InvalidConfig;

    const n = m.tensors.len;
    const entries = try a.alloc(Entry, n);
    defer a.free(entries);

    for (m.tensors, 0..) |tensor, idx| {
        if (tensor.shard_idx >= m.shards.len) return error.ShardOutOfRange;
        const shard = m.shards[tensor.shard_idx];
        const data_start = std.math.add(u64, 8, shard.header_len) catch return error.TensorOutOfBounds;
        const end = std.math.add(u64, tensor.byte_offset, tensor.byte_len) catch return error.TensorOutOfBounds;
        if (tensor.byte_offset < data_start or end > shard.file_size) return error.TensorOutOfBounds;
        entries[idx] = .{
            .tensor_idx = @intCast(idx),
            .shard_idx = tensor.shard_idx,
            .offset = tensor.byte_offset,
            .len = tensor.byte_len,
        };
    }

    std.mem.sort(Entry, entries, {}, entryLess);

    // Reject overlapping non-empty tensor spans before building coalesced chunks.
    var prev_nonempty: ?Entry = null;
    for (entries) |cur| {
        if (cur.len == 0) continue;
        if (prev_nonempty) |prev| {
            if (prev.shard_idx == cur.shard_idx and cur.offset < prev.offset + prev.len) {
                return error.OverlappingTensors;
            }
        }
        prev_nonempty = cur;
    }

    var chunks: std.ArrayList(ReadChunk) = .empty;
    errdefer chunks.deinit(a);
    const slices = try a.alloc(TensorSlice, n);
    errdefer a.free(slices);

    var total_read: u64 = 0;
    var total_tensor: u64 = 0;

    // Coalesce non-empty spans first so zero-byte tensors cannot extend chunks or bridge gaps.
    for (entries) |e| {
        if (e.len == 0) continue;
        const end = e.offset + e.len;
        const can_merge = if (chunks.items.len > 0) blk: {
            const cur = &chunks.items[chunks.items.len - 1];
            if (cur.shard_idx != e.shard_idx) break :blk false;
            const cur_end = cur.file_offset + cur.byte_len;
            if (e.offset < cur_end) break :blk false;
            const gap = e.offset - cur_end;
            const new_span = end - cur.file_offset;
            break :blk gap <= cfg.merge_gap_bytes and new_span <= cfg.max_chunk_bytes;
        } else false;

        if (can_merge) {
            const chunk_idx: u32 = @intCast(chunks.items.len - 1);
            const cur = &chunks.items[chunk_idx];
            const new_end = @max(cur.file_offset + cur.byte_len, end);
            const added_read = new_end - (cur.file_offset + cur.byte_len);
            cur.byte_len = new_end - cur.file_offset;
            cur.useful_bytes = std.math.add(u64, cur.useful_bytes, e.len) catch return error.SizeOverflow;
            cur.tensor_count += 1;
            total_read = std.math.add(u64, total_read, added_read) catch return error.SizeOverflow;
            total_tensor = std.math.add(u64, total_tensor, e.len) catch return error.SizeOverflow;
            slices[e.tensor_idx] = .{
                .tensor_idx = e.tensor_idx,
                .shard_idx = e.shard_idx,
                .chunk_idx = chunk_idx,
                .chunk_offset = e.offset - cur.file_offset,
                .byte_len = e.len,
            };
        } else {
            const chunk_idx: u32 = @intCast(chunks.items.len);
            try chunks.append(a, .{
                .shard_idx = e.shard_idx,
                .file_offset = e.offset,
                .byte_len = e.len,
                .useful_bytes = e.len,
                .tensor_count = 1,
            });
            total_read = std.math.add(u64, total_read, e.len) catch return error.SizeOverflow;
            total_tensor = std.math.add(u64, total_tensor, e.len) catch return error.SizeOverflow;
            slices[e.tensor_idx] = .{
                .tensor_idx = e.tensor_idx,
                .shard_idx = e.shard_idx,
                .chunk_idx = chunk_idx,
                .chunk_offset = 0,
                .byte_len = e.len,
            };
        }
    }

    // Attach zero-byte spans to covering chunks without growing byte_len, or emit zero-len chunks.
    const nonempty_chunks = chunks.items.len;
    var ci: usize = 0;
    for (entries) |e| {
        if (e.len != 0) continue;
        while (ci < nonempty_chunks) {
            const c = chunks.items[ci];
            if (c.shard_idx < e.shard_idx or (c.shard_idx == e.shard_idx and c.file_offset + c.byte_len < e.offset)) {
                ci += 1;
            } else break;
        }
        if (ci < nonempty_chunks) {
            const c = &chunks.items[ci];
            if (c.shard_idx == e.shard_idx and e.offset >= c.file_offset and e.offset <= c.file_offset + c.byte_len) {
                c.tensor_count += 1;
                slices[e.tensor_idx] = .{
                    .tensor_idx = e.tensor_idx,
                    .shard_idx = e.shard_idx,
                    .chunk_idx = @intCast(ci),
                    .chunk_offset = e.offset - c.file_offset,
                    .byte_len = 0,
                };
                continue;
            }
        }
        const z_idx: u32 = @intCast(chunks.items.len);
        try chunks.append(a, .{
            .shard_idx = e.shard_idx,
            .file_offset = e.offset,
            .byte_len = 0,
            .useful_bytes = 0,
            .tensor_count = 1,
        });
        slices[e.tensor_idx] = .{
            .tensor_idx = e.tensor_idx,
            .shard_idx = e.shard_idx,
            .chunk_idx = z_idx,
            .chunk_offset = 0,
            .byte_len = 0,
        };
    }

    return .{
        .chunks = try chunks.toOwnedSlice(a),
        .slices = slices,
        .total_read_bytes = total_read,
        .total_tensor_bytes = total_tensor,
    };
}

/// Executes one planned shard read chunk into `dst[0..chunk.byte_len]` from a pinned parent dir.
pub fn readChunk(io: Io, dir: Io.Dir, shard_rel_path: []const u8, chunk: ReadChunk, dst: []u8) !void {
    const len: usize = std.math.cast(usize, chunk.byte_len) orelse return error.SizeOverflow;
    if (dst.len < len) return error.OutputTooSmall;
    const pinned = try vf.openPinnedParent(io, dir, shard_rel_path);
    defer pinned.close(io);
    const st_pre = try pinned.dir.statFile(io, pinned.leaf, .{ .follow_symlinks = false });
    if (st_pre.kind != .file) return error.NotRegularFile;
    if (len == 0) return;
    const file = try pinned.dir.openFile(io, pinned.leaf, .{ .follow_symlinks = false });
    defer file.close(io);
    const st_fd = try file.stat(io);
    if (st_fd.kind != .file) return error.NotRegularFile;
    const got = try file.readPositionalAll(io, dst[0..len], chunk.file_offset);
    if (got != len) return error.UnexpectedEof;
}
