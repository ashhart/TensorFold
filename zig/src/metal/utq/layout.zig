//! Shader-free Metal `utq.v1` descriptor, scratch, and shard-store buffer sizing shared by launchers and admission.

const std = @import("std");

/// Rows per routed chunk and auxiliary group. Gate and up each need a separate FP32 sum tile.
pub const wide_rows: usize = 16;
pub const dense_rows: usize = 32;
pub const rot_blocks: usize = 4;

/// Bitmask of `pairBit` indices supported by compiled Metal shaders.
pub const supported_pair_mask: u32 = 0x0000_7FFF;

/// Returns true iff `(bpw_x2, cb)` is supported by compiled Metal shaders.
pub fn supportedRateCodebook(comptime utq: type, bpw_x2: u8, cb: utq.CodebookId) bool {
    return utq.luts.core15RateCodebook(bpw_x2, cb);
}

/// Exact C-ABI per-expert descriptor matching `UtqExpertDesc` in `utq_moe.metal`.
pub const ExpertDesc = extern struct {
    word_off: u64,
    bpw_x2: u16,
    shift: u16,
    lut: u32,

    pub fn of(word_off: u64, c: anytype) ExpertDesc {
        return .{ .word_off = word_off, .bpw_x2 = c.bpw_x2, .shift = @intCast(c.cb.shift()), .lut = @intCast(c.cb.offset()) };
    }
};

comptime {
    if (@sizeOf(ExpertDesc) != 16) @compileError("UtqExpertDesc ABI mismatch");
}

pub const Shape = struct { experts: usize, top_k: usize, hidden: usize, inter: usize };

pub fn pad128(v: usize) usize {
    return (v + 127) & ~@as(usize, 127);
}

/// BF16 rotation scratch a wide projection of `rows` rows reads.
pub fn rotBytes(k_pad: usize, rows: usize) !usize {
    return std.math.mul(usize, try std.math.mul(usize, rows, k_pad), 2);
}

/// Byte offsets of the wide path's shared scratch: rotated rows, rotated activations, and the pair grouping.
pub const Scratch = struct {
    x_rot: usize,
    a_rot: usize,
    order: usize,
    chunks: usize,
    grid: usize,
    total: usize,

    pub fn init(s: Shape, rows: usize) !Scratch {
        const pairs = try std.math.mul(usize, rows, s.top_k);
        var at: usize = 0;
        const x_rot = at;
        at = try next(at, try rotBytes(pad128(s.hidden), rows));
        const a_rot = at;
        at = try next(at, try rotBytes(pad128(s.inter), pairs));
        const order = at;
        at = try next(at, try std.math.mul(usize, pairs, 4));
        const chunks = at;
        at = try next(at, try std.math.mul(usize, pairs / wide_rows + s.experts, 16));
        const grid = at;
        return .{ .x_rot = x_rot, .a_rot = a_rot, .order = order, .chunks = chunks, .grid = grid, .total = try next(at, 24) };
    }

    fn next(at: usize, bytes: usize) !usize {
        return (try std.math.add(usize, try std.math.add(usize, at, bytes), 255)) & ~@as(usize, 255);
    }
};

pub fn alignUp16(v: usize) !usize {
    const added = std.math.add(usize, v, 15) catch return error.Overflow;
    return added & ~@as(usize, 15);
}

/// Returns true iff `data_start` aligns to 16 KiB on a compatible host page size for `bufferNoCopy`.
pub fn canZeroCopyMmap(align_16k: usize, data_start: usize, page_size: usize) bool {
    return data_start % align_16k == 0 and page_size != 0 and (align_16k % page_size) == 0;
}

/// Returns true when any trellis tensor slice in an entry is not 4-byte aligned relative to `data_start`.
pub fn entryNeedsRealign(e: anytype) !bool {
    const rw = std.math.sub(u64, e.words_off, e.data_start) catch return error.InvalidDataOffsets;
    const rs = std.math.sub(u64, e.scales_off, e.data_start) catch return error.InvalidDataOffsets;
    const rg = std.math.sub(u64, e.signs_off, e.data_start) catch return error.InvalidDataOffsets;
    return (rw & 3) != 0 or (rs & 3) != 0 or (rg & 3) != 0;
}

/// Checked Metal store buffer upper bound matching `StoreFor.loadPlan` across realigned, buffered, and zero-copy paths.
pub fn planBytes(comptime utq: type, a: std.mem.Allocator, io: std.Io, dir: []const u8, cp: *const utq.plan.CheckpointPlan) !usize {
    var total: usize = utq.luts.canonical_blob.len;
    const root = try std.Io.Dir.cwd().realPathFileAlloc(io, dir, a);
    defer a.free(root);
    const page = std.heap.pageSize();
    const vals = cp.trellis.values();
    for (cp.shards) |rel| {
        var data_start: ?usize = null;
        var needs_realign = false;
        var cursor: usize = 0;
        for (vals) |e| {
            if (e.kind == .embedding or utq.plan.isExcludedNonText(e.prefix) or !std.mem.eql(u8, e.shard_rel, rel)) continue;
            const ds = std.math.cast(usize, e.data_start) orelse return error.Overflow;
            if (data_start) |prev| {
                if (prev != ds) return error.InvalidDataOffsets;
            } else data_start = ds;
            if (try entryNeedsRealign(e)) needs_realign = true;
            cursor = try alignUp16(try std.math.add(usize, cursor, std.math.cast(usize, e.words_bytes) orelse return error.Overflow));
            cursor = try alignUp16(try std.math.add(usize, cursor, std.math.cast(usize, e.scales_bytes) orelse return error.Overflow));
            cursor = try alignUp16(try std.math.add(usize, cursor, std.math.cast(usize, e.signs_bytes) orelse return error.Overflow));
        }
        const ds = data_start orelse continue;
        if (needs_realign) {
            total = try std.math.add(usize, total, @max(cursor, 16));
        } else {
            const path = try utq.paths.resolveContainedRegularFile(a, io, root, dir, rel);
            defer a.free(path);
            const file = try std.Io.Dir.cwd().openFile(io, path, .{});
            defer file.close(io);
            const file_len = std.math.cast(usize, try file.length(io)) orelse return error.Overflow;
            if (ds > file_len) return error.InvalidDataOffsets;
            // Zero-copy mmap wraps the page-rounded full file (which also bounds buffered payload fallback).
            const shard_bytes = if (canZeroCopyMmap(utq.format.align_16k, ds, page))
                std.mem.alignForward(usize, @max(file_len, 1), page)
            else
                @max(file_len - ds, 16);
            total = try std.math.add(usize, total, shard_bytes);
        }
    }
    return total;
}
