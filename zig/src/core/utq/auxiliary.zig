//! CPU group-64 reader for UTQ auxiliary weights. All offsets include the safetensors header.

const std = @import("std");

pub const Kind = enum { int8_gs64, nf4_ple_gs64, nf4_mtp_gs64 };

// Canonical NF4_LUT_F32 from the UTQ auxiliary extensions specification, section 2.2.
const nf4 = [_]f32{
    -1.0,                 -0.6961928009986877,  -0.5250730514526367,  -0.39491748809814453,
    -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0,
    0.07958029955625534,  0.16093020141124725,  0.24611230194568634,  0.33791524171829224,
    0.44070982933044434,  0.5626170039176941,   0.7229568362236023,   1.0,
};

pub fn decodeGroup(kind: Kind, codes: []const u8, scale_le: *const [2]u8, out: *[64]f32) !void {
    if (codes.len != groupBytes(kind)) return error.InvalidAuxShape;
    const half: f16 = @bitCast(std.mem.readInt(u16, scale_le, .little));
    const scale: f32 = half;
    if (!std.math.isFinite(scale)) return error.InvalidAuxScale;
    if (kind == .int8_gs64) {
        for (codes, out) |code, *dest| dest.* = @as(f32, @floatFromInt(@as(i8, @bitCast(code)))) * scale;
    } else {
        for (codes, 0..) |code, j| {
            out[2 * j] = nf4[code & 15] * scale;
            out[2 * j + 1] = nf4[code >> 4] * scale;
        }
    }
}

fn groupBytes(kind: Kind) usize {
    return if (kind == .int8_gs64) 64 else 32;
}

/// Callers must keep the checkpoint immutable for the lifetime of the plan.
pub const FileId = struct {
    inode: std.Io.File.INode,
    size: u64,

    fn check(self: FileId, io: std.Io, file: std.Io.File) !void {
        const st = try file.stat(io);
        if (st.size < self.size) return error.TruncatedAuxTensor;
        if (st.size != self.size or st.inode != self.inode) return error.WrongAuxShard;
    }
};

pub const Tensor = struct {
    weight_id: FileId,
    scale_id: FileId,
    kind: Kind,
    weight_shard: []const u8,
    scale_shard: []const u8,
    weight_offset: u64,
    scale_offset: u64,
    planes: usize,
    rows: usize,
    groups_per_row: usize,

    /// Read one group from the indexed files. Only verify_hashes checks payload integrity.
    pub fn readGroup(
        self: Tensor,
        io: std.Io,
        weights: std.Io.File,
        scales: std.Io.File,
        plane: usize,
        row: usize,
        group: usize,
        out: *[64]f32,
    ) !void {
        if (plane >= self.planes or row >= self.rows or group >= self.groups_per_row) return error.InvalidAuxIndex;
        try self.weight_id.check(io, weights);
        try self.scale_id.check(io, scales);
        // All three extents are covered by the validated shard spans.
        const idx = (plane * self.rows + row) * self.groups_per_row + group;
        var buf: [64]u8 = undefined;
        const codes = buf[0..groupBytes(self.kind)];
        var scale: [2]u8 = undefined;
        if (try weights.readPositionalAll(io, codes, self.weight_offset + idx * codes.len) != codes.len)
            return error.TruncatedAuxTensor;
        if (try scales.readPositionalAll(io, &scale, self.scale_offset + idx * 2) != 2)
            return error.TruncatedAuxTensor;
        try decodeGroup(self.kind, codes, &scale, out);
    }
};

/// Shard names and tensor keys are owned by this index, independently of the temporary JSON arenas.
pub const Index = struct {
    arena: std.heap.ArenaAllocator,
    tensors: std.StringHashMapUnmanaged(Tensor) = .empty,

    pub fn deinit(self: *Index) void {
        self.arena.deinit();
        self.* = undefined;
    }
};
