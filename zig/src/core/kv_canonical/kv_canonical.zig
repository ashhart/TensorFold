//! Canonical stored form of KV rows: every read, same chunk or earlier, sees the bits the cache holds.
const std = @import("std");

/// The 16-bit formats a KV row, latent row or indexer key row is stored in.
pub const StoredDtype = enum { bf16, f16 };

/// canonical: every read goes through the cache. raw_same_chunk: the asymmetric read, kept as a negative control.
pub const ReadMode = enum { canonical, raw_same_chunk };

/// Every refusal the package returns; nothing is stored or emitted once one fires.
pub const Error = error{
    NonFiniteQuery,
    NonFiniteKey,
    NonFiniteValue,
    NonFiniteScale,
    NonFiniteScore,
    StoreOverflow,
    InvalidChunkSize,
    InvalidShape,
    InvalidTopK,
    OutOfMemory,
};

/// Why one value has no stored form: NaN or an infinity, or a finite value past the format's largest.
pub const StoreError = error{ NonFinite, Overflow };

/// The canonical stored bits of a finite fp32 value: round to nearest, ties to even, and -0 stored as +0.
pub fn store(dtype: StoredDtype, x: f32) StoreError!u16 {
    if (!std.math.isFinite(x)) return error.NonFinite;
    const h = switch (dtype) {
        .bf16 => try bf16Bits(x),
        .f16 => try f16Bits(x),
    };
    return if (h & 0x7fff == 0) 0 else h;
}

/// The exact fp32 value of stored bits (widening is exact for both formats).
pub fn load(dtype: StoredDtype, h: u16) f32 {
    return switch (dtype) {
        .bf16 => @bitCast(@as(u32, h) << 16),
        .f16 => f16Value(h),
    };
}

/// store then load: the one value any reader of this position may use.
pub fn canonicalize(dtype: StoredDtype, x: f32) StoreError!f32 {
    return load(dtype, try store(dtype, x));
}

/// Whether bits are a stored form `store` can return: finite and not -0.
pub fn isCanonical(dtype: StoredDtype, h: u16) bool {
    const exp_all = switch (dtype) {
        .bf16 => (h & 0x7f80) == 0x7f80,
        .f16 => (h & 0x7c00) == 0x7c00,
    };
    return !exp_all and h != 0x8000;
}

fn bf16Bits(x: f32) StoreError!u16 {
    const u: u32 = @bitCast(x);
    const r = (u +% 0x7fff +% ((u >> 16) & 1)) >> 16;
    if (r & 0x7f80 == 0x7f80) return error.Overflow;
    return @truncate(r);
}

fn f16Bits(x: f32) StoreError!u16 {
    const u: u32 = @bitCast(x);
    const sign: u16 = @truncate((u >> 16) & 0x8000);
    const a = u & 0x7fff_ffff;
    // 65520 is the tie between 65504 (odd mantissa) and 2^16, so it and everything above overflow.
    if (a >= 0x477f_f000) return error.Overflow;
    if (a >= 0x3880_0000) {
        var h: u32 = (a >> 13) - (112 << 10);
        const rem = a & 0x1fff;
        if (rem > 0x1000 or (rem == 0x1000 and h & 1 == 1)) h += 1;
        return sign | @as(u16, @truncate(h));
    }
    if (a <= 0x3300_0000) return sign;
    const e = a >> 23;
    const full = (a & 0x7f_ffff) | 0x80_0000;
    const shift: u5 = @intCast(126 - e);
    var h = full >> shift;
    const rem = full & ((@as(u32, 1) << shift) - 1);
    const half = @as(u32, 1) << (shift - 1);
    if (rem > half or (rem == half and h & 1 == 1)) h += 1;
    return sign | @as(u16, @truncate(h));
}

fn f16Value(h: u16) f32 {
    const sign: u32 = @as(u32, h & 0x8000) << 16;
    const e = (h >> 10) & 0x1f;
    const m: u32 = h & 0x3ff;
    if (e == 0) {
        const mag = @as(f32, @floatFromInt(m)) * 0x1p-24;
        return if (sign != 0) -mag else mag;
    }
    if (e == 0x1f) return @bitCast(sign | 0x7f80_0000 | (m << 13));
    return @bitCast(sign | ((@as(u32, e) + 112) << 23) | (m << 13));
}

/// Store a row or refuse it whole: `err` names the operand, and `dst` is untouched on any refusal.
pub fn storeRow(dtype: StoredDtype, src: []const f32, dst: []u16, err: Error) Error!void {
    if (src.len != dst.len) return error.InvalidShape;
    try checkRow(dtype, src, err);
    for (src, dst) |x, *h| h.* = store(dtype, x) catch unreachable;
}

/// Refuse a row with no stored form, as `storeRow` would, without writing anything.
pub fn checkRow(dtype: StoredDtype, src: []const f32, err: Error) Error!void {
    for (src) |x| _ = store(dtype, x) catch |e| return switch (e) {
        error.NonFinite => err,
        error.Overflow => error.StoreOverflow,
    };
}

/// Refuse a row holding NaN or an infinity (operands that are never stored, such as queries).
pub fn checkFinite(src: []const f32, err: Error) Error!void {
    for (src) |x| if (!std.math.isFinite(x)) return err;
}

/// Checked shape arithmetic: invalid dimensions are refused before allocation or mutation.
pub fn sizeAdd(a: usize, b: usize) Error!usize {
    return std.math.add(usize, a, b) catch error.InvalidShape;
}

pub fn sizeMul(a: usize, b: usize) Error!usize {
    return std.math.mul(usize, a, b) catch error.InvalidShape;
}

/// An element count whose allocation byte extent also fits usize.
pub fn sliceLen(comptime T: type, n: usize) Error!usize {
    _ = try sizeMul(n, @sizeOf(T));
    return n;
}

/// Fixed-width rows of stored bits with a fixed capacity: appends never allocate, so they cannot fail half-way.
pub const RowStore = struct {
    dtype: StoredDtype,
    width: usize,
    capacity: usize,
    rows: usize = 0,
    bits: []u16,

    pub fn init(gpa: std.mem.Allocator, dtype: StoredDtype, width: usize, capacity: usize) Error!RowStore {
        if (width == 0) return error.InvalidShape;
        const n = try sliceLen(u16, try sizeMul(width, capacity));
        return .{ .dtype = dtype, .width = width, .capacity = capacity, .bits = try gpa.alloc(u16, n) };
    }

    pub fn deinit(self: *RowStore, gpa: std.mem.Allocator) void {
        gpa.free(self.bits);
        self.* = undefined;
    }

    /// Store one fp32 row; the caller has already checked it with `checkRow`.
    pub fn appendChecked(self: *RowStore, src: []const f32) void {
        std.debug.assert(self.rows < self.capacity and src.len == self.width);
        const dst = self.bits[self.rows * self.width ..][0..self.width];
        for (src, dst) |x, *h| h.* = store(self.dtype, x) catch unreachable;
        self.rows += 1;
    }

    /// Append rows that are already stored bits (a prefix cache's pages), refusing any non-canonical pattern.
    pub fn appendStored(self: *RowStore, src: []const u16, err: Error) Error!void {
        if (src.len % self.width != 0) return error.InvalidShape;
        const n = src.len / self.width;
        if (n > self.capacity - self.rows) return error.InvalidShape;
        for (src) |h| if (!isCanonical(self.dtype, h)) return err;
        @memcpy(self.bits[self.rows * self.width ..][0..src.len], src);
        self.rows += n;
    }

    /// Drop rows back to `rows`, as a refused chunk must leave the cache as it found it.
    pub fn truncate(self: *RowStore, rows: usize) void {
        std.debug.assert(rows <= self.rows);
        self.rows = rows;
    }

    /// Row i as stored bits.
    pub fn row(self: *const RowStore, i: usize) []const u16 {
        std.debug.assert(i < self.rows);
        return self.bits[i * self.width ..][0..self.width];
    }

    /// Row i read back to fp32: the only read path for a stored position.
    pub fn read(self: *const RowStore, i: usize, out: []f32) void {
        std.debug.assert(out.len == self.width);
        for (self.row(i), out) |h, *x| x.* = load(self.dtype, h);
    }

    /// The first `rows` rows' bits, as a prefix cache keeps them.
    pub fn prefix(self: *const RowStore, rows: usize) []const u16 {
        std.debug.assert(rows <= self.rows);
        return self.bits[0 .. rows * self.width];
    }
};

/// Units in the last place between two fp32 values, on one monotone integer line (0 when bit-identical).
pub fn ulpDistance(a: f32, b: f32) u64 {
    const ka = orderedKey(a);
    const kb = orderedKey(b);
    return @intCast(if (ka > kb) ka - kb else kb - ka);
}

fn orderedKey(x: f32) i64 {
    const u: u32 = @bitCast(x);
    const mag: i64 = @intCast(u & 0x7fff_ffff);
    return if (u >> 31 == 1) -mag - 1 else mag;
}

test "store and load agree on a few fixed values" {
    try std.testing.expectEqual(@as(u16, 0x3f80), try store(.bf16, 1.0));
    try std.testing.expectEqual(@as(u16, 0x3c00), try store(.f16, 1.0));
    try std.testing.expectEqual(@as(f32, 65504), load(.f16, try store(.f16, 65519.99)));
    try std.testing.expectError(error.Overflow, store(.f16, 65520));
    try std.testing.expectEqual(@as(u16, 0), try store(.bf16, -0.0));
    try std.testing.expectEqual(@as(u64, 1), ulpDistance(0.0, std.math.floatTrueMin(f32)));
    try std.testing.expectEqual(@as(u64, 1), ulpDistance(-0.0, 0.0));
}
