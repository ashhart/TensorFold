//! Target-side logit traces: bit-exact baseline vs candidate comparison, and a digest bound to shape and dtype.

const std = @import("std");
const Sha256 = std.crypto.hash.sha2.Sha256;

pub const Digest = [Sha256.digest_length]u8;
pub const digest_format = "tfq.solospec.logits.v1";

pub const Dtype = enum { f32, bf16, f16 };

pub fn dtypeBytes(d: Dtype) u64 {
    return if (d == .f32) 4 else 2;
}

pub fn parseDtype(name: []const u8) ?Dtype {
    return std.meta.stringToEnum(Dtype, name);
}

/// Row-major `rows x vocab` logits; bf16 has no native type, so its raw bit patterns are carried as u16.
pub const Values = union(Dtype) {
    f32: []const f32,
    bf16: []const u16,
    f16: []const f16,

    pub fn len(v: Values) usize {
        return switch (v) {
            inline else => |s| s.len,
        };
    }

    /// The exact bit pattern of element `i`, zero-extended.
    pub fn bits(v: Values, i: usize) u32 {
        return switch (v) {
            .f32 => |s| @bitCast(s[i]),
            .bf16 => |s| s[i],
            .f16 => |s| @as(u16, @bitCast(s[i])),
        };
    }
};

/// One logit row per emitted token, `vocab` wide: the target's own scores at the position that produced it.
pub const Trace = struct {
    rows: u64,
    vocab: u64,
    values: Values,

    pub fn dtype(t: Trace) Dtype {
        return t.values;
    }

    /// Payload bytes, `rows x vocab x dtypeBytes`; null if that does not fit u64.
    pub fn byteLen(t: Trace) ?u64 {
        const n = std.math.mul(u64, t.rows, t.vocab) catch return null;
        return std.math.mul(u64, n, dtypeBytes(t.dtype())) catch null;
    }
};

pub const Error = error{ MissingLogits, LogitDtypeMismatch, LogitShapeMismatch, NanLogit, LogitDivergence };

/// Where `compare` stopped: the flat element index and both bit patterns.
pub const Mismatch = struct {
    index: u64 = 0,
    expected_bits: u32 = 0,
    got_bits: u32 = 0,
};

fn isNan(d: Dtype, b: u32) bool {
    return switch (d) {
        .f32 => b & 0x7fff_ffff > 0x7f80_0000,
        .bf16 => b & 0x7fff > 0x7f80,
        .f16 => b & 0x7fff > 0x7c00,
    };
}

fn shapeHolds(t: Trace, rows: u64, vocab: u64) bool {
    if (t.rows != rows or t.vocab != vocab) return false;
    const n = std.math.mul(u64, rows, vocab) catch return false;
    return t.values.len() == n;
}

/// Both traces present, same dtype, exactly `rows x vocab`, no NaN, and every element's bits equal (+0 is not -0).
pub fn compare(baseline: ?Trace, candidate: ?Trace, rows: u64, vocab: u64, at: *Mismatch) Error!void {
    const base = baseline orelse return error.MissingLogits;
    const cand = candidate orelse return error.MissingLogits;
    if (base.dtype() != cand.dtype()) return error.LogitDtypeMismatch;
    if (!shapeHolds(base, rows, vocab) or !shapeHolds(cand, rows, vocab)) return error.LogitShapeMismatch;
    const d = base.dtype();
    for (0..base.values.len()) |i| {
        const want = base.values.bits(i);
        const got = cand.values.bits(i);
        at.* = .{ .index = i, .expected_bits = want, .got_bits = got };
        if (isNan(d, want) or isNan(d, got)) return error.NanLogit;
        if (want != got) return error.LogitDivergence;
    }
    at.* = .{};
}

/// SHA-256 over the format, dtype name, both shape dims and every element's little-endian bits.
pub fn digest(t: Trace) Digest {
    var h = Sha256.init(.{});
    h.update(digest_format);
    h.update(@tagName(t.dtype()));
    var dims: [17]u8 = undefined;
    dims[0] = 0;
    std.mem.writeInt(u64, dims[1..9], t.rows, .little);
    std.mem.writeInt(u64, dims[9..17], t.vocab, .little);
    h.update(&dims);
    var buf: [256]u8 = undefined;
    var used: usize = 0;
    const width: usize = @intCast(dtypeBytes(t.dtype()));
    for (0..t.values.len()) |i| {
        if (used + width > buf.len) {
            h.update(buf[0..used]);
            used = 0;
        }
        const b = t.values.bits(i);
        if (width == 4) std.mem.writeInt(u32, buf[used..][0..4], b, .little) else {
            std.mem.writeInt(u16, buf[used..][0..2], @intCast(b), .little);
        }
        used += width;
    }
    h.update(buf[0..used]);
    return h.finalResult();
}
