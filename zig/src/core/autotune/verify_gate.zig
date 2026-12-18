//! The exactness seal: SHA-256 over token ids and raw IEEE-754 logit bits, compared fail-closed.

const std = @import("std");
const Sha256 = std.crypto.hash.sha2.Sha256;
const knobs = @import("knobs.zig");

pub const Digest = [Sha256.digest_length]u8;

pub const LogitFormat = enum(u8) { f32, bf16 };

/// Logits as their exact storage words: f32 bit patterns or bf16 halves, never converted.
pub const Logits = union(LogitFormat) {
    f32: []const u32,
    bf16: []const u16,

    pub fn fromFloats(values: []const f32) Logits {
        return .{ .f32 = @ptrCast(values) };
    }

    pub fn len(self: Logits) usize {
        return switch (self) {
            inline else => |words| words.len,
        };
    }
};

/// What a reference run produced, by digest; two receipts match only if every token and logit bit does.
pub const ExactnessReceipt = struct {
    format: LogitFormat,
    token_count: u64,
    logit_count: u64,
    token_digest: Digest,
    logit_digest: Digest,

    /// One digest over the whole receipt, the form a profile stores and compares.
    pub fn seal(self: ExactnessReceipt) Digest {
        var h = Sha256.init(.{});
        h.update("tensorfold.autotune.receipt.v1");
        h.update(&[_]u8{@backingInt(self.format)});
        putCount(&h, self.token_count);
        putCount(&h, self.logit_count);
        h.update(&self.token_digest);
        h.update(&self.logit_digest);
        return h.finalResult();
    }

    pub fn eql(a: ExactnessReceipt, b: ExactnessReceipt) bool {
        return std.meta.eql(a, b);
    }
};

pub const ExactnessVerdict = enum {
    exact,
    token_mismatch,
    logit_bit_mismatch,
    non_finite,

    /// Every verdict but `.exact` bars the candidate from this profile for good.
    pub fn blacklists(self: ExactnessVerdict) bool {
        return self != .exact;
    }
};

/// The permanent record that a candidate once broke exactness on a profile.
pub const BlacklistMarker = struct {
    id: knobs.CandidateId,
    verdict: ExactnessVerdict,
};

pub fn markerFor(id: knobs.CandidateId, verdict: ExactnessVerdict) ?BlacklistMarker {
    if (!verdict.blacklists()) return null;
    return .{ .id = id, .verdict = verdict };
}

/// A NaN or infinity in either format: exponent bits all set.
pub fn hasNonFinite(logits: Logits) bool {
    switch (logits) {
        .f32 => |words| for (words) |w| if (w & 0x7f80_0000 == 0x7f80_0000) return true,
        .bf16 => |words| for (words) |w| if (w & 0x7f80 == 0x7f80) return true,
    }
    return false;
}

pub const chunk_words: usize = 256;

pub const Interrupt = struct {
    ptr: *anyopaque,
    requested: *const fn (*anyopaque) bool,

    fn check(self: ?Interrupt) error{Cancelled}!void {
        if (self) |c| if (c.requested(c.ptr)) return error.Cancelled;
    }
};

pub fn tokenDigest(tokens: []const u32) Digest {
    return tokenDigestInterruptible(tokens, null) catch unreachable;
}

fn tokenDigestInterruptible(tokens: []const u32, interrupt: ?Interrupt) error{Cancelled}!Digest {
    var h = Sha256.init(.{});
    h.update("tensorfold.autotune.tokens.v1");
    putCount(&h, tokens.len);
    try putWords(u32, &h, tokens, interrupt);
    return h.finalResult();
}

pub fn logitDigest(logits: Logits) Digest {
    return logitDigestInterruptible(logits, null) catch unreachable;
}

fn logitDigestInterruptible(logits: Logits, interrupt: ?Interrupt) error{Cancelled}!Digest {
    var h = Sha256.init(.{});
    h.update("tensorfold.autotune.logits.v1");
    h.update(&[_]u8{@backingInt(std.meta.activeTag(logits))});
    putCount(&h, logits.len());
    switch (logits) {
        .f32 => |words| try putWords(u32, &h, words, interrupt),
        .bf16 => |words| try putWords(u16, &h, words, interrupt),
    }
    return h.finalResult();
}

/// Seal a reference run; a NaN or infinity anywhere refuses the whole reference.
pub fn seal(tokens: []const u32, logits: Logits) error{NonFinite}!ExactnessReceipt {
    if (hasNonFinite(logits)) return error.NonFinite;
    return .{
        .format = std.meta.activeTag(logits),
        .token_count = tokens.len,
        .logit_count = logits.len(),
        .token_digest = tokenDigest(tokens),
        .logit_digest = logitDigest(logits),
    };
}

/// Scan and hash at most 256 words between cancellation checks; output stays borrowed until this returns.
pub fn sealInterruptible(
    tokens: []const u32,
    logits: Logits,
    interrupt: Interrupt,
) error{ NonFinite, Cancelled }!ExactnessReceipt {
    switch (logits) {
        inline else => |words| {
            var at: usize = 0;
            while (at < words.len) {
                try Interrupt.check(interrupt);
                const end = at + @min(chunk_words, words.len - at);
                if (hasNonFinite(switch (logits) {
                    .f32 => .{ .f32 = logits.f32[at..end] },
                    .bf16 => .{ .bf16 = logits.bf16[at..end] },
                })) return error.NonFinite;
                at = end;
            }
        },
    }
    const result: ExactnessReceipt = .{
        .format = std.meta.activeTag(logits),
        .token_count = tokens.len,
        .logit_count = logits.len(),
        .token_digest = try tokenDigestInterruptible(tokens, interrupt),
        .logit_digest = try logitDigestInterruptible(logits, interrupt),
    };
    try Interrupt.check(interrupt);
    return result;
}

pub fn receiptVerdict(ref: ExactnessReceipt, candidate: ExactnessReceipt) ExactnessVerdict {
    if (ref.token_count != candidate.token_count or
        !std.mem.eql(u8, &ref.token_digest, &candidate.token_digest)) return .token_mismatch;
    if (ref.format != candidate.format or ref.logit_count != candidate.logit_count or
        !std.mem.eql(u8, &ref.logit_digest, &candidate.logit_digest)) return .logit_bit_mismatch;
    return .exact;
}

/// Fail closed: non-finite first, then any token difference, then any logit bit (one ULP or a zero's sign).
pub fn verifyCandidate(ref: ExactnessReceipt, tokens: []const u32, logits: Logits) ExactnessVerdict {
    if (hasNonFinite(logits)) return .non_finite;
    if (tokens.len != ref.token_count) return .token_mismatch;
    if (!std.mem.eql(u8, &tokenDigest(tokens), &ref.token_digest)) return .token_mismatch;
    if (std.meta.activeTag(logits) != ref.format or logits.len() != ref.logit_count) return .logit_bit_mismatch;
    if (!std.mem.eql(u8, &logitDigest(logits), &ref.logit_digest)) return .logit_bit_mismatch;
    return .exact;
}

fn putCount(h: *Sha256, n: u64) void {
    var b: [8]u8 = undefined;
    std.mem.writeInt(u64, &b, n, .little);
    h.update(&b);
}

/// Hash words little-endian in fixed chunks, so the digest is the same on every host byte order.
fn putWords(comptime T: type, h: *Sha256, words: []const T, interrupt: ?Interrupt) error{Cancelled}!void {
    var buf: [chunk_words * @sizeOf(T)]u8 = undefined;
    var at: usize = 0;
    while (at < words.len) {
        try Interrupt.check(interrupt);
        const n: usize = @min(chunk_words, words.len - at);
        for (words[at..][0..n], 0..) |w, i| std.mem.writeInt(T, buf[i * @sizeOf(T) ..][0..@sizeOf(T)], w, .little);
        h.update(buf[0 .. n * @sizeOf(T)]);
        at += n;
    }
}
