const std = @import("std");
const peer_mod = @import("peer.zig");

pub const Digest = peer_mod.Digest;

pub const bypass_cache_header = "X-TensorFold-Bypass-Cache";
pub const require_seal_header = "X-TensorFold-Require-Seal";
pub const seal_prefix = "sha256:";
pub const formatted_seal_len = seal_prefix.len + 64;

pub const Header = struct {
    name: []const u8,
    value: []const u8,
};

pub const AuditDirectives = struct {
    bypass_cache: bool = false,
    required_seal: ?Digest = null,
};

pub const ParseError = error{
    InvalidBypassHeader,
    InvalidSealHeader,
    DuplicateBypassHeader,
    DuplicateSealHeader,
};

fn hexNibble(ch: u8) error{InvalidSealHeader}!u8 {
    return switch (ch) {
        '0'...'9' => ch - '0',
        'a'...'f' => ch - 'a' + 10,
        else => error.InvalidSealHeader,
    };
}

fn isOneOf(raw: []const u8, comptime tokens: []const []const u8) bool {
    inline for (tokens) |token| {
        if (std.mem.eql(u8, raw, token)) return true;
    }
    return false;
}

/// Exact lowercase tokens only: no trimming, no case folding, and an empty value fails closed.
pub fn parseBypassCache(raw: []const u8) error{InvalidBypassHeader}!bool {
    if (isOneOf(raw, &.{ "1", "true", "yes" })) return true;
    if (isOneOf(raw, &.{ "0", "false", "no" })) return false;
    return error.InvalidBypassHeader;
}

/// Exact `sha256:` plus 64 lowercase hex digits with no surrounding whitespace; zero seals are refused.
pub fn parseRequireSeal(raw: []const u8) error{InvalidSealHeader}!Digest {
    if (raw.len != formatted_seal_len) return error.InvalidSealHeader;
    if (!std.mem.startsWith(u8, raw, seal_prefix)) return error.InvalidSealHeader;
    const hex = raw[seal_prefix.len..];
    var out: Digest = undefined;
    for (0..out.len) |i| {
        const hi = try hexNibble(hex[i * 2]);
        const lo = try hexNibble(hex[i * 2 + 1]);
        out[i] = (hi << 4) | lo;
    }
    if (!peer_mod.isSealedDigest(out)) return error.InvalidSealHeader;
    return out;
}

pub fn parseOptionalRequireSeal(raw: ?[]const u8) error{InvalidSealHeader}!?Digest {
    const value = raw orelse return null;
    return try parseRequireSeal(value);
}

/// Parses audit headers from an HTTP header slice and fails closed on duplicates or invalid values.
pub fn parseHeaders(headers: []const Header) ParseError!AuditDirectives {
    var result: AuditDirectives = .{};
    var saw_bypass = false;
    var saw_seal = false;

    for (headers) |hdr| {
        if (std.ascii.eqlIgnoreCase(hdr.name, bypass_cache_header)) {
            if (saw_bypass) return error.DuplicateBypassHeader;
            result.bypass_cache = try parseBypassCache(hdr.value);
            saw_bypass = true;
        } else if (std.ascii.eqlIgnoreCase(hdr.name, require_seal_header)) {
            if (saw_seal) return error.DuplicateSealHeader;
            result.required_seal = try parseRequireSeal(hdr.value);
            saw_seal = true;
        }
    }

    return result;
}

pub fn formatSealHeader(digest: Digest) [formatted_seal_len]u8 {
    const alphabet = "0123456789abcdef";
    var out: [formatted_seal_len]u8 = undefined;
    @memcpy(out[0..seal_prefix.len], seal_prefix);
    for (digest, 0..) |byte, i| {
        out[seal_prefix.len + i * 2] = alphabet[byte >> 4];
        out[seal_prefix.len + i * 2 + 1] = alphabet[byte & 0x0f];
    }
    return out;
}
