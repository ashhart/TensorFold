//! Tool names a reply wrote, matched to the request's offered tools: exact names, hashed MCP aliases, kept-name lists.
const std = @import("std");
const strip = @import("reply_text.zig").pyStrip;
const Allocator = std.mem.Allocator;

/// A hashed MCP name the model shortened, resolved to the one offered tool it can mean.
pub const ResolvedAlias = struct {
    written: []const u8,
    offered: []const u8,
};

/// Whether `raw` looks like a tool identifier: the unoffered names `TF_PASS_UNOFFERED_TOOLS=1` passes to the client.
pub fn plausibleToolName(raw: []const u8) bool {
    const name = strip(raw);
    if (name.len == 0 or name.len > 128) return false;
    if (!(std.ascii.isAlphabetic(name[0]) or name[0] == '_' or name[0] >= 0x80)) return false;
    for (name[1..]) |b| {
        if (!(std.ascii.isAlphanumeric(b) or b == '_' or b == '.' or b == '-' or b == ':' or b == '/' or b >= 0x80)) return false;
    }
    return true;
}

/// The offered spelling of `raw_written`: the first case-insensitive exact match, else its one hashed MCP alias.
pub fn resolveOfferedSlice(offered_list: []const []const u8, raw_written: []const u8) ?[]const u8 {
    const written = strip(raw_written);
    if (written.len == 0) return null;
    for (offered_list) |offered| {
        if (std.ascii.eqlIgnoreCase(offered, written)) return offered;
    }
    return hashedAlias(offered_list, written);
}

/// Only the hashed MCP alias: null when a name matches an offered tool exactly, which the caller's own lookup keeps.
pub fn mcpAlias(offered_list: []const []const u8, raw_written: []const u8) ?[]const u8 {
    const written = strip(raw_written);
    if (written.len == 0) return null;
    for (offered_list) |offered| {
        if (std.ascii.eqlIgnoreCase(offered, written)) return null;
    }
    return hashedAlias(offered_list, written);
}

fn hashedAlias(offered_list: []const []const u8, written: []const u8) ?[]const u8 {
    if (!std.ascii.startsWithIgnoreCase(written, "mcp__")) return null;
    const w_rest = written[5..];
    if (w_rest.len == 0) return null;
    // a match only when exactly one offered tool fits either tier: a name two tools could mean is never guessed
    var match: ?[]const u8 = null;
    var count: usize = 0;
    for (offered_list) |offered| {
        const m = parseMcpOffered(offered) orelse continue;
        // tier 1: the server's hex hash dropped (one or two underscores before the leaf), or one underscore for two
        const tier1 = (if (m.base) |b| eqlServerLeaf(w_rest, b, "__", m.leaf) or eqlServerLeaf(w_rest, b, "_", m.leaf) else false) or
            eqlServerLeaf(w_rest, m.server, "_", m.leaf);
        // tier 2: a human sub-namespace in place of the hash, the leaf set off by the written name's own ``__``
        const tier2 = if (m.base) |b| subNamespaced(w_rest, b, m.leaf) else false;
        if (tier1 or tier2) {
            match = offered;
            count += 1;
        }
    }
    return if (count == 1) match else null;
}

/// A server hash: hex digits, at least one of them a decimal digit, so a hex-letter word such as ``facade`` is none.
fn isHash(s: []const u8) bool {
    if (s.len < 6 or s.len > 16) return false;
    var digit = false;
    for (s) |b| {
        if (!std.ascii.isHex(b)) return false;
        if (std.ascii.isDigit(b)) digit = true;
    }
    return digit;
}

const McpOffered = struct {
    server: []const u8,
    leaf: []const u8,
    base: ?[]const u8,
};

/// ``mcp__SERVER__LEAF``; `base` is SERVER without a trailing ``_HASH`` (`isHash`), when it has one.
fn parseMcpOffered(offered: []const u8) ?McpOffered {
    if (!std.ascii.startsWithIgnoreCase(offered, "mcp__")) return null;
    const tail = offered[5..];
    const sep = std.mem.indexOf(u8, tail, "__") orelse return null;
    const server = tail[0..sep];
    const leaf = tail[sep + 2 ..];
    if (server.len == 0 or leaf.len == 0) return null;
    var base: ?[]const u8 = null;
    if (std.mem.lastIndexOfScalar(u8, server, '_')) |us| {
        if (us > 0) {
            const suffix = server[us + 1 ..];
            if (isHash(suffix)) base = server[0..us];
        }
    }
    return .{ .server = server, .leaf = leaf, .base = base };
}

fn eqlServerLeaf(w_rest: []const u8, server: []const u8, sep: []const u8, leaf: []const u8) bool {
    if (w_rest.len != server.len + sep.len + leaf.len) return false;
    return std.ascii.eqlIgnoreCase(w_rest[0..server.len], server) and
        std.mem.eql(u8, w_rest[server.len .. server.len + sep.len], sep) and
        std.ascii.eqlIgnoreCase(w_rest[server.len + sep.len ..], leaf);
}

/// ``BASE_SUB__LEAF``: the written server (up to its first ``__``) is BASE, ``_`` and a SUB, and its leaf is LEAF.
fn subNamespaced(w_rest: []const u8, base: []const u8, leaf: []const u8) bool {
    const sep = std.mem.indexOf(u8, w_rest, "__") orelse return false;
    const server = w_rest[0..sep];
    if (!std.ascii.eqlIgnoreCase(w_rest[sep + 2 ..], leaf)) return false;
    return server.len > base.len + 1 and std.ascii.startsWithIgnoreCase(server, base) and server[base.len] == '_';
}

/// Keeps one resolved alias: once, eight at most.
pub fn keepAlias(a: Allocator, aliases: *std.ArrayList(ResolvedAlias), written: []const u8, offered: []const u8) Allocator.Error!void {
    if (written.len == 0 or aliases.items.len >= 8) return;
    for (aliases.items) |item| if (std.mem.eql(u8, item.written, written) and std.mem.eql(u8, item.offered, offered)) return;
    try aliases.append(a, .{ .written = written, .offered = offered });
}

/// Keeps one unoffered name as the model wrote it: once, eight names at most, 64 UTF-8 bytes each.
pub fn keepName(a: Allocator, names: *std.ArrayList([]const u8), raw: []const u8) Allocator.Error!void {
    var end = @min(raw.len, 64);
    while (end > 0 and end < raw.len and (raw[end] & 0xc0) == 0x80) end -= 1;
    const name = raw[0..end];
    if (name.len == 0 or names.items.len >= 8) return;
    for (names.items) |kept| if (std.mem.eql(u8, kept, name)) return;
    try names.append(a, name);
}
