//! Paginated Hugging Face tree listing (RFC 8288 Link rel="next"), Range 429-vs-denied probes, and GGUF sizing filter.
const std = @import("std");
const Allocator = std.mem.Allocator;
const Auth = @import("pull_auth.zig").Auth;
const single = @import("pull_file.zig");
const Entry = single.Entry;

/// Hard page limit for Hub tree pagination; hitting a next link past this page fails closed with TreeTruncated.
pub const max_tree_pages: usize = 64;
pub const tree_json_bytes: usize = 16 << 20;
/// Maximum untrusted file size admitted from a Hub tree listing (256 GiB).
pub const max_entry_size: u64 = 256 << 30;

/// Result of a single-byte `Range: bytes=0-0` capability and access probe.
pub const RangeProbe = union(enum) {
    supported,
    whole_file,
    rate_limited: ?u64,
    denied,
    unavailable: std.http.Status,
};

/// Base-model vs excluded auxiliary GGUF byte totals for quant sizing.
pub const QuantSizing = struct {
    base_gguf_bytes: u64 = 0,
    base_gguf_files: usize = 0,
    excluded_aux_bytes: u64 = 0,
    excluded_aux_files: usize = 0,
};

/// Extracts the target URI of the first RFC 8288 `Link` entry whose `rel` parameter contains token `next`.
pub fn parseNextLink(head: std.http.Client.Response.Head) ?[]const u8 {
    var it = head.iterateHeaders();
    while (it.next()) |h| {
        if (!std.ascii.eqlIgnoreCase(h.name, "link")) continue;
        if (parseNextLinkValue(h.value)) |target| return target;
    }
    return null;
}

/// Parses one RFC 8288 `Link` header value and returns the first target URI carrying `rel="next"`.
pub fn parseNextLinkValue(value: []const u8) ?[]const u8 {
    var i: usize = 0;
    while (i < value.len) {
        while (i < value.len and (value[i] == ' ' or value[i] == '\t' or value[i] == ',')) i += 1;
        if (i >= value.len) break;
        if (value[i] != '<') {
            i = skipToNextLinkItem(value, i);
            continue;
        }
        const close = std.mem.indexOfScalarPos(u8, value, i + 1, '>') orelse return null;
        const target = std.mem.trim(u8, value[i + 1 .. close], " \t");
        const item_end = skipToNextLinkItem(value, close + 1);
        if (target.len > 0 and paramsHaveRelNext(value[close + 1 .. item_end])) return target;
        i = if (item_end < value.len and value[item_end] == ',') item_end + 1 else item_end;
    }
    return null;
}

fn skipToNextLinkItem(s: []const u8, start: usize) usize {
    var i = start;
    var in_quotes = false;
    var in_angle = false;
    while (i < s.len) : (i += 1) {
        const ch = s[i];
        if (in_quotes) {
            if (ch == '\\' and i + 1 < s.len) {
                i += 1;
            } else if (ch == '"') {
                in_quotes = false;
            }
            continue;
        }
        if (in_angle) {
            if (ch == '>') in_angle = false;
            continue;
        }
        if (ch == '"') {
            in_quotes = true;
        } else if (ch == '<') {
            in_angle = true;
        } else if (ch == ',') {
            return i;
        }
    }
    return s.len;
}

fn paramsHaveRelNext(params: []const u8) bool {
    var i: usize = 0;
    while (i < params.len) {
        while (i < params.len and (params[i] == ' ' or params[i] == '\t' or params[i] == ';')) i += 1;
        if (i >= params.len) break;
        const key_start = i;
        while (i < params.len and params[i] != '=' and params[i] != ';') i += 1;
        const key = std.mem.trim(u8, params[key_start..i], " \t");
        if (i >= params.len or params[i] == ';') continue;
        i += 1;
        while (i < params.len and (params[i] == ' ' or params[i] == '\t')) i += 1;
        var val: []const u8 = "";
        if (i < params.len and params[i] == '"') {
            i += 1;
            const val_start = i;
            while (i < params.len) : (i += 1) {
                if (params[i] == '\\' and i + 1 < params.len) {
                    i += 1;
                } else if (params[i] == '"') {
                    break;
                }
            }
            val = params[val_start..i];
            if (i < params.len and params[i] == '"') i += 1;
        } else {
            const val_start = i;
            while (i < params.len and params[i] != ';') i += 1;
            val = std.mem.trim(u8, params[val_start..i], " \t");
        }
        if (std.ascii.eqlIgnoreCase(key, "rel") and relTokensContainNext(val)) return true;
    }
    return false;
}

fn relTokensContainNext(rel_value: []const u8) bool {
    var tok = std.mem.tokenizeAny(u8, rel_value, " \t");
    while (tok.next()) |word| {
        if (std.ascii.eqlIgnoreCase(word, "next")) return true;
    }
    return false;
}

/// Resolves a pagination `rel="next"` target against `current` and enforces strict same-origin containment.
pub fn resolveSameOriginNext(a: Allocator, auth: Auth, current: std.Uri, raw_next: []const u8) ![]u8 {
    const trimmed = std.mem.trim(u8, raw_next, " \t");
    if (trimmed.len == 0) return error.HubCrossOriginNext;
    for (trimmed) |ch| if (ch < 0x20 or ch == 0x7f) return error.HubCrossOriginNext;
    if (auth.reflects(trimmed)) return error.HubCredentialRedirect;
    var resolve_buf: [8 << 10]u8 = undefined;
    if (trimmed.len > resolve_buf.len) return error.HubCrossOriginNext;
    @memcpy(resolve_buf[0..trimmed.len], trimmed);
    var slice: []u8 = resolve_buf[0..];
    const resolved = current.resolveInPlace(trimmed.len, &slice) catch return error.HubCrossOriginNext;
    if (!auth.owns(resolved)) return error.HubCrossOriginNext;
    const formatted = try std.fmt.allocPrint(a, "{f}", .{resolved});
    errdefer a.free(formatted);
    if (auth.reflects(formatted)) return error.HubCredentialRedirect;
    return formatted;
}

/// Lists all files in `repo` at `sha`, following same-origin RFC 8288 `Link: rel="next"` links up to `max_tree_pages`.
pub fn listTree(a: Allocator, client: *std.http.Client, auth: Auth, repo: []const u8, sha: []const u8) ![]Entry {
    var entries: std.ArrayList(Entry) = .empty;
    var seen_paths: std.StringHashMapUnmanaged([]const u8) = .empty;
    defer {
        var it = seen_paths.keyIterator();
        while (it.next()) |k| a.free(k.*);
        seen_paths.deinit(a);
    }
    var visited_urls: std.StringHashMapUnmanaged(void) = .empty;
    defer {
        var it = visited_urls.keyIterator();
        while (it.next()) |k| a.free(k.*);
        visited_urls.deinit(a);
    }

    var current_url = try std.fmt.allocPrint(
        a,
        "{s}/api/models/{s}/tree/{s}?recursive=true",
        .{ auth.endpoint, repo, sha },
    );
    defer a.free(current_url);

    var page: usize = 0;
    while (true) : (page += 1) {
        const key_copy = try a.dupe(u8, current_url);
        if (visited_urls.contains(key_copy)) {
            a.free(key_copy);
            return error.TreeTruncated;
        }
        try visited_urls.put(a, key_copy, {});

        const page_res = try fetchTreePage(a, client, auth, current_url);
        defer a.free(page_res.body);
        defer if (page_res.next_url) |n| a.free(n);

        try parseTreePageEntries(a, auth, page_res.body, &entries, &seen_paths);

        const next_url = page_res.next_url orelse break;
        if (page + 1 >= max_tree_pages) return error.TreeTruncated;
        const dup_next = try a.dupe(u8, next_url);
        a.free(current_url);
        current_url = dup_next;
    }

    if (entries.items.len == 0) return error.NoConfig;
    return entries.items;
}

const TreePage = struct { body: []u8, next_url: ?[]u8 };

fn fetchTreePage(a: Allocator, client: *std.http.Client, auth: Auth, url: []const u8) !TreePage {
    const uri = std.Uri.parse(url) catch return error.HubUnreachable;
    var req: std.http.Client.Request = undefined;
    var redirect_buf: [8 << 10]u8 = undefined;
    var response = auth.send(client, &req, .GET, uri, .{}, &redirect_buf) catch |e| switch (e) {
        error.HubDenied, error.HubCredentialRedirect, error.Canceled => return e,
        else => return error.HubUnreachable,
    };
    defer req.deinit();
    if (response.head.status == .too_many_requests) return error.HubRateLimited;
    if (response.head.status != .ok) return error.HubStatus;

    const next_url: ?[]u8 = if (parseNextLink(response.head)) |raw_next|
        try resolveSameOriginNext(a, auth, uri, raw_next)
    else
        null;
    errdefer if (next_url) |n| a.free(n);

    const window: []u8 = if (response.head.content_encoding == .identity)
        &.{}
    else
        try a.alloc(u8, std.compress.flate.max_window_len);
    defer if (window.len > 0) a.free(window);
    var transfer: [64]u8 = undefined;
    var decompress: std.http.Decompress = undefined;
    const reader = response.readerDecompressing(&transfer, &decompress, window);
    const body = try single.readCapped(a, reader, tree_json_bytes);
    return .{ .body = body, .next_url = next_url };
}

fn parseTreePageEntries(
    a: Allocator,
    auth: Auth,
    body: []const u8,
    entries: *std.ArrayList(Entry),
    seen: *std.StringHashMapUnmanaged([]const u8),
) !void {
    var parsed = std.json.parseFromSlice(std.json.Value, a, body, .{}) catch return error.BadHubJson;
    defer parsed.deinit();
    if (parsed.value != .array) return error.BadHubJson;
    for (parsed.value.array.items) |item| {
        if (item != .object) continue;
        const o = item.object;
        const kind = o.get("type") orelse continue;
        if (kind != .string or !std.mem.eql(u8, kind.string, "file")) continue;
        const path_v = o.get("path") orelse continue;
        if (path_v != .string) continue;
        if (auth.reflects(path_v.string)) return error.HubCredentialPath;
        if (!single.validEntryText(path_v.string)) return error.HubUnsafePath;
        const folded = single.foldedPath(a, path_v.string) catch |err| switch (err) {
            error.InvalidUtf8 => return error.HubUnsafePath,
            else => return err,
        };
        if (seen.get(folded)) |prev| {
            a.free(folded);
            if (!std.mem.eql(u8, prev, path_v.string)) return error.HubUnsafePath;
            continue;
        }
        const owned_path = try a.dupe(u8, path_v.string);
        errdefer a.free(folded);
        try seen.put(a, folded, owned_path);
        const size_v = o.get("size") orelse return error.HubMissingSize;
        if (size_v != .integer or size_v.integer < 0) return error.HubMissingSize;
        const size: u64 = @intCast(size_v.integer);
        if (size > max_entry_size) return error.HubOversizeEntry;
        var sha256: ?[32]u8 = null;
        if (o.get("lfs")) |lfs| {
            if (lfs != .null) {
                if (lfs != .object) return error.HubMissingDigest;
                const oid = lfs.object.get("oid") orelse return error.HubMissingDigest;
                if (oid != .string) return error.HubMissingDigest;
                sha256 = lfsDigest(oid.string) orelse return error.HubMissingDigest;
                if (lfs.object.get("size")) |lfs_size| {
                    if (lfs_size != .null) {
                        if (lfs_size != .integer or lfs_size.integer < 0) return error.HubSizeMismatch;
                        if (@as(u64, @intCast(lfs_size.integer)) != size) return error.HubSizeMismatch;
                    }
                }
            }
        }
        var git_sha1: ?[20]u8 = null;
        if (sha256 == null) if (o.get("oid")) |oid| if (oid == .string) {
            git_sha1 = single.parseHex(20, oid.string);
        };
        if (sha256 == null and git_sha1 == null) return error.HubMissingDigest;
        try entries.append(a, .{
            .path = owned_path,
            .size = size,
            .sha256 = sha256,
            .git_sha1 = git_sha1,
        });
    }
}

/// An LFS oid's sha256: the hub's tree sends bare hex, pointer files say "sha256:" first.
pub fn lfsDigest(oid: []const u8) ?[32]u8 {
    return single.parseHex(32, if (std.mem.startsWith(u8, oid, "sha256:")) oid[7..] else oid);
}

fn parseRetryAfter(head: std.http.Client.Response.Head) ?u64 {
    var it = head.iterateHeaders();
    while (it.next()) |h| {
        if (!std.ascii.eqlIgnoreCase(h.name, "retry-after")) continue;
        return std.fmt.parseInt(u64, std.mem.trim(u8, h.value, " \t"), 10) catch null;
    }
    return null;
}

/// Probes `url` with `Range: bytes=0-0`, distinguishing HTTP 429 rate limits from 401/403 gated denials.
pub fn probeRange(client: *std.http.Client, auth: Auth, url: []const u8) !RangeProbe {
    const uri = std.Uri.parse(url) catch return error.BadUrl;
    const headers = [_]std.http.Header{.{ .name = "Range", .value = "bytes=0-0" }};
    var req: std.http.Client.Request = undefined;
    var redirect_buf: [8 << 10]u8 = undefined;
    const response = auth.send(
        client,
        &req,
        .GET,
        uri,
        .{ .extra_headers = &headers, .headers = .{ .accept_encoding = .{ .override = "identity" } } },
        &redirect_buf,
    ) catch |e| switch (e) {
        error.HubDenied => return .denied,
        else => return e,
    };
    defer req.deinit();
    return switch (response.head.status) {
        .partial_content => .supported,
        .ok => .whole_file,
        .too_many_requests => .{ .rate_limited = parseRetryAfter(response.head) },
        .unauthorized, .forbidden => .denied,
        else => |s| .{ .unavailable = s },
    };
}

fn endsWithIgnoreCase(text: []const u8, suffix: []const u8) bool {
    if (text.len < suffix.len) return false;
    return std.ascii.eqlIgnoreCase(text[text.len - suffix.len ..], suffix);
}

fn tokenMatchesAux(tok: []const u8, aux: []const u8) bool {
    if (std.ascii.eqlIgnoreCase(tok, aux)) return true;
    if (std.mem.eql(u8, aux, "dflash") and tok.len > aux.len) {
        if (!std.ascii.eqlIgnoreCase(tok[0..aux.len], aux)) return false;
        for (tok[aux.len..]) |ch| if (!std.ascii.isDigit(ch)) return false;
        return true;
    }
    return false;
}

fn textHasAuxToken(text: []const u8, aux: []const u8) bool {
    var start: usize = 0;
    while (start < text.len) {
        while (start < text.len and !std.ascii.isAlphanumeric(text[start])) start += 1;
        var end = start;
        while (end < text.len and std.ascii.isAlphanumeric(text[end])) end += 1;
        if (end > start and tokenMatchesAux(text[start..end], aux)) return true;
        start = end;
    }
    return false;
}

/// True when `path` is an auxiliary `mmproj`, `mtp`, or `dflash` GGUF excluded from `repo_name`'s base quant sizing.
pub fn isAuxiliaryGguf(repo_name: []const u8, path: []const u8) bool {
    if (!endsWithIgnoreCase(path, ".gguf")) return false;
    const base = std.fs.path.basename(path);
    const stem = base[0 .. base.len - ".gguf".len];
    const aux_roles = [_][]const u8{ "mmproj", "mtp", "dflash" };
    for (aux_roles) |role| {
        if (textHasAuxToken(stem, role) and !textHasAuxToken(repo_name, role)) return true;
    }
    return false;
}

/// Totals base GGUF bytes for quant sizing while tracking excluded auxiliary `mmproj`/`mtp`/`dflash` GGUFs.
pub fn ggufQuantSizing(entries: []const Entry, repo_name: []const u8) QuantSizing {
    var out: QuantSizing = .{};
    for (entries) |e| {
        if (!endsWithIgnoreCase(e.path, ".gguf")) continue;
        if (isAuxiliaryGguf(repo_name, e.path)) {
            out.excluded_aux_bytes +|= e.size;
            out.excluded_aux_files += 1;
        } else {
            out.base_gguf_bytes +|= e.size;
            out.base_gguf_files += 1;
        }
    }
    return out;
}

test "security: tree entries reject oversize files and lfs.size mismatches" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const auth: Auth = .{};
    const sha_hex = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    const cases = [_]struct { body: []const u8, err: anyerror }{
        .{
            .body = try std.fmt.allocPrint(a, "[{{\"type\":\"file\",\"path\":\"big.bin\",\"size\":{d},\"lfs\":{{\"oid\":\"{s}\",\"size\":{d}}}}}]", .{ max_entry_size + 1, sha_hex, max_entry_size + 1 }),
            .err = error.HubOversizeEntry,
        },
        .{
            .body = "[{\"type\":\"file\",\"path\":\"mismatch.bin\",\"size\":1024,\"lfs\":{\"oid\":\"" ++ sha_hex ++ "\",\"size\":2048}}]",
            .err = error.HubSizeMismatch,
        },
        .{
            .body = "[{\"type\":\"file\",\"path\":\"badtype.bin\",\"size\":1024,\"lfs\":{\"oid\":\"" ++ sha_hex ++ "\",\"size\":\"1024\"}}]",
            .err = error.HubSizeMismatch,
        },
    };
    for (cases) |tc| {
        var entries: std.ArrayList(Entry) = .empty;
        var seen: std.StringHashMapUnmanaged([]const u8) = .empty;
        try std.testing.expectError(tc.err, parseTreePageEntries(a, auth, tc.body, &entries, &seen));
    }
    var ok_entries: std.ArrayList(Entry) = .empty;
    var ok_seen: std.StringHashMapUnmanaged([]const u8) = .empty;
    const valid = try std.fmt.allocPrint(a, "[{{\"type\":\"file\",\"path\":\"ok.bin\",\"size\":{d},\"lfs\":{{\"oid\":\"{s}\",\"size\":{d}}}}}]", .{ max_entry_size, sha_hex, max_entry_size });
    try parseTreePageEntries(a, auth, valid, &ok_entries, &ok_seen);
    try std.testing.expectEqual(@as(usize, 1), ok_entries.items.len);
    try std.testing.expectEqual(max_entry_size, ok_entries.items[0].size);
}
