//! Scrub publication text before quoting and rendering, including paths and credentials unrelated to active keys.
const std = @import("std");
const types = @import("bench_types.zig");
const Allocator = std.mem.Allocator;

pub fn redactModelOrPathValue(raw: []const u8) []const u8 {
    for ([_][]const u8{ "/", "~/", "./", "../" }) |prefix| {
        if (std.mem.startsWith(u8, raw, prefix)) return "<local-path>";
    }
    if (std.mem.indexOfScalar(u8, raw, '\\') != null) return "<local-path>";
    if (raw.len >= 3 and std.ascii.isAlphabetic(raw[0]) and raw[1] == ':' and raw[2] == '/')
        return "<local-path>";
    const slashes = std.mem.count(u8, raw, "/");
    if (slashes > 0 and (slashes > 1 or std.mem.indexOfAny(u8, raw, " \t'") != null or checkpointSuffix(raw)))
        return "<local-path>";
    return raw;
}

fn checkpointSuffix(value: []const u8) bool {
    for ([_][]const u8{ ".gguf", ".safetensors", ".bin" }) |suffix| {
        if (std.ascii.endsWithIgnoreCase(value, suffix)) return true;
    }
    return false;
}

pub fn text(a: Allocator, raw: []const u8, secrets: []const []const u8) Allocator.Error![]u8 {
    const active = try types.scrubSecrets(a, raw, secrets);
    defer a.free(active);
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    var i: usize = 0;
    while (i < active.len) {
        if (urlPrefix(active[i..])) |prefix| {
            const end = urlEnd(active, i);
            const url = active[i..end];
            const authority_end = std.mem.indexOfAnyPos(u8, url, prefix, "/?#") orelse url.len;
            const authority = url[prefix..authority_end];
            const user_end = if (std.mem.lastIndexOfScalar(u8, authority, '@')) |at| at + 1 else 0;
            const path_end = std.mem.indexOfAnyPos(u8, url, authority_end, "?#") orelse url.len;
            try out.appendSlice(a, url[0..prefix]);
            try out.appendSlice(a, authority[user_end..]);
            const path = url[authority_end..path_end];
            try out.appendSlice(a, if (localUrlPath(path)) "/<local-path>" else path);
            i = end;
            continue;
        }
        if (active[i] == '?') {
            try out.appendSlice(a, "<redacted-query>");
            i = wordEnd(active, i);
            continue;
        }
        if (sensitiveEnd(active, i)) |end| {
            try out.appendSlice(a, "<redacted>");
            i = end;
            continue;
        }
        if (localPath(active, i)) {
            try out.appendSlice(a, "<local-path>");
            i = localPathEnd(active, i);
            continue;
        }
        try out.append(a, active[i]);
        i += 1;
    }
    return out.toOwnedSlice(a);
}

fn urlPrefix(value: []const u8) ?usize {
    for ([_][]const u8{ "http://", "https://" }) |prefix| {
        if (value.len >= prefix.len and std.ascii.eqlIgnoreCase(value[0..prefix.len], prefix)) return prefix.len;
    }
    return null;
}

fn wordEnd(value: []const u8, start: usize) usize {
    var at = start;
    while (at < value.len and !std.ascii.isWhitespace(value[at]) and std.mem.indexOfScalar(u8, "\"'`<>{}[],;", value[at]) == null) : (at += 1) {}
    return @max(start + 1, at);
}

fn localPath(value: []const u8, at: usize) bool {
    const boundary = at == 0 or !std.ascii.isAlphanumeric(value[at - 1]);
    if (!boundary) return false;
    if (value[at] == '/' and at + 1 < value.len and value[at + 1] != '/') return true;
    if (value[at] == '\\' and at + 1 < value.len and value[at + 1] == '\\') return true;
    return at + 2 < value.len and std.ascii.isAlphabetic(value[at]) and value[at + 1] == ':' and
        (value[at + 2] == '\\' or value[at + 2] == '/');
}

fn sensitiveEnd(value: []const u8, start: usize) ?usize {
    if (start > 0 and (std.ascii.isAlphanumeric(value[start - 1]) or value[start - 1] == '_')) return null;
    for ([_][]const u8{ "Authorization", "Bearer", "api_key", "api-key", "access_token", "token" }) |name| {
        const end = start + name.len;
        if (end >= value.len or !std.ascii.eqlIgnoreCase(value[start..end], name)) continue;
        if (!std.ascii.isWhitespace(value[end]) and std.mem.indexOfScalar(u8, "\"':=", value[end]) == null) continue;
        var at = end;
        while (at < value.len and (std.ascii.isWhitespace(value[at]) or value[at] == '"' or value[at] == '\'')) : (at += 1) {}
        const bearer = std.ascii.eqlIgnoreCase(name, "Bearer");
        const authorization = std.ascii.eqlIgnoreCase(name, "Authorization");
        if (at < value.len and (value[at] == ':' or value[at] == '=')) {
            at += 1;
        } else if (!bearer and !authorization) continue;
        while (at < value.len and std.ascii.isWhitespace(value[at])) : (at += 1) {}
        if (at == value.len) return at;
        if (authorization) {
            while (at < value.len and value[at] != '\n' and value[at] != '\r' and value[at] != ',') : (at += 1) {}
            return at;
        }
        if (value[at] == '"' or value[at] == '\'') {
            const quote = value[at];
            at += 1;
            while (at < value.len and value[at] != quote) : (at += 1) {}
            return @min(value.len, at + 1);
        }
        return wordEnd(value, at);
    }
    return null;
}

pub fn scrub(comptime T: type, a: Allocator, value: T, secrets: []const []const u8) Allocator.Error!T {
    switch (@typeInfo(T)) {
        .optional => |optional| return if (value) |present| try scrub(optional.child, a, present, secrets) else null,
        .pointer => |pointer| if (pointer.size == .slice) {
            if (pointer.child == u8) return text(a, value, secrets);
            const copy = try a.alloc(pointer.child, value.len);
            for (value, copy) |item, *to| to.* = try scrub(pointer.child, a, item, secrets);
            return copy;
        },
        .@"struct" => |structure| {
            var copy = value;
            if (T == types.TargetInfo) copy.model = redactModelOrPathValue(copy.model);
            inline for (structure.field_names) |name| @field(copy, name) = try scrub(@FieldType(T, name), a, @field(copy, name), secrets);
            return copy;
        },
        else => {},
    }
    return value;
}

fn urlEnd(value: []const u8, start: usize) usize {
    var at = start;
    while (at < value.len and !std.ascii.isWhitespace(value[at]) and std.mem.indexOfScalar(u8, "\"`<>{}", value[at]) == null) : (at += 1) {}
    return at;
}

fn localUrlPath(path: []const u8) bool {
    if (path.len < 2 or path[0] != '/') return false;
    const end = std.mem.indexOfScalarPos(u8, path, 1, '/') orelse path.len;
    for ([_][]const u8{ "Users", "home", "models", "root", "tmp", "private", "Volumes" }) |root| {
        if (std.mem.eql(u8, path[1..end], root)) return true;
    }
    return false;
}

fn localPathEnd(value: []const u8, start: usize) usize {
    if (start > 0 and std.mem.indexOfScalar(u8, "\"`", value[start - 1]) != null) {
        const quote = value[start - 1];
        var at = start;
        while (at < value.len and value[at] != quote and value[at] != '\n' and value[at] != '\r') : (at += 1) {}
        return at;
    }
    var at = start;
    var end = start;
    while (at < value.len and !pathDelimiter(value[at])) {
        const word_start = at;
        if (word_start != start and (localPath(value, word_start) or urlPrefix(value[word_start..]) != null)) break;
        while (at < value.len and !pathDelimiter(value[at]) and !std.ascii.isWhitespace(value[at])) : (at += 1) {}
        const word = value[word_start..at];
        const complete = checkpointSuffix(std.mem.trim(u8, word, "'"));
        if (word_start == start or std.mem.indexOfAny(u8, word, "/\\") != null or complete) end = at;
        while (at < value.len and !pathDelimiter(value[at]) and std.ascii.isWhitespace(value[at])) : (at += 1) {}
    }
    return @max(start + 1, end);
}

fn pathDelimiter(byte: u8) bool {
    return std.mem.indexOfScalar(u8, "\n\r\"`;,()[]{}<>", byte) != null;
}
