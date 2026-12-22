const std = @import("std");
const fg = @import("genome.zig");
const json_typed = @import("../json_typed.zig");
const Alloc = std.mem.Allocator;
const Str = []const u8;
const version = 1;
pub const cap = 256;

const Candidate = struct {
    key: fg.ShapeKey,
    schedule: fg.Genome,

    fn valid(self: Candidate) bool {
        const k = self.key;
        if (k.k == 0 or k.k % 64 != 0 or k.n > 1 << 24 or k.k > 1 << 24 or k.skip > k.n / 64) return false;
        if (k.cut[0] > k.k / 64 or k.cut[1] > k.k / 64 - k.cut[0]) return false;
        return self.schedule.isValid(k, false) and self.schedule.bitExact(k);
    }
};
const Bundle = struct { schema: u16, entries: []const Candidate, sha256: Str };

fn digest(a: Alloc, items: []const Candidate) ![64]u8 {
    const bytes = try std.json.Stringify.valueAlloc(a, items, .{});
    defer a.free(bytes);
    var sum: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes, &sum, .{});
    return std.fmt.bytesToHex(sum, .lower);
}

fn seen(comptime T: type, entries: []const T, k: fg.ShapeKey) bool {
    for (entries) |e| if (std.meta.eql(e.key, k)) return true;
    return false;
}

pub fn pack(a: Alloc, cache: Str) !Str {
    var items: std.ArrayList(Candidate) = .empty;
    defer items.deinit(a);
    var lines = std.mem.tokenizeScalar(u8, cache, '\n');
    while (lines.next()) |line| {
        const entry = fg.parseCacheLine(line) orelse continue;
        const item = Candidate{ .key = entry.key, .schedule = entry.genome };
        if (!entry.bit_exact or !item.valid() or seen(Candidate, items.items, item.key)) continue;
        if (!std.math.isFinite(entry.baseline_us) or !std.math.isFinite(entry.evolved_us) or
            entry.evolved_us <= 0 or entry.evolved_us >= entry.baseline_us or !(entry.gain_pct > 0 and entry.gain_pct < 100)) continue;
        if (items.items.len == cap) return error.TooManyCandidates;
        try items.append(a, item);
    }
    if (items.items.len == 0) return error.NoWinners;
    const sha = try digest(a, items.items);
    return std.json.Stringify.valueAlloc(a, Bundle{ .entries = items.items, .sha256 = &sha, .schema = version }, .{});
}

// Only the search order travels. Measurements, generated source and installation rights stay local.
pub fn append(a: Alloc, data: Str, out: []fg.CacheEntry, local: usize) !usize {
    if (local > out.len or data.len > 256 << 10) return error.InvalidBundle;
    const parsed = try json_typed.parseFromSlice(Bundle, a, data, .{});
    defer parsed.deinit();
    const p = parsed.value;
    if (p.schema != version or p.entries.len == 0 or p.entries.len > cap) return error.InvalidBundle;
    for (p.entries, 0..) |item, i| {
        if (!item.valid() or seen(Candidate, p.entries[0..i], item.key)) return error.InvalidCandidate;
    }
    if (!std.mem.eql(u8, p.sha256, &try digest(a, p.entries))) return error.BundleDigestMismatch;
    var n = local;
    for (p.entries) |item| {
        if (n == out.len) break;
        if (seen(fg.CacheEntry, out[0..n], item.key)) continue;
        out[n] = .{ .key = item.key, .genome = item.schedule, .suggestion = true, .baseline_us = 0, .evolved_us = 0, .gain_pct = 0, .bit_exact = false };
        n += 1;
    }
    return n;
}

pub fn load(a: Alloc, io: std.Io, path: Str, out: []fg.CacheEntry, local: usize) usize {
    const sidecar = std.fmt.allocPrint(a, "{s}.suggestions", .{path}) catch return local;
    defer a.free(sidecar);
    const bytes = std.Io.Dir.cwd().readFileAlloc(io, sidecar, a, .limited(256 << 10)) catch return local;
    defer a.free(bytes);
    return append(a, bytes, out, local) catch local;
}

pub fn validate(a: Alloc, data: Str) !usize {
    var candidates: [cap]fg.CacheEntry = undefined;
    return append(a, data, &candidates, 0);
}

test "portable profiles carry a candidate, never evidence or a policy, and local entries win" {
    const a = std.testing.allocator;
    var buffer: std.Io.Writer.Allocating = .init(a);
    defer buffer.deinit();
    try fg.writePolicyLine(&buffer.writer, .{ .commit_every = 8, .gain_pct = 43 });
    var entry = fg.CacheEntry{ .key = .{ .n = 4096, .k = 4096 }, .genome = .{ .pf = 0 }, .baseline_us = 100, .evolved_us = 65, .gain_pct = 35, .bit_exact = true };
    try fg.writeCacheLine(&buffer.writer, entry);
    try fg.writeCacheLine(&buffer.writer, entry);
    const bytes = try pack(a, buffer.written());
    defer a.free(bytes);
    for ([_]Str{ "baseline_us", "evolved_us", "gain_pct", "commit_every", "bit_exact", "source" }) |name| try std.testing.expect(std.mem.indexOf(u8, bytes, name) == null);
    var out: [4]fg.CacheEntry = undefined;
    try std.testing.expectEqual(@as(usize, 1), try append(a, bytes, &out, 0));
    try std.testing.expect(!out[0].bit_exact and out[0].gain_pct == 0);
    try std.testing.expect(out[0].suggestion);
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root);
    const path = try std.fs.path.join(a, &.{ root, "shape.myelin" });
    defer a.free(path);
    try tmp.dir.writeFile(io, .{ .sub_path = "shape.myelin.suggestions", .data = bytes });
    try std.testing.expectEqual(@as(usize, 1), load(a, io, path, &out, 0));
    try tmp.dir.writeFile(io, .{ .sub_path = "shape.myelin.suggestions", .data = "{" });
    try std.testing.expectEqual(@as(usize, 0), load(a, io, path, &out, 0));
    entry.genome.pf = 1;
    out[0] = entry;
    try std.testing.expectEqual(@as(usize, 1), try append(a, bytes, &out, 1));
    try std.testing.expectEqualDeep(entry, out[0]);
    const changed = try a.dupe(u8, bytes);
    defer a.free(changed);
    const i = std.mem.indexOf(u8, changed, "4096").?;
    @memcpy(changed[i..][0..4], "8192");
    try std.testing.expectError(error.BundleDigestMismatch, validate(a, changed));
}

test "unverified or slower schedules and changed reductions never travel" {
    const a = std.testing.allocator;
    var buffer: std.Io.Writer.Allocating = .init(a);
    defer buffer.deinit();
    var bad = fg.CacheEntry{ .key = .{ .n = 4096, .k = 4096 }, .genome = .{ .sk_override = 2 }, .baseline_us = 100, .evolved_us = 90, .gain_pct = 10, .bit_exact = true };
    try fg.writeCacheLine(&buffer.writer, bad);
    bad.genome = .{};
    bad.bit_exact = false;
    try fg.writeCacheLine(&buffer.writer, bad);
    bad.bit_exact = true;
    bad.evolved_us = 105;
    try fg.writeCacheLine(&buffer.writer, bad);
    try std.testing.expectError(error.NoWinners, pack(a, buffer.written()));
}
