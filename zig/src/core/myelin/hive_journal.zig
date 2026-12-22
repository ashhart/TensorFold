//! Pure-Zig Myelin Hive durable atomic state snapshots and hash-chained receipt journal.
const std = @import("std");
const builtin = @import("builtin");
const Io = std.Io;
const Allocator = std.mem.Allocator;
const Sha256 = std.crypto.hash.sha2.Sha256;

pub const schema = "myelin.hive.state.v1";
pub const snapshot_name = "myelin-hive-state.json";
pub const journal_name = "myelin-hive-journal.jsonl";
pub const max_snapshot_bytes: usize = 512 * 1024;
pub const max_journal_bytes: usize = 2 * 1024 * 1024;
pub const max_entries: usize = 4096;
pub const max_genomes: usize = 256;
pub const max_genome_id: usize = 64;
pub const max_detail: usize = 160;
pub const genesis_hash: [64]u8 = @splat('0');

pub const Action = enum { enable, disable, sync, verify_pass, verify_reject, publish, rollback, quarantine };

pub const GenomeSummary = struct { genome_id: []const u8 = "", chip_norm: []const u8 = "", arch: []const u8 = "", gain_pct: f64 = 0, bit_exact: bool = false, bundle_sha256: []const u8 = "", votes_up: u32 = 0, votes_down: u32 = 0, status: []const u8 = "" };
pub const Snapshot = struct { enabled: bool = false, publish: bool = false, verify: bool = false, registry_url: []const u8 = "", idle_cadence_s: u32 = 30, thermal_budget_ms_per_min: u32 = 1500, genomes: []const GenomeSummary = &.{} };
pub const SnapshotDoc = struct {
    arena: std.heap.ArenaAllocator,
    state: Snapshot = .{},
    pub fn deinit(self: *SnapshotDoc) void {
        self.arena.deinit();
    }
};
pub const AppendInput = struct { ts_ms: i64, action: Action, genome_id: []const u8, bit_exact: bool = false, gain_pct: f64 = 0, detail: []const u8 = "" };
pub const Appended = struct { seq: u64, prev_hash: [64]u8, entry_hash: [64]u8 };
pub const JournalEntry = struct { seq: u64, ts_ms: i64, action: Action, genome_id: []const u8, bit_exact: bool, gain_pct: f64, prev_hash: [64]u8, entry_hash: [64]u8, detail: []const u8 };
pub const ChainFailure = enum { none, corrupt_line, invalid_entry, sequence_gap, bad_prev_hash, bad_entry_hash, truncated_tail, oversized_file, too_many_entries };
pub const ChainReport = struct { valid: bool = true, count: usize = 0, last_seq: u64 = 0, last_hash: [64]u8 = genesis_hash, fail_seq: u64 = 0, fail_reason: ChainFailure = .none };

const WireDoc = struct { schema: []const u8, snapshot_sha256: []const u8, enabled: bool, publish: bool, verify: bool, registry_url: []const u8, idle_cadence_s: u32, thermal_budget_ms_per_min: u32, genomes: []const GenomeSummary };
const WireEntry = struct { seq: u64, ts_ms: i64, action: []const u8, genome_id: []const u8, bit_exact: bool, gain_pct: f64, prev_hash: []const u8, entry_hash: []const u8, detail: []const u8 };

const Parts = struct { dir: []const u8, base: []const u8 };
fn splitPath(path: []const u8) Parts {
    return .{ .dir = std.fs.path.dirname(path) orelse ".", .base = std.fs.path.basename(path) };
}
fn validatePath(path: []const u8) !void {
    if (path.len == 0 or path.len > 1024) return error.UnsafePath;
    for (path) |c| if (c == 0) return error.UnsafePath;
    if (path[path.len - 1] == '/' or path[path.len - 1] == '\\') return error.UnsafePath;
    var it = std.mem.tokenizeAny(u8, path, "/\\");
    while (it.next()) |comp| if (std.mem.eql(u8, comp, "..")) return error.UnsafePath;
}
fn secretPermissions() Io.File.Permissions {
    if (comptime builtin.os.tag == .windows) return .default_file;
    return Io.File.Permissions.fromMode(0o600);
}
fn rejectSymlink(dir: Io.Dir, io: Io, base: []const u8) !void {
    const st = dir.statFile(io, base, .{ .follow_symlinks = false }) catch |e| switch (e) {
        error.FileNotFound => return,
        else => return e,
    };
    if (st.kind == .sym_link) return error.SymlinkRejected;
    if (st.kind != .file) return error.UnsafePath;
}
fn constantTimeEql(a: []const u8, b: []const u8) bool {
    if (a.len != b.len) return false;
    var diff: u8 = 0;
    for (a, b) |x, y| diff |= x ^ y;
    return diff == 0;
}
fn normZero(x: f64) f64 {
    return if (x == 0) 0.0 else x;
}
fn writeAtomic(io: Io, path: []const u8, bytes: []const u8) !void {
    try validatePath(path);
    const parts = splitPath(path);
    var dir = try Io.Dir.cwd().openDir(io, parts.dir, .{});
    defer dir.close(io);
    try rejectSymlink(dir, io, parts.base);
    var attempt: usize = 0;
    while (attempt < 8) : (attempt += 1) {
        var rnd: [8]u8 = undefined;
        io.random(&rnd);
        const hex = std.fmt.bytesToHex(rnd, .lower);
        var tmp_buf: [48]u8 = undefined;
        const tmp = std.fmt.bufPrint(&tmp_buf, ".myelin-hive-{s}", .{&hex}) catch unreachable;
        const file = dir.createFile(io, tmp, .{ .exclusive = true, .truncate = false, .permissions = secretPermissions() }) catch |e| switch (e) {
            error.PathAlreadyExists => continue,
            else => return e,
        };
        var renamed = false;
        defer if (!renamed) dir.deleteFile(io, tmp) catch {};
        {
            defer file.close(io);
            try file.writeStreamingAll(io, bytes);
            try file.sync(io);
        }
        try dir.rename(tmp, dir, parts.base, io);
        renamed = true;
        return;
    }
    return error.TempNameExhausted;
}
fn lowerHex(s: []const u8) bool {
    for (s) |c| if (!((c >= '0' and c <= '9') or (c >= 'a' and c <= 'f'))) return false;
    return true;
}
fn validGenomeId(s: []const u8) bool {
    if (s.len > max_genome_id) return false;
    for (s) |c| if (!(std.ascii.isAlphanumeric(c) or c == '_' or c == '-')) return false;
    return true;
}
fn validToken(s: []const u8, max: usize, allow_empty: bool) bool {
    if (s.len > max or (!allow_empty and s.len == 0)) return false;
    for (s) |c| if (!(std.ascii.isAlphanumeric(c) or c == '.' or c == '_' or c == '+' or c == '-')) return false;
    return true;
}
fn validStatus(s: []const u8) bool {
    if (s.len == 0 or s.len > 32) return false;
    for (s) |c| if (!(std.ascii.isAlphanumeric(c) or c == '_' or c == '-')) return false;
    return true;
}
fn validGain(x: f64) bool {
    return std.math.isFinite(x) and x >= -10_000 and x <= 10_000;
}
fn validPort(p: []const u8) bool {
    if (p.len == 0 or p.len > 5) return false;
    for (p) |c| if (!std.ascii.isDigit(c)) return false;
    const n = std.fmt.parseInt(u32, p, 10) catch return false;
    return n >= 1 and n <= 65_535;
}
/// Accepts HTTPS or localhost HTTP without credentials, traversal, query or control bytes.
fn validRegistryUrl(url: []const u8) bool {
    if (url.len == 0 or url.len > 512) return false;
    for (url) |c| if (c <= 0x20 or c >= 0x7f or c == 0x40 or c == '\\' or c == '%' or c == '?' or c == '#') return false;
    if (std.mem.indexOf(u8, url, "..") != null) return false;
    var rest: []const u8 = undefined;
    var secure = false;
    if (url.len >= 8 and std.ascii.eqlIgnoreCase(url[0..8], "https://")) {
        rest = url[8..];
        secure = true;
    } else if (url.len >= 7 and std.ascii.eqlIgnoreCase(url[0..7], "http://")) {
        rest = url[7..];
    } else return false;
    if (rest.len == 0) return false;
    const slash = std.mem.indexOfScalar(u8, rest, '/');
    const auth = if (slash) |at| rest[0..at] else rest;
    if (auth.len == 0 or auth.len > 253) return false;
    if (auth[0] == '[') {
        const close = std.mem.indexOfScalar(u8, auth, ']') orelse return false;
        if (close + 1 < auth.len and (auth[close + 1] != ':' or !validPort(auth[close + 2 ..]))) return false;
        if (!std.mem.eql(u8, auth[0 .. close + 1], "[::1]")) return false;
        return true;
    }
    var host = auth;
    if (std.mem.indexOfScalar(u8, auth, ':')) |at| {
        if (std.mem.indexOfScalarPos(u8, auth, at + 1, ':') != null) return false;
        if (!validPort(auth[at + 1 ..])) return false;
        host = auth[0..at];
    }
    if (host.len == 0 or host.len > 253) return false;
    for (host) |c| if (!(std.ascii.isAlphanumeric(c) or c == '.' or c == '-')) return false;
    return secure or std.ascii.eqlIgnoreCase(host, "localhost");
}
fn validateSnapshot(s: Snapshot) !void {
    if (s.genomes.len > max_genomes) return error.InvalidSnapshot;
    if (s.registry_url.len != 0 and !validRegistryUrl(s.registry_url)) return error.InvalidSnapshot;
    if (s.idle_cadence_s < 2 or s.idle_cadence_s > 600) return error.InvalidSnapshot;
    if (s.thermal_budget_ms_per_min < 200 or s.thermal_budget_ms_per_min > 60_000) return error.InvalidSnapshot;
    for (s.genomes) |g| {
        if (!validGenomeId(g.genome_id) or !validToken(g.chip_norm, 64, true) or !validToken(g.arch, 64, true)) return error.InvalidSnapshot;
        if (!validGain(g.gain_pct)) return error.InvalidSnapshot;
        if (!(g.bundle_sha256.len == 0 or (g.bundle_sha256.len == 64 and lowerHex(g.bundle_sha256)))) return error.InvalidSnapshot;
        if (g.votes_up > 1_000_000 or g.votes_down > 1_000_000) return error.InvalidSnapshot;
        if (!validStatus(g.status)) return error.InvalidSnapshot;
    }
}
fn hashU64(h: *Sha256, v: u64) void {
    var b: [8]u8 = undefined;
    std.mem.writeInt(u64, &b, v, .little);
    h.update(&b);
}
fn hashStr(h: *Sha256, s: []const u8) void {
    hashU64(h, s.len);
    h.update(s);
}
fn hashBool(h: *Sha256, b: bool) void {
    const v = [1]u8{@intFromBool(b)};
    h.update(&v);
}
fn snapshotDigest(s: Snapshot) [64]u8 {
    var h = Sha256.init(.{});
    hashStr(&h, schema);
    hashBool(&h, s.enabled);
    hashBool(&h, s.publish);
    hashBool(&h, s.verify);
    hashStr(&h, s.registry_url);
    hashU64(&h, s.idle_cadence_s);
    hashU64(&h, s.thermal_budget_ms_per_min);
    hashU64(&h, s.genomes.len);
    for (s.genomes) |g| {
        hashStr(&h, g.genome_id);
        hashStr(&h, g.chip_norm);
        hashStr(&h, g.arch);
        hashU64(&h, @as(u64, @bitCast(normZero(g.gain_pct))));
        hashBool(&h, g.bit_exact);
        hashStr(&h, g.bundle_sha256);
        hashU64(&h, g.votes_up);
        hashU64(&h, g.votes_down);
        hashStr(&h, g.status);
    }
    var d: [32]u8 = undefined;
    h.final(&d);
    return std.fmt.bytesToHex(d, .lower);
}
pub fn encodeSnapshot(a: Allocator, snap: Snapshot) ![]u8 {
    try validateSnapshot(snap);
    const digest = snapshotDigest(snap);
    const wire: WireDoc = .{ .schema = schema, .snapshot_sha256 = &digest, .enabled = snap.enabled, .publish = snap.publish, .verify = snap.verify, .registry_url = snap.registry_url, .idle_cadence_s = snap.idle_cadence_s, .thermal_budget_ms_per_min = snap.thermal_budget_ms_per_min, .genomes = snap.genomes };
    const out = try std.json.Stringify.valueAlloc(a, wire, .{});
    if (out.len > max_snapshot_bytes) {
        a.free(out);
        return error.Oversized;
    }
    return out;
}
pub fn loadSnapshot(a: Allocator, io: Io, path: []const u8) !SnapshotDoc {
    try validatePath(path);
    const parts = splitPath(path);
    var dir = try Io.Dir.cwd().openDir(io, parts.dir, .{});
    defer dir.close(io);
    if (dir.statFile(io, parts.base, .{ .follow_symlinks = false })) |st| {
        if (st.kind == .sym_link) return error.SymlinkRejected;
        if (st.kind != .file) return error.UnsafePath;
        if (st.size > max_snapshot_bytes) return error.Oversized;
    } else |e| switch (e) {
        error.FileNotFound => return .{ .arena = std.heap.ArenaAllocator.init(a), .state = .{} },
        else => return e,
    }
    const file = try dir.openFile(io, parts.base, .{ .follow_symlinks = false });
    defer file.close(io);
    const st = try file.stat(io);
    if (st.kind != .file) return error.UnsafePath;
    if (st.size > max_snapshot_bytes) return error.Oversized;
    const data = try a.alloc(u8, @intCast(st.size));
    defer a.free(data);
    if (try file.readPositionalAll(io, data, 0) != data.len) return error.CorruptSnapshot;
    var arena = std.heap.ArenaAllocator.init(a);
    errdefer arena.deinit();
    const wire = std.json.parseFromSliceLeaky(WireDoc, arena.allocator(), data, .{ .allocate = .alloc_always }) catch |e| {
        if (e == error.OutOfMemory) return error.OutOfMemory;
        return error.CorruptSnapshot;
    };
    if (!std.mem.eql(u8, wire.schema, schema)) return error.SchemaMismatch;
    const snap: Snapshot = .{ .enabled = wire.enabled, .publish = wire.publish, .verify = wire.verify, .registry_url = wire.registry_url, .idle_cadence_s = wire.idle_cadence_s, .thermal_budget_ms_per_min = wire.thermal_budget_ms_per_min, .genomes = wire.genomes };
    validateSnapshot(snap) catch |e| return if (e == error.InvalidSnapshot) error.CorruptSnapshot else e;
    if (wire.snapshot_sha256.len != 64 or !lowerHex(wire.snapshot_sha256)) return error.DigestMismatch;
    const digest = snapshotDigest(snap);
    if (!constantTimeEql(&digest, wire.snapshot_sha256)) return error.DigestMismatch;
    return .{ .arena = arena, .state = snap };
}
pub fn saveSnapshot(a: Allocator, io: Io, path: []const u8, snap: Snapshot) !void {
    const bytes = try encodeSnapshot(a, snap);
    defer a.free(bytes);
    try writeAtomic(io, path, bytes);
}
fn emit(out: []u8, n: *usize, s: []const u8) void {
    const take = @min(s.len, out.len - n.*);
    @memcpy(out[n.*..][0..take], s[0..take]);
    n.* += take;
}
fn isDelim(c: u8) bool {
    return c == ' ' or c == ',' or c == ';' or c == '&' or c == '"' or c == '(' or c == ')' or c == '}' or c == ']';
}
fn skipAuthScheme(stage: []const u8, start: usize) usize {
    const schemes = [_][]const u8{ "bearer", "basic", "token", "digest" };
    for (schemes) |sc| {
        if (start + sc.len < stage.len and std.ascii.eqlIgnoreCase(stage[start .. start + sc.len], sc) and stage[start + sc.len] == ' ') {
            var k = start + sc.len;
            while (k < stage.len and stage[k] == ' ') k += 1;
            return k;
        }
    }
    return start;
}
fn redactDetail(input: []const u8, out: *[max_detail]u8) []const u8 {
    const src = input[0..@min(input.len, 512)];
    var stage: [512]u8 = undefined;
    var sn: usize = 0;
    var i: usize = 0;
    while (i < src.len) : (i += 1) {
        const c = src[i];
        if (c < 0x20 or c > 0x7e) continue;
        if (c == 0x40) {
            var k = sn;
            var scheme: ?usize = null;
            while (k > 0) : (k -= 1) {
                if (isDelim(stage[k - 1])) break;
                if (k >= 3 and stage[k - 3] == ':' and stage[k - 2] == '/' and stage[k - 1] == '/') {
                    scheme = k;
                    break;
                }
            }
            if (scheme) |at| {
                sn = at;
                emit(stage[0..], &sn, "[redacted]");
            } else emit(stage[0..], &sn, "[at]");
            continue;
        }
        if (sn < stage.len) {
            stage[sn] = c;
            sn += 1;
        }
    }
    const keys = [_][]const u8{ "token", "secret", "password", "passwd", "apikey", "api_key", "api-key", "authorization", "credential", "bearer" };
    var n: usize = 0;
    i = 0;
    while (i < sn and n < out.len) {
        if (i == 0 or !std.ascii.isAlphanumeric(stage[i - 1])) {
            var matched: ?usize = null;
            for (keys, 0..) |key, ki| {
                if (i + key.len <= sn and std.ascii.eqlIgnoreCase(stage[i .. i + key.len], key)) {
                    const end = i + key.len;
                    if (end == sn or !std.ascii.isAlphanumeric(stage[end])) {
                        matched = ki;
                        break;
                    }
                }
            }
            if (matched) |ki| {
                const key = keys[ki];
                emit(out, &n, stage[i .. i + key.len]);
                i += key.len;
                var j = i;
                if (j < sn and (stage[j] == '"' or stage[j] == 0x27)) j += 1;
                while (j < sn and stage[j] == ' ') j += 1;
                if (j < sn and (stage[j] == '=' or stage[j] == ':')) {
                    emit(out, &n, stage[i .. j + 1]);
                    j += 1;
                    while (j < sn and stage[j] == ' ') j += 1;
                    emit(out, &n, "[redacted]");
                    if (j < sn and (stage[j] == '"' or stage[j] == 0x27)) {
                        const q = stage[j];
                        j += 1;
                        while (j < sn and stage[j] != q) j += 1;
                        if (j < sn) j += 1;
                    } else {
                        j = skipAuthScheme(stage[0..sn], j);
                        while (j < sn and !isDelim(stage[j])) j += 1;
                    }
                    i = j;
                    continue;
                } else if (std.mem.eql(u8, key, "bearer") and j > i and j < sn and !isDelim(stage[j])) {
                    emit(out, &n, " [redacted]");
                    while (j < sn and !isDelim(stage[j])) j += 1;
                    i = j;
                    continue;
                }
                emit(out, &n, stage[i..j]);
                i = j;
                continue;
            }
        }
        emit(out, &n, stage[i .. i + 1]);
        i += 1;
    }
    return out[0..n];
}
fn validDetail(s: []const u8) bool {
    if (s.len > max_detail) return false;
    for (s) |c| if (c < 0x20 or c > 0x7e) return false;
    return true;
}
/// Length-prefixed canonical SHA-256 chain hash covering every JournalEntry field.
fn entryHash(
    seq: u64,
    ts_ms: i64,
    action: Action,
    genome_id: []const u8,
    bit_exact: bool,
    gain_pct: f64,
    prev_hash: []const u8,
    detail: []const u8,
) [64]u8 {
    var h = Sha256.init(.{});
    hashStr(&h, "myelin.hive.journal.v1");
    hashU64(&h, seq);
    hashU64(&h, @as(u64, @bitCast(ts_ms)));
    hashStr(&h, @tagName(action));
    hashStr(&h, genome_id);
    hashBool(&h, bit_exact);
    hashU64(&h, @as(u64, @bitCast(normZero(gain_pct))));
    hashStr(&h, prev_hash);
    hashStr(&h, detail);
    var d: [32]u8 = undefined;
    h.final(&d);
    return std.fmt.bytesToHex(d, .lower);
}
fn fail(report: *ChainReport, reason: ChainFailure, seq: u64) ChainReport {
    report.valid = false;
    report.fail_reason = reason;
    report.fail_seq = seq;
    return report.*;
}
/// Single-pass hash-chain verification over an opened file; optionally collects verified entries.
fn scanChain(a: Allocator, io: Io, file: Io.File, out_entries: ?*std.ArrayList(JournalEntry)) !ChainReport {
    var report: ChainReport = .{};
    const st = try file.stat(io);
    if (st.kind != .file) return error.UnsafePath;
    if (st.size > max_journal_bytes) return fail(&report, .oversized_file, 0);
    var rbuf: [1024]u8 = undefined;
    var fr = file.reader(io, &rbuf);
    const r = &fr.interface;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    var expected: u64 = 1;
    var total: usize = 0;
    while (true) {
        const inc = r.takeDelimiterInclusive('\n') catch |err| switch (err) {
            error.EndOfStream => {
                if (r.end > r.seek) return fail(&report, .truncated_tail, expected);
                break;
            },
            error.StreamTooLong => return fail(&report, .corrupt_line, expected),
            error.ReadFailed => return error.JournalReadFailed,
        };
        total += inc.len;
        if (total > max_journal_bytes) return fail(&report, .oversized_file, expected);
        const line = inc[0 .. inc.len - 1];
        if (line.len == 0 or line.len > 900) return fail(&report, .corrupt_line, expected);
        const wire = std.json.parseFromSliceLeaky(WireEntry, arena.allocator(), line, .{ .allocate = .alloc_always }) catch |e| {
            if (e == error.OutOfMemory) return error.OutOfMemory;
            return fail(&report, .corrupt_line, expected);
        };
        const action = std.meta.stringToEnum(Action, wire.action) orelse return fail(&report, .invalid_entry, expected);
        if (!validGenomeId(wire.genome_id) or !validGain(wire.gain_pct) or !validDetail(wire.detail)) return fail(&report, .invalid_entry, expected);
        if (wire.prev_hash.len != 64 or wire.entry_hash.len != 64 or !lowerHex(wire.prev_hash) or !lowerHex(wire.entry_hash)) return fail(&report, .invalid_entry, expected);
        if (wire.seq != expected) return fail(&report, .sequence_gap, expected);
        if (report.count >= max_entries) return fail(&report, .too_many_entries, expected);
        if (!constantTimeEql(wire.prev_hash, &report.last_hash)) return fail(&report, .bad_prev_hash, expected);
        const computed = entryHash(wire.seq, wire.ts_ms, action, wire.genome_id, wire.bit_exact, wire.gain_pct, wire.prev_hash, wire.detail);
        if (!constantTimeEql(&computed, wire.entry_hash)) return fail(&report, .bad_entry_hash, expected);
        if (out_entries) |list| {
            const gid = try a.dupe(u8, wire.genome_id);
            errdefer a.free(gid);
            const det = try a.dupe(u8, wire.detail);
            errdefer a.free(det);
            var prev: [64]u8 = undefined;
            @memcpy(&prev, wire.prev_hash[0..64]);
            try list.append(a, .{ .seq = wire.seq, .ts_ms = wire.ts_ms, .action = action, .genome_id = gid, .bit_exact = wire.bit_exact, .gain_pct = wire.gain_pct, .prev_hash = prev, .entry_hash = computed, .detail = det });
        }
        report.last_hash = computed;
        report.last_seq = wire.seq;
        report.count += 1;
        expected += 1;
        _ = arena.reset(.retain_capacity);
    }
    return report;
}
pub fn verifyChain(a: Allocator, io: Io, path: []const u8) !ChainReport {
    try validatePath(path);
    var report: ChainReport = .{};
    const parts = splitPath(path);
    var dir = try Io.Dir.cwd().openDir(io, parts.dir, .{});
    defer dir.close(io);
    if (dir.statFile(io, parts.base, .{ .follow_symlinks = false })) |st| {
        if (st.kind == .sym_link) return error.SymlinkRejected;
        if (st.kind != .file) return error.UnsafePath;
        if (st.size > max_journal_bytes) return fail(&report, .oversized_file, 0);
    } else |e| switch (e) {
        error.FileNotFound => return report,
        else => return e,
    }
    const file = try dir.openFile(io, parts.base, .{ .follow_symlinks = false });
    defer file.close(io);
    return scanChain(a, io, file, null);
}
pub fn appendEntry(a: Allocator, io: Io, path: []const u8, input: AppendInput) !Appended {
    try validatePath(path);
    if (!validGenomeId(input.genome_id) or !validGain(input.gain_pct)) return error.InvalidEntry;
    var detail_buf: [max_detail]u8 = undefined;
    const detail = redactDetail(input.detail, &detail_buf);
    const parts = splitPath(path);
    var dir = try Io.Dir.cwd().openDir(io, parts.dir, .{});
    defer dir.close(io);
    try rejectSymlink(dir, io, parts.base);
    var file = dir.openFile(io, parts.base, .{ .mode = .read_write, .follow_symlinks = false }) catch |e| switch (e) {
        error.FileNotFound => dir.createFile(io, parts.base, .{ .read = true, .exclusive = true, .truncate = false, .permissions = secretPermissions() }) catch |ce| switch (ce) {
            error.PathAlreadyExists => try dir.openFile(io, parts.base, .{ .mode = .read_write, .follow_symlinks = false }),
            else => return ce,
        },
        else => return e,
    };
    defer file.close(io);
    const report = try scanChain(a, io, file, null);
    if (!report.valid) return error.CorruptJournal;
    if (report.count >= max_entries) return error.JournalFull;
    const seq = report.last_seq + 1;
    const hash = entryHash(seq, input.ts_ms, input.action, input.genome_id, input.bit_exact, input.gain_pct, &report.last_hash, detail);
    const wire: WireEntry = .{ .seq = seq, .ts_ms = input.ts_ms, .action = @tagName(input.action), .genome_id = input.genome_id, .bit_exact = input.bit_exact, .gain_pct = input.gain_pct, .prev_hash = &report.last_hash, .entry_hash = &hash, .detail = detail };
    const json = try std.json.Stringify.valueAlloc(a, wire, .{});
    defer a.free(json);
    if (json.len + 1 > 900) return error.InvalidEntry;
    const st = try file.stat(io);
    if (st.kind != .file) return error.UnsafePath;
    if (st.size > max_journal_bytes or json.len + 1 > max_journal_bytes - st.size) return error.JournalFull;
    var line_buf: [900]u8 = undefined;
    @memcpy(line_buf[0..json.len], json);
    line_buf[json.len] = '\n';
    try file.writePositionalAll(io, line_buf[0 .. json.len + 1], st.size);
    try file.sync(io);
    return .{ .seq = seq, .prev_hash = report.last_hash, .entry_hash = hash };
}
pub fn freeEntries(a: Allocator, entries: []JournalEntry) void {
    for (entries) |e| {
        a.free(e.genome_id);
        a.free(e.detail);
    }
    a.free(entries);
}
pub fn readEntries(a: Allocator, io: Io, path: []const u8) ![]JournalEntry {
    try validatePath(path);
    const parts = splitPath(path);
    var dir = try Io.Dir.cwd().openDir(io, parts.dir, .{});
    defer dir.close(io);
    if (dir.statFile(io, parts.base, .{ .follow_symlinks = false })) |st| {
        if (st.kind == .sym_link) return error.SymlinkRejected;
        if (st.kind != .file) return error.UnsafePath;
        if (st.size > max_journal_bytes) return error.CorruptJournal;
    } else |e| switch (e) {
        error.FileNotFound => return a.alloc(JournalEntry, 0),
        else => return e,
    }
    const file = try dir.openFile(io, parts.base, .{ .follow_symlinks = false });
    defer file.close(io);
    var list: std.ArrayList(JournalEntry) = .empty;
    errdefer {
        for (list.items) |e| {
            a.free(e.genome_id);
            a.free(e.detail);
        }
        list.deinit(a);
    }
    const report = try scanChain(a, io, file, &list);
    if (!report.valid) return error.CorruptJournal;
    return list.toOwnedSlice(a);
}
/// Explicit recovery: snapshot a corrupt journal aside atomically, then remove the original.
pub fn quarantineCorrupt(a: Allocator, io: Io, path: []const u8) !?[]u8 {
    try validatePath(path);
    const report = try verifyChain(a, io, path);
    if (report.valid) return null;
    const parts = splitPath(path);
    var dir = try Io.Dir.cwd().openDir(io, parts.dir, .{});
    defer dir.close(io);
    try rejectSymlink(dir, io, parts.base);
    const file = dir.openFile(io, parts.base, .{ .follow_symlinks = false }) catch |e| switch (e) {
        error.FileNotFound => return null,
        else => return e,
    };
    defer file.close(io);
    const st = try file.stat(io);
    if (st.kind != .file) return error.UnsafePath;
    if (st.size > max_journal_bytes) return error.Oversized;
    const data = try a.alloc(u8, @intCast(st.size));
    defer a.free(data);
    if (try file.readPositionalAll(io, data, 0) != data.len) return error.JournalReadFailed;
    var rnd: [8]u8 = undefined;
    io.random(&rnd);
    const hex = std.fmt.bytesToHex(rnd, .lower);
    const qpath = try std.fmt.allocPrint(a, "{s}.quarantine-{s}", .{ path, &hex });
    errdefer a.free(qpath);
    try writeAtomic(io, qpath, data);
    errdefer dir.deleteFile(io, std.fs.path.basename(qpath)) catch {};
    dir.deleteFile(io, parts.base) catch |e| return e;
    return qpath;
}
