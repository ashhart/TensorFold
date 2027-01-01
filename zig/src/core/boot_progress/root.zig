//! Numeric startup observations, independent of inference and safe to expose without checkpoint names.
const std = @import("std");
const Atomic = std.atomic.Value;

pub const Phase = enum(u8) { starting, downloading, loading_shards, warming_up, ready, failed };
pub const Failure = enum(u8) { none, startup_failed, download_failed };
pub const Entry = struct { id: u64, bytes: u64, done: Atomic(bool) = .init(false) };
pub const Plan = struct { entries: []Entry };
pub var active: Atomic(?*State) = .init(null);

pub const Snapshot = struct {
    status: []const u8,
    ready: bool,
    phase: Phase,
    shards_loaded: u64,
    shards_total: u64,
    bytes_loaded: u64,
    bytes_total: u64,
    percent: u8,
    elapsed_ms: u64,
    error_code: ?[]const u8,

    pub fn json(s: Snapshot, writer: *std.Io.Writer) !void {
        try std.json.Stringify.value(s, .{}, writer);
    }
};

pub const State = struct {
    started_ms: i64,
    control: Atomic(u32) = .init(0),
    shards_loaded: Atomic(u64) = .init(0),
    shards_total: Atomic(u64) = .init(0),
    bytes_loaded: Atomic(u64) = .init(0),
    bytes_total: Atomic(u64) = .init(0),
    download_loaded: Atomic(u64) = .init(0),
    download_total: Atomic(u64) = .init(0),
    percentage: Atomic(u8) = .init(0),
    plan: Atomic(?*const Plan) = .init(null),

    pub fn phase(s: *const State) Phase {
        return @fromBackingInt(@intCast(s.control.load(.acquire) & 255));
    }

    pub fn transition(s: *State, next: Phase) bool {
        if (next == .failed) return s.fail(.startup_failed);
        var old = s.control.load(.acquire);
        while (true) {
            const prior: Phase = @fromBackingInt(@intCast(old & 255));
            if (prior == .ready or prior == .failed or @backingInt(next) <= @backingInt(prior)) return false;
            if (s.control.cmpxchgWeak(old, @backingInt(next), .acq_rel, .acquire)) |seen| old = seen else return true;
        }
    }

    pub fn fail(s: *State, code: Failure) bool {
        var old = s.control.load(.acquire);
        while (true) {
            if (old & 255 >= @backingInt(Phase.ready)) return false;
            const word: u32 = (old & 255) << 16 |
                @as(u32, @backingInt(if (code == .none) Failure.startup_failed else code)) << 8 |
                @backingInt(Phase.failed);
            if (s.control.cmpxchgWeak(old, word, .acq_rel, .acquire)) |seen| old = seen else return true;
        }
    }

    pub fn totals(s: *State, shards: u64, bytes: u64) void {
        _ = s.shards_total.fetchMax(shards, .monotonic);
        _ = s.bytes_total.fetchMax(bytes, .monotonic);
    }

    pub fn download(s: *State, done: u64, total: u64) void {
        if (s.phase() != .downloading) return;
        _ = s.download_total.fetchMax(total, .monotonic);
        _ = s.download_loaded.fetchMax(@min(done, total), .monotonic);
    }

    pub fn snapshot(s: *State, now_ms: i64) Snapshot {
        const word = s.control.load(.acquire);
        const p: Phase = @fromBackingInt(@intCast(word & 255));
        const observed: Phase = if (p == .failed) @fromBackingInt(@intCast((word >> 16) & 255)) else p;
        const st = s.shards_total.load(.monotonic);
        const downloading = observed == .downloading;
        const bt = if (downloading) s.download_total.load(.monotonic) else s.bytes_total.load(.monotonic);
        const sl = @min(st, s.shards_loaded.load(.monotonic));
        const bl = @min(bt, if (downloading) s.download_loaded.load(.monotonic) else s.bytes_loaded.load(.monotonic));
        const downloaded = s.download_total.load(.monotonic) > 0;
        const span: u8 = if (downloaded) 50 else 100;
        const offset: u8 = if (downloaded and !downloading) 50 else 0;
        const measured: u8 = @intCast(@min(99, offset + if (bt > 0) @as(u128, bl) * span / bt else if (st > 0)
            @as(u128, sl) * span / st
        else
            0));
        const floor: u8 = if (observed == .warming_up) 99 else measured;
        const percent = if (p == .ready) 100 else @max(floor, s.percentage.fetchMax(floor, .monotonic));
        return .{
            .status = if (p == .ready) "ok" else if (p == .failed) "failed" else "loading",
            .ready = p == .ready,
            .phase = p,
            .shards_loaded = sl,
            .shards_total = st,
            .bytes_loaded = bl,
            .bytes_total = bt,
            .percent = percent,
            .elapsed_ms = @intCast(@max(0, now_ms -| s.started_ms)),
            .error_code = if (p == .failed) @tagName(@as(Failure, @fromBackingInt(@intCast((word >> 8) & 255)))) else null,
        };
    }
};

pub fn fileId(path: []const u8) u64 {
    return fileIdFor(path, @import("builtin").os.tag == .windows);
}

fn fileIdFor(path: []const u8, comptime windows: bool) u64 {
    const Wyhash = std.hash.Wyhash;
    if (!windows) return Wyhash.hash(0, path);
    var parts = std.mem.splitScalar(u8, path, '\\');
    const first = parts.next().?;
    if (first.len == path.len) return Wyhash.hash(0, path);
    var hash = Wyhash.init(0);
    hash.update(first);
    while (parts.next()) |part| {
        hash.update("/");
        hash.update(part);
    }
    return hash.final();
}

pub fn mapped(path: []const u8) void {
    const s = active.load(.acquire) orelse return;
    if (s.phase() != .loading_shards) return;
    const plan = s.plan.load(.acquire) orelse return;
    const id = fileId(path);
    for (plan.entries) |*entry| if (entry.id == id) {
        if (!entry.done.swap(true, .acq_rel)) {
            saturatingAdd(&s.bytes_loaded, entry.bytes);
            saturatingAdd(&s.shards_loaded, 1);
        }
        return;
    };
}

pub fn saturatingAdd(value: *Atomic(u64), amount: u64) void {
    var old = value.load(.monotonic);
    while (true) {
        if (value.cmpxchgWeak(old, old +| amount, .monotonic, .monotonic)) |seen| old = seen else return;
    }
}

test {
    _ = @import("state_test.zig");
}

test "boot progress: Windows shard identities accept both separators and keep the directory" {
    const t = std.testing;
    try t.expectEqual(fileIdFor("dir/shard.safetensors", true), fileIdFor("dir\\shard.safetensors", true));
    try t.expectEqual(fileIdFor("a/b/c.safetensors", true), fileIdFor("a\\b/c.safetensors", true));
    try t.expect(fileIdFor("a\\s.safetensors", true) != fileIdFor("b\\s.safetensors", true));
    try t.expect(fileIdFor("dir/shard.safetensors", false) != fileIdFor("dir\\shard.safetensors", false));

    const prefix: [47]u8 = @splat('d');
    const slash = prefix ++ "/nested/shard.safetensors";
    const backslash = prefix ++ "\\nested\\shard.safetensors";
    try t.expectEqual(fileIdFor(slash, true), fileIdFor(backslash, true));
}
