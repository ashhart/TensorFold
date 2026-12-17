//! Versioned tuned profiles: strict JSON, atomic temp-file-and-rename saves, and clean misses on any doubt.

const std = @import("std");
const Allocator = std.mem.Allocator;
const fp = @import("fingerprint.zig");
const knobs = @import("knobs.zig");
const gate = @import("verify_gate.zig");

pub const schema_version: u32 = 1;
pub const max_profile_bytes: usize = 64 * 1024;
pub const max_entries: usize = 4096;
const json_ext = ".json";

/// Where profiles live under a home directory: `<home>/.tensorfold/tuned`.
pub fn defaultRoot(a: Allocator, home: []const u8) Allocator.Error![]u8 {
    return std.fs.path.join(a, &.{ home, ".tensorfold", "tuned" });
}

/// The three digests a stored profile must repeat; each is 64 lowercase hex digits, never a path.
pub const StoreKey = struct {
    hw: fp.Hex,
    model: fp.Hex,
    binary: fp.Hex,

    pub fn validate(self: StoreKey) error{BadHex}!void {
        fp.checkHex(&self.hw) catch return error.BadHex;
        fp.checkHex(&self.model) catch return error.BadHex;
        fp.checkHex(&self.binary) catch return error.BadHex;
    }

    pub fn of(key: fp.ProfileKey) fp.Error!StoreKey {
        return .{ .hw = try key.hwHash(), .model = try key.modelHash(), .binary = try key.binaryHash() };
    }
};

pub const path_len = @sizeOf(fp.Hex) * 2 + 1 + json_ext.len;

/// `<hw>` + platform separator + `<model>.json`, relative to the store root.
pub fn relativePath(buf: *[path_len]u8, key: StoreKey) error{BadHex}![]const u8 {
    try key.validate();
    @memcpy(buf[0..64], &key.hw);
    buf[64] = std.fs.path.sep;
    @memcpy(buf[65..129], &key.model);
    @memcpy(buf[129..], json_ext);
    return buf;
}

/// A promoted candidate, carrying the reference seal and its own; they must be equal to load.
pub const Winner = struct {
    id: knobs.CandidateId,
    gain_bps: u32,
    verified: bool,
    reference: gate.Digest,
    candidate: gate.Digest,

    pub fn sealed(self: Winner) bool {
        return self.verified and std.mem.eql(u8, &self.reference, &self.candidate);
    }

    fn domain(self: Winner) ?knobs.TrafficDomain {
        const cfg = self.id.decode() catch return null;
        return cfg.domain;
    }
};

pub const Profile = struct {
    key: StoreKey,
    poisoned: bool = false,
    winners: std.ArrayList(Winner) = .empty,
    blacklisted: std.ArrayList(gate.BlacklistMarker) = .empty,

    pub fn init(key: StoreKey) Profile {
        return .{ .key = key };
    }

    pub fn deinit(self: *Profile, a: Allocator) void {
        self.winners.deinit(a);
        self.blacklisted.deinit(a);
        self.* = undefined;
    }

    pub fn isBlacklisted(self: *const Profile, id: knobs.CandidateId) bool {
        if (self.poisoned) return true;
        for (self.blacklisted.items) |m| if (m.id.sameAssignment(id)) return true;
        return false;
    }

    pub fn winnerFor(self: *const Profile, domain: knobs.TrafficDomain) ?Winner {
        return self.winnerForBucket(domain, 1);
    }

    pub fn winnerForBucket(self: *const Profile, domain: knobs.TrafficDomain, bucket: u16) ?Winner {
        if (self.poisoned) return null;
        for (self.winners.items) |w| {
            const cfg = w.id.decode() catch continue;
            if (cfg.domain == domain and cfg.concurrency == bucket) return w;
        }
        return null;
    }

    /// Refuse permanently; if recording runs out of memory, poison the profile and invalidate all winners.
    pub fn blacklist(self: *Profile, a: Allocator, marker: gate.BlacklistMarker) !void {
        if (!marker.verdict.blacklists()) return error.ExactVerdict;
        if (!self.isBlacklisted(marker.id)) self.blacklisted.append(a, marker) catch |e| {
            self.poisoned = true;
            self.winners.clearRetainingCapacity();
            return e;
        };
        var kept: usize = 0;
        for (self.winners.items) |w| {
            if (w.id.sameAssignment(marker.id)) continue;
            self.winners.items[kept] = w;
            kept += 1;
        }
        self.winners.items.len = kept;
    }

    /// Replace the sealed winner for one domain and concurrency bucket; a failed append changes nothing.
    pub fn promote(self: *Profile, a: Allocator, winner: Winner) !void {
        if (!winner.sealed()) return error.Unverified;
        if (self.isBlacklisted(winner.id)) return error.Blacklisted;
        const domain = winner.domain() orelse return error.BadCandidateId;
        const cfg = winner.id.decode() catch return error.BadCandidateId;
        for (self.winners.items) |*w| if (w.domain() == domain and
            (w.id.decode() catch return error.BadCandidateId).concurrency == cfg.concurrency)
        {
            w.* = winner;
            return;
        };
        try self.winners.append(a, winner);
    }

    /// Canonical JSON bytes, the exact text `save` writes.
    pub fn encode(self: *const Profile, a: Allocator) Allocator.Error![]u8 {
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(a);
        try out.print(a, "{{\"schema\":{d},\"hw\":\"{s}\",\"model\":\"{s}\",\"binary\":\"{s}\",\"poisoned\":{},\"winners\":[", .{
            schema_version, &self.key.hw, &self.key.model, &self.key.binary, self.poisoned,
        });
        for (self.winners.items, 0..) |w, i| {
            try out.print(a, "{s}{{\"id\":\"{s}\",\"gain_bps\":{d},\"verified\":{},", .{
                if (i == 0) "" else ",", &w.id.text(), w.gain_bps, w.verified,
            });
            try out.print(a, "\"reference\":\"{s}\",\"candidate\":\"{s}\"}}", .{
                &std.fmt.bytesToHex(w.reference, .lower), &std.fmt.bytesToHex(w.candidate, .lower),
            });
        }
        try out.appendSlice(a, "],\"blacklisted\":[");
        for (self.blacklisted.items, 0..) |m, i| {
            try out.print(a, "{s}{{\"id\":\"{s}\",\"verdict\":\"{t}\"}}", .{ if (i == 0) "" else ",", &m.id.text(), m.verdict });
        }
        try out.appendSlice(a, "]}\n");
        return out.toOwnedSlice(a);
    }
};

/// Why a stored profile was not used; every one of them means "tune again", never a crash.
pub const Miss = enum { absent, unreadable, too_large, corrupt, schema_mismatch, key_mismatch, stale_binary, unverified };

pub const Loaded = union(enum) {
    hit: Profile,
    miss: Miss,
};

const SchemaOnly = struct { schema: i64 };
const WinnerDoc = struct { id: []const u8, gain_bps: u32, verified: bool, reference: []const u8, candidate: []const u8 };
const MarkerDoc = struct { id: []const u8, verdict: []const u8 };
const Doc = struct {
    schema: u32,
    hw: []const u8,
    model: []const u8,
    binary: []const u8,
    poisoned: bool,
    winners: []const WinnerDoc,
    blacklisted: []const MarkerDoc,
};

/// Decode text against its key; it must be the exact bytes `encode` writes. Only lack of memory is an error.
pub fn decode(a: Allocator, bytes: []const u8, want: StoreKey) Allocator.Error!Loaded {
    const head = std.json.parseFromSlice(SchemaOnly, a, bytes, .{ .ignore_unknown_fields = true }) catch |e|
        return if (e == error.OutOfMemory) error.OutOfMemory else .{ .miss = .corrupt };
    const version = head.value.schema;
    head.deinit();
    if (version != schema_version) return .{ .miss = .schema_mismatch };
    const parsed = std.json.parseFromSlice(Doc, a, bytes, .{}) catch |e|
        return if (e == error.OutOfMemory) error.OutOfMemory else .{ .miss = .corrupt };
    defer parsed.deinit();
    const doc = parsed.value;
    const hw = fp.hexFromSlice(doc.hw) catch return .{ .miss = .corrupt };
    const model = fp.hexFromSlice(doc.model) catch return .{ .miss = .corrupt };
    const binary = fp.hexFromSlice(doc.binary) catch return .{ .miss = .corrupt };
    if (!std.mem.eql(u8, &hw, &want.hw) or !std.mem.eql(u8, &model, &want.model)) return .{ .miss = .key_mismatch };
    if (!std.mem.eql(u8, &binary, &want.binary)) return .{ .miss = .stale_binary };
    if (doc.winners.len > max_entries or doc.blacklisted.len > max_entries) return .{ .miss = .corrupt };
    if (doc.poisoned and doc.winners.len != 0) return .{ .miss = .corrupt };
    var profile = Profile.init(want);
    errdefer profile.deinit(a);
    try profile.blacklisted.ensureTotalCapacityPrecise(a, doc.blacklisted.len);
    for (doc.blacklisted) |m| {
        const id = knobs.CandidateId.parse(m.id) catch return miss(a, &profile, .corrupt);
        const verdict = std.meta.stringToEnum(gate.ExactnessVerdict, m.verdict) orelse return miss(a, &profile, .corrupt);
        if (!verdict.blacklists()) return miss(a, &profile, .corrupt);
        for (profile.blacklisted.items) |old| if (old.id.eql(id)) return miss(a, &profile, .corrupt);
        profile.blacklisted.appendAssumeCapacity(.{ .id = id, .verdict = verdict });
    }
    try profile.winners.ensureTotalCapacityPrecise(a, doc.winners.len);
    for (doc.winners) |w| {
        const winner: Winner = .{
            .id = knobs.CandidateId.parse(w.id) catch return miss(a, &profile, .corrupt),
            .gain_bps = w.gain_bps,
            .verified = w.verified,
            .reference = digest(w.reference) catch return miss(a, &profile, .corrupt),
            .candidate = digest(w.candidate) catch return miss(a, &profile, .corrupt),
        };
        if (!winner.sealed()) return miss(a, &profile, .unverified);
        if (winner.gain_bps == 0 or winner.gain_bps > 10_000) return miss(a, &profile, .corrupt);
        for (profile.blacklisted.items) |marker| if (marker.id.eql(winner.id)) return miss(a, &profile, .corrupt);
        if (profile.winnerForBucket(winner.domain().?, (winner.id.decode() catch unreachable).concurrency) != null) return miss(a, &profile, .corrupt);
        profile.winners.appendAssumeCapacity(winner);
    }
    profile.poisoned = doc.poisoned;
    const canonical = try profile.encode(a);
    defer a.free(canonical);
    if (!std.mem.eql(u8, canonical, bytes)) return miss(a, &profile, .corrupt);
    var kept: usize = 0;
    for (profile.winners.items) |w| {
        if (profile.isBlacklisted(w.id)) continue;
        profile.winners.items[kept] = w;
        kept += 1;
    }
    profile.winners.items.len = kept;
    return .{ .hit = profile };
}

fn miss(a: Allocator, profile: *Profile, why: Miss) Loaded {
    profile.deinit(a);
    return .{ .miss = why };
}

fn digest(text: []const u8) error{BadHex}!gate.Digest {
    const hex = fp.hexFromSlice(text) catch return error.BadHex;
    var out: gate.Digest = undefined;
    _ = std.fmt.hexToBytes(&out, &hex) catch return error.BadHex;
    return out;
}

/// Profiles under one root directory, one file per hardware and model digest.
pub const ProfileStore = struct {
    dir: std.Io.Dir,
    io: std.Io,

    pub fn load(self: ProfileStore, a: Allocator, key: StoreKey) (Allocator.Error || error{BadHex})!Loaded {
        try key.validate();
        var buf: [path_len]u8 = undefined;
        const bytes = self.dir.readFileAlloc(self.io, try relativePath(&buf, key), a, .limited(max_profile_bytes)) catch |e|
            return switch (e) {
                error.OutOfMemory => error.OutOfMemory,
                error.FileNotFound => .{ .miss = .absent },
                error.StreamTooLong => .{ .miss = .too_large },
                else => .{ .miss = .unreadable },
            };
        defer a.free(bytes);
        return decode(a, bytes, key);
    }

    /// Write a sibling temp file, sync it, then rename it over the profile; readers see old or new, never part.
    pub fn save(self: ProfileStore, a: Allocator, profile: *const Profile) !void {
        try profile.key.validate();
        const bytes = try profile.encode(a);
        defer a.free(bytes);
        if (bytes.len >= max_profile_bytes) return error.ProfileTooLarge;
        try self.dir.createDirPath(self.io, &profile.key.hw);
        var final_buf: [path_len]u8 = undefined;
        const final = try relativePath(&final_buf, profile.key);
        var nonce: [8]u8 = undefined;
        self.io.random(&nonce);
        var tmp_buf: [path_len + 5 + 16]u8 = undefined;
        const tmp = std.fmt.bufPrint(&tmp_buf, "{s}.tmp-{s}", .{ final, &std.fmt.bytesToHex(nonce, .lower) }) catch
            unreachable;
        var file = try self.dir.createFile(self.io, tmp, .{ .exclusive = true });
        var moved = false;
        defer if (!moved) self.dir.deleteFile(self.io, tmp) catch {};
        {
            defer file.close(self.io);
            try file.writeStreamingAll(self.io, bytes);
            try file.sync(self.io);
        }
        try self.dir.rename(tmp, self.dir, final, self.io);
        moved = true;
    }

    /// Drop one profile; reports whether a file was there.
    pub fn remove(self: ProfileStore, key: StoreKey) !bool {
        try key.validate();
        var buf: [path_len]u8 = undefined;
        self.dir.deleteFile(self.io, try relativePath(&buf, key)) catch |e| switch (e) {
            error.FileNotFound => return false,
            else => return e,
        };
        return true;
    }
};
