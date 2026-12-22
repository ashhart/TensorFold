//! Owned, bounded signed records; every quorum read revalidates the current trust policy.
const std = @import("std");
const builtin = @import("builtin");
const crypto = @import("hive_crypto.zig");
const Allocator = std.mem.Allocator;
const Value = std.json.Value;
pub const max_genomes = 128;
pub const max_votes = 1024;
pub const max_file_bytes = 16 * 1024 * 1024;
pub const max_keys = 256;
const schema = "myelin.hive.store.v1";

const Record = struct {
    document: std.json.Parsed(Value),
    bytes: []u8,
    storage_id: []const u8,

    fn init(a: Allocator, bytes: []const u8, limit: usize, strip_hive: bool) !Record {
        var document = try crypto.parse(a, bytes, limit);
        errdefer document.deinit();
        if (strip_hive and document.value == .object) _ = document.value.object.swapRemove("hive");
        const id_copy = try document.arena.allocator().dupe(u8, try crypto.string(crypto.field(document.value, "genome_id")));
        const encoded = try std.json.Stringify.valueAlloc(a, document.value, .{});
        errdefer a.free(encoded);
        if (encoded.len > limit) return error.TooLarge;
        return .{ .document = document, .bytes = encoded, .storage_id = id_copy };
    }

    fn deinit(r: *Record, a: Allocator) void {
        r.document.deinit();
        a.free(r.bytes);
    }

    fn value(r: Record) Value {
        return r.document.value;
    }

    fn id(r: Record) []const u8 {
        return r.storage_id;
    }
};

pub const Store = struct {
    allocator: Allocator,
    io: std.Io,
    mutex: std.Io.Mutex = .init,
    keys: [][32]u8 = &.{},
    genomes: std.ArrayList(Record) = .empty,
    votes: std.ArrayList(Record) = .empty,
    bytes_used: usize = 0,

    pub fn init(a: Allocator, io: std.Io) Store {
        return .{ .allocator = a, .io = io };
    }

    /// Call after all users have stopped; returned genome copies belong to their caller.
    pub fn deinit(s: *Store) void {
        for (s.genomes.items) |*r| r.deinit(s.allocator);
        for (s.votes.items) |*r| r.deinit(s.allocator);
        s.genomes.deinit(s.allocator);
        s.votes.deinit(s.allocator);
        s.allocator.free(s.keys);
        s.* = undefined;
    }

    pub fn setPinned(s: *Store, hex_keys: []const []const u8) !void {
        s.mutex.lockUncancelable(s.io);
        defer s.mutex.unlock(s.io);
        if (hex_keys.len > max_keys) return error.TooManyKeys;
        const keys = try s.allocator.alloc([32]u8, hex_keys.len);
        errdefer s.allocator.free(keys);
        for (hex_keys, keys) |text, *key| key.* = try crypto.hexBytes(32, text);
        s.allocator.free(s.keys);
        s.keys = keys;
    }

    fn find(s: *Store, id: []const u8) ?usize {
        for (s.genomes.items, 0..) |r, i| if (std.mem.eql(u8, r.id(), id)) return i;
        return null;
    }

    fn verifiedGenome(s: *Store, index: usize) !crypto.Genome {
        const record = s.genomes.items[index];
        const g = try crypto.verifyPckg(s.allocator, record.value(), s.keys);
        if (!std.mem.eql(u8, record.id(), g.id)) return error.WrongGenome;
        return g;
    }

    pub fn publish(s: *Store, bytes: []const u8) !void {
        s.mutex.lockUncancelable(s.io);
        defer s.mutex.unlock(s.io);
        try s.publishLocked(bytes);
    }

    fn publishLocked(s: *Store, bytes: []const u8) !void {
        var record = try Record.init(s.allocator, bytes, crypto.max_genome_bytes, true);
        errdefer record.deinit(s.allocator);
        const g = try crypto.verifyPckg(s.allocator, record.value(), s.keys);
        if (s.find(g.id)) |index| {
            const existing = s.genomes.items[index].value();
            const old_message = try crypto.signingMessage(s.allocator, existing);
            defer s.allocator.free(old_message);
            const new_message = try crypto.signingMessage(s.allocator, record.value());
            defer s.allocator.free(new_message);
            const old_sig = try crypto.string(crypto.field(existing, "signature"));
            const new_sig = try crypto.string(crypto.field(record.value(), "signature"));
            if (!std.mem.eql(u8, old_message, new_message) or !std.mem.eql(u8, old_sig, new_sig))
                return error.PublishConflict;
            record.deinit(s.allocator);
            return;
        }
        if (s.genomes.items.len >= max_genomes) return error.TooManyGenomes;
        try s.budget(record.bytes.len, 0);
        try s.genomes.append(s.allocator, record);
        s.bytes_used += record.bytes.len;
    }

    fn budget(s: *Store, added: usize, removed: usize) !void {
        if (s.bytes_used - removed + added > max_file_bytes - 64 * 1024) return error.TooLarge;
    }

    pub fn vote(s: *Store, bytes: []const u8) !void {
        s.mutex.lockUncancelable(s.io);
        defer s.mutex.unlock(s.io);
        try s.voteLocked(bytes);
    }

    fn voteLocked(s: *Store, bytes: []const u8) !void {
        var record = try Record.init(s.allocator, bytes, crypto.max_vote_bytes, false);
        errdefer record.deinit(s.allocator);
        const index = s.find(record.id()) orelse return error.UnknownGenome;
        const g = try s.verifiedGenome(index);
        const voter = try crypto.verifyVote(s.allocator, record.value(), s.keys, g);
        for (s.votes.items) |*old| {
            if (!std.mem.eql(u8, old.id(), g.id)) continue;
            const old_key = try crypto.hexBytes(32, try crypto.string(crypto.field(old.value(), "voter_pubkey")));
            if (!std.crypto.timing_safe.eql([32]u8, voter, old_key)) continue;
            try s.budget(record.bytes.len, old.bytes.len);
            s.bytes_used = s.bytes_used - old.bytes.len + record.bytes.len;
            old.deinit(s.allocator);
            old.* = record;
            return;
        }
        if (s.votes.items.len >= max_votes) return error.TooManyVotes;
        try s.budget(record.bytes.len, 0);
        try s.votes.append(s.allocator, record);
        s.bytes_used += record.bytes.len;
    }

    pub fn verifications(s: *Store, id: []const u8) !usize {
        s.mutex.lockUncancelable(s.io);
        defer s.mutex.unlock(s.io);
        const index = s.find(id) orelse return 0;
        const g = s.verifiedGenome(index) catch |err|
            return if (err == error.OutOfMemory) err else 0;
        var seen: std.AutoHashMap([32]u8, void) = .init(s.allocator);
        defer seen.deinit();
        try seen.put(g.publisher, {});
        for (s.votes.items) |r| {
            if (!std.mem.eql(u8, r.id(), id)) continue;
            const voter = crypto.verifyVote(s.allocator, r.value(), s.keys, g) catch |err| {
                if (err == error.OutOfMemory) return err;
                continue;
            };
            try seen.put(voter, {});
        }
        return seen.count();
    }

    pub fn genome(s: *Store, a: Allocator, id: []const u8) !?[]u8 {
        s.mutex.lockUncancelable(s.io);
        defer s.mutex.unlock(s.io);
        const index = s.find(id) orelse return null;
        const r = s.genomes.items[index];
        _ = s.verifiedGenome(index) catch |err|
            return if (err == error.OutOfMemory) err else null;
        return try a.dupe(u8, r.bytes);
    }

    fn snapshotLocked(s: *Store) ![]u8 {
        var out: std.Io.Writer.Allocating = .init(s.allocator);
        defer out.deinit();
        try out.writer.writeAll("{\"schema\":\"" ++ schema ++ "\",\"genomes\":[");
        for (s.genomes.items, 0..) |r, i| {
            if (i != 0) try out.writer.writeByte(',');
            try out.writer.writeAll(r.bytes);
        }
        try out.writer.writeAll("],\"votes\":[");
        for (s.votes.items, 0..) |r, i| {
            if (i != 0) try out.writer.writeByte(',');
            try out.writer.writeAll(r.bytes);
        }
        try out.writer.writeAll("]}");
        if (out.written().len > max_file_bytes) return error.TooLarge;
        return out.toOwnedSlice();
    }

    pub fn save(s: *Store, dir: std.Io.Dir, path: []const u8) !void {
        s.mutex.lockUncancelable(s.io);
        defer s.mutex.unlock(s.io);
        const bytes = try s.snapshotLocked();
        defer s.allocator.free(bytes);
        const permissions: std.Io.File.Permissions = if (builtin.os.tag == .windows)
            .default_file
        else
            .fromMode(0o600);
        var atomic = try dir.createFileAtomic(s.io, path, .{ .replace = true, .permissions = permissions });
        defer atomic.deinit(s.io);
        try atomic.file.writeStreamingAll(s.io, bytes);
        try atomic.file.sync(s.io);
        try atomic.replace(s.io);
    }

    pub fn load(s: *Store, dir: std.Io.Dir, path: []const u8) !bool {
        s.mutex.lockUncancelable(s.io);
        defer s.mutex.unlock(s.io);
        const bytes = dir.readFileAlloc(s.io, path, s.allocator, .limited(max_file_bytes + 1)) catch |err|
            return switch (err) {
                error.FileNotFound, error.StreamTooLong => false,
                else => err,
            };
        defer s.allocator.free(bytes);
        return s.loadLocked(bytes);
    }

    /// Reject an invalid snapshot as a unit, keeping the previous verified state intact.
    pub fn loadJson(s: *Store, bytes: []const u8) !bool {
        s.mutex.lockUncancelable(s.io);
        defer s.mutex.unlock(s.io);
        return s.loadLocked(bytes);
    }

    fn loadLocked(s: *Store, bytes: []const u8) !bool {
        var parsed = crypto.parseDepth(s.allocator, bytes, max_file_bytes, crypto.max_depth + 2) catch |err|
            return if (err == error.OutOfMemory) err else false;
        defer parsed.deinit();
        const version = crypto.string(crypto.field(parsed.value, "schema")) catch return false;
        if (!std.mem.eql(u8, version, schema)) return false;
        const genomes = crypto.field(parsed.value, "genomes");
        const votes = crypto.field(parsed.value, "votes");
        if (genomes != .array or votes != .array) return false;
        if (genomes.array.items.len > max_genomes or votes.array.items.len > max_votes) return false;
        var staged = Store.init(s.allocator, s.io);
        defer staged.deinit();
        staged.keys = try s.allocator.dupe([32]u8, s.keys);
        for (genomes.array.items) |g| {
            const encoded = try std.json.Stringify.valueAlloc(s.allocator, g, .{});
            defer s.allocator.free(encoded);
            staged.publishLocked(encoded) catch |err| return if (err == error.OutOfMemory) err else false;
        }
        for (votes.array.items) |v| {
            const encoded = try std.json.Stringify.valueAlloc(s.allocator, v, .{});
            defer s.allocator.free(encoded);
            staged.voteLocked(encoded) catch |err| return if (err == error.OutOfMemory) err else false;
        }
        std.mem.swap(std.ArrayList(Record), &s.genomes, &staged.genomes);
        std.mem.swap(std.ArrayList(Record), &s.votes, &staged.votes);
        std.mem.swap(usize, &s.bytes_used, &staged.bytes_used);
        return true;
    }
};
