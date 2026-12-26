//! Turn-boundary idle parking of agent sessions and their fail-closed exact resume (TF_SESSION_AUTO_PARK_MS).
const std = @import("std");
const frame = @import("model_sleep_wake.zig");
const Allocator = std.mem.Allocator;
const Sha256 = std.crypto.hash.sha2.Sha256;

/// The most sessions tracked at once; past it the oldest record goes, and that session's next turn recomputes.
pub const max_sessions = 1024;
/// The longest `session_id` tracked; an empty or longer one is ignored, as if the request had none.
pub const max_id_bytes = 128;
/// The layout of the record sealed into each parked frame.
pub const record_version: u32 = 1;
const record_len = 4 + 4 + 1 + 8 + 32 + 1;
const contract = "tf.session.park.v1";

/// What a parked state is bound to: the served weights and the engine's KV layout; any change refuses its resume.
pub const Identity = struct { model: [32]u8, layout: [32]u8 };

/// A turn's prompt key as the engine keyed its kept states: tokens (salted when salted), chunk starts, spans.
pub const Key = struct { tokens: []const u32, starts: []const u32 = &.{}, spans: []const [2]u32 = &.{}, salt: ?u64 = null };

/// The finishes that end an agent turn: a tool call waiting on its result, or a completed answer.
pub const Boundary = enum(u8) { tool_calls = 1, stop = 2 };

pub fn boundary(finish: []const u8) ?Boundary {
    if (std.mem.eql(u8, finish, "tool_calls")) return .tool_calls;
    if (std.mem.eql(u8, finish, "stop")) return .stop;
    return null;
}

/// Why a parked session's next turn recomputed exactly instead of restoring its parked state.
pub const Miss = enum { binding, corrupt, prefix, engine };

/// The registry's reach into the engine; a ticket is one park the engine answers between its rounds.
pub const Engine = struct {
    ctx: *anyopaque,
    /// Hands a key's RAM states to the engine's spill path; null: the engine keeps no states to park.
    park: *const fn (ctx: *anyopaque, key: Key) ?*anyopaque,
    /// The RAM bytes a park released once the engine answered it; null while it has not.
    released: *const fn (ctx: *anyopaque, ticket: *anyopaque) ?u64,
    /// Lets a ticket go, answered or not.
    drop: *const fn (ctx: *anyopaque, ticket: *anyopaque) void,
};

/// Read-only counters: the totals since start, and the parked sessions and the RAM bytes their parks released.
pub const Counters = struct {
    auto_parked: u64 = 0,
    auto_resumed: u64 = 0,
    auto_recomputed: u64 = 0,
    active_parked_sessions: u64 = 0,
    parked_bytes: u64 = 0,
    idle_sessions: u64 = 0,
    miss_binding: u64 = 0,
    miss_corrupt: u64 = 0,
    miss_prefix: u64 = 0,
    miss_engine: u64 = 0,
};

/// What a turn's admission found for its session; `restore` asks the engine for the parked state, then `settle`.
pub const Admission = union(enum) { none, idle, restore: u32, recompute: Miss };

const OwnedKey = struct {
    tokens: []u32,
    starts: []u32,
    spans: [][2]u32,
    salt: ?u64,

    fn of(gpa: Allocator, key: Key) Allocator.Error!OwnedKey {
        const tokens = try gpa.dupe(u32, key.tokens);
        errdefer gpa.free(tokens);
        const starts = try gpa.dupe(u32, key.starts);
        errdefer gpa.free(starts);
        return .{ .tokens = tokens, .starts = starts, .spans = try gpa.dupe([2]u32, key.spans), .salt = key.salt };
    }

    fn view(k: OwnedKey) Key {
        return .{ .tokens = k.tokens, .starts = k.starts, .spans = k.spans, .salt = k.salt };
    }

    fn free(k: OwnedKey, gpa: Allocator) void {
        gpa.free(k.tokens);
        gpa.free(k.starts);
        gpa.free(k.spans);
    }
};

/// One session: idle with its key until parked, then its sealed record and the engine's park ticket.
const Entry = struct {
    since_ms: i64,
    key: ?OwnedKey = null,
    record: ?[]u8 = null,
    ticket: ?*anyopaque = null,
    released: u64 = 0,
};

pub const Registry = struct {
    mutex: std.Io.Mutex = .init,
    entries: std.AutoArrayHashMapUnmanaged([32]u8, Entry) = .empty,
    counters: Counters = .{},

    pub fn deinit(r: *Registry, gpa: Allocator, engine: ?Engine) void {
        for (r.entries.values()) |*e| release(r, gpa, e, engine);
        r.entries.deinit(gpa);
        r.* = .{};
    }

    /// A finished turn: a boundary finish leaves the session idle under `key`; any other finish forgets it.
    pub fn turnEnd(r: *Registry, gpa: Allocator, io: std.Io, session: []const u8, key: Key, finish: []const u8, now_ms: i64, engine: Engine) Allocator.Error!bool {
        if (!trackable(session, key)) return false;
        const id = slot(session, key.salt);
        r.mutex.lockUncancelable(io);
        defer r.mutex.unlock(io);
        if (r.entries.getPtr(id)) |old| {
            release(r, gpa, old, engine);
            _ = r.entries.orderedRemove(id);
        }
        if (boundary(finish) == null) return false;
        if (r.entries.count() >= max_sessions) {
            release(r, gpa, &r.entries.values()[0], engine);
            r.entries.orderedRemoveAt(0);
        }
        const owned = try OwnedKey.of(gpa, key);
        errdefer owned.free(gpa);
        try r.entries.put(gpa, id, .{ .since_ms = now_ms, .key = owned });
        return true;
    }

    /// Parks every idle session past `idle_ms`, or all of them under pressure, then harvests answered parks.
    pub fn sweep(r: *Registry, gpa: Allocator, io: std.Io, id: Identity, engine: Engine, now_ms: i64, idle_ms: u64, pressure: bool) void {
        r.mutex.lockUncancelable(io);
        defer r.mutex.unlock(io);
        defer harvest(r, engine);
        var i: usize = 0;
        while (i < r.entries.count()) {
            const e = &r.entries.values()[i];
            const k = e.key orelse {
                i += 1;
                continue;
            };
            const age: u64 = if (now_ms > e.since_ms) @intCast(now_ms - e.since_ms) else 0;
            if (!pressure and age < idle_ms) {
                i += 1;
                continue;
            }
            const sealed = seal(gpa, r.entries.keys()[i], id, k.view()) catch {
                i += 1;
                continue;
            };
            const ticket = engine.park(engine.ctx, k.view()) orelse {
                gpa.free(sealed);
                k.free(gpa);
                r.entries.orderedRemoveAt(i);
                continue;
            };
            k.free(gpa);
            e.* = .{ .since_ms = now_ms, .record = sealed, .ticket = ticket };
            r.counters.auto_parked += 1;
            r.counters.active_parked_sessions += 1;
            i += 1;
        }
    }

    /// A new turn of `session`: its idle record is dropped; a parked one must pass the fail-closed check first.
    pub fn admit(r: *Registry, gpa: Allocator, io: std.Io, session: []const u8, key: Key, id: Identity, engine: Engine) Admission {
        if (!trackable(session, key)) return .none;
        const at = slot(session, key.salt);
        r.mutex.lockUncancelable(io);
        defer r.mutex.unlock(io);
        harvest(r, engine);
        var e = (r.entries.fetchOrderedRemove(at) orelse return .none).value;
        const sealed = e.record orelse {
            release(r, gpa, &e, engine);
            return .idle;
        };
        const outcome = check(sealed, at, id, key);
        release(r, gpa, &e, engine);
        switch (outcome) {
            .restore => {},
            .recompute => |miss| count(r, miss),
            .none, .idle => unreachable,
        }
        return outcome;
    }

    /// The engine's answer to a `restore` admission: its parked state came back, or the turn recomputes exactly.
    pub fn settle(r: *Registry, io: std.Io, restored: bool) void {
        r.mutex.lockUncancelable(io);
        defer r.mutex.unlock(io);
        if (restored) r.counters.auto_resumed += 1 else count(r, .engine);
    }

    /// Whether any session sits idle, so a pressure read is worth taking.
    pub fn idle(r: *Registry, io: std.Io) bool {
        r.mutex.lockUncancelable(io);
        defer r.mutex.unlock(io);
        for (r.entries.values()) |e| if (e.key != null) return true;
        return false;
    }

    pub fn snapshot(r: *Registry, io: std.Io) Counters {
        r.mutex.lockUncancelable(io);
        defer r.mutex.unlock(io);
        var out = r.counters;
        out.idle_sessions = 0;
        for (r.entries.values()) |e| out.idle_sessions += @intFromBool(e.key != null);
        return out;
    }
};

fn trackable(session: []const u8, key: Key) bool {
    return session.len > 0 and session.len <= max_id_bytes and key.tokens.len > 0 and key.tokens.len <= std.math.maxInt(u32);
}

fn count(r: *Registry, miss: Miss) void {
    r.counters.auto_recomputed += 1;
    switch (miss) {
        .binding => r.counters.miss_binding += 1,
        .corrupt => r.counters.miss_corrupt += 1,
        .prefix => r.counters.miss_prefix += 1,
        .engine => r.counters.miss_engine += 1,
    }
}

/// Frees what an entry holds and takes a parked one out of the parked counts.
fn release(r: *Registry, gpa: Allocator, e: *Entry, engine: ?Engine) void {
    if (e.key) |k| k.free(gpa);
    if (e.record) |sealed| {
        gpa.free(sealed);
        r.counters.active_parked_sessions -|= 1;
        r.counters.parked_bytes -|= e.released;
    }
    if (e.ticket) |ticket| if (engine) |en| en.drop(en.ctx, ticket);
    e.* = .{ .since_ms = e.since_ms };
}

/// Answered parks: their released RAM bytes join the parked bytes and their tickets go.
fn harvest(r: *Registry, engine: Engine) void {
    for (r.entries.values()) |*e| {
        const ticket = e.ticket orelse continue;
        const bytes = engine.released(engine.ctx, ticket) orelse continue;
        e.released = bytes;
        r.counters.parked_bytes += bytes;
        engine.drop(engine.ctx, ticket);
        e.ticket = null;
    }
}

/// The session's slot: its id under its cache salt, so one tenant's session id never reaches another's record.
pub fn slot(session: []const u8, salt: ?u64) [32]u8 {
    var h = Sha256.init(.{});
    h.update("tf.session.slot.v1\x00");
    var word: [9]u8 = undefined;
    word[0] = @intFromBool(salt != null);
    std.mem.writeInt(u64, word[1..9], salt orelse 0, .little);
    h.update(&word);
    h.update(session);
    return h.finalResult();
}

/// The frame key a parked record is sealed and checked under: the slot, the weights, the KV layout, the contract.
pub fn frameKey(at: [32]u8, id: Identity) frame.SpillKey {
    const binding: frame.SpillBinding = .{ .weight_revision_hash = id.model, .kv_layout_hash = id.layout, .loop_gear_tag = frame.hashTag(contract) };
    return .{ .slot_hash = at, .binding = binding };
}

/// SHA-256 of key tokens as little-endian words.
pub fn tokensDigest(tokens: []const u32) [32]u8 {
    var h = Sha256.init(.{});
    for (tokens) |t| {
        var w: [4]u8 = undefined;
        std.mem.writeInt(u32, &w, t, .little);
        h.update(&w);
    }
    return h.finalResult();
}

/// The parked record: layout version, key length, salt, key digest, framed with its binding and checksum.
pub fn seal(gpa: Allocator, at: [32]u8, id: Identity, key: Key) Allocator.Error![]u8 {
    var rec: [record_len]u8 = undefined;
    std.mem.writeInt(u32, rec[0..4], record_version, .little);
    std.mem.writeInt(u32, rec[4..8], @intCast(key.tokens.len), .little);
    rec[8] = @intFromBool(key.salt != null);
    std.mem.writeInt(u64, rec[9..17], key.salt orelse 0, .little);
    rec[17..49].* = tokensDigest(key.tokens);
    rec[49] = 1;
    return frame.encodeFrame(gpa, frameKey(at, id), &rec);
}

/// The fail-closed resume check: binding (weights, layout, contract), checksum, then the exact token prefix.
pub fn check(sealed: []const u8, at: [32]u8, id: Identity, key: Key) Admission {
    const rec = switch (frame.verifyFrame(sealed, frameKey(at, id))) {
        .hit => |payload| payload,
        .miss => |why| return .{ .recompute = if (why == .stale_binding) .binding else .corrupt },
    };
    if (rec.len != record_len or std.mem.readInt(u32, rec[0..4], .little) != record_version) return .{ .recompute = .corrupt };
    const len = std.mem.readInt(u32, rec[4..8], .little);
    const salted = rec[8] != 0;
    if (salted != (key.salt != null) or std.mem.readInt(u64, rec[9..17], .little) != (key.salt orelse 0))
        return .{ .recompute = .prefix };
    if (len == 0 or len > key.tokens.len) return .{ .recompute = .prefix };
    const want = tokensDigest(key.tokens[0..len]);
    if (!std.mem.eql(u8, &want, rec[17..49])) return .{ .recompute = .prefix };
    return .{ .restore = len };
}

test {
    _ = @import("session_park_test.zig");
}
