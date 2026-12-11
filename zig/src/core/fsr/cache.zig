//! Persistent expert addressing with CLOCK eviction over use counts, or by an owner's heat, and explicit ownership.
const std = @import("std");
pub const absent: i32 = -1;
pub const Ticket = struct { key: usize, slot: usize, generation: u64 };
pub const Slot = struct {
    key: ?usize = null,
    generation: u64 = 0,
    reading: bool = false,
    ready: bool = false,
    uses: u2 = 0, // demand hits, less the hand's passes: a new expert starts at none, so one used once leaves first
    leased: bool = false,
    displaced: ?usize = null, // the expert a forecast's reservation pushed out: its bytes stay until the read starts
    since: u32 = 0, // the cache's `epoch` when the slot's expert was published, or given back
};

/// What became of a slot's expert if it was read ahead.
const Ahead = packed struct(u8) { now: u2 = 0, before: u2 = 0, _: u4 = 0 };

/// An owner's count of each key's demands (`of[key]`), for keys demanded in turn in `groups` groups of `per`.
pub const Heat = struct { of: []const u32, per: usize, groups: usize, here: usize = 0 };

pub const Cache = struct {
    a: std.mem.Allocator,
    map: []i32,
    inflight: []i32,
    slots: []Slot,
    ahead: []Ahead, // beside the slots, and not in them: a slot's size is part of the plan's metadata figure
    demand: []bool,
    current: []usize,
    current_count: usize = 0,
    hand: usize = 0,
    hits: u64 = 0, // demand hits: a resident or protected slab
    evictions: u64 = 0, // occupied slabs displaced to make room
    /// Experts read ahead by what became of them.
    ahead_used: u64 = 0,
    ahead_late: u64 = 0,
    ahead_wasted: u64 = 0,
    owns_map: bool = true,
    /// Set by the owner: a victim is then the coldest unleased key (`coldest`), not the hand's next; null is CLOCK.
    heat: ?Heat = null,
    /// Counted by the owner (see `steady`).
    epoch: u32 = 0,

    pub fn init(a: std.mem.Allocator, keys: usize, capacity: usize) !Cache {
        if (keys == 0 or capacity == 0 or capacity > std.math.maxInt(i32)) return error.InvalidPoolCapacity;
        const map = try a.alloc(i32, keys);
        errdefer a.free(map);
        var out = try initMap(a, map, capacity);
        out.owns_map = true;
        return out;
    }

    /// Borrow a persistent shared GPU map; the buffer owner outlives the cache and all submitted consumers.
    pub fn initMap(a: std.mem.Allocator, map: []i32, capacity: usize) !Cache {
        if (map.len == 0 or capacity == 0 or capacity > std.math.maxInt(i32)) return error.InvalidPoolCapacity;
        const demand = try a.alloc(bool, map.len);
        errdefer a.free(demand);
        const inflight = try a.alloc(i32, map.len);
        errdefer a.free(inflight);
        const slots = try a.alloc(Slot, capacity);
        errdefer a.free(slots);
        const ahead = try a.alloc(Ahead, capacity);
        errdefer a.free(ahead);
        const current = try a.alloc(usize, capacity);
        @memset(ahead, .{});
        @memset(map, absent);
        @memset(inflight, absent);
        @memset(demand, false);
        @memset(slots, .{});
        return .{ .a = a, .map = map, .inflight = inflight, .slots = slots, .ahead = ahead, .demand = demand, .current = current, .owns_map = false };
    }

    pub fn deinit(c: *Cache) void {
        for (c.slots) |s| std.debug.assert(!s.reading and !s.leased);
        if (c.owns_map) c.a.free(c.map);
        c.a.free(c.inflight);
        c.a.free(c.demand);
        c.a.free(c.slots);
        c.a.free(c.ahead);
        c.a.free(c.current);
    }

    pub fn resident(c: *Cache, key: usize) !?usize {
        const at = try c.peek(key) orelse return null;
        c.slots[at].uses +|= 1;
        c.hits += 1;
        return at;
    }

    /// Forecast queries do not turn an unused prediction into a demand hit.
    pub fn peek(c: *const Cache, key: usize) !?usize {
        if (key >= c.map.len) return error.InvalidExpert;
        const at = c.map[key];
        if (at < 0) return null;
        const s = &c.slots[@intCast(at)];
        std.debug.assert(s.key == key and s.ready and !s.reading);
        return @intCast(at);
    }

    /// Protect every hit before choosing any victim, including hits late in the incoming union.
    pub fn protect(c: *Cache, keys: []const usize) !void {
        if (c.current_count != 0) return error.DemandStillLeased;
        for (keys) |key| if (key >= c.map.len) return error.InvalidExpert;
        for (keys) |key| if (!c.demand[key]) {
            if (c.current_count == c.current.len) {
                c.release();
                return error.ActiveUnionExceedsPool;
            }
            c.demand[key] = true;
            c.current[c.current_count] = key;
            c.current_count += 1;
        };
        for (c.current[0..c.current_count]) |key| if (c.slotFor(key)) |i| {
            const s = &c.slots[i];
            s.leased = true;
            s.uses +|= 1;
            c.hits += 1;
            const h = &c.ahead[i];
            if (h.now == 1) c.ahead_used += 1 else if (h.now == 2) c.ahead_late += 1;
            h.now = 0;
        };
    }

    /// The group of keys `first .. first + count` has just been demanded.
    pub fn passed(c: *Cache, first: usize, count: usize) void {
        for (c.slots, c.ahead) |s, *h| if (h.now == 1) {
            const key = s.key orelse continue;
            if (key >= first and key - first < count) h.now = 2;
        };
    }

    fn slotFor(c: *Cache, key: usize) ?usize {
        const at = c.map[key];
        if (at >= 0) return @intCast(at);
        if (c.pending(key)) |ticket_| return ticket_.slot;
        return null;
    }

    /// Drain consumers first; warm demand touches only its own keys, rather than scanning the whole pool.
    pub fn release(c: *Cache) void {
        for (c.current[0..c.current_count]) |key| {
            c.demand[key] = false;
            if (c.slotFor(key)) |i| c.slots[i].leased = false;
        }
        c.current_count = 0;
    }

    pub fn pending(c: *const Cache, key: usize) ?Ticket {
        if (key >= c.inflight.len or c.inflight[key] < 0) return null;
        const i: usize = @intCast(c.inflight[key]);
        const s = c.slots[i];
        std.debug.assert(s.reading and s.key == key);
        return .{ .key = key, .slot = i, .generation = s.generation };
    }

    pub fn forecastRoom(c: *const Cache) bool {
        for (c.slots) |s| if (!s.reading and !s.leased and s.uses == 0) return true;
        return false;
    }

    /// An in-flight forecast owns its slot. Demand joins that read instead of launching a second writer.
    pub fn reserve(c: *Cache, key: usize, forecast: bool) !?Ticket {
        if (key >= c.map.len) return error.InvalidExpert;
        if (!forecast and !c.demand[key]) return error.UnprotectedDemand;
        if (try c.peek(key) != null or c.pending(key) != null) return null;
        const i = (if (c.heat) |h| c.coldest(h) else c.swept(forecast)) orelse return error.NoEvictableSlot;
        const s = &c.slots[i];
        const old = s.key;
        if (old != null) c.evictions += 1;
        if (old) |k| c.map[k] = absent;
        const was = c.ahead[i].now;
        if (was != 0) c.ahead_wasted += 1;
        c.ahead[i] = .{ .now = @intFromBool(forecast), .before = if (forecast) was else 0 };
        s.* = .{ .key = key, .generation = s.generation +% 1, .reading = true, .leased = c.demand[key], .displaced = if (forecast) old else null };
        c.inflight[key] = @intCast(i);
        return .{ .key = key, .slot = i, .generation = s.generation };
    }

    /// CLOCK: the hand's next unleased slot without uses; a demand's sweep wears the counts it passes.
    fn swept(c: *Cache, forecast: bool) ?usize {
        var visits: usize = 0;
        const sweeps: usize = if (forecast) 1 else @as(usize, std.math.maxInt(u2)) + 1;
        while (visits < c.slots.len * sweeps) : (visits += 1) {
            const i = c.hand;
            c.hand = (i + 1) % c.slots.len;
            const s = &c.slots[i];
            if (s.reading or s.leased) continue;
            if (s.uses > 0) {
                if (!forecast) s.uses -= 1;
                continue;
            }
            return i;
        }
        return null;
    }

    /// A free slot, else the first unleased key with the least heat per group to pass before its group's next demand.
    fn coldest(c: *const Cache, h: Heat) ?usize {
        var best: ?usize = null;
        var best_heat: u64 = 0;
        var best_wait: u64 = 1;
        for (c.slots, 0..) |s, i| {
            if (s.reading or s.leased) continue;
            const k = s.key orelse return i;
            const heat: u64 = h.of[k];
            // counted from a full cycle up, so heat leads and the wait only shades it
            const wait: u64 = h.groups + (k / h.per + h.groups - h.here - 1) % h.groups + 1;
            if (best == null or heat * best_wait < best_heat * wait) {
                best = i;
                best_heat = heat;
                best_wait = wait;
            }
        }
        return best;
    }

    fn ticket(c: *Cache, t: Ticket) !*Slot {
        if (t.slot >= c.slots.len) return error.StaleRead;
        const s = &c.slots[t.slot];
        if (s.key != t.key or s.generation != t.generation or !s.reading) return error.StaleRead;
        return s;
    }

    /// Publication follows every component read and validation; incomplete data is never GPU-visible.
    pub fn publish(c: *Cache, t: Ticket) !void {
        const s = try c.ticket(t);
        c.inflight[t.key] = absent;
        s.reading = false;
        s.ready = true;
        s.displaced = null;
        s.since = c.epoch;
        c.map[t.key] = @intCast(t.slot);
    }

    /// The slot of a resident `key` whose map entry has not changed since the owner last counted `epoch` on.
    pub fn steady(c: *const Cache, key: usize) ?usize {
        const at = c.map[key];
        if (at < 0 or c.slots[@intCast(at)].since == c.epoch) return null;
        return @intCast(at);
    }

    /// A forecast whose read never started: the expert it displaced is still in its slot, and stays, unless it moved.
    pub fn giveBack(c: *Cache, t: Ticket) !void {
        const s = try c.ticket(t);
        const old = s.displaced orelse return c.abort(t);
        if (c.map[old] != absent or c.inflight[old] != absent) return c.abort(t);
        c.inflight[t.key] = absent;
        s.key = old;
        s.reading = false;
        s.ready = true;
        s.displaced = null;
        s.since = c.epoch;
        c.map[old] = @intCast(t.slot);
        const h = &c.ahead[t.slot];
        if (h.before != 0) c.ahead_wasted -= 1; // counted when this forecast took the slot, and the expert is back
        h.* = .{ .now = h.before };
    }

    /// Ready slabs held, the resident demand and every slot: occupancy, hits and evictions at a glance.
    pub fn occupancy(c: *const Cache) struct { held: usize, capacity: usize, hits: u64, evictions: u64 } {
        var n: usize = 0;
        for (c.slots) |s| {
            if (s.ready and s.key != null) n += 1;
        }
        return .{ .held = n, .capacity = c.slots.len, .hits = c.hits, .evictions = c.evictions };
    }

    pub fn abort(c: *Cache, t: Ticket) !void {
        const s = try c.ticket(t);
        c.inflight[t.key] = absent;
        s.reading = false;
        s.ready = false;
        s.key = null;
        s.leased = false;
        c.map[t.key] = absent;
        c.ahead[t.slot] = .{};
    }
};
