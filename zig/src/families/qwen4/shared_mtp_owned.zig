//! Inactive owned round inputs and projected resource reservations; callers drain work before completing a lease.
const std = @import("std");
const r = @import("shared_mtp_records.zig");
const p = @import("shared_mtp_absorb.zig");
const add = std.math.add;
const mul = std.math.mul;
pub const Memory = struct { host: usize = 0, device: usize = 0, pinned: usize = 0 };
/// Caller-measured device bytes: shared weights/scratch once, canonical state and last row per admitted slot.
pub const Costs = struct {
    weights: usize = 0,
    state: usize = 0,
    last: usize = 0,
    batch: usize = 0,
    routing: usize = 0,
    logits: usize = 0,
    staging: usize = 0,
    pinned: usize = 0,
    host: usize = 0,
};
pub const Ledger = struct {
    limit: Memory,
    used: Memory,
    admitted: u16,
    owners: usize = 0,
    serial: u64 = 0,
    closed: bool = false,
    pub fn init(limit: Memory, c: Costs, admitted: u16) !Ledger {
        if (admitted == 0 or admitted > 128) return error.Geometry;
        var device = try add(usize, c.weights, try mul(usize, admitted, try add(usize, c.state, c.last)));
        inline for (.{ "batch", "routing", "logits", "staging" }) |field| device = try add(usize, device, @field(c, field));
        const used: Memory = .{ .host = c.host, .device = device, .pinned = c.pinned };
        try fits(limit, used);
        return .{ .limit = limit, .used = used, .admitted = admitted };
    }
    fn reserve(l: *Ledger, bytes: Memory) !void {
        if (l.closed) return error.Closed;
        var next = l.used;
        inline for (.{ "host", "device", "pinned" }) |f| @field(next, f) = try add(usize, @field(next, f), @field(bytes, f));
        const owners = try add(usize, l.owners, 1);
        try fits(l.limit, next);
        l.used = next;
        l.owners = owners;
    }
    fn release(l: *Ledger, bytes: Memory) void {
        inline for (.{ "host", "device", "pinned" }) |f| @field(l.used, f) -= @field(bytes, f);
        l.owners -= 1;
    }
    pub fn closeDrained(l: *Ledger) !void {
        if (l.owners != 0) return error.Busy;
        l.used = .{};
        l.closed = true;
    }
};
fn fits(limit: Memory, used: Memory) !void {
    inline for (.{ "host", "device", "pinned" }) |f| if (@field(used, f) > @field(limit, f)) return error.Budget;
}
/// A single controller owns this registry; generations and wave pins are independent of policy epochs/rounds.
pub const Slots = struct {
    generations: [128]u64 = @splat(0),
    live: [128]bool = @splat(false),
    pins: [128]u16 = @splat(0),
    pub fn open(s: *Slots, slot: u8) !r.Key {
        if (slot >= 128) return error.InvalidSlot;
        if (s.live[slot]) return error.Busy;
        const generation = try add(u64, s.generations[slot], 1);
        s.generations[slot] = generation;
        s.live[slot] = true;
        return .{ .slot = slot, .generation = generation };
    }
    pub fn matches(s: *const Slots, key: r.Key) bool {
        return key.slot < 128 and s.live[key.slot] and s.generations[key.slot] == key.generation;
    }
    pub fn close(s: *Slots, key: r.Key) !void {
        if (!s.matches(key)) return error.StaleSlot;
        if (s.pins[key.slot] != 0) return error.Busy;
        s.live[key.slot] = false;
    }
};
/// Follow rows are chronological; features are a BF16 row ring, copied before its producer can overwrite it.
pub const Input = struct { key: r.Key, at: u64, shift: u64 = 0, features: []const u16, follow: []const u32, ring_start: usize = 0 };
pub const View = struct { frame: r.Frame, features: []const u16, follow: []const u32, width: usize };
/// Move-only owner. Ledger/Slots outlive it; returned views are borrowed only for the active wave ticket.
pub const Owner = struct {
    a: std.mem.Allocator,
    ledger: *Ledger,
    slots: *Slots,
    frozen: r.Frame,
    selected: []r.SelectedLane,
    spans: []p.Span,
    features: []u16,
    follow: []u32,
    width: usize,
    memory: Memory,
    cursor: usize = 0,
    flight: ?p.Wave = null,
    pub fn create(a: std.mem.Allocator, l: *Ledger, slots: *Slots, frame: r.Frame, inputs: []const Input, width: usize) !*Owner {
        if (l.closed) return error.Closed;
        const g = frame.geometry;
        if (width == 0 or frame.slots.len == 0 or frame.slots.len != inputs.len or inputs.len > 128 or
            g.selected != inputs.len or g.runnable < g.selected or g.runnable > l.admitted) return error.Geometry;
        var rows: usize = 0;
        var seen: [128]bool = @splat(false);
        var lo: u32 = std.math.maxInt(u32);
        var hi: u32 = 0;
        var heads: usize = 0;
        var sampled = false;
        for (frame.slots, inputs) |s, src| {
            if (!slots.matches(s.key) or !std.meta.eql(s.key, src.key)) return error.StaleSlot;
            if (seen[s.key.slot]) return error.Geometry;
            seen[s.key.slot] = true;
            const end = try add(u64, src.at, @intCast(src.follow.len));
            if (src.shift > src.at or end > s.context or src.features.len % width != 0 or
                src.follow.len > src.features.len / width or (src.follow.len > 0 and src.ring_start >= src.features.len / width)) return error.Features;
            rows = try add(usize, rows, src.follow.len);
            lo = @min(lo, s.context);
            hi = @max(hi, s.context);
            heads += @intFromBool(s.head_enabled);
            sampled = sampled or s.sampled;
        }
        if (lo != g.context_min or hi != g.context_max or heads != g.heads or sampled != g.sampled) return error.Geometry;
        const elements = try mul(usize, rows, width);
        var bytes = try add(usize, @sizeOf(Owner), try mul(usize, inputs.len, @sizeOf(r.SelectedLane) + @sizeOf(p.Span)));
        bytes = try add(usize, bytes, try mul(usize, elements, @sizeOf(u16)));
        bytes = try add(usize, bytes, try mul(usize, rows, @sizeOf(u32)));
        const memory: Memory = .{ .host = bytes };
        try l.reserve(memory);
        errdefer l.release(memory);
        const o = try a.create(Owner);
        errdefer a.destroy(o);
        const selected = try a.dupe(r.SelectedLane, frame.slots);
        errdefer a.free(selected);
        const spans = try a.alloc(p.Span, inputs.len);
        errdefer a.free(spans);
        const features = try a.alloc(u16, elements);
        errdefer a.free(features);
        const follow = try a.alloc(u32, rows);
        errdefer a.free(follow);
        var offset: usize = 0;
        for (inputs, spans) |src, *span| {
            span.* = .{ .at = src.at, .shift = src.shift, .offset = offset, .rows = src.follow.len };
            @memcpy(follow[offset..][0..src.follow.len], src.follow);
            var ring = src.ring_start;
            for (0..src.follow.len) |j| {
                @memcpy(features[(offset + j) * width ..][0..width], src.features[ring * width ..][0..width]);
                ring = (ring + 1) % (src.features.len / width);
            }
            offset += src.follow.len;
        }
        o.* = .{ .a = a, .ledger = l, .slots = slots, .frozen = .{ .round = frame.round, .geometry = g, .slots = selected }, .selected = selected, .spans = spans, .features = features, .follow = follow, .width = width, .memory = memory };
        return o;
    }
    pub fn next(o: *Owner) !?p.Wave {
        if (o.flight != null) return error.Busy;
        for (o.selected) |s| if (!o.slots.matches(s.key)) return error.StaleSlot;
        var w = try p.plan(o.selected, o.spans, o.cursor);
        if (w.count == 0) return null;
        w.ticket = try add(u64, o.ledger.serial, 1);
        for (w.items[0..w.count]) |s| if (o.slots.pins[s.key.slot] == std.math.maxInt(u16)) return error.Overflow;
        for (w.items[0..w.count]) |s| o.slots.pins[s.key.slot] += 1;
        o.ledger.serial = w.ticket;
        o.flight = w;
        return w;
    }
    pub fn view(o: *const Owner, ticket: u64) !View {
        const w = o.flight orelse return error.StaleTicket;
        if (w.ticket != ticket) return error.StaleTicket;
        return .{ .frame = o.frozen, .features = o.features, .follow = o.follow, .width = o.width };
    }
    /// Commit progress only after completion; an aborted/drained wave releases pins but keeps every pending row.
    pub fn completeDrained(o: *Owner, ticket: u64, commit: bool) !void {
        const w = o.flight orelse return error.StaleTicket;
        if (w.ticket != ticket) return error.StaleTicket;
        if (commit) {
            for (w.items[0..w.count]) |s| o.spans[s.index].done += s.rows;
            o.cursor = w.next_cursor;
        }
        for (w.items[0..w.count]) |s| o.slots.pins[s.key.slot] -= 1;
        o.flight = null;
    }
    pub fn destroy(o: *Owner) !void {
        if (o.flight != null) return error.Busy;
        const a = o.a;
        const l = o.ledger;
        const bytes = o.memory;
        a.free(o.follow);
        a.free(o.features);
        a.free(o.spans);
        a.free(o.selected);
        a.destroy(o);
        l.release(bytes);
    }
};
