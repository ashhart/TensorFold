//! A process's own segment: each cut goes in whole, in a write-once extent, and the one idle longest makes room.
const std = @import("std");
const abi = @import("abi.zig");
const files = @import("files.zig");
const seqlock = @import("seqlock.zig");

/// `cap` bounds the extents' bytes on the mount; the index comes on top, at 128 bytes a slot.
pub const Options = struct { cap: u64, slots: ?u32 = null };

const Extent = struct {
    /// Its bytes on the mount, each payload rounded up to `abi.alignment`.
    bytes: u64,
    /// Later extents and open drafts that refer to it: it may leave at none.
    users: u32 = 0,
    used: u64,
    /// Its own slots: new pages in order, then its cut.
    slots: []u32,
    needs: []u64,
    /// The page its cut ends at, here or in an extent it needs.
    leaf: u32,
};

pub const Publisher = struct {
    gpa: std.mem.Allocator,
    dir: c_int,
    index: c_int,
    map: []align(std.heap.page_size_min) u8,
    slots: []abi.Slot,
    owner: u64,
    cap: u64,
    held: u64 = 0,
    serial: u64 = 0,
    tick: u64 = 0,
    evicted: u64 = 0,
    extents: std.AutoArrayHashMapUnmanaged(u64, Extent) = .empty,

    /// Makes a new, empty segment under `root`. Dead processes' segments leave first, whatever they held.
    pub fn open(gpa: std.mem.Allocator, root: [:0]const u8, shape: abi.Shape, options: Options) !*Publisher {
        if (!shape.valid()) return error.SharedShape;
        const slots = options.slots orelse slotsFor(options.cap, shape.page_bytes);
        if (!abi.slotsValid(slots)) return error.SharedLayout;
        const p = try gpa.create(Publisher);
        errdefer gpa.destroy(p);
        const top = try files.root(root);
        defer files.close(top);
        if (!try files.lock(top, 1000)) return error.SharedLock;
        try files.sweep(top);
        const dir = try files.folder(top, &shape.identity);
        errdefer files.close(dir);
        const owner = try files.draw();
        var whole_: files.Name = undefined;
        var part_: files.Name = undefined;
        const whole = files.indexName(&whole_, owner);
        const part = files.partName(&part_, whole);
        const fd = try files.create(dir, part);
        errdefer files.close(fd);
        errdefer files.remove(dir, part);
        if (!try files.lock(fd, 1)) return error.SharedLock;
        const size = abi.indexBytes(slots);
        // Every byte is written before the map: a mount without room fails here, never at a later store.
        const zeros: [16384]u8 = @splat(0);
        var at: u64 = 0;
        while (at < size) : (at += zeros.len) try files.write(fd, zeros[0..@intCast(@min(zeros.len, size - at))], at);
        const header: abi.Header = .{ .slots = slots, .page_tokens = shape.page_tokens, .lookahead = shape.lookahead, .groups = shape.groups, .page_bytes = shape.page_bytes, .owner = owner, .identity = shape.identity };
        try files.write(fd, std.mem.asBytes(&header), 0);
        const map = try files.mapOwn(fd, size);
        errdefer files.unmap(map);
        try files.finish(dir, fd, part, whole, false);
        const first: [*]abi.Slot = @ptrCast(@alignCast(map.ptr + abi.slots_at));
        p.* = .{ .gpa = gpa, .dir = dir, .index = fd, .map = map, .slots = first[0..slots], .owner = owner, .cap = options.cap };
        return p;
    }

    /// Four slots for every page that fits: names then hardly ever run out of places near their home.
    fn slotsFor(cap: u64, page_bytes: u64) u32 {
        const want = std.math.clamp(cap / abi.aligned(page_bytes) *| 4, abi.least_slots, abi.most_slots);
        return std.math.ceilPowerOfTwoAssert(u32, @intCast(want));
    }

    /// Takes the segment away; a reader that still maps part of it keeps those bytes.
    pub fn close(p: *Publisher) void {
        const gpa = p.gpa;
        var buf: files.Name = undefined;
        files.remove(p.dir, files.indexName(&buf, p.owner));
        for (p.extents.keys(), p.extents.values()) |serial, e| {
            files.remove(p.dir, files.extentName(&buf, p.owner, serial));
            gpa.free(e.slots);
            gpa.free(e.needs);
        }
        p.extents.deinit(gpa);
        files.unmap(p.map);
        files.close(p.index);
        files.close(p.dir);
        gpa.destroy(p);
    }

    /// The slot of a name this segment shows. The memory is this process's own to write, so it reads it plainly.
    fn find(p: *const Publisher, name: *const abi.Name) ?u32 {
        const n: u32 = @intCast(p.slots.len);
        for (0..abi.probe) |k| {
            const i = (abi.home(name, n) + @as(u32, @intCast(k))) & (n - 1);
            const s = &p.slots[i];
            if (s.kind != abi.free and std.mem.eql(u8, &s.name, name)) return i;
        }
        return null;
    }

    fn vacant(p: *const Publisher, name: *const abi.Name) ?u32 {
        const n: u32 = @intCast(p.slots.len);
        for (0..abi.probe) |k| {
            const i = (abi.home(name, n) + @as(u32, @intCast(k))) & (n - 1);
            if (p.slots[i].kind == abi.free) return i;
        }
        return null;
    }

    fn show(p: *Publisher, name: *const abi.Name, kind: u32, at: u32, parent: u32, ref: abi.Ref) error{SharedIndexFull}!u32 {
        const i = p.vacant(name) orelse return error.SharedIndexFull;
        seqlock.store(abi.Slot, &p.slots[i], .{ .name = name.*, .extent = ref.extent, .offset = ref.offset, .bytes = ref.bytes, .sum = ref.sum, .kind = kind, .at = at, .parent = parent });
        return i;
    }

    fn touch(p: *Publisher, serial: u64) *Extent {
        const e = p.extents.getPtr(serial).?;
        p.tick += 1;
        e.used = p.tick;
        return e;
    }

    /// Whether a name is already shown, which also counts as using it.
    pub fn has(p: *Publisher, name: *const abi.Name) bool {
        _ = p.touch(p.slots[p.find(name) orelse return false].extent);
        return true;
    }

    /// Starts a cut of at most `most` new payload bytes. One draft at a time.
    pub fn draft(p: *Publisher, most: u64) !Draft {
        if (most > p.cap) return error.SharedBudget;
        var whole: files.Name = undefined;
        var part: files.Name = undefined;
        p.serial += 1;
        return .{ .p = p, .serial = p.serial, .fd = try files.create(p.dir, files.partName(&part, files.extentName(&whole, p.owner, p.serial))) };
    }

    /// The extent idle longest of those that nothing refers to.
    fn idlest(p: *const Publisher) ?u64 {
        var idle: ?u64 = null;
        var used: u64 = std.math.maxInt(u64);
        for (p.extents.keys(), p.extents.values()) |serial, e| if (e.users == 0 and e.used < used) {
            idle = serial;
            used = e.used;
        };
        return idle;
    }

    /// Lets extents go until `bytes` more fit; one that something refers to stays.
    fn room(p: *Publisher, bytes: u64) error{SharedBudget}!void {
        if (bytes > p.cap) return error.SharedBudget;
        while (bytes > p.cap - p.held) p.evict(p.idlest() orelse return error.SharedBudget);
    }

    /// Withdraws every cut. Between drafts: what an open draft refers to would stay.
    pub fn clear(p: *Publisher) void {
        while (p.idlest()) |serial| p.evict(serial);
    }

    /// Slots go before the file: a reader that still has one of them finds the file whole, or finds none.
    fn evict(p: *Publisher, serial: u64) void {
        const e = p.extents.get(serial).?;
        p.recount(e.leaf, false);
        for (e.slots) |i| seqlock.store(abi.Slot, &p.slots[i], .{});
        for (e.needs) |n| p.extents.getPtr(n).?.users -= 1;
        var buf: files.Name = undefined;
        files.remove(p.dir, files.extentName(&buf, p.owner, serial));
        p.held -= e.bytes;
        p.evicted += 1;
        p.gpa.free(e.slots);
        p.gpa.free(e.needs);
        _ = p.extents.swapRemove(serial);
    }

    fn recount(p: *Publisher, leaf: u32, more: bool) void {
        var s = p.slots[leaf];
        if (more) s.cuts += 1 else s.cuts -= 1;
        seqlock.store(abi.Slot, &p.slots[leaf], s);
    }
};

/// One cut on its way in. Call `commit` or `abort` exactly once; an error from any call leaves only `abort`.
pub const Draft = struct {
    p: *Publisher,
    serial: u64,
    fd: c_int,
    /// Where the next payload goes; the bytes below it count against the cap.
    end: u64 = abi.alignment,
    nodes: std.ArrayList(Node) = .empty,
    refs: std.ArrayList(abi.Ref) = .empty,
    needs: std.AutoArrayHashMapUnmanaged(u64, void) = .empty,

    const Node = struct { name: abi.Name, parent: ?abi.Name, at: u32, ref: abi.Ref };

    /// Refers to a page the segment already shows. False: the caller reads the page and passes it to `page`.
    pub fn reuse(d: *Draft, name: *const abi.Name) !bool {
        const p = d.p;
        const s = p.slots[p.find(name) orelse return false];
        if (s.kind != abi.page) return false;
        const gpa = p.gpa;
        try d.refs.ensureUnusedCapacity(gpa, 1);
        const got = try d.needs.getOrPut(gpa, s.extent);
        const e = p.touch(s.extent);
        if (!got.found_existing) e.users += 1;
        d.refs.appendAssumeCapacity(.{ .extent = s.extent, .offset = s.offset, .bytes = s.bytes, .sum = s.sum });
        return true;
    }

    /// A page's bytes, ending at token `at`; `parent` is the page before it in its group, null at the first.
    pub fn page(d: *Draft, name: *const abi.Name, parent: ?*const abi.Name, at: u32, bytes: []const u8) !void {
        const ref = try d.append(bytes);
        try d.nodes.append(d.p.gpa, .{ .name = name.*, .parent = if (parent) |n| n.* else null, .at = at, .ref = ref });
        try d.refs.append(d.p.gpa, ref);
    }

    /// Bytes that belong to this cut alone, such as saved state.
    pub fn blob(d: *Draft, bytes: []const u8) !void {
        try d.refs.append(d.p.gpa, try d.append(bytes));
    }

    fn append(d: *Draft, bytes: []const u8) !abi.Ref {
        if (bytes.len == 0) return error.SharedLayout;
        const next = d.end + abi.aligned(bytes.len);
        try d.p.room(next);
        try files.write(d.fd, bytes, d.end);
        const ref: abi.Ref = .{ .extent = d.serial, .offset = d.end, .bytes = bytes.len, .sum = abi.sum(bytes) };
        d.end = next;
        return ref;
    }

    /// Finishes the extent, then shows its pages and last the cut `name` at token `at`, whose last page is `leaf`.
    pub fn commit(d: *Draft, name: *const abi.Name, leaf: *const abi.Name, at: u32, state: []const u8) !void {
        const p = d.p;
        const gpa = p.gpa;
        const size = abi.cutBytes(state.len, d.refs.items.len) orelse return error.SharedLayout;
        const record = try gpa.alloc(u8, @intCast(size));
        defer gpa.free(record);
        @memset(record, 0);
        const head: abi.CutHead = .{ .state = state.len, .refs = d.refs.items.len };
        @memcpy(record[0..@sizeOf(abi.CutHead)], std.mem.asBytes(&head));
        @memcpy(record[@sizeOf(abi.CutHead)..][0..state.len], state);
        const table = std.mem.sliceAsBytes(d.refs.items);
        @memcpy(record[record.len - table.len ..], table);
        const cut = try d.append(record);
        const front: abi.Extent = .{ .owner = p.owner, .serial = d.serial, .bytes = cut.offset + cut.bytes };
        try files.write(d.fd, std.mem.asBytes(&front), 0);

        const slots = try gpa.alloc(u32, d.nodes.items.len + 1);
        errdefer gpa.free(slots);
        const needs = try gpa.dupe(u64, d.needs.keys());
        errdefer gpa.free(needs);
        try p.extents.ensureUnusedCapacity(gpa, 1);
        var whole_: files.Name = undefined;
        var part_: files.Name = undefined;
        const whole = files.extentName(&whole_, p.owner, d.serial);
        const part = files.partName(&part_, whole);
        try files.finish(p.dir, d.fd, part, whole, true);
        // The draft's own `abort` removes the unfinished name, so an error past this line puts that name back.
        errdefer files.finish(p.dir, d.fd, whole, part, false) catch files.remove(p.dir, whole);
        var shown: usize = 0;
        errdefer for (slots[0..shown]) |i| seqlock.store(abi.Slot, &p.slots[i], .{});
        for (d.nodes.items) |*n| {
            const parent = if (n.parent) |*x| (p.find(x) orelse return error.SharedParent) + 1 else 0;
            slots[shown] = try p.show(&n.name, abi.page, n.at, parent, n.ref);
            shown += 1;
        }
        const end = p.find(leaf) orelse return error.SharedParent;
        slots[shown] = try p.show(name, abi.cut, at, end + 1, cut);
        p.recount(end, true);
        p.tick += 1;
        p.extents.putAssumeCapacityNoClobber(d.serial, .{ .bytes = d.end, .used = p.tick, .slots = slots, .needs = needs, .leaf = end });
        p.held += d.end;
        d.free();
    }

    /// Drops the draft and whatever it wrote; nothing of it was ever shown.
    pub fn abort(d: *Draft) void {
        const p = d.p;
        for (d.needs.keys()) |serial| p.extents.getPtr(serial).?.users -= 1;
        var whole: files.Name = undefined;
        var part: files.Name = undefined;
        files.remove(p.dir, files.partName(&part, files.extentName(&whole, p.owner, d.serial)));
        d.free();
    }

    fn free(d: *Draft) void {
        files.close(d.fd);
        d.nodes.deinit(d.p.gpa);
        d.refs.deinit(d.p.gpa);
        d.needs.deinit(d.p.gpa);
        d.* = undefined;
    }
};
