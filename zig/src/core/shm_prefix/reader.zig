//! Every segment of one identity, mapped read-only: a walk down a prompt's page names finds its deepest cut.
const std = @import("std");
const abi = @import("abi.zig");
const files = @import("files.zig");
const seqlock = @import("seqlock.zig");

/// One bit per segment marks where a prompt's walk met cuts.
pub const most_peers = 64;
/// Looks at one slot before a write in progress, or one its dead writer left half done, counts as a miss.
const looks = 64;

pub const Counts = struct { leases: u64 = 0, gone: u64 = 0, damaged: u64 = 0, refused: u64 = 0 };

/// What a prompt is called, page by page, and what a cut of it would be called.
pub const Path = struct {
    /// The first group's names from the prompt's first page on.
    pages: []const abi.Name,
    ctx: *anyopaque,
    /// The name of the cut at token `at`, or null where this prompt may not resume.
    cut: *const fn (*anyopaque, u32) ?abi.Name,
};

const Peer = struct {
    owner: u64,
    map: files.Bytes,
    slots: []const abi.Slot,
    seen: bool = true,

    const Found = struct { index: u32, slot: abi.Slot };

    fn find(p: *const Peer, name: *const abi.Name) ?Found {
        const n: u32 = @intCast(p.slots.len);
        const first = std.mem.bytesToValue(u64, name[0..8]);
        for (0..abi.probe) |k| {
            const i = (abi.home(name, n) + @as(u32, @intCast(k))) & (n - 1);
            // One word rules out nearly every other name; the record is read whole only behind it.
            const word: *const u64 = @ptrCast(@alignCast(&p.slots[i].name));
            if (@atomicLoad(u64, word, .monotonic) != first) continue;
            const s = seqlock.load(abi.Slot, &p.slots[i], looks) orelse continue;
            if (abi.sound(&s) and std.mem.eql(u8, &s.name, name)) return .{ .index = i, .slot = s };
        }
        return null;
    }
};

pub const Reader = struct {
    gpa: std.mem.Allocator,
    dir: c_int,
    shape: abi.Shape,
    peers: std.ArrayList(Peer) = .empty,
    counts: Counts = .{},

    pub fn open(gpa: std.mem.Allocator, root: [:0]const u8, shape: abi.Shape) !*Reader {
        if (!shape.valid()) return error.SharedShape;
        const r = try gpa.create(Reader);
        errdefer gpa.destroy(r);
        const top = try files.root(root);
        defer files.close(top);
        r.* = .{ .gpa = gpa, .dir = try files.folder(top, &shape.identity), .shape = shape };
        return r;
    }

    pub fn close(r: *Reader) void {
        for (r.peers.items) |p| files.unmap(p.map);
        r.peers.deinit(r.gpa);
        files.close(r.dir);
        r.gpa.destroy(r);
    }

    /// Maps segments that appeared and lets go of those that left. It lists one folder, so not for every token.
    pub fn refresh(r: *Reader) !void {
        for (r.peers.items) |*p| p.seen = false;
        r.counts.refused = 0;
        try files.list(r.dir, r, meet);
        var i = r.peers.items.len;
        while (i > 0) {
            i -= 1;
            if (!r.peers.items[i].seen) files.unmap(r.peers.swapRemove(i).map);
        }
    }

    fn meet(r: *Reader, name: [:0]const u8) void {
        const f = files.parse(name) orelse return;
        if (!f.index) return;
        for (r.peers.items) |*p| if (p.owner == f.owner) {
            p.seen = true;
            return;
        };
        const map = (files.map(r.dir, name, false) catch null) orelse return;
        r.admit(map, f.owner) catch {
            files.unmap(map);
            r.counts.refused += 1;
        };
    }

    /// An index is used once its header, copied first, agrees with this build, its file and this reader's shape.
    fn admit(r: *Reader, map: files.Bytes, owner: u64) !void {
        if (r.peers.items.len == most_peers) return error.SharedPeers;
        if (map.len < abi.slots_at) return error.SharedLayout;
        const h = std.mem.bytesToValue(abi.Header, map[0..@sizeOf(abi.Header)]);
        try abi.checkHeader(&h, map.len, r.shape);
        if (h.owner != owner) return error.SharedLayout;
        const first: [*]const abi.Slot = @ptrCast(@alignCast(map.ptr + abi.slots_at));
        try r.peers.append(r.gpa, .{ .owner = owner, .map = map, .slots = first[0..h.slots] });
    }

    /// Whether some segment shows a cut of this name.
    pub fn has(r: *const Reader, name: *const abi.Name) bool {
        for (r.peers.items) |*p| if (p.find(name)) |f| if (f.slot.kind == abi.cut) return true;
        return false;
    }

    /// The deepest cut of a prompt past token `above`, its pages mapped and held; null where no segment has one.
    pub fn find(r: *Reader, path: Path, above: u32) error{OutOfMemory}!?Lease {
        const met = try r.gpa.alloc(u64, path.pages.len);
        defer r.gpa.free(met);
        @memset(met, 0);
        for (r.peers.items, 0..) |*p, k| r.walk(p, path.pages, met, @as(u64, 1) << @intCast(k));
        var i = met.len;
        while (i > 0) : (i -= 1) {
            const at = r.edge(i) orelse continue;
            if (at <= above) return null;
            if (met[i - 1] == 0) continue;
            const name = path.cut(path.ctx, at) orelse continue;
            for (r.peers.items, 0..) |*p, k| {
                if (met[i - 1] >> @intCast(k) & 1 == 0) continue;
                const l = r.lease(p, &name, at) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.SharedGone => {
                        r.counts.gone += 1;
                        continue;
                    },
                    else => {
                        r.counts.damaged += 1;
                        continue;
                    },
                };
                r.counts.leases += 1;
                return l;
            }
        }
        return null;
    }

    fn edge(r: *const Reader, pages: usize) ?u32 {
        return std.math.cast(u32, @as(u64, pages) * r.shape.page_tokens);
    }

    /// Down the prompt's own branch of one segment's tree, marking the pages at which cuts end.
    fn walk(r: *const Reader, p: *const Peer, names: []const abi.Name, met: []u64, bit: u64) void {
        var parent: u32 = 0;
        for (names, met, 1..) |*name, *m, pages| {
            const f = p.find(name) orelse return;
            const s = &f.slot;
            if (s.kind != abi.page or s.parent != parent or s.at != r.edge(pages) or s.bytes != r.shape.page_bytes) return;
            if (s.cuts > 0) m.* |= bit;
            parent = f.index + 1;
        }
    }

    fn lease(r: *Reader, p: *const Peer, name: *const abi.Name, at: u32) !Lease {
        const s = (p.find(name) orelse return error.SharedGone).slot;
        if (s.kind != abi.cut or s.at != at) return error.SharedLayout;
        var l: Lease = .{ .gpa = r.gpa, .at = at };
        errdefer l.release();
        const record = try l.payload(r.dir, p.owner, .{ .extent = s.extent, .offset = s.offset, .bytes = s.bytes, .sum = s.sum });
        if (abi.sum(record) != s.sum or record.len < @sizeOf(abi.CutHead)) return error.SharedDamaged;
        const head = std.mem.bytesToValue(abi.CutHead, record[0..@sizeOf(abi.CutHead)]);
        if (abi.cutBytes(head.state, head.refs) != @as(?u64, record.len)) return error.SharedLayout;
        l.state = record[@sizeOf(abi.CutHead)..][0..@intCast(head.state)];
        const table = record[record.len - @as(usize, @intCast(head.refs)) * @sizeOf(abi.Ref) ..];
        try l.pages.ensureTotalCapacityPrecise(r.gpa, @intCast(head.refs));
        for (0..@intCast(head.refs)) |i| {
            const ref = std.mem.bytesToValue(abi.Ref, table[i * @sizeOf(abi.Ref) ..][0..@sizeOf(abi.Ref)]);
            l.pages.appendAssumeCapacity(.{ .bytes = try l.payload(r.dir, p.owner, ref), .sum = ref.sum });
        }
        return l;
    }
};

/// One cut's bytes in shared memory. They stay as they are until `release`, even if their owner evicts them.
pub const Lease = struct {
    gpa: std.mem.Allocator,
    at: u32,
    state: []const u8 = &.{},
    pages: std.ArrayList(Page) = .empty,
    maps: std.AutoArrayHashMapUnmanaged(u64, files.Bytes) = .empty,

    const Page = struct { bytes: []const u8, sum: u64 };

    /// Payload `i`, in place: the cut's pages in order, then its own blobs. Its sum is checked at each call.
    pub fn page(l: *const Lease, i: usize) error{SharedDamaged}![]const u8 {
        const p = l.pages.items[i];
        if (abi.sum(p.bytes) != p.sum) return error.SharedDamaged;
        return p.bytes;
    }

    fn payload(l: *Lease, dir: c_int, owner: u64, ref: abi.Ref) ![]const u8 {
        const map = l.maps.get(ref.extent) orelse try l.open(dir, owner, ref.extent);
        if (!abi.inside(ref.offset, ref.bytes, map.len)) return error.SharedLayout;
        return map[@intCast(ref.offset)..][0..@intCast(ref.bytes)];
    }

    fn open(l: *Lease, dir: c_int, owner: u64, serial: u64) !files.Bytes {
        try l.maps.ensureUnusedCapacity(l.gpa, 1);
        var buf: files.Name = undefined;
        const map = try files.map(dir, files.extentName(&buf, owner, serial), true) orelse return error.SharedGone;
        errdefer files.unmap(map);
        if (map.len < @sizeOf(abi.Extent)) return error.SharedLayout;
        const e = std.mem.bytesToValue(abi.Extent, map[0..@sizeOf(abi.Extent)]);
        try abi.checkExtent(&e, map.len, owner, serial);
        l.maps.putAssumeCapacityNoClobber(serial, map);
        return map;
    }

    pub fn release(l: *Lease) void {
        for (l.maps.values()) |map| files.unmap(map);
        l.maps.deinit(l.gpa);
        l.pages.deinit(l.gpa);
        l.* = undefined;
    }
};
