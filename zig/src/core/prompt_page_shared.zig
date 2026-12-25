//! A shared-memory tier beside the paged store: other processes read the cuts this one keeps, and it reads theirs.
const std = @import("std");
const radix = @import("prompt_radix.zig");
const chain = @import("rows_chain.zig");
const names = @import("prompt_page_names.zig");
const manifest = @import("page_disk_manifest.zig");
const hydrate = @import("prompt_page_hydrate.zig");
const clock = @import("rows_io.zig");
const shm = @import("shm_prefix/root.zig");
const Codec = @import("prompt_page_disk.zig").Codec;

/// Bytes this process may keep on the shared-memory mount, and what it must leave free there for everyone else.
pub const Limits = struct { cap: u64, floor: u64 = 1 << 30 };
/// `known`: cuts some process already showed. `room`: cuts for which cap, free space or index had no place.
pub const Counts = struct { published: u64 = 0, known: u64 = 0, room: u64 = 0, failed: u64 = 0, restored: u64 = 0 };
const Kept = struct { node: *radix.Node, q: radix.Query };

/// The cut on its way out: some of its payloads at each boundary, and nobody sees it before the last one is in.
const Outgoing = struct {
    kept: Kept,
    draft: shm.Draft,
    name: names.Name,
    /// The prompt's pages up to the cut, one pool reference each, and their names, one prefix group after another.
    ids: std.ArrayList(u32),
    pages: []names.Name,
    /// Bytes of saved state.
    saved: u64,
    /// Payloads in the draft: the prompt's pages, the parts' pages, then the state a page at a time.
    done: usize = 0,
};

pub const Tier = struct {
    store: *radix.Store,
    codec: Codec,
    identity: names.Identity,
    root: [:0]const u8,
    floor: u64,
    publisher: *shm.Publisher,
    reader: *shm.Reader,
    /// One page on its way from the store to the segment.
    page: []u8,
    /// Kept cuts, pinned until a safe boundary lets this tier read their pages.
    waiting: std.ArrayList(Kept) = .empty,
    out: ?Outgoing = null,
    /// Payload bytes that may go out at one boundary; at least one payload does.
    slice: u64 = 256 << 20,
    counts: Counts = .{},
    /// The backend calls `restore` itself, before it enters a prompt operation.
    external_restore: bool = false,
    scanned: ?i128 = null,
    rescan_ns: i128 = std.time.ns_per_s,

    const most_waiting = 64;

    pub fn open(s: *radix.Store, root: []const u8, identity: names.Identity, codec: Codec, limits: Limits) !*Tier {
        if (s.shm != null) return error.SharedAlreadyAttached;
        try codec.serves(s);
        const gpa = s.tree.gpa;
        var sha = std.crypto.hash.sha2.Sha256.init(.{});
        sha.update("shared-page-tier-v1");
        sha.update(&identity.checkpoint);
        sha.update(&identity.profile);
        const shape: shm.Shape = .{ .identity = sha.finalResult(), .page_tokens = @intCast(s.rules.page), .lookahead = s.rules.lookahead, .groups = @intCast(s.tree.per), .page_bytes = codec.page_bytes };
        const t = try gpa.create(Tier);
        errdefer gpa.destroy(t);
        const path = try gpa.dupeSentinel(u8, root, 0);
        errdefer gpa.free(path);
        const page = try gpa.alloc(u8, @intCast(codec.page_bytes));
        errdefer gpa.free(page);
        const publisher = try shm.Publisher.open(gpa, path, shape, .{ .cap = limits.cap });
        errdefer publisher.close();
        t.* = .{ .store = s, .codec = codec, .identity = identity, .root = path, .floor = limits.floor, .publisher = publisher, .reader = try shm.Reader.open(gpa, path, shape), .page = page };
        s.shm = t;
        return t;
    }

    pub fn close(t: *Tier) void {
        const gpa = t.store.tree.gpa;
        t.pressure();
        t.waiting.deinit(gpa);
        t.reader.close();
        t.publisher.close();
        gpa.free(t.page);
        gpa.free(t.root);
        t.store.shm = null;
        gpa.destroy(t);
    }

    /// Only pins the cut: no page may be read inside a forward.
    pub fn kept(t: *Tier, q: radix.Query, node: *radix.Node) void {
        if (!names.whole(q) or (node.entry == null and !t.store.page_only) or node.end == 0 or node.end % t.store.rules.page != 0) return;
        for (t.waiting.items) |w| if (w.node == node) return;
        if (t.out) |*o| if (o.kept.node == node) return;
        const gpa = t.store.tree.gpa;
        if (t.waiting.items.len == most_waiting) {
            t.counts.room += 1;
            return;
        }
        var own = q;
        own.images = &.{};
        own.key = gpa.dupe(u32, q.key) catch return;
        own.starts = gpa.dupe(u32, q.starts) catch {
            gpa.free(own.key);
            return;
        };
        t.waiting.append(gpa, .{ .node = node, .q = own }) catch {
            gpa.free(own.key);
            gpa.free(own.starts);
            return;
        };
        node.pins += 1;
    }

    fn unpin(t: *Tier, w: Kept) void {
        w.node.pins -= 1;
        t.store.tree.gpa.free(w.q.key);
        t.store.tree.gpa.free(w.q.starts);
    }

    /// Lets go of what a cut on its way out holds; its draft is committed or aborted by then.
    fn release(t: *Tier) void {
        var o = t.out.?;
        t.out = null;
        const tree = &t.store.tree;
        for (o.ids.items) |id| tree.pages.vtable.release(tree.pages.ptr, id);
        o.ids.deinit(tree.gpa);
        tree.gpa.free(o.pages);
        t.unpin(o.kept);
    }

    /// Drops the cut on its way out; nobody has seen any of it.
    fn drop(t: *Tier) void {
        if (t.out) |*o| o.draft.abort() else return;
        t.release();
    }

    /// Memory pressure unpins the cuts that are not out yet: they are not published, and nothing else changes.
    pub fn pressure(t: *Tier) void {
        t.drop();
        for (t.waiting.items) |w| t.unpin(w);
        t.waiting.clearRetainingCapacity();
    }

    /// The store drops its states: nothing waits any longer, and this process shows none of them.
    pub fn clear(t: *Tier) void {
        t.pressure();
        t.publisher.clear();
    }

    /// The backend returned, so pages may be read: at most a `slice` of them, to keep the boundary's pause short.
    pub fn flush(t: *Tier) void {
        var left = t.slice;
        while (left > 0) {
            const went = t.advance() catch |err| {
                switch (err) {
                    error.SharedBudget, error.SharedFull, error.SharedIndexFull => t.counts.room += 1,
                    else => t.counts.failed += 1,
                }
                return t.drop();
            };
            left -|= went orelse return;
        }
    }

    /// One piece of work: the next cut's draft, one payload, or showing a cut that is all in. Null: nothing waits.
    fn advance(t: *Tier) !?u64 {
        if (t.out) |*o| {
            if (try t.payload(o)) |bytes| return bytes;
            try t.show(o);
            t.release();
            t.counts.published += 1;
            return 0;
        }
        if (t.waiting.items.len == 0) return null;
        const w = t.waiting.orderedRemove(0);
        errdefer t.unpin(w);
        if (!try t.begin(w)) {
            t.unpin(w);
            t.counts.known += 1;
        }
        return 0;
    }

    /// Other processes' segments come and go: at most one look at the folder a `rescan_ns`.
    fn rescan(t: *Tier) void {
        const now = clock.nowNs();
        if (t.scanned) |then| if (now - then < t.rescan_ns) return;
        t.scanned = now;
        t.reader.refresh() catch {
            t.counts.failed += 1;
        };
    }

    /// Opens a draft for a kept cut; false where this process or another one shows it already.
    fn begin(t: *Tier, w: Kept) !bool {
        const s = t.store;
        const gpa = s.tree.gpa;
        const at = w.node.end;
        const k = names.keying(s, t.identity, t.codec.page_bytes, w.q);
        const cut = names.cut(s, k, w.q, at);
        if (t.publisher.has(&cut)) return false;
        t.rescan();
        if (t.reader.has(&cut)) return false;
        const n: u32 = @intCast(at / s.rules.page);
        const per = s.tree.per;
        var saved: u64 = 0;
        var most: u64 = n * per * t.codec.page_bytes;
        if (w.node.entry) |e| {
            if (e.saved) |v| saved = try t.codec.state_size.?(t.codec.ctx, v);
            for (e.parts) |p| most += p.ids.len * t.codec.page_bytes;
        }
        most += saved;
        const available = @import("lanes").learned_disk.available(t.root) orelse return error.SharedFull;
        if (available < t.floor +| most) return error.SharedFull;
        const pages = try gpa.alloc(names.Name, n * per);
        errdefer gpa.free(pages);
        for (0..per) |g| chain.blocks(k, w.q.key, &.{}, w.q.starts, at, @intCast(g), n, pages[g * n ..][0..n]);
        var draft = try t.publisher.draft(most);
        errdefer draft.abort();
        var ids: std.ArrayList(u32) = .empty;
        errdefer ids.deinit(gpa);
        try s.tree.take(w.node, &ids);
        t.out = .{ .kept = w, .draft = draft, .name = cut, .ids = ids, .pages = pages, .saved = saved };
        return true;
    }

    /// Puts the next payload into the draft: its bytes, 0 for a page the segment has, null when all are in.
    fn payload(t: *Tier, o: *Outgoing) !?u64 {
        const per = t.store.tree.per;
        var i = o.done;
        if (i < o.ids.items.len) {
            const n = o.pages.len / per;
            const group = o.pages[i % per * n ..][0..n];
            const p = i / per;
            const had = try o.draft.reuse(&group[p]);
            if (!had) {
                try t.codec.read_page(t.codec.ctx, o.ids.items[i], t.page);
                try o.draft.page(&group[p], if (p == 0) null else &group[p - 1], @intCast((p + 1) * t.store.rules.page), t.page);
            }
            o.done += 1;
            return if (had) 0 else t.page.len;
        }
        i -= o.ids.items.len;
        const e = o.kept.node.entry orelse return null;
        for (e.parts) |part| {
            if (i < part.ids.len) {
                try t.codec.read_page(t.codec.ctx, part.ids[i], t.page);
                try o.draft.blob(t.page);
                o.done += 1;
                return t.page.len;
            }
            i -= part.ids.len;
        }
        const off = @as(u64, i) * t.page.len;
        if (off >= o.saved) return null;
        const piece = t.page[0..@intCast(@min(t.page.len, o.saved - off))];
        try t.codec.read_state.?(t.codec.ctx, e.saved.?, off, piece);
        try o.draft.blob(piece);
        o.done += 1;
        return piece.len;
    }

    /// Every payload is in: from here on other processes find the cut.
    fn show(t: *Tier, o: *Outgoing) !void {
        const gpa = t.store.tree.gpa;
        const e = o.kept.node.entry;
        const parts: []const radix.Parts.Part = if (e) |x| x.parts else &.{};
        const state = try manifest.encode(gpa, o.ids.items.len, o.saved, if (e) |x| x.shared else false, parts);
        defer gpa.free(state);
        try o.draft.commit(&o.name, &o.pages[o.pages.len / t.store.tree.per - 1], o.kept.node.end, state);
    }

    /// Brings in the deepest cut of the request that some process shows, if it is deeper than the store's own.
    pub fn restore(t: *Tier, q: radix.Query) void {
        if (!names.whole(q) or !t.store.on()) return;
        t.rescan();
        const got = t.fetch(q) catch {
            t.counts.failed += 1;
            return;
        };
        if (got) t.counts.restored += 1;
    }

    /// How deep the store itself resumes the request.
    fn resident(s: *const radix.Store, q: radix.Query, most: u32) u32 {
        if (!s.page_only) return if (s.find(q)) |f| f.at() else 0;
        const hit = s.tree.deepestPage(radix.Store.keyOf(q, q.key.len), most, s.resumableForDisk(q)) orelse return 0;
        return hit.at(&s.tree);
    }

    fn fetch(t: *Tier, q: radix.Query) !bool {
        const s = t.store;
        const most = names.last(s, q);
        const from = resident(s, q, most);
        if (most <= from or t.reader.peers.items.len == 0) return false;
        const n: u32 = @intCast(most / s.rules.page);
        const pages = try s.tree.gpa.alloc(names.Name, n);
        defer s.tree.gpa.free(pages);
        var asked: Asked = .{ .s = s, .k = names.keying(s, t.identity, t.codec.page_bytes, q), .q = q };
        chain.blocks(asked.k, q.key, &.{}, q.starts, most, 0, n, pages);
        var lease = (try t.reader.find(.{ .pages = pages, .ctx = &asked, .cut = Asked.cut }, from)) orelse return false;
        defer lease.release();
        try hydrate.into(s, t.codec, q, InPlace{ .at = lease.at, .lease = &lease });
        return true;
    }
};

/// A request, as the reader asks for the names of its cuts.
const Asked = struct {
    s: *const radix.Store,
    k: chain.Keying,
    q: radix.Query,

    fn cut(ctx: *anyopaque, at: u32) ?names.Name {
        const a: *const Asked = @ptrCast(@alignCast(ctx));
        return if (names.resumes(a.s, a.q, at)) names.cut(a.s, a.k, a.q, at) else null;
    }
};

/// A cut's payloads where they lie in shared memory: the codec gets them there, not a copy.
const InPlace = struct {
    at: u32,
    lease: *const shm.Lease,

    pub fn state(p: InPlace) []const u8 {
        return p.lease.state;
    }
    pub fn pages(p: InPlace) usize {
        return p.lease.pages.items.len;
    }
    pub fn size(p: InPlace, i: usize) u64 {
        return p.lease.pages.items[i].bytes.len;
    }
    pub fn page(p: InPlace, i: usize) ![]const u8 {
        return p.lease.page(i);
    }
};
