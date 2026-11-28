//! Prompt reuse as a radix tree over token pages: a request takes its longest match and resumes its deepest snapshot.

const std = @import("std");
const pc = @import("prompt_cache.zig");
const tree_mod = @import("prompt_radix_tree.zig");
const parts = @import("prompt_radix_parts.zig");
const make_mod = @import("prompt_radix_make.zig");
const tail_mod = @import("prompt_radix_tail.zig");
const evict_mod = @import("prompt_radix_evict.zig");
const sched = @import("prompt_radix_query.zig").Schedule(Query);
const Allocator = std.mem.Allocator;

pub const Saved = tree_mod.Saved;
pub const Snapshots = tree_mod.Snapshots;
pub const Pages = tree_mod.Pages;
pub const Counts = tree_mod.Counts;
pub const Node = tree_mod.Node;
pub const Entry = tree_mod.Entry;
pub const Tree = tree_mod.Tree;
pub const Key = tree_mod.Key;
pub const Found = tree_mod.Found;
pub const Tail = tail_mod.Tail;
pub const Groups = parts.Groups;
pub const PageDisk = @import("prompt_page_disk.zig");

/// The rules of prompt_cache.zig, paged: `page` set; a planned store cuts and resumes only on `grid`, a multiple of it.
pub const Rules = pc.Rules;

/// What the tree may hold: pages, and snapshots.
pub const Limits = struct { pages: usize = 0, snaps: usize = 0 };

/// An owner's pages as the store holds them: `T` has retain, release, holders, available and maybe hold (kv_pool.Pool).
pub fn pagesOf(comptime T: type, owner: *T, bytes: u64) Pages {
    const V = struct {
        fn of(p: *anyopaque) *T {
            return @ptrCast(@alignCast(p));
        }
        fn retain(p: *anyopaque, id: u32) void {
            of(p).retain(id);
        }
        fn release(p: *anyopaque, id: u32) void {
            of(p).release(id);
        }
        fn holders(p: *anyopaque, id: u32) u32 {
            return of(p).holders(id);
        }
        fn available(p: *anyopaque) usize {
            return of(p).available();
        }
        fn hold(p: *anyopaque, out: []u32) bool {
            return of(p).hold(out);
        }
    };
    const has_hold = @hasDecl(T, "hold");
    return .{ .ptr = owner, .bytes = bytes, .vtable = &.{ .retain = V.retain, .release = V.release, .holders = V.holders, .available = V.available, .hold = if (has_hold) V.hold else null } };
}

/// An image's exact identity: its position, rows, patch grid and content hash.
pub const Identity = @import("cache_images.zig").Identity;

/// Where a pass resumes and the marks it keeps at (in the caller's allocator), and its retained parts to map (C3).
pub const Plan = struct {
    from: u32 = 0,
    marks: []const u32 = &.{},
    /// Each retained group's whole pages, held once for the stream: it adopts each at `base + i` (or releases it).
    parts: []parts.Retained = &.{},
    /// Partial pages to copy into pages of the stream's promise; `finish` ends them.
    copies: []parts.Copy = &.{},

    /// The plan's slices back to `a` (the ids' holds are the stream's to adopt or release).
    pub fn deinit(p: Plan, a: Allocator) void {
        a.free(p.marks);
        for (p.parts) |r| a.free(r.ids);
        a.free(p.parts);
        a.free(p.copies);
    }
};
pub const Parts = parts;
pub const PartHooks = parts.PartHooks;
pub const Retained = parts.Retained;
pub const Copy = parts.Copy;

/// What a pass asks the store about: the words the tree compares, and what reuse must also match (enforced from C6).
pub const Query = struct {
    /// The tree's words: the request's cache key, one word a model row; for text, the prompt.
    key: []const u32,
    /// The prompt's length; a key of another length reuses nothing.
    prompt_len: u32,
    /// The exact identities of the request's images, in prompt order.
    images: []const Identity = &.{},
    /// The request's image frame.
    frame: u32 = 0,
    /// The request's exact cache salt, not just its transformed key words.
    salt: ?u64 = null,
    /// What the rows depend on beyond key, images and frame.
    namespace: u64 = 0,
    starts: []const u32 = &.{},
    /// Rows this pass prefills; null: the prompt's length.
    prefilled: ?u32 = null,

    /// A query of `key` alone, as long as its prompt.
    pub fn of(key: []const u32) Query {
        return .{ .key = key, .prompt_len = @intCast(key.len) };
    }
    pub fn salted(key: []const u32, salt: ?u64) Query {
        var q = of(key);
        q.salt = salt;
        return q;
    }
};
/// What a `clear` dropped: the states and the bytes of their pages and snapshots.
pub const Cleared = struct { states: usize, bytes: u64 };
/// A paged store's `keep`: whether the mark holds a state, and how many leading ids the stream swaps for the store's.
pub const Kept = struct { held: bool, shared: usize };

pub const Store = struct {
    tree: Tree,
    disk: ?*@import("prompt_page_disk.zig").Tier = null,
    rules: Rules,
    limits: Limits = .{},
    /// The tokens of recently planned shared cuts, hashed (at most SHARED_KEYS).
    shared_keys: std.ArrayList(u64) = .empty,
    /// The checkpoint groups (C3) and the family's hooks for them; none for a store of legacy snapshots.
    decl: make_mod.Decl = .{},
    /// Whether an entry holds a legacy snapshot.
    legacy: bool = true,
    /// No checkpoint at all (pure full attention): any matched page edge resumes, and no entry is kept but a tail.
    page_only: bool = false,
    /// Checkpoints inside a page (C4): any row on the request's schedule, the partial page a held copy.
    tails: bool = false,

    const SHARED_KEYS = 64;

    pub fn init(gpa: Allocator, family: Snapshots, pages: Pages, rules: Rules) !Store {
        return initGroups(gpa, family, pages, rules, .{}, null);
    }

    /// `init` with the family's cache groups (C3, #2444) and its part hooks; `groups`' slices outlive the store.
    pub fn initGroups(gpa: Allocator, family: Snapshots, pages: Pages, rules: Rules, groups: Groups, hooks: ?PartHooks) !Store {
        if (rules.page == 0 or (rules.planned and (rules.grid == 0 or rules.grid % rules.page != 0))) return error.BadPromptRadixRules;
        // one key a page for all prefix groups
        for (groups.prefix_rows) |rows| if (rows != rules.page) return error.UnequalPrefixRows;
        if (groups.parts.len > 0 and hooks == null) return error.PartsNeedHooks;
        if (groups.parts.len > 0 and pages.vtable.hold == null) return error.PartsNeedHold; // copies the store holds
        for (groups.parts) |spec| if (spec.make == .retained and spec.rows == 0) return error.RetainedRows;
        if (groups.tails and hooks == null) return error.TailsNeedHooks; // copy_rows
        if (groups.tails and pages.vtable.hold == null) return error.TailsNeedHold;
        return .{
            .tree = try Tree.init(gpa, family, pages, rules.page, rules.lookahead, groups.prefixCount()),
            .rules = rules,
            .decl = .{ .specs = groups.parts, .hooks = hooks },
            .legacy = groups.legacy,
            .page_only = groups.none(),
            .tails = groups.tails,
        };
    }

    /// The rules a cut obeys: a page edge, or with tails any row, on the request's chunk schedule.
    fn cuts(s: *const Store) Rules {
        var r = s.rules;
        if (s.tails) r.page = 1;
        return r;
    }

    /// Whether a keep at `at` adds a tail: off a page edge, where the store keeps entries.
    fn addsTail(s: *const Store, at: u32) bool {
        return at % s.rules.page != 0 and (!s.page_only or s.limits.snaps > 0);
    }

    /// Ids a tail at `at` adds: one held copy a prefix group.
    fn tailIds(s: *const Store, at: u32) usize {
        return if (s.addsTail(at)) s.per() else 0;
    }

    /// Copy and copy_rows number the prefix groups after the parts.
    fn prefixGroup(s: *const Store) u32 {
        return @intCast(s.decl.specs.len);
    }

    /// Page ids a logical page: one per prefix group.
    fn per(s: *const Store) usize {
        return s.tree.per;
    }

    /// What the tree matches of `q`: its first `len` words, its images, and its namespace and frame.
    fn keyOf(q: Query, len: usize) Key {
        return .{ .tokens = q.key[0..len], .images = q.images, .ns = .{ .namespace = q.namespace, .frame = q.frame, .salt = q.salt } };
    }

    pub const resumableForDisk = resumable;

    /// Where `q` may resume: a page edge on its chunk schedule (the tree's walks take it).
    fn resumable(s: *const Store, q: Query) sched.Resumable {
        return .{ .r = s.cuts(), .q = q };
    }

    /// Tokens a resume leaves past its state: the lookahead it read, and at least one to prefill.
    fn past(s: *const Store) u32 {
        return @max(1, s.rules.lookahead);
    }

    pub fn deinit(s: *Store) void {
        if (s.disk) |d| d.close();
        s.shared_keys.deinit(s.tree.gpa);
        s.tree.deinit();
    }

    /// Every kept state and page dropped (a flush, or weights that moved): what it held, as `report` counts it.
    pub fn clear(s: *Store) Cleared {
        return s.flush(0) catch unreachable;
    }

    pub fn canFlush(s: *const Store, retain: u32) bool {
        return retain == 0 or !s.page_only;
    }

    /// A flush keeps the newest complete states and every prefix page they need; called only between passes.
    pub fn flush(s: *Store, retain: u32) error{UnsupportedRetain}!Cleared {
        if (!s.canFlush(retain)) return error.UnsupportedRetain;
        const before: Cleared = .{ .states = s.tree.snaps, .bytes = s.tree.held() };
        @import("prompt_radix_flush.zig").retain(&s.tree, retain);
        s.shared_keys.clearRetainingCapacity();
        return .{ .states = before.states - s.tree.snaps, .bytes = before.bytes - s.tree.held() };
    }

    /// The tree may hold `limits` from now on: what passes them goes first.
    pub fn limit(s: *Store, limits: Limits) void {
        s.limits = limits;
        while (s.tree.snaps > limits.snaps) s.tree.evictAt(evict_mod.victim(&s.tree, .{ .tokens = &.{} }, null) orelse break);
        while (s.tree.heldPages() > limits.pages) if (!s.tree.evictLeaf()) break;
    }

    /// Whether anything can be kept.
    pub fn on(s: *const Store) bool {
        return s.limits.pages > 0 and (s.page_only or s.limits.snaps > 0);
    }

    /// The least valuable thing to free: an entry, or for a store without entries an idle leaf; false when none.
    fn evictOne(s: *Store, k: Key, skip: ?*Node) bool {
        if (s.page_only and s.tree.evictLeaf()) return true;
        s.tree.evictAt(evict_mod.victim(&s.tree, k, skip) orelse return false);
        return true;
    }

    /// Make one saved-state slot available before a checked disk state is imported.
    pub fn diskRoom(s: *Store, q: Query) bool {
        while (!s.page_only and s.tree.snaps >= s.limits.snaps) {
            if (!s.evictOne(keyOf(q, q.prompt_len), null)) return false;
        }
        return true;
    }

    /// The deepest state (an end or a tail) `prompt` resumes exactly: its words and lookahead a prefix, a token left.
    pub fn find(s: *const Store, q: Query) ?Found {
        const prompt = q.key;
        if (!s.on() or prompt.len < s.past() + 1) return null;
        const k = keyOf(q, prompt.len);
        const limit_at = prompt.len - s.past();
        const end: ?Found = if (s.tree.deepest(k, limit_at / s.rules.page * s.rules.page, s.resumable(q))) |n| .{ .node = n } else null;
        if (!s.tails) return end;
        const tail = s.tree.deepestTail(k, limit_at, s.resumable(q)) orelse return end;
        return if (end == null or tail.at() > end.?.at()) tail else end;
    }

    /// Restores the longest state `prompt` resumes into `owner`, its pages into `adopt` (held once more); plans marks.
    pub fn begin(s: *Store, a: Allocator, q: Query, history_len: u32, shared: []const u32, owner: ?*anyopaque, adopt: *std.ArrayList(u32)) !Plan {
        const prompt = q.key;
        if (!s.on()) return .{ .marks = try a.alloc(u32, 0) };
        if (!sched.keyed(q)) { // a key that does not name the prompt's rows one word each reuses and keeps nothing
            s.tree.counts.misses += 1;
            note("a key of {d} words for a prompt of {d}: nothing reused or kept", .{ q.key.len, q.prompt_len });
            return .{ .marks = try a.alloc(u32, 0) };
        }
        if (s.disk) |d| if (!d.external_restore) d.restore(q);
        if (s.page_only) return s.beginPages(a, q, history_len, shared, adopt);
        const found = s.find(q);
        if (found == null) s.tree.counts.misses += 1;
        const resume_at: u32 = if (found) |f| f.at() else 0;
        const planned = try s.marks(a, q, resume_at, history_len, shared, if (found) |f| f.entry().last else &.{});
        const marks_ = try s.fitting(a, planned);
        errdefer a.free(marks_);
        for (shared) |w| { // the shared cuts this pass keeps: their states serve other conversations too
            const cut = sched.markAt(s.cuts(), q, w) orelse continue;
            if (std.mem.indexOfScalar(u32, marks_, cut) != null) s.noteShared(keyOf(q, cut + s.rules.lookahead));
        }
        s.reserve(q, if (found) |f| f.node else null, marks_);
        var out: Plan = .{ .marks = marks_ };
        if (found) |f| {
            const ok = if (s.restore(owner, f)) |_| true else |err| blk: {
                note("restoring {d} tokens failed ({s}); prefilling from the start", .{ f.at(), @errorName(err) });
                break :blk false;
            };
            if (ok) try s.hand(a, f, adopt, &out);
            s.resumed(f, prompt, ok);
        }
        return out;
    }

    /// The path to `f` into `adopt` (held once more), its retained parts and copies (its tail's too) into `out`.
    fn hand(s: *Store, a: Allocator, f: Found, adopt: *std.ArrayList(u32), out: *Plan) !void {
        const had = adopt.items.len;
        try s.tree.take(f.node, adopt);
        out.from = f.at();
        const e = f.entry();
        if (e.parts.len == 0 and e.tail == null) return;
        const extra = if (e.tail) |tl| tl.ids.len else 0;
        const handed = s.decl.handOut(&s.tree, a, f.at(), e.parts, extra) catch |err| {
            for (adopt.items[had..]) |id| s.tree.pages.vtable.release(s.tree.pages.ptr, id); // this begin's
            adopt.shrinkRetainingCapacity(had);
            out.from = 0;
            return err;
        };
        if (e.tail) |tl| tail_mod.handOut(&s.tree, tl, s.prefixGroup(), f.node.end / s.rules.page, handed.copies[handed.copies.len - extra ..]);
        out.parts = handed.parts;
        out.copies = handed.copies;
    }

    /// `begin` for a store with no checkpoint: the deepest matched page edge, its path adopted, nothing restored.
    fn beginPages(s: *Store, a: Allocator, q: Query, history_len: u32, shared: []const u32, adopt: *std.ArrayList(u32)) !Plan {
        const prompt = q.key;
        const limit_at = if (prompt.len < s.past() + 1) 0 else (prompt.len - s.past()) / s.rules.page * s.rules.page;
        const hit: ?tree_mod.Hit = if (limit_at == 0) null else s.tree.deepestPage(keyOf(q, prompt.len), limit_at, s.resumable(q));
        var from: u32 = if (hit) |h| h.at(&s.tree) else 0;
        // a tail past the deepest edge: it is an entry, so it resumes as one
        const tail: ?Found = if (s.tails) s.find(q) else null; // a page-only store's entries are tails
        const deeper = if (tail) |f| f.at() > from else false;
        if (deeper) from = tail.?.at();
        const planned = try s.marks(a, q, from, history_len, shared, if (deeper) tail.?.entry().last else &.{});
        const marks_ = try s.fitting(a, planned);
        errdefer a.free(marks_);
        const pin: ?*Node = if (deeper) tail.?.node else if (hit) |h| h.node else null;
        if (pin) |n| n.pins += 1; // the room made for the marks never prunes the path this pass resumes
        s.reserve(q, if (deeper) pin else null, marks_);
        if (pin) |n| n.pins -= 1;
        var out: Plan = .{ .marks = marks_ };
        if (deeper) {
            try s.hand(a, tail.?, adopt, &out);
            s.resumed(tail.?, prompt, true);
            return out;
        }
        const h = hit orelse {
            s.tree.counts.misses += 1;
            return out;
        };
        try s.tree.takeTo(h, adopt);
        s.tree.counts.hits += 1;
        out.from = from;
        return out;
    }

    /// The state `f` names into `owner`, snapshot then copied parts; pinned, so reclaim cannot evict its own source.
    fn restore(s: *Store, owner: ?*anyopaque, f: Found) !void {
        const n = f.node;
        const e = f.entry();
        n.pins += 1;
        defer n.pins -= 1;
        const family = s.tree.family;
        if (e.saved) |saved| try family.vtable.restore(family.ptr, owner, saved);
        try s.decl.restore(owner, e.parts);
    }

    /// A resume's copies are done (the stream mapped its own pages from them): each source's hold goes back.
    pub fn finish(s: *Store, owner: ?*anyopaque, copies: []const Copy) void {
        if (copies.len == 0) return;
        const h = s.decl.hooks.?;
        h.vtable.fence(h.ptr, owner); // the stream's copies out of the sources complete first
        for (copies) |c| s.tree.pages.vtable.release(s.tree.pages.ptr, c.src);
    }

    /// A restored state: it is now the prompt's (a failed restore drops it).
    pub fn resumed(s: *Store, f: Found, prompt: []const u32, ok: bool) void {
        if (!ok) {
            s.tree.counts.failed += 1;
            return s.tree.evictAt(f);
        }
        const e = f.entry();
        s.tree.clock += 1;
        e.used = s.tree.clock;
        e.hit = true;
        e.branched = e.branched or evict_mod.supersededAt(f, e.born); // a turn several continuations share (re-sent, edited, forked)
        s.tree.counts.hits += 1;
        const last = s.tree.gpa.dupe(u32, prompt) catch return;
        s.tree.gpa.free(e.last);
        e.last = last;
    }

    /// Room for every state the pass keeps, made before it: the snapshots and the new pages of its last mark.
    fn reserve(s: *Store, q: Query, from: ?*Node, marks_: []const u32) void {
        const prompt = q.key;
        if (marks_.len == 0) return;
        const last = marks_[marks_.len - 1];
        var parts_ids: usize = 0; // each mark's parts and tail, as far as they are known before the keep
        var entries: usize = 0;
        for (marks_) |m| {
            parts_ids += s.decl.planIds(&s.tree, m) + s.tailIds(m);
            entries += @intFromBool(!s.page_only or s.addsTail(m));
        }
        while (true) {
            const path_ids = (last / s.rules.page - s.tree.have(keyOf(q, last + s.rules.lookahead))) * s.per();
            const new = path_ids + parts_ids;
            if (s.tree.heldPages() + new <= s.limits.pages and s.tree.snaps + entries <= s.limits.snaps) return;
            if (!s.evictOne(keyOf(q, prompt.len), from)) return;
        }
    }

    /// A kept state a peer could not resume goes, so later prompts do not ask for it again.
    pub fn forget(s: *Store, q: Query, at: u32) void {
        var cut = q;
        cut.key = q.key[0..@min(q.key.len, at + s.past())];
        cut.prompt_len = @intCast(cut.key.len);
        const f = s.find(cut) orelse return;
        if (f.at() != at) return;
        s.tree.counts.failed += 1;
        s.tree.evictAt(f);
    }

    /// A cut's identity: its words, and its namespace, frame and images, so one identity never flags another's state.
    fn sharedKey(k: Key) u64 {
        var h = std.hash.Wyhash.init(0);
        h.update(std.mem.sliceAsBytes(k.tokens));
        if (k.ns.namespace != 0 or k.ns.frame != 0 or k.ns.salt != null or k.images.len > 0) { // text in the default Ns hashes as before
            h.update(std.mem.asBytes(&k.ns.namespace));
            h.update(std.mem.asBytes(&k.ns.frame));
            if (k.ns.salt) |salt| h.update(std.mem.asBytes(&salt));
            for (k.images) |i| if (i.at < k.tokens.len) h.update(std.mem.asBytes(&[_]u64{ i.at, i.tokens, i.gh, i.gw, i.hash }));
        }
        return h.final();
    }

    fn noteShared(s: *Store, key: Key) void {
        const k = sharedKey(key);
        if (std.mem.indexOfScalar(u64, s.shared_keys.items, k) != null) return;
        if (s.shared_keys.items.len == SHARED_KEYS) _ = s.shared_keys.orderedRemove(0);
        s.shared_keys.append(s.tree.gpa, k) catch {};
    }

    /// The marks whose state the limits can hold (a new slice in `a`); the rest are refused now.
    fn fitting(s: *Store, a: Allocator, marks_: []const u32) ![]const u32 {
        defer a.free(marks_);
        var out: std.ArrayList(u32) = .empty;
        errdefer out.deinit(a);
        for (marks_) |m| {
            const ids = m / s.rules.page * s.per() + s.decl.planIds(&s.tree, m) + s.tailIds(m); // the path, the parts' known pages, the tail
            if (ids <= s.limits.pages and (s.page_only or s.limits.snaps > 0)) try out.append(a, m) else {
                s.tree.counts.refused += 1;
                note("kept nothing at {d} tokens: {d} pages pass the limit of {d}", .{ m, ids, s.limits.pages });
            }
        }
        return out.toOwnedSlice(a);
    }

    /// Where a pass from `from` keeps states: the history, then min_gap apart the stable prefix, blocks, last page.
    pub fn marks(s: *const Store, a: Allocator, q: Query, from: u32, history_len: u32, shared: []const u32, previous: []const u32) ![]const u32 {
        const prompt = q.key;
        if (prompt.len < s.rules.min_prompt or prompt.len < 2) return a.alloc(u32, 0);
        var out: std.ArrayList(u32) = .empty;
        errdefer out.deinit(a);
        var want: std.ArrayList(u32) = .empty;
        defer want.deinit(a);
        try want.append(a, history_len);
        if (previous.len > 0) {
            const stable: u32 = @intCast(std.mem.indexOfDiff(u32, previous, prompt) orelse @min(previous.len, prompt.len));
            if (stable > 0 and stable < history_len and stable >= history_len / 2) try want.append(a, stable);
        }
        try want.appendSlice(a, shared);
        if (s.rules.tail and prompt.len > s.past()) try want.append(a, @intCast(prompt.len - s.past()));
        for (want.items, 0..) |w, k| {
            const m = sched.markAt(s.cuts(), q, w) orelse continue; // its chunk start on a page edge (any row with tails)
            if (m <= from or m >= prompt.len or m + s.rules.lookahead > prompt.len) continue;
            if (k > 0) { // the history's mark always; the others only away from it, each other and the resume point
                if (m - from < s.rules.min_gap) continue;
                const near = for (out.items) |o| {
                    if (@max(o, m) - @min(o, m) < s.rules.min_gap) break true;
                } else false;
                if (near) continue;
            }
            if (std.mem.indexOfScalar(u32, out.items, m) == null) try out.append(a, m);
        }
        std.mem.sort(u32, out.items, {}, std.sort.asc(u32));
        return out.toOwnedSlice(a);
    }

    /// At `at` the tree takes the ids of `mine` (page-major, `per` a page) it lacks, and the snapshot; `path` its ids.
    pub fn keep(s: *Store, q: Query, at: u32, owner: ?*anyopaque, mine: []const u32, path: []u32) Kept {
        return s.keepParts(q, at, owner, mine, &.{}, path);
    }

    /// `keep` with retained groups' pages through `at` (one entry a part); at a tail `mine` ends with its partial page.
    pub fn keepParts(s: *Store, q: Query, at: u32, owner: ?*anyopaque, mine: []const u32, retained: []const Retained, path: []u32) Kept {
        const prompt = q.key;
        const t = &s.tree;
        const np = at / s.rules.page; // whole logical pages below `at`
        const r = at % s.rules.page; // rows past them: a tail's (usable refuses them without tails)
        const whole = np * s.per();
        if (!s.on() or !sched.keyed(q) or !sched.usable(s.cuts(), q, at) or at + s.rules.lookahead > prompt.len or mine.len != whole + @intFromBool(r > 0) * s.per() or path.len != whole) return .{ .held = false, .shared = 0 };
        if (at + s.rules.lookahead > (q.prefilled orelse q.prompt_len)) { // only prefilled rows: decoded ones need decode spans
            note("kept nothing at {d} tokens: past the {d} rows this pass prefills", .{ at, q.prefilled orelse q.prompt_len });
            return .{ .held = false, .shared = 0 };
        }
        if (!s.decl.fits(at, retained)) return .{ .held = false, .shared = 0 };
        t.clock += 1;
        const tailed = s.addsTail(at);
        const entry_kept = !s.page_only or tailed; // a page-only store keeps only a tail's entry
        const tokens = prompt[0 .. np * s.rules.page + s.rules.lookahead]; // a page past which the lookahead differs is another page
        const full = keyOf(q, at + s.rules.lookahead);
        const flagged = std.mem.indexOfScalar(u64, s.shared_keys.items, sharedKey(full)) != null;
        while (true) {
            var last: ?*Node = null;
            const got = t.heldPrefix(keyOf(q, tokens.len), np, path, &last);
            // a page-only store: the path is the tree's already
            if (!entry_kept and got == np) return .{ .held = r == 0, .shared = whole };
            const edge: ?*Node = if (got < np) null else if (np == 0) t.root else if (last.?.end == at - r) last else null;
            if (if (edge) |n| same(n, r, full) else null) |e| {
                e.used = t.clock; // the same state again: no copy
                e.shared = e.shared or flagged;
                t.touch(edge.?);
                return .{ .held = true, .shared = whole };
            }
            // every id the keep adds to the holds
            const ids = (np - got) * s.per() + s.decl.ids(t, at, retained) + s.tailIds(at);
            if (t.heldPages() + ids <= s.limits.pages and (!entry_kept or t.snaps + 1 <= s.limits.snaps)) break;
            if (!s.evictOne(keyOf(q, prompt.len), null)) {
                t.counts.refused += 1;
                note("kept nothing at {d} tokens: no room", .{at});
                return .{ .held = false, .shared = got * s.per() };
            }
        }
        const node = t.insert(keyOf(q, tokens.len), mine[0..whole], path) catch |err| return s.fail(at, err, 0);
        if (!entry_kept) {
            if (s.disk) |d| d.kept(q, node);
            t.counts.kept += 1;
            return .{ .held = r == 0, .shared = whole };
        }
        node.pins += 1; // the parts' holds may reclaim: not this node, nor its path
        defer node.pins -= 1;
        if (tailed) node.tails.ensureUnusedCapacity(t.gpa, 1) catch |err| return s.fail(at, err, whole);
        // the path stays whatever follows; the entry is published only whole
        const tl: ?Tail = if (tailed) tail_mod.make(t, s.decl.hooks.?, owner, s.prefixGroup(), full, node.end, r, mine[whole..]) catch |err| return s.fail(at, err, whole) else null;
        const made = s.decl.make(t, owner, at, retained) catch |err| {
            if (tl) |x| tail_mod.free(t, x);
            return s.fail(at, err, whole);
        };
        const family = t.family;
        const saved: ?Saved = if (s.legacy) family.vtable.save(family.ptr, owner, at) catch |err| {
            t.dropParts(made);
            if (tl) |x| tail_mod.free(t, x);
            return s.fail(at, err, whole);
        } else null;
        const last = t.gpa.dupe(u32, prompt) catch {
            if (saved) |sv| family.vtable.drop(family.ptr, sv);
            t.dropParts(made);
            if (tl) |x| tail_mod.free(t, x);
            return s.fail(at, error.OutOfMemory, whole);
        };
        const bytes = if (s.legacy) family.vtable.bytes(family.ptr, at) else 0;
        const e: Entry = .{ .saved = saved, .parts = made, .bytes = bytes, .born = @intCast(prompt.len), .used = t.clock, .last = last, .shared = flagged, .tail = tl };
        if (tailed) node.tails.appendAssumeCapacity(e) else node.entry = e;
        t.snaps += 1;
        if (!tailed) if (s.disk) |d| d.kept(q, node);
        t.counts.kept += 1;
        return .{ .held = true, .shared = whole };
    }

    /// The entry `edge` already holds for a keep `r` rows past it under `full`: at its end, or the tail that matches.
    fn same(edge: *Node, r: u32, full: Key) ?*Entry {
        if (r == 0) return if (edge.entry) |*e| e else null;
        for (edge.tails.items) |*e| if (e.tail.?.r == r and e.tail.?.matches(edge.end, full)) return e;
        return null;
    }

    fn fail(s: *Store, at: u32, err: anyerror, shared: usize) Kept {
        s.tree.counts.failed += 1;
        note("keeping {d} tokens failed ({s}); a later turn prefills them", .{ at, @errorName(err) });
        return .{ .held = false, .shared = shared };
    }

    /// Evicts until `want` pool pages are free and not promised; false when the tree cannot give that many.
    pub fn reclaim(s: *Store, want: usize) bool {
        const pages = s.tree.pages;
        if (pages.vtable.available(pages.ptr) < want) if (s.disk) |d| d.pressure();
        // parts and tails first: their path may be in use
        if (s.decl.specs.len > 0 or s.tails) while (pages.vtable.available(pages.ptr) < want) {
            s.tree.evictAt(evict_mod.partVictim(&s.tree) orelse break);
        };
        while (pages.vtable.available(pages.ptr) < want) if (!s.tree.evictLeaf()) return false;
        return true;
    }

    /// One log line after a prompt pass: where it resumed, how many states it kept, and what the tree holds.
    pub fn report(s: *const Store, prompt: usize, from: u32, kept: u64) void {
        if (@import("builtin").is_test) return;
        const t = &s.tree;
        std.log.info("prompt cache: {d} tokens, resumed at {d}, kept {d}; {d} states and {d} pages ({d} MiB) of {d} states and {d} pages (hits {d}, misses {d}, evicted {d}, refused {d}, failed {d})", .{ prompt, from, kept, t.snaps, t.heldPages(), t.held() >> 20, s.limits.snaps, s.limits.pages, t.counts.hits, t.counts.misses, t.counts.evicted, t.counts.refused, t.counts.failed });
        if (s.disk) |d| std.log.info("prompt cache disk pages: restored {d}, no page {d}, key mismatch {d}, budget {d}, corrupt {d}, I/O {d}", .{ d.counts.restored, d.counts.no_page, d.counts.key_mismatch, d.counts.budget, d.counts.corrupt, d.counts.io });
    }
};

/// A line on the engine's log; tests stay quiet.
fn note(comptime fmt: []const u8, args: anytype) void {
    if (@import("builtin").is_test) return;
    std.log.warn("prompt cache: " ++ fmt, args);
}

test {
    _ = @import("prompt_radix_test.zig");
    _ = @import("prompt_radix_parts.zig");
    _ = @import("prompt_radix_groups_test.zig");
    _ = @import("prompt_radix_query.zig");
    _ = @import("prompt_radix_query_test.zig");
    _ = @import("prompt_radix_tail_test.zig");
}
