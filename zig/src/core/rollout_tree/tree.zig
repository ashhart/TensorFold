//! The scheduler of one rollout tree: which branch starts next, from which pinned fork, and what each one leaves.
const std = @import("std");
const Allocator = std.mem.Allocator;
const Sampling = @import("lanes").Sampling;
const Key = @import("keys.zig").Key;
const merkle = @import("merkle.zig");
const rc = @import("receipt.zig");
const Digest = rc.Digest;

/// A branch's number, in the order its caller added them; the trunk, the text all of them share, is 0.
pub const Id = u32;
pub const trunk: Id = 0;

pub const Limits = struct {
    /// Requests in flight at once.
    width: u32,
    /// Forks held at once, the trunk's among them. 0: none, and every branch prefills the tokens it shares.
    pins: u32,
};

/// The fork on one node's text. A lost one opens again under the next `fill`, so no two forks share a name.
pub const Pin = struct { node: Id, fill: u32 };

pub const Start = struct {
    id: Id,
    /// The fork its request names, so it prefills nothing the fork holds; null only when no fork is above it.
    from: ?Pin,
};

/// What the caller does next. A `cancel` and a `drop` are done at once; the other two are requests to send.
pub const Step = union(enum) {
    /// End this pruned branch's request; its `ended` or `failed` still follows.
    cancel: Id,
    /// Close this fork: it was lost, or no branch left would start from it. Each fork that opened gets one.
    drop: Pin,
    /// Prefill this node's text once and open a fork on it, then call `filled` or `unfilled`.
    fill: Start,
    /// Run this branch, then call `ended` or `failed`.
    run: Start,
};

pub const State = enum { waiting, running, done, pruned };

const Node = struct {
    parent: Id,
    /// Its seed and its depth.
    key: Key,
    index: u32,
    state: State = .waiting,
    /// What it adds to its parent's text before it draws, and what it drew: the tree's own copies.
    given: []const u32,
    drawn: []const u32 = &.{},
    /// The digest of its text: its prompt, and what it drew once it is done.
    text: rc.Ids = .{},
    ended: rc.Branch = undefined,
    receipt: Digest = undefined,
    /// A request of its own is in flight, even if it was pruned since.
    busy: bool = false,
    /// It was pruned: it takes no more branches.
    cut: bool = false,
    cancelled: bool = false,
    pin: enum { none, filling, open, lost, refused } = .none,
    fill: u32 = 0,
};

pub const Stats = struct {
    /// Requests sent for branches and for fills, and those that ended without a result.
    runs: u32 = 0,
    fills: u32 = 0,
    failures: u32 = 0,
    /// The prompt tokens of all those requests, and how many of them a kept state stood in for.
    prompt_tokens: u64 = 0,
    resumed_tokens: u64 = 0,
};

pub const InitError = error{ EmptyTrunk, OutOfMemory };
pub const BranchError = error{ Unfinished, Pruned, Taken, TooLong, OutOfMemory };

/// One tree, on one thread. Its tokens and receipts depend on the branches asked for, never on limits or timing.
pub const Tree = struct {
    gpa: Allocator,
    spec: rc.Spec,
    limits: Limits,
    nodes: std.ArrayList(Node) = .empty,
    /// Every node in path order: a branch comes right after its parent, before its parent's later branches.
    order: std.ArrayList(Id) = .empty,
    /// Requests in flight.
    running: u32 = 0,
    stats: Stats = .{},

    /// A tree of the trunk alone: `prompt` is what every branch repeats, and ended from the start.
    pub fn init(gpa: Allocator, spec: rc.Spec, limits: Limits, prompt: []const u32) InitError!Tree {
        if (prompt.len == 0) return error.EmptyTrunk;
        var t: Tree = .{ .gpa = gpa, .spec = spec, .limits = limits };
        errdefer t.deinit();
        try t.order.append(gpa, trunk);
        try t.nodes.ensureUnusedCapacity(gpa, 1);
        const key: Key = .{ .seed = if (spec.sampling) |s| s.seed else 0 };
        var root: Node = .{ .parent = trunk, .key = key, .index = 0, .given = try gpa.dupe(u32, prompt) };
        root.state = .done;
        root.text.add(prompt);
        root.receipt = rc.trunk(spec, root.text);
        t.nodes.appendAssumeCapacity(root);
        return t;
    }

    pub fn deinit(t: *Tree) void {
        for (t.nodes.items) |n| {
            t.gpa.free(n.given);
            t.gpa.free(n.drawn);
        }
        t.nodes.deinit(t.gpa);
        t.order.deinit(t.gpa);
        t.* = undefined;
    }

    /// Adds branch `index` of an ended one: its prompt is that one's text and then `given`, which may be empty.
    pub fn branch(t: *Tree, parent: Id, index: u32, given: []const u32) BranchError!Id {
        const p = &t.nodes.items[parent];
        if (p.cut) return error.Pruned;
        if (p.state != .done) return error.Unfinished;
        if (@as(u64, p.text.n) + given.len + t.spec.max_new > std.math.maxInt(u32)) return error.TooLong;
        const place = try t.placeOf(parent, index);
        const own = try t.gpa.dupe(u32, given);
        errdefer t.gpa.free(own);
        var n: Node = .{ .parent = parent, .key = p.key.branch(index), .index = index, .given = own, .text = p.text };
        n.text.add(given);
        try t.order.ensureUnusedCapacity(t.gpa, 1);
        try t.nodes.append(t.gpa, n);
        const id: Id = @intCast(t.nodes.items.len - 1);
        t.order.insertAssumeCapacity(place, id);
        return id;
    }

    /// Drops all unfinished work at and below `id`, which takes no more branches; what ended keeps its receipt.
    pub fn prune(t: *Tree, id: Id) void {
        const depth = t.nodes.items[id].key.depth;
        for (t.order.items[t.rank(id)..], 0..) |x, i| {
            const n = &t.nodes.items[x];
            if (i > 0 and n.key.depth <= depth) break; // past the last branch below it
            n.cut = true;
            if (n.state == .done or n.state == .pruned) continue;
            n.state = .pruned;
            t.sign(n, .pruned);
        }
    }

    /// What to do next, or null when nothing can start until a request ends or a branch is added.
    pub fn next(t: *Tree) ?Step {
        for (t.nodes.items, 0..) |*n, i| if (n.state == .pruned and n.busy and !n.cancelled) {
            n.cancelled = true;
            return .{ .cancel = @intCast(i) };
        };
        if (t.spare()) |id| {
            t.nodes.items[id].pin = .none;
            return .{ .drop = .{ .node = id, .fill = t.nodes.items[id].fill } };
        }
        if (t.running >= t.limits.width) return null;
        for (t.order.items) |id| {
            const n = &t.nodes.items[id];
            if (n.state != .waiting) continue;
            if (t.toFill(n.parent)) |x| {
                const p = &t.nodes.items[x];
                if (p.pin != .none) continue; // the branches that wait for it leave room to the others
                p.pin = .filling;
                p.fill += 1;
                t.stats.fills += 1;
                return .{ .fill = t.start(x, if (x == trunk) null else t.above(p.parent)) };
            }
            n.state = .running;
            n.busy = true;
            t.stats.runs += 1;
            return .{ .run = t.start(id, t.above(n.parent)) };
        }
        return null;
    }

    /// The node whose fork `parent`'s waiting branches should have first, or null when they start without it.
    fn toFill(t: *const Tree, parent: Id) ?Id {
        if (t.limits.pins == 0) return null;
        const p = &t.nodes.items[parent];
        if (p.pin == .filling) return parent;
        if (t.nodes.items[trunk].pin != .open) return if (t.above(parent) == null) trunk else null;
        if (p.pin != .none or t.held() >= t.limits.pins) return null;
        var waiting: usize = 0; // one branch alone prefills its parent's text as cheaply as a fill does
        for (t.nodes.items[1..]) |*n| waiting += @intFromBool(n.parent == parent and n.state == .waiting);
        return if (waiting > 1) parent else null;
    }

    /// The nearest open fork at `id` or above it.
    fn above(t: *const Tree, id: Id) ?Pin {
        var i = id;
        while (true) : (i = t.nodes.items[i].parent) {
            const n = &t.nodes.items[i];
            if (n.pin == .open) return .{ .node = i, .fill = n.fill };
            if (i == trunk) return null;
        }
    }

    fn held(t: *const Tree) usize {
        var n: usize = 0;
        for (t.nodes.items) |*x| n += @intFromBool(x.pin == .open or x.pin == .filling);
        return n;
    }

    /// A lost fork, or an open one no unfinished branch would start from; the trunk's stays until it is pruned.
    fn spare(t: *const Tree) ?Id {
        for (t.nodes.items, 0..) |*p, i| {
            const id: Id = @intCast(i);
            if (p.pin == .lost) return id;
            if (p.pin != .open or (id == trunk and !p.cut)) continue;
            for (t.nodes.items[1..]) |*n| {
                if (n.state != .waiting and n.state != .running) continue;
                const from = t.above(n.parent) orelse continue;
                if (from.node == id) break;
            } else return id;
        }
        return null;
    }

    fn start(t: *Tree, id: Id, from: ?Pin) Start {
        t.running += 1;
        t.stats.prompt_tokens += t.nodes.items[id].text.n;
        return .{ .id = id, .from = from };
    }

    /// A started request skipped the first `tokens` of its prompt, which a kept state held.
    pub fn resumed(t: *Tree, tokens: u32) void {
        t.stats.resumed_tokens += tokens;
    }

    /// The fork that a `fill` of `id` was sent for is open.
    pub fn filled(t: *Tree, id: Id) void {
        t.leaves();
        t.nodes.items[id].pin = .open;
    }

    /// The `fill` of `id` gave no fork: `again` when its request failed, not when the store refused the fork.
    pub fn unfilled(t: *Tree, id: Id, again: bool) error{TrunkUnpinned}!void {
        t.leaves();
        t.stats.failures += 1;
        const n = &t.nodes.items[id];
        n.pin = if (again) .none else .refused; // a refused node's branches start from the fork above it
        if (id != trunk or again) return;
        for (t.nodes.items[1..]) |*x| if (x.pin == .open) { // a fork further down gives its place to the trunk's
            x.pin = .lost;
            n.pin = .none;
            return;
        };
        if (t.running > 0) return; // tried again when a request ends
        n.pin = .none;
        return error.TrunkUnpinned; // no branch prefills the trunk quietly; the next `next` tries once more
    }

    /// `pin` no longer holds its state (a flush, its time to live); it is opened again for branches that need it.
    pub fn lost(t: *Tree, pin: Pin) void {
        const n = &t.nodes.items[pin.node];
        if (n.pin == .open and n.fill == pin.fill) n.pin = .lost;
    }

    /// Branch `id` drew `drawn` and ended. One pruned meanwhile keeps its empty receipt.
    pub fn ended(t: *Tree, id: Id, drawn: []const u32, finish: rc.Finish) error{ TooLong, OutOfMemory }!void {
        if (t.nodes.items[id].state == .running) try t.recall(id, drawn, finish);
        t.nodes.items[id].busy = false;
        t.leaves();
    }

    /// Branch `id` ended, here or in the process that saved the tree (journal.zig): the same record either way.
    pub fn recall(t: *Tree, id: Id, drawn: []const u32, finish: rc.Finish) error{ TooLong, OutOfMemory }!void {
        if (drawn.len > t.spec.max_new) return error.TooLong;
        const n = &t.nodes.items[id];
        n.drawn = try t.gpa.dupe(u32, drawn);
        n.state = .done;
        t.sign(n, finish);
    }

    /// The request of branch `id` ended without a result: it waits again, and will draw what it would have drawn.
    pub fn failed(t: *Tree, id: Id) void {
        const n = &t.nodes.items[id];
        if (n.state == .running) n.state = .waiting;
        n.busy = false;
        t.stats.failures += 1;
        t.leaves();
    }

    /// One request fewer in flight, a branch's or a fill's.
    fn leaves(t: *Tree) void {
        t.running -= 1;
        const root = &t.nodes.items[trunk];
        if (root.pin == .refused) root.pin = .none; // it may have held the place that the trunk's fork needs
    }

    /// Ends `n`: its receipt covers its prompt and what it drew, and its text goes on over both.
    fn sign(t: *Tree, n: *Node, finish: rc.Finish) void {
        n.ended = .{
            .parent = t.nodes.items[n.parent].receipt,
            .index = n.index,
            .seed = if (t.spec.sampling == null) 0 else n.key.seed,
            .prompt = n.text.digest(),
            .prompt_len = n.text.n,
            .output = rc.Ids.of(n.drawn),
            .output_len = @intCast(n.drawn.len),
            .finish = finish,
        };
        n.receipt = n.ended.receipt();
        n.text.add(n.drawn);
    }

    /// Where a new branch goes in `order`: before its parent's next branch, or after all that is below its parent.
    fn placeOf(t: *const Tree, parent: Id, index: u32) error{Taken}!usize {
        const depth = t.nodes.items[parent].key.depth;
        var i = t.rank(parent) + 1;
        while (i < t.order.items.len) : (i += 1) {
            const n = &t.nodes.items[t.order.items[i]];
            if (n.key.depth <= depth) break;
            if (n.key.depth > depth + 1) continue;
            if (n.index == index) return error.Taken;
            if (n.index > index) break;
        }
        return i;
    }

    /// A node's place in path order.
    pub fn rank(t: *const Tree, id: Id) usize {
        return std.mem.indexOfScalar(Id, t.order.items, id).?;
    }

    pub fn state(t: *const Tree, id: Id) State {
        return t.nodes.items[id].state;
    }

    /// The sampling of branch `id`'s request: the tree's, with the seed that its place gives it.
    pub fn sampling(t: *const Tree, id: Id) ?Sampling {
        var s = t.spec.sampling orelse return null;
        s.seed = t.nodes.items[id].key.seed;
        return s;
    }

    /// The tokens a request of `id` sends: every text above it, then its own; for an ended one, what it drew too.
    pub fn text(t: *const Tree, gpa: Allocator, id: Id) error{OutOfMemory}![]u32 {
        const out = try gpa.alloc(u32, t.nodes.items[id].text.n);
        var end = out.len;
        var i = id;
        while (true) : (i = t.nodes.items[i].parent) {
            const n = &t.nodes.items[i];
            for ([_][]const u32{ n.drawn, n.given }) |part| {
                end -= part.len;
                @memcpy(out[end..][0..part.len], part);
            }
            if (i == trunk) return out;
        }
    }

    /// What ended branch `id` states; its digest is `receipt`.
    pub fn record(t: *const Tree, id: Id) error{Unfinished}!rc.Branch {
        const n = &t.nodes.items[id];
        return if (id != trunk and (n.state == .done or n.state == .pruned)) n.ended else error.Unfinished;
    }

    pub fn receipt(t: *const Tree, id: Id) error{Unfinished}!Digest {
        if (id != trunk) _ = try t.record(id);
        return t.nodes.items[id].receipt;
    }

    /// The digest of the whole tree, once every branch has ended.
    pub fn head(t: *const Tree, gpa: Allocator) error{ Unfinished, OutOfMemory }!Digest {
        for (t.nodes.items) |*n| if (n.state == .waiting or n.state == .running) return error.Unfinished;
        return t.soFar(gpa);
    }

    /// The same digest over the branches that have ended.
    pub fn soFar(t: *const Tree, gpa: Allocator) error{OutOfMemory}!Digest {
        const list = try t.receipts(gpa);
        defer gpa.free(list);
        return rc.head(t.nodes.items[trunk].receipt, @intCast(list.len), merkle.root(list));
    }

    /// The receipts of the ended branches in path order: the leaves under `head`, and what merkle.prove takes.
    pub fn receipts(t: *const Tree, gpa: Allocator) error{OutOfMemory}![]Digest {
        var out: std.ArrayList(Digest) = .empty;
        errdefer out.deinit(gpa);
        for (t.order.items[1..]) |id| if (t.receipt(id)) |r| try out.append(gpa, r) else |_| {};
        return out.toOwnedSlice(gpa);
    }
};
