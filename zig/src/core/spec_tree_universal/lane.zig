//! Draft trees for a lane backend that only runs chains: a `Trees` field, its vtable through `attach`, an undo.
const std = @import("std");
const Allocator = std.mem.Allocator;
const tree = @import("tree.zig");
const resolve = @import("resolve.zig");

const Chain = resolve.Chain;
const Resolver = resolve.Resolver;

/// The most chains of one tree in one forward: the stream's own lane and seven spare ones.
pub const max_chains = 8;

/// 0, 1, 2, ...: the rows a chain keeps.
const counting: [tree.max_rows]u32 = blk: {
    var rows: [tree.max_rows]u32 = undefined;
    for (&rows, 0..) |*r, i| r.* = @intCast(i);
    break :blk rows;
};

/// What the tree windows so far have cost.
pub const Stats = struct {
    trees: u64 = 0,
    chains: u64 = 0, // chain windows they took
    rows: u64 = 0, // rows those windows ran
    repeated: u64 = 0, // of these, rows an earlier chain of the same tree had run
    hops: u64 = 0, // further forwards, each for a path that left the chains that had run
    spare_wins: u64 = 0, // accepted paths that ran on a spare lane
};

/// `lanes` is the lane engine's module, so this file needs no import that a build module may lack.
pub fn Trees(comptime lanes: type) type {
    const be = lanes.backend;
    const Stream = lanes.Stream;
    const Row = lanes.logprob.Row;
    return struct {
        const Self = @This();

        gpa: Allocator,
        open: std.ArrayList(*Open) = .empty,
        stats: Stats = .{},

        /// Lanes beside a stream's own, each running another chain of its tree in the same forward.
        pub const Spare = struct {
            /// A lane with the stream's state as it stands, drawing as the stream does; null when none is free.
            fork: *const fn (*anyopaque, *Stream) anyerror!?*Stream,
            /// The stream takes the spare lane's state and last window in place of its own.
            adopt: *const fn (*anyopaque, *Stream, *Stream) anyerror!void,
            free: *const fn (*anyopaque, *Stream) void,
        };

        /// What a chain-only backend adds to its verify and keep.
        pub const More = struct {
            /// Put the stream back to where this window, its last verify, began: none of the rows stays.
            undo: *const fn (*anyopaque, be.Window) anyerror!void,
            spare: ?Spare = null,
            rows: u32 = 64, // the most rows one forward takes
            /// A second verify before the keep leaves other streams' windows be; false: no tree in shared rounds.
            again: bool = false,
        };

        pub const Family = struct {
            ptr: *anyopaque,
            verify: *const fn (*anyopaque, []const be.Window, []be.Verified) anyerror!void,
            keep: *const fn (*anyopaque, []const be.Window, []const []const u32) anyerror!void,
            more: More,
        };

        /// A stream's tree window from its verify until the stream's next one; `chain` ran the accepted path.
        const Open = struct {
            stream: *Stream,
            tokens: [tree.max_rows]u32 = undefined,
            resolver: Resolver = undefined,
            chain: Chain = .{},
            waiting: bool = false, // its keep is still to come
        };

        /// One host window in a verify: a chain when `open` is null, else a tree with this forward's chains.
        const Job = struct {
            open: ?*Open = null,
            chains: []Chain = &.{},
            lanes: [max_chains]*Stream = undefined, // each chain's lane, the stream's own first
            n: usize = 0,
            from: usize = 0, // its first window in the forward
        };

        pub fn init(gpa: Allocator) Self {
            return .{ .gpa = gpa };
        }

        pub fn deinit(t: *Self) void {
            for (t.open.items) |o| t.gpa.destroy(o);
            t.open.deinit(t.gpa);
        }

        /// `base` with tree windows, through the `Trees` in field `name` of the backend `B` its `ptr` points to.
        pub fn attach(comptime B: type, comptime name: []const u8, comptime base: be.Backend.VTable, comptime more: More) be.Backend.VTable {
            if (base.verify_issue != null) @compileError("tree windows need a verify that is not split in two");
            const Hooks = struct {
                fn trees(ptr: *anyopaque) *Self {
                    const b: *B = @ptrCast(@alignCast(ptr));
                    return &@field(b, name);
                }
                fn family(ptr: *anyopaque) Family {
                    return .{ .ptr = ptr, .verify = base.verify, .keep = base.keep, .more = more };
                }
                fn verify(ptr: *anyopaque, windows: []const be.Window, out: []be.Verified) anyerror!void {
                    return trees(ptr).verify(family(ptr), windows, out);
                }
                fn keep(ptr: *anyopaque, windows: []const be.Window, paths: []const []const u32) anyerror!void {
                    return trees(ptr).keep(family(ptr), windows, paths);
                }
                fn draft(ptr: *anyopaque, asked: []const be.DraftRequest) anyerror!void {
                    const t = trees(ptr);
                    const list = try t.requests(asked);
                    defer t.gpa.free(list);
                    return base.draft(ptr, list);
                }
                fn proposal(ptr: *anyopaque, asked: []const be.DraftRequest) anyerror!void {
                    const t = trees(ptr);
                    const list = try t.requests(asked);
                    defer t.gpa.free(list);
                    return base.proposal_draft.?(ptr, list);
                }
                fn release(ptr: *anyopaque, s: *Stream) void {
                    trees(ptr).forget(s);
                    base.release(ptr, s);
                }
            };
            var v = base;
            v.verify = Hooks.verify;
            v.keep = Hooks.keep;
            v.draft = Hooks.draft;
            v.release = Hooks.release;
            if (base.proposal_draft != null) v.proposal_draft = Hooks.proposal;
            return v;
        }

        /// `Backend.verify`: chains run as they came, each tree as chains until its accepted path has ended.
        pub fn verify(t: *Self, f: Family, windows: []const be.Window, out: []be.Verified) anyerror!void {
            if (out.len != windows.len) return error.WindowCount;
            var arena: std.heap.ArenaAllocator = .init(t.gpa);
            defer arena.deinit();
            const a = arena.allocator();
            const jobs = try a.alloc(Job, windows.len);
            for (jobs) |*j| j.* = .{};
            errdefer {
                for (windows, jobs) |w, *j| {
                    freeSpares(f, j);
                    if (j.open != null) t.forget(w.stream);
                }
            }
            for (windows, out, jobs) |w, o, *j| {
                if (t.of(w.stream)) |last| if (last.waiting) return error.TreeNotKept;
                t.forget(w.stream);
                if (!branches(w)) continue;
                if (windows.len > 1 and !f.more.again) return error.SharedTrees;
                j.open = try t.begin(w, o);
                j.chains = try a.alloc(Chain, if (f.more.spare == null) 1 else max_chains);
            }
            var wave: usize = 0;
            while (true) : (wave += 1) {
                var room: usize = f.more.rows;
                for (windows, jobs) |w, *j| {
                    if (j.open) |x| {
                        const own = x.resolver.wave(j.chains[0..1], 0);
                        if (own.len > 0) room -|= own[0].n;
                    } else if (wave == 0) room -|= w.rows();
                }
                var list: std.ArrayList(be.Window) = .empty;
                var results: std.ArrayList(be.Verified) = .empty;
                for (windows, out, jobs) |w, o, *j| {
                    j.from = list.items.len;
                    const x = j.open orelse {
                        if (wave > 0) continue;
                        try list.append(a, asChain(w));
                        try results.append(a, o);
                        continue;
                    };
                    try stage(f, x, j, &room);
                    for (j.chains[0..j.n], j.lanes[0..j.n]) |*c, lane| {
                        try list.append(a, try windowOf(a, x, c, lane, w));
                        try results.append(a, .{ .sampled = try a.alloc(u32, c.n), .drafts = try a.alloc(u32, c.n - 1), .rows = try a.alloc(Row, if (o.rows.len > 0) c.n else 0) });
                    }
                }
                if (list.items.len == 0) return;
                try f.verify(f.ptr, list.items, results.items);
                for (out, jobs) |o, *j| {
                    const x = j.open orelse continue;
                    if (j.n == 0) continue;
                    defer freeSpares(f, j);
                    for (j.chains[0..j.n], results.items[j.from..][0..j.n]) |*c, got| {
                        t.stats.chains += 1;
                        t.stats.rows += c.n;
                        for (c.rows()) |row| t.stats.repeated += @intFromBool(x.resolver.picks[row] != resolve.unrun);
                        try x.resolver.take(c, got.sampled);
                        if (o.rows.len > 0) for (c.rows(), got.rows) |row, lp| {
                            o.rows[row] = lp;
                        };
                    }
                    if (!x.resolver.advance()) {
                        try f.more.undo(f.ptr, list.items[j.from]);
                        t.stats.hops += 1;
                        continue;
                    }
                    const won = try x.resolver.winner(j.chains[0..j.n]);
                    if (won > 0) {
                        try f.more.spare.?.adopt(f.ptr, x.stream, j.lanes[won]);
                        t.stats.spare_wins += 1;
                    }
                    x.chain = j.chains[won];
                    x.waiting = true;
                    @memcpy(o.sampled, x.resolver.picks[0..o.sampled.len]);
                    @memcpy(o.drafts, x.tokens[1..o.sampled.len]);
                    t.stats.trees += 1;
                }
            }
        }

        /// `Backend.keep`: a tree's path is the first rows of the chain that ran it, the stream's last window.
        pub fn keep(t: *Self, f: Family, windows: []const be.Window, paths: []const []const u32) anyerror!void {
            if (paths.len != windows.len) return error.WindowCount;
            var arena: std.heap.ArenaAllocator = .init(t.gpa);
            defer arena.deinit();
            const a = arena.allocator();
            const list = try a.alloc(be.Window, windows.len);
            const rows = try a.alloc([]const u32, windows.len);
            for (windows, paths, list, rows) |w, path, *x, *r| {
                x.* = asChain(w);
                r.* = path;
                const o = t.of(w.stream) orelse continue;
                if (!o.waiting) return error.TreeKept;
                r.* = counting[0..try o.resolver.kept(path)];
                x.* = try windowOf(a, o, &o.chain, w.stream, w);
            }
            try f.keep(f.ptr, list, rows);
            for (windows) |w| if (t.of(w.stream)) |o| {
                o.waiting = false;
            };
        }

        /// Requests for a head that reads its stream's last window: a tree's kept rows are its chain's first ones.
        pub fn requests(t: *Self, asked: []const be.DraftRequest) ![]be.DraftRequest {
            const list = try t.gpa.dupe(be.DraftRequest, asked);
            for (list) |*r| if (t.of(r.stream) != null) if (r.rows) |rows| {
                r.rows = counting[0..rows.len];
            };
            return list;
        }

        /// The stream leaves, or runs its next window: its last tree is over.
        pub fn forget(t: *Self, s: *const Stream) void {
            for (t.open.items, 0..) |o, i| if (o.stream == s) {
                t.gpa.destroy(t.open.swapRemove(i));
                return;
            };
        }

        fn of(t: *const Self, s: *const Stream) ?*Open {
            for (t.open.items) |o| if (o.stream == s) return o;
            return null;
        }

        fn begin(t: *Self, w: be.Window, o: be.Verified) !*Open {
            const rows = w.rows();
            if (w.held > 0) return error.HeldTree; // its tokens are still on the device
            if (w.early) return error.EarlyTree;
            if (rows > tree.max_rows or o.sampled.len != rows or o.drafts.len != rows - 1 or (o.rows.len != 0 and o.rows.len != rows)) return error.TreeRows;
            if (w.masks.len % rows != 0) return error.TreeMasks;
            const x = try t.gpa.create(Open);
            errdefer t.gpa.destroy(x);
            x.* = .{ .stream = w.stream };
            x.tokens[0] = w.pending;
            @memcpy(x.tokens[1..rows], w.tokens);
            x.resolver = try .init(x.tokens[0..rows], w.parents);
            try x.resolver.tree.checkDraws(w.positions);
            // rows that never run say so instead of holding whatever the host's memory held
            for (o.rows) |*r| r.* = .{ .token = resolve.unrun, .logprob = std.math.nan(f32) };
            try t.open.append(t.gpa, x);
            return x;
        }

        /// The tree's next chains, each on a lane that stands at the window's start; none once its path has ended.
        fn stage(f: Family, x: *Open, j: *Job, room: *usize) !void {
            const chains = x.resolver.wave(j.chains, room.*);
            if (chains.len == 0) return;
            j.lanes[0] = x.stream;
            j.n = 1;
            for (chains[1..]) |*c| {
                j.lanes[j.n] = try f.more.spare.?.fork(f.ptr, x.stream) orelse return;
                j.n += 1;
                room.* -= c.n;
            }
        }

        fn freeSpares(f: Family, j: *Job) void {
            if (j.n > 1) for (j.lanes[1..j.n]) |lane| f.more.spare.?.free(f.ptr, lane);
            j.n = 0;
        }

        fn branches(w: be.Window) bool {
            const ps = w.parents orelse return false;
            if (ps.len != w.rows()) return true;
            for (ps, 0..) |q, r| if (q != @as(i64, @intCast(r)) - 1) return true;
            return false;
        }

        fn asChain(w: be.Window) be.Window {
            var x = w;
            x.parents = null;
            return x;
        }

        /// Chain `c` of the tree as a window on `lane`, each row with the tree row's own token, position and mask.
        fn windowOf(a: Allocator, x: *const Open, c: *const Chain, lane: *Stream, w: be.Window) !be.Window {
            const tokens = try a.alloc(u32, c.n);
            const positions = try a.alloc(u64, c.n);
            const words = w.masks.len / w.rows();
            const masks = try a.alloc(u32, words * c.n);
            for (c.rows(), tokens, positions, 0..) |row, *token, *position, i| {
                token.* = x.tokens[row];
                position.* = w.positions[row];
                @memcpy(masks[i * words ..][0..words], w.masks[row * words ..][0..words]);
            }
            return .{ .stream = lane, .pending = tokens[0], .held = 0, .tokens = tokens[1..], .parents = null, .positions = positions, .masks = masks };
        }
    };
}
