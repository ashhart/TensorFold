//! TF_KV_SHARE=n: a family on the core pool keeps prompts as its pool's pages in one prompt_radix store.
const std = @import("std");
const api = @import("engine_api");
const core = @import("core");
const snaps = @import("snap_rules.zig"); // not cuda_snaps.zig: its tests reach the CUDA families
const radix = api.prompt_radix;
const kv = core.kv_pool;
const hooks = core.kv_prompts;
const Allocator = std.mem.Allocator;

/// Whether the family keeps prompts this way: its load decided so (`kv_share`), else it could and TF_KV_SHARE is set.
pub fn wanted(comptime F: type, loaded: anytype) !bool {
    if (comptime @hasField(@TypeOf(loaded), "kv_share")) return could(F, loaded) and loaded.kv_share == .on;
    return could(F, loaded) and try hooks.sharing() > 0;
}

/// TF_KV_SHARE with --learn-conversations is refused by name, as CUDA's --learn keeps no imprint; false sets `problem`.
pub fn learnAccepts(share: bool, learn: bool, problem: *[]const u8) bool {
    if (share) if (core.kv_prompts.learnRefusal(false, learn)) |why| {
        problem.* = why;
        return false;
    };
    return true;
}

/// Whether TF_KV_SHARE would keep the family's prompts this way: it declares the hooks, and its load could keep them.
pub fn could(comptime F: type, loaded: anytype) bool {
    if (comptime !@hasDecl(F, "share_attach")) return false;
    if (comptime @hasField(@TypeOf(loaded), "kv_share")) return loaded.kv_share != .cannot; // as the family decided
    return loaded.layout != null; // its streams are on pages
}

/// What the unpaged store's note on a state past its whole budget adds: the setting, where `could` holds.
pub fn hint(comptime F: type, loaded: anytype) []const u8 {
    return if (could(F, loaded)) "; TF_KV_SHARE=n keeps a prompt's rows as the pool's pages instead of copying them" else "";
}

/// The admitted pages pay for a worst-case blob per requested state and at least one prefix page.
pub const TailMode = union(enum) {
    existing,
    budget,
    exact: usize, // prefix pages after the blobs

    pub fn choose(comptime F: type, loaded: anytype, plan: ?kv.Plan, limit: ?usize) TailMode {
        if (comptime !@hasDecl(F, "share_tail_pages")) return .existing;
        const n = limit orelse return .existing;
        const per = F.share_tail_pages(loaded.target) orelse return .existing;
        const pages = (plan orelse return .existing).kept / loaded.layout.?.pageBytes();
        if (n == 0 or pages == 0 or per > (pages - 1) / n) return .budget;
        return .{ .exact = pages - n * per };
    }

    /// The load line's cache clause, shaped like `cuda_share.Choice.text`.
    pub fn text(mode: TailMode, a: Allocator, cache: []const u8) ![]const u8 {
        return switch (mode) {
            .existing => cache,
            .budget => std.fmt.allocPrint(a, "{s}, TF_KV_SHARE whole pages (cache budget too small for exact tails)", .{cache}),
            .exact => std.fmt.allocPrint(a, "{s}, TF_KV_SHARE exact tails", .{cache}),
        };
    }
};

/// The store over the family's pool: its pages in the tree, the rest of a state from the family's `snap_*` decls.
pub const Adapter = struct {
    gpa: Allocator,
    pool: *kv.Pool,
    store: radix.Store,
    detach: *const fn (*anyopaque) void,
    target: *anyopaque,
    disk_owner: ?*anyopaque = null,
    disk_free: ?*const fn (Allocator, *anyopaque) void = null,
    /// Whether the family's query keys by the request's salt (`share_salted`): only then may a salted request share.
    salted: bool,

    /// The family's store, its pool's reclaim evicting the tree's idle pages; null: the family has no pool.
    pub fn open(comptime F: type, gpa: Allocator, target: anytype, page_tokens: u32, snap_limit: usize) !?*Adapter {
        return openWithMode(F, gpa, target, page_tokens, snap_limit, .existing);
    }

    pub fn openWithMode(comptime F: type, gpa: Allocator, target: anytype, page_tokens: u32, snap_limit: usize, mode: TailMode) !?*Adapter {
        const pool = F.share_pool(target) orelse return null;
        const x = try gpa.create(Adapter);
        errdefer gpa.destroy(x);
        var rules = snaps.cacheRules(F);
        rules.page = page_tokens;
        if (comptime @hasDecl(F, "share_grid")) {
            rules.planned = true;
            rules.grid = F.share_grid;
        }
        rules.min_gap = 256;
        rules.tail = true;
        const copies: radix.Snapshots = .{ .ptr = target, .vtable = &snaps.Snaps(F, null).vtable };
        const tails = mode == .exact or (@hasDecl(F, "share_snapshot_tails") and F.share_snapshot_tails and snaps.requestStep(F) > 0);
        x.* = .{ .gpa = gpa, .pool = pool, .store = try radix.Store.initGroups(gpa, copies, radix.pagesOf(kv.Pool, pool, pool.page_bytes), rules, .{ .snapshot_tails = tails }, null), .detach = Detach(F).call, .target = target, .salted = @hasDecl(F, "share_salted") and F.share_salted };
        errdefer x.store.deinit();
        x.store.limit(.{ .pages = if (mode == .exact) mode.exact else pool.total(), .snaps = snap_limit });
        try pool.joinReclaim(.{ .ctx = x, .call = reclaim }); // a promise or a hold evicts the tree's idle pages first
        F.share_attach(target, .{ .ctx = x, .vtable = &vtable });
        return x;
    }

    /// TF_KV_SHARE's store kept where a chunk's seam meets a page's edge (kv_prompts.shareGrid), whatever the chunk.
    pub fn openOnGrid(comptime F: type, gpa: Allocator, target: anytype, page_tokens: u32, chunk: u32) !*Adapter {
        const x = (try open(F, gpa, target, page_tokens, try hooks.sharing())).?;
        x.store.rules.planned = true; // a resume's seams are a cold pass's, its tokens too
        x.store.rules.grid = hooks.shareGrid(chunk, page_tokens);
        return x;
    }

    fn Detach(comptime F: type) type {
        return struct {
            fn call(target: *anyopaque) void {
                F.share_attach(target, null);
            }
        };
    }

    /// The family stops calling, the pool's reclaim goes, the tree drops its states and releases its pages.
    pub fn close(x: *Adapter) void {
        x.detach(x.target);
        x.pool.leaveReclaim(x);
        x.store.deinit();
        if (x.disk_owner) |owner| x.disk_free.?(x.gpa, owner);
        x.gpa.destroy(x);
    }

    pub fn prepare(x: *Adapter, s: *@import("lanes").Stream) void {
        if (x.store.disk == null and x.store.shm == null) return;
        if (s.fill_at.load(.acquire) != 0 or s.images.len != 0 or s.audios.len != 0 or s.untaught or s.promptOnly() or s.prompt_logprobs != null) return;
        var q: radix.Query = .of(if (s.key.len > 0) s.key else s.context.items[0..s.prompt_len]);
        q.salt = s.cache_salt;
        q.starts = s.chunks;
        if (x.store.shm) |m| m.restore(q); // what another process shows needs no disk read
        if (x.store.disk) |d| d.restore(q);
    }

    pub fn flush(x: *Adapter) void {
        if (x.store.disk) |d| d.flush();
        if (x.store.shm) |m| m.flush();
    }

    fn of(ctx: *anyopaque) *Adapter {
        return @ptrCast(@alignCast(ctx));
    }

    fn reclaim(ctx: *anyopaque, want: usize) bool {
        return of(ctx).store.reclaim(want);
    }

    fn begin(ctx: *anyopaque, q: hooks.Query, history_len: u32, shared: []const u32, owner: *anyopaque, adopt: *std.ArrayList(u32)) anyerror!hooks.Plan {
        const x = of(ctx);
        const ids = try hooks.imagesAs(radix.Identity, x.gpa, q.images);
        defer x.gpa.free(ids);
        const p = try x.store.begin(x.gpa, query(q, ids), history_len, shared, owner, adopt);
        return .{ .from = p.from, .marks = p.marks, .why = p.why };
    }

    fn keep(ctx: *anyopaque, q: hooks.Query, at: u32, owner: *anyopaque, mine: []const u32, path: []u32) usize {
        const x = of(ctx);
        // nothing kept: a later turn prefills it
        const ids = hooks.imagesAs(radix.Identity, x.gpa, q.images) catch return 0;
        defer x.gpa.free(ids);
        return x.store.keep(query(q, ids), at, owner, mine, path).shared;
    }

    /// The family's query as the store takes it, its images as `ids`.
    fn query(q: hooks.Query, ids: []const radix.Identity) radix.Query {
        return .{ .key = q.key, .prompt_len = q.prompt_len, .images = ids, .frame = q.frame, .namespace = q.namespace, .salt = q.salt, .starts = q.starts, .message_starts = q.message_starts, .prefilled = q.prefilled };
    }

    fn report(ctx: *anyopaque, prompt: usize, from: u32, kept: u64) void {
        of(ctx).store.report(prompt, from, kept);
    }

    fn free(ctx: *anyopaque, marks: []const u32) void {
        of(ctx).gpa.free(marks);
    }

    const vtable: hooks.Prompts.VTable = .{ .begin = begin, .keep = keep, .report = report, .free = free };
};

const testing = std.testing;

/// A family over a real pool whose states are a byte each, its pages its streams' (a host test's stand-in).
const Fake = struct {
    pool: kv.Pool,
    prompts: ?hooks.Prompts = null,
    saved: u8 = 0,
    restored: ?*anyopaque = null,

    fn of(p: *anyopaque) *Fake {
        return @ptrCast(@alignCast(p));
    }
    pub fn share_pool(p: *anyopaque) ?*kv.Pool {
        return &of(p).pool;
    }
    pub fn share_attach(p: *anyopaque, prompts: ?hooks.Prompts) void {
        of(p).prompts = prompts;
    }
    pub fn snap_bytes(_: *anyopaque, _: u32) u64 {
        return 1;
    }
    pub fn snap_save(p: *anyopaque, _: ?*anyopaque, _: u32) anyerror!*anyopaque {
        return @ptrCast(&of(p).saved);
    }
    pub fn snap_restore(p: *anyopaque, _: ?*anyopaque, saved: *anyopaque) anyerror!void {
        of(p).restored = saved;
    }
    pub fn snap_drop(_: *anyopaque, _: *anyopaque) void {}
    pub const snap_lookahead: u32 = 0;
    pub const snap_message_starts: u8 = 4;
};

const RequestFake = struct {
    pub const share_pool = Fake.share_pool;
    pub const share_attach = Fake.share_attach;
    pub const snap_bytes = Fake.snap_bytes;
    pub const snap_save = Fake.snap_save;
    pub const snap_restore = Fake.snap_restore;
    pub const snap_drop = Fake.snap_drop;
    pub const snap_lookahead: u32 = 0;
    pub const snap_grid: u32 = 2048;
    pub const share_snapshot_tails = true;
    pub const request_starts = true;
    pub const request_starts_switch = "TF_GLM_REQUEST_STARTS";
};

test "shared request starts: only the existing opt-in accepts a snapshot-owned tail; never adopts a partial page" {
    const env = @import("sys").env;
    const name = RequestFake.request_starts_switch;
    const old = if (@import("sys").getenv(name)) |v| try testing.allocator.dupeSentinel(u8, v, 0) else null;
    defer if (old) |v| {
        _ = env.setenv(name, v, 1);
        testing.allocator.free(v);
    } else {
        _ = env.unsetenv(name);
    };
    var prompt: [4001]u32 = undefined;
    for (&prompt, 0..) |*v, i| v.* = @intCast(i);
    for ([_]?[:0]const u8{ null, "0", "1" }) |opt| {
        _ = if (opt) |v| env.setenv(name, v, 1) else env.unsetenv(name);
        const on = opt != null and std.mem.eql(u8, opt.?, "1");
        var f: Fake = .{ .pool = try kv.Pool.init(testing.allocator, 16, 1) };
        defer f.pool.deinit();
        const x = (try Adapter.open(RequestFake, testing.allocator, &f, 512, 4)).?;
        var closed = false;
        defer if (!closed) x.close();
        var lease: kv.Lease = .{};
        defer f.pool.finish(&lease);
        try f.pool.promise(&lease, 6);
        try f.pool.cover(&lease, 6, null);
        var q: hooks.Query = .of(&prompt);
        q.starts = &.{ 293, 805, 2853 };
        var owner: u8 = 0;
        for ([_]u32{ 293, 805, 2853 }) |at| {
            const n = at / 512;
            var path: [6]u32 = undefined;
            _ = f.prompts.?.keep(q, at, &owner, lease.ids.items[0..n], path[0..n]);
        }
        var adopt: std.ArrayList(u32) = .empty;
        defer adopt.deinit(testing.allocator);
        defer for (adopt.items) |id| f.pool.release(id);
        const plan = try f.prompts.?.begin(q, 2853, &.{}, &owner, &adopt);
        defer testing.allocator.free(plan.marks);
        try testing.expectEqual(@as(u32, if (on) 2853 else 0), plan.from);
        try testing.expectEqual(@as(usize, if (on) 5 else 0), adopt.items.len);
        if (on) {
            try testing.expectEqual(@as(usize, 3), x.store.tree.snaps);
            try testing.expectEqual(@as(usize, 5), x.store.tree.heldPages());
        }
        for (adopt.items) |id| f.pool.release(id);
        adopt.clearRetainingCapacity();
        f.pool.finish(&lease);
        x.close();
        closed = true;
        try testing.expect(f.pool.idle() and f.pool.available() == 16);
    }
}

test "TF_KV_SHARE's adapter: a kept prompt's pages resume a later one, adopted; closing gives every page back" {
    var f: Fake = .{ .pool = try kv.Pool.init(testing.allocator, 8, 1) };
    defer f.pool.deinit();
    const x = (try Adapter.open(Fake, testing.allocator, &f, 4, 4)).?;
    const p = f.prompts.?;
    const prompt = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 };
    var lease: kv.Lease = .{};
    try f.pool.promise(&lease, 3);
    try f.pool.cover(&lease, 3, null);
    var path: [2]u32 = undefined;
    var owner: u8 = 0;
    try testing.expectEqual(@as(usize, 2), p.keep(.of(&prompt), 8, &owner, lease.ids.items[0..2], &path));
    try testing.expectEqualSlices(u32, lease.ids.items[0..2], &path);
    f.pool.finish(&lease);
    var adopt: std.ArrayList(u32) = .empty;
    defer adopt.deinit(testing.allocator);
    const plan = try p.begin(.of(&prompt), 10, &.{}, &owner, &adopt);
    defer p.free(plan.marks);
    try testing.expectEqual(@as(u32, 8), plan.from);
    try testing.expectEqualSlices(u32, &path, adopt.items);
    try testing.expect(f.restored != null);
    for (adopt.items) |id| f.pool.release(id);
    x.close();
    try testing.expect(f.prompts == null and f.pool.idle() and f.pool.available() == 8);
}

test "TF_KV_SHARE's adapter: a message start is a mark on the page edge below it, where the next turn resumes" {
    var f: Fake = .{ .pool = try kv.Pool.init(testing.allocator, 8, 1) };
    defer f.pool.deinit();
    const x = (try Adapter.open(Fake, testing.allocator, &f, 128, 4)).?;
    defer x.close();
    const p = f.prompts.?;
    var prompt: [1000]u32 = undefined;
    for (&prompt, 0..) |*w, i| w.* = @intCast(i + 1);
    var q: hooks.Query = .of(&prompt);
    q.message_starts = &.{700};
    var owner: u8 = 0;
    var adopt: std.ArrayList(u32) = .empty;
    defer adopt.deinit(testing.allocator);
    const plan = try p.begin(q, 999, &.{}, &owner, &adopt);
    defer p.free(plan.marks);
    try testing.expectEqualSlices(u32, &.{ 640, 896 }, plan.marks); // 700 floors to 640, the history's 999 to 896
    var lease: kv.Lease = .{};
    try f.pool.promise(&lease, 8);
    try f.pool.cover(&lease, 8, null);
    var path: [5]u32 = undefined;
    try testing.expectEqual(@as(usize, 5), p.keep(q, 640, &owner, lease.ids.items[0..5], &path));
    f.pool.finish(&lease);
    var next = prompt;
    next[700] = 0; // the next turn edits the message at 700
    const again = try p.begin(.of(&next), 999, &.{}, &owner, &adopt);
    defer p.free(again.marks);
    try testing.expectEqual(@as(u32, 640), again.from);
    try testing.expectEqualSlices(u32, &path, adopt.items);
    for (adopt.items) |id| f.pool.release(id);
}

test "TF_KV_SHARE's adapter: a picture under the same key words reaches the store, so text pages share and image pages don't" {
    var f: Fake = .{ .pool = try kv.Pool.init(testing.allocator, 8, 1) };
    defer f.pool.deinit();
    const x = (try Adapter.open(Fake, testing.allocator, &f, 4, 4)).?;
    defer x.close();
    const p = f.prompts.?;
    const prompt = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 }; // rows 4..8 an image's, its key words alike for any picture
    const a = [_]hooks.Image{.{ .at = 4, .tokens = 4, .gh = 2, .gw = 2, .hash = 0xa }};
    const b = [_]hooks.Image{.{ .at = 4, .tokens = 4, .gh = 2, .gw = 2, .hash = 0xb }};
    var qa: hooks.Query = .of(&prompt);
    qa.images = &a;
    var qb: hooks.Query = .of(&prompt);
    qb.images = &b;
    var la: kv.Lease = .{};
    defer f.pool.finish(&la);
    try f.pool.promise(&la, 2);
    try f.pool.cover(&la, 2, null);
    var lb: kv.Lease = .{};
    defer f.pool.finish(&lb);
    try f.pool.promise(&lb, 2);
    try f.pool.cover(&lb, 2, null);
    var path: [2]u32 = undefined;
    var owner: u8 = 0;
    try testing.expectEqual(@as(usize, 2), p.keep(qa, 8, &owner, la.ids.items, &path));
    try testing.expectEqual(@as(usize, 2), p.keep(qb, 8, &owner, lb.ids.items, &path));
    try testing.expectEqual(la.ids.items[0], path[0]); // the text page: a's
    try testing.expectEqual(lb.ids.items[1], path[1]); // the image's page: b's own
    var adopt: std.ArrayList(u32) = .empty;
    defer adopt.deinit(testing.allocator);
    const plan = try p.begin(qa, 10, &.{}, &owner, &adopt); // a again resumes a's pages
    defer p.free(plan.marks);
    try testing.expectEqualSlices(u32, la.ids.items, adopt.items);
    for (adopt.items) |id| f.pool.release(id);
}

/// The same family declaring that its share query keys by the request's salt.
const Salted = struct {
    pub const share_pool = Fake.share_pool;
    pub const share_attach = Fake.share_attach;
    pub const snap_bytes = Fake.snap_bytes;
    pub const snap_save = Fake.snap_save;
    pub const snap_restore = Fake.snap_restore;
    pub const snap_drop = Fake.snap_drop;
    pub const share_salted = true;
};

test "TF_KV_SHARE's adapter: a salted request may share only where the family's query keys by salt (share_salted)" {
    var f: Fake = .{ .pool = try kv.Pool.init(testing.allocator, 8, 1) };
    defer f.pool.deinit();
    const plain = (try Adapter.open(Fake, testing.allocator, &f, 4, 4)).?;
    try testing.expect(!plain.salted);
    plain.close();
    const salted = (try Adapter.open(Salted, testing.allocator, &f, 4, 4)).?;
    try testing.expect(salted.salted);
    salted.close();
}

test "TF_KV_SHARE's adapter: a family deciding at load (kv_share) is the host's one decision, whatever TF_KV_SHARE says" {
    const env = @import("sys").env;
    const name = "TF_KV_SHARE";
    const before = if (std.c.getenv(name)) |v| try testing.allocator.dupeSentinel(u8, std.mem.span(v), 0) else null;
    defer {
        if (before) |v| {
            _ = env.setenv(name, v, 1);
            testing.allocator.free(v);
        } else _ = env.unsetenv(name);
    }
    const l: kv.Layout = .{ .fixed_bytes = 0, .token_bytes = 1, .page_tokens = 4, .snap_bytes = 0 };
    const Decided = struct { layout: ?kv.Layout = null, kv_share: enum { cannot, off, on } };
    for ([_]?[*:0]const u8{ null, "4" }) |set| {
        _ = if (set) |v| env.setenv(name, v, 1) else env.unsetenv(name);
        try testing.expect(try wanted(Fake, Decided{ .layout = l, .kv_share = .on }));
        try testing.expect(!try wanted(Fake, Decided{ .layout = l, .kv_share = .off })); // --prompt-cache-gib 0
        try testing.expect(could(Fake, Decided{ .layout = l, .kv_share = .off })); // the unpaged store's hint names it
        try testing.expect(!could(Fake, Decided{ .layout = l, .kv_share = .cannot })); // --tp 2: no hint
        try testing.expect(!try wanted(Fake, Decided{ .layout = l, .kv_share = .cannot }));
    }
}

test "TF_KV_SHARE: a state past the unpaged cache's whole budget names it where the family on pages could keep it" {
    const l: kv.Layout = .{ .fixed_bytes = 0, .token_bytes = 1, .page_tokens = 4, .snap_bytes = 0 };
    const paged: struct { layout: ?kv.Layout } = .{ .layout = l };
    const windows: struct { layout: ?kv.Layout } = .{ .layout = null };
    try testing.expect(std.mem.indexOf(u8, hint(Fake, paged), "TF_KV_SHARE=n") != null);
    try testing.expectEqualStrings("", hint(Fake, windows)); // a window a stream: the store cannot share
    try testing.expectEqualStrings("", hint(struct {}, paged)); // a family without the store's hooks
}

/// The native boundary owns device I/O; the lane host owns only queued file reads.
pub fn prepare(h: anytype, s: *@import("lanes").Stream) void {
    if (h.prompts) |p| p.prepare(s);
}
pub fn flush(h: anytype) void {
    if (h.prompts) |p| p.flush();
}

test "TF_KV_SHARE's adapter: Kolibri resumes 8535 with 16 whole pages" {
    const a = testing.allocator;
    var f: Fake = .{ .pool = try kv.Pool.init(a, 32, 1) };
    defer f.pool.deinit();
    const x = (try Adapter.openWithMode(Fake, a, &f, 512, 2, .{ .exact = 16 })).?;
    defer x.close();
    const p = f.prompts.?;
    var prompt: [8588]u32 = undefined;
    for (&prompt, 0..) |*w, i| w.* = @intCast(i);
    var owner: u8 = 0;
    var adopt: std.ArrayList(u32) = .empty;
    defer adopt.deinit(a);
    const cold = try p.begin(.of(&prompt), 8535, &.{}, &owner, &adopt);
    defer p.free(cold.marks);
    try testing.expectEqualSlices(u32, &.{8535}, cold.marks);
    var lease: kv.Lease = .{};
    defer f.pool.finish(&lease);
    try f.pool.promise(&lease, 17);
    try f.pool.cover(&lease, 17, null);
    var path: [16]u32 = undefined;
    try testing.expectEqual(@as(usize, 16), p.keep(.of(&prompt), 8535, &owner, lease.ids.items[0..16], &path));
    prompt[8535] += 1;
    const hit = try p.begin(.of(&prompt), 8535, &.{}, &owner, &adopt);
    defer p.free(hit.marks);
    defer for (adopt.items) |id| f.pool.release(id);
    try testing.expectEqual(@as(u32, 8535), hit.from);
    try testing.expectEqualSlices(u32, lease.ids.items[0..16], adopt.items);
    try testing.expectEqual(@as(u32, 1), f.pool.holders(lease.ids.items[16]));
    try testing.expectEqual(@as(usize, 16), x.store.tree.heldPages());
}

test "TF_KV_SHARE's adapter: differing tails cannot cross-hit" {
    const a = testing.allocator;
    var f: Fake = .{ .pool = try kv.Pool.init(a, 8, 1) };
    defer f.pool.deinit();
    const x = (try Adapter.openWithMode(Fake, a, &f, 512, 2, .{ .exact = 2 })).?;
    defer x.close();
    const p = f.prompts.?;
    var prompt: [520]u32 = @splat(1);
    var owner: u8 = 0;
    var lease: kv.Lease = .{};
    defer f.pool.finish(&lease);
    try f.pool.promise(&lease, 2);
    try f.pool.cover(&lease, 2, null);
    var path: [1]u32 = undefined;
    for ([_]u32{ 512, 515 }) |at| _ = p.keep(.of(&prompt), at, &owner, lease.ids.items[0..1], &path);
    var peers: [2]kv.Lease = @splat(.{});
    defer for (&peers) |*peer| f.pool.finish(peer);
    for (&peers, 0..) |*peer, i| {
        prompt[514] = @intCast(i + 1);
        var adopt: std.ArrayList(u32) = .empty;
        defer adopt.deinit(a);
        const hit = try p.begin(.of(&prompt), 515, &.{}, &owner, &adopt);
        defer p.free(hit.marks);
        try f.pool.adopt(peer, adopt.items);
        try testing.expectEqual(@as(u32, if (i == 0) 515 else 512), hit.from);
        try f.pool.promise(peer, 1);
        try f.pool.cover(peer, 2, null);
    }
    try testing.expect(peers[0].ids.items[0] == peers[1].ids.items[0]);
    try testing.expect(peers[0].ids.items[1] != peers[1].ids.items[1]);
}
