//! Conversation states on disk (--learn-conversations): rows in blocks states share, each state's own parts in a file.
const std = @import("std");
const platform = @import("sys");
const pc = @import("prompt_cache.zig");
const modes = @import("cache_modes.zig");
pub const image = @import("rows_image.zig");
pub const chain = @import("rows_chain.zig");
pub const file = @import("rows_file.zig");
const start_rules = @import("rows_starts.zig");
pub const write = @import("rows_write.zig");
pub const cadence = @import("rows_cadence.zig");
pub const read = @import("rows_read.zig");
const dirs = @import("lanes").learned_dirs;
const expiry = @import("rows_expiry.zig");
const Admission = @import("lanes").learned_disk.Admission;
const Allocator = std.mem.Allocator;
const Name = chain.Name;
const Span = modes.Span;

pub const block_tokens = 256; // 256 rows of every row part (the 27B's keys and values: 16 MiB)

/// What a family gives the store: its kept states' image as parts, and copies out of and into kept states.
pub const Image = struct {
    pub const Header = struct { bytes: usize, check: *const fn ([]const u8) anyerror!void };
    /// An optional pure header check before any state payload or target storage is readied, including read ahead.
    header: ?Header = null,
    /// A state's image at `at`, its parts in order, appended to `out`.
    parts: *const fn (ptr: *anyopaque, at: u32, out: *std.ArrayList(image.Part), a: Allocator) anyerror!void,
    /// Copy into owned `out`; all GPU producers and copies must complete before returning.
    gather: *const fn (ptr: *anyopaque, saved: pc.Saved, ranges: []const image.Range, out: []u8) anyerror!void,
    /// A new kept state of `at` tokens, its image filled by `scatter` and then restored as any other.
    blank: *const fn (ptr: *anyopaque, at: u32) anyerror!pc.Saved,
    /// New storage `blank` takes at `at` (null: the family's ordinary save estimate).
    blank_bytes: ?*const fn (ptr: *anyopaque, at: u32) u64 = null,
    /// Copy `in`, back to back, into `ranges` of `saved`'s image.
    scatter: *const fn (ptr: *anyopaque, saved: pc.Saved, ranges: []const image.Range, in: []const u8) anyerror!void,
    /// Rows may disappear outside cache eviction; stage at the completed keep boundary when true.
    transient: ?*const fn (ptr: *anyopaque, saved: pc.Saved) bool = null,
    /// Whether `saved`'s image can still be read whole (null: always).
    whole: ?*const fn (ptr: *anyopaque, saved: pc.Saved) bool = null,
};

/// A state on disk: its name and position, what it read, its file's bytes and its blocks' (each counted whole).
pub const State = struct {
    name: Name,
    at: u32,
    tokens: []u32, // position plus lookahead
    spans: []Span, // decoded spans through `at`
    starts: []u32, // a planned family's chunk starts below `at`
    own: u64,
    rows: u64,
    used: u64,
    shared: bool,
    written_s: ?i64 = null,
};

/// A block file's bytes, and how many states name it.
pub const Block = struct { bytes: u64, refs: u32 = 0 };

pub const Counts = struct { written: u64 = 0, read: u64 = 0, reads: u64 = 0, writes: u64 = 0, skipped: u64 = 0, failed: u64 = 0, evicted: u64 = 0, verified: u64 = 0, differed: u64 = 0, waited: u64 = 0 };

/// --spill-gib: off (every keep written behind), evicted (evictions and close), finish (both: evictions finish).
pub const Spill = enum { off, evicted, finish };

pub const Options = struct {
    root: []const u8,
    identity: u64, // the family's identity (weights, arithmetic, build); the store's directory is its own hash of it
    cap: u64, // --learn-gib: bytes this identity's directory keeps (--learn-reclaim-others: the root's, every identity together)
    floor: u64, // --learn-min-free-gib
    daily: u64, // --learn-daily-gib: bytes written a day under the root
    reclaim_others: bool = false, // --learn-reclaim-others / TENSORFOLD_LEARN_RECLAIM_OTHERS: siblings count and go, oldest first
    lookahead: u32 = 0,
    planned: bool = false,
    grid: u32 = 0, // a planned family's zero-anchored chunk rows: its starts where a request names none
    spill: Spill = .off,
    sync_writes: bool = false,
    staging_bytes: u64 = 1 << 30,
    longest: u32 = 0, // the longest state the host keeps: the permit takes one whole, within the RAM store's budget
    slots: ?usize = null, // --checkpoint-slots: the RAM store's states at most, beside this one (null: the family's)
    max_age_s: u64 = 0,
    eviction: ?@import("eviction_spill.zig").Options = null,
    cadence: ?cadence.Policy = null, // null reads TF_IMPRINT_MIN_* strictly at open; set overrides in host tests
    compress: ?bool = null, // null inherits store.rules.lossless_compress on attach, else false
};

/// The store under `o`, the RAM store's disk: `o.slots` bounds what it keeps in RAM.
pub fn attach(gpa: Allocator, store: *pc.Store, o: Options) !*Rows {
    var options = o;
    if (options.compress == null) options.compress = store.rules.lossless_compress;
    return @import("prompt_cache_eviction_spill.zig").attach(gpa, store, options, Rows.init, Rows.open);
}

/// Where --spill-gib's states live: $HOME/.cache/tensorfold/spilled, beside the learned states' root.
pub fn spillRoot(a: Allocator) ![]const u8 {
    const home = platform.c.getenv("HOME") orelse return error.RowsDir;
    return std.fmt.allocPrint(a, "{s}/.cache/tensorfold/spilled", .{std.mem.span(home)});
}

pub const Rows = struct {
    gpa: Allocator,
    family: pc.Snapshots, // the kept states' family (its drop frees a state read back that failed)
    img: *const Image,
    root: []u8,
    dir: [:0]u8,
    identity: u64 = 0, // the family's identity as opened (#2349: a handover bundle reopens it under another root)
    keying: chain.Keying,
    grid: u32 = 0,
    cap: u64,
    daily: u64,
    reclaim_others: bool = false, // siblings count against cap and are swept for room (Options.reclaim_others)
    admission: Admission = .{},
    states: std.ArrayList(State) = .empty,
    blocks: std.AutoHashMapUnmanaged(chain.Stem, Block) = .empty,
    queue: std.ArrayList(write.Queued) = .empty, // kept states waiting to be written, newest last (written first)
    job: ?*write.Job = null, // the synchronous writer's borrowed entry
    stage: file.Stage = &.{},
    clock: u64 = 0,
    read_rate: f64 = 2e9, // bytes a second, measured as states are read
    prefill_rate: f64 = 0, // the family's prompt tokens a second (0: none measured yet)
    counts: Counts = .{},
    over: @import("rows_over.zig").Over = .{}, // why the last save found no room under the cap
    turn: u64 = 0, // bytes written since the last report line
    verify: bool = false, // TF_IMPRINT_VERIFY=1: each state written is read back and compared with the RAM state
    spill: Spill = .off,
    file_io: file.IO = .{},
    worker: ?*write.io.Worker = null,
    eviction: ?*@import("eviction_spill.zig").Store = null,
    eviction_store: ?*pc.Store = null,
    staging_bytes: u64 = 1 << 30,
    sliced: write.Sliced = .{},
    sync_writes: bool = false,
    stopped: bool = false,
    flush_clock: ?u64 = null, // a close protects states touched after this clock from older queued saves
    next_job: u64 = 0,
    waiting: ?*pc.Entry = null, // the newest save refused room; while it is next, step waits for a reap
    failures: write.Failures = .{},
    fetch: ?*@import("rows_prefetch.zig").Prefetch = null,
    max_age_s: u64 = 0,
    next_expiry: i64 = 0,
    expiry_clock_warned: bool = false,
    second_sight: @import("rows_second_sight.zig").SecondSight = .{},
    cadence: cadence.Cadence = .{},
    read_cache: @import("rows_read_cache.zig").Cache = .{},
    compress: bool = false,
    compress_ratio: @import("rows_compress_io.zig").Ratio = .{},
    forget_pending: @import("rows_forget.zig").Pending = .{},
    pinned_disk: ?Name = null, // disk state being restored: skipped by disk eviction while making RAM room

    /// The store under `o.root` for `o.identity` (made 0700 when missing); its files are read, unreferenced blocks go.
    pub fn open(gpa: Allocator, family: pc.Snapshots, o: Options) !*Rows {
        const r = try init(gpa, family, o);
        errdefer r.deinit();
        try makePath(gpa, r.dir);
        var dropped: @import("rows_dropped.zig").Dropped = .{};
        defer dropped.flush(); // said even when the open fails part way
        try r.scan(&dropped);
        try r.settle(&dropped);
        r.expire(true);
        r.stamp();
        r.sync_writes = o.sync_writes or (if (platform.c.getenv("TENSORFOLD_ROWS_SYNC")) |v| std.mem.eql(u8, std.mem.span(v), "1") else false);
        r.reclaim_others = o.reclaim_others;
        r.staging_bytes = o.staging_bytes;
        r.next_job = @truncate(@as(u128, @intCast(write.nowNs())));
        r.verify = if (platform.c.getenv("TF_IMPRINT_VERIFY")) |v| v[0] == '1' else false;
        r.compress = @import("prompt_cache_compress.zig").enabledFromEnv(o.compress orelse false);
        r.read_cache.compress = r.compress;
        return r;
    }

    /// A store holding only its names, nothing read: from here `deinit` alone owns `r` and its strings.
    fn init(gpa: Allocator, family: pc.Snapshots, o: Options) !*Rows {
        const img = family.vtable.rows orelse return error.RowsUnsupported;
        const cadence_policy = o.cadence orelse try cadence.Policy.fromEnv();
        const r = try gpa.create(Rows);
        errdefer gpa.destroy(r);
        var h = std.hash.Wyhash.init(0x726f7773);
        h.update(std.mem.asBytes(&o.identity));
        const id = h.final();
        const root = try gpa.dupe(u8, o.root);
        errdefer gpa.free(root);
        const dir = try std.fmt.allocPrintSentinel(gpa, "{s}/{x:0>16}", .{ o.root, id }, 0);
        r.* = .{ .gpa = gpa, .family = family, .img = img, .root = root, .dir = dir, .keying = .{ .identity = id, .block = block_tokens, .lookahead = o.lookahead, .planned = o.planned }, .grid = o.grid, .identity = o.identity, .cap = o.cap, .daily = o.daily, .admission = .{ .floor = o.floor }, .spill = o.spill, .max_age_s = o.max_age_s, .cadence = .{ .policy = cadence_policy } };
        return r;
    }

    pub fn deinit(r: *Rows) void {
        write.stop(r, write.nowNs());
        if (r.eviction) |worker| worker.close();
        if (r.fetch) |f| f.destroy();
        r.read_cache.deinit(r.gpa);
        r.forget_pending.deinit(r.gpa);
        if (r.job) |j| write.abort(r, j);
        for (r.queue.items) |q| r.gpa.free(q.starts);
        r.cadence.deinit(r.gpa);
        for (r.states.items) |*s| freeState(r.gpa, s);
        r.states.deinit(r.gpa);
        r.blocks.deinit(r.gpa);
        r.queue.deinit(r.gpa);
        if (r.stage.len > 0) r.gpa.free(r.stage);
        r.gpa.free(r.dir);
        r.gpa.free(r.root);
        r.gpa.destroy(r);
    }

    fn freeState(gpa: Allocator, s: *State) void {
        gpa.free(s.tokens);
        gpa.free(s.spans);
        gpa.free(s.starts);
    }

    /// A disk restore can need more storage than saving a resident state whose rows stay in the live pool.
    pub fn blankBytes(r: *const Rows, at: u32) u64 {
        return if (r.img.blank_bytes) |f| f(r.family.ptr, at) else r.family.vtable.bytes(r.family.ptr, at);
    }

    /// A staging buffer of at least `bytes` (kept between steps).
    pub fn staged(r: *Rows, bytes: u64) !file.Stage {
        if (r.stage.len >= bytes) return r.stage;
        if (r.stage.len > 0) r.gpa.free(r.stage);
        r.stage = &.{};
        r.stage = try file.stage(r.gpa, bytes);
        return r.stage;
    }

    /// A prompt pass of `tokens` in `ns` moves the rate a disk read is weighed against (under 1,024 tokens: none).
    pub fn prefilled(r: *Rows, tokens: usize, ns: i96) void {
        if (tokens < 1024 or ns <= 0) return;
        const rate = @as(f64, @floatFromInt(tokens)) / (@as(f64, @floatFromInt(ns)) / 1e9);
        r.prefill_rate = if (r.prefill_rate > 0) 0.5 * r.prefill_rate + 0.5 * rate else rate;
    }

    /// Every byte the store holds: its states' files and its blocks.
    pub fn held(r: *const Rows) u64 {
        var n: u64 = 0;
        for (r.states.items) |s| n += s.own;
        var it = r.blocks.valueIterator();
        while (it.next()) |b| n += b.bytes;
        return n;
    }

    /// A state's image parts at `at`, from its family (a's memory).
    pub fn parts(r: *const Rows, a: Allocator, at: u32) ![]image.Part {
        var list: std.ArrayList(image.Part) = .empty;
        errdefer list.deinit(a);
        try r.img.parts(r.family.ptr, at, &list, a);
        if (!image.valid(list.items, at, r.keying.block)) return error.RowsLayout;
        return list.toOwnedSlice(a);
    }

    /// A state's whole blocks (names, groups, bytes), in `out`.
    pub fn wantsOf(r: *const Rows, a: Allocator, s: *const State, out: *std.ArrayList(write.Want)) !void {
        const ps = try r.parts(a, s.at);
        defer a.free(ps);
        try r.blockNames(a, ps, s.tokens, s.spans, s.starts, s.at, out);
    }

    pub fn find(r: *const Rows, name: Name) ?usize {
        for (r.states.items, 0..) |s, i| if (std.mem.eql(u8, &s.name, &name)) return i;
        return null;
    }

    /// The names of a state's whole blocks, every group, in `out` (a's memory).
    pub fn blockNames(r: *const Rows, a: Allocator, layout: []const image.Part, tokens: []const u32, spans: []const Span, starts: []const u32, at: u32, out: *std.ArrayList(write.Want)) !void {
        var gbuf: [8]u32 = undefined;
        for (try image.groups(layout, &gbuf)) |g| {
            const w = image.wholeBlocks(at, r.keying.block, g);
            if (w.end == 0) continue;
            const names = try a.alloc(Name, w.end);
            defer a.free(names);
            const planned_starts = try withAt(a, starts, at, r.keying.planned);
            defer a.free(planned_starts);
            chain.blocks(r.keying, tokens, spans, planned_starts, at, g, w.end, names);
            for (names[w.first..w.end], w.first..) |n, k| try out.append(a, .{ .name = n, .window = g, .k = @intCast(k), .bytes = image.blockBytes(layout, r.keying.block, g) + @sizeOf(file.Trailer) });
        }
    }

    /// A state's block names named again, each block's refs moved by `delta`.
    pub fn ref(r: *Rows, wants: []const write.Want, delta: i2) void {
        for (wants) |w| if (r.blocks.getPtr(chain.stem(w.name))) |b| {
            if (delta > 0) b.refs += 1 else b.refs -|= 1;
        };
    }

    /// State `i` forgotten: its file, and every block no other state names.
    pub fn remove(r: *Rows, i: usize) void {
        write.fence(r);
        var s = r.states.orderedRemove(i);
        defer freeState(r.gpa, &s);
        unlinkName(r.dir, s.name, ".st");
        r.read_cache.invalidate(r.gpa, s.name, .state);
        var wants: std.ArrayList(write.Want) = .empty;
        defer wants.deinit(r.gpa);
        r.wantsOf(r.gpa, &s, &wants) catch {};
        r.ref(wants.items, -1);
        r.collect();
    }

    /// Blocks no state names are deleted (a write that lost its entry, or the last state that named them).
    pub fn collect(r: *Rows) void {
        var gone: std.ArrayList(chain.Stem) = .empty;
        defer gone.deinit(r.gpa);
        var it = r.blocks.iterator();
        while (it.next()) |kv| if (kv.value_ptr.refs == 0 and !write.wanted(r, kv.key_ptr.*)) gone.append(r.gpa, kv.key_ptr.*) catch {};
        if (gone.items.len > 0) write.fence(r);
        for (gone.items) |n| {
            r.file_io.unlinkName(r.dir, n, ".blk") catch continue;
            r.read_cache.invalidateStem(r.gpa, n);
            _ = r.blocks.remove(n);
        }
    }

    /// The disk state reaching furthest into `prompt` past `longer_than`: its tokens a prefix, spans and starts equal.
    pub fn best(r: *const Rows, prompt: []const u32, starts: []const u32, spans: []const Span, longer_than: u32) ?usize {
        var out: ?usize = null;
        for (r.states.items, 0..) |*s, i| {
            if (s.at <= longer_than) continue;
            if (out != null and s.at <= r.states.items[out.?].at) continue;
            if (!r.matches(s, prompt, starts, spans)) continue;
            out = i;
        }
        return out;
    }

    pub fn matches(r: *const Rows, s: *const State, prompt: []const u32, starts: []const u32, spans: []const Span) bool {
        if (s.tokens.len > prompt.len or s.at >= prompt.len) return false;
        if (!std.mem.eql(u32, prompt[0..s.tokens.len], s.tokens) or !modes.equal(s.spans, spans, s.at)) return false;
        if (r.keying.planned and starts.len == 0 and r.grid > 0) return s.at % r.grid == 0 and start_rules.onGrid(s.starts, s.at, r.grid);
        return !r.keying.planned or start_rules.sameBelow(starts, s.starts, s.at);
    }

    /// State `i` was used now: the newest for eviction.
    pub fn touch(r: *Rows, i: usize) void {
        r.clock += 1;
        r.states.items[i].used = r.clock;
    }

    pub const overCap = expiry.overCap;
    pub fn estimateBytes(r: *const Rows, raw_bytes: u64) u64 {
        return if (r.compress) r.compress_ratio.estimate(raw_bytes) else raw_bytes;
    }
    /// Room for `bytes` more under the cap: other identities first (least recently opened), then this one's by value.
    pub fn room(r: *Rows, bytes: u64) bool {
        const others = if (r.reclaim_others) r.over.total(dirs.sizeOthers(r.root, r.dir, &r.over.bad)) orelse return false else 0;
        r.over = .weigh(others, r.held(), bytes, r.cap);
        if (bytes > r.cap) return false;
        var over = (others + r.held() + bytes) -| r.cap;
        if (over == 0) return true;
        if (r.reclaim_others) over = expiry.reclaimOthers(r, over) orelse return false;
        while (over > 0) {
            const i = r.victim() orelse return r.over.none();
            const before = r.held();
            r.remove(i);
            over -|= before - r.held();
            r.counts.evicted += 1;
        }
        return true;
    }

    /// The state worth least: tokens saved per byte only it holds (its file, blocks no other names), over 1 + its age.
    fn victim(r: *const Rows) ?usize {
        var out: ?usize = null;
        if (r.spill == .evicted) { // --spill-gib alone: the least recently used first
            for (r.states.items, 0..) |s, i| {
                if (@import("rows_pin.zig").diskProtected(r, &s)) continue;
                if (out == null or s.used < r.states.items[out.?].used) out = i;
            }
            return out;
        }
        var worst: f64 = std.math.inf(f64);
        var wants: std.ArrayList(write.Want) = .empty;
        defer wants.deinit(r.gpa);
        for (r.states.items, 0..) |*s, i| {
            if (@import("rows_pin.zig").diskProtected(r, s)) continue;
            wants.clearRetainingCapacity();
            r.wantsOf(r.gpa, s, &wants) catch {};
            var only = s.own;
            for (wants.items) |w| if (r.blocks.get(chain.stem(w.name))) |b| if (b.refs <= 1) {
                only += b.bytes;
            };
            const age: f64 = @floatFromInt(r.clock -| s.used);
            const v = @as(f64, @floatFromInt(s.at)) / @as(f64, @floatFromInt(@max(only, 1))) / (1 + age);
            if (v < worst) {
                worst = v;
                out = i;
            }
        }
        return out;
    }

    /// Whether `bytes` more fit today's write budget (root/written: the day and its bytes, every identity together).
    pub fn budget(r: *const Rows, bytes: u64) bool {
        const w = r.written();
        return w.bytes + bytes <= r.daily;
    }

    const Day = struct { day: u64, bytes: u64 };

    pub fn written(r: *const Rows) Day {
        const today = dayNow();
        var buf: [1100]u8 = undefined;
        const p = std.fmt.bufPrintSentinel(&buf, "{s}/written", .{r.root}, 0) catch return .{ .day = today, .bytes = std.math.maxInt(u64) };
        const fd = platform.c.open(p, .{ .ACCMODE = .RDONLY, .NOFOLLOW = true }, @as(platform.c.mode_t, 0));
        if (fd < 0) return .{ .day = today, .bytes = 0 };
        defer _ = platform.c.close(fd);
        var d: Day = undefined;
        if (platform.c.pread(fd, std.mem.asBytes(&d), @sizeOf(Day), 0) != @sizeOf(Day) or d.day != today) return .{ .day = today, .bytes = 0 };
        return d;
    }

    /// `bytes` written now count against today's budget.
    pub fn spent(r: *Rows, bytes: u64) void {
        r.counts.written += bytes;
        r.turn += bytes;
        var d = r.written();
        d.bytes +|= bytes;
        var buf: [1100]u8 = undefined;
        const p = std.fmt.bufPrintSentinel(&buf, "{s}/written", .{r.root}, 0) catch return;
        const fd = platform.c.open(p, .{ .ACCMODE = .WRONLY, .CREAT = true, .NOFOLLOW = true }, @as(platform.c.mode_t, 0o600));
        if (fd < 0) return;
        defer _ = platform.c.close(fd);
        _ = platform.c.pwrite(fd, std.mem.asBytes(&d), @sizeOf(Day), 0);
    }

    /// Every state and block of this identity forgotten (DELETE /v1/imprint); the queue too. The bytes freed.
    pub fn forgetAll(r: *Rows) u64 {
        if (r.eviction) |worker| return worker.forget();
        write.fence(r);
        r.read_cache.clear(r.gpa);
        r.forget_pending.clear(r.gpa);
        if (r.job) |j| write.abort(r, j);
        for (r.queue.items) |q| r.gpa.free(q.starts);
        r.queue.clearRetainingCapacity();
        r.cadence.reset(r.gpa);
        const before = r.held();
        for (r.states.items) |*s| {
            unlinkName(r.dir, s.name, ".st");
            freeState(r.gpa, s);
        }
        r.states.clearRetainingCapacity();
        var it = r.blocks.keyIterator();
        while (it.next()) |n| unlinkName(r.dir, n.*, ".blk");
        r.blocks.clearRetainingCapacity();
        if (r.fetch) |f| f.sweep(r, struct {
            fn none(_: *Rows, _: chain.Name) bool {
                return false;
            }
        }.none);
        return before;
    }
    pub const forgetPrefix = @import("rows_forget.zig").forget;
    pub const expire = expiry.expire;

    /// The files under the store's directory: states read back and checked by name, blocks by size; leftovers go.
    fn scan(r: *Rows, dropped: *@import("rows_dropped.zig").Dropped) !void {
        const d = platform.c.opendir(r.dir) orelse return error.RowsDir;
        defer _ = platform.c.closedir(d);
        while (platform.c.readdir(d)) |ent| {
            if (ent.type != platform.c.DT.REG) continue;
            const name = std.mem.sliceTo(&ent.name, 0);
            var buf: [1200]u8 = undefined;
            const p = std.fmt.bufPrintSentinel(&buf, "{s}/{s}", .{ r.dir, name }, 0) catch continue;
            if (std.mem.endsWith(u8, name, ".part")) {
                _ = platform.c.unlink(p);
                continue;
            }
            const n = parseName(name) orelse continue;
            if (std.mem.endsWith(u8, name, ".blk")) {
                const bytes = dirs.fileBytes(p) catch continue;
                try r.blocks.put(r.gpa, n, .{ .bytes = bytes });
            } else if (std.mem.endsWith(u8, name, ".st")) {
                r.readState(p) catch |err| {
                    if (err == error.OutOfMemory) return err;
                    _ = platform.c.unlink(p);
                    dropped.add(err);
                };
            }
        }
    }

    /// A state file's metadata checked against its name, kept for lookups (its payload is checked when read).
    fn readState(r: *Rows, p: [:0]const u8) !void {
        var o = try file.open(p, .state, null);
        defer o.close();
        const m = try file.meta(&o, r.gpa);
        defer r.gpa.free(m);
        if (m.len < 12) return error.RowsRead;
        const counts = std.mem.bytesAsSlice(u32, m[0..12]);
        const nt: usize = counts[0];
        const ns: usize = counts[1];
        const nst: usize = counts[2];
        if (m.len != 12 + 4 * (nt + 2 * ns + nst) or nt == 0) return error.RowsRead;
        var s: State = .{ .name = o.trailer.name, .at = o.trailer.at, .tokens = &.{}, .spans = &.{}, .starts = &.{}, .own = o.trailer.payload + o.trailer.meta + @sizeOf(file.Trailer), .rows = 0, .used = 0, .shared = o.trailer.flags & 1 != 0 };
        errdefer freeState(r.gpa, &s);
        s.tokens = try r.gpa.dupe(u32, @alignCast(std.mem.bytesAsSlice(u32, m[12..][0 .. 4 * nt])));
        s.spans = try r.gpa.dupe(Span, @alignCast(std.mem.bytesAsSlice(Span, m[12 + 4 * nt ..][0 .. 8 * ns])));
        s.starts = try r.gpa.dupe(u32, @alignCast(std.mem.bytesAsSlice(u32, m[12 + 4 * nt + 8 * ns ..][0 .. 4 * nst])));
        if (s.at == 0 or s.tokens.len != @as(usize, s.at) + r.keying.lookahead or o.trailer.block != r.keying.block) return error.RowsRead;
        if (!std.mem.eql(u8, &chain.state(r.keying, s.tokens, s.spans, s.starts, s.at), &s.name)) return error.RowsRead;
        modes.validate(s.spans) catch return error.RowsRead;
        r.clock += 1;
        s.used = r.clock;
        s.written_s = expiry.modified(p, false);
        try r.states.append(r.gpa, s);
    }

    /// Each state's blocks counted; a state missing one, or that its family cannot lay out, goes; then idle blocks.
    fn settle(r: *Rows, dropped: *@import("rows_dropped.zig").Dropped) !void {
        var i: usize = 0;
        while (i < r.states.items.len) {
            const s = &r.states.items[i];
            var wants: std.ArrayList(write.Want) = .empty;
            defer wants.deinit(r.gpa);
            const cause: ?anyerror = if (r.wantsOf(r.gpa, s, &wants)) |_| for (wants.items) |w| {
                if (!r.blocks.contains(chain.stem(w.name))) break @import("rows_dropped.zig").missing;
            } else null else |err| if (err == error.OutOfMemory) return err else err;
            if (cause) |err| {
                dropped.add(err);
                var gone = r.states.orderedRemove(i);
                unlinkName(r.dir, gone.name, ".st");
                freeState(r.gpa, &gone);
                continue;
            }
            r.ref(wants.items, 1);
            s.rows = 0;
            for (wants.items) |w| s.rows += if (r.blocks.get(chain.stem(w.name))) |b| b.bytes else w.bytes;
            i += 1;
        }
        const named = r.blocks.count();
        r.collect();
        dropped.blocks += named - r.blocks.count();
    }

    /// This identity was opened (and wrote): the newest under the root for every identity's sweep.
    pub fn stamp(r: *const Rows) void {
        var path_buf: [1100]u8 = undefined;
        const clock_path = std.fmt.bufPrintSentinel(&path_buf, "{s}/clock", .{r.root}, 0) catch return;
        const now = readWord(clock_path) +| 1;
        writeWord(clock_path, now);
        var used: [1100]u8 = undefined;
        writeWord(std.fmt.bufPrintSentinel(&used, "{s}/used", .{r.dir}, 0) catch return, now);
    }
};

/// A planned request's chunk starts below `at`: its own, else its family's grid's (from `grid`) when it names none.
pub fn startsBelow(r: *const Rows, a: Allocator, starts: []const u32, at: u32) ![]u32 {
    if (!r.keying.planned) return a.alloc(u32, 0);
    if (starts.len == 0 and r.grid > 0) {
        const out = try a.alloc(u32, (at -| 1) / r.grid);
        for (out, 1..) |*x, i| x.* = @intCast(i * r.grid);
        return out;
    }
    var n: usize = 0;
    while (n < starts.len and starts[n] < at) n += 1;
    return a.dupe(u32, starts[0..n]);
}

pub const withAt = chain.withAt;
pub const wallSeconds = expiry.wallSeconds;

const dayNow = expiry.dayNow;

/// A file's stem: the first 16 bytes of its name in hex (32 digits), then `.blk` or `.st`.
fn parseName(name: []const u8) ?chain.Stem {
    if (name.len < 33 or name[32] != '.') return null;
    var n: chain.Stem = undefined;
    _ = std.fmt.hexToBytes(&n, name[0..32]) catch return null;
    return n;
}

/// The file of name `n` (a Name or a Stem) with extension `ext` removed (a missing one is fine).
pub fn unlinkName(dir: []const u8, n: anytype, ext: []const u8) void {
    var buf: [1200]u8 = undefined;
    const p = file.path(&buf, dir, &chain.hex(n), ext, false) catch return;
    _ = platform.c.unlink(p);
}

fn readWord(p: [:0]const u8) u64 {
    const fd = platform.c.open(p, .{ .ACCMODE = .RDONLY }, @as(platform.c.mode_t, 0));
    if (fd < 0) return 0;
    defer _ = platform.c.close(fd);
    var w: u64 = 0;
    return if (platform.c.pread(fd, std.mem.asBytes(&w), 8, 0) == 8) w else 0;
}

fn writeWord(p: [:0]const u8, w: u64) void {
    var buf: [1200]u8 = undefined;
    const part = std.fmt.bufPrintSentinel(&buf, "{s}.part", .{p}, 0) catch return;
    const fd = platform.c.open(part, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true, .NOFOLLOW = true }, @as(platform.c.mode_t, 0o600));
    if (fd < 0) return;
    defer _ = platform.c.close(fd);
    if (platform.c.write(fd, std.mem.asBytes(&w), 8) == 8) _ = platform.c.rename(part, p) else _ = platform.c.unlink(part);
}

const makePath = expiry.makePath;

test {
    _ = @import("rows_all_test.zig");
    _ = @import("rows_second_sight.zig");
    _ = @import("rows_read_cache.zig");
}
