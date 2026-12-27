//! Paged sessions on the recording device: every attention launch is checked; stand-ins write its rows and ids.
const std = @import("std");
const mtl = @import("metal");
const lanes = @import("lanes");
const fz = @import("replay.zig");
const horizon = @import("horizon.zig");
const recorded = @import("batch_forward_test.zig");
const Backend = @import("backend.zig").Backend;
const Engine = @import("engine.zig").Engine;
const Pool = @import("horizon_page.zig").host_pool.Pool;
const Runtime = @import("fsr_runtime.zig").Runtime;
const Session = @import("session.zig").Session;
const sh = @import("flashnext_memory").shape.qwen4_35b;
const testing = std.testing;
const gpa = testing.allocator;

pub const CAP = 4096;
pub const WINDOW = 2304; // 576 blocks, of which a row reads 512
pub const LAYERS = sh.attentionLayerCount(false);
pub const CHUNK = 256; // most rows of a prompt's step
pub const recording = @hasDecl(mtl, "flashnext_recording");
const ROW = sh.head_dim * 2;
const HEADS = sh.kv_heads;
const WHOLE = fz.KW / 4; // blocks a row reads whole, before its open one

/// One attention launch: a layer's cache write of `rows` rows from row `at`, or the attention that reads them.
pub const Launch = struct { read: bool = false, session: usize, layer: usize, from: usize, at: usize, rows: usize };

/// A launch bound to the wrong rows, by what is wrong with it.
pub const Fault = error{ KeysOfNoLayer, ValuesOfAnotherLayer, IndexKeysElsewhere, PastTheWindow, RowOutOfOrder, AttentionMissing, NothingWritten, KeysOfAnotherSession, ValuesOfAnotherSession, WrongStride, IdsOfAnotherLayer, CountsOfOtherRows, RowsOfAnotherConversation, OutOfMemory };

pub const Rig = struct {
    arena: std.heap.ArenaAllocator,
    tmp: testing.TmpDir,
    home: horizon.Home,
    r: fz.Run,
    fsr: *Runtime,
    m: fz.Model,
    e: Engine,
    kernel: fz.Variant,
    pooler: fz.Variant,
    chooser: fz.Variant,
    copier: fz.Prompt,
    sessions: []Session,
    b: Backend,
    cfg: lanes.Config,
    clock: lanes.fake.FixedClock,
    core: lanes.Engine,
    told: usize, // conversations so far
    whose: []usize, // the conversation each session holds
    next: [][LAYERS]usize, // the row each session's layers take next
    waiting: std.ArrayList(Launch), // cache writes whose attention has not been launched
    log: std.ArrayList(Launch),
    seen: usize, // launches of `log` a test has looked at
    wrong: ?Fault, // the first launch that was not right; none is checked after it

    /// `n` sessions of CAP tokens, WINDOW of them in memory, and the lane core over them.
    pub fn init(g: *Rig, n: usize) !void {
        g.arena = .init(gpa);
        errdefer g.arena.deinit();
        const a = g.arena.allocator();
        mtl.allocator = a;
        mtl.expected = .{ 6, 32, 6, 32 };
        mtl.wrong = 0;
        g.tmp = testing.tmpDir(.{});
        errdefer g.tmp.cleanup();
        g.home = .{ .gpa = gpa, .dir = g.tmp.dir.handle, .pool = try Pool.create(gpa, testing.io) };
        errdefer g.home.pool.destroy();
        g.kernel = .{ .inputs = try a.dupe([]const u8, &.{ "a", "b", "c" }), .outputs = try a.dupe([]const u8, &.{"o"}), .meta = &.{}, .name = "part", .text = "", .pipe = .{} };
        g.pooler = g.kernel;
        g.pooler.inputs = try a.dupe([]const u8, &.{ "a", "b", "c", "d", "e" });
        g.chooser = g.kernel;
        g.chooser.pipe = .{ .name = "select" };
        g.r = .{ .arena = a, .device = .{}, .queue = .{}, .serial = true, .xnew = true, .fused_xsum = true, .skip = 0xff & ~fz.Run.class("attn"), .argmax_pipe = .{ .name = "argmax" } };
        g.r.shape = sh;
        g.r.has_mtp = false;
        g.r.window = .{ .capacity = CAP, .horizon = .{ .dir = "unused", .window = WINDOW } };
        g.r.horizon = &g.home;
        g.r.kv_pipe = .{ .name = "kv" };
        g.r.router_pipe = .{};
        const draw: mtl.Pipeline = .{ .name = "draw" };
        g.r.draws = .{ .full = draw, .full_ids = draw, .slices = draw, .race = draw, .race_ids = draw, .ck = try g.r.device.buffer(64, fz.opts), .ci = try g.r.device.buffer(64, fz.opts) };
        g.r.rotary_pipe = .{ .name = "tf_rotary_prepare" };
        for ([_][]const u8{ "qa_embed_rows@embed", "q4_attn_prep@att", "q4_attn_parts#[24, 256]", "q4_attn_merge_gate#[24, 16, 256]" }) |role| try recorded.site(&g.r, role);
        for ([_][]const u8{ "q4_hc_norm_none#[10240]", "q4_hc_norm_grouped#[10240]", "q4_hc_norm_plain#[10240]", "qa_ple_lookup@ple", "q4_ple_gate@ple", "q4_ple_conv@ple" }) |role| try recorded.site(&g.r, role);
        const dummy: fz.Buf = .{ .b = try g.r.device.buffer((CHUNK + fz.PLE_TAIL) * sh.wide() * 2, fz.opts) };
        try g.r.shapes.put(a, "Kc_shape", dummy.b); // wide enough for any prompt step
        try g.r.shapes.put(a, "IDS_shape", dummy.b);
        g.fsr = try Runtime.init(&g.r, testing.io, "mtp", null, 42);
        errdefer g.fsr.deinit();
        g.r.fsr = g.fsr;
        var sel: fz.Select = undefined;
        recorded.buffers(&sel, dummy);
        g.r.sel = .{ .pool = &g.pooler, .scores = &g.kernel, .select = &g.chooser, .nax_scores = .{}, .start = sel.start, .starts = sel.starts, .sc = sel.sc, .keys = sel.keys, .complete = sel.complete, .ends = sel.ends, .counts = sel.counts, .sparse = sel.sparse, .pooled_shape = dummy.b, .q_shape = dummy.b, .sc_shape = dummy.b, .ids_shape = dummy.b };
        @memset(std.mem.asBytes(&g.m), 0);
        recorded.buffers(&g.m, dummy);
        g.m.r = &g.r;
        g.m.has_mtp = false;
        g.m.cap = CAP;
        g.m.horizon = null;
        g.m.embed_w = null;
        g.m.ple.sizes = @splat(1);
        g.m.ple.w = null;
        g.m.ple.scale = null;
        const lane: fz.Lane = .{ .six = .{ .wq = dummy, .sbt = dummy } };
        g.m.head = lane;
        g.m.ple.kv = lane;
        for (&g.m.layers, 0..) |*l, i| {
            l.linear = sh.isLinearLayer(i);
            l.proj = lane;
            l.out = lane;
            l.xw = null;
        }
        inline for (@typeInfo(fz.Tmp).@"struct".field_names, @typeInfo(fz.Tmp).@"struct".field_types) |name, T| @field(g.m.t, name) = if (T == fz.Buf) .{ .b = try g.r.device.buffer(512 << 10, fz.opts) } else .{ dummy, dummy };
        g.copier = undefined;
        g.copier.r = &g.r;
        g.copier.pl[10] = .{ .name = "copy" };
        try g.prompts(dummy);
        g.e = undefined;
        g.e.r = &g.r;
        g.e.m = &g.m;
        g.e.pr = &g.copier;
        g.e.pr2 = &g.copier;
        g.e.segments = false;
        g.e.o_cs = dummy.b;
        g.e.o_so = dummy.b;
        g.e.draw_at = dummy;
        g.e.passed = null;
        g.e.snap_pool = .{};
        g.sessions = try a.alloc(Session, n);
        var made: usize = 0;
        errdefer for (g.sessions[0..made]) |*s| s.deinit(gpa);
        for (g.sessions) |*s| {
            s.* = try Session.init(gpa, &g.e, CAP, false);
            made += 1;
        }
        g.b = .{ .gpa = gpa, .e = &g.e, .primary = &g.m, .sessions = g.sessions, .hidden = dummy, .grammar = .{ .pipe = .{}, .bits = dummy }, .fence = try mtl.counters.Fence.init(g.r.device) };
        g.cfg = try lanes.Config.init(gpa, g.b.facts(), 16, 15);
        errdefer g.cfg.deinit(gpa);
        g.clock = .{};
        g.core = lanes.Engine.init(gpa, &g.cfg, g.b.backend(), g.clock.clock());
        g.told, g.seen, g.wrong, g.waiting, g.log = .{ 0, 0, null, .empty, .empty };
        g.whose = try a.alloc(usize, n);
        g.next = try a.alloc([LAYERS]usize, n);
        watched = g;
        mtl.launched = launched;
    }

    pub fn deinit(g: *Rig) void {
        mtl.launched = null;
        watched = null;
        g.waiting.deinit(gpa);
        g.log.deinit(gpa);
        g.core.deinit();
        g.cfg.deinit(gpa);
        g.b.filling.deinit(gpa);
        g.b.by.deinit(gpa);
        for (g.sessions) |*s| s.deinit(gpa);
        g.e.snap_pool.deinit();
        g.fsr.deinit();
        g.home.pool.destroy();
        g.tmp.cleanup();
        g.arena.deinit();
    }

    /// What a prompt's chunk binds; of its steps only attention runs.
    fn prompts(g: *Rig, dummy: fz.Buf) !void {
        const p = &g.copier;
        p.skip = 1 | 2 | 8 | 16 | 32;
        p.step = CHUNK;
        p.fast_attn = true;
        p.sattn = .{ .name = "sattn" };
        p.scores_nax = .{};
        p.wide = null;
        p.ane = null;
        p.lane = null;
        p.proj = @splat(@splat(dummy));
        p.out = @splat(@splat(dummy));
        p.ple_kv = @splat(dummy);
        p.last = dummy;
        recorded.buffers(&p.b, dummy);
        p.b.kvmeta = .{ .b = try g.r.device.buffer(64, fz.opts) };
        p.sel = g.r.sel;
        p.sel.?.keys = .{ .b = try g.r.device.buffer(CHUNK * fz.KW * 4, fz.opts) };
        inline for (.{ "counts", "complete", "ends", "sparse" }) |name| @field(p.sel.?, name) = .{ .b = try g.r.device.buffer(CHUNK * 4, fz.opts) };
    }

    /// `s` decodes on session `i`, whose window holds its prompt's rows as the prompt's chunks leave them.
    pub fn adopt(g: *Rig, s: *lanes.Stream, i: usize) !void {
        const at: u32 = @intCast(s.prompt().len);
        g.rowsIn(i, at);
        s.cache_len = at;
        s.pending = 7;
        try g.b.by.put(gpa, s, i);
        try g.core.adopt(s);
    }

    /// A new conversation's first `at` rows in session `i`'s window.
    pub fn rowsIn(g: *Rig, i: usize, at: usize) void {
        const m = &g.sessions[i].m;
        g.begin(i);
        for (0..LAYERS) |k| {
            g.put(i, k, 0, 0, at);
            attentionLayer(m, k).pooled_n = CAP / 4; // no block left to pool
        }
        m.pos = at;
        g.sessions[i].used = true;
    }

    /// The launches since the last call. Each wrote or read exactly its own conversation's rows, or this fails.
    pub fn launches(g: *Rig) ![]const Launch {
        if (g.wrong) |fault| {
            std.debug.print("launch {d} is wrong ({t}); before it: {any}\n", .{ g.log.items.len, fault, g.log.getLastOrNull() });
            return fault;
        }
        defer g.seen = g.log.items.len;
        return g.log.items[g.seen..];
    }

    /// One forward since the last call: each layer wrote the next `rows` rows of all of `on`, then read them all.
    pub fn expectForward(g: *Rig, on: []const [2]usize, from: usize, rows: usize) !void {
        const all = try g.launches();
        try testing.expectEqual(LAYERS * 2 * on.len, all.len);
        for (all, 0..) |one, n| {
            const session, const at = on[n % on.len]; // a session, and its first new row
            try testing.expectEqual(Launch{ .read = n / on.len % 2 == 1, .session = session, .layer = n / (2 * on.len), .from = from, .at = at, .rows = rows }, one);
        }
    }

    /// No command buffer stays open after a round, whether it ended or failed.
    pub fn expectIdle(g: *Rig) !void {
        try testing.expect(g.fsr.commands.active == null and g.fsr.commands.pending == null);
    }

    /// Session `i` is free: no conversation, no row before its window, and nothing in its file.
    pub fn expectFree(g: *Rig, i: usize) !void {
        const x = &g.sessions[i];
        try testing.expect(!x.used);
        try testing.expectEqual(@as(usize, 0), x.m.kvFrom());
        try testing.expectEqual(@as(u64, 0), try @import("horizon_file.zig").length(x.m.horizon.?.page.file));
    }

    /// A forward failed between a layer's writes and its attention: nothing waits for that attention any more.
    pub fn forget(g: *Rig) void {
        g.waiting.clearRetainingCapacity();
    }

    fn begin(g: *Rig, i: usize) void {
        g.told += 1;
        g.whose[i] = g.told;
        g.next[i] = @splat(0);
    }

    /// Session `i`'s conversation's rows `at`..`at + rows` of layer `k` into its window, which starts at `from`.
    fn put(g: *Rig, i: usize, k: usize, from: usize, at: usize, rows: usize) void {
        const l = attentionLayer(&g.sessions[i].m, k);
        for ([_]fz.Buf{ l.keys, l.vals }, 0..) |b, kind| for (0..HEADS) |h| for (at..at + rows) |t| {
            rowAt(b, h * WINDOW + t - from).* = rowOf(g.whose[i], k, kind, h, t);
        };
        g.next[i][k] = at + rows;
    }

    /// The cache write: into its layer's own planes, at that layer's next row, inside the window.
    fn write(g: *Rig, b: []const mtl.Bound) Fault!void {
        const i, const k = found: for (g.sessions, 0..) |*x, i| {
            for (0..LAYERS) |k| if (is(b[2], attentionLayer(&x.m, k).keys)) break :found .{ i, k };
        } else return error.KeysOfNoLayer;
        const m = &g.sessions[i].m;
        const l = attentionLayer(m, k);
        const row, const stride, const rows = ints(b[5])[0..3].*;
        const w: Launch = .{ .session = i, .layer = k, .from = m.kvFrom(), .at = m.kvFrom() + @as(usize, @intCast(row)), .rows = @intCast(rows) };
        if (!is(b[3], l.vals)) return error.ValuesOfAnotherLayer;
        if (!is(b[4], l.raw.at(w.from * sh.index_kv_heads * sh.index_dim * 2))) return error.IndexKeysElsewhere;
        if (stride != WINDOW or w.at + w.rows > w.from + WINDOW) return error.PastTheWindow;
        for (g.waiting.items) |before| if (before.session == i) return error.AttentionMissing;
        if (k == 0 and w.at == 0) g.begin(i);
        if (w.at != g.next[i][k]) return error.RowOutOfOrder;
        g.put(i, k, w.from, w.at, w.rows);
        try g.waiting.append(gpa, w);
        try g.log.append(gpa, w);
    }

    /// The selection of the rows just written: `idsFor`'s for each that reads some of its blocks only.
    fn choose(g: *Rig, b: []const mtl.Bound) Fault!void {
        const w = g.waiting.getLastOrNull() orelse return error.NothingWritten;
        for (0..w.rows) |r| {
            const end = w.at + r + 1;
            if (ints(b[2])[r] != end) return error.RowOutOfOrder;
            if (picks(end)) _ = idsFor(ints(b[3])[r * fz.KW ..][0..fz.KW], end, w.layer + w.session);
        }
    }

    /// The attention of the oldest write: its session's stage with its rows at their ids, or its window alone.
    fn attend(g: *Rig, b: []const mtl.Bound, prompt: bool) Fault!void {
        if (g.waiting.items.len == 0) return error.NothingWritten;
        var w = g.waiting.orderedRemove(0);
        const x = &g.sessions[w.session];
        const p = x.m.horizon.?;
        const l = attentionLayer(&x.m, w.layer);
        const away = w.from > 0;
        const vals, const ids, const counts, const sparse = if (prompt) .{ b[2], b[3], b[4], b[5] } else .{ b[3], b[4], b[6], b[7] };
        const stride: usize = if (prompt) mtl.words[8] else @intCast(ints(b[2])[2]);
        if (!is(b[1], if (away) p.keys else l.keys)) return error.KeysOfAnotherSession;
        if (!is(vals, if (away) p.vals else l.vals)) return error.ValuesOfAnotherSession;
        if (stride != @as(usize, if (away) CAP else WINDOW)) return error.WrongStride;
        const sel = if (prompt) &g.copier.sel.? else &x.select[w.layer].?;
        const all = !prompt and !picks(w.at + w.rows); // decoded rows none of which picks blocks
        if (!is(ids, if (all) g.m.t.ids81 else sel.keys)) return error.IdsOfAnotherLayer;
        if (!is(counts, if (all) x.m.t.nk8 else sel.counts) or !is(sparse, if (all) g.m.t.zero8 else sel.sparse)) return error.CountsOfOtherRows;
        try counted(w, ints(counts), ints(sparse));
        try chosen(w, ints(ids));
        if (away) try g.staged(w, ints(ids));
        w.read = true;
        try g.log.append(gpa, w);
    }

    /// Every row of `w` that picks blocks reads the ids picked for it, also before any row is on SSD.
    fn chosen(w: Launch, ids: [*]const i32) Fault!void {
        var want: [fz.KW]i32 = undefined;
        for (0..w.rows) |r| if (picks(w.at + r + 1)) {
            const n = idsFor(&want, w.at + r + 1, w.layer + w.session);
            if (!std.mem.eql(i32, want[0..n], ids[r * fz.KW ..][0..n])) return error.IdsOfAnotherLayer;
        };
    }

    /// The stage holds the rows of `w`'s own conversation and layer at every id its rows read.
    fn staged(g: *Rig, w: Launch, ids: [*]const i32) Fault!void {
        const p = g.sessions[w.session].m.horizon.?;
        var looked: std.StaticBitSet(CAP) = .empty;
        for (0..w.rows) |r| for (ids[r * fz.KW ..][0..read(w.at + r + 1)]) |id| looked.set(@intCast(id));
        var it = looked.iterator(.{});
        while (it.next()) |t| for ([_]fz.Buf{ p.keys, p.vals }, 0..) |b, kind| for (0..HEADS) |h| {
            if (@reduce(.Or, rowAt(b, h * CAP + t).* != rowOf(g.whose[w.session], w.layer, kind, h, t))) return error.RowsOfAnotherConversation;
        };
    }
};

var watched: ?*Rig = null;

fn launched(name: []const u8, b: []const mtl.Bound, wide: usize) void {
    const g = watched orelse return;
    if (std.mem.eql(u8, name, "copy")) return @memcpy(b[1].b.data[b[1].off..][0 .. wide * 4], b[0].b.data[b[0].off..][0 .. wide * 4]);
    if (g.wrong != null) return;
    const prompt = std.mem.eql(u8, name, "sattn");
    (if (std.mem.eql(u8, name, "kv"))
        g.write(b)
    else if (std.mem.eql(u8, name, "select"))
        g.choose(b)
    else if (prompt or std.mem.indexOf(u8, name, "q4_attn_parts") != null)
        g.attend(b, prompt)
    else
        return) catch |fault| {
        g.wrong = fault;
    };
}

/// Whether the row that ends at `end` reads picked blocks only.
fn picks(end: usize) bool {
    return end / 4 > WHOLE;
}

/// How many ids the row that ends at `end` reads: all of them, or those of 512 picked blocks and the open one.
fn read(end: usize) usize {
    return if (picks(end)) 4 * WHOLE + end % 4 else end;
}

fn counted(w: Launch, counts: [*]const i32, sparse: [*]const i32) Fault!void {
    for (0..w.rows) |r| {
        const end = w.at + r + 1;
        if (counts[r] != read(end) or sparse[r] != @intFromBool(picks(end))) return error.CountsOfOtherRows;
    }
}

const Row = @Vector(ROW / 8, u64);

/// Head `h`'s key (`kind` 0) or value at token `t`: words no other row, layer or conversation has.
fn rowOf(whose: usize, layer: usize, kind: usize, h: usize, t: usize) Row {
    const first: u64 = ((((whose * LAYERS + layer) * 2 + kind) * HEADS + h) * CAP + t) * (ROW / 8);
    return std.simd.iota(u64, ROW / 8) + @as(Row, @splat(first));
}

fn rowAt(b: fz.Buf, n: usize) *align(8) Row {
    return @ptrCast(@alignCast(b.b.contents() + b.off + n * ROW));
}

/// The ids the selector would write for the row that ends at `end`: 512 whole blocks, then the open one's tokens.
fn idsFor(ids: []i32, end: usize, salt: usize) usize {
    const blocks = end / 4;
    var n: usize = 0;
    for (0..blocks) |b| if ((b + salt) * WHOLE % blocks >= blocks - WHOLE) for (0..4) |j| {
        ids[n] = @intCast(4 * b + j);
        n += 1;
    };
    std.debug.assert(n == 4 * WHOLE);
    for (4 * blocks..end) |t| {
        ids[n] = @intCast(t);
        n += 1;
    }
    return n;
}

fn attentionLayer(m: *fz.Model, k: usize) *fz.Layer {
    return &m.layers[k * sh.full_interval + sh.full_interval - 1];
}

fn is(b: mtl.Bound, want: fz.Buf) bool {
    return b.b.id == want.b.id and b.off == want.off;
}

fn ints(b: mtl.Bound) [*]i32 {
    return @ptrCast(@alignCast(b.b.contents() + b.off));
}

pub const text: [CAP]u32 = @splat(1);

/// A request whose prompt is `rows` tokens long.
pub fn reply(id: []const u8, rows: usize) !lanes.Stream {
    return lanes.Stream.init(gpa, .{ .id = id, .prompt = text[0..rows], .max_new = 8, .drafts = false });
}
