//! The CUDA engine's side of the hand-off export: slot state and pool pages read back to the host, plus the refusals.
const std = @import("std");
const model = @import("cuda_model.zig");
const sg = @import("sessions_gpu.zig");
const pf = @import("forward_prefill.zig");
const cx = @import("cuda_export.zig");
const ex = @import("handoff/export.zig");
const ced = @import("ced.zig");
const kvs = @import("cuda_kv.zig");
const plan = @import("handoff/plan.zig");
const g = @import("handoff/geometry.zig");

pub const Error = error{ BadWindow, UnsupportedKvFormat };

/// Why this engine cannot export hand-offs as configured, or null; checked once at open.
pub fn refusal(m: *const model.Model) ?[]const u8 {
    const ss = m.sessions orelse return "--mcdma-produce needs the session store over the paged pool: set TF_DSV41_POOL_TOKENS (and TF_DSV41_SESSIONS=1; with TF_DSV41_SLOTS above 1 also TF_DSV41_SESSION_SLOTS=1)";
    if (!m.gt.own_prefill or m.gt.prompt_tail != .verify) return "--mcdma-produce needs the served prompt shape: TF_DSV41_OWN_PREFILL=1 and TF_DSV41_PROMPT_TAIL=verify (the defaults), so the prompt's last token stays pending at the cut";
    const kx = ss.kx;
    if (kx.layout.opts.split and kx.world > plan.max_world) return "--mcdma-produce exports a split KV pool over at most 8 ranks (each rank exports its own pages)";
    if (kx.layout.opts.kv != .fp8) return "--mcdma-produce exports CUDA's fp8 comp rows (584 bytes); this pool holds another format";
    return null;
}

/// One captured state: the snapshot (none on a split pool's other ranks), its pieces, and the pages read per KV source.
pub const Capture = struct {
    gpa: std.mem.Allocator,
    snap: ?*sg.Sessions.Snap,
    pieces: []cx.Piece = &.{},
    pages: []cx.Pages = &.{},
    bufs: []const []u8 = &.{},
    st: cx.State = undefined,

    fn deinit(c: *Capture) void {
        for (c.bufs) |b| c.gpa.free(b);
        c.gpa.free(c.pages);
        c.gpa.free(c.pieces);
        if (c.snap) |sn| sg.Sessions.Snap.release(sn);
        c.gpa.destroy(c);
    }
};

/// This rank's pool pages of every KV source for the first `at` tokens (a split pool: the pages it stores).
fn readPages(gpa: std.mem.Allocator, kx: *kvs.Kv, at: u64, bufs: *std.ArrayList([]u8)) ![]cx.Pages {
    const page = kx.pool.page;
    const npages: u32 = @intCast((at + page - 1) / page);
    if (kx.slot.len < npages) return error.BadWindow;
    const split = kx.layout.opts.split and kx.world > 1;
    const logical = kx.slot.pages[0..npages];
    // the logical pages this rank exports, and where its comp rows live in the family's tensor
    const own = try gpa.alloc(u32, if (split) (npages + kx.world - 1 - kx.rank) / kx.world else npages);
    defer gpa.free(own);
    const local = try gpa.alloc(u32, own.len);
    defer gpa.free(local);
    if (split) {
        for (own, local, 0..) |*o, *l, j| {
            const k: u32 = @intCast(j * kx.world + kx.rank);
            o.* = logical[k];
            l.* = kx.pool.localPage(logical[k]);
        }
    } else {
        @memcpy(own, logical);
        @memcpy(local, logical);
    }
    const store = kx.dev.store();
    const sources = kx.layout.sources[0..kx.layout.nsources];
    const out = try gpa.alloc(cx.Pages, sources.len);
    errdefer gpa.free(out);
    const fams = kx.layout.families();
    for (sources, out) |layer, *pg| {
        const comp = kx.layout.compOf(layer).?;
        const index = kx.layout.indexOf(layer).?;
        const comp_bytes = try gpa.alloc(u8, own.len * fams[comp].pageBytes(page));
        try bufs.append(gpa, comp_bytes);
        const index_bytes = try gpa.alloc(u8, own.len * fams[index].pageBytes(page));
        try bufs.append(gpa, index_bytes);
        try store.read(comp, local, comp_bytes);
        try store.read(index, own, index_bytes);
        pg.* = .{ .layer = layer, .comp = comp_bytes, .index = index_bytes };
    }
    return out;
}

/// The drafter rows an export of `pos` tokens carries: the window's when the slot holds all the rings, else none.
pub fn drafterRows(ss: *const sg.Sessions, pos: u64) u32 {
    const geo = g.release;
    const replay = pf.state(ss.f).mode == .replay;
    var found: u32 = 0;
    for (0..geo.mtp_layers) |i| {
        var v: [24]u8 = undefined;
        var sc: [24]u8 = undefined;
        const roles = [2][]const u8{ std.fmt.bufPrint(&v, "s.L{d}.ring.v", .{geo.layers + i}) catch continue, std.fmt.bufPrint(&sc, "s.L{d}.ring.s", .{geo.layers + i}) catch continue };
        var both: u32 = 0;
        for (roles) |role| {
            for (ss.pieces) |p| if (std.mem.eql(u8, p.role, role)) {
                both += 1;
                break;
            };
            if (replay) for (ss.drafter_rings) |p| if (std.mem.eql(u8, p.role, role)) {
                both += 1;
                break;
            };
        }
        if (both == 2) found += 1;
    }
    return if (found == geo.mtp_layers) @intCast(@min(pos, geo.window)) else 0;
}

/// The active slot's state at `at` tokens, on the engine thread at that position; `pages`: the pool's pages read too.
pub fn capture(gpa: std.mem.Allocator, ss: *sg.Sessions, at: u64, pages: bool) !*Capture {
    const f = ss.f;
    const kx = ss.kx;
    if (f.slot.pos != at or f.slot.pending != null or ss.hist[ss.cur()].items.len != at) return error.BadWindow;
    // replay: the cut stands after the decoder replay (target.zig), so the live slot holds the decoder layers' rings
    const replay = pf.state(f).mode == .replay;
    if (replay and f.slot.ced.hi != at) return error.BadWindow;
    if (kx.layout.opts.kv != .fp8) return error.UnsupportedKvFormat;
    const shards: u32 = if (kx.layout.opts.split and kx.world > 1) kx.world else 1;
    const shard: u32 = if (shards > 1) kx.rank else 0;
    // shard 0 carries the snapshot (rings, carries, drafter rows); the others only their pages
    const snap: ?*sg.Sessions.Snap = if (shard == 0) try ss.snapshot() else null;
    const c = gpa.create(Capture) catch |e| {
        if (snap) |sn| sg.Sessions.Snap.release(sn);
        return e;
    };
    c.* = .{ .gpa = gpa, .snap = snap };
    var bufs: std.ArrayList([]u8) = .empty;
    errdefer {
        for (bufs.items) |b| gpa.free(b);
        bufs.deinit(gpa);
        c.deinit();
    }

    if (snap) |sn| {
        // replay: the drafter's rings stand outside the snapshot; the decoder replay's hand-off filled them
        const rings = if (replay) ss.drafter_rings else &[0]sg.Piece{};
        c.pieces = try gpa.alloc(cx.Piece, ss.pieces.len + rings.len);
        var at_byte: usize = 0;
        for (ss.pieces, c.pieces[0..ss.pieces.len]) |p, *out| {
            out.* = .{ .role = p.role, .bytes = sn.bytes[at_byte..][0..p.len] };
            at_byte += p.len;
        }
        for (rings, c.pieces[ss.pieces.len..]) |p, *out| {
            const bytes = try gpa.alloc(u8, p.len);
            try bufs.append(gpa, bytes);
            try ss.readDrafterRing(p, bytes);
            out.* = .{ .role = p.role, .bytes = bytes };
        }
    }
    if (pages) c.pages = try readPages(gpa, kx, at, &bufs);
    c.bufs = try bufs.toOwnedSlice(gpa);
    const snap_ds_rows: u64 = if (snap) |sn| sn.ds_rows else 0;
    const idx: ex.IndexFormat = if (kx.layout.opts.index == .fp8) .fp8 else .bf16;
    const dec = if (replay and shard == 0) try ced.decoderStart(f.cfg) else cx.State.none;
    c.st = capturedState(at, snap_ds_rows, idx, c.pieces, c.pages, replay and shard == 0, dec, shard, shards);
    return c;
}

/// Export state assembled from `capture`: replay clamps drafter valid rows to what replay wrote (`ced.keep`).
pub fn capturedState(at: u64, snap_ds_rows: u64, index_format: ex.IndexFormat, pieces: []const cx.Piece, pages: []const cx.Pages, replay: bool, decoder_from: u32, shard: u32, shards: u32) cx.State {
    return .{
        .pos = at,
        .ds_rows = if (replay) @min(snap_ds_rows, ced.keep) else snap_ds_rows,
        .index_format = index_format,
        .pieces = pieces,
        .pages = pages,
        .decoder_from = if (replay) decoder_from else cx.State.none,
        .replay_rows = if (replay) ced.keep else 0,
        .shard = shard,
        .shards = shards,
    };
}

/// The `cuda_export.Source` over the engine's session store.
pub const Source = struct {
    ss: *sg.Sessions,
    /// the pool's pages were converted while the prompt prefilled: the next state read leaves them out
    streamed: bool = false,

    pub fn source(s: *Source) cx.Source {
        return .{ .ptr = s, .take = take, .release = release };
    }

    fn take(ptr: *anyopaque, gpa: std.mem.Allocator, at: u64) anyerror!cx.Captured {
        const s: *Source = @ptrCast(@alignCast(ptr));
        const c = try capture(gpa, s.ss, at, !s.streamed);
        s.streamed = false;
        return .{ .ctx = c, .state = c.st };
    }

    fn release(ctx: *anyopaque) void {
        const c: *Capture = @ptrCast(@alignCast(ctx));
        c.deinit();
    }
};

fn snapFromWorld(arena: std.mem.Allocator, w: anytype) !struct { pieces: []cx.Piece, pages: []cx.Pages } {
    const g = @import("handoff/geometry.zig");
    var list: std.ArrayList(cx.Piece) = .empty;
    for (w.cuda.swa, 0..) |ring, l| {
        try list.append(arena, .{ .role = try std.fmt.allocPrint(arena, "s.L{d}.swa.v", .{l}), .bytes = try arena.dupe(u8, ring.?.values) });
        try list.append(arena, .{ .role = try std.fmt.allocPrint(arena, "s.L{d}.swa.s", .{l}), .bytes = try arena.dupe(u8, ring.?.scales) });
        if (g.release.sourceIndex(@intCast(l))) |si| if (g.release.sources[si].ratio == 2)
            try list.append(arena, .{ .role = try std.fmt.allocPrint(arena, "s.L{d}.carry", .{l}), .bytes = try arena.dupe(u8, w.cuda.carries[si]) });
    }
    for (w.cuda.drafter, 0..) |ring, i| {
        try list.append(arena, .{ .role = try std.fmt.allocPrint(arena, "s.L{d}.ring.v", .{g.release.layers + i}), .bytes = try arena.dupe(u8, ring.values) });
        try list.append(arena, .{ .role = try std.fmt.allocPrint(arena, "s.L{d}.ring.s", .{g.release.layers + i}), .bytes = try arena.dupe(u8, ring.scales) });
    }
    const pages = try arena.alloc(cx.Pages, g.release.sources.len);
    for (g.release.sources, w.cuda.sources, pages) |src, st, *p| p.* = .{ .layer = src.layer, .comp = st.comp.ranks[0], .index = st.index.ranks[0] };
    return .{ .pieces = list.items, .pages = pages };
}

test "capturedState clears reused-slot stale oldest drafter and decoder rows under post-reset snap.ds_rows" {
    const gpa = std.testing.allocator;
    const g = @import("handoff/geometry.zig");
    const s = @import("handoff/synth.zig");
    const kv = @import("kv");
    const p2 = @import("handoff/p2.zig");
    const d: u32 = 20;
    inline for (.{ 2, 100, 127, 128, 129, 300, 520 }) |upto| {
        var arena_state: std.heap.ArenaAllocator = .init(gpa);
        defer arena_state.deinit();
        const arena = arena_state.allocator();
        const want_rows: u32 = @intCast(@min(upto, g.release.window));
        const snap_ds_rows = kv.sess.dsRows(upto, 0, g.release.window);
        try std.testing.expectEqual(@as(u64, want_rows), snap_ds_rows);
        const w = try s.make(arena, .{ .upto = upto, .ds_rows = want_rows, .seed = upto * 11 + 3 });
        const snap = try snapFromWorld(arena, w);
        const tokens = try arena.alloc(u32, upto);
        for (tokens, 0..) |*t, i| t.* = @intCast(i * 3 + 1);
        const stale: u64 = (@as(u64, upto) -| 128) % 256;
        const poisoned = try arena.dupe(cx.Piece, snap.pieces);
        if (upto >= 128) {
            const unguarded = try arena.dupe(cx.Piece, snap.pieces);
            for (poisoned, unguarded) |*pc, *uc| {
                const dot = std.mem.indexOfScalarPos(u8, pc.role, 3, '.') orelse continue;
                const layer = std.fmt.parseInt(u32, pc.role[3..dot], 10) catch continue;
                const rest = pc.role[dot + 1 ..];
                const is_dec_swa = layer >= d and std.mem.startsWith(u8, rest, "swa");
                const is_ds_ring = layer >= g.release.layers and std.mem.startsWith(u8, rest, "ring");
                if (!is_dec_swa and !is_ds_ring) continue;
                pc.bytes = try arena.dupe(u8, pc.bytes);
                if (std.mem.endsWith(u8, rest, ".v")) {
                    @memset(pc.bytes[stale * g.cuda_values_bytes ..][0..g.cuda_values_bytes], 0x3c);
                } else {
                    @memset(pc.bytes[stale * g.cuda_scale_bytes ..][0..g.cuda_scale_bytes], 0x7f);
                }
                uc.bytes = try arena.dupe(u8, pc.bytes);
            }
            const bad_st = capturedState(upto, snap_ds_rows, .fp8, unguarded, snap.pages, false, d, 0, 1);
            const bad_built = try cx.build(gpa, @splat(2), tokens, bad_st);
            defer bad_built.deinit(gpa);
            var leaked_ring = true;
            for (bad_built.exp.layers, bad_built.exp.sources) |la, sa| {
                if (la.index == g.release.layers) leaked_ring = std.mem.allEqual(u8, sa.parts[0][0..1024], 0);
            }
            try std.testing.expect(!leaked_ring);
        }
        const rep_st = capturedState(upto, snap_ds_rows, .fp8, poisoned, snap.pages, true, d, 0, 1);
        try std.testing.expectEqual(@min(upto, ced.keep), rep_st.ds_rows);
        const built = try cx.build(gpa, @splat(1), tokens, rep_st);
        defer built.deinit(gpa);
        const fresh_built = try cx.build(gpa, @splat(1), tokens, capturedState(upto, snap_ds_rows, .fp8, snap.pieces, snap.pages, true, d, 0, 1));
        defer fresh_built.deinit(gpa);
        for (built.exp.layers, built.exp.sources, fresh_built.exp.sources) |la, sa, sb| {
            for (la.parts, sa.parts, sb.parts) |part, got, ref| {
                const is_replay_ring = (std.mem.eql(u8, part.name, "swa") and la.index >= d) or std.mem.eql(u8, part.name, "ring");
                if (is_replay_ring and upto >= 128) {
                    try std.testing.expect(std.mem.allEqual(u8, got[0..1024], 0));
                    try std.testing.expectEqualSlices(u8, ref[1024..], got[1024..]);
                } else {
                    try std.testing.expectEqualSlices(u8, ref, got);
                }
            }
        }
        try p2.check(arena, .{ .upto = upto, .ds_rows = want_rows }, built.exp.toManifest("dsv41-test", 0, 1));
    }
}
