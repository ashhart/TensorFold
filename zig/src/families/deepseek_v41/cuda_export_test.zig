//! Export glue over synthetic snapshots: parts equal the library's export, import accepts them, bad snapshots refuse.
const std = @import("std");
const fabric = @import("fabric");
const g = @import("handoff/geometry.zig");
const plan = @import("handoff/plan.zig");
const ex = @import("handoff/export.zig");
const metal = @import("handoff/metal.zig");
const im = @import("handoff/import.zig");
const p2 = @import("handoff/p2.zig");
const s = @import("handoff/synth.zig");
const cx = @import("cuda_export.zig");

const geo = g.release;
const gpa = std.testing.allocator;

/// What the engine's snapshot and page reads hold for a synthetic world: bounded roles by name, pages as read.
pub const Snap = struct { pieces: []cx.Piece, pages: []cx.Pages };

pub fn snapshotOf(arena: std.mem.Allocator, w: s.World) !Snap {
    var list: std.ArrayList(cx.Piece) = .empty;
    for (w.cuda.swa, 0..) |ring, l| {
        try list.append(arena, .{ .role = try std.fmt.allocPrint(arena, "s.L{d}.swa.v", .{l}), .bytes = try arena.dupe(u8, ring.?.values) });
        try list.append(arena, .{ .role = try std.fmt.allocPrint(arena, "s.L{d}.swa.s", .{l}), .bytes = try arena.dupe(u8, ring.?.scales) });
        if (geo.sourceIndex(@intCast(l))) |si| if (geo.sources[si].ratio == 2)
            try list.append(arena, .{ .role = try std.fmt.allocPrint(arena, "s.L{d}.carry", .{l}), .bytes = try arena.dupe(u8, w.cuda.carries[si]) });
    }
    for (w.cuda.drafter, 0..) |ring, i| {
        try list.append(arena, .{ .role = try std.fmt.allocPrint(arena, "s.L{d}.ring.v", .{geo.layers + i}), .bytes = try arena.dupe(u8, ring.values) });
        try list.append(arena, .{ .role = try std.fmt.allocPrint(arena, "s.L{d}.ring.s", .{geo.layers + i}), .bytes = try arena.dupe(u8, ring.scales) });
    }
    const pages = try arena.alloc(cx.Pages, geo.sources.len);
    for (geo.sources, w.cuda.sources, pages) |src, st, *p| p.* = .{ .layer = src.layer, .comp = st.comp.ranks[0], .index = st.index.ranks[0] };
    return .{ .pieces = list.items, .pages = pages };
}

fn tokensOf(arena: std.mem.Allocator, n: u64) ![]u32 {
    const t = try arena.alloc(u32, n);
    for (t, 0..) |*x, i| x.* = @intCast(i * 5 + 3);
    return t;
}

fn target(arena: std.mem.Allocator, capacity: u32) !metal.Packed {
    const probe: metal.Packed = .{ .live = &.{}, .storage = &.{}, .layers = 43, .capacity = capacity };
    return .{ .live = try arena.alloc(u8, probe.liveBytes()), .storage = try arena.alloc(u8, probe.storageBytesOf()), .layers = 43, .capacity = capacity };
}

/// Every part of the export's sources in manifest order.
fn partsOf(exp: fabric.producer.Export, out: *std.ArrayList([]const u8)) !void {
    for (exp.sources) |src| for (src.parts) |p| try out.append(std.testing.allocator, p);
}

fn exportCase(upto: u64, index: ex.IndexFormat, stale_drafter: ?u64) !void {
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const want_rows: u32 = @intCast(@min(upto, geo.window));
    const w = try s.make(arena, .{ .upto = upto, .index = index, .ds_rows = want_rows, .seed = upto * 7 + 1 });
    const snap = try snapshotOf(arena, w);
    const tokens = try tokensOf(arena, upto);
    const id: [16]u8 = @splat(0x5c);
    const built = try cx.build(gpa, id, tokens, .{ .pos = upto, .ds_rows = stale_drafter orelse want_rows, .index_format = index, .pieces = snap.pieces, .pages = snap.pages });
    defer built.deinit(gpa);

    // the library's own export of the same state, parts and layers
    const shape: plan.Shape = .{ .upto = upto, .ds_rows = want_rows };
    const want = try ex.build(arena, shape, w.cuda);
    const laid = try p2.layers(arena, want);
    try std.testing.expectEqual(laid.layers.len, built.exp.layers.len);
    var got_parts: std.ArrayList([]const u8) = .empty;
    defer got_parts.deinit(gpa);
    try partsOf(built.exp, &got_parts);
    var want_parts: std.ArrayList([]const u8) = .empty;
    defer want_parts.deinit(gpa);
    for (laid.sources) |src| for (src.parts) |p| try want_parts.append(gpa, p);
    try std.testing.expectEqual(want_parts.items.len, got_parts.items.len);
    var total: u64 = 0;
    for (want_parts.items, got_parts.items, 0..) |a, b, i| {
        total += b.len;
        if (stale_drafter) |valid| if (isRing(built.exp, i)) {
            // the rows below the valid ones are zero, the valid ones are the state's
            const cut = (want_rows - @min(valid, want_rows)) * 1024;
            for (b[0..cut]) |byte| try std.testing.expectEqual(@as(u8, 0), byte);
            try std.testing.expectEqualSlices(u8, a[cut..], b[cut..]);
            continue;
        };
        try std.testing.expectEqualSlices(u8, a, b);
    }
    try std.testing.expectEqual(total, built.bytes);
    try std.testing.expectEqual(total, cx.estimate(upto));
    try std.testing.expectEqualSlices(u32, tokens, built.exp.tokens);
    try std.testing.expectEqual(@as(u16, 2), built.exp.protocol());

    // the manifest is exactly the plan, and the library's importer takes every part
    const manifest = built.exp.toManifest("dsv41-test", 0, 1);
    try p2.check(arena, shape, manifest);
    const via = try target(arena, 2048);
    var imp = try im.Import.init(arena, shape, .{ .@"packed" = via }, .{});
    var next: usize = 0;
    for (built.exp.layers, built.exp.sources) |layer, src| {
        for (layer.parts, src.parts) |part, bytes| {
            const dtype: plan.Dtype = if (part.dtype == .float32) .f32 else .bf16;
            try imp.put(0, layer.index, part.name, dtype, part.shape[0], part.shape[1], bytes);
            next += 1;
        }
    }
    try std.testing.expectEqual(got_parts.items.len, next);
    const res = try imp.complete();
    try std.testing.expectEqual(upto, res.upto);
    try std.testing.expectEqual(upto - want_rows, res.ds_first);
}

/// Whether part `i` (in manifest order) is a drafter ring (layers past the backbone).
fn isRing(exp: fabric.producer.Export, i: usize) bool {
    var at: usize = 0;
    for (exp.layers) |l| {
        if (i < at + l.parts.len) return l.index >= geo.layers;
        at += l.parts.len;
    }
    return false;
}

test "an engine snapshot exports as the library's own parts, and the importer takes them: short, odd and even prompts" {
    inline for (.{ 2, 3, 130, 301, 517 }) |upto| try exportCase(upto, .fp8, null);
}

test "a bf16 index family exports as the library does" {
    try exportCase(300, .bf16, null);
}

test "drafter rows the snapshot never held are zero in the export, the valid ones are the state's" {
    try exportCase(300, .fp8, 40);
    try exportCase(300, .fp8, 0);
    try exportCase(20, .fp8, 5);
}

test "a snapshot without the drafter's rings exports without them" {
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const w = try s.make(arena, .{ .upto = 200, .seed = 9 });
    const snap = try snapshotOf(arena, w);
    const tokens = try tokensOf(arena, 200);
    const built = try cx.build(gpa, @splat(1), tokens, .{ .pos = 200, .ds_rows = 0, .pieces = snap.pieces, .pages = snap.pages });
    defer built.deinit(gpa);
    for (built.exp.layers) |l| try std.testing.expect(l.index < geo.layers);
    try p2.check(arena, .{ .upto = 200 }, built.exp.toManifest("dsv41-test", 0, 1));
}

test "a snapshot without the decoder layers' rings is refused, never zero-filled" {
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const w = try s.make(arena, .{ .upto = 200, .seed = 9 });
    const snap = try snapshotOf(arena, w);
    var kept: std.ArrayList(cx.Piece) = .empty;
    for (snap.pieces) |p| {
        // the decoder starts at layer 20: its rings and the drafter's are not in this snapshot
        const l = std.fmt.parseInt(u32, p.role[3..std.mem.indexOfScalarPos(u8, p.role, 3, '.').?], 10) catch unreachable;
        if (l < 20) try kept.append(arena, p);
    }
    const tokens = try tokensOf(arena, 200);
    try std.testing.expectError(error.MissingRing, cx.build(gpa, @splat(1), tokens, .{ .pos = 200, .ds_rows = 0, .pieces = kept.items, .pages = snap.pages }));
}

test "a missing carry, a missing source, a short pool and a mismatched prompt are refused by name" {
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const w = try s.make(arena, .{ .upto = 200, .seed = 11 });
    const snap = try snapshotOf(arena, w);
    const tokens = try tokensOf(arena, 200);
    const st: cx.State = .{ .pos = 200, .ds_rows = 0, .pieces = snap.pieces, .pages = snap.pages };

    var no_carry: std.ArrayList(cx.Piece) = .empty;
    for (snap.pieces) |p| if (!std.mem.endsWith(u8, p.role, ".carry")) try no_carry.append(arena, p);
    var bad = st;
    bad.pieces = no_carry.items;
    try std.testing.expectError(error.MissingCarry, cx.build(gpa, @splat(1), tokens, bad));

    bad = st;
    bad.pages = snap.pages[1..];
    try std.testing.expectError(error.MissingSource, cx.build(gpa, @splat(1), tokens, bad));

    const short = try arena.dupe(cx.Pages, snap.pages);
    short[3].comp = short[3].comp[0 .. 100 * g.cuda_record_bytes]; // rows 0..99 of the 200 it needs
    bad = st;
    bad.pages = short;
    try std.testing.expectError(error.ShortPool, cx.build(gpa, @splat(1), tokens, bad));

    try std.testing.expectError(error.NotAHandoffPrompt, cx.build(gpa, @splat(1), tokens[0..199], st));
    try std.testing.expectError(error.NotAHandoffPrompt, cx.build(gpa, @splat(1), &.{}, .{ .pos = 0, .ds_rows = 0, .pieces = &.{}, .pages = &.{} }));

    // rings of different row counts are not one engine's
    const odd = try arena.dupe(cx.Piece, snap.pieces);
    for (odd) |*p| if (std.mem.eql(u8, p.role, "s.L5.swa.v")) {
        p.bytes = p.bytes[0 .. p.bytes.len / 2];
    };
    for (odd) |*p| if (std.mem.eql(u8, p.role, "s.L5.swa.s")) {
        p.bytes = p.bytes[0 .. p.bytes.len / 2];
    };
    bad = st;
    bad.pieces = odd;
    try std.testing.expectError(error.BadSnapshot, cx.build(gpa, @splat(1), tokens, bad));
}

/// Replay pieces: encoder + layer 20 from full forward; decoder 21..39 + drafter from replay-native.
fn replayPieces(arena: std.mem.Allocator, full: Snap, native: Snap, d: u32, upto: u64, poison_stale: bool) ![]cx.Piece {
    const out = try arena.alloc(cx.Piece, full.pieces.len);
    const stale = (upto -| 128) % 256;
    for (full.pieces, out) |fp, *dst| {
        const dot = std.mem.indexOfScalarPos(u8, fp.role, 3, '.') orelse {
            dst.* = fp;
            continue;
        };
        const layer = std.fmt.parseInt(u32, fp.role[3..dot], 10) catch unreachable;
        const rest = fp.role[dot + 1 ..];
        const use_native = (layer > d and std.mem.startsWith(u8, rest, "swa")) or std.mem.startsWith(u8, rest, "ring");
        const src = if (use_native) blk: {
            for (native.pieces) |np| if (std.mem.eql(u8, np.role, fp.role)) break :blk np.bytes;
            unreachable;
        } else fp.bytes;
        const is_replay_ring = (layer >= d and std.mem.startsWith(u8, rest, "swa")) or std.mem.startsWith(u8, rest, "ring");
        if (!is_replay_ring or upto < 128) {
            dst.* = .{ .role = fp.role, .bytes = src };
            continue;
        }
        const buf = try arena.dupe(u8, src);
        const row: usize = if (std.mem.endsWith(u8, rest, ".v")) g.cuda_values_bytes else g.cuda_scale_bytes;
        const fill: u8 = if (poison_stale) (if (std.mem.endsWith(u8, rest, ".v")) 0x3c else 0x7f) else 0;
        @memset(buf[stale * row ..][0..row], fill);
        dst.* = .{ .role = fp.role, .bytes = buf };
    }
    return out;
}

/// Replay baseline check: encoder + layer 20 match full; decoder 21..39 + drafter match replay-native.
fn replayCase(upto: u64) !void {
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const want_rows: u32 = @intCast(@min(upto, geo.window));
    const keep: u64 = 127;
    const d: u32 = 20;
    const full_w = try s.make(arena, .{ .upto = upto, .ds_rows = want_rows, .seed = upto * 3 + 5 });
    const rep_w = if (upto > keep) try s.make(arena, .{ .upto = upto, .ds_rows = want_rows, .seed = upto * 7 + 99 }) else full_w;
    const full = try snapshotOf(arena, full_w);
    const native = if (upto > keep) try snapshotOf(arena, rep_w) else full;
    const tokens = try tokensOf(arena, upto);

    const fresh_pieces = try replayPieces(arena, full, native, d, upto, false);
    const reused_pieces = try replayPieces(arena, full, native, d, upto, true);
    const full_st: cx.State = .{ .pos = upto, .ds_rows = want_rows, .pieces = full.pieces, .pages = full.pages };
    const native_st: cx.State = .{ .pos = upto, .ds_rows = want_rows, .pieces = native.pieces, .pages = native.pages };
    const fresh_st: cx.State = .{ .pos = upto, .ds_rows = @min(upto, keep), .pieces = fresh_pieces, .pages = full.pages, .decoder_from = d, .replay_rows = keep };
    // Simulate post-reset capture with snap.ds_rows == want_rows (128): replay_rows caps exported valid rows to 127.
    const reused_st: cx.State = .{ .pos = upto, .ds_rows = want_rows, .pieces = reused_pieces, .pages = full.pages, .decoder_from = d, .replay_rows = keep };

    const b_full = try cx.build(gpa, @splat(1), tokens, full_st);
    defer b_full.deinit(gpa);
    const b_native = try cx.build(gpa, @splat(1), tokens, native_st);
    defer b_native.deinit(gpa);
    const b_fresh = try cx.build(gpa, @splat(1), tokens, fresh_st);
    defer b_fresh.deinit(gpa);
    const b_reused = try cx.build(gpa, @splat(1), tokens, reused_st);
    defer b_reused.deinit(gpa);

    if (upto >= 128) {
        var unguarded = reused_st;
        unguarded.pieces = try replayPieces(arena, full, native, d, upto, true);
        unguarded.replay_rows = 0;
        const b_bad = try cx.build(gpa, @splat(2), tokens, unguarded);
        defer b_bad.deinit(gpa);
        var bad_ring_zero = true;
        for (b_bad.exp.layers, b_bad.exp.sources) |la, sa| {
            if (la.index == geo.layers) bad_ring_zero = std.mem.allEqual(u8, sa.parts[0][0..1024], 0);
        }
        try std.testing.expect(!bad_ring_zero);
    }

    try std.testing.expectEqual(b_full.bytes, b_reused.bytes);
    for (b_reused.exp.layers, b_reused.exp.sources, b_fresh.exp.sources, b_full.exp.sources, b_native.exp.sources) |la, s_reused, s_fresh, s_full, s_native| {
        for (la.parts, s_reused.parts, s_fresh.parts, s_full.parts, s_native.parts) |part, y, yf, xf, xn| {
            try std.testing.expectEqualSlices(u8, yf, y); // reused poisoned slot equals fresh replay slot byte for byte
            const is_dec_swa = std.mem.eql(u8, part.name, "swa") and la.index >= d;
            const is_ring = std.mem.eql(u8, part.name, "ring");
            if (!is_dec_swa and !is_ring) {
                try std.testing.expectEqualSlices(u8, xf, y);
                continue;
            }
            const ref = if (la.index == d and is_dec_swa) xf else xn;
            if (upto >= 128) {
                try std.testing.expect(std.mem.allEqual(u8, y[0..1024], 0));
                try std.testing.expectEqualSlices(u8, ref[1024..], y[1024..]);
            } else {
                try std.testing.expectEqualSlices(u8, xf, y);
            }
        }
    }

    const shape: plan.Shape = .{ .upto = upto, .ds_rows = want_rows };
    try p2.check(arena, shape, b_reused.exp.toManifest("dsv41-test", 0, 1));
    const via = try target(arena, 2048);
    var imp = try im.Import.init(arena, shape, .{ .@"packed" = via }, .{});
    for (b_reused.exp.layers, b_reused.exp.sources) |layer, src| {
        for (layer.parts, src.parts) |part, bytes| {
            const dtype: plan.Dtype = if (part.dtype == .float32) .f32 else .bf16;
            try imp.put(0, layer.index, part.name, dtype, part.shape[0], part.shape[1], bytes);
        }
    }
    const res = try imp.complete();
    try std.testing.expectEqual(upto, res.upto);
    try std.testing.expect(!res.drafter_dropped);
}

test "a replay-mode export matches the full encoder and exact replay-native decoder/drafter baselines with stale oldest row zeroed" {
    inline for (.{ 2, 100, 127, 128, 129, 300, 520 }) |upto| try replayCase(upto);
}

/// Every part of `built` (shard `shard`) into `imp`.
fn putAll(imp: *im.Import, shard: u32, built: *cx.Built) !void {
    for (built.exp.layers, built.exp.sources) |layer, src| for (layer.parts, src.parts) |part, bytes| {
        const dtype: plan.Dtype = if (part.dtype == .float32) .f32 else .bf16;
        try imp.put(shard, layer.index, part.name, dtype, part.shape[0], part.shape[1], bytes);
    };
}

/// A KV_SPLIT export of `upto` tokens over `shards` producers lands exactly the state the replicated export lands.
fn splitCase(upto: u64, shards: u32) !void {
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const rows: u32 = @intCast(@min(upto, geo.window));
    const seed = upto * 13 + shards;
    const full_w = try s.make(arena, .{ .upto = upto, .ds_rows = rows, .seed = seed });
    const split_w = try s.make(arena, .{ .upto = upto, .ds_rows = rows, .seed = seed, .world = shards, .split = true });
    const tokens = try tokensOf(arena, upto);
    const id: [16]u8 = @splat(0x6d);

    const full_snap = try snapshotOf(arena, full_w);
    const whole = try cx.build(gpa, id, tokens, .{ .pos = upto, .ds_rows = rows, .pieces = full_snap.pieces, .pages = full_snap.pages });
    defer whole.deinit(gpa);
    const want_via = try target(arena, 2048);
    var want = try im.Import.init(arena, .{ .upto = upto, .ds_rows = rows }, .{ .@"packed" = want_via }, .{});
    try putAll(&want, 0, whole);
    _ = try want.complete();

    const shape: plan.Shape = .{ .upto = upto, .ds_rows = rows, .shards = shards, .split = true };
    const got_via = try target(arena, 2048);
    var got = try im.Import.init(arena, shape, .{ .@"packed" = got_via }, .{});
    var bytes: u64 = 0;
    for (0..shards) |k| {
        const snap = try snapshotOf(arena, split_w);
        const pages = try arena.alloc(cx.Pages, geo.sources.len);
        for (geo.sources, split_w.cuda.sources, pages) |src, st, *p| p.* = .{ .layer = src.layer, .comp = st.comp.ranks[k], .index = st.index.ranks[k] };
        const part = try cx.build(gpa, id, tokens, .{ .pos = upto, .ds_rows = rows, .pieces = snap.pieces, .pages = pages, .shard = @intCast(k), .shards = shards });
        defer part.deinit(gpa);
        var sh = shape;
        sh.shard = @intCast(k);
        try p2.check(arena, sh, part.exp.toManifest("dsv41-test", k, shards));
        if (k > 0) for (part.exp.layers) |l| for (l.parts) |p| try std.testing.expect(!std.mem.eql(u8, p.name, "swa") and !std.mem.eql(u8, p.name, "carry"));
        try putAll(&got, @intCast(k), part);
        bytes += part.bytes;
    }
    _ = try got.complete();
    try std.testing.expectEqualSlices(u8, want_via.live, got_via.live);
    try std.testing.expectEqualSlices(u8, want_via.storage, got_via.storage);
    try std.testing.expect(bytes >= whole.bytes);
}

// a prompt of one page has no part for the other shards (an export with no layer is protocol 1).
test "a KV_SPLIT export by shard lands the state the replicated export lands: 2 and 3 shards, odd and long prompts" {
    inline for (.{ 517, 1301, 2000 }) |upto| inline for (.{ 2, 3 }) |shards| try splitCase(upto, shards);
}

test "a shard past the producers, or none, is refused by name" {
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const w = try s.make(arena, .{ .upto = 200, .seed = 9 });
    const snap = try snapshotOf(arena, w);
    const tokens = try tokensOf(arena, 200);
    const st: cx.State = .{ .pos = 200, .ds_rows = 0, .pieces = snap.pieces, .pages = snap.pages, .shard = 2, .shards = 2 };
    try std.testing.expectError(error.BadShape, cx.build(gpa, @splat(1), tokens, st));
    var none = st;
    none.shard = 0;
    none.shards = 0;
    try std.testing.expectError(error.BadShape, cx.build(gpa, @splat(1), tokens, none));
}
