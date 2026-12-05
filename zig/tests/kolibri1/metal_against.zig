//! tf-kolibri-metal against: Metal on a CUDA dump's checkpoints; seeded: CUDA's tokens, a real layer: f64's bound.
const std = @import("std");
const mtl = @import("metal");
const core = @import("core");
const k1 = @import("kolibri1_metal");
const exact = @import("metal_exact.zig");

const fwd = k1.forward;
const fixture = k1.fixture;
const dump = fixture.dump;
const bound = k1.bound;
const fs = fixture.sel;

/// Plants: CUDA's row 0 token moved or picks 2 and 3 swapped, a K bit only B's calls flip; f64: bound.Plant on Metal's.
pub const Plant = enum { none, @"token:1", @"route:1", @"f64:logit", @"f64:route", @"cache:1" };

/// The manifest's line for `key` `name` (`case NAME SHA`, `file NAME BYTES SHA`): the fields after the name.
fn field(text: []const u8, key: []const u8, name: []const u8) ?[]const u8 {
    var lines = std.mem.tokenizeScalar(u8, text, '\n');
    while (lines.next()) |l| {
        var it = std.mem.tokenizeScalar(u8, l, ' ');
        if (!std.mem.eql(u8, it.next() orelse continue, key)) continue;
        if (!std.mem.eql(u8, it.next() orelse continue, name)) continue;
        return it.rest();
    }
    return null;
}

/// A dump file, refused unless its length and sha256 are the manifest's.
fn load(a: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, man: []const u8, name: []const u8, bytes: usize) ![]align(4) u8 {
    const want = field(man, "file", name) orelse return error.NotInManifest;
    const data = try dir.readFileAllocOptions(io, name, a, .limited(bytes + 1), .@"4", null);
    var h: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(data, &h, .{});
    const line = try std.fmt.allocPrint(a, "{d} {s}", .{ bytes, &std.fmt.bytesToHex(h, .lower) });
    if (data.len != bytes or !std.mem.eql(u8, line, want)) {
        std.debug.print("FAIL {s}: {d} bytes, sha256 {s}; the manifest says {s}\n", .{ name, data.len, &std.fmt.bytesToHex(h, .lower), want });
        return error.DumpMismatch;
    }
    return data;
}

/// Gated (`gate`): every token and every ordered route equal; otherwise counts and the logits' worst cosine, info.
fn compare(a: std.mem.Allocator, name: []const u8, c: k1.config.Config, n: usize, gate: bool, mine: []const f32, theirs: []const f32, my_routes: []const u32, their_routes: []const u32) bool {
    const slots = c.top_k + 1;
    const t_mine = a.alloc(u32, 2 * n) catch return false;
    const t_theirs = t_mine[n..];
    for ([_][]const f32{ mine, theirs }, [_][]u32{ t_mine[0..n], t_theirs }, [_][]const u8{ "Metal", "CUDA" }) |lg, t, who| {
        if (fixture.argmaxRows(lg, c.vocab, t)) |r| {
            std.debug.print("FAIL {s}: {s}'s row {d} has a NaN or an infinity\n", .{ name, who, r });
            return false;
        }
    }
    for ([_][]const u32{ my_routes, their_routes }, [_][]const u8{ "Metal", "CUDA" }) |rt, who| {
        if (fixture.badRoute(rt, n, c.top_k, c.experts, c.dense[0..c.layers])) |w| {
            std.debug.print("FAIL {s}: {s}'s layer {d} row {d} is not a route (unwritten, out of range, repeated)\n", .{ name, who, w.layer, w.row });
            return false;
        }
    }
    var tokens: usize = 0;
    var worst: f64 = 1;
    var margin: f32 = std.math.inf(f32); // CUDA's smallest top-1 margin: how near a tie the gate ran
    for (0..n) |r| {
        if (t_mine[r] != t_theirs[r]) {
            if (tokens == 0) std.debug.print("  row {d}: Metal's token {d}, CUDA's {d}\n", .{ r, t_mine[r], t_theirs[r] });
            tokens += 1;
        }
        var dot: f64 = 0;
        var aa: f64 = 0;
        var bb: f64 = 0;
        for (mine[r * c.vocab ..][0..c.vocab], theirs[r * c.vocab ..][0..c.vocab]) |x, y| {
            dot += @as(f64, x) * y;
            aa += @as(f64, x) * x;
            bb += @as(f64, y) * y;
        }
        worst = @min(worst, dot / @sqrt(aa * bb));
        const row = theirs[r * c.vocab ..][0..c.vocab];
        for (row, 0..) |x, j| if (j != t_theirs[r]) {
            margin = @min(margin, row[t_theirs[r]] - x);
        };
    }
    var routes: usize = 0;
    for (0..my_routes.len / slots) |i| {
        if (std.mem.eql(u32, my_routes[i * slots ..][0..slots], their_routes[i * slots ..][0..slots])) continue;
        if (routes == 0) std.debug.print("  layer {d} row {d}: Metal's route {any}, CUDA's {any}\n", .{ i / n, i % n, my_routes[i * slots ..][0..slots], their_routes[i * slots ..][0..slots] });
        routes += 1;
    }
    const ok = tokens == 0 and routes == 0;
    std.debug.print("{s} {s}: tokens differ on {d} of {d} rows, routes on {d} of {d} rows x layers (logits worst cosine {d:.7}, CUDA's smallest top-1 margin {e:.3})\n", .{ if (!gate) "info" else if (ok) "PASS" else "FAIL", name, tokens, n, routes, my_routes.len / slots, worst, margin });
    return ok or !gate;
}

/// The manifest's value of the line `key VALUE` (the first such line), or null.
fn manLine(text: []const u8, key: []const u8) ?[]const u8 {
    var lines = std.mem.tokenizeScalar(u8, text, '\n');
    while (lines.next()) |l| {
        if (l.len > key.len and std.mem.eql(u8, l[0..key.len], key) and l[key.len] == ' ') return l[key.len + 1 ..];
    }
    return null;
}

/// A real-layer dump is gated only when its layer and model revision are the ones the caller names (from outside it).
pub const Want = struct { layer: ?usize, model: ?[]const u8 };

/// Metal's own arms on every case, every row: bit-equal logits and identical ordered routes.
fn selfSame(name: []const u8, c: k1.config.Config, n: usize, a_lg: []const f32, b_lg: []const f32, a_rt: []const u32, b_rt: []const u32) bool {
    const v = c.vocab;
    const slots = c.top_k + 1;
    var bits: usize = 0;
    var routes: usize = 0;
    for (0..n) |r| {
        const x = std.mem.sliceAsBytes(a_lg[r * v ..][0..v]);
        const y = std.mem.sliceAsBytes(b_lg[r * v ..][0..v]);
        if (!std.mem.eql(u8, x, y)) {
            if (bits == 0) std.debug.print("  row {d}: first value off at byte {d}\n", .{ r, std.mem.indexOfDiff(u8, x, y).? });
            bits += 1;
        }
        for (0..c.layers) |l| {
            const i = (l * n + r) * slots;
            if (std.mem.eql(u32, a_rt[i..][0..slots], b_rt[i..][0..slots])) continue;
            if (routes == 0) std.debug.print("  layer {d} row {d}: A's route {any}, B's {any}\n", .{ l, r, a_rt[i..][0..slots], b_rt[i..][0..slots] });
            routes += 1;
        }
    }
    const ok = bits == 0 and routes == 0;
    std.debug.print("{s} {s}: logits differ in bits on {d} of {d} rows, routes on {d} of {d} rows x layers\n", .{ if (ok) "PASS" else "FAIL", name, bits, n, routes, n * c.layers });
    return ok;
}

/// Each case: the seeded checkpoint rewritten (a layer dump: its repacked `real`), matched to CUDA's, A and B compared.
pub fn run(a: std.mem.Allocator, gpa: std.mem.Allocator, io: std.Io, dump_path: []const u8, expect_rev: []const u8, want: Want, base: []const u8, ctl: fwd.Ctl, plant: Plant) !bool {
    var dd = try std.Io.Dir.cwd().openDir(io, dump_path, .{});
    defer dd.close(io);
    const man = try dd.readFileAlloc(io, "manifest", a, .limited(1 << 20));
    const real = std.mem.startsWith(u8, man, "kolibri1-layer 1\n"); // one gated case, the dump's own real/ checkpoint
    if (!real and !std.mem.startsWith(u8, man, "kolibri1-fixture 1\n")) return error.NotADump;
    const at = (std.mem.indexOf(u8, man, "\nrev ") orelse return error.NotADump) + 5;
    const rev = man[at..][0 .. std.mem.indexOfScalar(u8, man[at..], '\n') orelse man.len - at];
    if (!std.mem.eql(u8, rev, expect_rev)) {
        std.debug.print("FAIL the dump is at rev {s}, the expected rev is {s}\n", .{ rev, expect_rev });
        return false;
    }
    std.debug.print("info CUDA dump at rev {s} (expected)\n", .{rev});
    // the layer and model flags only mean something on a real-layer dump: a seeded dump refuses them
    if (!real and (want.layer != null or want.model != null)) {
        std.debug.print("FAIL the dump is a seeded fixture; --layer and --model-rev name a real-layer dump\n", .{});
        return false;
    }
    // each plant needs the gate it plants on: token:1 and route:1 the seeded exact gate, f64 the real layer's bound
    const f64_plant = plant == .@"f64:logit" or plant == .@"f64:route";
    if (plant != .none and f64_plant != real) {
        std.debug.print("FAIL plant {t} has no gate on this dump\n", .{plant});
        return false;
    }
    if (real) {
        // both must be present and nonempty on both sides: a missing line never matches an empty flag
        const got_layer = manLine(man, "layer");
        const got_model = manLine(man, "model");
        const layer_text = try std.fmt.allocPrint(a, "{d}", .{want.layer orelse 0});
        const ok = want.layer != null and want.model != null and want.model.?.len > 0 and got_layer != null and got_model != null and got_model.?.len > 0 and
            std.mem.eql(u8, got_layer.?, layer_text) and std.mem.eql(u8, got_model.?, want.model.?);
        if (!ok) {
            std.debug.print("FAIL the dump is layer {s} of model {s}; the gate needs --layer {?d} --model-rev {?s}\n", .{ got_layer orelse "missing", got_model orelse "missing", want.layer, want.model });
            return false;
        }
    }
    const ids = try a.alloc(u32, if (real) dump.tokens_n else dump.ids_n); // a layer dump: 640
    var prng = std.Random.DefaultPrng.init(fixture.prompt_seed);
    fixture.prompt(prng.random(), ids, 1024);
    const ids_line = try std.fmt.allocPrint(a, "{x:0>16}", .{std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(ids))});
    if (!std.mem.eql(u8, field(man, "ids", try std.fmt.allocPrint(a, "{d}", .{ids.len})) orelse "", ids_line)) {
        std.debug.print("FAIL the dump's prompt is not this prompt (ids hash {s})\n", .{ids_line});
        return false;
    }
    const device = try mtl.Device.init();
    defer device.deinit();
    k1.sel.keep_scores = true; // the picks gate reads every row's scores
    defer k1.sel.keep_scores = false;
    var ok = real or try fp4Rows(a, gpa, io, dd, man, device, ctl.fp4); // nvfp4.out: seeded dumps only
    if (!real) ok = try selRows(a, gpa, io, dd, man, device, ctl.sel) and ok;
    exact.plant_cache = plant == .@"cache:1";
    const layer = [_]@TypeOf(dump.cases[0]){.{ .name = "real", .shape = .{}, .exact = false }};
    for (if (real) &layer else &dump.cases) |cs| {
        const n = cs.tokens;
        const path = try std.fmt.allocPrint(a, "{s}/{s}", .{ if (real) dump_path else base, cs.name });
        if (!real) try std.Io.Dir.cwd().createDirPath(io, path);
        var dir = try std.Io.Dir.cwd().openDir(io, path, .{});
        defer dir.close(io);
        if (!real) try fixture.write(gpa, io, dir, cs.shape);
        const digest = &std.fmt.bytesToHex(try fixture.digest(gpa, io, path, dir), .lower);
        const same = std.mem.eql(u8, field(man, "case", cs.name) orelse "", digest);
        std.debug.print("{s} {s}: checkpoint sha256 {s} {s} CUDA's\n", .{ if (same) "PASS" else "FAIL", cs.name, digest, if (same) "==" else "!=" });
        if (!same) return false;
        var w = try k1.weights.load(gpa, io, device, path);
        defer w.deinit();
        const c = w.config;
        const len = c.layers * n * (c.top_k + 1);
        // a real layer's gate: the float64 reference over the same bytes and prompt (bound.zig, as CUDA's arm)
        var ck: ?core.checkpoint.Checkpoint = if (real) try core.checkpoint.Checkpoint.openModel(gpa, io, path) else null;
        defer if (ck) |*x| x.close();
        var map: ?k1.names.Map = if (ck) |*x| try k1.names.map(gpa, x, c) else null;
        defer if (map) |*m| m.deinit();
        const ref: ?bound.Reference = if (map) |*m| try bound.reference(a, m, c, ids) else null;
        if (c.max_context != 0) { // 1.1 past index_pool_size: refused by name before any buffer or allocation
            const before = fwd.live;
            const refused = if (fwd.Model.init(gpa, device, &w, c.max_context + 1, dump.chunk, ctl)) |m| blk: {
                var mm = m;
                mm.deinit();
                break :blk false;
            } else |e| e == error.PastIndexPool;
            const fine = refused and fwd.live == before;
            std.debug.print("{s} {s}: context {d} refused (PastIndexPool {}), model buffers alive {d} (before {d})\n", .{ if (fine) "PASS" else "FAIL", cs.name, c.max_context + 1, refused, fwd.live, before });
            ok = fine and ok;
        }
        const picks_buf = try device.buffer(len * 4, mtl.ResourceOptions.shared);
        defer picks_buf.deinit();
        var arm_a: struct { lg: []const f32 = &.{}, rt: []const u32 = &.{} } = .{};
        for ([_][]const u8{ "A", "B" }, [_]usize{ n, dump.chunk }, [_]usize{ n, cs.singles }) |arm, chunk, singles| {
            @memset(picks_buf.slice(u32, len), fixture.poison); // fresh per arm: a missed copy shows as poison
            var model = try fwd.Model.init(gpa, device, &w, n, chunk, ctl);
            defer model.deinit();
            // past the capacity every indexed layer's picks, row by row, near CUDA's (.top): the lists they make
            const sh = mtl.ResourceOptions.shared;
            const past = n -| k1.sparse.capacity(c);
            const tops: ?fwd.Top = if (model.sel) |x| .{ .buf = try device.buffer(c.layers * past * x.p.topk * 4, sh), .past = past, .scores = try device.buffer(c.layers * past * n * 4, sh), .q = try device.buffer(c.layers * past * c.heads * c.head_dim * 2, sh) } else null;
            defer if (tops) |t| for ([_]mtl.Buffer{ t.buf, t.scores.?, t.q.? }) |b| b.deinit();
            if (tops) |t| @memset(t.buf.slice(i32, c.layers * t.past * model.sel.?.p.topk), -1);
            if (!model.readersShareSource()) { // the logits cannot see a wrong cache: tokens and routes stay equal
                std.debug.print("FAIL {s} {s}: a reader does not hold its source's K and V\n", .{ cs.name, arm });
                ok = false;
            }
            const mine = try exact.run(a, &model, ids[0..n], chunk, singles, null, picks_buf, tops);
            const my_routes = try a.dupe(u32, picks_buf.slice(u32, len));
            if (chunk == n) arm_a = .{ .lg = mine, .rt = my_routes };
            const lg = try load(a, io, dd, man, try std.fmt.allocPrint(a, "{s}-{s}.logits", .{ cs.name, arm }), n * c.vocab * 4);
            const rt = try load(a, io, dd, man, try std.fmt.allocPrint(a, "{s}-{s}.routes", .{ cs.name, arm }), len * 4);
            const theirs = std.mem.bytesAsSlice(f32, lg);
            const their_routes = std.mem.bytesAsSlice(u32, rt);
            if (plant == .@"token:1") { // CUDA's row 0: its second-best token lifted past its winner
                const row = theirs[0..c.vocab];
                const top = std.mem.indexOfMax(f32, row);
                row[if (top == 0) 1 else 0] = row[top] + 1;
            }
            if (plant == .@"route:1") std.mem.swap(u32, &their_routes[2], &their_routes[3]);
            const name = try std.fmt.allocPrint(a, "{s} {s} Metal == CUDA", .{ cs.name, arm });
            ok = compare(a, name, c, n, cs.exact, mine, theirs, my_routes, their_routes) and ok;
            const rr: Routes = .{ .mine = my_routes, .theirs = their_routes, .n = n, .slots = c.top_k + 1 };
            if (tops) |t| ok = try picks(a, io, dd, man, cs.name, arm, t, &model, cs.exact, rr) and ok;
            if (ref) |*r| {
                const f: bound.Plant = switch (plant) {
                    .@"f64:logit" => .logit,
                    .@"f64:route" => .route,
                    else => .none,
                };
                _ = bound.flips(r, try std.fmt.allocPrint(a, "Metal vs CUDA {s} {s}", .{ cs.name, arm }), my_routes, their_routes, true);
                ok = try bound.judge(a, r, try std.fmt.allocPrint(a, "Metal {s} {s}", .{ cs.name, arm }), mine, my_routes, f) and ok;
            }
        }
        // B's calls on A's ring (max_rows n: no wrap), so every row adds the same keys in A's slots and fp32 order
        @memset(picks_buf.slice(u32, len), fixture.poison);
        var b_ring = try fwd.Model.init(gpa, device, &w, n, n, ctl);
        defer b_ring.deinit();
        const b_lg = try exact.run(a, &b_ring, ids[0..n], dump.chunk, cs.singles, null, picks_buf, null);
        const ab = try std.fmt.allocPrint(a, "{s} Metal A == B (B's calls on A's ring)", .{cs.name});
        ok = selfSame(ab, c, n, arm_a.lg, b_lg, arm_a.rt, picks_buf.slice(u32, len)) and ok;
    }
    return ok;
}

/// Picks two runs share in a row (both ascending, -1 after their count).
fn shared(x: []const i32, y: []const i32) usize {
    var i: usize = 0;
    var j: usize = 0;
    var n: usize = 0;
    while (i < x.len and j < y.len and x[i] >= 0 and y[j] >= 0) {
        if (x[i] == y[j]) n += 1;
        if (x[i] <= y[j]) i += 1 else j += 1;
    }
    return n;
}

/// A key's tie width: 2^-7 x scale x sum |q| |k| over heads and d, its score's move if every value is 2^-8 off.
fn width(q: []const u16, k: []const u16, heads: usize, scale: f32) f64 {
    var m: f64 = 0;
    for (0..heads) |h| for (0..128) |d| {
        m += @abs(bf(q[h * 128 + d]) * bf(k[d]));
    };
    return m * scale / 128;
}

fn bf(x: u16) f64 {
    return @as(f32, @bitCast(@as(u32, x) << 16));
}

fn median(xs: []usize) usize {
    std.mem.sort(usize, xs, {}, std.sort.asc(usize));
    return if (xs.len == 0) 0 else xs[xs.len / 2];
}

/// Both backends' routes of one arm, rows x layers: the first earlier layer whose route differs at a position.
const Routes = struct {
    mine: []const u32,
    theirs: []const u32,
    n: usize,
    slots: usize,

    fn flip(r: Routes, below: usize, row: usize) ?usize {
        for (0..below) |l| {
            const i = (l * r.n + row) * r.slots;
            if (!std.mem.eql(u32, r.mine[i..][0..r.slots], r.theirs[i..][0..r.slots])) return l;
        }
        return null;
    }

    /// Route flips at layers below `below` in rows up to `row`: what attention carries into the row.
    fn upTo(r: Routes, below: usize, row: usize) usize {
        var k: usize = 0;
        for (0..below) |l| for (0..row + 1) |i| {
            const at = (l * r.n + i) * r.slots;
            k += @intFromBool(!std.mem.eql(u32, r.mine[at..][0..r.slots], r.theirs[at..][0..r.slots]));
        };
        return k;
    }
};

/// Picks past the capacity: Metal's own top-k, differing from CUDA's on near ties; gated on decisive cases only.
fn picks(a: std.mem.Allocator, io: std.Io, dd: std.Io.Dir, man: []const u8, case: []const u8, arm: []const u8, t: fwd.Top, m: *const fwd.Model, gate: bool, rr: Routes) !bool {
    const c = m.c;
    const x = m.sel.?;
    const k = x.p.topk;
    const ctx = m.context;
    const qd = c.heads * c.head_dim;
    const kvd = c.kv_heads * c.head_dim;
    const len = c.layers * t.past * k;
    const name = try std.fmt.allocPrint(a, "{s}-{s}.top", .{ case, arm });
    const other_name = try std.fmt.allocPrint(a, "{s}-{s}.top", .{ case, if (arm[0] == 'A') "B" else "A" });
    const theirs = std.mem.bytesAsSlice(i32, try load(a, io, dd, man, name, len * 4));
    const other = std.mem.bytesAsSlice(i32, try load(a, io, dd, man, other_name, len * 4));
    const mine = t.buf.slice(i32, len);
    const sc = t.scores.?.slice(f32, c.layers * t.past * ctx);
    const qs = t.q.?.slice(u16, c.layers * t.past * qd);
    const cap = c.index.topk + c.index.local + c.index.sink;
    const scale: f32 = @floatCast(sparse_scale(c));
    var own_rows: usize = 0; // Metal's picks not the host rule's on its own scores
    var far: usize = 0; // differing picks off a near tie
    var bare: usize = 0; // of those, with no earlier layer's route flip at their position
    var diffs: std.ArrayList(usize) = .empty;
    var cuda: std.ArrayList(usize) = .empty;
    const want = try a.alloc(i32, k);
    var q: [16 * 128]u16 = undefined;
    for (0..c.layers * t.past) |r| {
        const th = theirs[r * k ..][0..k];
        if (th[0] == -1) continue; // not a scoring layer
        const l = r / t.past;
        const my = mine[r * k ..][0..k];
        const s = sc[r * ctx ..][0..ctx];
        const n = cap + r % t.past + 1 - c.index.sink - c.index.local; // keys the config scores at this position
        if (!try core.index_rows.ownPicks(a, s[0..n], my, want)) {
            if (own_rows == 0) std.debug.print("  layer {d} position {d}: Metal's picks are not the top-k of its scores\n", .{ l, cap + r % t.past });
            own_rows += 1;
            continue;
        }
        try diffs.append(a, k - shared(my, th));
        try cuda.append(a, k - shared(other[r * k ..][0..k], th));
        @memcpy(q[0 .. x.heads * 128], qs[r * qd ..][0 .. x.heads * 128]);
        core.nvfp4_round.roundBf16(q[0 .. x.heads * 128]); // the scoring copy
        const keys = m.k[x.roles[l].index_key_owner.?].slice(u16, ctx * kvd);
        var last: usize = @intCast(my[0]); // the row's 2,048th pick: its lowest score
        for (my) |p| if (core.index_rows.key(s[@intCast(p)], .exact) < core.index_rows.key(s[last], .exact)) {
            last = @intCast(p);
        };
        const w_last = width(&q, keys[(c.index.sink + last) * kvd ..], x.heads, scale);
        var i: usize = 0;
        var j: usize = 0;
        while (i < k or j < k) { // keys in one list only: both ascending
            const a_ = if (i < k) my[i] else std.math.maxInt(i32);
            const b_ = if (j < k) th[j] else std.math.maxInt(i32);
            if (a_ == b_) {
                i += 1;
                j += 1;
                continue;
            }
            const key: usize = @intCast(@min(a_, b_));
            if (a_ < b_) i += 1 else j += 1;
            const gap = @abs(@as(f64, s[key]) - s[last]);
            const w = width(&q, keys[(c.index.sink + key) * kvd ..], x.heads, scale) + w_last;
            if (gap <= w) continue;
            const pos = cap + r % t.past;
            const at_pos = rr.flip(l, pos);
            const at_key = rr.flip(l, c.index.sink + key);
            bare += @intFromBool(at_pos == null);
            if (far < 16) std.debug.print("  layer {d} position {d} key {d}: score {e}, the last pick's {e}, tie width {e}; " ++
                "an earlier layer's route differs at the position: {?d}, at the key: {?d}; " ++
                "earlier layers' route flips in rows up to the position: {d}\n", .{ l, pos, key, s[key], s[last], w, at_pos, at_key, rr.upTo(l, pos) });
            far += 1;
        }
    }
    const rows = diffs.items.len;
    const pass = own_rows == 0 and far == 0 and rows > 0;
    std.debug.print("{s} {s} {s} picks Metal vs CUDA: {d} rows x layers; {d} not the top-k of Metal's own scores; {d} differing picks off a near tie ({d} with no earlier route flip at their position); picks differing a row median {d} max {d} (CUDA's own A vs B: median {d} max {d})\n", .{ if (own_rows > 0) "FAIL" else if (!gate) "info" else if (pass) "PASS" else "FAIL", case, arm, rows + own_rows, own_rows, far, bare, median(diffs.items), if (rows > 0) diffs.items[rows - 1] else 0, median(cuda.items), if (rows > 0) cuda.items[rows - 1] else 0 });
    // Metal's own top-k is exact on every fixture; only the cross-backend near-tie distances are informational.
    return own_rows == 0 and (pass or !gate);
}

fn sparse_scale(c: k1.config.Config) f64 {
    return 1.0 / @as(f64, @floatFromInt(c.index.heads));
}

/// fixture_sel's rows through the forward's selection pipes: scores bits, picks and lists equal CUDA's sel.out.
fn selRows(a: std.mem.Allocator, gpa: std.mem.Allocator, io: std.Io, dd: std.Io.Dir, man: []const u8, device: mtl.Device, ctl: u8) !bool {
    const O = fs.Out;
    const theirs = std.mem.bytesAsSlice(u32, try load(a, io, dd, man, "sel.out", O.words * 4));
    const d = try fs.build(a);
    const pipes = try k1.sparse_rows.Pipes.init(gpa, device, ctl);
    defer pipes.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    var bufs: [5]mtl.Buffer = undefined;
    var made: usize = 0;
    defer for (bufs[0..made]) |b| b.deinit();
    for (&bufs, [_]usize{ d.q.len * 2, d.k.len * 2, fs.rows * 4, O.words * 4, fs.rows * fs.keys }) |*b, len| {
        b.* = try device.buffer(len, mtl.ResourceOptions.shared);
        made += 1;
    }
    @memcpy(bufs[0].slice(u16, d.q.len), d.q);
    @memcpy(bufs[1].slice(u16, d.k.len), d.k);
    @memcpy(bufs[2].slice(u32, fs.rows), &fs.pos);
    const mine = bufs[3].slice(u32, O.words);
    @memset(mine, 0);
    const cb = queue.commandBuffer();
    const e = cb.compute(.serial);
    const w = bufs[3];
    for (0..fs.sets) |set| {
        const at = set * fs.rows;
        try pipes.scores(e, .{ .buf = bufs[0], .off = at * fs.qs * 2 }, .{ .buf = bufs[1] }, .{ .buf = bufs[2] }, .{ .buf = w, .off = (O.scores + at * fs.keys) * 4 }, .{ .buf = w, .off = (O.counts + at) * 4 }, fs.rows, .{ .ld = fs.keys, .heads = fs.heads, .qs = fs.qs, .ks = fs.ks, .sink = fs.sink, .local = fs.local, .round_q = 1, .scale = fs.scale });
        e.barrier();
        try pipes.topk(e, .{ .buf = w, .off = (O.scores + at * fs.keys) * 4 }, .{ .buf = w, .off = (O.counts + at) * 4 }, .{ .buf = w, .off = (O.top + at * fs.topk) * 4 }, .{ .buf = w, .off = (O.picked + at) * 4 }, fs.rows, .{ .ld = fs.keys, .k = fs.topk });
        e.barrier();
        try pipes.lists(e, .{ .buf = bufs[2] }, .{ .buf = w, .off = (O.top + at * fs.topk) * 4 }, .{ .buf = w, .off = (O.picked + at) * 4 }, .{ .buf = w, .off = (O.lists + at * fs.cap) * 4 }, .{ .buf = w, .off = (O.lcounts + at) * 4 }, .{ .buf = bufs[4] }, fs.rows, .{ .k = fs.topk, .sink = fs.sink, .local = fs.local, .cap = fs.cap, .keys = fs.keys });
        e.barrier();
    }
    e.end();
    cb.commit();
    cb.wait();
    if (cb.failure()) |why| {
        std.debug.print("FAIL selection rows: {s}\n", .{why});
        return error.GpuFailed;
    }
    // each row's scores up to its count, picks and list up to its count; counts and the lists' mask rows too
    var off = [_]usize{ 0, 0, 0, 0 }; // scores (values), picks (rows), lists (rows), masks (the last set's rows)
    const mask = bufs[4].slice(u8, fs.rows * fs.keys);
    for (0..fs.sets * fs.rows) |r| {
        const n = @min(theirs[O.counts + r], fs.keys);
        const l = @min(theirs[O.lcounts + r], fs.cap);
        for (mine[O.scores + r * fs.keys ..][0..n], theirs[O.scores + r * fs.keys ..][0..n]) |x, y| off[0] += @intFromBool(x != y);
        off[0] += @intFromBool(mine[O.counts + r] != theirs[O.counts + r]);
        off[1] += @intFromBool(mine[O.picked + r] != theirs[O.picked + r] or !std.mem.eql(u32, mine[O.top + r * fs.topk ..][0..fs.topk], theirs[O.top + r * fs.topk ..][0..fs.topk]));
        off[2] += @intFromBool(mine[O.lcounts + r] != theirs[O.lcounts + r] or !std.mem.eql(u32, mine[O.lists + r * fs.cap ..][0..l], theirs[O.lists + r * fs.cap ..][0..l]));
        if (r >= fs.rows) { // the last set's masks: 1 on its listed keys only
            var on: usize = 0;
            for (mask[(r - fs.rows) * fs.keys ..][0..fs.keys]) |m| on += m;
            for (mine[O.lists + r * fs.cap ..][0..l]) |p| on += @intFromBool(mask[(r - fs.rows) * fs.keys + p] != 1);
            off[3] += @intFromBool(on != l);
        }
    }
    const ok = off[0] == 0 and off[1] == 0 and off[2] == 0 and off[3] == 0;
    std.debug.print("{s} selection rows Metal == CUDA: scores {d} values off, picks {d} and lists {d} of {d} rows differ, masks {d} of {d} (owner and reader rows; the last every-key row, the first selection rows, a near tie)\n", .{ if (ok) "PASS" else "FAIL", off[0], off[1], off[2], fs.sets * fs.rows, off[3], fs.rows });
    return ok;
}

/// core's hazard rows through the forward's NVFP4 pipe: equal to CUDA's nvfp4.out (same bits; NaN as a class), gated.
fn fp4Rows(a: std.mem.Allocator, gpa: std.mem.Allocator, io: std.Io, dd: std.Io.Dir, man: []const u8, device: mtl.Device, ctl: u8) !bool {
    const rows = try a.alloc(u16, dump.fp4_rows * dump.fp4_width);
    var prng = std.Random.DefaultPrng.init(dump.fp4_seed);
    core.nvfp4_round.hazards(prng.random(), rows);
    const theirs = std.mem.bytesAsSlice(u16, try load(a, io, dd, man, "nvfp4.out", rows.len * 2));
    const buf = try device.buffer(rows.len * 2, mtl.ResourceOptions.shared);
    defer buf.deinit();
    @memcpy(buf.slice(u16, rows.len), rows);
    const pipe = try k1.nvfp4.Pipe.init(gpa, device, ctl);
    defer pipe.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    const cb = queue.commandBuffer();
    const e = cb.compute(.serial);
    try pipe.rows(e, .{ .buf = buf }, rows.len);
    e.end();
    cb.commit();
    cb.wait();
    if (cb.failure()) |why| {
        std.debug.print("FAIL nvfp4 rows: {s}\n", .{why});
        return error.GpuFailed;
    }
    var off: usize = 0;
    for (buf.slice(u16, rows.len), theirs, 0..) |x, y, i| if (!core.nvfp4_round.same(x, y)) {
        if (off == 0) std.debug.print("  value {d} (group {d}): Metal 0x{x}, CUDA 0x{x}, input 0x{x}\n", .{ i, i / 16, x, y, rows[i] });
        off += 1;
    };
    std.debug.print("{s} nvfp4 rows Metal == CUDA: {d} of {d} values differ (witness, ties, clamps, -0, subnormals, inf, NaN)\n", .{ if (off == 0) "PASS" else "FAIL", off, rows.len });
    return off == 0;
}
