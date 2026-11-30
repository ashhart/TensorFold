//! tf-kolibri-metal against: Metal on a CUDA dump's checkpoints; seeded: CUDA's tokens, a real layer: f64's bound.
const std = @import("std");
const mtl = @import("metal");
const core = @import("core");
const k1 = @import("kolibri1_metal");
const exact = @import("metal_exact.zig");

const fwd = k1.forward;
const fixture = k1.fixture;
const dump = fixture.dump;
const n = dump.tokens_n;
const bound = k1.bound;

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
fn compare(a: std.mem.Allocator, name: []const u8, c: k1.config.Config, gate: bool, mine: []const f32, theirs: []const f32, my_routes: []const u32, their_routes: []const u32) bool {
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

/// Metal's B against its A on every case: bits and routes equal before B's ring wraps (same keys, same order).
fn selfSame(name: []const u8, c: k1.config.Config, ring: usize, a_lg: []const f32, b_lg: []const f32, a_rt: []const u32, b_rt: []const u32) bool {
    const v = c.vocab;
    const slots = c.top_k + 1;
    const same = if (std.mem.indexOfScalar(bool, c.full[0..c.layers], false) == null) n else @min(n, ring);
    var bits = [2]usize{ 0, 0 }; // rows whose logits differ in any bit: before the wrap, past it
    var routes = [2]usize{ 0, 0 };
    var tokens: usize = 0;
    for (0..n) |r| {
        const past = @intFromBool(r >= same);
        const x = std.mem.sliceAsBytes(a_lg[r * v ..][0..v]);
        const y = std.mem.sliceAsBytes(b_lg[r * v ..][0..v]);
        if (!std.mem.eql(u8, x, y)) {
            if (bits[0] + bits[1] == 0) std.debug.print("  row {d}: first value off at byte {d}\n", .{ r, std.mem.indexOfDiff(u8, x, y).? });
            bits[past] += 1;
        }
        if (past == 1 and std.mem.indexOfMax(f32, a_lg[r * v ..][0..v]) != std.mem.indexOfMax(f32, b_lg[r * v ..][0..v])) tokens += 1;
        for (0..c.layers) |l| {
            const i = (l * n + r) * slots;
            if (std.mem.eql(u32, a_rt[i..][0..slots], b_rt[i..][0..slots])) continue;
            if (routes[0] + routes[1] == 0) std.debug.print("  layer {d} row {d}: A's route {any}, B's {any}\n", .{ l, r, a_rt[i..][0..slots], b_rt[i..][0..slots] });
            routes[past] += 1;
        }
    }
    const ok = bits[0] == 0 and routes[0] == 0;
    std.debug.print("{s} {s} Metal A == B: rows 0..{d} logits differ in bits on {d}, routes on {d} of {d} rows x layers\n", .{ if (ok) "PASS" else "FAIL", name, same - 1, bits[0], routes[0], same * c.layers });
    if (same < n) std.debug.print("info {s} Metal A vs B past B's ring ({d} keys), rows {d}..{d}: bits differ on {d}, tokens on {d}, routes on {d}\n", .{ name, ring, same, n - 1, bits[1], tokens, routes[1] });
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
    const ids = try a.alloc(u32, n);
    var prng = std.Random.DefaultPrng.init(fixture.prompt_seed);
    fixture.prompt(prng.random(), ids, 1024);
    const ids_line = try std.fmt.allocPrint(a, "{x:0>16}", .{std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(ids))});
    if (!std.mem.eql(u8, field(man, "ids", "640") orelse "", ids_line)) {
        std.debug.print("FAIL the dump's prompt is not this prompt (ids hash {s})\n", .{ids_line});
        return false;
    }
    const device = try mtl.Device.init();
    defer device.deinit();
    var ok = try fp4Rows(a, gpa, io, dd, man, device, ctl.fp4);
    exact.plant_cache = plant == .@"cache:1";
    const layer = [_]@TypeOf(dump.cases[0]){.{ .name = "real", .shape = .{}, .exact = false }};
    for (if (real) &layer else &dump.cases) |cs| {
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
        if (c.max_context != 0) { // 1.1 past every key: refused by name before any buffer or allocation
            const before = fwd.live;
            const refused = if (fwd.Model.init(gpa, device, &w, c.max_context + 1, dump.chunk, ctl)) |m| blk: {
                var mm = m;
                mm.deinit();
                break :blk false;
            } else |e| e == error.PastEveryKeyContext;
            const fine = refused and fwd.live == before;
            std.debug.print("{s} {s}: context {d} refused (PastEveryKeyContext {}), model buffers alive {d} (before {d})\n", .{ if (fine) "PASS" else "FAIL", cs.name, c.max_context + 1, refused, fwd.live, before });
            ok = fine and ok;
        }
        const picks_buf = try device.buffer(len * 4, mtl.ResourceOptions.shared);
        defer picks_buf.deinit();
        var arm_a: struct { lg: []const f32 = &.{}, rt: []const u32 = &.{} } = .{};
        for ([_][]const u8{ "A", "B" }, [_]usize{ n, dump.chunk }, [_]usize{ n, dump.singles }) |arm, chunk, singles| {
            @memset(picks_buf.slice(u32, len), fixture.poison); // fresh per arm: a missed copy shows as poison
            var model = try fwd.Model.init(gpa, device, &w, n, chunk, ctl);
            defer model.deinit();
            if (!model.readersShareSource()) { // the logits cannot see a wrong cache: tokens and routes stay equal
                std.debug.print("FAIL {s} {s}: a reader does not hold its source's K and V\n", .{ cs.name, arm });
                ok = false;
            }
            const mine = try exact.run(a, &model, ids, chunk, singles, null, picks_buf);
            const my_routes = try a.dupe(u32, picks_buf.slice(u32, len));
            if (chunk == n) arm_a = .{ .lg = mine, .rt = my_routes } else ok = selfSame(cs.name, c, model.ring, arm_a.lg, mine, arm_a.rt, my_routes) and ok;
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
            ok = compare(a, name, c, cs.exact, mine, theirs, my_routes, their_routes) and ok;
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
    }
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
