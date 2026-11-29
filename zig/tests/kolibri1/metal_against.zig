//! tf-kolibri-metal against: Metal on the seeded checkpoints of a CUDA dump (`kolibri-fixture`), token and route equal.
const std = @import("std");
const mtl = @import("metal");
const k1 = @import("kolibri1_metal");
const exact = @import("metal_exact.zig");

const fwd = k1.forward;
const fixture = k1.fixture;
const dump = fixture.dump;
const n = dump.tokens_n;

/// Host plants on Metal's copy of CUDA's dump: row 0's token moved, or layer 0 row 0's picks 2 and 3 swapped.
pub const Plant = enum { none, token, route };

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
        if (fixture.badRoute(rt, n, c.top_k, c.experts)) |w| {
            std.debug.print("FAIL {s}: {s}'s layer {d} row {d} is not a route (unwritten, out of range, repeated)\n", .{ name, who, w.layer, w.row });
            return false;
        }
    }
    var tokens: usize = 0;
    var worst: f64 = 1;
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
    }
    var routes: usize = 0;
    for (0..my_routes.len / slots) |i| {
        if (std.mem.eql(u32, my_routes[i * slots ..][0..slots], their_routes[i * slots ..][0..slots])) continue;
        if (routes == 0) std.debug.print("  layer {d} row {d}: Metal's route {any}, CUDA's {any}\n", .{ i / n, i % n, my_routes[i * slots ..][0..slots], their_routes[i * slots ..][0..slots] });
        routes += 1;
    }
    const ok = tokens == 0 and routes == 0;
    std.debug.print("{s} {s}: tokens differ on {d} of {d} rows, routes on {d} of {d} rows x layers (logits worst cosine {d:.7})\n", .{ if (!gate) "info" else if (ok) "PASS" else "FAIL", name, tokens, n, routes, my_routes.len / slots, worst });
    return ok or !gate;
}

/// Each manifest case: checkpoint rewritten, matched to CUDA's, A and B compared; the dump must be at `expect_rev`.
pub fn run(a: std.mem.Allocator, gpa: std.mem.Allocator, io: std.Io, dump_path: []const u8, expect_rev: []const u8, base: []const u8, ctl: fwd.Ctl, plant: Plant) !bool {
    var dd = try std.Io.Dir.cwd().openDir(io, dump_path, .{});
    defer dd.close(io);
    const man = try dd.readFileAlloc(io, "manifest", a, .limited(1 << 20));
    if (!std.mem.startsWith(u8, man, "kolibri1-fixture 1\n")) return error.NotADump;
    const at = (std.mem.indexOf(u8, man, "\nrev ") orelse return error.NotADump) + 5;
    const rev = man[at..][0 .. std.mem.indexOfScalar(u8, man[at..], '\n') orelse man.len - at];
    if (!std.mem.eql(u8, rev, expect_rev)) {
        std.debug.print("FAIL the dump is at rev {s}, the expected rev is {s}\n", .{ rev, expect_rev });
        return false;
    }
    std.debug.print("info CUDA dump at rev {s} (expected)\n", .{rev});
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
    var ok = true;
    for (dump.cases) |cs| {
        const path = try std.fmt.allocPrint(a, "{s}/{s}", .{ base, cs.name });
        try std.Io.Dir.cwd().createDirPath(io, path);
        var dir = try std.Io.Dir.cwd().openDir(io, path, .{});
        defer dir.close(io);
        try fixture.write(gpa, io, dir, cs.shape);
        const digest = &std.fmt.bytesToHex(try fixture.digest(gpa, io, path, dir), .lower);
        const same = std.mem.eql(u8, field(man, "case", cs.name) orelse "", digest);
        std.debug.print("{s} {s}: checkpoint sha256 {s} {s} CUDA's\n", .{ if (same) "PASS" else "FAIL", cs.name, digest, if (same) "==" else "!=" });
        if (!same) return false;
        var w = try k1.weights.load(gpa, io, device, path);
        defer w.deinit();
        const c = w.config;
        const len = c.layers * n * (c.top_k + 1);
        const picks_buf = try device.buffer(len * 4, mtl.ResourceOptions.shared);
        defer picks_buf.deinit();
        for ([_][]const u8{ "A", "B" }, [_]usize{ n, dump.chunk }, [_]usize{ n, dump.singles }) |arm, chunk, singles| {
            @memset(picks_buf.slice(u32, len), fixture.poison); // fresh per arm: a missed copy shows as poison
            var model = try fwd.Model.init(gpa, device, &w, n, chunk, ctl);
            defer model.deinit();
            const mine = try exact.run(a, &model, ids, chunk, singles, null, picks_buf);
            const my_routes = try a.dupe(u32, picks_buf.slice(u32, len));
            const lg = try load(a, io, dd, man, try std.fmt.allocPrint(a, "{s}-{s}.logits", .{ cs.name, arm }), n * c.vocab * 4);
            const rt = try load(a, io, dd, man, try std.fmt.allocPrint(a, "{s}-{s}.routes", .{ cs.name, arm }), len * 4);
            const theirs = std.mem.bytesAsSlice(f32, lg);
            const their_routes = std.mem.bytesAsSlice(u32, rt);
            if (plant == .token) { // CUDA's row 0: its second-best token lifted past its winner
                const row = theirs[0..c.vocab];
                const top = std.mem.indexOfMax(f32, row);
                row[if (top == 0) 1 else 0] = row[top] + 1;
            }
            if (plant == .route) std.mem.swap(u32, &their_routes[2], &their_routes[3]);
            const name = try std.fmt.allocPrint(a, "{s} {s} Metal == CUDA", .{ cs.name, arm });
            ok = compare(a, name, c, cs.exact, mine, theirs, my_routes, their_routes) and ok;
        }
    }
    return ok;
}
