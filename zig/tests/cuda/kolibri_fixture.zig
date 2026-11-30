//! Kolibri-1 on CUDA over the Metal selftest's seeded checkpoints: every row's logits and routes, dumped for Metal.
const std = @import("std");
const cuda = @import("cuda");
const kolibri1 = @import("kolibri1");
const check = @import("check.zig");
const Rig = @import("kolibri_layer_tests.zig").Rig;
const Gpu = check.Gpu;

const fwd = kolibri1.forward;
const fixture = kolibri1.fixture;
const Sha256 = std.crypto.hash.sha2.Sha256;

const tokens_n = fixture.dump.tokens_n;
const chunk = fixture.dump.chunk;
const singles = fixture.dump.singles;

/// `kolibri-fixture OUT REV [skip]`: OUT/<case> checkpoints, A/B logits and routes, OUT/manifest; skip: a missed copy.
pub fn run(gpu: Gpu, out_path: []const u8, rev: []const u8, skip: bool) !void {
    const gpa = gpu.gpa;
    // the full head SHA
    if (rev.len != 40 or std.mem.indexOfNone(u8, rev, "0123456789abcdef") != null) return error.BadRev;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    try std.Io.Dir.cwd().createDirPath(gpu.io, out_path);
    var out = try std.Io.Dir.cwd().openDir(gpu.io, out_path, .{});
    defer out.close(gpu.io);
    var man: std.Io.Writer.Allocating = .init(a);
    const ids = try a.alloc(u32, tokens_n);
    var prng = std.Random.DefaultPrng.init(fixture.prompt_seed);
    fixture.prompt(prng.random(), ids, 1024); // every case's vocab
    try man.writer.print("kolibri1-fixture 1\nrev {s}\nids {d} {x:0>16}\n", .{ rev, tokens_n, std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(ids)) });
    var bad: usize = 0;
    for (fixture.dump.cases) |cs| {
        if (cs.shape.vocab != 1024) return error.VocabChanged;
        try out.createDirPath(gpu.io, cs.name);
        var dir = try out.openDir(gpu.io, cs.name, .{});
        defer dir.close(gpu.io);
        const path = try std.fmt.allocPrint(a, "{s}/{s}", .{ out_path, cs.name });
        try fixture.write(gpa, gpu.io, dir, cs.shape);
        const digest = try fixture.digest(gpa, gpu.io, path, dir);
        try man.writer.print("case {s} {s}\n", .{ cs.name, &std.fmt.bytesToHex(digest, .lower) });
        var rig: Rig = undefined;
        try rig.init(gpu, path, null, 1024, 2, tokens_n);
        defer rig.deinit();
        const c = rig.m.c;
        const slots = c.top_k + 1;
        const routes_len = c.layers * tokens_n * slots;
        var routes = try cuda.DeviceBuffer.alloc(gpu.d, routes_len * 4);
        defer routes.free();
        const poison = try a.alloc(u32, routes_len);
        @memset(poison, fixture.poison);
        const logits = try a.alloc(f32, tokens_n * c.vocab);
        const picks = try a.alloc(u32, routes_len);
        for ([_][]const u8{ "A", "B" }, 0..) |arm, slot| {
            try routes.upload(0, std.mem.sliceAsBytes(poison)); // fresh per arm: a missed copy shows as poison
            @memset(logits, std.math.nan(f32));
            var at: usize = 0;
            while (at < tokens_n) {
                const n: usize = if (slot == 0) tokens_n else if (at < singles) chunk else 1;
                // skip, the missing-copy control: B's last row runs without its route copy, so the run must fail
                rig.m.routes = if (skip and slot == 1 and at + n == tokens_n) null else .{ .buf = routes.ptr, .rows = tokens_n, .at = at };
                const rows = try a.alloc(usize, n);
                for (rows, 0..) |*x, i| x.* = i;
                try rig.m.forward(rig.ops(), &.{.{ .slot = slot, .p0 = at, .tokens = ids[at..][0..n] }}, at < singles or slot == 0, rows, rig.logits.ptr);
                try rig.s.synchronize();
                try rig.logits.download(0, std.mem.sliceAsBytes(logits[at * c.vocab ..][0 .. n * c.vocab]));
                at += n;
            }
            rig.m.routes = null;
            try routes.download(0, std.mem.sliceAsBytes(picks));
            const tokens = try a.alloc(u32, tokens_n);
            const nonfinite = fixture.argmaxRows(logits, c.vocab, tokens);
            const wrong = fixture.badRoute(picks, tokens_n, c.top_k, c.experts);
            if (nonfinite) |r| std.debug.print("FAIL kolibri1 fixture {s} {s}: row {d}'s logits are not all finite\n", .{ cs.name, arm, r });
            if (wrong) |w| std.debug.print("FAIL kolibri1 fixture {s} {s}: layer {d} row {d} is not a route: {any}\n", .{ cs.name, arm, w.layer, w.row, picks[(w.layer * tokens_n + w.row) * slots ..][0..slots] });
            if (nonfinite != null or wrong != null) bad += 1;
            // little-endian: <case>-<arm>.logits fp32 [row][vocab], <case>-<arm>.routes u32 [layer][row][slot]
            for ([_][]const u8{ "logits", "routes" }, [_][]const u8{ std.mem.sliceAsBytes(logits), std.mem.sliceAsBytes(picks) }) |kind, bytes| {
                const name = try std.fmt.allocPrint(a, "{s}-{s}.{s}", .{ cs.name, arm, kind });
                try out.writeFile(gpu.io, .{ .sub_path = name, .data = bytes });
                var h: [32]u8 = undefined;
                Sha256.hash(bytes, &h, .{});
                try man.writer.print("file {s} {d} {s}\n", .{ name, bytes.len, &std.fmt.bytesToHex(h, .lower) });
            }
            std.debug.print("RESULT kolibri1 fixture {s} {s}: {d} rows, {d} layers of routes, tokens hash {x:0>16}\n", .{ cs.name, arm, tokens_n, c.layers, std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(tokens)) });
        }
    }
    try out.writeFile(gpu.io, .{ .sub_path = "manifest", .data = man.written() });
    try check.expect(bad == 0, "kolibri1 fixture: {d} arms with a non-finite row or an unwritten or invalid route", .{bad});
    check.pass("kolibri1 fixture: {d} checkpoints, A and B, every row's logits finite and every route written and valid, in {s}", .{ fixture.dump.cases.len, out_path });
}
