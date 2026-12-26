//! Phase 0 bench tests: hand-checked reuse economics and a real exact A/B run on a synthetic GGUF checkpoint.
const std = @import("std");
const bench = @import("bench.zig");
const runner = @import("gguf_runner.zig");
const fixture = @import("agent_hibernate_test.zig");
const t = std.testing;

fn near(want: f64, got: f64) !void {
    try t.expectApproxEqRel(want, got, 1e-12);
}

/// The runner's own timings are whole microseconds; a wall clock around its prefill and decode almost never is.
fn wholeMicros(s: f64) !void {
    const us = s * 1e6;
    try t.expect(us >= 0 and @abs(us - @round(us)) < 1e-3);
}

fn round(control: u8, snapshot: u8, recompute: u8) bench.Round {
    return .{
        .control_hash = @splat(control),
        .snapshot_hash = @splat(snapshot),
        .recompute_hash = @splat(recompute),
        .freeze_s = 0.001,
        .write_s = 0.001,
        .read_s = 0.001,
        .thaw_s = 0.001,
        .restore_s = 0.002,
        .recompute_s = 0.01,
        .compressed_bytes = 1000,
        .uncompressed_bytes = 4000,
    };
}

/// `bench.summarize` over copies of `rows`, as `bench.run` reports measured rounds.
fn report(rows: []const bench.Round) !bench.Report {
    const owned = try t.allocator.dupe(bench.Round, rows);
    errdefer t.allocator.free(owned);
    return bench.summarize(t.allocator, .{ .prompt_tokens = &.{ 1, 2 }, .snapshot_path = "unused.tfsnap" }, owned);
}

test "bench: economics match hand-computed F/S, C/B, R, T* and north star" {
    const p: bench.Prices = .{ .disk_read_mib_s = 1000, .gpu_cost_per_hr = 3.6, .ram_cost_per_gb_hr = 1.0, .retain_hours = 2 };
    const e = bench.economics(p, 0.1, 0.05, 0.25, 1.2, 2_000_000_000, true);
    try near(0.2, e.decode_s);
    try near(1.0, e.f_over_s);
    try near(2.0, e.retained_gb);
    try near(2.0, e.d_per_hr);
    try near(0.00015, e.e_cost);
    try near(0.001, e.g_over_p);
    try near(4000.15, e.r);
    try near(0.000425, e.t_star_hr);
    try near(0.95, e.saved_s);
    try near(0.475, e.saved_s_per_gb);
    try near(2e9 / (1000.0 * 1048576.0), e.c_over_b);
    try t.expect(!e.snapshot_wins_io);

    try t.expectEqual(@as(f64, 0), bench.economics(p, 0.1, 0.05, 0.25, 1.2, 2_000_000_000, false).saved_s_per_gb);
    var free_ram = p;
    free_ram.ram_cost_per_gb_hr = 0;
    try t.expect(std.math.isPositiveInf(bench.economics(free_ram, 0.1, 0.05, 0.25, 1.2, 1000, true).t_star_hr));
    const never = bench.economics(p, 5.0, 2.0, 2.2, 1.2, 1000, true);
    try t.expectEqual(@as(f64, 0), never.t_star_hr);
    try t.expectEqual(@as(f64, 0), never.saved_s_per_gb);
    const fast_disk = bench.economics(.{ .disk_read_mib_s = 1e9 }, 0.1, 0.05, 0.25, 1.2, 1000, true);
    try t.expect(fast_disk.snapshot_wins_io);
    var bad = p;
    bad.disk_read_mib_s = 0;
    try t.expect(!bad.valid());
    bad = p;
    bad.gpu_cost_per_hr = std.math.nan(f64);
    try t.expect(!bad.valid());
}

test "bench: real E-Snapshot vs R-Recompute A/B is 0-ULP exact every round, greedy and seeded, with JSON" {
    const gpa = t.allocator;
    const io = t.io;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const raw = try fixture.buildTinyGguf(gpa);
    defer gpa.free(raw);
    try tmp.dir.writeFile(io, .{ .sub_path = "tiny.gguf", .data = raw });
    const path = try tmp.dir.realPathFileAlloc(io, "tiny.gguf", a);
    var problem: []const u8 = "";
    var rt = try runner.LoadedRuntime.open(gpa, io, path, a, &problem);
    defer rt.deinit();
    const snap = try std.fs.path.join(a, &.{ std.testing.TmpDir.parent_dir_path, &tmp.sub_path, "b.tfsnap" });

    const prompt = [_]u32{ 1, 2, 3 };
    const modes = [_]struct { bool, @import("format.zig").SamplingState }{
        .{ false, .{} },
        .{ true, .{ .enabled = true, .seed = 20270101, .temperature = 0.9, .top_k = 8, .top_p = 0.95 } },
    };
    for (modes) |m| {
        var rep = try bench.run(gpa, io, &rt, .{
            .prompt_tokens = &prompt,
            .steps = 4,
            .rounds = 2,
            .snapshot_path = snap,
            .keep_snapshot = m[0],
            .sampling = m[1],
        });
        defer rep.deinit();
        try t.expect(rep.all_exact);
        for (rep.rounds) |r| {
            try t.expect(r.exact());
            // freeze and thaw are the runner's serialize and deserialize times, not its prefill and decode
            try wholeMicros(r.freeze_s);
            try wholeMicros(r.thaw_s);
            try t.expectEqualSlices(u8, &rep.rounds[0].control_hash, &r.recompute_hash);
            try t.expect(r.compressed_bytes > 0 and r.uncompressed_bytes > 0);
        }
        const kept = if (tmp.dir.access(io, "b.tfsnap", .{})) true else |_| false;
        try t.expectEqual(m[0], kept);

        var json: std.Io.Writer.Allocating = .init(a);
        try bench.writeJson(&json.writer, &rep);
        const doc = try std.json.parseFromSlice(std.json.Value, a, json.written(), .{});
        const obj = doc.value.object;
        try t.expect(obj.get("all_exact").?.bool);
        try t.expectEqual(@as(usize, 2), obj.get("per_round").?.array.items.len);
        for ([_][]const u8{ "freeze_ms", "thaw_ms", "recompute_ms", "f_over_s_ms", "c_over_b_ms", "r", "t_star_hr" }) |k| {
            try t.expect(obj.get(k) != null);
        }
        try t.expectEqualStrings(if (m[1].enabled) "seeded" else "greedy", obj.get("sampling_mode").?.string);
        var human: std.Io.Writer.Allocating = .init(a);
        try bench.writeHuman(&human.writer, &rep);
        try t.expect(std.mem.indexOf(u8, human.written(), "PASS 0-ULP") != null);
    }

    // an existing file is never replaced or removed: the bench's own kept snapshot, then a user's file
    const kept_bytes = try tmp.dir.readFileAlloc(io, "b.tfsnap", a, .unlimited);
    try tmp.dir.writeFile(io, .{ .sub_path = "precious.tfsnap", .data = "user data" });
    const precious = try std.fs.path.join(a, &.{ std.testing.TmpDir.parent_dir_path, &tmp.sub_path, "precious.tfsnap" });
    for ([_][]const u8{ snap, precious }) |p| for ([_]bool{ false, true }) |keep| {
        const o: bench.Options = .{ .prompt_tokens = &prompt, .steps = 2, .rounds = 1, .snapshot_path = p, .keep_snapshot = keep };
        try t.expectError(error.SnapshotPathExists, bench.run(gpa, io, &rt, o));
    };
    try t.expectEqualSlices(u8, kept_bytes, try tmp.dir.readFileAlloc(io, "b.tfsnap", a, .unlimited));
    try t.expectEqualStrings("user data", try tmp.dir.readFileAlloc(io, "precious.tfsnap", a, .unlimited));

    const bad_opts = [_]bench.Options{
        .{ .prompt_tokens = &prompt, .rounds = 0, .snapshot_path = snap },
        .{ .prompt_tokens = &prompt, .rounds = bench.max_rounds + 1, .snapshot_path = snap },
        .{ .prompt_tokens = &prompt, .steps = 0, .snapshot_path = snap },
        .{ .prompt_tokens = &.{}, .snapshot_path = snap },
        .{ .prompt_tokens = &prompt, .snapshot_path = snap, .prices = .{ .ram_cost_per_gb_hr = -1 } },
    };
    for (bad_opts) |o| try t.expectError(error.InvalidBenchOptions, bench.run(gpa, io, &rt, o));
}

test "bench: a diverging snapshot, recompute or control fails closed: not exact, north star 0, FAIL in both reports" {
    const a = t.allocator;
    var ok = try report(&.{ round(7, 7, 7), round(7, 7, 7) });
    defer ok.deinit();
    try t.expect(ok.all_exact and ok.econ.saved_s_per_gb > 0);
    try t.expect(!round(7, 8, 7).exact() and !round(7, 7, 8).exact() and !round(8, 7, 7).exact());
    const cases = [_][2]bench.Round{
        .{ round(7, 7, 7), round(7, 8, 7) }, // the thawed snapshot's continuation differs
        .{ round(7, 7, 7), round(7, 7, 8) }, // the cold recompute's differs
        .{ round(7, 7, 7), round(9, 9, 9) }, // round 2's control differs from round 1's
    };
    for (cases) |rows| {
        var rep = try report(&rows);
        defer rep.deinit();
        try t.expect(!rep.all_exact);
        try t.expectEqual(@as(f64, 0), rep.econ.saved_s_per_gb);
        var json: std.Io.Writer.Allocating = .init(a);
        defer json.deinit();
        try bench.writeJson(&json.writer, &rep);
        const doc = try std.json.parseFromSlice(std.json.Value, a, json.written(), .{});
        defer doc.deinit();
        try t.expect(!doc.value.object.get("all_exact").?.bool);
        try t.expectEqual(@as(f64, 0), doc.value.object.get("saved_accel_s_per_gb").?.float);
        var human: std.Io.Writer.Allocating = .init(a);
        defer human.deinit();
        try bench.writeHuman(&human.writer, &rep);
        try t.expect(std.mem.indexOf(u8, human.written(), "exactness     : FAIL") != null);
    }
    var json: std.Io.Writer.Allocating = .init(a);
    defer json.deinit();
    var diverged = try report(&.{ round(7, 7, 7), round(7, 8, 7) });
    defer diverged.deinit();
    try bench.writeJson(&json.writer, &diverged);
    const doc = try std.json.parseFromSlice(std.json.Value, a, json.written(), .{});
    defer doc.deinit();
    const rounds = doc.value.object.get("per_round").?.array.items;
    try t.expect(rounds[0].object.get("exact").?.bool and !rounds[1].object.get("exact").?.bool);
}
