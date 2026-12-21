//! Host regression tests for empirical 1-vs-4 layer calibration, JSON u64/float hardening, and atomic saves.
const std = @import("std");
const node = @import("node.zig");
const cal = @import("placement_cal.zig");

const Store = cal.Store;
const EnvFingerprint = cal.EnvFingerprint;
const UpdateOutcome = cal.UpdateOutcome;

test "1-vs-4 layer calibration cancels overhead, keeps min, and invalidates on driver/binary drift" {
    try std.testing.expectApproxEqAbs(@as(f64, 2.5), try cal.stepMsPerLayer(4.0, 11.5), 1e-12);
    try std.testing.expectError(error.NonMonotonicTiming, cal.stepMsPerLayer(5.0, 5.0));
    try std.testing.expectError(error.InvalidTiming, cal.stepMsPerLayer(0.0, 3.0));
    try std.testing.expectError(error.InvalidTiming, cal.stepMsPerLayer(std.math.nan(f64), 3.0));

    var store = Store.init(std.testing.allocator);
    defer store.deinit();

    const fp1: EnvFingerprint = .{
        .driver_version = "drv-570.12",
        .binary_build_id = "tf-build-aaa111",
        .chip = "Apple M3 Ultra",
        .model_id = "demo-70b",
    };
    try std.testing.expectEqual(UpdateOutcome.inserted, try store.record(1001, "node-a", fp1, 3.0, 12.0));
    try std.testing.expectApproxEqAbs(@as(f64, 3.0), store.lookup(1001, fp1).?, 1e-12);

    // Slower noisy measurement must never overwrite the faster baseline.
    try std.testing.expectEqual(UpdateOutcome.kept_faster_existing, try store.record(1001, "node-a", fp1, 3.0, 18.0));
    try std.testing.expectApproxEqAbs(@as(f64, 3.0), store.lookup(1001, fp1).?, 1e-12);

    // Strictly faster measurement updates the min-keep baseline.
    try std.testing.expectEqual(UpdateOutcome.improved_min, try store.record(1001, "node-a", fp1, 3.0, 9.0));
    try std.testing.expectApproxEqAbs(@as(f64, 2.0), store.lookup(1001, fp1).?, 1e-12);

    // Driver or binary change invalidates the cached measurement and allows fresh replacement.
    var fp2 = fp1;
    fp2.driver_version = "drv-575.00";
    try std.testing.expectEqual(@as(?f64, null), store.lookup(1001, fp2));
    try std.testing.expectEqual(
        UpdateOutcome.invalidated_and_replaced,
        try store.record(1001, "node-a", fp2, 3.0, 15.0),
    );
    try std.testing.expectApproxEqAbs(@as(f64, 4.0), store.lookup(1001, fp2).?, 1e-12);
}

test "layer-ms.json persists atomically under ~/.local/state/tensorfold/ and drives weighted stage split" {
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", a);
    defer a.free(dir_path);
    const full_path = try cal.pathUnder(a, dir_path);
    defer a.free(full_path);

    var store = Store.init(a);
    defer store.deinit();
    const fp_a: EnvFingerprint = .{
        .driver_version = "drv-1",
        .binary_build_id = "bin-1",
        .chip = "fast-gpu",
        .model_id = "m",
    };
    const fp_b: EnvFingerprint = .{
        .driver_version = "drv-1",
        .binary_build_id = "bin-1",
        .chip = "slow-gpu",
        .model_id = "m",
    };
    _ = try store.record(10, "fast", fp_a, 1.0, 4.0);
    _ = try store.record(20, "slow", fp_b, 1.0, 13.0);
    try store.saveAtomic(std.testing.io, full_path);

    var reloaded = try Store.load(a, std.testing.io, full_path);
    defer reloaded.deinit();
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), reloaded.lookup(10, fp_a).?, 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 4.0), reloaded.lookup(20, fp_b).?, 1e-9);

    const nodes = [_]node.Inventory{
        .{ .id = 10, .name = .of("fast"), .chip = .of("fast-gpu"), .gpu_limit = 128 * node.gib },
        .{ .id = 20, .name = .of("slow"), .chip = .of("slow-gpu"), .gpu_limit = 128 * node.gib },
    };
    const weights = try reloaded.stageWeights(a, &nodes, 2, 1, .{
        .driver_version = "drv-1",
        .binary_build_id = "bin-1",
        .model_id = "m",
    });
    defer a.free(weights);
    try std.testing.expectEqual(@as(u64, 4 * weights[1]), weights[0]);
}

test "partial calibration falls back uniformly to static weights without mixing scales" {
    const a = std.testing.allocator;
    var store = Store.init(a);
    defer store.deinit();

    const fp: EnvFingerprint = .{
        .driver_version = "drv-1",
        .binary_build_id = "bin-1",
        .chip = "Apple M3 Ultra",
        .model_id = "m",
    };
    // Only node 0 is calibrated; node 1 has identical 512 GiB memory but no calibration entry.
    _ = try store.record(100, "node-a", fp, 1.0, 4.0);
    const nodes = [_]node.Inventory{
        .{ .id = 100, .name = .of("node-a"), .chip = .of("Apple M3 Ultra"), .gpu_limit = 512 * node.gib },
        .{ .id = 200, .name = .of("node-b"), .chip = .of("Apple M3 Ultra"), .gpu_limit = 512 * node.gib },
    };
    const weights = try store.stageWeights(a, &nodes, 2, 1, fp);
    defer a.free(weights);
    try std.testing.expectEqual(weights[0], weights[1]);
    try std.testing.expectEqual(@as(u64, 512), weights[0]);
}

test "saveAtomic uses exclusive unique temp files safe under concurrent writers" {
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", a);
    defer a.free(dir_path);
    const full_path = try cal.pathUnder(a, dir_path);
    defer a.free(full_path);

    const parent = std.fs.path.dirname(full_path).?;
    try std.Io.Dir.cwd().createDirPath(std.testing.io, parent);
    var pdir = try std.Io.Dir.cwd().openDir(std.testing.io, parent, .{ .iterate = true });
    defer pdir.close(std.testing.io);
    try pdir.writeFile(std.testing.io, .{ .sub_path = "layer-ms.json.tmp.0", .data = "foreign-writer" });

    const Worker = struct {
        path: []const u8,
        id: u64,
        err: ?anyerror = null,

        fn run(w: *@This()) void {
            var store = Store.init(std.testing.allocator);
            defer store.deinit();
            const fp: EnvFingerprint = .{
                .driver_version = "drv-1",
                .binary_build_id = "bin-1",
                .chip = "gpu",
                .model_id = "m",
            };
            for (0..4) |k| {
                const t4: f64 = 4.0 + @as(f64, @floatFromInt(k + 1));
                _ = store.record(w.id, "n", fp, 1.0, t4) catch |e| {
                    w.err = e;
                    return;
                };
                store.saveAtomic(std.testing.io, w.path) catch |e| {
                    w.err = e;
                    return;
                };
            }
        }
    };

    var workers: [4]Worker = undefined;
    var threads: [4]std.Thread = undefined;
    for (&workers, &threads, 0..) |*w, *t, i| {
        w.* = .{ .path = full_path, .id = 50 + i };
        t.* = try std.Thread.spawn(.{}, Worker.run, .{w});
    }
    for (&threads) |t| t.join();
    for (workers) |w| if (w.err) |e| return e;

    const decoy = try pdir.readFileAlloc(std.testing.io, "layer-ms.json.tmp.0", a, .limited(64));
    defer a.free(decoy);
    try std.testing.expectEqualStrings("foreign-writer", decoy);

    var reloaded = try Store.load(a, std.testing.io, full_path);
    defer reloaded.deinit();
    try std.testing.expectEqual(@as(usize, 1), reloaded.entries.items.len);
}

test "unsigned u64 node_id high-bit round-trip, tiny floats, stageWeights clamping, and samples u32 cap" {
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", a);
    defer a.free(dir_path);
    const full_path = try cal.pathUnder(a, dir_path);
    defer a.free(full_path);

    const high_bit: u64 = @as(u64, 1) << 63;
    const max_u64: u64 = std.math.maxInt(u64);
    const fp: EnvFingerprint = .{
        .driver_version = "drv-1",
        .binary_build_id = "bin-1",
        .chip = "gpu",
        .model_id = "m",
    };

    var store = Store.init(a);
    defer store.deinit();
    _ = try store.record(high_bit, "hi", fp, 1.0e-12, 4.0e-12);
    _ = try store.record(max_u64, "max", fp, 1.0e-300, 4.0e-300);
    try store.saveAtomic(std.testing.io, full_path);

    var reloaded = try Store.load(a, std.testing.io, full_path);
    defer reloaded.deinit();
    try std.testing.expectApproxEqRel(@as(f64, 1.0e-12), reloaded.lookup(high_bit, fp).?, 1e-12);
    try std.testing.expectApproxEqRel(@as(f64, 1.0e-300), reloaded.lookup(max_u64, fp).?, 1e-12);

    // Extreme tiny ms/layer clamps safely to max_stage_weight without float-to-int abort.
    const nodes = [_]node.Inventory{
        .{ .id = high_bit, .name = .of("hi"), .chip = .of("gpu"), .gpu_limit = 64 * node.gib },
        .{ .id = max_u64, .name = .of("max"), .chip = .of("gpu"), .gpu_limit = 64 * node.gib },
    };
    const weights = try reloaded.stageWeights(a, &nodes, 2, 1, fp);
    defer a.free(weights);
    try std.testing.expectEqual(cal.max_stage_weight, weights[0]);
    try std.testing.expectEqual(cal.max_stage_weight, weights[1]);

    // samples = 4294967296 (> maxInt(u32)) and u64 node_id overflow fail closed as CorruptCalibration.
    const bad_samples =
        "{\"version\":1,\"entries\":[{\"node_id\":1,\"node_name\":\"n\",\"ms_per_layer\":1.0," ++
        "\"t1_ms\":1.0,\"t4_ms\":4.0,\"samples\":4294967296,\"driver_version\":\"d\"," ++
        "\"binary_build_id\":\"b\",\"chip\":\"c\",\"model_id\":\"m\"}]}";
    try std.testing.expectError(error.CorruptCalibration, cal.parseJson(a, bad_samples));

    const bad_nid =
        "{\"version\":1,\"entries\":[{\"node_id\":18446744073709551616,\"node_name\":\"n\"," ++
        "\"ms_per_layer\":1.0,\"t1_ms\":1.0,\"t4_ms\":4.0,\"samples\":1,\"driver_version\":\"d\"," ++
        "\"binary_build_id\":\"b\",\"chip\":\"c\",\"model_id\":\"m\"}]}";
    try std.testing.expectError(error.CorruptCalibration, cal.parseJson(a, bad_nid));
}

test "Store.record and parseJson leak zero allocations across every OOM failure point" {
    const Scenarios = struct {
        fn recordMany(a: std.mem.Allocator) !void {
            var store = Store.init(a);
            defer store.deinit();
            const fp: EnvFingerprint = .{
                .driver_version = "drv-1",
                .binary_build_id = "bin-1",
                .chip = "gpu",
                .model_id = "m",
            };
            _ = try store.record(1, "node-1", fp, 1.0, 4.0);
            _ = try store.record(2, "node-2", fp, 1.0, 7.0);
            _ = try store.record(3, "node-3", fp, 1.0, 10.0);
        }

        fn parseMany(a: std.mem.Allocator) !void {
            const sample_json =
                "{\"version\":1,\"entries\":[" ++
                "{\"node_id\":18446744073709551615,\"node_name\":\"a\",\"ms_per_layer\":1.0e-6," ++
                "\"t1_ms\":1.0e-6,\"t4_ms\":4.0e-6,\"samples\":2,\"driver_version\":\"d\"," ++
                "\"binary_build_id\":\"b\",\"chip\":\"c\",\"model_id\":\"m\"}," ++
                "{\"node_id\":9223372036854775808,\"node_name\":\"b\",\"ms_per_layer\":2.0," ++
                "\"t1_ms\":1.0,\"t4_ms\":7.0,\"samples\":5,\"driver_version\":\"d\"," ++
                "\"binary_build_id\":\"b\",\"chip\":\"c\",\"model_id\":\"m\"}]}";
            var store = try cal.parseJson(a, sample_json);
            defer store.deinit();
        }
    };
    try std.testing.checkAllAllocationFailures(std.testing.allocator, Scenarios.recordMany, .{});
    try std.testing.checkAllAllocationFailures(std.testing.allocator, Scenarios.parseMany, .{});
}
