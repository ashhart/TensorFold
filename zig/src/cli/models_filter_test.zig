//! Host unit tests for `tensorfold models` backend, memory budget, and parameter-count filtering.
const std = @import("std");
const catalog = @import("catalog.zig");
const models = @import("models.zig");
const models_filter = @import("models_filter.zig");
const sys = @import("sys");
const Machine = sys.machine.Machine;
const Entry = catalog.Entry;
const gib = sys.machine.gib;

fn mac(chip: []const u8, cores: u32, memory: u64) Machine {
    var m: Machine = .{
        .backend = .metal,
        .unified = true,
        .gpu_cores = cores,
        .memory = memory,
        .gpu_limit = sys.machine.defaultGpuLimit(memory),
    };
    m.setChip(chip);
    m.bandwidth = sys.machine.bandwidthFor(chip, cores);
    return m;
}

fn jsonNum(v: std.json.Value) !f64 {
    return switch (v) {
        .float => |f| f,
        .integer => |i| @floatFromInt(i),
        else => error.TestUnexpectedResult,
    };
}

fn has(text: []const u8, needle: []const u8) bool {
    if (std.mem.indexOf(u8, text, needle) != null) return true;
    std.debug.print("missing \"{s}\" in:\n{s}\n", .{ needle, text });
    return false;
}

fn expectParseErr(a: std.mem.Allocator, args: []const []const u8, needle: []const u8) !void {
    switch (try models_filter.parseArgs(a, args)) {
        .ok => {
            std.debug.print("expected parse error containing \"{s}\" for args\n", .{needle});
            return error.TestUnexpectedResult;
        },
        .err => |msg| try std.testing.expect(has(msg, needle)),
    }
}

test "models filter: backend flag parses case-insensitively and rejects unknown or missing values" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const cases = [_]struct { arg: []const u8, want: catalog.TargetBackend }{
        .{ .arg = "metal", .want = .metal },
        .{ .arg = "METAL", .want = .metal },
        .{ .arg = "Cuda", .want = .cuda },
        .{ .arg = "HiP", .want = .hip },
        .{ .arg = "VULKAN", .want = .vulkan },
        .{ .arg = "Cpu", .want = .cpu },
    };
    for (cases) |c| {
        const res = try models_filter.parseArgs(a, &.{ "--backend", c.arg });
        try std.testing.expectEqual(c.want, res.ok.backend.?);
        try std.testing.expect(res.ok.hasFilter());
    }
    const eq = try models_filter.parseArgs(a, &.{"--backend=CUDA"});
    try std.testing.expectEqual(catalog.TargetBackend.cuda, eq.ok.backend.?);

    try expectParseErr(a, &.{"--backend"}, "missing value for --backend");
    try expectParseErr(a, &.{ "--backend", "tpu" }, "unknown backend 'tpu'");
    try expectParseErr(a, &.{ "--backend", "rocm" }, "metal, cuda, hip, vulkan, cpu");
    try expectParseErr(a, &.{"--backend="}, "unknown backend ''");
    try expectParseErr(a, &.{"--bogus"}, "unknown option '--bogus'");
}

test "models filter: memory budget and parameter flags validate boundaries and reject invalid numbers" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const ok = (try models_filter.parseArgs(a, &.{ "--max-gb", "24", "--min-params=7", "--max-params", "35.5" })).ok;
    try std.testing.expectEqual(@as(u64, 24 * gib), ok.max_bytes.?);
    try std.testing.expectEqual(@as(f64, 7.0), ok.min_params_b.?);
    try std.testing.expectEqual(@as(f64, 35.5), ok.max_params_b.?);

    const frac = (try models_filter.parseArgs(a, &.{"--max-gb=20.5"})).ok;
    try std.testing.expectEqual(@as(u64, 20 * gib + (gib / 2)), frac.max_bytes.?);

    for ([_][]const u8{ "0", "-1", "-24", "nan", "inf", "-inf", "abc", "", "1e30", " 24" }) |bad| {
        try expectParseErr(a, &.{ "--max-gb", bad }, "invalid --max-gb");
        try expectParseErr(a, &.{ "--min-params", bad }, "invalid --min-params");
        try expectParseErr(a, &.{ "--max-params", bad }, "invalid --max-params");
    }
    try expectParseErr(a, &.{"--max-gb"}, "missing value for --max-gb");
    try expectParseErr(a, &.{"--min-params"}, "missing value for --min-params");
    try expectParseErr(a, &.{"--max-params"}, "missing value for --max-params");
    try expectParseErr(a, &.{ "--min-params", "40", "--max-params", "20" }, "cannot exceed --max-params");
}

test "models filter: exact memory boundary and parameter bounds on synthetic catalog entries" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const margin = sys.memory_policy.margin;
    const entries = [_]Entry{
        .{ .title = "Exact24", .format = "4-bit", .repo = "Org/Exact24", .download = 24 * gib - margin, .metal = true, .params_b = 27, .recipe = "r1" },
        .{ .title = "OverByOne", .format = "4-bit", .repo = "Org/OverByOne", .download = 24 * gib - margin + 1, .metal = true, .params_b = 27, .recipe = "r2" },
        .{ .title = "Small2B", .format = "4-bit", .repo = "Org/Small2B", .download = 2 * gib, .metal = true, .cuda = true, .vulkan = true, .cpu = true, .params_b = 2, .recipe = "r3" },
        .{ .title = "NoParams", .format = "4-bit", .repo = "Org/NoParams", .download = 4 * gib, .metal = true, .params_b = 0, .recipe = "r4" },
        .{ .title = "PairModel", .format = "4-bit", .repo = "Org/Pair", .download = 10 * gib, .metal = true, .params_b = 35, .machines = 2, .recipe = "r5" },
    };
    const mc = mac("Apple M5 Max", 40, 128 * gib);

    const exact_opts = (try models_filter.parseArgs(a, &.{ "--max-gb", "24", "--min-params", "27", "--max-params", "27" })).ok;
    const exact_hits = try models_filter.filterEntries(a, &entries, exact_opts, &mc);
    try std.testing.expectEqual(@as(usize, 1), exact_hits.len);
    try std.testing.expectEqualStrings("Org/Exact24", exact_hits[0].repo);

    // Unspecified params_b (0) is excluded when parameter bounds are active.
    const param_opts = (try models_filter.parseArgs(a, &.{ "--min-params", "1", "--max-params", "30" })).ok;
    const param_hits = try models_filter.filterEntries(a, &entries, param_opts, &mc);
    for (param_hits) |e| try std.testing.expect(!std.mem.eql(u8, e.repo, "Org/NoParams"));
    try std.testing.expectEqual(@as(usize, 3), param_hits.len);

    // --fit excludes multi-machine entries even when total bytes fit under the budget.
    const fit_opts = (try models_filter.parseArgs(a, &.{"--fit"})).ok;
    const fit_hits = try models_filter.filterEntries(a, &entries, fit_opts, &mc);
    for (fit_hits) |e| try std.testing.expectEqual(@as(u8, 1), e.machines);
}

test "models filter: backend filtering across all five backends on real catalog" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const mc: Machine = .{};

    for (std.enums.values(catalog.TargetBackend)) |b| {
        const opts = (try models_filter.parseArgs(a, &.{ "--backend", @tagName(b) })).ok;
        const hits = try models_filter.filterEntries(a, &catalog.entries, opts, &mc);
        try std.testing.expect(hits.len > 0);
        for (hits) |e| try std.testing.expect(e.supportsBackend(b));
    }
    const metal_hits = try models_filter.filterEntries(a, &catalog.entries, (try models_filter.parseArgs(a, &.{ "--backend", "metal" })).ok, &mc);
    const cuda_hits = try models_filter.filterEntries(a, &catalog.entries, (try models_filter.parseArgs(a, &.{ "--backend", "cuda" })).ok, &mc);
    try std.testing.expect(metal_hits.len > 5 and cuda_hits.len > 5);
    for (metal_hits) |e| try std.testing.expect(!std.mem.eql(u8, e.repo, "Aleph-Alpha/Kolibri-1"));
    for (cuda_hits) |e| try std.testing.expect(!std.mem.eql(u8, e.repo, "RecursiveSI/flint-int4"));
}

test "models filter: combined Mac filter renders table with backend, params, memory, format, pull and run commands" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    const missing = try std.fmt.allocPrint(a, ".tf-mf-none-{d}", .{std.Io.Clock.awake.now(io).toNanoseconds()});

    const opts = (try models_filter.parseArgs(a, &.{ "--backend", "metal", "--max-gb", "32", "--min-params", "20", "--max-params", "35" })).ok;
    var out: std.Io.Writer.Allocating = .init(a);
    const code = try models_filter.run(a, io, &out.writer, null, missing, opts, mac("Apple M5 Max", 40, 128 * gib));
    try std.testing.expectEqual(@as(u8, 0), code);
    const text = out.written();
    try std.testing.expect(has(text, "Supported models matching backend=metal, max-gb=32.0, params=20B..35B"));
    try std.testing.expect(has(text, "MODEL"));
    try std.testing.expect(has(text, "FORMAT"));
    try std.testing.expect(has(text, "PARAMS"));
    try std.testing.expect(has(text, "MEMORY"));
    try std.testing.expect(has(text, "BACKENDS"));
    try std.testing.expect(has(text, "Qwen3.8-27B"));
    try std.testing.expect(has(text, "MLX 4-bit + DFlash2"));
    try std.testing.expect(has(text, "27B"));
    try std.testing.expect(has(text, "30B-A3B"));
    try std.testing.expect(has(text, "metal,cuda,hip"));
    try std.testing.expect(has(text, "pull: tensorfold pull TensorFold/Qwen3.8-27B-MLX-4bit && tensorfold pull z-lab/Qwen3.8-27B-DFlash2"));
    try std.testing.expect(has(text, "run:  tensorfold run TensorFold/Qwen3.8-27B-MLX-4bit"));
    try std.testing.expect(std.mem.indexOf(u8, text, "Qwen3.5-2B") == null); // below --min-params 20
    try std.testing.expect(std.mem.indexOf(u8, text, "oQ8") == null); // 33.3 GiB > 32 GiB
    try std.testing.expect(std.mem.indexOf(u8, text, "Qwen3.6-35B-A3B") == null); // CUDA/HIP only
}

test "models filter: --fit uses detected budget, caps with --max-gb, and explains missing hardware budget" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    const missing = try std.fmt.allocPrint(a, ".tf-mf-fit-{d}", .{std.Io.Clock.awake.now(io).toNanoseconds()});
    const m128 = mac("Apple M5 Max", 40, 128 * gib);

    // --fit alone on 128 GiB Mac: Metal, <= 107.5 GiB, single machine.
    const fit_only = (try models_filter.parseArgs(a, &.{"--fit"})).ok;
    const fit_hits = try models_filter.filterEntries(a, &catalog.entries, fit_only, &m128);
    try std.testing.expect(fit_hits.len > 0);
    for (fit_hits) |e| {
        try std.testing.expect(e.metal);
        try std.testing.expectEqual(@as(u8, 1), e.machines);
        try std.testing.expect(models.need(e) <= m128.gpu_limit);
    }

    // --fit combined with --max-gb 24 takes the tighter budget (24 GiB).
    const fit_cap = (try models_filter.parseArgs(a, &.{ "--fit", "--max-gb", "24" })).ok;
    const cap_hits = try models_filter.filterEntries(a, &catalog.entries, fit_cap, &m128);
    for (cap_hits) |e| try std.testing.expect(models.need(e) <= 24 * gib);

    // --fit combined with --backend cuda overrides backend while keeping detected memory budget.
    const fit_cuda = (try models_filter.parseArgs(a, &.{ "--fit", "--backend", "cuda" })).ok;
    const cuda_hits = try models_filter.filterEntries(a, &catalog.entries, fit_cuda, &m128);
    try std.testing.expect(cuda_hits.len > 0);
    for (cuda_hits) |e| {
        try std.testing.expect(e.cuda);
        try std.testing.expectEqual(@as(u8, 1), e.machines);
        try std.testing.expect(models.need(e) <= m128.gpu_limit);
    }

    // --fit with unknown hardware (0 budget) prints a helpful hint naming --max-gb.
    var out: std.Io.Writer.Allocating = .init(a);
    const code = try models_filter.run(a, io, &out.writer, null, missing, fit_only, .{});
    try std.testing.expectEqual(@as(u8, 0), code);
    try std.testing.expect(has(out.written(), "no hardware memory budget detected for --fit"));
    try std.testing.expect(has(out.written(), "--max-gb"));
}

test "models filter: empty result prints helpful guidance and valid empty JSON" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    const missing = try std.fmt.allocPrint(a, ".tf-mf-empty-{d}", .{std.Io.Clock.awake.now(io).toNanoseconds()});
    const m128 = mac("Apple M5 Max", 40, 128 * gib);

    const opts = (try models_filter.parseArgs(a, &.{ "--backend", "vulkan", "--min-params", "100" })).ok;
    var out: std.Io.Writer.Allocating = .init(a);
    try std.testing.expectEqual(@as(u8, 0), try models_filter.run(a, io, &out.writer, null, missing, opts, m128));
    try std.testing.expect(has(out.written(), "No supported catalog models match backend=vulkan, min-params=100B."));
    try std.testing.expect(has(out.written(), "tensorfold models --all"));

    var json_opts = opts;
    json_opts.json = true;
    var jout: std.Io.Writer.Allocating = .init(a);
    try std.testing.expectEqual(@as(u8, 0), try models_filter.run(a, io, &jout.writer, null, missing, json_opts, m128));
    var parsed = try std.json.parseFromSlice(std.json.Value, a, jout.written(), .{});
    defer parsed.deinit();
    try std.testing.expectEqual(@as(i64, 1), parsed.value.object.get("schema").?.integer);
    try std.testing.expectEqual(@as(i64, 0), parsed.value.object.get("match_count").?.integer);
    try std.testing.expectEqual(@as(usize, 0), parsed.value.object.get("catalog").?.array.items.len);
}

test "models filter: --json emits structured filters, backends, params, memory, pull and run commands" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    const missing = try std.fmt.allocPrint(a, ".tf-mf-json-{d}", .{std.Io.Clock.awake.now(io).toNanoseconds()});

    const opts = (try models_filter.parseArgs(a, &.{ "--backend", "cuda", "--max-gb", "30", "--min-params", "20", "--max-params", "35", "--json" })).ok;
    var out: std.Io.Writer.Allocating = .init(a);
    try std.testing.expectEqual(@as(u8, 0), try models_filter.run(a, io, &out.writer, null, missing, opts, mac("Apple M5 Max", 40, 128 * gib)));

    var parsed = try std.json.parseFromSlice(std.json.Value, a, out.written(), .{});
    defer parsed.deinit();
    const root = parsed.value.object;
    try std.testing.expectEqual(@as(i64, 1), root.get("schema").?.integer);
    const filters = root.get("filters").?.object;
    try std.testing.expectEqualStrings("cuda", filters.get("backend").?.string);
    try std.testing.expectEqual(@as(i64, @intCast(30 * gib)), filters.get("max_bytes").?.integer);
    try std.testing.expectEqual(false, filters.get("fit").?.bool);
    const items = root.get("catalog").?.array.items;
    try std.testing.expectEqual(@as(i64, @intCast(items.len)), root.get("match_count").?.integer);
    try std.testing.expect(items.len >= 4);
    for (items) |item| {
        const obj = item.object;
        const p = try jsonNum(obj.get("params_b").?);
        try std.testing.expect(p >= 20.0 and p <= 35.0);
        try std.testing.expect(obj.get("need_bytes").?.integer <= @as(i64, @intCast(30 * gib)));
        try std.testing.expect((try jsonNum(obj.get("need_gib").?)) > 0);
        try std.testing.expect(obj.get("format").?.string.len > 0);
        try std.testing.expect(std.mem.startsWith(u8, obj.get("run_command").?.string, "tensorfold run "));
        try std.testing.expect(obj.get("pull_command").?.string.len > 0);
        try std.testing.expectEqualStrings(obj.get("install").?.string, obj.get("pull_command").?.string);
        var has_cuda = false;
        for (obj.get("backends").?.array.items) |b| if (std.mem.eql(u8, b.string, "cuda")) {
            has_cuda = true;
        };
        try std.testing.expect(has_cuda);
    }
}

test "models filter: default output without filter flags is byte-for-byte backward compatible" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    const missing = try std.fmt.allocPrint(a, ".tf-mf-compat-{d}", .{std.Io.Clock.awake.now(io).toNanoseconds()});
    const m128 = mac("Apple M5 Max", 40, 128 * gib);

    const modes = [_]struct { all: bool, json: bool }{
        .{ .all = false, .json = false },
        .{ .all = true, .json = false },
        .{ .all = false, .json = true },
    };
    for (modes) |mode| {
        var orig: std.Io.Writer.Allocating = .init(a);
        var wrapped: std.Io.Writer.Allocating = .init(a);
        const c1 = try models.run(a, io, &orig.writer, null, missing, .{ .all = mode.all, .json = mode.json }, m128);
        const c2 = try models_filter.run(a, io, &wrapped.writer, null, missing, .{ .all = mode.all, .json = mode.json }, m128);
        try std.testing.expectEqual(c1, c2);
        try std.testing.expectEqualStrings(orig.written(), wrapped.written());
    }
}
