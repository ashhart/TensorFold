const std = @import("std");
const core = @import("core");
const api = @import("engine_api");
const json = @import("json");
const cli = @import("cli.zig");
const ff = @import("fit_forget.zig");
const sampling = @import("family_sampling.zig");
const fields = @import("fields.zig");
const fit = @import("checkpoint_cli").fit;
const t = std.testing;
const MiB: u64 = 1 << 20;

/// A priced fixture family: 64 trained positions, two streams at most, 64 KiB of KV a token a stream.
const Source = struct {
    measures: u32 = 0,
    room: u64 = 16 * MiB,
    unmeasured: bool = false,
    unknown: bool = false,
    unpriced: bool = false,
    placements: [1]core.low_memory_plan.Placement = undefined,
    domains: [1]core.fit_domains.Domain = undefined,
    fn family(ptr: *const anyopaque, _: std.mem.Allocator, m: core.fit_checkpoint.Metadata) !?core.fit_contract.Family {
        const s: *Source = @ptrCast(@alignCast(@constCast(ptr)));
        if (s.unknown) return null;
        if (s.unpriced) return core.fit_contract.unpriced("fixture", 64, "no cost adapter");
        s.placements = .{.{ .name = "resident", .checkpoint = m.identity, .target = .{ .device = m.weight_bytes } }};
        return .{ .name = "fixture", .limits = .{
            .trained_context = 64,
            .default_context = 64,
            .min_context = 16,
            .context_step = 16,
            .max_streams = 2,
            .cache_target = MiB,
        }, .costs = .{ .model = .{
            .checkpoint = m.identity,
            .weight_bytes = m.weight_bytes,
            .max_context = 64,
            .max_streams = 2,
            .kv = .{ .stream_token_bytes = 64 << 10 },
            .scratch = .{ .fixed_bytes = MiB },
        }, .placements = &s.placements } };
    }
    fn measure(ptr: *const anyopaque, _: std.mem.Allocator, _: std.Io) !core.fit_contract.Measured {
        const s: *Source = @ptrCast(@alignCast(@constCast(ptr)));
        s.measures += 1;
        if (s.unmeasured) return .{ .backend = "fixture", .blocked = .{ .reason = .measurement_unavailable, .detail = "no probe" } };
        s.domains = .{.{ .kind = .discrete, .total = s.room, .available = s.room, .reserve = 0, .policy = .given, .measured = false }};
        return .{ .backend = "fixture", .architecture = "host", .domains = &s.domains };
    }
    fn source(s: *Source) fit.Source {
        return .{ .ctx = s, .family = family, .measure = measure };
    }
};

fn checkpoint(a: std.mem.Allocator, tmp: *std.testing.TmpDir) ![]const u8 {
    try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"fixture\",\"max_position_embeddings\":64}" });
    const text = "{\"w\":{\"dtype\":\"U8\",\"shape\":[1048576],\"data_offsets\":[0,1048576]}}";
    var f = try tmp.dir.createFile(t.io, "model.safetensors", .{});
    defer f.close(t.io);
    var len: [8]u8 = undefined;
    std.mem.writeInt(u64, &len, text.len, .little);
    try f.writePositionalAll(t.io, &len, 0);
    try f.writePositionalAll(t.io, text, 8);
    try f.setLength(t.io, 8 + text.len + MiB);
    return tmp.dir.realPathFileAlloc(t.io, ".", a);
}

test "fit forget: zero-flag serve takes the measured plan, capped at the trained window" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try checkpoint(a, &tmp);
    var usage: cli.Usage = .{};
    var args = try cli.parse(a, &.{dir}, &usage);
    var source: Source = .{ .room = 64 * MiB };
    const got = try ff.resolveWithSource(a, t.io, dir, &args, source.source());
    try t.expectEqual(@as(u32, 1), source.measures);
    const plan = got.planned;
    try t.expectEqual(@as(u32, 64), plan.context);
    try t.expectEqual(@as(?i64, 64), args.context);
    try t.expectEqualStrings("2", args.parallel);
    try t.expect(args.parallel_named);
    try t.expectEqual(@as(?f64, 1.0 / 1024.0), args.prompt_cache_gib);
    try t.expect(!args.auto_fit);
    try t.expect(plan.device_total <= plan.usable);
}

test "fit forget: explicit flags win untouched and nothing is measured" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try checkpoint(a, &tmp);
    var usage: cli.Usage = .{};
    var source: Source = .{};
    const small = [_][]const u8{ dir, "--context", "32" };
    const trained = [_][]const u8{ dir, "--context", "0" };
    const planner = [_][]const u8{ dir, "--auto-fit" };
    for ([_][]const []const u8{ &small, &trained, &planner }, [_][]const u8{ "--context", "--context", "--auto-fit" }) |argv, flag| {
        var args = try cli.parse(a, argv, &usage);
        const before = args;
        try t.expectEqualStrings(flag, (try ff.resolveWithSource(a, t.io, dir, &args, source.source())).named);
        try t.expectEqualDeep(before, args);
    }
    try t.expectEqual(@as(u32, 0), source.measures);
    var lanes = try cli.parse(a, &.{ dir, "--parallel", "1" }, &usage);
    const one = try ff.resolveWithSource(a, t.io, dir, &lanes, source.source());
    try t.expectEqual(@as(u32, 1), one.planned.streams);
    try t.expectEqualStrings("1", lanes.parallel);
}

test "fit forget: zero OOM, context shrinks to the measured room and a short room refuses before any load" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try checkpoint(a, &tmp);
    var usage: cli.Usage = .{};
    var refused: u32 = 0;
    var clamped: u32 = 0;
    var full: u32 = 0;
    var planned_once = false;
    var room: u64 = MiB / 4;
    while (room <= 16 * MiB) : (room += MiB / 4) {
        var args = try cli.parse(a, &.{dir}, &usage);
        const before = args;
        var source: Source = .{ .room = room };
        switch (try ff.resolveWithSource(a, t.io, dir, &args, source.source())) {
            .planned => |p| {
                planned_once = true;
                try t.expect(p.context >= 16 and p.context <= 64 and p.context % 16 == 0);
                try t.expect(p.device_total <= p.usable and p.usable == room);
                try t.expectEqual(@as(?i64, p.context), args.context);
                if (p.context < 64) clamped += 1 else full += 1;
            },
            .refused => |why| {
                try t.expect(!planned_once);
                try t.expect(std.mem.indexOf(u8, why, "No load attempted") != null);
                try t.expect(std.mem.indexOf(u8, why, "--context N") != null);
                try t.expectEqualDeep(before, args);
                refused += 1;
            },
            else => return error.TestUnexpectedResult,
        }
    }
    try t.expect(refused > 0 and clamped > 0 and full > 0);
}

test "fit forget: setups fit cannot price keep the engine's own sizing and arguments" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try checkpoint(a, &tmp);
    var source: Source = .{};
    for ([_]cli.Args{
        .{ .model = dir, .tp = 2 },        .{ .model = dir, .vision = true },
        .{ .model = dir, .drafter = "d" }, .{ .model = dir, .allow_switch = &.{"other"} },
        .{ .model = dir, .rope_yarn = 2 },
    }) |original| {
        var args = original;
        try t.expect((try ff.resolveWithSource(a, t.io, dir, &args, source.source())) == .engine);
        try t.expectEqualDeep(original, args);
    }
    try t.expectEqual(@as(u32, 0), source.measures);
    var ring: cli.Args = .{ .model = dir };
    try t.expect(std.mem.indexOf(u8, (try ff.resolve(a, t.io, dir, &ring, true)).engine, "TF_STAGE_RANK") != null);
    for ([_]Source{ .{ .unmeasured = true }, .{ .unknown = true }, .{ .unpriced = true } }, [_]u32{ 1, 0, 0 }) |s, measures| {
        var probe = s;
        var args: cli.Args = .{ .model = dir };
        try t.expect((try ff.resolveWithSource(a, t.io, dir, &args, probe.source())) == .engine);
        try t.expectEqualDeep(cli.Args{ .model = dir }, args);
        try t.expectEqual(measures, probe.measures);
    }
    var empty = t.tmpDir(.{});
    defer empty.cleanup();
    var missing: cli.Args = .{ .model = "x" };
    try t.expect((try ff.resolveWithSource(a, t.io, try empty.dir.realPathFileAlloc(t.io, ".", a), &missing, source.source())) == .engine);
    var named_backend: cli.Args = .{ .model = dir, .backend = "cuda" };
    try t.expectEqualStrings("the selected backend is not the measured one", (try ff.resolveWithSource(a, t.io, dir, &named_backend, source.source())).engine);
    try t.expectEqual(@as(?i64, null), named_backend.context);
}

test "fit forget: one startup summary line names model, budget, context, defaults and lossless accelerators" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var out: std.Io.Writer.Allocating = .init(a);
    const set = (try json.parse(a, "{\"temperature\":0.6,\"top_p\":0.95,\"top_k\":20,\"repetition_penalty\":1.05}")).ok;
    try ff.writeSummary(&out.writer, .{
        .served = "org/model",
        .model_type = "qwen4",
        .backend = "cuda",
        .sizing = .{ .planned = .{ .context = 32768, .streams = 4, .device_total = 20 << 30, .usable = 22 << 30, .cache = 1 << 30 } },
        .context = 32768,
        .info = .{ .lanes = 4, .context_window = 32768, .prompt_cache = true, .draft_sources = .{ .mtp = true, .copies = true } },
        .sampling = set,
        .eos = 2,
    });
    try t.expectEqualStrings("ready: model org/model (qwen4, cuda) | budget 20.00 of 22.00 GiB usable device memory planned" ++
        " | context 32768 (fit plan), 4 lanes | sampling temperature=0.6 top_p=0.95 top_k=20 repetition_penalty=1.05" ++
        ", eos 2 ids | lossless: mtp drafts, copy drafts, prompt cache", out.written());
    out.clearRetainingCapacity();
    try ff.writeSummary(&out.writer, .{ .served = "m", .model_type = "llama", .backend = "metal", .sizing = .{ .engine = "unpriced" }, .info = .{ .lanes = 1, .plain_only = true, .draft_sources = .{ .mtp = true } }, .eos = 1 });
    try t.expectEqualStrings("ready: model m (llama, metal) | budget engine-sized | context engine-owned (engine default: unpriced), 1 lane" ++
        " | sampling greedy, eos 1 id | lossless: none", out.written());
}

test "fit forget: repetition_penalty from generation_config.json is served only where it is applied" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const sampled = "{\"temperature\":0.6,\"repetition_penalty\":1.1}";
    try t.expectEqual(@as(?f64, 1.1), try sampling.servedRepetition(a, sampled, true));
    try t.expectEqual(@as(?f64, null), try sampling.servedRepetition(a, sampled, false));
    try t.expectEqual(@as(?f64, null), try sampling.servedRepetition(a, "{\"do_sample\":false,\"repetition_penalty\":1.1}", true));
    try t.expectEqual(@as(?f64, null), try sampling.servedRepetition(a, "{\"repetition_penalty\":1.0}", true));
    try t.expectEqual(@as(?f64, null), try sampling.servedRepetition(a, null, true));
    const base = try sampling.resolve(a, "llama", sampled, .{});
    const set = (try sampling.withRepetition(a, base, 1.1, true)).?;
    try t.expectEqual(@as(f64, 0.6), set.get("temperature").?.float);
    try t.expectEqual(@as(f64, 1.1), set.get("repetition_penalty").?.float);
    try t.expectEqual(@as(f64, 1.1), (try sampling.withRepetition(a, null, 1.1, true)).?.get("repetition_penalty").?.float);
    try t.expect((try sampling.withRepetition(a, null, 1.1, false)) == null);
    try t.expect((try sampling.withRepetition(a, null, null, true)) == null);
    const served = try sampling.startupServed(a, "llama", sampled, .{}, true, null, 1.1);
    try t.expect(served.note == null);
    const unserved = try sampling.startupServed(a, "llama", sampled, .{}, true, null, null);
    try t.expect(std.mem.indexOf(u8, unserved.note.?, "request-only") != null);
    const mode = "{\"temperature\":0.6,\"repetition_penalty\":1.1,\"mode_sampling\":{\"thinking\":{\"repetition_penalty\":1.2}}}";
    try t.expect(std.mem.indexOf(u8, (try sampling.startupServed(a, "llama", mode, .{}, true, null, 1.1)).note.?, "1.2") != null);
}

test "fit forget: a caller's fields win and temperature 0 stays exact greedy over a repetition default" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cases = [_]struct { []const u8, []const u8, bool, f64 }{
        .{ "{}", "{\"temperature\":0.7,\"repetition_penalty\":1.1}", true, 1.1 },
        .{ "{}", "{\"temperature\":0.7,\"repetition_penalty\":1.1}", false, 1 },
        .{ "{\"temperature\":0}", "{\"temperature\":0,\"repetition_penalty\":1.1}", true, 1 },
        .{ "{\"repetition_penalty\":1}", "{\"temperature\":0.7,\"repetition_penalty\":1}", true, 1 },
        .{ "{\"temperature\":0,\"repetition_penalty\":1.3}", "{\"temperature\":0,\"repetition_penalty\":1.3}", true, 1.3 },
        .{ "{}", "{\"repetition_penalty\":1.1}", true, 1 },
    };
    for (cases) |c| {
        const supplied = (try json.parse(a, c[0])).ok;
        const options = (try json.parse(a, c[1])).ok;
        try t.expectEqual(c[3], fields.repetitionAsked(supplied, options, c[2]));
    }
}

test "fit forget: --no-drafts names no draft source on the ready line and keeps the prompt cache" {
    var out: std.Io.Writer.Allocating = .init(t.allocator);
    defer out.deinit();
    const tail = " | context engine-owned (engine default: unpriced), 2 lanes | sampling greedy, eos 1 id | lossless: ";
    const drafted: api.Info = .{ .lanes = 2, .prompt_cache = true, .draft_sources = .{ .mtp = true, .copies = true } };
    const cases = [_]struct { no_drafts: bool, info: api.Info, lossless: []const u8 }{
        .{ .no_drafts = true, .info = drafted, .lossless = "prompt cache" },
        .{ .no_drafts = false, .info = drafted, .lossless = "mtp drafts, copy drafts, prompt cache" },
        .{ .no_drafts = true, .info = .{ .lanes = 2, .draft_sources = .{ .mtp = true, .copies = true } }, .lossless = "none" },
    };
    for (cases) |c| {
        out.clearRetainingCapacity();
        try ff.writeSummary(&out.writer, .{ .served = "m", .model_type = "qwen4", .backend = "cuda", .sizing = .{ .engine = "unpriced" }, .info = c.info, .eos = 1, .no_drafts = c.no_drafts });
        try t.expectEqualStrings(c.lossless, out.written()[std.mem.indexOf(u8, out.written(), tail).? + tail.len ..]);
    }
}
