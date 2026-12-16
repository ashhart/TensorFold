const std = @import("std");
const cli = @import("cli.zig");
const gate = @import("auto_fit_cli.zig");
const core = @import("core");
const fit = @import("checkpoint_cli").fit;
const t = std.testing;
const MiB: u64 = 1 << 20;

const Source = struct {
    measures: u32 = 0,
    families: u32 = 0,
    oom: bool = false,
    room: u64 = 16 * MiB,
    placements: [1]core.low_memory_plan.Placement = undefined,
    domains: [1]core.fit_domains.Domain = undefined,
    fn family(ptr: *const anyopaque, _: std.mem.Allocator, m: core.fit_checkpoint.Metadata) !?core.fit_contract.Family {
        const s: *Source = @ptrCast(@alignCast(@constCast(ptr)));
        s.families += 1;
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
            .kv = .{ .stream_token_bytes = 128 },
            .scratch = .{ .fixed_bytes = MiB },
        }, .placements = &s.placements } };
    }
    fn measure(ptr: *const anyopaque, _: std.mem.Allocator, _: std.Io) !core.fit_contract.Measured {
        const s: *Source = @ptrCast(@alignCast(@constCast(ptr)));
        s.measures += 1;
        if (s.oom) return error.OutOfMemory;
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

test "auto fit: actual serve gate plans once and freezes the complete startup config" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try checkpoint(a, &tmp);
    var usage: cli.Usage = .{};
    var args = try cli.parse(a, &.{ dir, "--auto-fit" }, &usage);
    var source: Source = .{};
    try t.expectEqual(@as(?[]const u8, null), try gate.gateWithSource(a, t.io, dir, &args, source.source()));
    try t.expectEqual(@as(u32, 1), source.measures);
    try t.expectEqual(@as(u32, 1), source.families);
    try t.expectEqual(@as(?i64, 64), args.context);
    try t.expectEqualStrings("2", args.parallel);
    try t.expect(args.parallel_named);
    try t.expectEqual(@as(?f64, 1.0 / 1024.0), args.prompt_cache_gib);
    try t.expectEqualStrings("bf16", args.kv_cache);
    const planned = args;
    args.auto_fit = false;
    const stock = args;
    try t.expectEqual(@as(?[]const u8, null), try gate.gateWithSource(a, t.io, "absent-checkpoint", &args, source.source()));
    try t.expectEqualDeep(stock, args);
    try t.expectEqual(@as(u32, 1), source.measures);
    args = planned;
    source.oom = true;
    const why = (try gate.gateWithSource(a, t.io, dir, &args, source.source())).?;
    try t.expect(std.mem.indexOf(u8, why, "out of host memory") != null);
    try t.expectEqualDeep(planned, args);
    source.oom = false;
    source.room = 0;
    try t.expect((try gate.gateWithSource(a, t.io, dir, &args, source.source())) != null);
    try t.expectEqualDeep(planned, args);
}

test "auto fit: named unpriced settings refuse before checkpoint and hardware access" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var source: Source = .{};
    for ([_]cli.Args{
        .{ .auto_fit = true, .tp = 2 },                .{ .auto_fit = true, .device = 0 },
        .{ .auto_fit = true, .ssd_experts_gib = 1 },   .{ .auto_fit = true, .vision = true },
        .{ .auto_fit = true, .learn = true },          .{ .auto_fit = true, .rope_yarn = 2 },
        .{ .auto_fit = true, .policy = "throughput" },
    }) |original| {
        var args = original;
        try t.expect((try gate.gateWithSource(a, t.io, "absent-checkpoint", &args, source.source())) != null);
        try t.expectEqualDeep(original, args);
    }
    try t.expectEqual(@as(u32, 0), source.measures);
    try t.expectEqual(@as(u32, 0), source.families);
}
