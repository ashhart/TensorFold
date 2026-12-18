//! Llama's Metal fit against its live load: core's load budget, kv_pool's stream plan and the loader's shard bytes.
const std = @import("std");
const core = @import("tensorfold");
const fit = @import("fit_llama.zig");
const fl = core.llama;
const kv_pool = core.kv_pool;
const contract = core.fit_contract;
const fit_receipt = core.fit_receipt;
const fit_domains = core.fit_domains;
const t = std.testing;

const GiB: u64 = 1 << 30;
const id: [32]u8 = @splat(3);
const identity: fit_receipt.Identity = .{ .checkpoint = id, .format = "safetensors", .family = "", .backend = "metal", .architecture = "apple" };
const configs = [_][]const u8{ @embedFile("../families/llama/fixtures/config.json"), @embedFile("../families/llama/fixtures/llama-3.1-8b.json"), @embedFile("../families/llama/fixtures/mistral-7b-v0.3.json") };

/// A working set far past every limit here, so the family's own load limit is the room.
fn wide() [1]fit_domains.Domain {
    return .{fit_domains.metal(1 << 50, 0)};
}

fn exact(context: u32, streams: u32) core.fit_request.FitRequest {
    return .{ .context = .{ .fixed = context }, .lanes = .{ .provenance = .fixed, .value = streams }, .cache = .{ .provenance = .fixed, .bytes = 0 } };
}

test "llama fit: a tuple fits at the live budget's exact bytes and one byte less refuses it, as kv_pool does" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const domains = wide();
    for (configs) |text| {
        const c = try fl.config.parse(a, text);
        const q: fit.Quote = .init(c);
        try t.expectEqual(@as(u64, fl.state.scratchBytes(&c, 32) + fl.state.scratchBytes(&c, fl.state.promptRows(&c))), q.scratch);
        for ([_]u32{ 1, 4095, 4096, 8192, 32768 }) |context| for ([_]u32{ 1, 2, 7 }) |streams| {
            const need = try q.streamBytes(context, streams);
            const stream = fl.state.cacheBytes(&c, context + 1);
            const budget = kv_pool.Budget{ .room = need, .engine = stream, .lanes = streams, .fixed = true };
            try t.expectEqual(streams, (try kv_pool.plan(fit.layout(stream), budget)).lanes);
            var short = budget;
            short.room -= 1;
            if (kv_pool.plan(fit.layout(stream), short)) |_| return error.TestUnexpectedResult else |_| {}
            try t.expect(fl.budget.longest(&c, need, 1 << 20) >= context);
            const resident = 3 * GiB + context;
            const limit = resident + q.scratch + need;
            var family = try fit.price(a, c, resident, limit, id);
            const r = contract.decide(.{ .identity = identity, .request = exact(context, streams), .family = family, .domains = &domains });
            try t.expectEqual(fit_receipt.Reason.fits, r.reason);
            try t.expectEqual(limit, r.peaks.?.device_total);
            try t.expectEqual(limit, r.usable);
            family.load_limit = limit - 1;
            const over = contract.decide(.{ .identity = identity, .request = exact(context, streams), .family = family, .domains = &domains });
            try t.expectEqual(fit_receipt.Reason.fixed_constraint, over.reason);
            try t.expectEqual(@as(u64, 1), over.shortfall);
        };
    }
}

test "llama fit: a tight load limit clamps an omitted context to the live budget's longest window on the lattice" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const domains = wide();
    for (configs) |text| {
        const c = try fl.config.parse(a, text);
        const q: fit.Quote = .init(c);
        const most: usize = @min(c.context, fl.state.max_capacity);
        const resident = 15 * GiB;
        for ([_]u64{ 24, 32, 48, 96, 192 }) |ram_gib| {
            const ram = ram_gib * GiB;
            const limit = try fl.budget.caches(ram, ram, null, 0);
            const live = try fl.budget.caches(ram, ram, null, resident + q.scratch);
            try t.expectEqual(limit -| (resident + q.scratch), live);
            const longest = fl.budget.longest(&c, live, most);
            const family = try fit.price(a, c, resident, limit, id);
            const request: core.fit_request.FitRequest = .{ .lanes = .{ .provenance = .fixed, .value = 1 }, .cache = .{ .provenance = .fixed, .bytes = 0 } };
            const r = contract.decide(.{ .identity = identity, .request = request, .family = family, .domains = &domains });
            if (longest < 256) {
                try t.expect(r.reason != .fits);
                continue;
            }
            try t.expectEqual(fit_receipt.Reason.fits, r.reason);
            try t.expectEqual(@as(u32, @intCast(if (longest >= most) most else longest / 256 * 256)), r.context);
            try t.expectEqual(resident + q.scratch + fl.state.cacheBytes(&c, r.context + 1), r.peaks.?.device_total);
            try t.expect(r.peaks.?.device_total <= limit);
        }
    }
}

test "llama fit: weights past the load limit refuse as weights by the exact shortfall, before any window" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const domains = wide();
    const c = try fl.config.parse(a, configs[1]);
    const resident = 16 * GiB;
    const r = contract.decide(.{ .identity = identity, .request = .{}, .family = try fit.price(a, c, resident, resident - 5, id), .domains = &domains });
    try t.expectEqual(fit_receipt.Reason.weights, r.reason);
    try t.expectEqual(@as(u64, 5), r.shortfall);
}

test "llama fit: the resident charge is each shard's whole data section, padding included, as the loader maps it" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data =
        \\{"weight_map":{"a":"model-00001-of-00002.safetensors","b":"model-00002-of-00002.safetensors"}}
    });
    const shards = [_]struct { name: []const u8, header: []const u8, data: usize }{
        .{ .name = "model-00001-of-00002.safetensors", .header = "{\"a\":{\"dtype\":\"BF16\",\"shape\":[2],\"data_offsets\":[0,4]}}  ", .data = 10 },
        .{ .name = "model-00002-of-00002.safetensors", .header = "{\"b\":{\"dtype\":\"BF16\",\"shape\":[3],\"data_offsets\":[0,6]}}", .data = 6 },
    };
    for (shards) |s| {
        var bytes: std.ArrayList(u8) = .empty;
        var head: [8]u8 = undefined;
        std.mem.writeInt(u64, &head, s.header.len, .little);
        try bytes.appendSlice(a, &head);
        try bytes.appendSlice(a, s.header);
        try bytes.appendNTimes(a, 0, s.data);
        try tmp.dir.writeFile(io, .{ .sub_path = s.name, .data = bytes.items });
    }
    try t.expectEqual(@as(u64, 16), try fit.resident(a, io, dir));
}
