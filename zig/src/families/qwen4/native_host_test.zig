//! The public host and capability surface run through owned recording storage, with no device or CPU serving fallback.
const std = @import("std");
pub const t = std.testing;
pub const a = t.allocator;
pub const Api = @import("core").api;
pub const L = @import("core").lanes;
const support = @import("engine_test.zig");
pub const fixture = @import("lanes_adapter_test.zig");
pub const admission = @import("native_admission.zig");
pub const P = struct {
    const Self = @This();
    pub const Engine = @import("engine.zig").Engine(support.G);
    pub const Drawer = fixture.D;
    a: std.mem.Allocator,
    storage: support.B = .{},
    paged: bool = false,
    context: i64 = 0,
    var opens: usize = 0;
    pub var freed: usize = 0;
    pub var live: ?*Self = null;
    var pinned_room: u64 = std.math.maxInt(u64);
    pub fn pinnedRoom(_: *Self, _: std.mem.Allocator, _: std.Io) !u64 {
        return pinned_room;
    }
    pub fn open(mem: std.mem.Allocator, _: std.Io, o: Api.Open) !*Self {
        opens += 1;
        const p = try mem.create(Self);
        p.* = .{ .a = mem, .paged = o.device != null and o.device.? == 1, .context = o.context orelse 0 };
        live = p;
        return p;
    }
    pub fn room(_: *Self, _: std.mem.Allocator, _: std.Io) !u64 {
        return 256 << 20;
    }
    pub fn pagedKvRaw(p: *Self) ?[]const u8 {
        return if (!p.paged) null else if (p.context < 256) "32" else "256";
    }
    pub fn loader(_: *Self) support.Loader {
        return .{};
    }
    pub fn drawer(_: *Self, _: std.mem.Allocator, _: usize, rows: usize, _: usize) !Drawer {
        return .{ .rows = rows };
    }
    pub fn healthy(_: *const Self) bool {
        return true;
    }
    pub fn close(p: *Self) !void {
        try p.storage.drain();
        try t.expectEqual(@as(usize, 0), p.storage.held);
        p.storage.deinit();
        const mem = p.a;
        mem.destroy(p);
        freed += 1;
        live = null;
    }
};
test "Qwen4 DFlash2 startup: malformed prices and shared heads refuse before host allocation or queue creation" {
    const H = @import("native_host.zig").Host(P, Api, L);
    const o: Api.Open = .{ .dir = "missing-target", .model_type = "qwen4", .drafter = "missing-draft" };
    const valid = "35,39,44,48,54,59,61,65,10.5";
    var mem = t.FailingAllocator.init(a, .{ .fail_index = 0 });
    const opens = P.opens;
    const Case = struct { raw: []const u8, shared: bool = false };
    for ([_]Case{
        .{ .raw = "" },                   .{ .raw = " 0" },                  .{ .raw = "1,2,3,4,5,6,7,8" },
        .{ .raw = valid ++ "," },         .{ .raw = "nan,2,3,4,5,6,7,8,9" }, .{ .raw = "1,2,3,4,5,6,7,8,0" },
        .{ .raw = "1,2,3,4,5,6,7,8,-1" }, .{ .raw = valid, .shared = true },
    }) |case| {
        var p: @import("config.zig").Problem = .{};
        try t.expectError(error.UnsupportedQwen4, H.openWithDflash(mem.allocator(), t.io, o, &p, case.shared, case.raw));
        try t.expect(std.mem.startsWith(u8, p.name(), "TF_QWEN4_DFLASH_PRICES_MS"));
        try t.expect(!mem.has_induced_failure);
        try t.expectEqual(0, mem.allocations);
        try t.expectEqual(opens, P.opens);
    }
    var p: @import("config.zig").Problem = .{};
    try t.expectError(error.OutOfMemory, H.openWithDflash(mem.allocator(), t.io, o, &p, false, valid));
    try t.expect(mem.has_induced_failure);
}

test "Qwen4 native host: advertised capabilities, real shared host startup and failed-completion parent recovery" {
    var f = try fixture.Fixture.open();
    defer f.close();
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const path = try std.fmt.allocPrint(arena.allocator(), ".zig-cache/tmp/{s}", .{f.tmp.sub_path});
    const H = @import("native_host.zig").Host(P, Api, L);
    var problem: @import("config.zig").Problem = .{};
    P.freed = 0;
    const opened = try H.open(a, std.testing.io, .{ .dir = path, .model_type = "qwen4", .context = 32, .lanes = 2, .lanes_fixed = true, .prompt_cache_gib = 0, .decode_gap_ms = 250 }, &problem);
    const info = opened.engine.info();
    try t.expectEqualStrings("qwen4", info.name);
    try t.expectEqual(@as(u32, 250), info.decode_gap_ms);
    const estimate = info.stream_capacity orelse return error.NoCapacityEstimate;
    try t.expectEqual(@as(u32, 128), estimate.ceiling);
    for (estimate.streams) |n| try t.expect(n <= estimate.ceiling);
    try t.expectEqual(@as(u32, 2), info.lanes);
    try t.expect(!info.plain_only and !info.greedy_only and info.structures and info.loop_guard and info.answer_limit);
    try t.expectEqual(@as(u32, 16), info.prefill_step);
    try t.expect(!info.prompt_cache and !info.warm_turns);
    try t.expect(info.vision == null and !info.logprobs and !info.prompt_logprobs);
    P.live.?.storage.fail_drain = true;
    opened.close(opened.ctx);
    try t.expectEqual(@as(usize, 0), P.freed);
    try t.expect(!H.recover());
    try t.expectEqual(@as(usize, 0), P.freed);
    P.live.?.storage.fail_drain = false;
    try t.expect(H.recover());
    try t.expectEqual(@as(usize, 1), P.freed);
    try t.expect(P.live == null);
}

test "Qwen4 native host: advertised cache closes and reopens after a retired Metal fault" {
    try @import("native_host_retire_test.zig").run(P);
}

pub const PV = struct {
    const Self = @This();
    pub const Engine = P.Engine;
    pub const Drawer = P.Drawer;
    pub const Vision = struct {
        pub fn hook(_: *Vision) fixture.A.VisionHook {
            unreachable;
        }
        pub fn offer(_: *Vision) Api.Vision {
            unreachable;
        }
        pub fn deinitDrained(_: *Vision) void {}
    };
    a: std.mem.Allocator,
    storage: support.B = .{},
    paged: bool = false,
    pub var live: ?*Self = null;
    pub fn open(mem: std.mem.Allocator, _: std.Io, o: Api.Open) !*Self {
        const p = try mem.create(Self);
        p.* = .{ .a = mem, .paged = o.device == 1 };
        live = p;
        return p;
    }
    pub fn pagedKvRaw(p: *Self) ?[]const u8 {
        return if (p.paged) "256" else null;
    }
    pub fn room(_: *Self, _: std.mem.Allocator, _: std.Io) !u64 {
        return 256 << 20;
    }
    pub fn loader(_: *Self) support.Loader {
        return .{};
    }
    pub fn drawer(_: *Self, _: std.mem.Allocator, _: usize, rows: usize, _: usize) !Drawer {
        return .{ .rows = rows };
    }
    pub fn visionBytes(_: *Self, _: std.mem.Allocator, _: std.Io, _: []const u8, _: usize, _: usize, _: Api.VisionOpen, _: *@import("config.zig").Problem) !u64 {
        return 0;
    }
    pub fn decisionBytes(_: std.mem.Allocator, _: std.Io, o: Api.Open, _: usize, _: bool) !u64 {
        return if (o.vision == null) 1 else 0;
    }
    pub fn attachDecision(_: *Self, _: std.mem.Allocator, _: std.Io, _: anytype, _: *Engine, _: anytype, _: bool) !void {
        return error.IncompatibleClefPrecision;
    }
    pub fn openVision(_: *Self, _: std.mem.Allocator, _: std.Io, _: []const u8, _: usize, _: usize, _: Api.VisionOpen, _: *@import("config.zig").Problem) !*Vision {
        return error.PlantedVision;
    }
    pub fn healthy(_: *const Self) bool {
        return true;
    }
    pub fn close(p: *Self) !void {
        try p.storage.drain();
        try t.expectEqual(@as(usize, 0), p.storage.held);
        const mem = p.a;
        mem.destroy(p);
        live = null;
    }
};

test "Qwen4 native host: failed decision attachment releases the adapter before retry" {
    var f = try fixture.Fixture.open();
    defer f.close();
    const path = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{f.tmp.sub_path});
    defer a.free(path);
    const H = @import("native_host.zig").Host(PV, Api, L);
    const o: Api.Open = .{ .dir = path, .model_type = "qwen4", .context = 32, .lanes = 1, .lanes_fixed = true, .prompt_cache_gib = 0 };
    for (0..2) |_| {
        var problem: @import("config.zig").Problem = .{};
        try t.expectError(error.IncompatibleClefPrecision, H.open(a, std.testing.io, o, &problem));
        try t.expect(PV.live == null);
    }
}

test "Qwen4 native host: a failed vision open leaves initialized cleanup state" {
    var f = try fixture.Fixture.open();
    defer f.close();
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const path = try std.fmt.allocPrint(arena.allocator(), ".zig-cache/tmp/{s}", .{f.tmp.sub_path});
    const H = @import("native_host.zig").Host(PV, Api, L);
    var problem: @import("config.zig").Problem = .{};
    const o: Api.Open = .{ .dir = path, .model_type = "qwen4", .context = 32, .lanes = 2, .lanes_fixed = true, .prompt_cache_gib = 0, .vision = .{ .image_tokens = 32, .max_images = 1 } };
    try t.expectError(error.PlantedVision, H.open(a, std.testing.io, o, &problem));
    try t.expect(PV.live == null);
}

test "Qwen4 native host: explicit embedding placement uses the platform pinned-memory admission bound" {
    var f = try fixture.Fixture.open();
    defer f.close();
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const path = try std.fmt.allocPrint(arena.allocator(), ".zig-cache/tmp/{s}", .{f.tmp.sub_path});
    const H = @import("native_host.zig").Host(P, Api, L);
    var p: @import("config.zig").Problem = .{};
    const o: Api.Open = .{ .dir = path, .model_type = "qwen4", .context = 32, .lanes = 2, .lanes_fixed = true, .prompt_cache_gib = 0, .embedding_residency = .host };
    P.pinned_room = 0;
    defer P.pinned_room = std.math.maxInt(u64);
    try t.expectError(error.Qwen4PathDoesNotFit, H.open(a, std.testing.io, o, &p));
    try t.expect(P.live == null);
    try t.expectEqual(@as(usize, 3), std.mem.count(u8, p.fit_hint[0..p.fit_hint_len], "GiB"));
    P.pinned_room = 1 << 20;
    const opened = try H.open(a, std.testing.io, o, &p);
    try t.expectEqual(@as(usize, 1), P.live.?.storage.maps);
    opened.close(opened.ctx);
    try t.expect(P.live == null);
}

pub const Box = struct {
    done: std.atomic.Value(bool) = .init(false),
    tokens: [16]u32 = undefined,
    count: usize = 0,
    cached: u32 = 0,
    failed: bool = false,
    drafted: u64 = 0,
    pub fn event(p: *anyopaque, _: Api.Id, e: *const Api.Event) void {
        const b: *Box = @ptrCast(@alignCast(p));
        switch (e.*) {
            .tokens => |ids| {
                if (b.count + ids.len > b.tokens.len) {
                    b.failed = true;
                    return;
                }
                @memcpy(b.tokens[b.count..][0..ids.len], ids);
                b.count += ids.len;
            },
            .prefilled => |n| b.cached = n,
            .finished => |f| {
                b.failed = b.failed or f.reason == .failed;
                b.drafted = f.stats.drafted;
                if (f.reason == .failed) std.debug.print("Qwen4 host reply failed: {s}\n", .{f.message});
                b.done.store(true, .release);
            },
            else => {},
        }
    }
    pub fn wait(b: *Box) !void {
        try @import("native_host_test_support.zig").waitFor(b, false);
    }
    pub fn waitFailed(b: *Box) !void {
        try @import("native_host_test_support.zig").waitFor(b, true);
    }
};
test "Qwen4 native host: public requests share the core and kept prompt state through the serving factory" {
    var f = try fixture.Fixture.open();
    defer f.close();
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const path = try std.fmt.allocPrint(arena.allocator(), ".zig-cache/tmp/{s}", .{f.tmp.sub_path});
    const H = @import("native_host.zig").Host(P, Api, L);
    var refused_problem: @import("config.zig").Problem = .{};
    try t.expectError(error.UnsupportedQwen4, H.open(a, std.testing.io, .{ .dir = path, .model_type = "qwen4", .device = 1, .context = 48, .lanes = 2, .lanes_fixed = true, .drafts = true, .prompt_cache_gib = 0 }, &refused_problem));
    try t.expectEqualStrings("TF_QWEN4_KV_PAGES currently requires drafts off; MTP and drafter page admission remain outside this slice", refused_problem.name());
    try t.expect(P.live == null);
    var problem: @import("config.zig").Problem = .{};
    const opened = try H.open(a, std.testing.io, .{ .dir = path, .model_type = "qwen4", .context = 48, .lanes = 2, .lanes_fixed = true, .prompt_cache_gib = 0.01 }, &problem);
    defer opened.close(opened.ctx);
    try t.expect(opened.engine.info().draft_sources.copies);
    try t.expect(!opened.engine.info().draft_sources.mtp);
    try t.expect(opened.engine.info().draft_sources.drafter == null);
    var tokens: [24]u32 = undefined;
    for (&tokens, 0..) |*v, i| v.* = @intCast(i % 29);
    const request: Api.Request = .{ .prompt = &tokens, .max_tokens = 6, .history_len = 16, .drafts = true };
    var first: Box = .{};
    var second: Box = .{};
    try opened.engine.submit(1, &request, .{ .ctx = &first, .event = Box.event });
    try opened.engine.submit(2, &request, .{ .ctx = &second, .event = Box.event });
    try first.wait();
    try second.wait();
    try t.expectEqual(@as(usize, 6), first.count);
    try t.expectEqualSlices(u32, first.tokens[0..first.count], second.tokens[0..second.count]);
    var resumed: Box = .{};
    try opened.engine.submit(3, &request, .{ .ctx = &resumed, .event = Box.event });
    try resumed.wait();
    try t.expectEqual(@as(u32, 16), resumed.cached);
    try t.expectEqualSlices(u32, first.tokens[0..first.count], resumed.tokens[0..resumed.count]);
    var plain: Box = .{};
    var plain_request = request;
    plain_request.drafts = false;
    plain_request.untaught = true;
    try opened.engine.submit(4, &plain_request, .{ .ctx = &plain, .event = Box.event });
    try plain.wait();
    try t.expectEqual(@as(u32, 0), plain.cached);
    try t.expectEqualSlices(u32, first.tokens[0..first.count], plain.tokens[0..plain.count]);
}
const MtpCase = struct { mtp: bool, depth: ?u32, drafting: bool };
pub fn unpricedMtpStartup() !void {
    try mtpCase(.{ .mtp = true, .depth = 2, .drafting = true });
    try t.expect(P.live == null);
    var forced = try L.Config.init(a, .{
        .exact_width = 8,
        .hidden_rows = true,
        .streams_exact = true,
        .max_streams = 16,
        .mtp = true,
        .speculate = true,
        .drafts = 2,
        .shared_heads = true,
    }, 8, 7);
    defer forced.deinit(a);
    try t.expectError(error.UnpricedSharedDrafts, forced.checkSharedPrices());
}
fn mtpCase(case: MtpCase) !void {
    const H = @import("native_host.zig").Host(P, Api, L);
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const text = try @import("mtp_fixture.zig").native(arena.allocator(), "\"mtp_num_hidden_layers\": 1");
    var p: @import("config.zig").Problem = .{};
    var c = try @import("config.zig").parse(a, text, &p);
    defer c.deinit();
    try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = text });
    try @import("reader_fixture.zig").writeRouted(tmp.dir, t.io, arena.allocator(), &c, case.mtp);
    const path = try std.fmt.allocPrint(arena.allocator(), ".zig-cache/tmp/{s}", .{tmp.sub_path});
    const options: Api.Open = .{ .dir = path, .model_type = "qwen4_moe", .context = 48, .lanes = if (case.depth != null and case.depth.? > 0) 4 else 1, .lanes_fixed = true, .prompt_cache_gib = 0, .mtp_drafts = case.depth };
    const opened = try H.open(a, t.io, options, &p);
    defer opened.close(opened.ctx);
    const info = opened.engine.info();
    try t.expectEqual(case.drafting, info.draft_sources.mtp);
    try t.expect(info.draft_sources.copies);
    if (case.drafting) {
        const h: *H = @ptrCast(@alignCast(opened.ctx));
        try t.expect(h.mtp.?.lone_only);
        try t.expect(!h.core.cfg.shared_heads);
        try t.expectEqual(case.depth orelse @import("native_host.zig").default_mtp_depth, h.mtp.?.depth);
    }
}
test "Qwen4 native host: a pack's MTP head drafts by default; --mtp-drafts 0 or a pack without one keeps copied drafts" {
    for ([_]MtpCase{
        .{ .mtp = true, .depth = null, .drafting = true },
        .{ .mtp = true, .depth = 2, .drafting = true },
        .{ .mtp = true, .depth = 0, .drafting = false },
        .{ .mtp = false, .depth = null, .drafting = false },
    }) |case| try mtpCase(case);
    var refused: Api.Open = .{ .dir = "unused", .model_type = "qwen4_moe", .mtp_drafts = 16 };
    try t.expectEqualStrings("Qwen4: --mtp-drafts must be 0 (off) through 15", @import("native_host.zig").refusal(refused).?);
    refused.mtp_drafts = 15;
    try t.expect(@import("native_host.zig").refusal(refused) == null);
}

test "Qwen4 native host: unpriced MTP stays lone-only at every depth and enables shared rounds only when priced" {
    const nh = @import("native_host.zig");
    try t.expect(nh.mtpLoneOnly(null, .cuda));
    try t.expect(nh.mtpLoneOnly(null, .metal));
    try t.expect(nh.mtpLoneOnly(2, .cuda));
    try t.expect(nh.mtpLoneOnly(2, .metal));
    try t.expect(nh.mtpLoneOnly(15, .metal));
    try t.expect(nh.mtpLoneOnly(0, .metal));
    const Fake = struct { lone_only: bool = false };
    const prices = [_]L.config.Cost{.{ .width = 1, .ms = 1 }};
    for ([_]?u32{ null, 2, 15 }) |depth| for ([_]bool{ false, true }) |priced| {
        var d: Fake = .{};
        nh.configureMtp(&d, L.Model{ .shared_costs = if (priced) &prices else &.{} }, depth, .cuda);
        try t.expectEqual(depth == null or !priced, d.lone_only);
    };
    var d: Fake = .{};
    nh.configureMtp(&d, L.Model{ .window_costs = &prices, .window_costs_lone = true }, 4, .metal);
    try t.expect(d.lone_only);
    nh.configureMtp(&d, L.Model{ .window_costs = &prices }, 4, .metal);
    try t.expect(!d.lone_only);
}

fn cachedMtpReply(cut: u32, request_drafts: bool, head_present: bool) !void {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const text = try @import("mtp_fixture.zig").native(arena.allocator(), "\"mtp_num_hidden_layers\": 1");
    var p: @import("config.zig").Problem = .{};
    var c = try @import("config.zig").parse(a, text, &p);
    defer c.deinit();
    try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = text });
    try @import("reader_fixture.zig").writeRouted(tmp.dir, t.io, arena.allocator(), &c, head_present);
    const path = try std.fmt.allocPrint(arena.allocator(), ".zig-cache/tmp/{s}", .{tmp.sub_path});
    const H = @import("native_host.zig").Host(P, Api, L);
    const opened = try H.open(a, t.io, .{ .dir = path, .model_type = "qwen4_moe", .context = 64, .lanes = 1, .lanes_fixed = true, .prompt_cache_gib = 0.01 }, &p);
    defer opened.close(opened.ctx);
    try t.expectEqual(head_present, opened.engine.info().draft_sources.mtp);
    var tokens: [48]u32 = undefined;
    for (&tokens, 0..) |*v, i| v.* = @intCast(i % 29);
    const request: Api.Request = .{ .prompt = &tokens, .max_tokens = 6, .history_len = cut, .drafts = request_drafts };
    var fresh: Box = .{};
    try opened.engine.submit(1, &request, .{ .ctx = &fresh, .event = Box.event });
    try fresh.wait();
    try t.expectEqual(@as(u32, 0), fresh.cached);
    try t.expectEqual(@as(usize, 6), fresh.count);
    for (0..2) |i| {
        var resumed: Box = .{};
        try opened.engine.submit(2 + i, &request, .{ .ctx = &resumed, .event = Box.event });
        try resumed.wait();
        try t.expectEqual(cut, resumed.cached);
        try t.expectEqualSlices(u32, fresh.tokens[0..fresh.count], resumed.tokens[0..resumed.count]);
        if (!request_drafts) try t.expectEqual(@as(u64, 0), resumed.drafted);
        if (head_present and request_drafts) try t.expect(resumed.drafted > 0);
    }
    var plain: Box = .{};
    var plain_request = request;
    plain_request.drafts = false;
    plain_request.untaught = true;
    try opened.engine.submit(4, &plain_request, .{ .ctx = &plain, .event = Box.event });
    try plain.wait();
    try t.expectEqual(@as(u32, 0), plain.cached);
    try t.expectEqualSlices(u32, fresh.tokens[0..fresh.count], plain.tokens[0..plain.count]);
    var cold: Box = .{};
    var cold_request = request;
    cold_request.untaught = true;
    try opened.engine.submit(5, &cold_request, .{ .ctx = &cold, .event = Box.event });
    try cold.wait();
    try t.expectEqual(@as(u32, 0), cold.cached);
    try t.expectEqualSlices(u32, fresh.tokens[0..fresh.count], cold.tokens[0..cold.count]);
}

test "Qwen4 MTP cache resume: a repeated prompt hit completes twice with fresh tokens" {
    try cachedMtpReply(32, true, true);
}

test "Qwen4 MTP cache resume: a partial prompt hit completes twice with fresh tokens" {
    try cachedMtpReply(16, true, true);
}

test "Qwen4 MTP cache resume: drafts off and missing-head replies keep fresh tokens" {
    for ([_]u32{ 16, 32 }) |cut| {
        try cachedMtpReply(cut, false, true);
        try cachedMtpReply(cut, true, false);
    }
}

test "Qwen4 native host: --drafter is bound at startup and refused by name, not by the option list" {
    const H = @import("native_host.zig").Host(P, Api, L);
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const text = try @import("mtp_fixture.zig").native(arena.allocator(), "\"mtp_num_hidden_layers\": 1");
    var p: @import("config.zig").Problem = .{};
    var c = try @import("config.zig").parse(a, text, &p);
    defer c.deinit();
    try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = text });
    try @import("reader_fixture.zig").writeRouted(tmp.dir, t.io, arena.allocator(), &c, true);
    try tmp.dir.createDirPath(t.io, "draft");
    const path = try std.fmt.allocPrint(arena.allocator(), ".zig-cache/tmp/{s}", .{tmp.sub_path});
    const draft = try std.fmt.allocPrint(arena.allocator(), "{s}/draft", .{path});
    const o: Api.Open = .{ .dir = path, .model_type = "qwen4_moe", .context = 48, .lanes = 1, .lanes_fixed = true, .prompt_cache_gib = 0, .drafter = draft };
    try t.expect(@import("native_host.zig").refusal(o) == null);
    var both = o;
    both.mtp_drafts = 2;
    try t.expectEqualStrings("Qwen4: --drafter and --mtp-drafts each choose the drafter; give one", @import("native_host.zig").refusal(both).?);
    try t.expectError(error.UnsupportedQwen4, H.open(a, t.io, o, &p));
    try t.expectEqualStrings("DFlash2 config.json", p.name());
    try tmp.dir.writeFile(t.io, .{ .sub_path = "draft/config.json", .data = "{\"model_type\":\"qwen3\"}" });
    try t.expectError(error.UnsupportedQwen4, H.open(a, t.io, o, &p));
    try t.expect(std.mem.startsWith(u8, p.name(), "DFlash2 config.json ("));
    try tmp.dir.writeFile(t.io, .{ .sub_path = "draft/config.json", .data = "{\"model_type\":\"aldrise_q4_dspark16\"}" });
    try t.expectError(error.UnsupportedQwen4, H.open(a, t.io, o, &p));
    try t.expectEqualStrings("Qwen4: DSpark-16 requires a CUDA build with -Ddspark16-src", p.name());
}

test "Qwen4 native host: --no-drafts never binds or refuses --drafter, missing or incompatible, nor its option conflict" {
    const H = @import("native_host.zig").Host(P, Api, L);
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const text = try @import("mtp_fixture.zig").native(arena.allocator(), "\"mtp_num_hidden_layers\": 1");
    var p: @import("config.zig").Problem = .{};
    var c = try @import("config.zig").parse(a, text, &p);
    defer c.deinit();
    try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = text });
    try @import("reader_fixture.zig").writeRouted(tmp.dir, t.io, arena.allocator(), &c, true);
    try tmp.dir.createDirPath(t.io, "draft");
    const path = try std.fmt.allocPrint(arena.allocator(), ".zig-cache/tmp/{s}", .{tmp.sub_path});
    const draft = try std.fmt.allocPrint(arena.allocator(), "{s}/draft", .{path});
    var o: Api.Open = .{ .dir = path, .model_type = "qwen4_moe", .context = 48, .lanes = 1, .lanes_fixed = true, .prompt_cache_gib = 0, .drafter = draft, .drafts = false };
    // the draft folder without its config, then with another model's: the target serves as with --no-drafts alone
    for ([_]?[]const u8{ null, "{\"model_type\":\"qwen3\"}" }) |config| {
        if (config) |data| try tmp.dir.writeFile(t.io, .{ .sub_path = "draft/config.json", .data = data });
        const opened = try H.open(a, t.io, o, &p);
        defer opened.close(opened.ctx);
        const info = opened.engine.info();
        try t.expect(info.draft_sources.drafter == null and !info.draft_sources.mtp);
    }
    o.mtp_drafts = 2;
    try t.expect(@import("native_host.zig").refusal(o) == null); // nothing chooses a drafter when drafts are off
    o.mtp_drafts = null;
    o.drafts = true; // drafting on: the malformed drafter is still refused by name
    try t.expectError(error.UnsupportedQwen4, H.open(a, t.io, o, &p));
    try t.expect(std.mem.startsWith(u8, p.name(), "DFlash2 config.json ("));
}

test "Qwen4 native host: DFlash2 lone default and explicit priced shared-two policy" {
    const configure = @import("native_host.zig").configureDflash;
    const Fake = struct { lone_only: bool = false, pair_block: u32 = 0 };
    const prices = [_]L.config.Cost{.{ .width = 1, .ms = 1 }};
    for ([_]bool{ false, true }) |shared_two| for ([_]bool{ false, true }) |priced| {
        var d: Fake = .{};
        const model: L.Model = .{ .shared_costs = if (priced) &prices else &.{} };
        configure(&d, model, shared_two);
        try t.expectEqual(!shared_two and !priced, d.lone_only);
        try t.expectEqual(if (shared_two) @as(u32, 4) else 0, d.pair_block);
        for ([_]u32{ 1, 4 }) |streams| {
            var resolved = model;
            resolved.exact_width = 8;
            resolved.hidden_rows = true;
            resolved.streams_exact = streams > 1;
            resolved.max_streams = streams;
            resolved.mtp = true;
            resolved.speculate = true;
            resolved.drafts = 7;
            resolved.shared_heads = !d.lone_only;
            resolved.pair_drafts = if (shared_two) 3 else 0;
            var cfg = try L.Config.init(a, resolved, 8, 7);
            defer cfg.deinit(a);
            if (shared_two and !priced and streams > 1) {
                try t.expectError(error.UnpricedSharedDrafts, cfg.checkSharedPrices());
            } else try cfg.checkSharedPrices();
        }
    };
    var d: Fake = .{};
    configure(&d, L.Model{ .window_costs = &prices, .window_costs_lone = true }, false);
    try t.expect(d.lone_only);
    configure(&d, L.Model{ .window_costs = &prices }, false);
    try t.expect(!d.lone_only);
}

test "Qwen4 native host: invalid MTP metadata fails closed before platform open with zero device uploads" {
    const H = @import("native_host.zig").Host(P, Api, L);
    const BadMtp = struct { fields: []const u8, rope_swap: ?[]const u8, needle: []const u8 };
    const cases = [_]BadMtp{
        .{ .fields = "\"mtp_num_hidden_layers\": 1", .rope_swap = "\"partial_rotary_factor\":0.25,\"mrope_section\":[20,20,20]", .needle = "MropeSectionMismatch" },
        .{ .fields = "\"mtp_num_hidden_layers\": 1, \"mtp\": null", .rope_swap = "\"partial_rotary_factor\":0.25,\"mrope_section\":[2147483648,0,0]", .needle = "DimensionOverflow" },
        .{ .fields = "\"mtp_num_hidden_layers\": 1", .rope_swap = "\"partial_rotary_factor\":0.25,\"mrope_section\":[5000000000,0,0]", .needle = "DimensionOverflow" },
        .{ .fields = "\"mtp_num_hidden_layers\": 1", .rope_swap = "\"partial_rotary_factor\":0.25,\"mrope_interleaved\":true", .needle = "MissingMropeSections" },
        .{ .fields = "\"mtp_num_hidden_layers\": 1, \"mtp\": {\"rope_theta\": 1}", .rope_swap = null, .needle = "mtp.rope_theta" },
        .{ .fields = "\"mtp_num_hidden_layers\": 1, \"mtp\": {\"head_dim\": 128}", .rope_swap = null, .needle = "InvalidHeadGeometry" },
        .{ .fields = "\"mtp_num_hidden_layers\": 1, \"mtp\": {\"layer_types\": [\"linear_attention\"]}", .rope_swap = null, .needle = "mtp.layer_types" },
        .{ .fields = "\"mtp_num_hidden_layers\": 2", .rope_swap = null, .needle = "mtp_num_hidden_layers must be 1" },
    };
    for (cases) |case| {
        var arena: std.heap.ArenaAllocator = .init(a);
        defer arena.deinit();
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        var text = try @import("mtp_fixture.zig").native(arena.allocator(), case.fields);
        if (case.rope_swap) |swap| {
            text = try std.mem.replaceOwned(u8, arena.allocator(), text, "\"partial_rotary_factor\":0.25", swap);
        }
        try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = text });
        const path = try std.fmt.allocPrint(arena.allocator(), ".zig-cache/tmp/{s}", .{tmp.sub_path});
        var p: @import("config.zig").Problem = .{};
        P.opens = 0;
        const o: Api.Open = .{ .dir = path, .model_type = "qwen4_moe", .context = 48, .lanes = 1, .lanes_fixed = true, .prompt_cache_gib = 0 };
        try t.expectError(error.UnsupportedQwen4, H.open(a, t.io, o, &p));
        try t.expectEqual(@as(usize, 0), P.opens);
        try t.expect(std.mem.indexOf(u8, p.name(), case.needle) != null);
    }

    // Positive control: object-absent MTP with valid M-RoPE [16, 8, 8] opens and drafts via MTP.
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const raw = try @import("mtp_fixture.zig").native(arena.allocator(), "\"mtp_num_hidden_layers\": 1");
    const valid = try std.mem.replaceOwned(u8, arena.allocator(), raw, "\"partial_rotary_factor\":0.25", "\"partial_rotary_factor\":0.25,\"mrope_section\":[16,8,8],\"mrope_interleaved\":true");
    var p: @import("config.zig").Problem = .{};
    var c = try @import("config.zig").parse(a, valid, &p);
    defer c.deinit();
    try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = valid });
    try @import("reader_fixture.zig").writeRouted(tmp.dir, t.io, arena.allocator(), &c, true);
    const path = try std.fmt.allocPrint(arena.allocator(), ".zig-cache/tmp/{s}", .{tmp.sub_path});
    P.opens = 0;
    const opened = try H.open(a, t.io, .{ .dir = path, .model_type = "qwen4_moe", .context = 48, .lanes = 1, .lanes_fixed = true, .prompt_cache_gib = 0 }, &p);
    defer opened.close(opened.ctx);
    try t.expectEqual(@as(usize, 1), P.opens);
    try t.expect(opened.engine.info().draft_sources.mtp);
}

test {
    _ = @import("native_host_metal4_test.zig");
}
