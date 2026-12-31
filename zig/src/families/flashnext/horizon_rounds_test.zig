//! Real lane loop to Backend.ready, verify, prompts and saved states over paged sessions, on `horizon_rig.zig`.
const std = @import("std");
const builtin = @import("builtin");
const mtl = @import("metal");
const lanes = @import("lanes");
const folder = @import("horizon_folder.zig");
const horizon = @import("horizon.zig");
const prefill = @import("prefill.zig");
const rig = @import("horizon_rig.zig");
const snap = @import("snapshot.zig");
const Backend = @import("backend.zig").Backend;
const Full = folder.Full;
const LAYERS = rig.LAYERS;
const WINDOW = rig.WINDOW;
const testing = std.testing;
const gpa = testing.allocator;

test "horizon: two conversations spill and read their own rows back in one shared round" {
    if (comptime !rig.recording) return error.SkipZigTest;
    var g: rig.Rig = undefined;
    try g.init(2);
    defer g.deinit();
    try testing.expectError(error.ContextFull, horizon.room(&g.sessions[0].m, WINDOW + 1));
    try testing.expectError(error.HorizonUnsupported, g.sessions[0].moveTo(&g.sessions[1], &g.e));
    var a = try rig.reply("a", WINDOW);
    defer a.deinit(gpa);
    var b = try rig.reply("b", WINDOW);
    defer b.deinit(gpa);
    try g.adopt(&a, 0);
    try g.adopt(&b, 1);
    const before = mtl.command_commits;
    try g.core.step();
    try testing.expect(mtl.command_commits - before > LAYERS); // a layer's selection ends before its ids are read
    try g.expectForward(&.{ .{ 0, WINDOW }, .{ 1, WINDOW } }, WINDOW, 1);
    try g.expectIdle();
    try testing.expectEqual(@as(u64, 1), g.b.shared_count);
    try testing.expectEqualSlices(u32, &.{7}, a.emitted());
    try testing.expectEqualSlices(u32, &.{7}, b.emitted());

    g.core.discard(&a); // an ended reply gives its rows back, and a session starts over without any
    try g.expectFree(0);
    try testing.expectEqual(@as(usize, WINDOW), g.sessions[1].m.kvFrom());
    g.sessions[1].m.reset();
    try testing.expectEqual(@as(usize, 0), g.sessions[1].m.kvFrom());
}

test "horizon: a lone round's row is counted before the shared round after it asks for room" {
    if (comptime !rig.recording) return error.SkipZigTest;
    const level = folder.quiet();
    defer testing.log_level = level;
    var g: rig.Rig = undefined;
    try g.init(2);
    defer g.deinit();
    var a = try rig.reply("a", WINDOW - 1);
    defer a.deinit(gpa);
    try g.adopt(&a, 0);
    try g.core.step(); // alone: its row fills the window, and the next round counts it
    try testing.expect(g.sessions[0].round.pending and g.sessions[0].m.pos == WINDOW - 1);
    try g.expectForward(&.{.{ 0, WINDOW - 1 }}, 0, 1);
    var b = try rig.reply("b", WINDOW - 1);
    defer b.deinit(gpa);
    try g.adopt(&b, 1);
    {
        const full = try Full.at(3 << 20);
        defer full.lift();
        try g.core.step();
    }
    try g.expectForward(&.{.{ 1, WINDOW - 1 }}, 0, 1);
    try g.expectIdle();
    try testing.expectEqualStrings("HorizonWrite", a.problem);
    try testing.expectEqualSlices(u32, &.{7}, a.emitted());
    try testing.expect(!b.finished);
    try testing.expectEqualSlices(u32, &.{7}, b.emitted());
}

test "horizon: a prompt's chunk moves its own window and reads what it spilled, or gives its slot back" {
    if (comptime !rig.recording) return error.SkipZigTest;
    const level = folder.quiet();
    defer testing.log_level = level;
    var g: rig.Rig = undefined;
    try g.init(2);
    defer g.deinit();
    const Cancel = struct {
        fn yes(_: *anyopaque) bool {
            return true;
        }
    };
    for (std.enums.values(enum { no_room, lost, cancelled, whole })) |case| {
        errdefer std.debug.print("the prompt that ends as {t}\n", .{case});
        var s = try rig.reply("s", WINDOW + 8);
        defer s.deinit(gpa);
        try prefill.start(&g.b, &s, 1);
        defer g.b.abortPrompt(&s);
        g.rowsIn(1, WINDOW); // as after the chunks before this one
        g.b.filling.getPtr(&s).?.at = WINDOW; // and nobody made room for the next token
        try testing.expectError(error.ContextFull, g.copier.chunk(&g.sessions[1].m, gpa, rig.text[0..1]));
        if (case == .no_room) {
            const full = try Full.at(3 << 20);
            defer full.lift();
            try testing.expectError(error.HorizonWrite, prefill.step(&g.b, &s, 4));
            try testing.expectEqual(@as(usize, 0), (try g.launches()).len);
        } else {
            const before = mtl.command_commits;
            try testing.expect(!try prefill.step(&g.b, &s, 4));
            try testing.expect(mtl.command_commits - before > LAYERS);
            try g.expectForward(&.{.{ 1, WINDOW }}, WINDOW, 4);
            try testing.expect(try @import("horizon_file.zig").length(g.sessions[1].m.horizon.?.page.file) > 0);
        }
        switch (case) {
            .no_room => {},
            .lost => {
                try g.sessions[1].m.horizon.?.page.file.truncate();
                try testing.expectError(error.HorizonRead, prefill.step(&g.b, &s, 4));
                try testing.expectEqual(@as(usize, 1), (try g.launches()).len); // one layer's rows, no attention
                g.forget();
            },
            .cancelled => {
                s.cancel_check = .{ .ptr = &g, .check = Cancel.yes };
                try testing.expectError(error.Cancelled, prefill.step(&g.b, &s, 4));
                try testing.expectEqual(@as(usize, 0), (try g.launches()).len);
            },
            .whole => {
                try testing.expect(try prefill.step(&g.b, &s, 4));
                try g.expectForward(&.{.{ 1, WINDOW + 4 }}, WINDOW, 4);
                try testing.expectEqual(@as(u32, 7), g.sessions[1].first);
                g.b.abortPrompt(&s);
            },
        }
        try g.expectIdle();
        try g.expectFree(1);
        try testing.expectEqual(@as(usize, 0), g.b.by.count() + g.b.filling.count());
    }
}

test "horizon: only an engine that pages looks at a stream before its round" {
    if (comptime !rig.recording) return error.SkipZigTest;
    var g: rig.Rig = undefined;
    try g.init(2);
    defer g.deinit();
    var s = try rig.reply("s", 4); // it has no session, so a look at it fails
    defer s.deinit(gpa);
    const b = g.b.backend();
    const w: lanes.backend.Window = .{ .stream = &s, .pending = 1, .held = 0, .tokens = &.{}, .parents = null, .positions = &.{0} };
    try testing.expectError(error.UnknownStream, b.vtable.ready.?(b.ptr, w));
    g.r.horizon = null; // as without --horizon-kv
    defer g.r.horizon = &g.home;
    try b.vtable.ready.?(b.ptr, w);
}

test "horizon: a round that nobody made ready moves its own window" {
    if (comptime !rig.recording) return error.SkipZigTest;
    var g: rig.Rig = undefined;
    try g.init(2);
    defer g.deinit();
    var a = try rig.reply("a", WINDOW);
    defer a.deinit(gpa);
    try g.adopt(&a, 0);
    var hooks = g.core.backend.vtable.*;
    hooks.ready = null;
    g.core.backend.vtable = &hooks;
    try g.core.step();
    try testing.expectEqualSlices(u32, &.{7}, a.emitted());
    try g.expectForward(&.{.{ 0, WINDOW }}, WINDOW, 1);
}

test "horizon: a write that finds no room in a shared round ends the one conversation that needed it" {
    if (comptime !rig.recording) return error.SkipZigTest;
    const level = folder.quiet();
    defer testing.log_level = level;
    var g: rig.Rig = undefined;
    try g.init(2);
    defer g.deinit();
    var b = try rig.reply("b", WINDOW);
    defer b.deinit(gpa);
    try g.adopt(&b, 1);
    try g.core.step(); // alone: its rows are on SSD before no more fit
    try g.expectForward(&.{.{ 1, WINDOW }}, WINDOW, 1);
    var a = try rig.reply("a", WINDOW);
    defer a.deinit(gpa);
    try g.adopt(&a, 0);
    {
        const full = try Full.at(3 << 20); // in the middle of the first layer's rows
        defer full.lift();
        try g.core.step();
    }
    try g.expectForward(&.{.{ 1, WINDOW + 1 }}, WINDOW, 1);
    try g.expectIdle();
    try testing.expect(a.finished and a.reason == .@"error");
    try testing.expectEqualStrings("HorizonWrite", a.problem);
    try testing.expectEqual(@as(usize, 0), a.emitted().len);
    try testing.expect(!b.finished);
    try testing.expectEqualSlices(u32, &.{ 7, 7 }, b.emitted());

    // The slot it left takes the next conversation, and the next round is shared again.
    try g.expectFree(0);
    var c = try rig.reply("c", WINDOW);
    defer c.deinit(gpa);
    try g.adopt(&c, 0);
    try g.core.step();
    try testing.expectEqual(@as(u64, 1), g.b.shared_count);
    try testing.expectEqualSlices(u32, &.{7}, c.emitted());
    try testing.expectEqualSlices(u32, &.{ 7, 7, 7 }, b.emitted());
    try g.expectForward(&.{ .{ 1, WINDOW + 2 }, .{ 0, WINDOW } }, WINDOW, 1);
}

test "horizon: a failed read ends the shared round it falls in and leaves no command open" {
    if (comptime !rig.recording) return error.SkipZigTest;
    var g: rig.Rig = undefined;
    try g.init(2);
    defer g.deinit();
    var a = try rig.reply("a", WINDOW);
    defer a.deinit(gpa);
    var b = try rig.reply("b", WINDOW);
    defer b.deinit(gpa);
    try g.adopt(&a, 0);
    try g.adopt(&b, 1);
    try g.core.step();
    try g.expectForward(&.{ .{ 0, WINDOW }, .{ 1, WINDOW } }, WINDOW, 1);
    try g.sessions[1].m.horizon.?.page.file.truncate(); // b's rows are gone; neither window has to move
    try testing.expectError(error.HorizonRead, g.core.step());
    try testing.expectEqual(@as(usize, 2), (try g.launches()).len); // one layer's rows, no attention
    try g.expectIdle();
    try testing.expectEqualSlices(u32, &.{7}, a.emitted());
    try testing.expectEqualSlices(u32, &.{7}, b.emitted());
}

test "horizon: a saved conversation comes back with its spilled rows, or is read again when its file won't clone" {
    if (comptime !rig.recording or builtin.os.tag != .macos) return error.SkipZigTest;
    const level = folder.quiet();
    defer testing.log_level = level;
    var g: rig.Rig = undefined;
    try g.init(2);
    defer g.deinit();
    var a = try rig.reply("a", WINDOW);
    defer a.deinit(gpa);
    try g.adopt(&a, 0);
    try g.core.step();
    try g.b.settle(); // as the server does before it saves
    try g.expectForward(&.{.{ 0, WINDOW }}, WINDOW, 1);
    const at = WINDOW + 1;
    {
        const first = try Backend.snapSave(&g.b, &a, at);
        const fd = @as(*snap.State, @ptrCast(@alignCast(first))).file.?.fd;
        Backend.snapDrop(&g.b, first);
        try testing.expectEqual(@as(c_int, -1), std.c.fcntl(fd, std.c.F.GETFD)); // a dropped state closes its file
    }
    const kept = try Backend.snapSave(&g.b, &a, at);
    defer Backend.snapDrop(&g.b, kept);
    const state: *snap.State = @ptrCast(@alignCast(kept));
    const file = state.file.?;
    var fresh: std.ArrayList(rig.Launch) = .empty; // what the prompt launches when nothing of it was kept
    defer fresh.deinit(gpa);
    for (std.enums.values(enum { nothing_kept, restored, HorizonClone, HorizonOpen, HorizonUnlink })) |case| {
        errdefer std.debug.print("the prompt read with {t}\n", .{case});
        var s = try lanes.Stream.init(gpa, .{ .id = "s", .prompt = rig.text[0 .. WINDOW + 300], .max_new = 8, .drafts = false, .reuse = if (case == .nothing_kept) .{} else .{ .saved = kept, .at = at } });
        defer s.deinit(gpa);
        {
            if (case == .HorizonClone) state.file.?.fd = -1;
            defer state.file = file;
            try folder.keepNames(g.home.dir, case == .HorizonUnlink);
            defer folder.keepNames(g.home.dir, false) catch unreachable;
            const no_more: ?folder.NoMore = if (case == .HorizonOpen) try folder.NoMore.at(file.fd) else null;
            defer if (no_more) |n| n.lift(); // until then no clone can be opened
            try prefill.start(&g.b, &s, null);
        }
        defer g.b.abortPrompt(&s);
        try testing.expectEqual(@as(usize, 1), g.b.by.get(&s).?);
        if (case == .restored) g.whose[1], g.next[1] = .{ g.whose[0], @splat(at) };
        while (!try prefill.step(&g.b, &s, rig.CHUNK)) {}
        try g.expectIdle();
        const all = try g.launches();
        if (case == .nothing_kept) try fresh.appendSlice(gpa, all);
        if (case == .restored) {
            try testing.expect(s.cached == at and !s.reuse_failed);
            try testing.expectEqual(rig.Launch{ .session = 1, .layer = 0, .from = WINDOW, .at = at, .rows = rig.CHUNK }, all[0]);
            continue;
        }
        try testing.expectEqual(@as(u32, 0), s.cached);
        try testing.expectEqualSlices(rig.Launch, fresh.items, all); // read again from its first token, all of it
        if (case != .nothing_kept) try testing.expectEqualStrings(@tagName(case), @errorName(s.reuse_error.?));
        try testing.expectEqual(case != .nothing_kept, s.reuse_failed);
    }
}

test "horizon: every reason a folder is refused for has words" {
    const words = @import("../../native/fsr_options.zig").horizonProblem;
    const Refused = @typeInfo(@typeInfo(@TypeOf(horizon.Home.open)).@"fn".return_type.?).error_union.error_set;
    var named: usize = 0;
    inline for (@typeInfo(Refused).error_set.error_names.?) |name| if (comptime std.mem.startsWith(u8, name, "Horizon")) {
        errdefer std.debug.print("no words for {s}\n", .{name});
        try testing.expect(words(@field(anyerror, name)) != null);
        named += 1;
    };
    try testing.expect(named >= 6);
}
