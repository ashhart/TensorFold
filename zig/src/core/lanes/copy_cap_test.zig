//! Copy caps change verification width, while the real lane verifier retains target output bytes and sampled positions.
const std = @import("std");
const cfg = @import("config.zig");
const Engine = @import("engine.zig").Engine;
const Stream = @import("stream.zig").Stream;
const fake = @import("fake.zig");
const win = @import("windows.zig");
const fixture = @import("drafted_test.zig");
const env = @import("sys").environment;
const a = std.testing.allocator;

test "copy cap: strict setting is off when absent and refuses invalid values" {
    try std.testing.expectEqual(@as(?usize, null), try env.value(?usize, "TF_X3_COPY_CAP", null, null));
    for ([_][]const u8{ "", "-1", "+1", "1.5", "no", "18446744073709551616" }) |raw|
        try std.testing.expectError(error.InvalidEnvironment, env.parse("TF_X3_COPY_CAP", raw));
    try std.testing.expectEqual(@as(?usize, 0), try env.value(?usize, "TF_X3_COPY_CAP", "0", null));
    try std.testing.expectEqual(@as(?usize, 8), try env.value(?usize, "TF_X3_COPY_CAP", "8", null));
}

test "copy cap: only a zero cap disables copy-first at configuration time" {
    const name = "TF_X3_COPY_CAP";
    const sys = @import("sys");
    const old = if (env.rawText(name)) |raw| try a.dupeSentinel(u8, raw, 0) else null;
    defer {
        if (old) |raw| {
            _ = sys.env.setenv(name, raw.ptr, 1);
            a.free(raw);
        } else _ = sys.env.unsetenv(name);
    }

    for ([_]?[:0]const u8{ null, "0", "1", "8" }, [_]?usize{ null, 0, 1, 8 }) |raw, cap| {
        if (raw) |v| {
            try std.testing.expectEqual(@as(c_int, 0), sys.env.setenv(name, v.ptr, 1));
        } else _ = sys.env.unsetenv(name);
        var conf = try cfg.Config.init(a, .{ .exact_width = 8, .copy_first = true }, 8, 7);
        defer conf.deinit(a);
        try std.testing.expectEqual(cap, conf.copy_cap);
        try std.testing.expectEqual(cap != 0, conf.k.copy_first);
    }
}

test "copy cap: planner keeps a prefix and leaves forced rows and an absent cap unchanged" {
    var conf = try cfg.Config.init(a, .{ .exact_width = 16, .batch_rows = 32, .hidden_rows = true }, 16, 15);
    defer conf.deinit(a);
    var target: fake.Fake = .{ .gpa = a };
    defer target.deinit();
    var clock: fake.FixedClock = .{};
    var core = Engine.init(a, &conf, target.backend(), clock.clock());
    defer core.deinit();
    var stream = try Stream.init(a, .{ .id = "copy-cap", .prompt = &.{ 1, 2, 3 }, .max_new = 32 });
    defer stream.deinit(a);
    const tokens = [_]u32{ 5, 6, 7, 8 };
    conf.copy_cap = null;
    const off = try win.plan(&core, &stream, .{ .tokens = &tokens });
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&tokens), std.mem.sliceAsBytes(off.tokens));
    for ([_]usize{ 0, 1, 2, 4, 16 }) |cap| {
        conf.copy_cap = cap;
        const planned = try win.plan(&core, &stream, .{ .tokens = &tokens });
        try std.testing.expectEqualSlices(u32, tokens[0..@min(tokens.len, cap)], planned.tokens);
        try std.testing.expect(planned.kind == if (cap == 0) win.Kind.none else win.Kind.copy);
    }
    conf.copy_cap = 0;
    try stream.force.appendSlice(a, &tokens);
    const forced = try win.plan(&core, &stream, .{ .tokens = &tokens });
    try std.testing.expectEqual(win.Kind.forced, forced.kind);
    try std.testing.expectEqualSlices(u32, &tokens, forced.tokens);
}

test "copy cap: copied windows remain byte equal to uncapped and plain across greedy sampled restored and shared replies" {
    // The fake target's sixteen-token cycle gives the real suffix proposer a repeatedly useful continuation.
    var prompt: [96]u32 = undefined;
    for (&prompt, 0..) |*token, i| token.* = fake.next(prompt[0..i], null, i);
    for ([_]?@import("sampling.zig").Sampling{ null, fixture.sampled }) |sampling| {
        for ([_]bool{ false, true }) |roots| {
            for ([_]u32{ 0, 48 }) |restored| {
                const base: fixture.Case = .{ .prompt = &prompt, .root_copies = roots, .max_new = 64, .sampling = sampling, .restored = restored };
                var plain_case = base;
                plain_case.drafts = false;
                const plain = try fixture.run(&.{plain_case}, .plain, false);
                defer fixture.freeOut(plain);
                const off = try fixture.run(&.{base}, .wrapped, false);
                defer fixture.freeOut(off);
                try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(plain.tokens[0]), std.mem.sliceAsBytes(off.tokens[0]));
                for ([_]usize{ 0, 1, 2, 7, 64 }) |cap| {
                    var capped = base;
                    capped.copy_cap = cap;
                    for ([_]bool{ false, true }) |shared| {
                        const output = try fixture.run(if (shared) &.{ capped, capped } else &.{capped}, .wrapped, shared);
                        defer fixture.freeOut(output);
                        for (output.tokens) |tokens| try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(plain.tokens[0]), std.mem.sliceAsBytes(tokens));
                        if (sampling == null and roots and restored == 0 and cap == 0 and !shared)
                            try std.testing.expect(output.rounds > off.rounds);
                    }
                }
            }
        }
    }
}
