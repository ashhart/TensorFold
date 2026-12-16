//! Path B's startup refusals on a fake host, and its history proposer: unset, nothing is touched.
const std = @import("std");
const sys = @import("sys");
const setup = @import("path_b_setup.zig");

test {
    _ = @import("path_b_history.zig");
    _ = @import("path_b_history_test.zig");
}

const names = [_][:0]const u8{ "TF_Q27_PATH_B", "TF_Q27_PATH_AUDIT", "TF_Q27_PATH_SHARE", "TF_Q27_PATH_ROWS", "TF_Q27_PATH_BOUND" };

const Host = struct {
    model: struct {
        config: Config = .{},
        kernels: struct { single_qk: u2 = 0 } = .{},
    } = .{},
    back: struct { bound_topk: bool = false, copies: bool = false } = .{},
    runner: struct {
        memo: ?bool = null,
        audit: bool = false,

        pub fn enablePath(r: *@This(), memo: bool, audit: bool) !void {
            r.memo = memo;
            r.audit = audit;
        }
    } = .{},
    draft: ?*u8 = null,
    sn_mtp: ?*u8 = null,
};

const Config = struct {
    tied_head: bool = true,
    hidden: usize = 2560,
    layers: usize = 32,
    vocab: usize = 248320,
    looped: bool = false,
    experts: bool = false,

    pub fn moe(c: Config) bool {
        return c.experts;
    }
};

const Options = struct { myelin: struct { on: bool = false } = .{}, drafts: bool = true };

/// Sets the five settings; null unsets one.
fn set(values: [names.len]?[:0]const u8) void {
    for (names, values) |name, value| {
        if (value) |v| _ = sys.env.setenv(name.ptr, v.ptr, 1) else _ = sys.env.unsetenv(name.ptr);
    }
}

fn run(h: *Host, o: Options, copies_set: bool) !bool {
    return runOn(h, o, copies_set, false, false);
}

fn runOn(h: *Host, o: Options, copies_set: bool, paired: bool, mtp_on: bool) !bool {
    try setup.prepareRows(h, paired, mtp_on);
    return setup.prepare(h, paired, mtp_on, o, copies_set);
}

test "path b setup: standalone SHARE validates before the disabled path returns" {
    const a = std.testing.allocator;
    var saved: [names.len]?[:0]u8 = @splat(null);
    defer for (names, saved) |name, s| if (s) |raw| {
        _ = sys.env.setenv(name.ptr, raw.ptr, 1);
        a.free(raw);
    } else {
        _ = sys.env.unsetenv(name.ptr);
    };
    for (names, &saved) |name, *s| s.* = if (sys.environment.rawText(name)) |raw| try a.dupeSentinel(u8, raw, 0) else null;
    const off = [_]?[:0]const u8{ null, "0" };
    for (off) |mode| for (off) |audit| {
        for ([_][:0]const u8{ "", "invalid", "65", "-1", " 1", "1 " }) |raw| {
            set(.{ mode, audit, raw, null, null });
            var h = Host{};
            try std.testing.expectError(error.InvalidEnvironment, run(&h, .{}, false));
            try std.testing.expect(std.meta.eql(h, Host{}));
        }
        set(.{ mode, audit, "8", null, null });
        var h = Host{};
        try std.testing.expectError(error.BadPathBShare, run(&h, .{}, false));
        try std.testing.expect(std.meta.eql(h, Host{}));
        for (off) |share| {
            set(.{ mode, audit, share, null, null });
            try std.testing.expect(!try run(&h, .{}, false));
            try std.testing.expect(std.meta.eql(h, Host{}));
        }
    };
}

test "path b setup: unset or 0 touches nothing; each setting is refused off its target and lands on it" {
    const a = std.testing.allocator;
    var saved: [names.len]?[:0]u8 = @splat(null);
    defer for (names, saved) |name, s| if (s) |raw| {
        _ = sys.env.setenv(name.ptr, raw.ptr, 1);
        a.free(raw);
    } else {
        _ = sys.env.unsetenv(name.ptr);
    };
    for (names, &saved) |name, *s| s.* = if (sys.environment.rawText(name)) |raw| try a.dupeSentinel(u8, raw, 0) else null;
    for ([_]Config{ .{}, .{ .hidden = 4096 }, .{ .experts = true } }) |config| {
        set(@splat(null));
        var h = Host{ .model = .{ .config = config } };
        try std.testing.expect(!try run(&h, .{ .myelin = .{ .on = true }, .drafts = false }, true));
        try std.testing.expect(std.meta.eql(h, Host{ .model = .{ .config = config } }));
        set(.{ "0", "0", "0", "0", "0" });
        try std.testing.expect(!try run(&h, .{}, false));
        try std.testing.expect(std.meta.eql(h, Host{ .model = .{ .config = config } }));
    }
    // each setting on its own is refused by name off the target, on a pair, with MTP or with a drafter
    const on = [_][:0]const u8{ "1", "1", "", "1", "1" };
    for (0..names.len) |i| {
        if (i == 2) continue;
        var values: [names.len]?[:0]const u8 = @splat(null);
        values[i] = on[i];
        set(values);
        for ([_]Config{ .{ .hidden = 4096 }, .{ .tied_head = false }, .{ .layers = 36 }, .{ .vocab = 151936 }, .{ .looped = true }, .{ .experts = true } }) |config| {
            var h = Host{ .model = .{ .config = config } };
            try std.testing.expectError(error.UnsupportedPathBTarget, run(&h, .{}, false));
        }
        var byte: u8 = 0;
        var drafted = Host{ .draft = &byte };
        try std.testing.expectError(error.UnsupportedPathBTarget, run(&drafted, .{}, false));
        var h = Host{};
        try std.testing.expectError(error.UnsupportedPathBTarget, runOn(&h, .{}, false, true, false));
        try std.testing.expectError(error.UnsupportedPathBTarget, runOn(&h, .{}, false, false, true));
    }
    // a reused projection under --myelin, history drafts without drafts or copies, a share without history
    set(.{ "1", null, null, null, null });
    var h = Host{};
    try std.testing.expectError(error.UnsupportedPathBTarget, run(&h, .{ .myelin = .{ .on = true } }, false));
    set(.{ "2", null, null, null, null });
    try std.testing.expectError(error.PathBNeedsCopies, run(&h, .{ .drafts = false }, false));
    try std.testing.expectError(error.PathBNeedsCopies, run(&h, .{}, true));
    set(.{ "1", null, "8", null, null });
    try std.testing.expectError(error.BadPathBShare, run(&h, .{}, false));
    set(.{ "2", null, "65", null, null });
    try std.testing.expectError(error.InvalidEnvironment, run(&h, .{}, false));
    try std.testing.expect(h.runner.memo == null and !h.back.copies);
    // on the target each bit lands where it was asked for, and nothing else
    set(.{ "3", "1", "8", "3", "1" });
    try std.testing.expect(try run(&h, .{}, false));
    try std.testing.expect(h.runner.memo.? and h.runner.audit and h.back.copies and h.back.bound_topk and h.model.kernels.single_qk == 3);
    set(.{ "2", null, null, "2", null });
    var history = Host{};
    try std.testing.expect(try run(&history, .{ .myelin = .{ .on = true } }, false));
    try std.testing.expect(!history.runner.memo.? and !history.runner.audit and history.back.copies and !history.back.bound_topk);
    try std.testing.expectEqual(@as(u2, 2), history.model.kernels.single_qk);
}
