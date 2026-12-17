//! Regressions for rejection allocation failure, repeated candidates and validation before filesystem access.

const std = @import("std");
const t = std.testing;
const gov = @import("governor.zig");
const gate = @import("verify_gate.zig");
const store = @import("profile.zig");
const fx = @import("autotune_test.zig");
const Config = @import("knobs.zig").CandidateConfig;
const a = t.allocator;
const once: gov.Policy = .{ .warmup_steps = 0, .measured_steps = 1 };

pub const Replay = struct {
    config: Config = Config.canonical,
    starts: usize = 0,
    a_trials: usize = 0,
    b_trials: usize = 0,
    drift_after: usize = 1,
    words: [fx.ref_logits.len]u32 = undefined,
    active: bool = false,
    failing: ?*t.FailingAllocator = null,

    pub const vtable: gov.TrialRunner.VTable = .{
        .should_yield = shouldYield,
        .start = start,
        .poll = poll,
        .cancel = cancel,
    };

    pub fn runner(self: *Replay) gov.TrialRunner {
        return .{ .ptr = self, .vtable = &vtable };
    }

    fn of(ptr: *anyopaque) *Replay {
        return @ptrCast(@alignCast(ptr));
    }

    fn shouldYield(_: *anyopaque) bool {
        return false;
    }

    fn start(ptr: *anyopaque, config: Config, _: gov.Work, _: u64) gov.TrialError!void {
        const self = of(ptr);
        self.config = config;
        self.starts += 1;
        self.active = true;
        if (self.failing) |f| f.fail_index = f.alloc_index;
    }

    fn poll(ptr: *anyopaque, _: u64) gov.TrialError!gov.Step {
        const self = of(ptr);
        self.words = fx.refWords();
        var ns: u64 = 100_000;
        if (self.config.eql(fx.fast300)) {
            if (self.a_trials >= self.drift_after) self.words[3] += 1;
            self.a_trials += 1;
            ns = 50_000;
        }
        if (self.config.eql(fx.fast150)) {
            self.b_trials += 1;
            ns = 98_500;
        }
        return .{ .measured = .{ .latency_ns = ns, .tokens = &fx.ref_tokens, .logits = .{ .f32 = &self.words } } };
    }

    fn cancel(ptr: *anyopaque) void {
        of(ptr).active = false;
    }
};

fn winner(config: Config) !store.Winner {
    const digest = (try gate.seal(&fx.ref_tokens, .fromFloats(&fx.ref_logits))).seal();
    return .{ .id = try config.id(), .gain_bps = 150, .verified = true, .reference = digest, .candidate = digest };
}

fn run(f: *Replay, p: *store.Profile, list: []const Config) !gov.Outcome {
    try gov.prepare(a, p, list.len);
    return gov.run(a, f.runner(), p, .cuda, .mixed, list, once);
}

test "W01-2 blacklist growth OOM poisons an existing winner and survives profile reuse and reload" {
    var p = store.Profile.init(try fx.storeKey());
    defer p.deinit(a);
    const old = try winner(fx.fast300);
    try p.promote(a, old);
    try p.blacklisted.ensureTotalCapacityPrecise(a, 1);
    p.blacklisted.appendAssumeCapacity(.{ .id = try fx.edge149.id(), .verdict = .token_mismatch });
    var fail = t.FailingAllocator.init(a, .{ .fail_index = 0, .resize_fail_index = 0 });
    const marker = gate.markerFor(old.id, .logit_bit_mismatch).?;
    try t.expectError(error.OutOfMemory, p.blacklist(fail.allocator(), marker));
    try t.expect(fail.has_induced_failure);
    try t.expect(p.poisoned);
    try t.expectEqual(null, p.winnerFor(.mixed));
    try t.expectEqual(@as(usize, 0), p.winners.items.len);
    try t.expect(p.isBlacklisted(old.id));
    try p.blacklist(fail.allocator(), marker);
    try t.expectError(error.Blacklisted, p.promote(a, old));
    var f: Replay = .{};
    const out = try run(&f, &p, &.{fx.fast300});
    try t.expectEqual(@as(usize, 0), f.a_trials);
    try t.expectEqual(null, out.completed.promoted);
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const s = fx.tmpStore(&tmp);
    try s.save(a, &p);
    var loaded = (try s.load(a, p.key)).hit;
    defer loaded.deinit(a);
    try t.expect(loaded.poisoned);
    try t.expect(loaded.isBlacklisted(old.id));
    try t.expectEqual(null, loaded.winnerFor(.mixed));
    var again: Replay = .{};
    _ = try run(&again, &loaded, &.{ fx.fast300, fx.fast150 });
    try t.expectEqual(@as(usize, 0), again.a_trials + again.b_trials);
}

test "W01-2 governor reserves rejection storage before trials and allocates nothing after drift" {
    var p = store.Profile.init(try fx.storeKey());
    defer p.deinit(a);
    const old = try winner(fx.fast300);
    try p.promote(a, old);
    var fail = t.FailingAllocator.init(a, .{ .fail_index = 0, .resize_fail_index = 0 });
    var f: Replay = .{ .drift_after = 0 };
    try t.expectError(error.OutOfMemory, gov.prepare(fail.allocator(), &p, 1));
    try t.expectEqual(@as(usize, 0), f.starts);
    try t.expect(p.winnerFor(.mixed).?.id.eql(old.id));
    fail.fail_index = std.math.maxInt(usize);
    fail.has_induced_failure = false;
    try gov.prepare(fail.allocator(), &p, 1);
    f.failing = &fail;
    const out = try gov.run(fail.allocator(), f.runner(), &p, .cuda, .mixed, &.{fx.fast300}, once);
    try t.expectEqual(@as(usize, 1), out.completed.blacklisted);
    try t.expect(!fail.has_induced_failure);
    try t.expectEqual(null, p.winnerFor(.mixed));
    try t.expect(p.isBlacklisted(old.id));
    var again: Replay = .{};
    _ = try run(&again, &p, &.{fx.fast300});
    try t.expectEqual(@as(usize, 0), again.a_trials);
}

test "W01-3 exact-fast A then drifting A keeps alternate B in every candidate order" {
    const lists = [_][]const Config{
        &.{ fx.fast300, fx.fast300, fx.fast150 },
        &.{ fx.fast150, fx.fast300, fx.fast300 },
        &.{ fx.fast300, fx.fast150, fx.fast300, fx.fast300 },
        &.{ fx.fast300, fx.fast300 },
    };
    for (lists) |list| {
        var p = store.Profile.init(try fx.storeKey());
        defer p.deinit(a);
        var f: Replay = .{};
        const out = (try run(&f, &p, list)).completed;
        try t.expectEqual(@as(usize, 1), out.blacklisted);
        try t.expectEqual(@as(usize, 2), f.a_trials);
        try t.expect(p.isBlacklisted(try fx.fast300.id()));
        if (f.b_trials != 0) {
            try t.expect(out.promoted.?.id.eql(try fx.fast150.id()));
            try t.expect(p.winnerFor(.mixed).?.id.eql(try fx.fast150.id()));
        } else {
            try t.expectEqual(null, out.promoted);
            try t.expectEqual(null, p.winnerFor(.mixed));
        }
        try t.expect(!f.active);
    }
}

const IoProbe = struct {
    calls: usize = 0,

    fn open(ctx: ?*anyopaque, _: std.Io.Dir, _: []const u8, _: std.Io.Dir.OpenFileOptions) std.Io.File.OpenError!std.Io.File {
        const self: *IoProbe = @ptrCast(@alignCast(ctx.?));
        self.calls += 1;
        return error.AccessDenied;
    }

    fn create(ctx: ?*anyopaque, _: std.Io.Dir, _: []const u8, _: std.Io.Dir.Permissions) std.Io.Dir.CreateDirPathError!std.Io.Dir.CreatePathStatus {
        const self: *IoProbe = @ptrCast(@alignCast(ctx.?));
        self.calls += 1;
        return error.AccessDenied;
    }

    fn remove(ctx: ?*anyopaque, _: std.Io.Dir, _: []const u8) std.Io.Dir.DeleteFileError!void {
        const self: *IoProbe = @ptrCast(@alignCast(ctx.?));
        self.calls += 1;
        return error.AccessDenied;
    }
};

const Boundary = enum { path, load, save, remove };

fn badKeys(boundary: Boundary) !void {
    var probe: IoProbe = .{};
    var table = t.io.vtable.*;
    table.dirOpenFile = IoProbe.open;
    table.dirCreateDirPath = IoProbe.create;
    table.dirDeleteFile = IoProbe.remove;
    const s: store.ProfileStore = .{ .dir = .cwd(), .io = .{ .userdata = &probe, .vtable = &table } };
    for (0..3) |field| for ([_]u8{ 'g', 'A', '.', '/', '\\', ':', 0, 0xff }) |bad| {
        var key = try fx.storeKey();
        switch (field) {
            0 => key.hw[10] = bad,
            1 => key.model[10] = bad,
            2 => key.binary[10] = bad,
            else => unreachable,
        }
        var buf: [store.path_len]u8 = @splat('!');

        var p = store.Profile.init(try fx.storeKey());
        defer p.deinit(a);
        p.key = key;
        var fail = t.FailingAllocator.init(a, .{ .fail_index = 0, .resize_fail_index = 0 });
        switch (boundary) {
            .path => {
                try t.expectError(error.BadHex, store.relativePath(&buf, key));
                try t.expect(std.mem.allEqual(u8, &buf, '!'));
            },
            .load => try t.expectError(error.BadHex, s.load(fail.allocator(), key)),
            .save => try t.expectError(error.BadHex, s.save(fail.allocator(), &p)),
            .remove => try t.expectError(error.BadHex, s.remove(key)),
        }
        try t.expect(!fail.has_induced_failure);
        try t.expectEqual(@as(usize, 0), probe.calls);
    };
}

test "W01-4 relativePath validates every mutable key field before writing the path" {
    try badKeys(.path);
}

test "W01-4 load validates every mutable key field before opening a file" {
    try badKeys(.load);
}

test "W01-4 save validates every mutable key field before allocation or directory creation" {
    try badKeys(.save);
}

test "W01-4 remove validates every mutable key field before deleting a file" {
    try badKeys(.remove);
}
