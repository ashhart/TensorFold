//! What Pipelines.compile has acquired so far, released newest first when a later step fails.
const std = @import("std");

const LedgerTestResource = struct { id: usize };
const LedgerTestContext = struct {
    attempts: usize = 0,
    created: usize = 0,
    fail: bool = false,
    released: [256]usize = undefined,
    release_count: usize = 0,

    fn take(self: *@This()) !LedgerTestResource {
        self.attempts += 1;
        if (self.fail) return error.Injected;
        self.created += 1;
        return .{ .id = self.created };
    }
    pub fn compileSource(self: *@This(), _: []const u8, _: u8) !LedgerTestResource {
        return self.take();
    }
    pub fn makePipeline(self: *@This(), _: LedgerTestResource, _: []const u8) !LedgerTestResource {
        return self.take();
    }
    pub fn release(self: *@This(), resource: LedgerTestResource) void {
        self.released[self.release_count] = resource.id;
        self.release_count += 1;
    }
};

test "FX120 full ledger refuses library acquisition before taking an unrecordable resource" {
    const L = Ledger(*LedgerTestContext, LedgerTestResource, LedgerTestResource);
    var ctx = LedgerTestContext{};
    var own = L{ .ctx = &ctx };
    for (0..L.capacity) |i| {
        const resource = try own.compile("source", @as(u8, 0));
        try std.testing.expectEqual(i + 1, resource.id);
    }
    try std.testing.expectError(error.LedgerFull, own.compile("overflow", @as(u8, 0)));
    try std.testing.expectEqual(L.capacity, own.len);
    try std.testing.expectEqual(L.capacity, ctx.attempts);
    own.release();
    own.release();
    try std.testing.expectEqual(L.capacity, ctx.release_count);
    for (ctx.released, 0..) |id, i| try std.testing.expectEqual(L.capacity - i, id);
}

test "FX120 full ledger refuses mandatory and optional pipeline acquisition" {
    const L = Ledger(*LedgerTestContext, LedgerTestResource, LedgerTestResource);
    var ctx = LedgerTestContext{};
    var own = L{ .ctx = &ctx };
    for (0..L.capacity) |_| _ = try own.make(.{ .id = 1 }, "pipeline");
    try std.testing.expectError(error.LedgerFull, own.make(.{ .id = 1 }, "overflow"));
    try std.testing.expect(own.maybe(.{ .id = 1 }, "optional") == null);
    try std.testing.expectEqual(L.capacity, ctx.attempts);
    own.release();
    try std.testing.expectEqual(L.capacity, ctx.release_count);
    for (ctx.released, 0..) |id, i| try std.testing.expectEqual(L.capacity - i, id);
}

test "FX120 ledger preserves exact successful IDs failure state and reverse release order" {
    var ctx = LedgerTestContext{};
    var own = Ledger(*LedgerTestContext, LedgerTestResource, LedgerTestResource){ .ctx = &ctx };
    const lib = try own.compile("source", @as(u8, 0));
    const pipe = try own.make(lib, "pipeline");
    const optional = own.maybe(lib, "optional").?;
    try std.testing.expectEqual(@as(usize, 1), lib.id);
    try std.testing.expectEqual(@as(usize, 2), pipe.id);
    try std.testing.expectEqual(@as(usize, 3), optional.id);
    ctx.fail = true;
    try std.testing.expectError(error.Injected, own.compile("failed", @as(u8, 0)));
    try std.testing.expect(own.maybe(lib, "failed") == null);
    try std.testing.expectEqual(@as(usize, 3), own.len);
    own.release();
    try std.testing.expectEqual(@as(usize, 3), ctx.release_count);
    try std.testing.expectEqualSlices(usize, &.{ 3, 2, 1 }, ctx.released[0..3]);
}

const OverflowLedgerContext = struct {
    created: usize = 0,
    released: [264]usize = undefined,
    release_count: usize = 0,

    pub fn compileSource(self: *@This(), _: []const u8, _: u8) !LedgerTestResource {
        self.created += 1;
        return .{ .id = self.created };
    }
    pub fn release(self: *@This(), resource: LedgerTestResource) void {
        self.released[self.release_count] = resource.id;
        self.release_count += 1;
    }
};

test "ledger full refuses optional resource by dropping it instead of asserting" {
    const L = Ledger(*OverflowLedgerContext, LedgerTestResource, LedgerTestResource);
    var ctx = OverflowLedgerContext{};
    var own = L{ .ctx = &ctx };
    for (0..L.capacity) |_| _ = try own.compile("source", @as(u8, 0));
    try std.testing.expect(own.optional(.{ .id = 999 }) == null);
    try std.testing.expectEqual(L.capacity, own.len);
    try std.testing.expectEqual(@as(usize, 1), ctx.release_count);
    try std.testing.expectEqual(@as(usize, 999), ctx.released[0]);
    own.release();
    try std.testing.expectEqual(L.capacity + 1, ctx.release_count);
    for (0..L.capacity) |i| try std.testing.expectEqual(L.capacity - i, ctx.released[1 + i]);
}

test "ledger full returns LedgerFull and drops direct library and pipeline acquisitions" {
    const L = Ledger(*OverflowLedgerContext, LedgerTestResource, LedgerTestResource);
    var ctx = OverflowLedgerContext{};
    var own = L{ .ctx = &ctx };
    try std.testing.expect(own.hasRoom(L.capacity));
    try std.testing.expect(!own.hasRoom(L.capacity + 1));
    for (0..L.capacity - 1) |_| _ = try own.compile("source", @as(u8, 0));
    try std.testing.expect(own.hasRoom(1));
    try std.testing.expect(!own.hasRoom(2));
    _ = try own.compile("last", @as(u8, 0));
    try std.testing.expect(own.hasRoom(0));
    try std.testing.expect(!own.hasRoom(1));
    try std.testing.expectError(error.LedgerFull, own.library(.{ .id = 901 }));
    try std.testing.expectError(error.LedgerFull, own.pipeline(.{ .id = 902 }));
    try std.testing.expectEqual(L.capacity, own.len);
    try std.testing.expectEqual(@as(usize, 2), ctx.release_count);
    try std.testing.expectEqualSlices(usize, &.{ 901, 902 }, ctx.released[0..2]);
    own.release();
    try std.testing.expectEqual(L.capacity + 2, ctx.release_count);
    for (0..L.capacity) |i| try std.testing.expectEqual(L.capacity - i, ctx.released[2 + i]);
}

/// Resources a context hands out; `ctx.release(r)` when the context defines it, otherwise `r.deinit()`.
pub fn Ledger(comptime Ctx: type, comptime Library: type, comptime Pipeline: type) type {
    return struct {
        const Self = @This();
        const Held = union(enum) { library: Library, pipeline: Pipeline };
        pub const capacity = 256;

        ctx: Ctx,
        held: [capacity]Held = undefined,
        len: usize = 0,

        fn keep(l: *Self, h: Held) error{LedgerFull}!void {
            if (l.len >= capacity) return error.LedgerFull;
            l.held[l.len] = h;
            l.len += 1;
        }

        pub fn hasRoom(l: *const Self, count: usize) bool {
            return count <= capacity -| l.len;
        }

        pub fn library(l: *Self, lib: Library) error{LedgerFull}!Library {
            l.keep(.{ .library = lib }) catch |err| {
                l.drop(lib);
                return err;
            };
            return lib;
        }

        pub fn pipeline(l: *Self, p: Pipeline) error{LedgerFull}!Pipeline {
            l.keep(.{ .pipeline = p }) catch |err| {
                l.drop(p);
                return err;
            };
            return p;
        }

        /// A pipeline that may be absent (an optional kernel): kept only when made and room exists.
        pub fn optional(l: *Self, p: ?Pipeline) ?Pipeline {
            const made = p orelse return null;
            return l.pipeline(made) catch null;
        }

        /// A mandatory library compiled through the context and kept.
        pub fn compile(l: *Self, source: []const u8, precision: anytype) !Library {
            if (l.len >= capacity) return error.LedgerFull;
            return try l.library(try l.ctx.compileSource(source, precision));
        }

        /// A mandatory pipeline made through the context and kept.
        pub fn make(l: *Self, lib: Library, name: []const u8) !Pipeline {
            if (l.len >= capacity) return error.LedgerFull;
            return try l.pipeline(try l.ctx.makePipeline(lib, name));
        }

        /// An optional pipeline: null when the context cannot make it, kept when it can.
        pub fn maybe(l: *Self, lib: Library, name: []const u8) ?Pipeline {
            if (l.len >= capacity) return null;
            return l.optional(l.ctx.makePipeline(lib, name) catch null);
        }

        /// Releases one resource that was never kept (a group abandoned before it was complete).
        pub fn drop(l: *Self, r: anytype) void {
            if (comptime @hasDecl(@typeInfo(Ctx).pointer.child, "release")) l.ctx.release(r) else r.deinit();
        }

        /// Releases everything kept, newest first, exactly once.
        pub fn release(l: *Self) void {
            while (l.len > 0) {
                l.len -= 1;
                switch (l.held[l.len]) {
                    inline else => |r| l.drop(r),
                }
            }
        }
    };
}
