//! register against the two-append pattern it replaces, under a failing allocator at each list's growth.
const std = @import("std");
const gates = @import("gates.zig");
const register = @import("register.zig").register;

const Probe = struct {
    frees: *usize,
    fn kernel(_: *Probe) gates.Kernel {
        return .{ .spec = undefined, .ctx = undefined, .vt = undefined };
    }
};

const OwnedProbe = struct {
    a: std.mem.Allocator,
    payload: []u8,
    deinits: *usize,

    fn init(a: std.mem.Allocator, deinits: *usize) !OwnedProbe {
        return .{ .a = a, .payload = try a.alloc(u8, 16), .deinits = deinits };
    }

    fn deinit(p: *OwnedProbe) void {
        p.a.free(p.payload);
        p.deinits.* += 1;
    }

    fn kernel(_: *OwnedProbe) gates.Kernel {
        return .{ .spec = undefined, .ctx = undefined, .vt = undefined };
    }
};

fn addOwned(a: std.mem.Allocator, probes: *std.ArrayList(*OwnedProbe), kernels: *std.ArrayList(gates.Kernel), deinits: *usize) !void {
    const p = try a.create(OwnedProbe);
    errdefer a.destroy(p);
    p.* = try OwnedProbe.init(a, deinits);
    errdefer p.deinit();
    try register(a, probes, kernels, p, p.kernel());
}

const Suite = struct {
    probes: std.ArrayList(*Probe) = .empty,
    kernels: std.ArrayList(gates.Kernel) = .empty,
    // the suites' teardown: every listed probe freed once
    fn deinit(s: *Suite, a: std.mem.Allocator) void {
        for (s.probes.items) |p| p.frees.* += 1;
        s.probes.deinit(a);
        s.kernels.deinit(a);
    }
};

const Way = enum { two_appends_errdefer, two_appends_bare, helper };

// one probe added the way `way` adds it; its errdefer, when it has one, counts a free (as the suites' frees `p`)
fn add(way: Way, a: std.mem.Allocator, s: *Suite, p: *Probe) !void {
    switch (way) {
        .two_appends_errdefer => {
            errdefer p.frees.* += 1;
            try s.probes.append(a, p);
            try s.kernels.append(a, p.kernel());
        },
        .two_appends_bare => {
            try s.probes.append(a, p);
            try s.kernels.append(a, p.kernel());
        },
        .helper => {
            errdefer p.frees.* += 1;
            try register(a, &s.probes, &s.kernels, p, p.kernel());
        },
    }
}

// the probe's frees after `add` under an allocator failing at `fail_index`, and the suite's teardown
fn frees(way: Way, fail_index: usize) usize {
    var failing = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = fail_index });
    const a = failing.allocator();
    var count: usize = 0;
    var probe: Probe = .{ .frees = &count };
    var s: Suite = .{};
    add(way, a, &s, &probe) catch {};
    s.deinit(a);
    return count;
}

test "register: a probe is freed exactly once whichever list's growth fails; two appends free it twice or never" {
    // fail_index 1: the kernel list's growth fails after the probe list took the probe
    try std.testing.expectEqual(@as(usize, 2), frees(.two_appends_errdefer, 1)); // errdefer and teardown: double free
    // fail_index 0: the probe list's growth fails; without an errdefer nothing frees the probe
    try std.testing.expectEqual(@as(usize, 0), frees(.two_appends_bare, 0)); // leak
    for ([_]usize{ 0, 1 }) |fail_index| try std.testing.expectEqual(@as(usize, 1), frees(.helper, fail_index));
    // no failure: the lists own the probe, and teardown frees it once
    try std.testing.expectEqual(@as(usize, 1), frees(.helper, std.math.maxInt(usize)));
}

test "register: takes the lists as pointers or as pointer fields" {
    const a = std.testing.allocator;
    var count: usize = 0;
    var probe: Probe = .{ .frees = &count };
    var probes: std.ArrayList(*Probe) = .empty;
    defer probes.deinit(a);
    var kernels: std.ArrayList(gates.Kernel) = .empty;
    defer kernels.deinit(a);
    const field: struct { kernels: *std.ArrayList(gates.Kernel) } = .{ .kernels = &kernels };
    try register(a, &probes, &field.kernels, &probe, probe.kernel());
    try register(a, &probes, field.kernels, &probe, probe.kernel());
    try std.testing.expectEqual(@as(usize, 2), probes.items.len);
    try std.testing.expectEqual(@as(usize, 2), kernels.items.len);
}

test "uocr probe ownership: initialization and either list failure release the object and its payload" {
    // create (0), initialized payload (1), cases capacity (2), kernels capacity (3), then success.
    for ([_]usize{ 0, 1, 2, 3, std.math.maxInt(usize) }) |fail_index| {
        var failing = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = fail_index });
        const a = failing.allocator();
        var probes: std.ArrayList(*OwnedProbe) = .empty;
        var kernels: std.ArrayList(gates.Kernel) = .empty;
        var deinits: usize = 0;
        {
            defer {
                for (probes.items) |p| {
                    p.deinit();
                    a.destroy(p);
                }
                probes.deinit(a);
                kernels.deinit(a);
            }
            const result = addOwned(a, &probes, &kernels, &deinits);
            if (fail_index < 4) {
                try std.testing.expectError(error.OutOfMemory, result);
                try std.testing.expect(failing.has_induced_failure);
                try std.testing.expectEqual(@as(usize, 0), probes.items.len);
                try std.testing.expectEqual(@as(usize, 0), kernels.items.len);
            } else {
                try result;
                try std.testing.expect(!failing.has_induced_failure);
                try std.testing.expectEqual(@as(usize, 1), probes.items.len);
                try std.testing.expectEqual(@as(usize, 1), kernels.items.len);
            }
        }
        try std.testing.expectEqual(@as(usize, @intFromBool(fail_index >= 2)), deinits);
        try std.testing.expectEqual(failing.allocated_bytes, failing.freed_bytes);
        try std.testing.expectEqual(failing.allocations, failing.deallocations);
    }
}

const MultiSuite = struct {
    a: std.mem.Allocator,
    probes: std.ArrayList(*OwnedProbe) = .empty,

    fn create(a: std.mem.Allocator, kernels: *std.ArrayList(gates.Kernel), deinits: *usize) !*MultiSuite {
        const base_len = kernels.items.len;
        const s = try a.create(MultiSuite);
        s.* = .{ .a = a };
        errdefer s.destroy();
        errdefer kernels.shrinkRetainingCapacity(base_len);
        for (0..2) |_| {
            const p = try a.create(OwnedProbe);
            errdefer a.destroy(p);
            p.* = try OwnedProbe.init(a, deinits);
            errdefer p.deinit();
            try register(a, &s.probes, kernels, p, p.kernel());
        }
        return s;
    }

    fn destroy(s: *MultiSuite) void {
        for (s.probes.items) |p| {
            p.deinit();
            s.a.destroy(p);
        }
        s.probes.deinit(s.a);
        s.a.destroy(s);
    }
};

test "register: suite rollback restores prefix and frees each probe once on second-probe failure" {
    var sentinel_ctx: u8 = 0x3c;
    const sentinel = gates.Kernel{ .spec = undefined, .ctx = &sentinel_ctx, .vt = undefined };
    var fail_index: usize = 0;
    while (true) : (fail_index += 1) {
        var failing = std.testing.FailingAllocator.init(std.testing.allocator, .{});
        const a = failing.allocator();
        var kernels: std.ArrayList(gates.Kernel) = .empty;
        var deinits: usize = 0;
        var ok = false;
        {
            try kernels.ensureTotalCapacityPrecise(a, 2); // 1 sentinel + 1 slot -> growth on probe #2
            defer kernels.deinit(a);
            kernels.appendAssumeCapacity(sentinel);
            const pre_allocs = failing.allocations;
            failing.fail_index = pre_allocs + fail_index;
            failing.resize_fail_index = 0;
            const result = MultiSuite.create(a, &kernels, &deinits);
            if (result) |s| {
                defer s.destroy();
                try std.testing.expectEqual(@as(usize, 3), kernels.items.len);
                try std.testing.expectEqual(@as(*anyopaque, &sentinel_ctx), kernels.items[0].ctx);
                ok = true;
            } else |err| {
                try std.testing.expectEqual(error.OutOfMemory, err);
                try std.testing.expect(failing.has_induced_failure);
                try std.testing.expectEqual(@as(usize, 1), kernels.items.len);
                try std.testing.expectEqual(@as(*anyopaque, &sentinel_ctx), kernels.items[0].ctx);
                try std.testing.expect(deinits <= 2);
            }
        }
        try std.testing.expectEqual(failing.allocated_bytes, failing.freed_bytes);
        try std.testing.expectEqual(failing.allocations, failing.deallocations);
        if (ok) {
            try std.testing.expectEqual(@as(usize, 2), deinits);
            break;
        }
    }
    try std.testing.expect(fail_index >= 5);
}
