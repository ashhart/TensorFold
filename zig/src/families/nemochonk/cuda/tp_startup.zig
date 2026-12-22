//! Single-owner NCCL, fabric verification, RoCE, and Link startup with deterministic error unwind.
const std = @import("std");

/// Transfer NCCL lib, comm, RoCE wire, and Link ownership into `holder` once, aborting on post-handoff failure.
pub fn openTransport(holder: anytype, ops: anytype, io: std.Io, rank: u32, world: u32) !void {
    {
        var lib = try ops.openLib();
        var handed_off = false;
        errdefer if (!handed_off) ops.closeLib(&lib);

        var id: @TypeOf(ops.emptyId()) = undefined;
        if (rank == 0) {
            try ops.getUniqueId(&lib, &id);
            ops.sendId(&id.internal);
        } else {
            id.internal = try ops.takeId(io);
        }
        const comm = try ops.commInit(&lib, world, id, rank);
        holder.group = ops.makeGroup(lib, comm, rank, world);
        handed_off = true;
    }
    ops.verifyFabric(&holder.group.?) catch |err| {
        holder.group.?.abort();
        return err;
    };
    ops.openRoce(&holder.group.?) catch |err| {
        holder.group.?.abort();
        return err;
    };
    holder.link = ops.initLink(&holder.group.?) catch |err| {
        holder.group.?.abort();
        return err;
    };
}

const Stage = enum {
    none,
    open_lib,
    get_id,
    take_id,
    comm_init,
    verify_fabric,
    open_roce,
    init_link,
    after_init,
};

const Event = enum {
    open_lib,
    close_lib,
    comm_init,
    verify_fabric,
    open_roce,
    init_link,
    link_deinit,
    close_wires,
    comm_abort,
    comm_destroy,
};

const FaultHarness = struct {
    fail_at: Stage = .none,
    roce_opened: bool = false,
    lib_open: bool = false,
    comm_live: bool = false,
    events: [32]Event = undefined,
    n_events: usize = 0,
    lib_closes: usize = 0,
    comm_aborts: usize = 0,
    comm_destroys: usize = 0,
    wire_closes: usize = 0,
    link_deinits: usize = 0,
    used_after_lib_close: bool = false,

    fn record(self: *FaultHarness, ev: Event) void {
        self.events[self.n_events] = ev;
        self.n_events += 1;
    }

    const FakeId = struct { internal: [128]u8 = @splat(0) };

    const FakeLib = struct {
        h: *FaultHarness,
        fn close(self: *FakeLib) void {
            self.h.lib_closes += 1;
            self.h.lib_open = false;
            self.h.record(.close_lib);
        }
    };

    const FakeGroup = struct {
        h: *FaultHarness,
        lib: FakeLib,
        comm: usize,
        rank: u32,
        world: u32,
        aborted: bool = false,
        has_wire: bool = false,

        fn abort(g: *FakeGroup) void {
            if (!g.h.lib_open) g.h.used_after_lib_close = true;
            if (!g.aborted) {
                g.aborted = true;
                g.h.comm_aborts += 1;
                g.h.comm_live = false;
                g.h.record(.comm_abort);
            }
        }

        fn close(g: *FakeGroup) void {
            if (!g.h.lib_open) g.h.used_after_lib_close = true;
            if (g.has_wire) {
                g.has_wire = false;
                g.h.wire_closes += 1;
                g.h.record(.close_wires);
            }
            if (!g.aborted) {
                g.aborted = true;
                g.h.comm_destroys += 1;
                g.h.comm_live = false;
                g.h.record(.comm_destroy);
            }
            g.lib.close();
        }
    };

    const FakeLink = struct {
        h: *FaultHarness,
        group: *FakeGroup,
        fn deinit(l: *FakeLink) void {
            if (!l.h.lib_open) l.h.used_after_lib_close = true;
            l.h.link_deinits += 1;
            l.h.record(.link_deinit);
        }
    };

    const FakeHolder = struct {
        group: ?FakeGroup = null,
        link: ?FakeLink = null,
        fn close(self: *FakeHolder) void {
            if (self.link) |*l| l.deinit();
            if (self.group) |*g| g.close();
        }
    };

    const Ops = struct {
        h: *FaultHarness,

        pub fn emptyId(_: Ops) FakeId {
            return .{};
        }

        pub fn openLib(o: Ops) !FakeLib {
            if (o.h.fail_at == .open_lib) return error.NcclMissing;
            o.h.lib_open = true;
            o.h.record(.open_lib);
            return .{ .h = o.h };
        }

        pub fn closeLib(_: Ops, lib: *FakeLib) void {
            lib.close();
        }

        pub fn getUniqueId(o: Ops, _: *FakeLib, id: *FakeId) !void {
            if (o.h.fail_at == .get_id) return error.NcclFailed;
            id.internal[0] = 7;
        }

        pub fn sendId(_: Ops, _: *const [128]u8) void {}

        pub fn takeId(o: Ops, _: std.Io) ![128]u8 {
            if (o.h.fail_at == .take_id) return error.RankNeverSentId;
            return @splat(7);
        }

        pub fn commInit(o: Ops, _: *FakeLib, _: u32, _: FakeId, _: u32) !usize {
            if (o.h.fail_at == .comm_init) return error.NcclFailed;
            o.h.comm_live = true;
            o.h.record(.comm_init);
            return 1;
        }

        pub fn makeGroup(o: Ops, lib: FakeLib, comm: usize, rank: u32, world: u32) FakeGroup {
            return .{ .h = o.h, .lib = lib, .comm = comm, .rank = rank, .world = world };
        }

        pub fn verifyFabric(o: Ops, _: *FakeGroup) !void {
            o.h.record(.verify_fabric);
            if (o.h.fail_at == .verify_fabric) return error.PeerFabricMismatch;
        }

        pub fn openRoce(o: Ops, g: *FakeGroup) !void {
            o.h.record(.open_roce);
            if (o.h.fail_at == .open_roce) {
                g.has_wire = o.h.roce_opened;
                return error.PeerFabricTopology;
            }
            g.has_wire = true;
        }

        pub fn initLink(o: Ops, g: *FakeGroup) !FakeLink {
            o.h.record(.init_link);
            if (o.h.fail_at == .init_link) return error.OutOfMemory;
            return .{ .h = o.h, .group = g };
        }
    };

    fn runAttempt(holder: *FakeHolder, ops: Ops, fail_at: Stage, rank: u32) !void {
        errdefer holder.close();
        try openTransport(holder, ops, std.testing.io, rank, 2);
        if (fail_at == .after_init) return error.ModelLoadFailed;
    }

    fn run(fail_at: Stage, rank: u32, roce_partial: bool) !FaultHarness {
        var h = FaultHarness{ .fail_at = fail_at, .roce_opened = roce_partial };
        var holder = FakeHolder{};
        const ops = Ops{ .h = &h };
        const res = runAttempt(&holder, ops, fail_at, rank);
        if (fail_at == .none) {
            try res;
            try std.testing.expectEqual(&holder.group.?, holder.link.?.group);
            holder.close();
        } else {
            try std.testing.expect(res == error.NcclMissing or
                res == error.NcclFailed or
                res == error.RankNeverSentId or
                res == error.PeerFabricMismatch or
                res == error.PeerFabricTopology or
                res == error.OutOfMemory or
                res == error.ModelLoadFailed);
        }
        try std.testing.expect(!h.used_after_lib_close);
        try std.testing.expect(!h.lib_open);
        try std.testing.expect(!h.comm_live);
        return h;
    }
};

test "tp_startup: fault injection closes lib at most once and aborts or destroys comm before unload" {
    const t = std.testing;
    const h_open = try FaultHarness.run(.open_lib, 0, false);
    try t.expectEqual(@as(usize, 0), h_open.lib_closes);
    try t.expectEqual(@as(usize, 0), h_open.comm_aborts + h_open.comm_destroys);

    const h_get_id = try FaultHarness.run(.get_id, 0, false);
    try t.expectEqual(@as(usize, 1), h_get_id.lib_closes);
    try t.expectEqual(@as(usize, 0), h_get_id.comm_aborts + h_get_id.comm_destroys);

    const h_take_id = try FaultHarness.run(.take_id, 1, false);
    try t.expectEqual(@as(usize, 1), h_take_id.lib_closes);
    try t.expectEqual(@as(usize, 0), h_take_id.comm_aborts + h_take_id.comm_destroys);

    const h_comm = try FaultHarness.run(.comm_init, 0, false);
    try t.expectEqual(@as(usize, 1), h_comm.lib_closes);
    try t.expectEqual(@as(usize, 0), h_comm.comm_aborts + h_comm.comm_destroys);

    const h_fabric = try FaultHarness.run(.verify_fabric, 0, false);
    try t.expectEqual(@as(usize, 1), h_fabric.lib_closes);
    try t.expectEqual(@as(usize, 1), h_fabric.comm_aborts);
    try t.expectEqual(@as(usize, 0), h_fabric.comm_destroys);

    const h_roce = try FaultHarness.run(.open_roce, 0, true);
    try t.expectEqual(@as(usize, 1), h_roce.lib_closes);
    try t.expectEqual(@as(usize, 1), h_roce.comm_aborts);
    try t.expectEqual(@as(usize, 1), h_roce.wire_closes);
    try t.expectEqual(@as(usize, 0), h_roce.comm_destroys);

    const h_link = try FaultHarness.run(.init_link, 0, false);
    try t.expectEqual(@as(usize, 1), h_link.lib_closes);
    try t.expectEqual(@as(usize, 1), h_link.comm_aborts);
    try t.expectEqual(@as(usize, 1), h_link.wire_closes);
    try t.expectEqual(@as(usize, 0), h_link.link_deinits);

    const h_after = try FaultHarness.run(.after_init, 0, false);
    try t.expectEqual(@as(usize, 1), h_after.lib_closes);
    try t.expectEqual(@as(usize, 1), h_after.link_deinits);
    try t.expectEqual(@as(usize, 1), h_after.wire_closes);
    try t.expectEqual(@as(usize, 1), h_after.comm_destroys);

    const h_ok = try FaultHarness.run(.none, 0, false);
    try t.expectEqual(@as(usize, 1), h_ok.lib_closes);
    try t.expectEqual(@as(usize, 1), h_ok.link_deinits);
    try t.expectEqual(@as(usize, 1), h_ok.wire_closes);
    try t.expectEqual(@as(usize, 1), h_ok.comm_destroys);
}
