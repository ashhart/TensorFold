//! A temporary CUDA context view reads the same pool as admission; every exit restores and releases that view.
const std = @import("std");
const core = @import("core");
const cuda = @import("cuda");
const fit = @import("fit_cuda.zig");
const Measured = core.fit_contract.Measured;

const Probe = struct {
    driver: cuda.Driver,
    view: cuda.Context.View,
    ordinal: u32,

    pub fn open(p: *Probe) !void {
        p.ordinal = try @import("sys").environment.read(u32, "TF_CUDA_DEVICE", 0);
        const ordinal = std.math.cast(c_int, p.ordinal) orelse return error.InvalidDevice;
        p.driver = try cuda.Driver.open();
        errdefer p.driver.close();
        p.view = try cuda.Context.view(&p.driver, ordinal);
    }
    pub fn close(p: *Probe) void {
        p.view.deinit();
        p.driver.close();
    }
    pub fn read(p: *Probe, a: std.mem.Allocator, io: std.Io) !Measured {
        var why: []const u8 = "";
        const pool = (try @import("cuda_family_memory.zig").pool(a, io, &p.view.ctx, &why)) orelse
            return .{ .backend = "cuda", .blocked = .{ .reason = .measurement_unavailable, .detail = why } };
        const d = fit.domain(pool, cuda.usage(false).device, p.ordinal);
        const sm = try p.driver.capability(@intCast(p.ordinal));
        return .{
            .backend = "cuda",
            .architecture = try std.fmt.allocPrint(a, "sm_{d}", .{sm}),
            .domains = try a.dupe(core.fit_domains.Domain, &.{d}),
            .measured_at_ns = std.math.cast(u64, std.Io.Clock.real.now(io).toNanoseconds()) orelse 0,
        };
    }
};

/// No device buffers, kernel modules, streams or model are opened by the probe.
pub fn measure(a: std.mem.Allocator, io: std.Io) !Measured {
    const env = @import("sys").environment;
    _ = env.device(null, env.rawText("TF_CUDA_DEVICE")) catch
        return .{ .backend = "cuda", .blocked = .{ .reason = .measurement_unavailable, .detail = try env.describe(a, "TF_CUDA_DEVICE", env.rawText("TF_CUDA_DEVICE").?) } };
    return measureWith(Probe, a, io);
}

/// The production lifetime seam, also exercised with a failing read and an allocator failure on the host.
pub fn measureWith(comptime P: type, a: std.mem.Allocator, io: std.Io) !Measured {
    var p: P = undefined;
    p.open() catch |e| {
        if (e == error.OutOfMemory) return error.OutOfMemory;
        return .{ .backend = "cuda", .blocked = .{
            .reason = .measurement_unavailable,
            .detail = try std.fmt.allocPrint(a, "CUDA memory probe could not open its context view ({s})", .{@errorName(e)}),
        } };
    };
    defer p.close();
    return p.read(a, io) catch |e| {
        if (e == error.OutOfMemory) return error.OutOfMemory;
        return .{ .backend = "cuda", .blocked = .{
            .reason = .measurement_unavailable,
            .detail = try std.fmt.allocPrint(a, "CUDA memory probe could not read admission's pool ({s})", .{@errorName(e)}),
        } };
    };
}

test "auto fit: CUDA probe releases its context on success, read failure and host OOM" {
    const Fake = struct {
        var closes: u32 = 0;
        var outcome: enum { success, read, oom } = .success;
        pub fn open(_: *@This()) !void {}
        pub fn close(_: *@This()) void {
            closes += 1;
        }
        pub fn read(_: *@This(), _: std.mem.Allocator, _: std.Io) !Measured {
            return switch (outcome) {
                .success => .{ .backend = "cuda" },
                .read => error.ProbeReadFailed,
                .oom => error.OutOfMemory,
            };
        }
    };
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    Fake.closes = 0;
    Fake.outcome = .success;
    try std.testing.expect((try measureWith(Fake, arena.allocator(), std.testing.io)).blocked == null);
    Fake.outcome = .read;
    const failed = try measureWith(Fake, arena.allocator(), std.testing.io);
    try std.testing.expectEqual(core.fit_receipt.Reason.measurement_unavailable, failed.blocked.?.reason);
    try std.testing.expect(std.mem.indexOf(u8, failed.blocked.?.detail, "ProbeReadFailed") != null);
    Fake.outcome = .oom;
    try std.testing.expectError(error.OutOfMemory, measureWith(Fake, arena.allocator(), std.testing.io));
    try std.testing.expectEqual(@as(u32, 3), Fake.closes);
}
