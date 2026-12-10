//! Round-robin dispatch of one model across every ABI-2 engine; a dual-ANE board
//! shows two minors and each run lands on the next free one. Single-engine calls
//! stay on ane.zig's Device/Program.
const std = @import("std");
const ane = @import("ane.zig");
const ane_format = @import("ane_format.zig");

pub const Error = ane.Error;

/// One loaded Program and io Buffer set per enumerated engine. BOs are
/// per-device, so each engine gets its own io surfaces; `run` stages inputs
/// into the claimed engine's BOs and reads outputs back.
pub const Pool = struct {
    devices: []ane.Device,
    programs: []ane.Program,
    /// bufs[e][i] is engine e's BO for model.io[i], in io order.
    bufs: [][]ane.Buffer,
    locks: []std.Io.Mutex,
    next: std.atomic.Value(usize),
    io: std.Io,
    model: *const ane_format.Model,

    /// Loads `model` on every enumerated engine; a dual-ANE board yields two programs.
    pub fn init(gpa: std.mem.Allocator, io: std.Io, model: *const ane_format.Model) Error!Pool {
        const devices = try ane.Device.devices(gpa);
        errdefer {
            for (devices) |d| d.deinit();
            gpa.free(devices);
        }
        const programs = gpa.alloc(ane.Program, devices.len) catch return Error.OutOfMemory;
        errdefer gpa.free(programs);
        const bufs = gpa.alloc([]ane.Buffer, devices.len) catch return Error.OutOfMemory;
        errdefer gpa.free(bufs);
        const locks = gpa.alloc(std.Io.Mutex, devices.len) catch return Error.OutOfMemory;
        errdefer gpa.free(locks);
        for (locks) |*l| l.* = .init;
        var done: usize = 0;
        errdefer for (0..done) |e| {
            for (bufs[e]) |*b| b.deinit();
            gpa.free(bufs[e]);
            programs[e].deinit();
        };
        for (devices, 0..) |*d, e| {
            const eng = try initEngine(gpa, d, model);
            programs[e] = eng.prog;
            bufs[e] = eng.bufs;
            done += 1;
        }
        return .{
            .devices = devices,
            .programs = programs,
            .bufs = bufs,
            .locks = locks,
            .next = .init(0),
            .io = io,
            .model = model,
        };
    }

    pub fn deinit(p: *Pool, gpa: std.mem.Allocator) void {
        for (p.programs, 0..) |prog, e| {
            for (p.bufs[e]) |*b| b.deinit();
            gpa.free(p.bufs[e]);
            prog.deinit();
            p.devices[e].deinit();
        }
        gpa.free(p.bufs);
        gpa.free(p.programs);
        gpa.free(p.locks);
        gpa.free(p.devices);
    }

    /// Claims the next free engine, stages `inputs` (the i-th slice feeds the
    /// i-th .input io entry, exact size), runs, and copies the .output entries
    /// back into `outputs`. Safe to call from multiple threads: two callers
    /// claim different engines and their EXECs overlap.
    pub fn run(p: *Pool, inputs: []const []const u8, outputs: []const []u8) Error!void {
        const model = p.model;
        const e = p.claim();
        defer p.locks[e].unlock(p.io);
        var bufs: [ane.max_binds]*const ane.Buffer = undefined;
        var n_in: usize = 0;
        var n_out: usize = 0;
        for (model.io, 0..) |io, i| {
            bufs[i] = &p.bufs[e][i];
            switch (io.kind) {
                .input => {
                    if (n_in >= inputs.len or inputs[n_in].len != io.size) return Error.Exec;
                    @memcpy(p.bufs[e][i].map, inputs[n_in]);
                    n_in += 1;
                },
                .output => {
                    if (n_out >= outputs.len or outputs[n_out].len != io.size) return Error.Exec;
                    n_out += 1;
                },
                .scratch => {},
            }
        }
        if (n_in != inputs.len or n_out != outputs.len) return Error.Exec;
        try p.programs[e].run(bufs[0..model.io.len], model);
        n_out = 0;
        for (model.io, 0..) |io, i| {
            if (io.kind != .output) continue;
            @memcpy(outputs[n_out], p.bufs[e][i].map);
            n_out += 1;
        }
    }

    /// The round-robin cursor's engine when free, else the first free one after
    /// it; waits on the cursor's slot only when every engine is busy.
    fn claim(p: *Pool) usize {
        const n = p.locks.len;
        const start = p.next.fetchAdd(1, .acq_rel) % n;
        for (0..n) |k| {
            const i = (start + k) % n;
            if (p.locks[i].tryLock()) return i;
        }
        p.locks[start].lockUncancelable(p.io);
        return start;
    }
};

const Engine = struct { prog: ane.Program, bufs: []ane.Buffer };

fn initEngine(gpa: std.mem.Allocator, d: *const ane.Device, model: *const ane_format.Model) Error!Engine {
    const prog = try ane.Program.init(gpa, d, model);
    errdefer prog.deinit();
    const bufs = gpa.alloc(ane.Buffer, model.io.len) catch return Error.OutOfMemory;
    var n: usize = 0;
    errdefer {
        for (bufs[0..n]) |*b| b.deinit();
        gpa.free(bufs);
    }
    for (model.io, 0..) |io, i| {
        bufs[i] = try ane.Buffer.init(d, @intCast(io.size));
        n += 1;
    }
    return .{ .prog = prog, .bufs = bufs };
}

const add_fixture = @embedFile("fixtures/h14/add.anec");

fn lockPool(n: usize, locks: []std.Io.Mutex) Pool {
    return .{
        .devices = &.{},
        .programs = &.{},
        .bufs = &.{},
        .locks = locks[0..n],
        .next = std.atomic.Value(usize).init(0),
        .io = undefined,
        .model = undefined,
    };
}

test "claim walks the ring and wraps" {
    var locks = [_]std.Io.Mutex{ .init, .init, .init };
    var pool = lockPool(3, &locks);
    try std.testing.expectEqual(@as(usize, 0), pool.claim());
    try std.testing.expectEqual(@as(usize, 1), pool.claim());
    try std.testing.expectEqual(@as(usize, 2), pool.claim());
    for (&locks) |*l| l.unlock(undefined);
    try std.testing.expectEqual(@as(usize, 0), pool.claim());
    pool.locks[0].unlock(undefined);
}

test "claim skips engines another run still holds" {
    var locks = [_]std.Io.Mutex{ .init, .init };
    var pool = lockPool(2, &locks);
    try std.testing.expectEqual(@as(usize, 0), pool.claim());
    // Engine 0 stays held; the next run skips to engine 1 instead of waiting.
    try std.testing.expectEqual(@as(usize, 1), pool.claim());
    for (&locks) |*l| l.unlock(undefined);
    try std.testing.expectEqual(@as(usize, 0), pool.claim());
    pool.locks[0].unlock(undefined);
}

test "concurrent claims land on distinct engines" {
    var locks = [_]std.Io.Mutex{ .init, .init };
    var pool = lockPool(2, &locks);
    var got: [2]usize = undefined;
    var threads: [2]std.Thread = undefined;
    for (0..2) |t| {
        threads[t] = try std.Thread.spawn(.{}, struct {
            fn f(p: *Pool, out: *usize) void {
                out.* = p.claim();
            }
        }.f, .{ &pool, &got[t] });
    }
    for (threads) |t| t.join();
    for (&locks) |*l| l.unlock(undefined);
    var sorted = got;
    std.mem.sort(usize, &sorted, {}, std.sort.asc(usize));
    try std.testing.expectEqualSlices(usize, &.{ 0, 1 }, &sorted);
}

test "pool loads one program per enumerated engine or reports none" {
    const a = std.testing.allocator;
    var model = try ane_format.parse(a, add_fixture);
    defer model.deinit(a);
    if (Pool.init(a, undefined, &model)) |pool| {
        var p = pool;
        defer p.deinit(a);
        try std.testing.expect(p.programs.len >= 1);
    } else |err| {
        // No accel nodes, or only non-ABI-2 ones.
        try std.testing.expectEqual(Error.NoNeuralEngine, err);
    }
}
