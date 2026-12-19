//! P1b v2: inyeccion server->engine para cross-branch mid-flight.
//! El engine drena la cola en forcedNext (lanes/engine.zig) via el contrato
//! drainInto (primer campo). `dest` es el allocator del engine (`e.gpa`),
//! distinto del gpa de la cola: drain copia a `out` con `dest`.

const std = @import("std");
const Allocator = std.mem.Allocator;

/// Cola de inyeccion por lane: el server la llena (texto tokenizado),
/// el engine la drena en su loop de decode (hook forcedNext).
pub const InjectQueue = struct {
    /// FIRST FIELD: the engine hook calls this via the anyopaque pointer
    /// (P1b v2 contract, lanes/engine.zig forcedNext). Returns true if it
    /// drained tokens into `out` using `dest` (the engine's gpa).
    drainInto: *const fn (*anyopaque, Allocator, *std.ArrayList(u32)) bool,
    mutex: std.Io.Mutex = .init,
    io: std.Io = undefined,
    tokens: std.ArrayList(u32) = .empty,
    gpa: Allocator = undefined,
    /// lock-free empty check so forcedNext does not mutex on every token
    pending: std.atomic.Value(bool) = .init(false),
    /// telemetria: cuantos tokens inyectados y de que lane vinieron
    injected_total: usize = 0,
    last_from_lane: ?usize = null,

    comptime {
        if (@offsetOf(InjectQueue, "drainInto") != 0)
            @compileError("P1b v2: drainInto must be the first field (forcedNext ABI)");
    }

    fn drainIntoImpl(ctx: *anyopaque, dest: Allocator, out: *std.ArrayList(u32)) bool {
        const self: *InjectQueue = @ptrCast(@alignCast(ctx));
        return self.drain(dest, out);
    }

    pub fn init(io: std.Io, gpa: Allocator) InjectQueue {
        return .{ .drainInto = drainIntoImpl, .io = io, .gpa = gpa };
    }

    /// El server encola tokens (ya tokenizados) para esta lane.
    pub fn push(self: *InjectQueue, tokens: []const u32, from_lane: usize) !void {
        self.mutex.lock(self.io) catch return error.Canceled;
        defer self.mutex.unlock(self.io);
        try self.tokens.appendSlice(self.gpa, tokens);
        self.last_from_lane = from_lane;
        self.pending.store(true, .release);
    }

    /// El engine drena (fast-path atomico si vacio). `dest` debe ser el
    /// allocator de `out` (e.gpa / stream.force), no el gpa de la cola.
    pub fn drain(self: *InjectQueue, dest: Allocator, out: *std.ArrayList(u32)) bool {
        if (!self.pending.load(.acquire)) return false;
        self.mutex.lock(self.io) catch return false;
        defer self.mutex.unlock(self.io);
        if (self.tokens.items.len == 0) {
            self.pending.store(false, .release);
            return false;
        }
        out.appendSlice(dest, self.tokens.items) catch return false;
        self.injected_total += self.tokens.items.len;
        self.tokens.clearRetainingCapacity();
        self.pending.store(false, .release);
        return true;
    }

    pub fn hasPending(self: *InjectQueue) bool {
        return self.pending.load(.acquire);
    }

    pub fn deinit(self: *InjectQueue) void {
        self.tokens.deinit(self.gpa);
    }
};

test "RAIDFLASH InjectQueue: push->drain FIFO, vacio costo 0, telemetria" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var q = InjectQueue.init(std.testing.io, a);
    defer q.deinit();

    try std.testing.expect(!q.hasPending());
    var drained: std.ArrayList(u32) = .empty;
    defer drained.deinit(a);
    try std.testing.expect(!q.drain(a, &drained)); // vacio: false, costo 0

    try q.push(&.{ 10, 11, 12 }, 0);
    try q.push(&.{13}, 2); // segunda inyeccion se acumula
    try std.testing.expect(q.hasPending());

    try std.testing.expect(q.drain(a, &drained));
    try std.testing.expectEqualSlices(u32, &.{ 10, 11, 12, 13 }, drained.items);
    try std.testing.expectEqual(@as(usize, 4), q.injected_total);
    try std.testing.expectEqual(@as(?usize, 2), q.last_from_lane);

    try std.testing.expect(!q.drain(a, &drained)); // ya vacio
}

test "RAIDFLASH InjectQueue: drainInto ABI matches forcedNext, dest allocator != queue gpa" {
    var arena_q = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_q.deinit();
    var arena_e = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_e.deinit();
    const q_gpa = arena_q.allocator();
    const e_gpa = arena_e.allocator();

    var q = InjectQueue.init(std.testing.io, q_gpa);
    defer q.deinit();
    try q.push(&.{ 7, 8 }, 1);

    const Drain = *const fn (*anyopaque, Allocator, *std.ArrayList(u32)) bool;
    const ctx: *anyopaque = &q;
    const dr: Drain = @as(*align(1) const Drain, @ptrCast(@alignCast(ctx))).*;
    var force: std.ArrayList(u32) = .empty;
    defer force.deinit(e_gpa);
    try std.testing.expect(dr(ctx, e_gpa, &force));
    try std.testing.expectEqualSlices(u32, &.{ 7, 8 }, force.items);
    try std.testing.expect(!q.hasPending());
    try std.testing.expect(!dr(ctx, e_gpa, &force));
}
