//! Unit tests for RAIDFLASH lanes internals: ForceHub, LiveJobs, markers, capGrant, closeSentence.
const std = @import("std");
const inject_queue = @import("inject_queue.zig");
const raidflash = @import("raidflash.zig");
const lanes = @import("raidflash_lanes.zig");
const occupancy = @import("engine_api").occupancy;
const ForceHub = lanes.ForceHub;
const LiveJobs = lanes.LiveJobs;
const encodeBytes = raidflash.encodeBytes;
const isInjectRoute = lanes.isInjectRoute;
const stripMarkers = lanes.stripMarkers;
const closeSentence = lanes.closeSentence;
const capGrant = raidflash.capGrant;
test "RAIDFLASH ForceHub: publish inyecta en vivas y salta las ya cerradas" {
    const a = std.testing.allocator;
    var dummy: u8 = 0;
    var hub = try ForceHub.init(std.testing.io, a, 3, encodeBytes, @ptrCast(&dummy));
    defer hub.deinit();

    hub.publish(0, "alpha");
    try std.testing.expect(!hub.queues[0].hasPending());
    try std.testing.expect(hub.queues[1].hasPending());
    try std.testing.expect(hub.queues[2].hasPending());
    const st0 = hub.stats();
    try std.testing.expectEqual(@as(usize, 1), st0.digests_injected);
    try std.testing.expect(st0.tokens_forced > 0);

    var drained: std.ArrayList(u32) = .empty;
    defer drained.deinit(a);
    try std.testing.expect(hub.queues[1].drain(a, &drained));
    try std.testing.expect(std.mem.indexOf(u32, drained.items, &[_]u32{ 'a', 'l', 'p', 'h', 'a' }) != null);
    try std.testing.expect(hub.queues[2].drain(a, &drained));

    hub.publish(2, "beta");
    try std.testing.expect(hub.queues[1].hasPending());
    try std.testing.expect(!hub.queues[0].hasPending());
    try std.testing.expect(!hub.queues[2].hasPending());

    hub.publish(1, "gamma");
    try std.testing.expect(!hub.queues[0].hasPending());
    try std.testing.expect(!hub.queues[2].hasPending());
    const st1 = hub.stats();
    try std.testing.expectEqual(@as(usize, 3), st1.digests_injected);
}

test "RAIDFLASH LiveJobs: push a lane viva, NotFound si el job ya no esta" {
    const a = std.testing.allocator;
    var live: LiveJobs = .{};
    live.attach(std.testing.io, a);
    defer live.items.deinit(a);
    const qs = try a.alloc(inject_queue.InjectQueue, 2);
    defer a.free(qs);
    for (qs) |*q| q.* = inject_queue.InjectQueue.init(std.testing.io, a);
    defer for (qs) |*q| q.deinit();

    live.register(42, qs);
    defer live.unregister(42);
    try std.testing.expectEqual(@as(usize, 2), try live.push(42, 1, &.{ 9, 8 }));
    try std.testing.expect(qs[1].hasPending());
    try std.testing.expect(!qs[0].hasPending());
    try std.testing.expectError(error.NotFound, live.push(99, 0, &.{1}));
    try std.testing.expectError(error.NotFound, live.push(42, 9, &.{1}));
    live.unregister(42);
    try std.testing.expectError(error.NotFound, live.push(42, 1, &.{1}));
}

test "RAIDFLASH isInjectRoute: complete no, inject si" {
    try std.testing.expect(isInjectRoute("/v1/raidflash/inject"));
    try std.testing.expect(isInjectRoute("/raidflash/inject"));
    try std.testing.expect(!isInjectRoute("/v1/raidflash/complete"));
    try std.testing.expect(!isInjectRoute("/v1/chat/completions"));
}

test "RAIDFLASH stripMarkers: quita bloques <<...>> y corta sin cierre (anti-eco)" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    try std.testing.expectEqualStrings("hola mundo", stripMarkers(a, "hola mundo"));
    try std.testing.expectEqualStrings("antes  despues", stripMarkers(a, "antes <<1/4 Sol>> despues"));
    try std.testing.expectEqualStrings("", stripMarkers(a, "<<2/4 todo el texto>>"));
    try std.testing.expectEqualStrings("dos ", stripMarkers(a, "dos <<3/4 sin cierre"));
}

test "RAIDFLASH capGrant: el switcher no concede mas asientos que los pedidos (multi-usuario)" {
    try std.testing.expectEqual(@as(u32, 4), capGrant(8, 4)); // pidio 4 de 8 libres -> 4 (deja 4 a otro)
    try std.testing.expectEqual(@as(u32, 8), capGrant(8, 0)); // sin tope explicito -> lo que reparte splitLanes
    try std.testing.expectEqual(@as(u32, 1), capGrant(1, 2)); // ya repartido < want -> no agranda
    try std.testing.expectEqual(@as(u32, 4), capGrant(occupancy.splitLanes(1, 8, 8)[0], 4));
}

test "RAIDFLASH closeSentence: cierra la frase cuando la lane queda cortada" {
    try std.testing.expectEqualStrings("Hola mundo.", closeSentence("Hola mundo."));
    try std.testing.expectEqualStrings("Fin", closeSentence("Fin"));
    try std.testing.expectEqualStrings("Esto es una frase.", closeSentence("Esto es una frase. Otra a medias por cor"));
    try std.testing.expectEqualStrings("linea uno", closeSentence("linea uno\nlinea dos"));
    try std.testing.expectEqualStrings("cita »", closeSentence("cita » resto cortado"));
}
