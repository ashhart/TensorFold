//! Recording-Metal proof that an off profiling scope leaves the encoder sequence untouched.
const std = @import("std");
const mtl = @import("metal");
const prof = @import("profile.zig");

fn emit(e: mtl.ComputeEncoder, pipe: u32, id: usize, rows: u32) void {
    e.setPipeline(pipe);
    e.setBuffer(.{ .id = id }, id * 128, 0);
    e.setValue(rows, 1);
    e.dispatchThreads(mtl.Size.of(rows, 1, 1), mtl.Size.of(32, 1, 1));
}

test "Inkling profile off leaves recording Metal dispatches unchanged and adds no wait" {
    var direct: mtl.Record = .{};
    const direct_encoder = mtl.ComputeEncoder{ .r = &direct };
    emit(direct_encoder, 41, 7, 3);
    emit(direct_encoder, 42, 9, 5);

    var scoped: mtl.Record = .{};
    var scope = prof.begin(null, mtl.ComputeEncoder{ .r = &scoped }, .attention, 0);
    var encoder = scope.encoder;
    emit(encoder, 41, 7, 3);
    try prof.transition(null, &scope, &encoder, .mlp, 0);
    emit(encoder, 42, 9, 5);
    try scope.end();
    scope.cancel();

    try std.testing.expectEqual(@as(usize, 2), scoped.n);
    try std.testing.expectEqualDeep(direct.passes[0..direct.n], scoped.passes[0..scoped.n]);
    try std.testing.expectEqual(@as(usize, 0), scoped.commits);
    try std.testing.expectEqual(@as(usize, 0), scoped.waits);
}

test {
    _ = @import("profile.zig");
}
