const cuda = @import("cuda");
export fn peerFabricCompile(d: *const cuda.Driver, lib: *const cuda.nccl.Library, comm: cuda.nccl.Comm, rank: usize, world: usize) void {
    _ = cuda.peer_fabric_nccl.verify(d, lib, comm, rank, world) catch {};
}

export fn peerFabricGroupCompile(d: *const cuda.Driver, group: *cuda.tp_group.Group) void {
    group.verifyWire(d) catch {};
}

fn peerFabricLinksCompile(session: *@import("tp").Session, d: *const cuda.Driver, config: *const @import("tp").Config) callconv(.c) void {
    session.open(d, config.*, &.{}) catch {};
}

comptime {
    // tp's sessions use Linux sockets, shared memory and verbs (zig/build/tp.zig); Windows has no session to verify.
    if (@import("builtin").os.tag != .windows) @export(&peerFabricLinksCompile, .{ .name = "peerFabricLinksCompile" });
}
