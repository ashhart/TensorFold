const cuda = @import("cuda");
export fn peerFabricCompile(d: *const cuda.Driver, lib: *const cuda.nccl.Library, comm: cuda.nccl.Comm, rank: usize, world: usize) void {
    _ = cuda.peer_fabric_nccl.verify(d, lib, comm, rank, world) catch {};
}

export fn peerFabricLinksCompile(d: *const cuda.Driver, group: *cuda.tp_group.Group, session: *@import("tp").Session, config: *const @import("tp").Config) void {
    group.verifyWire(d) catch {};
    session.open(d, config.*, &.{}) catch {};
}
