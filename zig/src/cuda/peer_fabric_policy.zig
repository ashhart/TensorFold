//! Strict verification is mandatory; a host override disables NCCL P2P before communicator creation.
const sys = @import("sys");
pub fn forceHost() !bool {
    return sys.environment.read(bool, "TF_CUDA_PEER_FORCE_HOST", false);
}
/// A switchless ring of one-GPU nodes reaches no rank past a neighbour point to point: admit on collective echoes.
pub fn ringOnly() !bool {
    return sys.environment.read(bool, "TF_CUDA_PEER_RING", false);
}
pub fn timeoutMs() !u64 {
    return sys.environment.read(u64, "TF_CUDA_PEER_TIMEOUT_MS", 120_000);
}
const Setting = struct { name: [:0]const u8, value: [:0]const u8 };
const host_policy = [_]Setting{
    .{ .name = "NCCL_P2P_DISABLE", .value = "1" },
    .{ .name = "NCCL_NET", .value = "Socket" },
    .{ .name = "NCCL_NVLS_ENABLE", .value = "0" },
    .{ .name = "NCCL_COLLNET_ENABLE", .value = "0" },
    .{ .name = "NCCL_MNNVL_ENABLE", .value = "0" },
};
fn apply(comptime setter: anytype) !void {
    for (host_policy) |entry| if (setter(entry.name.ptr, entry.value.ptr, 1) != 0) return error.PeerFabricHostPolicy;
}
pub fn prepare() !void {
    if (try forceHost()) try apply(sys.env.setenv);
}
test "peer fabric device: host policy disables direct, network and collective peer transports" {
    const std = @import("std");
    const Fake = struct {
        var count: usize = 0;
        var refuse: ?usize = null;
        fn set(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int {
            const row = host_policy[count];
            std.debug.assert(std.mem.eql(u8, std.mem.span(name), row.name) and std.mem.eql(u8, std.mem.span(value), row.value) and overwrite == 1);
            count += 1;
            return if (refuse == count) 1 else 0;
        }
    };
    try apply(Fake.set);
    try std.testing.expectEqual(host_policy.len, Fake.count);
    Fake.count = 0;
    Fake.refuse = 3;
    try std.testing.expectError(error.PeerFabricHostPolicy, apply(Fake.set));
    try std.testing.expectEqual(@as(usize, 3), Fake.count);
}
