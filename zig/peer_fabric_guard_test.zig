const std = @import("std");
fn gated(source: []const u8, creation: []const u8, gate: []const u8, ready: []const u8) bool {
    const made = std.mem.indexOf(u8, source, creation) orelse return false;
    const checked = std.mem.indexOfPos(u8, source, made + creation.len, gate) orelse return false;
    const admitted = std.mem.indexOfPos(u8, source, made + creation.len, ready) orelse return false;
    return checked < admitted;
}
const Owners = struct { text: []const u8, creation: []const u8, gate: []const u8, ready: []const u8 };
const owners = [_]Owners{
    .{ .text = @embedFile("src/cuda/tp_group.zig"), .creation = "ncclCommInitRank(&comm", .gate = "peer_fabric_nccl.zig\").verify(", .ready = "return .{ .lib = lib" },
    .{ .text = @embedFile("src/fabric/tp/nccl.zig"), .creation = "ncclCommInitRank(&comm", .gate = "peer_fabric_nccl.verify(", .ready = "var scratch" },
    .{ .text = @embedFile("src/cuda/startup_log.zig"), .creation = "const comm = try initWith(", .gate = "peer_fabric_nccl.zig\").verify(", .ready = "return comm;" },
    .{ .text = @embedFile("src/families/glm/cuda_rank_meet.zig"), .creation = "ncclCommInitRank(&comm", .gate = "peer_fabric_nccl.verify(", .ready = "return comm;" },
    .{ .text = @embedFile("src/families/minimax_m3/cuda_native.zig"), .creation = "ncclCommInitRank(&comm", .gate = "peer_fabric_nccl.verify(", .ready = "own.lib = lib;" },
    .{ .text = @embedFile("src/families/minimax_m3/cuda_dump_main.zig"), .creation = "ncclCommInitRank(&comm", .gate = "peer_fabric_nccl.verify(", .ready = "const c = try mm3.config" },
    .{ .text = @embedFile("src/families/flashnext/cuda_rank_engine.zig"), .creation = "pub fn afterLoad(", .gate = "peer_fabric_nccl.verify(", .ready = "s.benchmark_group = try" },
};
test "peer fabric admission: every CUDA communicator owner verifies before handing off" {
    for (owners) |o| try std.testing.expect(gated(o.text, o.creation, o.gate, o.ready));
}
test "peer fabric admission: planted missing or late gates cannot certify an owner" {
    for (owners) |o| {
        try std.testing.expect(!gated(o.text, o.creation, "planted absent verifier", o.ready));
        try std.testing.expect(!gated(o.text, o.creation, o.ready, o.gate));
    }
}
test "peer fabric admission: IPC and selected custom links require the return-leg verifier" {
    try std.testing.expect(std.mem.count(u8, @embedFile("src/fabric/tp/mailbox.zig"), "mailbox_peer_probe.zig\").verify(") == 2);
    try std.testing.expect(std.mem.indexOf(u8, @embedFile("src/cuda/tp_group.zig"), "if (g.fast != null) try g.verifyWire(d);") != null);
    try std.testing.expect(std.mem.indexOf(u8, @embedFile("src/families/glm/cuda_roce_multi.zig"), "try g.verifyWire(d);") != null);
    try std.testing.expect(std.mem.indexOf(u8, @embedFile("src/families/flashnext/cuda_collective.zig"), "peer_fabric_roce.verify(") != null);
    for ([_][]const u8{ @embedFile("src/fabric/tp/tp.zig"), @embedFile("src/fabric/tp/roce_multi_session.zig") }) |source|
        try std.testing.expect(std.mem.indexOf(u8, source, "peer_probe.zig\").verify(s, d);") != null);
}
