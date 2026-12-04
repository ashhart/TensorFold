//! The card's own tanh_fast, sigmoid and divisions by the softcaps
const std = @import("std");
const rig_ = @import("contract_rig.zig");
const model = @import("contract_inkling2_experts_model.zig");

/// `out[i]` = the card's `f(in[i])`; the buffers are the rig's scratch, so the case's inputs and outputs are untouched.
pub fn run(r: *rig_.Rig, f: model.Fn, in: []const f32, out: []f32) !void {
    if (in.len == 0) return;
    const name: [:0]const u8 = switch (f) {
        .tanh => "probe_tanh",
        .sigmoid => "probe_sigmoid",
        .div4 => "probe_div4",
        .div25 => "probe_div25",
    };
    var k = try r.dev.kernel(.experts_probe, name, .{ 16, 1, 1 });
    defer k.deinit();
    const x = try r.scratch(in.len * 4);
    const y = try r.scratch(in.len * 4);
    try r.put(x, std.mem.sliceAsBytes(in));
    try r.launch(k, .{ @intCast((in.len + 15) / 16), 1, 1 }, .{ x, y, @as(i32, @intCast(in.len)) });
    @memcpy(std.mem.sliceAsBytes(out), try r.bytes(y, in.len * 4));
}
