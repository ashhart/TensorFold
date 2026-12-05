//! Qwen4-only BF16 one-row TFQ dispatch. Multi-row requests keep the shared A8 launcher.
const std = @import("std");
const environment = @import("sys").environment;
pub const setting = "TF_QWEN4_CUDA_MOE_DECODE";
pub fn enabled() !bool {
    return try environment.read(u8, setting, 1) != 0;
}
pub fn covers(rows: usize, batched: bool) bool {
    return rows == 1 and !batched;
}
pub fn supports(l: anytype, slots: u32) bool {
    return l.dims != 0 and l.inter != 0 and l.dims % 128 == 0 and l.inter % 128 == 0 and
        l.experts != 0 and slots != 0 and slots <= 8 and l.prefers_a8 and l.has_gate;
}
/// A load-time choice for both expert groups; requests never select direct from row count alone.
pub const Plan = struct {
    top: u32 = 0,
    direct: bool = false,
    pub fn load(routed: anytype, shared: anytype, top: u32, requested: bool) Plan {
        return .{ .top = top, .direct = requested and supports(routed, top) and supports(shared, 1) };
    }
    pub fn useDirect(p: Plan, rows: usize) bool {
        return covers(rows, !p.direct);
    }
};
pub fn Kernels(comptime C: type) type {
    return struct {
        const Self = @This();
        module: C.Module,
        gu: C.Function,
        down: C.Function,
        pub fn load(d: *const C.Driver, image: []const u8) !Self {
            var m = try C.Module.load(d, image);
            errdefer m.unload();
            return .{ .module = m, .gu = try m.function("q4_moe_decode_gu"), .down = try m.function("q4_moe_decode_down") };
        }
        // The owning Qwen4 GPU drains its stream before releasing any expert module or allocation.
        pub fn deinit(self: *Self) void {
            self.module.unload();
        }
        pub fn encode(self: *const Self, stream: C.Stream, l: C.tfq6.MoeLayer, x: u64, picks: u64, act: u64, out: u64, slots: u32) !void {
            if (!supports(l, slots)) return error.Qwen4MoeDecodeShape;
            if (stream.d != self.module.d) return error.Qwen4DeviceContext;
            try dispatch(C, self.gu, stream, l, x, picks, act, slots, l.inter);
            try dispatch(C, self.down, stream, l, act, picks, out, slots, l.dims);
        }
    };
}
fn dispatch(comptime C: type, f: C.Function, stream: C.Stream, l: C.tfq6.MoeLayer, x: u64, picks: u64, out: u64, slots: u32, width: u32) !void {
    var args: C.Args = .{};
    inline for (.{ l.words, l.scales, l.su_sv, l.metas, x, picks, out }) |v| args.add(v);
    inline for (.{ l.dims, l.inter, l.experts }) |v| args.add(v);
    try C.launch.launch(f, .{ .grid = .{ .x = slots, .y = width / 128 }, .block = .{ .x = 256 } }, stream, &args);
}
test "Qwen4 MoE decode: only one row selects the exact direct-slot route" {
    for ([_]usize{ 0, 1, 2, 4, 16, 128 }) |rows| {
        try std.testing.expectEqual(rows == 1, covers(rows, false));
        try std.testing.expect(!covers(rows, true));
    }
}
