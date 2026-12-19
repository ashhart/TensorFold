//! The existing Qwen4 dense activation preserves both BF16 nodes for interleaved FITQ gate/up rows.
pub fn Activation(comptime C: type) type {
    return struct {
        const Self = @This();
        function: C.Function,

        pub fn call(self: *const Self, c: C.fitq.moe.Call) C.fitq.moe.Call {
            var out = c;
            out.act = .{ .ctx = self, .f = run };
            out.act_rot = null;
            out.softcap = null;
            return out;
        }

        fn run(ctx: *const anyopaque, stream: C.Stream, gu: u64, out: u64, rows: u32, width: u32) !void {
            const self: *const Self = @ptrCast(@alignCast(ctx));
            for (0..rows) |row| {
                var args: C.Args = .{};
                args.add(gu + row * width * 4);
                args.add(gu + row * width * 4 + width * 2);
                args.add(out + row * width * 2);
                args.add(@as(i32, @intCast(width)));
                args.add(@as(i32, 0));
                try C.launch.launch(self.function, .{
                    .grid = .{ .x = 1, .y = (width + 255) / 256 },
                    .block = .{ .x = 256 },
                }, stream, &args);
            }
        }
    };
}
