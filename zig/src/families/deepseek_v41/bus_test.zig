const std = @import("std");
const t = std.testing;
const cuda = @import("cuda");
const dk = @import("dsv41_kernels");
const Fake = struct {
    var grid: u32 = 0;
    var threads: u32 = 0;
    const sizes = [_]usize{ 8, 4, 4, 8, 8 };
    var words: [5]u64 = undefined;
    const P = ?[*]?*anyopaque;
    const S = cuda.abi.Stream;
    fn launch(_: cuda.abi.Function, x: u32, _: u32, _: u32, bx: u32, _: u32, _: u32, _: u32, _: S, p: P, _: P) callconv(.c) cuda.abi.Result {
        grid = x;
        threads = bx;
        for (sizes, 0..) |size, i| {
            const at: [*]const u8 = @ptrCast(p.?[i].?);
            words[i] = 0;
            @memcpy(std.mem.asBytes(&words[i])[0..size], at[0..size]);
        }
        return cuda.abi.success;
    }
};

test "bus: the fill launch is one block a piece, its arguments in the kernel's order" {
    var driver: cuda.Driver = undefined;
    driver.api.cuLaunchKernel = Fake.launch;
    var f: dk.ops.Functions = undefined;
    f.bus_fill = .{ .d = &driver, .handle = @ptrFromInt(1) };
    const o: dk.ops.Ops = .{ .f = &f, .s = .{ .d = &driver, .handle = null } };
    try o.busFill(0x1000, 34, 8, 32768, 12_000, 218);
    try t.expectEqual([2]u32{ 8, 32 }, [2]u32{ Fake.grid, Fake.threads });
    try t.expectEqualSlices(u64, &.{ 0x1000, 34, 32768, 12_000, 218 }, &Fake.words);
    try t.expectError(error.Unsupported, o.busFill(0x1000, 34, 0, 32768, 0, 218));
    try t.expectError(error.Unsupported, o.busFill(0x1000, 34, 65, 32768, 0, 218));
    try t.expectError(error.Unsupported, o.busFill(0x1000, 34, 8, 100, 0, 218));
    f.bus_fill = null;
    try t.expectError(error.Unsupported, o.busFill(0x1000, 34, 8, 32768, 0, 218));
}
