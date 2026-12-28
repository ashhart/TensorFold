//! Native equivalent of the paged FP8 _stream_rb2 specialization. Retain AOT for every other layout.
const std = @import("std");
const cuda = @import("cuda");
const aot = cuda.aot;

const required = [_]aot.Const{
    aot.ci("RATIO", 2),                           aot.ci("H", 32),                                 aot.ci("D", 128),       aot.ci("BP", 64),
    aot.cf("WS", @bitCast(@as(u32, 1043662067))), aot.cf("SCALE", @bitCast(@as(u32, 1035273459))), aot.ci("SPLIT", 16384), aot.ci("K", 512),
    aot.ci("CAP", 1024),                          aot.ci("PSH", 7),                                aot.ci("KFP8", 1),
};

fn value(args: []const aot.Arg, name: []const u8) ?aot.Arg.Value {
    for (args) |arg| if (std.mem.eql(u8, arg.name, name)) return arg.value;
    return null;
}

fn address(args: []const aot.Arg, name: []const u8, ty: []const u8, alignment: u64) ?u64 {
    const v = value(args, name) orelse return null;
    if (v != .ptr or !std.mem.eql(u8, v.ptr.ty, ty) or v.ptr.addr == 0 or v.ptr.addr % alignment != 0) return null;
    return v.ptr.addr;
}

const Grid = struct { rows: u32, splits: u32 };

fn pack(args: []const aot.Arg, constants: []const aot.Const, params: *cuda.Args) ?Grid {
    // Preserve the exact FP32 score constants. A rounded scale can move a nearly tied key across the cutoff.
    for (required) |r| {
        const got = for (constants) |c| {
            if (std.mem.eql(u8, c.name, r.name)) break c;
        } else return null;
        if (got.int != r.int or got.f32 != r.f32) return null;
    }
    const stride = value(args, "w_stride") orelse return null;
    const rows = value(args, "R") orelse return null;
    if (stride != .i32 or stride.i32 != 32 or rows != .i32 or rows.i32 <= 0) return null;
    // AOT may fold nsplit=1 into the signature. The CUDA entry always takes it as an explicit argument.
    const ns: i32 = if (value(args, "nsplit")) |n| blk: {
        if (args.len != 9 or constants.len != required.len or n != .i32 or n.i32 <= 0 or n.i32 > 65535) return null;
        break :blk n.i32;
    } else blk: {
        if (args.len != 8 or constants.len != required.len + 1) return null;
        for (constants) |c| if (std.mem.eql(u8, c.name, "nsplit") and c.int == 1) break :blk 1;
        return null;
    };
    params.add(address(args, "QI", "*bf16", 4) orelse return null);
    params.add(address(args, "W", "*fp32", 4) orelse return null);
    params.add(stride.i32);
    params.add(address(args, "IK", "*u8", 4) orelse return null);
    params.add(address(args, "POS", "*i32", 4) orelse return null);
    params.add(rows.i32);
    params.add(address(args, "BUF", "*i64", 8) orelse return null);
    params.add(ns);
    params.add(address(args, "PT", "*i32", 4) orelse return null);
    return .{ .rows = @intCast(rows.i32), .splits = @intCast(ns) };
}

pub fn launch(fun: cuda.Function, stream: cuda.Stream, args: []const aot.Arg, constants: []const aot.Const) !bool {
    var params: cuda.Args = .{};
    const g = pack(args, constants, &params) orelse return false;
    // Eight warps score eight rows against one decoded tile. Only the per-row merge consumes these lists.
    try cuda.launch.launch(fun, .{ .grid = .{ .x = (g.rows + 7) / 8, .y = g.splits }, .block = .{ .x = 256 } }, stream, &params);
    return true;
}

test "stream search accepts both split signatures and refuses incompatible AOT calls" {
    var args = [_]aot.Arg{
        aot.ptr("QI", "*bf16", 16), aot.ptr("W", "*fp32", 16),  aot.int("w_stride", 32),
        aot.ptr("IK", "*u8", 16),   aot.ptr("POS", "*i32", 16), aot.int("R", 9),
        aot.ptr("BUF", "*i64", 16), aot.ptr("PT", "*i32", 16),  aot.int("nsplit", 2),
    };
    const folded = required ++ [_]aot.Const{aot.ci("nsplit", 1)};
    const t = std.testing;
    var params: cuda.Args = .{};
    try t.expectEqual(Grid{ .rows = 9, .splits = 2 }, pack(&args, &required, &params).?);
    params = .{};
    try t.expectEqual(Grid{ .rows = 9, .splits = 1 }, pack(args[0..8], &folded, &params).?);
    try t.expect(pack(args[0..8], &required, &params) == null);
    var wrong = required;
    wrong[5] = aot.cf("SCALE", 0.1);
    try t.expect(pack(&args, &wrong, &params) == null);
    wrong = required;
    wrong[9] = aot.ci("PSH", 6);
    try t.expect(pack(&args, &wrong, &params) == null);
    params = .{};
    args[7] = aot.ptr("PT", "*i32", 0);
    try t.expect(pack(&args, &required, &params) == null);
}
