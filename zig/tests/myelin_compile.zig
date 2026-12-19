//! Every Myelin declaration and the Qwen3.8-27B files it hooks, analysed for the target (build-myelin).
const std = @import("std");
const tf = @import("tensorfold");

/// refAllDecls, also into the structs, unions and enums a file declares (not into what it imports).
fn refAll(comptime T: type) void {
    inline for (comptime std.meta.declarations(T)) |name| {
        _ = &@field(T, name);
        const v = @field(T, name);
        if (@TypeOf(v) == type and comptime std.mem.startsWith(u8, @typeName(v), @typeName(T) ++ ".")) switch (@typeInfo(v)) {
            .@"struct", .@"union", .@"enum" => refAll(v),
            else => {},
        };
    }
}

test {
    inline for (@typeInfo(tf.myelin).@"struct".decl_names) |name| {
        const v = @field(tf.myelin, name);
        if (@TypeOf(v) == type and @typeInfo(v) == .@"struct") refAll(v);
    }
    const q = tf.qwen27;
    const nm = @import("native_myelin");
    inline for (.{ q.quant_gpu, q.gdn, q.attention, q.decode_round, q.moe_gpu, q.myelin_open, nm.day0_metal, nm.qwen27_myelin, tf.lane_projection }) |m| refAll(m);
}
