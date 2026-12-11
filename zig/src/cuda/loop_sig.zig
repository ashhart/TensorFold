//! Looped Qwen3.8 adapter-glue CUDA launch argument kinds in source order.
pub const Kind = enum { ptr, i32, f32 };
pub const Sig = struct { symbol: []const u8, params: []const Kind };
pub const down = Sig{ .symbol = "qwen35_loop_down", .params = &.{ .ptr, .ptr, .ptr, .ptr, .ptr, .ptr, .i32, .i32, .f32, .ptr } };
pub const entry = Sig{ .symbol = "qwen35_loop_entry", .params = &.{ .ptr, .ptr, .ptr, .ptr, .ptr, .ptr, .ptr, .ptr, .i32, .i32, .f32, .f32, .ptr } };
pub const mix = Sig{ .symbol = "qwen35_loop_mix", .params = &.{ .ptr, .ptr, .ptr, .ptr, .ptr, .i32, .i32, .ptr } };
pub const lora_down = Sig{ .symbol = "qwen35_loop_lora_down", .params = &.{ .ptr, .ptr, .ptr, .i32, .i32, .ptr } };
pub const lora_up = Sig{ .symbol = "qwen35_loop_lora_up", .params = &.{ .ptr, .ptr, .ptr, .i32, .i32, .i32, .i32, .ptr } };
pub const sum = Sig{ .symbol = "qwen35_loop_sum", .params = &.{ .ptr, .ptr, .ptr, .i32, .ptr } };
pub const all = [_]Sig{ down, entry, mix, lora_down, lora_up, sum };

/// Check a launch tuple's pointer and integer argument kinds at compile time.
pub fn check(comptime sig: Sig, comptime Args: type) void {
    const info = @typeInfo(Args);
    if (info != .@"struct") @compileError("loop arguments must be a tuple");
    const fields = info.@"struct".field_types;
    if (fields.len != sig.params.len) @compileError("wrong loop argument count: " ++ sig.symbol);
    inline for (fields, sig.params) |T, kind| {
        const actual: ?Kind = if (T == u64) .ptr else if (T == c_int) .i32 else if (T == f32) .f32 else null;
        if (actual == null or actual.? != kind) @compileError("wrong loop argument kind: " ++ sig.symbol);
    }
}

test "loop launch signatures" {
    const p: u64 = 0;
    const i: c_int = 0;
    const f: f32 = 0;
    check(down, @TypeOf(.{ p, p, p, p, p, p, i, i, f, p }));
    check(entry, @TypeOf(.{ p, p, p, p, p, p, p, p, i, i, f, f, p }));
    check(mix, @TypeOf(.{ p, p, p, p, p, i, i, p }));
    check(lora_down, @TypeOf(.{ p, p, p, i, i, p }));
    check(lora_up, @TypeOf(.{ p, p, p, i, i, i, i, p }));
    check(sum, @TypeOf(.{ p, p, p, i, p }));
}
