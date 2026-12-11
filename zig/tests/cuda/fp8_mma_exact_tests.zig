//! The old FP8 instruction against both production unit-scale wrappers, raw bits after 1, 2 and 4 chained calls.
const std = @import("std");
const cuda = @import("cuda");
const check = @import("check.zig");
const cases = @import("fp8_mma_cases.zig");
const dump = @import("byte_dump.zig");
const image align(8) = @embedFile("fatbin_fp8_mma_exact").*;
const guard = 16;
const poison = 0xa5;

fn guarded(gpu: check.Gpu, bytes: usize) ![]u8 {
    const out = try gpu.gpa.alloc(u8, bytes + guard * 2);
    @memset(out, poison);
    return out;
}

fn payload(raw: []const u8) ![]const u8 {
    for (raw[0..guard]) |v| if (v != poison) return error.MmaGuardChanged;
    for (raw[raw.len - guard ..]) |v| if (v != poison) return error.MmaGuardChanged;
    return raw[guard .. raw.len - guard];
}

fn compare(got: []align(1) const u32, want: []align(1) const u32, label: []const u8) !void {
    cases.same(got, want) catch |err| {
        var changed: usize = 0;
        for (got, want, 0..) |a, b, i| if (a != b) {
            if (changed == 0) std.debug.print("RESULT fp8-mma-exact {s}: first word {d}, got {x:0>8}, old {x:0>8}\n", .{ label, i, a, b });
            changed += 1;
        };
        std.debug.print("RESULT fp8-mma-exact {s}: {d}/{d} differing u32 words\n", .{ label, changed, want.len });
        return err;
    };
}

fn exercise(gpu: check.Gpu, plant: bool) !void {
    const sm = try gpu.ctx.capability();
    if (image.len == 0) return error.BuiltWithoutFp8MmaExactImage;
    var module = try cuda.Module.load(gpu.d, &image);
    defer module.unload();
    const function = try module.function("tf_fp8_mma_exact");
    const input = try gpu.gpa.alloc(cases.Fragment, cases.count * cases.lanes);
    defer gpu.gpa.free(input);
    cases.fill(input);
    const input_bytes = std.mem.sliceAsBytes(input);
    var device_input = try cuda.DeviceBuffer.fromHost(gpu.d, input_bytes);
    defer device_input.free();
    const words = cases.stages * cases.count * cases.lanes * 4;
    const initial = try guarded(gpu, 3 * words * 4);
    defer gpu.gpa.free(initial);
    var output = try cuda.DeviceBuffer.fromHost(gpu.d, initial);
    defer output.free();
    const initial_echo = try guarded(gpu, input_bytes.len);
    defer gpu.gpa.free(initial_echo);
    var echo = try cuda.DeviceBuffer.fromHost(gpu.d, initial_echo);
    defer echo.free();
    const zero: [4]u32 = @splat(0);
    var info = try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(&zero));
    defer info.free();
    var stream = try cuda.Stream.init(gpu.d, false);
    defer stream.deinit();
    var first: ?[]u8 = null;
    defer if (first) |bytes| gpu.gpa.free(bytes);
    for (0..if (plant) @as(usize, 1) else 5) |repeat| {
        try output.upload(0, initial);
        try echo.upload(0, initial_echo);
        try info.upload(0, std.mem.sliceAsBytes(&zero));
        var args: cuda.Args = .{};
        for ([_]u64{ device_input.ptr, echo.ptr + guard, output.ptr + guard, info.ptr }) |p| args.add(p);
        args.add(@as(c_int, cases.count));
        args.add(@as(c_int, @intFromBool(plant)));
        try cuda.launch.launch(function, .{ .grid = .{ .x = (cases.count + 3) / 4 }, .block = .{ .x = 128 } }, stream, &args);
        try stream.synchronize();
        const raw_info = try check.download(gpu, info);
        defer gpu.gpa.free(raw_info);
        const meta = std.mem.bytesAsSlice(u32, raw_info);
        if (meta[0] != (0x59880000 | sm * 10)) return error.UnqualifiedMmaImage;
        if (meta[1] != cases.count or meta[2] != 128 or meta[3] != @intFromBool(plant)) return error.MmaProbeIncomplete;
        const echoed = try check.download(gpu, echo);
        defer gpu.gpa.free(echoed);
        try check.sameBytes("fp8-mma-exact GPU operand/accumulator echo", try payload(echoed), input_bytes);
        const unchanged = try check.download(gpu, device_input);
        defer gpu.gpa.free(unchanged);
        try check.sameBytes("fp8-mma-exact unchanged input", unchanged, input_bytes);
        const raw = try check.download(gpu, output);
        defer gpu.gpa.free(raw);
        const data = try payload(raw);
        const bits = std.mem.bytesAsSlice(u32, data);
        const old = bits[0..words];
        const ck = bits[words .. 2 * words];
        const tfq5 = bits[2 * words .. 3 * words];
        try dump.output(gpu.gpa, "fp8-mma-exact", if (plant) "planted" else "positive", "u32-results", &.{ 3, cases.stages, cases.count, cases.lanes, 4 }, .u32, .{ .seed = cases.seed, .sm = sm, .repeat = repeat, .chains = [3]u32{ 1, 2, 4 } }, data);
        if (plant) {
            if ((ck[0] ^ old[0]) != 1) return error.BadPlantedMmaControl;
            cases.same(ck[1..], old[1..]) catch return error.BadPlantedMmaControl;
            cases.same(tfq5, old) catch return error.BadPlantedMmaControl;
        }
        try compare(ck, old, "CK wrapper");
        try compare(tfq5, old, "TFQ5 wrapper");
        if (first) |bytes| try check.sameBytes("fp8-mma-exact repeat", data, bytes) else first = try gpu.gpa.dupe(u8, data);
    }
    check.pass("fp8-mma-exact: {d} cases, {d} u32 comparisons per repeat, five identical repeats; 1/2/4 MMAs, both wrappers, zero differing bits", .{ cases.count, words * 2 });
}

pub fn run(gpu: check.Gpu) !void {
    const sm = try gpu.ctx.capability();
    if (!cases.eligible(sm)) {
        std.debug.print("SKIP fp8-mma-exact: sm_{d}; needs sm_120a or sm_121a\n", .{sm});
        return;
    }
    try exercise(gpu, false);
    exercise(gpu, true) catch |err| {
        if (err != error.MmaBitsDiffer) return err;
        check.pass("fp8-mma-exact planted control: exactly one CK output bit differs and the normal comparison rejects it", .{});
        return;
    };
    return error.MmaPlantedControlPassed;
}

pub fn command(gpu: check.Gpu, rest: []const [:0]const u8) !void {
    if (rest.len == 0) return run(gpu);
    if (rest.len != 1 or !std.mem.eql(u8, rest[0], "--plant-bit")) return error.Fp8MmaExactArguments;
    const sm = try gpu.ctx.capability();
    if (!cases.eligible(sm)) {
        std.debug.print("SKIP fp8-mma-exact --plant-bit: sm_{d}; needs sm_120a or sm_121a\n", .{sm});
        return;
    }
    try exercise(gpu, true);
    return error.MmaPlantedControlPassed;
}
