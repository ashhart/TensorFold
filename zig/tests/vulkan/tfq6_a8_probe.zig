//! Model-free AMD Vulkan TFP6 contract. Analyses the compiled native path without a checkpoint.
const std = @import("std");
const vk = @import("vulkan");
const op = vk.tfq6_a8;
const format = @import("tfq6_format");
const group = 128;
const edge = 1;
const timeout = 10 * std.time.ns_per_s;

pub fn main(init: std.process.Init) !u8 {
    const a = init.arena.allocator();
    const args = try init.minimal.args.toSlice(a);
    if (args.len != 2) {
        std.debug.print("usage: tf-vulkan-tfq6-probe SPIRV_DIRECTORY\n", .{});
        return 2;
    }
    const dir = args[1];
    const subgroup = try vk.tfq6_prepare_sg.fromProcess();
    var sh: op.Shaders = .{
        .prepare_bf16 = try shader(a, init.io, dir, "prep-bf16.spv"),
        .prepare_f32 = try shader(a, init.io, dir, "prep-f32.spv"),
        .project_bf16 = try shader(a, init.io, dir, "project-bf16.spv"),
        .project_f32 = try shader(a, init.io, dir, "project-f32.spv"),
    };
    if (subgroup) {
        sh.prepare_bf16_sg = try shader(a, init.io, dir, "prep-bf16-sg.spv");
        sh.prepare_f32_sg = try shader(a, init.io, dir, "prep-f32-sg.spv");
    }
    var control_su = sh;
    control_su.prepare_bf16 = try shader(a, init.io, dir, "prep-control.spv");
    // the omitted-su control exists only as a shared-tree image, so it must not be swapped for a subgroup prepare
    control_su.prepare_bf16_sg = null;
    control_su.prepare_f32_sg = null;
    var control_sv = sh;
    control_sv.project_f32 = try shader(a, init.io, dir, "project-control.spv");
    var rt = try vk.Runtime.open();
    defer rt.close();
    var d = try vk.Device.open(&rt, .{ .features = .{ .storage16 = true, .int16 = true } });
    defer d.close();
    if (d.properties.vendorID != 0x1002) return error.ExpectedAmdVulkanDevice;
    var cmd = try vk.Commands.init(&d);
    defer cmd.deinit();
    var staging = try vk.Buffer.init(&d, .staging, 64 << 10);
    defer staging.deinit();
    var kernels = try op.Ops.init(&d, sh);
    defer kernels.deinit();
    if (subgroup and kernels.prep_path != .subgroup) return error.SubgroupPrepareNotSelected;
    var omit_su = try op.Ops.init(&d, control_su);
    defer omit_su.deinit();
    var omit_sv = try op.Ops.init(&d, control_sv);
    defer omit_sv.deinit();
    for (7..13) |rate| {
        const bits: u32 = @intCast(rate);
        try fixture(init.gpa, &d, &cmd, staging, &kernels, bits, .bf16, .f32, .exact);
        try fixture(init.gpa, &d, &cmd, staging, &kernels, bits, .f32, .bf16, .exact);
    }
    try fixture(init.gpa, &d, &cmd, staging, &omit_su, 9, .bf16, .f32, .omit_su);
    try fixture(init.gpa, &d, &cmd, staging, &omit_sv, 9, .bf16, .f32, .omit_sv);
    std.debug.print("PASS AMD Vulkan TFP6 12/12 projection cells ({s} prepare), exact A8 scales/bytes, both calibration controls and buffer guards\n", .{@tagName(kernels.prep_path)});
    return 0;
}

fn shader(a: std.mem.Allocator, io: std.Io, dir: []const u8, name: []const u8) ![]align(4) const u8 {
    const path = try std.fs.path.join(a, &.{ dir, name });
    const file = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(1 << 20));
    const aligned = try a.alignedAlloc(u8, .@"4", file.len);
    @memcpy(aligned, file);
    return aligned;
}

fn bf16(value: f32) u16 {
    const u: u32 = @bitCast(value);
    return @truncate((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}

fn widen(value: u16) f32 {
    return @bitCast(@as(u32, value) << 16);
}

fn transform(values: *[group]f32) void {
    for ([_]usize{ 4, 8, 16, 32, 64, 1, 2 }) |bit| {
        for (0..group) |i| {
            if (i & bit != 0) continue;
            const a = values[i];
            const b = values[i + bit];
            values[i] = a + b;
            values[i + bit] = a - b;
        }
    }
    for (values) |*x| x.* *= 0.08838834764831845;
}

fn hostProjection(x: [group]i8, sc: f32, words: []const u32, rate: u32, sv: [group + 2]u16) ![group]f32 {
    const spec = try format.rateSpec(rate);
    var dot: [group]i32 = @splat(0);
    var tile: [256]i8 = undefined;
    for (0..8) |tc| {
        for (0..8) |tr| {
            const off = (tc * 8 + tr) * spec.w_tot;
            try format.decodeTileI8(words[off..][0..spec.w_tot], rate, &tile, null);
            for (0..16) |r| {
                for (0..16) |c| dot[tr * 16 + r] += @as(i32, tile[r * 16 + c]) * x[tc * 16 + c];
            }
        }
    }
    const scale = sc * (0.0625 * spec.unitF32());
    var out: [group]f32 = undefined;
    for (&out, dot) |*v, i| v.* = @mulAdd(f32, @as(f32, @floatFromInt(i)), scale, 0.0);
    transform(&out);
    for (&out, sv[edge..][0..group]) |*v, half| v.* *= @as(f32, @floatCast(@as(f16, @bitCast(half))));
    return out;
}

fn uploaded(d: *const vk.Device, cmd: *vk.Commands, staging: vk.Buffer, data: []const u8) !vk.Buffer {
    var b = try vk.Buffer.init(d, .device, data.len);
    errdefer b.deinit();
    try vk.orExit(vk.upload(cmd, b, 0, staging, data, timeout));
    return b;
}

const Control = enum { exact, omit_su, omit_sv };

fn fixture(a: std.mem.Allocator, d: *const vk.Device, cmd: *vk.Commands, staging: vk.Buffer, kernels: *op.Ops, rate: u32, input_kind: op.Kind, out_kind: op.Kind, ctrl: Control) !void {
    var in16: [group + 2]u16 = @splat(0xa5a5);
    var in32: [group + 2]f32 = @splat(0);
    var su: [group + 2]u16 = @splat(0xa5a5);
    var sv: [group + 2]u16 = @splat(0xa5a5);
    var rotated: [group]f32 = undefined;
    const f = [_]f16{ 0.5, 2, 0.125, 1, 0.75, 4, 0.25 };
    for (0..group) |i| {
        const sample: f32 = @floatFromInt(@as(i32, @intCast(i * 17 % 197)) - 98);
        in16[edge + i] = bf16(sample / 7.0);
        in32[edge + i] = widen(in16[edge + i]);
        su[edge + i] = @bitCast(f[(i * 3) % f.len]);
        sv[edge + i] = @bitCast(f[(i * 5) % f.len]);
        rotated[i] = if (i < group - 1) in32[edge + i] * @as(f32, @floatCast(f[(i * 3) % f.len])) else 0.0;
    }
    transform(&rotated);
    var amax: f32 = 0;
    for (rotated) |x| amax = @max(amax, @abs(x));
    const sc = amax / 127.0;
    const inv = 1.0 / sc;
    var q: [group]i8 = undefined;
    for (&q, rotated) |*byte, x| {
        const scaled: f32 = x * inv;
        byte.* = @intFromFloat(std.math.clamp(format.rintF64(@floatCast(scaled)), -127, 127));
    }
    const weight_count: usize = @intCast(try format.tensorU32Words(group, group, rate));
    const words = try a.alloc(u32, weight_count);
    defer a.free(words);
    var rng: u32 = 0x9af42979;
    for (words) |*word| {
        rng = rng *% 1664525 +% 1013904223;
        word.* = rng ^ (rng >> 29);
    }
    const expect = try hostProjection(q, sc, words, rate, sv);

    const input_data: []const u8 = if (input_kind == .bf16) std.mem.asBytes(&in16) else std.mem.asBytes(&in32);
    var inputs = try uploaded(d, cmd, staging, input_data);
    defer inputs.deinit();
    var bufs = try uploaded(d, cmd, staging, std.mem.asBytes(&su));
    defer bufs.deinit();
    var bufv = try uploaded(d, cmd, staging, std.mem.asBytes(&sv));
    defer bufv.deinit();
    var w = try uploaded(d, cmd, staging, std.mem.sliceAsBytes(words));
    defer w.deinit();
    const w_scale = [_]u16{ 0xa5a5, @bitCast(@as(f16, 0.0625)) };
    var ws = try uploaded(d, cmd, staging, std.mem.asBytes(&w_scale));
    defer ws.deinit();
    var qbuf = try vk.Buffer.init(d, .device, group);
    defer qbuf.deinit();
    var scbuf = try vk.Buffer.init(d, .device, 4);
    defer scbuf.deinit();
    const out_elem: u64 = if (out_kind == .bf16) 2 else 4;
    var out = try vk.Buffer.init(d, .device, (group + 2) * out_elem);
    defer out.deinit();
    try vk.orExit(vk.fill(cmd, out, 0, out.len, 0xa5a5a5a5, timeout));

    try vk.orExit(kernels.prepare(cmd, .{
        .rows = 1,
        .cols = group,
        .original_cols = group - 1,
        .stride = group,
        .tensor_flags = 11,
    }, .{
        .input = .{ .buffer = &inputs, .byte_offset = if (input_kind == .bf16) 2 else 4 },
        .su = .{ .buffer = &bufs, .byte_offset = 2 },
        .quant = .{ .buffer = &qbuf },
        .scales = .{ .buffer = &scbuf },
    }, input_kind, timeout));
    try vk.orExit(kernels.project(cmd, .{
        .rows = 1,
        .cols = group,
        .out_cols = group,
        .original_out_cols = group - 3,
        .out_stride = group,
        .rate_x2 = rate,
        .tensor_flags = 11,
    }, .{
        .weights = .{ .buffer = &w },
        .weight_scales = .{ .buffer = &ws, .byte_offset = 2 },
        .sv = .{ .buffer = &bufv, .byte_offset = 2 },
        .quant = .{ .buffer = &qbuf },
        .quant_scales = .{ .buffer = &scbuf },
        .output = .{ .buffer = &out, .byte_offset = out_elem },
    }, out_kind, timeout));

    var actual_q: [group]i8 = undefined;
    var actual_scale: f32 = 0;
    try vk.orExit(vk.download(cmd, qbuf, 0, staging, std.mem.asBytes(&actual_q), timeout));
    try vk.orExit(vk.download(cmd, scbuf, 0, staging, std.mem.asBytes(&actual_scale), timeout));
    const activation_exact = std.mem.eql(i8, &actual_q, &q) and @as(u32, @bitCast(actual_scale)) == @as(u32, @bitCast(sc));

    var observed: [(group + 2) * 4]u8 = undefined;
    try vk.orExit(vk.download(cmd, out, 0, staging, observed[0..@intCast(out.len)], timeout));
    var output_exact = true;
    const elem: usize = @intCast(out_elem);
    for (0..group + 2) |i| {
        const bytes = observed[i * elem ..][0..elem];
        if (i < edge or i >= group - 3 + edge) {
            for (bytes) |byte| if (byte != 0xa5) return error.VulkanTfq6GuardMismatch;
            continue;
        }
        const y = expect[i - edge];
        const same = if (out_kind == .bf16)
            std.mem.readInt(u16, bytes[0..2], .little) == bf16(y)
        else
            std.mem.readInt(u32, bytes[0..4], .little) == @as(u32, @bitCast(y));
        output_exact = output_exact and same;
    }
    switch (ctrl) {
        .exact => if (!activation_exact or !output_exact) {
            std.debug.print("FAIL Vulkan TFP6 rate={d} source={s} output={s} activation={} projection={}\n", .{
                rate, @tagName(input_kind), @tagName(out_kind), activation_exact, output_exact,
            });
            return error.VulkanTfq6Parity;
        },
        .omit_su => if (activation_exact or output_exact) return error.VulkanTfq6SuControl,
        .omit_sv => if (!activation_exact or output_exact) return error.VulkanTfq6SvControl,
    }
}
