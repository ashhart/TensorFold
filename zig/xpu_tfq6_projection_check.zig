//! Compare a packed TFQ6 expert projection from BF16 input with an independent host matvec.
const std = @import("std");
const ze = @import("ze");
const format = @import("src/core/tfq6_format.zig");
const layout = @import("src/core/tfq6_moe_layout.zig");

const Meta = *align(1) const format.Tfp6TensorMeta;
const max_width = 2048;
const Fault = enum { none, activation_code, input_calibration, output_calibration };

fn half(bits: u16) f32 {
    return @floatCast(@as(f16, @bitCast(bits)));
}

fn transform(v: *[128]f32) void {
    for ([_]usize{ 4, 8, 16, 32, 64, 1, 2 }) |axis| {
        for (0..128) |i| if (i & axis == 0) {
            const a = v[i];
            const b = v[i + axis];
            v[i] = a + b;
            v[i + axis] = a - b;
        };
    }
    for (v) |*value| value.* *= 0.08838834764831845;
}

fn prepareHost(src: []const u16, su: ?[]align(1) const u16, x: []i8, scales: []f32) void {
    for (scales, 0..) |*scale, block| {
        var values: [128]f32 = undefined;
        for (&values, 0..) |*value, i| {
            const col = block * 128 + i;
            const bf: f32 = @bitCast(@as(u32, src[col]) << 16);
            value.* = bf * (if (su) |vector| half(vector[col]) else @as(f32, 1));
        }
        transform(&values);
        var peak: f32 = 0;
        for (values) |v| peak = @max(peak, @abs(v));
        scale.* = peak / 127;
        const inv: f32 = if (peak > 0) 1 / scale.* else 0;
        for (values, 0..) |v, i| x[block * 128 + i] = @intFromFloat(std.math.clamp(format.rintF64(v * inv), -127, 127));
    }
}

fn expected(shard: format.Tfp6Shard, m: Meta, quant: []const i8, activation_scales: []const f32, y: []f32) !void {
    const spec = try format.rateSpec(m.rate_x2);
    const words = shard.tensorWords(m);
    const scales = shard.tensorScales(m);
    const sv = shard.tensorSv(m);
    var tile: [256]i8 = undefined;
    for (0..m.r / 128) |br| {
        var acc: [128]f32 = @splat(0);
        for (0..m.c / 128) |bc| {
            const block = br * (m.c / 128) + bc;
            var dot: [128]i32 = @splat(0);
            for (0..8) |tc| for (0..8) |tr| {
                const off = (block * 64 + tc * 8 + tr) * spec.w_tot;
                try format.decodeTileI8(words[off..][0..spec.w_tot], m.rate_x2, &tile, null);
                for (0..16) |r| {
                    for (0..16) |c| dot[tr * 16 + r] += @as(i32, tile[r * 16 + c]) * quant[bc * 128 + tc * 16 + c];
                }
            };
            const scale = activation_scales[bc] * (half(scales[block]) * spec.unitF32());
            for (&acc, dot) |*value, exact_dot| value.* = @mulAdd(f32, @floatFromInt(exact_dot), scale, value.*);
        }
        transform(&acc);
        for (acc, 0..) |v, i| {
            const row = br * 128 + i;
            y[row] = v * (if (sv) |vector| half(vector[row]) else @as(f32, 1));
        }
    }
}

const Runner = struct {
    gpu: *ze.Gpu,
    list: ze.H,
    kernel: ze.H,
    prep: ze.H,

    fn upload(self: Runner, bytes: []const u8) !*anyopaque {
        const dst = try self.gpu.deviceAlloc(bytes.len);
        errdefer self.gpu.free(dst);
        try ze.check(self.gpu.api.zeCommandListAppendMemoryCopy(self.list, dst, bytes.ptr, bytes.len, null, 0, null));
        try ze.check(self.gpu.api.zeCommandListHostSynchronize(self.list, std.math.maxInt(u64)));
        return dst;
    }

    fn flipCalibration(self: Runner, buf: *anyopaque, index: usize, fp16: u16) !void {
        const other = fp16 ^ 0x8000;
        const dst: [*]u16 = @ptrCast(@alignCast(buf));
        try ze.check(self.gpu.api.zeCommandListAppendMemoryCopy(self.list, &dst[index], &other, @sizeOf(u16), null, 0, null));
        try ze.check(self.gpu.api.zeCommandListHostSynchronize(self.list, std.math.maxInt(u64)));
    }

    fn check(self: Runner, shard: format.Tfp6Shard, m: Meta, salt: usize, fault: Fault) !void {
        if (m.isMixed() or !m.hasA8() or m.origR() != m.r or m.origC() != m.c or m.r > max_width or m.c > max_width) return error.UnsupportedProjection;
        var x: [max_width]i8 = undefined;
        var scales: [max_width / 128]f32 = undefined;
        var input: [max_width]u16 = undefined;
        for (input[0..m.c], 0..) |*dst, i| {
            const raw: i32 = @as(i32, @intCast((i * 73 + salt * 31) % 255)) - 127;
            const v: f32 = if (i / 128 == 1) 0 else @as(f32, @floatFromInt(raw)) / 128;
            dst.* = @truncate(@as(u32, @bitCast(v)) >> 16);
        }
        prepareHost(input[0..m.c], shard.tensorSu(m), x[0..m.c], scales[0 .. m.c / 128]);
        var want: [max_width]f32 = undefined;
        try expected(shard, m, x[0..m.c], scales[0 .. m.c / 128], want[0..m.r]);

        const g = self.gpu;
        const w = try self.upload(std.mem.sliceAsBytes(shard.tensorWords(m)));
        defer g.free(w);
        const ws = try self.upload(std.mem.sliceAsBytes(shard.tensorScales(m)));
        defer g.free(ws);
        const src = try self.upload(std.mem.sliceAsBytes(input[0..m.c]));
        defer g.free(src);
        const su = try self.upload(std.mem.sliceAsBytes(shard.tensorSu(m) orelse &[_]u16{0x3c00}));
        defer g.free(su);
        if (fault == .input_calibration) {
            const vector = shard.tensorSu(m) orelse return error.MissingInputCalibration;
            for (vector, input[0..m.c], 0..) |factor, src_bits, col| {
                if (factor & 0x7fff == 0 or src_bits & 0x7fff == 0) continue;
                try self.flipCalibration(su, col, factor);
                break;
            } else return error.NoInputCalibrationWitness;
        }
        const q = try g.deviceAlloc(m.c);
        defer g.free(q);
        const xs = try g.deviceAlloc(m.c / 128 * @sizeOf(f32));
        defer g.free(xs);
        inline for (.{ src, su, q, xs, @as(u32, @intFromBool(m.hasSu())) }, 0..) |arg, i| try g.arg(self.prep, i, arg);
        try ze.check(g.api.zeCommandListAppendLaunchKernel(self.list, self.prep, &.{ .x = m.c / 128 }, null, 0, null));
        var got_x: [max_width]i8 = undefined;
        var got_scales: [max_width / 128]f32 = undefined;
        try ze.check(g.api.zeCommandListAppendMemoryCopy(self.list, &got_x, q, m.c, null, 0, null));
        try ze.check(g.api.zeCommandListAppendMemoryCopy(self.list, &got_scales, xs, m.c / 128 * @sizeOf(f32), null, 0, null));
        try ze.check(g.api.zeCommandListHostSynchronize(self.list, std.math.maxInt(u64)));
        if (!std.mem.eql(i8, x[0..m.c], got_x[0..m.c]) or !std.mem.eql(u8, std.mem.sliceAsBytes(scales[0 .. m.c / 128]), std.mem.sliceAsBytes(got_scales[0 .. m.c / 128]))) return error.ActivationPrepDiffers;
        if (fault == .activation_code) {
            got_x[0] = if (got_x[0] < 0) 127 else -127;
            try ze.check(g.api.zeCommandListAppendMemoryCopy(self.list, q, &got_x, 1, null, 0, null));
        }
        const sv = try self.upload(std.mem.sliceAsBytes(shard.tensorSv(m) orelse &[_]u16{0x3c00}));
        defer g.free(sv);
        if (fault == .output_calibration) {
            const vector = shard.tensorSv(m) orelse return error.MissingOutputCalibration;
            for (vector, want[0..m.r], 0..) |factor, value, row| {
                if (factor & 0x7fff == 0 or value == 0) continue;
                try self.flipCalibration(sv, row, factor);
                break;
            } else return error.NoOutputCalibrationWitness;
        }
        const out_bytes = @sizeOf(f32) * m.r;
        const dst = try g.deviceAlloc(out_bytes);
        defer g.free(dst);
        const readback = try g.hostAlloc(out_bytes);
        defer g.free(readback);
        const spec = try format.rateSpec(m.rate_x2);
        inline for (.{ w, ws, q, xs, sv, dst, m.c / 128, spec.w_tot, spec.k_sc, spec.f_bits, spec.a_mul, spec.b_mul, spec.bias_byte, spec.unitF32(), @as(u32, @intFromBool(m.hasSv())) }, 0..) |arg, i| try g.arg(self.kernel, i, arg);
        try ze.check(g.api.zeCommandListAppendLaunchKernel(self.list, self.kernel, &.{ .x = m.r / 128 }, null, 0, null));
        try ze.check(g.api.zeCommandListAppendMemoryCopy(self.list, readback, dst, out_bytes, null, 0, null));
        try ze.check(g.api.zeCommandListHostSynchronize(self.list, std.math.maxInt(u64)));
        const got: [*]const f32 = @ptrCast(@alignCast(readback));
        for (want[0..m.r], got[0..m.r], 0..) |ref, actual, row| {
            if (!std.math.isFinite(ref) or !std.math.isFinite(actual)) return error.NonfiniteProjection;
            if (@as(u32, @bitCast(ref)) != @as(u32, @bitCast(actual))) {
                if (fault == .none) std.debug.print("{s} row {d}: expected {x}, got {x}\n", .{ m.nameSlice(), row, @as(u32, @bitCast(ref)), @as(u32, @bitCast(actual)) });
                return error.ProjectionDiffers;
            }
        }
    }
};

pub fn main(init: std.process.Init) !void {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len < 2) return error.ExpectedCheckpointDirectory;
    var gpu = try ze.Gpu.open(try @import("device_id").detectDeviceId());
    defer gpu.close();
    const module = try gpu.module(&@import("image").tfq6);
    const kernel = try gpu.kernel(module, "tfq6_a8_project");
    const prep = try gpu.kernel(module, "tfq6_a8_prepare");
    try ze.check(gpu.api.zeKernelSetGroupSize(prep, 128, 1, 1));
    try ze.check(gpu.api.zeKernelSetGroupSize(kernel, 128, 1, 1));
    const runner: Runner = .{ .gpu = &gpu, .kernel = kernel, .prep = prep, .list = try gpu.immediate(0, 0) };
    const alloc = std.heap.page_allocator;
    for (args[1..]) |dir| {
        var checked: usize = 0;
        var outputs: usize = 0;
        var rates: [13]bool = @splat(false);
        for ([_]usize{ 0, 39 }) |layer| {
            var buf: [std.fs.max_path_bytes]u8 = undefined;
            const path = try std.fmt.bufPrint(&buf, "{s}/moe_L{d:0>2}.tffp6", .{ dir, layer });
            const bytes = try std.Io.Dir.cwd().readFileAlloc(init.io, path, alloc, .limited(1 << 30));
            defer alloc.free(bytes);
            const view = try layout.read(alloc, bytes, .{ .experts = 256, .hidden = 2048, .intermediate = 512, .shared_intermediate = 512 });
            defer view.deinit(alloc);
            var seen: [6][13]bool = @splat(@splat(false));
            for (0..view.routed.len + 1) |i| {
                const shared = i == view.routed.len;
                const expert = if (shared) view.shared.? else view.routed[i];
                for ([_]Meta{ expert.gate, expert.up, expert.down }, 0..) |m, proj| {
                    const visited = &seen[proj + @as(usize, if (shared) 3 else 0)][m.rate_x2];
                    if (visited.*) continue;
                    const salt = layer + i + proj + 1;
                    if (checked == 0) {
                        for ([_]Fault{ .activation_code, .input_calibration, .output_calibration }) |fault| {
                            const target_error = if (fault == .input_calibration) error.ActivationPrepDiffers else error.ProjectionDiffers;
                            if (runner.check(view.shard, m, salt, fault)) |_| return error.MissedCorruption else |err| if (err != target_error) return err;
                        }
                    }
                    try runner.check(view.shard, m, salt, .none);
                    visited.* = true;
                    rates[m.rate_x2] = true;
                    checked += 1;
                    outputs += m.r;
                }
            }
        }
        std.debug.print("{s}: {d} matrices, {d} f32 outputs bit-exact, all A8 bytes and scales exact, activation/SU/SV controls detected; rate_x2", .{ std.fs.path.basename(dir), checked, outputs });
        for (rates, 0..) |used, rate| if (used) std.debug.print(" {d}", .{rate});
        std.debug.print("\n", .{});
    }
}
