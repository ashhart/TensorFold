//! Compare real encoded Qwen4 expert tiles on Level Zero with the TFQ6 reference decoder.
const std = @import("std");
const ze = @import("ze");
const format = @import("src/core/tfq6_format.zig");
const layout = @import("src/core/tfq6_moe_layout.zig");

const Device = struct {
    gpu: *ze.Gpu,
    list: ze.H,
    kernel: ze.H,
    input: *anyopaque,
    output: *anyopaque,
    staging: *anyopaque,

    fn check(self: Device, words: []align(1) const u32, rate: u32, corrupt_source: bool) !void {
        const spec = try format.rateSpec(rate);
        var expected: [256]i8 = undefined;
        try format.decodeTileI8(words, rate, &expected, null);
        const host: [*]u8 = @ptrCast(self.staging);
        const encoded = std.mem.sliceAsBytes(words[0..spec.w_tot]);
        @memcpy(host[0..encoded.len], encoded);
        if (corrupt_source) host[0] ^= 0xff;
        const api = self.gpu.api;
        inline for (.{ self.input, self.output, spec.k_sc, spec.f_bits, spec.a_mul, spec.b_mul, spec.bias_byte }, 0..) |arg, i| try self.gpu.arg(self.kernel, i, arg);
        try ze.check(api.zeCommandListAppendMemoryCopy(self.list, self.input, self.staging, encoded.len, null, 0, null));
        try ze.check(api.zeCommandListAppendLaunchKernel(self.list, self.kernel, &.{ .x = 1 }, null, 0, null));
        try ze.check(api.zeCommandListAppendMemoryCopy(self.list, self.staging, self.output, 256, null, 0, null));
        try ze.check(api.zeCommandListHostSynchronize(self.list, std.math.maxInt(u64)));
        if (!std.mem.eql(u8, host[0..256], std.mem.asBytes(&expected))) return error.DecodedWeightsDiffer;
    }
};

pub fn main(init: std.process.Init) !void {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len < 2) return error.ExpectedCheckpointDirectory;
    var gpu = try ze.Gpu.open(try @import("device_id").detectDeviceId());
    defer gpu.close();
    const kernel = try gpu.kernel(try gpu.module(&@import("image").tfq6), "tfq6_unpack_tile");
    try ze.check(gpu.api.zeKernelSetGroupSize(kernel, 64, 1, 1));
    const dev = Device{ .gpu = &gpu, .list = try gpu.immediate(0, 0), .kernel = kernel, .input = try gpu.deviceAlloc(192), .output = try gpu.deviceAlloc(256), .staging = try gpu.hostAlloc(256) };
    const a = std.heap.page_allocator;
    for (args[1..]) |dir| {
        var checked: usize = 0;
        var caught_control = false;
        var all_rates: [13]bool = @splat(false);
        for (0..40) |layer| {
            var path: [std.fs.max_path_bytes]u8 = undefined;
            const file = try std.fmt.bufPrint(&path, "{s}/moe_L{d:0>2}.tffp6", .{ dir, layer });
            const bytes = try std.Io.Dir.cwd().readFileAlloc(init.io, file, a, .limited(1 << 30));
            defer a.free(bytes);
            const view = try layout.read(a, bytes, .{ .experts = 256, .hidden = 2048, .intermediate = 512, .shared_intermediate = 512 });
            defer view.deinit(a);
            var seen: [6][13]bool = @splat(@splat(false));
            for (0..view.routed.len + 1) |expert| {
                const shared = expert == view.routed.len;
                const e = if (shared) view.shared.? else view.routed[expert];
                for ([_]*align(1) const format.Tfp6TensorMeta{ e.gate, e.up, e.down }, 0..) |meta, projection| {
                    const words = view.shard.tensorWords(meta);
                    const mixed = view.shard.rowblkMeta(meta);
                    const blocks = if (mixed) |m| m.rates.len else 1;
                    for (0..blocks) |block| {
                        const rate = if (mixed) |m| m.rates[block] else meta.rate_x2;
                        const kind = if (shared) projection + 3 else projection;
                        if (seen[kind][rate]) continue;
                        const range = if (mixed) |m| words[@intCast(m.word_offs[block])..@intCast(m.word_offs[block + 1])] else words;
                        const spec = try format.rateSpec(rate);
                        if (!caught_control) {
                            if (dev.check(range[0..spec.w_tot], rate, true)) |_| return error.MissedCorruptWeight else |err| if (err != error.DecodedWeightsDiffer) return err;
                            caught_control = true;
                        }
                        try dev.check(range[0..spec.w_tot], rate, false);
                        try dev.check(range[range.len - spec.w_tot ..], rate, false);
                        seen[kind][rate] = true;
                        all_rates[rate] = true;
                        checked += 2;
                    }
                }
            }
        }
        if (!caught_control) return error.MissingControl;
        std.debug.print("{s}: corrupt-weight control detected; {d} exact tiles, {d} signed weights; rate_x2", .{ std.fs.path.basename(dir), checked, 256 * checked });
        for (all_rates, 0..) |used, rate| if (used) std.debug.print(" {d}", .{rate});
        std.debug.print("\n", .{});
    }
}
