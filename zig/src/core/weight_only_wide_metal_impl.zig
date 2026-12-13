//! Qwen4's Metal projection: aligned wide loads for small decode batches, main's tiled body for larger batches.
const std = @import("std");
const exl3_fast_dispatch = @import("exl3_fast_dispatch.zig");
/// Qwen4-35B-A3B TFQ Ultra's distinct dense projections, outputs by inputs, from the family's loader geometry.
pub const ultra = [_][2]usize{
    .{ 248320, 2048 }, .{ 8192, 2048 }, .{ 4096, 2048 }, .{ 2048, 4096 }, .{ 2048, 2048 }, .{ 640, 2048 }, .{ 512, 2048 },
    .{ 256, 2048 },    .{ 32, 2048 },   .{ 1, 2048 },    .{ 2048, 512 },  .{ 256, 8192 },  .{ 8192, 256 }, .{ 4, 8192 },
};
pub const Body = enum { wide, scalar };
pub const Mode = enum(u32) { scalar = 0, wide = 1, auto = 2 };
pub const max_decode_rows = 4;
/// Chip-tier projection body for explicit auto: wide loads on Apple Silicon Ultra GPUs, scalar elsewhere.
pub fn autoForDevice(device_name: []const u8) Body {
    return if (exl3_fast_dispatch.isUltraDevice(device_name)) .wide else .scalar;
}
/// Resolve TF_QWEN4_METAL_PROJECTION (0=scalar, 1=wide, 2=auto, or null for default wide) against device_name.
pub fn resolveBody(override: ?u32, device_name: []const u8) Body {
    return switch (override orelse @backingInt(Mode.wide)) {
        @backingInt(Mode.scalar) => .scalar,
        @backingInt(Mode.wide) => .wide,
        @backingInt(Mode.auto) => autoForDevice(device_name),
        else => .wide,
    };
}
/// Use the whole projection's row count so a short tail of a large prompt keeps main's tiled dispatch.
pub fn forRows(body: Body, rows: usize) Body {
    return if (rows > 0 and rows <= max_decode_rows) body else .scalar;
}
/// Every 8-element chunk of x and w starts on a 16-byte boundary only when K is a multiple of 8.
pub fn fits(k: c_int, x_address: usize, w_address: usize) bool {
    return @mod(k, 8) == 0 and x_address % 16 == 0 and w_address % 16 == 0;
}
pub fn Adapter(comptime wo: type, comptime mtl: type) type {
    const Scalar = @import("weight_only_metal_impl.zig").Adapter(wo, mtl);
    return struct {
        pub const Control = Scalar.Control;
        pub const View = Scalar.View;
        pub const Policy = Scalar.Policy;
        pub const Product = struct { p: wo.Params, w: View, s: View, b: View };
        pub const readPolicy = Scalar.readPolicy;
        pub const names = [_][]const u8{
            "tf_weight_only_wide",          "tf_weight_only_wide_bad_nan",  "tf_weight_only_wide_bad_repeat",
            "tf_weight_only_wide_bad_tail", "tf_weight_only_wide_bad_sums",
        };
        /// Today's scalar library, byte for byte.
        pub fn scalarSource(a: std.mem.Allocator, header: []const u8, wrapper: []const u8, controls: bool) ![]u8 {
            return Scalar.source(a, header, wrapper, controls);
        }
        pub fn source(a: std.mem.Allocator, header: []const u8, wide_header: []const u8, wrapper: []const u8, controls: bool) ![]u8 {
            const both = try std.mem.concat(a, u8, &.{ header, wide_header });
            defer a.free(both);
            return Scalar.source(a, both, wrapper, controls);
        }
        pub const Kernels = struct {
            scalar: Scalar.Kernels,
            pipes: [names.len]mtl.Pipeline = undefined,
            count: usize = 0,
            pub fn load(device: mtl.Device, scalar_text: []const u8, wide_text: []const u8, controls: bool) !Kernels {
                return loadPolicy(device, scalar_text, wide_text, controls, try readPolicy());
            }
            pub fn loadPolicy(device: mtl.Device, scalar_text: []const u8, wide_text: []const u8, controls: bool, policy: Policy) !Kernels {
                var out: Kernels = .{ .scalar = try Scalar.Kernels.loadPolicy(device, scalar_text, controls, policy) };
                errdefer out.deinit();
                const lib = try mtl.Library.fromSource(device, wide_text, mtl.CompileOptions.mlx());
                defer lib.deinit();
                for (names[0..if (controls) names.len else 1]) |name| {
                    const pipe = try mtl.Pipeline.init(device, lib, name, false);
                    out.pipes[out.count] = pipe;
                    out.count += 1;
                    if (pipe.maxThreads() < 128 or pipe.simdWidth() != 32) return error.WeightOnlyThreads;
                }
                return out;
            }
            /// The owner must drain its command buffers before releasing these pipelines.
            pub fn deinit(k: *Kernels) void {
                for (k.pipes[0..k.count]) |pipe| pipe.deinit();
                k.scalar.deinit();
                k.* = undefined;
            }
            /// Wide loads require a small decode batch and aligned views; encode validates buffers before dispatch.
            pub fn pick(_: *const Kernels, body: Body, p: wo.Params, x: View, w: View) Body {
                if (p.rows <= 0 or forRows(body, @intCast(p.rows)) == .scalar) return .scalar;
                const xa = @as(usize, @intCast(x.buffer.gpuAddress())) +% x.offset;
                const wa = @as(usize, @intCast(w.buffer.gpuAddress())) +% w.offset;
                return if (fits(p.k, xa, wa)) .wide else .scalar;
            }
            pub fn supportsFusedArgmax(k: *const Kernels, p: wo.Params) bool {
                return k.scalar.supportsFusedArgmax(p);
            }
            pub fn encodeArgmax(k: *const Kernels, enc: mtl.ComputeEncoder, p: wo.Params, x: View, w: View, parts: View, out: View) !void {
                return k.scalar.encodeArgmax(enc, p, x, w, parts, out);
            }
            pub fn encode(k: *const Kernels, enc: mtl.ComputeEncoder, body: Body, p: wo.Params, x: View, w: View, s: View, b: View, out: View) !void {
                if (k.scalar.splitSet()) |pipes| if (try k.scalar.encodeSplit(pipes, enc, p, x, w, s, b, out, 0)) return;
                if (k.scalar.fast_enabled and p.format != .f16) return k.scalar.testEncodeFast(enc, p, x, w, s, b, out, .production, 0);
                return k.testEncode(enc, body, p, x, w, s, b, out, .production, 0);
            }
            pub fn encodeColumns(k: *const Kernels, enc: mtl.ComputeEncoder, p: wo.Params, x: View, w: View, s: View, b: View, out: View, stride: usize) !bool {
                return k.scalar.encodeColumns(enc, p, x, w, s, b, out, stride);
            }
            pub fn testEncode(k: *const Kernels, enc: mtl.ComputeEncoder, body: Body, p: wo.Params, x: View, w: View, s: View, b: View, out: View, control: Control, repetition: c_int) !void {
                if (control == .production and k.scalar.policy.any()) {
                    if (try k.scalar.selection(p, x, w, s, b, out) != null)
                        return k.scalar.testEncode(enc, p, x, w, s, b, out, control, repetition);
                }
                if (k.pick(body, p, x, w) == .scalar) return k.scalar.testEncode(enc, p, x, w, s, b, out, control, repetition);
                if (@backingInt(control) >= k.count) return error.WeightOnlyControl;
                if (enc.deviceId() != k.scalar.device.id) return error.WeightOnlyContext;
                const views = [_]View{ x, w, s, b, out };
                const d = k.scalar.device;
                try wo.buffers(p, try x.range(d), try w.range(d), try s.range(d), try b.range(d), try out.range(d));
                k.dispatchWide(enc, p, views, control, repetition);
                enc.barrier();
            }
            /// Every product writes its own columns of the same row, with one barrier before the consumer.
            pub fn encodePackedWide(k: *const Kernels, enc: mtl.ComputeEncoder, body: Body, x: View, out: View, products: []const Product) !bool {
                if (k.scalar.fast_enabled or k.scalar.policy.any() or k.scalar.splitSet() != null or products.len < 2) return false;
                for (products) |product| {
                    if (product.p.rows != 1 or k.pick(body, product.p, x, product.w) != .wide) return false;
                }
                const d = k.scalar.device;
                if (enc.deviceId() != d.id) return error.WeightOnlyContext;
                if (k.count == 0) return error.WeightOnlyControl;
                const xr = try x.range(d);
                const yr = try out.range(d);
                var total: usize = 0;
                for (products) |product| {
                    try wo.buffers(product.p, xr, try product.w.range(d), try product.s.range(d), try product.b.range(d), yr);
                    const bytes = @as(usize, @intCast(product.p.n)) * 2;
                    total = try std.math.add(usize, total, bytes);
                }
                if (total != out.len) return error.WeightOnlyBuffer;
                var dest = out;
                for (products) |product| {
                    dest.len = @as(usize, @intCast(product.p.n)) * 2;
                    k.dispatchWide(enc, product.p, .{ x, product.w, product.s, product.b, dest }, .production, 0);
                    dest.offset += dest.len;
                }
                enc.barrier();
                return true;
            }
            fn dispatchWide(k: *const Kernels, enc: mtl.ComputeEncoder, p: wo.Params, views: [5]View, control: Control, repetition: c_int) void {
                enc.setPipeline(k.pipes[@backingInt(control)]);
                for (views, 0..) |v, i| enc.setBuffer(v.buffer, v.offset, i);
                enc.setBytes(std.mem.asBytes(&p), 5);
                enc.setBytes(std.mem.asBytes(&repetition), 6);
                enc.dispatchGroups(mtl.Size.of((@as(usize, @intCast(p.n)) + 3) / 4, @intCast(p.rows), 1), mtl.Size.of(128, 1, 1));
            }
        };
    };
}
