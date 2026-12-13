//! Shared launch adapter instantiated in its owning core or native family module.
const std = @import("std");
pub fn Adapter(comptime wo: type, comptime mtl: type) type {
    return struct {
        pub const Control = enum(u3) { production, nan, repeat, tail, sums };
        pub const Options = struct { fast: bool = false, fused_argmax: bool = false, split: bool = false };
        pub const names = [_][]const u8{
            "tf_weight_only_projection",          "tf_weight_only_projection_bad_nan",  "tf_weight_only_projection_bad_repeat",
            "tf_weight_only_projection_bad_tail", "tf_weight_only_projection_bad_sums",
        };
        pub const fast_bases = [_][]const u8{
            "tf_wo_fast_bf16_k512_m1_n2", "tf_wo_fast_bf16_k512_m1",  "tf_wo_fast_bf16_k512_m2",
            "tf_wo_fast_bf16_k512_m4",    "tf_wo_fast_bf16_k512_m8",  "tf_wo_fast_bf16_k512_m16",
            "tf_wo_fast_bf16_k256_m1",    "tf_wo_fast_bf16_k256_m2",  "tf_wo_fast_bf16_k256_m4",
            "tf_wo_fast_bf16_k256_m8",    "tf_wo_fast_bf16_k256_m16", "tf_wo_fast_bf16_gen_m1",
            "tf_wo_fast_bf16_gen_m4",     "tf_wo_fast_fp8_m1",        "tf_wo_fast_fp8_m4",
            "tf_wo_fast_nvfp4_m1",        "tf_wo_fast_nvfp4_m4",      "tf_wo_fast_mlx4_m1",
            "tf_wo_fast_mlx4_m4",         "tf_wo_fast_mlx8_m1",       "tf_wo_fast_mlx8_m4",
        };
        const control_suffixes = [_][]const u8{ "", "_bad_nan", "_bad_repeat", "_bad_tail", "_bad_sums" };
        pub const fast_names = blk: {
            var out: [control_suffixes.len * fast_bases.len][]const u8 = undefined;
            for (control_suffixes, 0..) |suffix, c| {
                for (fast_bases, 0..) |base, i| out[c * fast_bases.len + i] = base ++ suffix;
            }
            break :blk out;
        };
        pub const argmax_names = [_][]const u8{
            "tf_wo_bf16_argmax_part_m1", "tf_wo_bf16_argmax_part_m2",  "tf_wo_bf16_argmax_part_m4",
            "tf_wo_bf16_argmax_part_m8", "tf_wo_bf16_argmax_part_m16", "tf_wo_bf16_argmax_join",
        };
        pub const View = struct {
            buffer: mtl.Buffer,
            offset: usize = 0,
            len: usize,
            pub fn range(v: View, device: mtl.Device) !wo.Range {
                if (v.buffer.deviceId() != device.id) return error.WeightOnlyContext;
                if (v.offset > v.buffer.length() or v.len > v.buffer.length() - v.offset) return error.WeightOnlyBuffer;
                return .{ .address = try std.math.add(usize, @intCast(v.buffer.gpuAddress()), v.offset), .len = v.len };
            }
        };
        /// TF_WO_SPLIT's kernels: split (8-row slices), 9-128 row tiles, and the tiles' group parts and their sum.
        pub const SplitPipes = struct {
            split: mtl.Pipeline,
            tile: mtl.Pipeline,
            tile_parts: mtl.Pipeline,
            parts_sum: mtl.Pipeline,
            fn deinit(s: SplitPipes) void {
                for ([_]mtl.Pipeline{ s.parts_sum, s.tile_parts, s.tile, s.split }) |pipe| pipe.deinit();
            }
        };
        fn splitPipes(device: mtl.Device, lib: mtl.Library, comptime suffix: []const u8) !SplitPipes {
            const bases = [_][]const u8{ "tf_weight_only_split", "tf_weight_only_tile", "tf_weight_only_tile_parts", "tf_weight_only_parts_sum" };
            var pipes: [bases.len]mtl.Pipeline = undefined;
            var n: usize = 0;
            errdefer for (pipes[0..n]) |pipe| pipe.deinit();
            inline for (bases) |base| {
                pipes[n] = try mtl.Pipeline.init(device, lib, base ++ suffix, false);
                n += 1;
                if (pipes[n - 1].maxThreads() < 256 or pipes[n - 1].simdWidth() != 32) return error.WeightOnlyThreads;
            }
            return .{ .split = pipes[0], .tile = pipes[1], .tile_parts = pipes[2], .parts_sum = pipes[3] };
        }
        pub fn source(a: std.mem.Allocator, header: []const u8, wrapper: []const u8, controls: bool) ![]u8 {
            const marker = "// TF_WEIGHT_ONLY_HEADER";
            if (std.mem.count(u8, wrapper, marker) != 1) return error.WeightOnlySource;
            const defined = try std.mem.concat(a, u8, &.{ if (controls) "#define TF_KERNEL_CONTRACT 1\n" else "", header });
            defer a.free(defined);
            return std.mem.replaceOwned(u8, a, wrapper, marker, defined);
        }
        pub const Kernels = struct {
            device: mtl.Device,
            pipes: [names.len]mtl.Pipeline = undefined,
            count: usize = 0,
            fast_pipes: [fast_names.len]mtl.Pipeline = undefined,
            fast_count: usize = 0,
            fast_enabled: bool = false,
            argmax_pipes: [argmax_names.len]mtl.Pipeline = undefined,
            argmax_count: usize = 0,
            /// TF_WO_SPLIT: its kernels (byte-identical to production) and the parts' scratch; null when off.
            split: ?SplitPipes = null,
            /// The same kernels with group zero dropped, loaded only for the contract's controls.
            split_bad_groups: ?SplitPipes = null,
            scratch: ?mtl.Buffer = null,
            pub fn load(device: mtl.Device, text: []const u8, controls: bool) !Kernels {
                return loadWithOptions(device, text, controls, .{
                    .fast = try wo.fastProjEnabled(),
                    .fused_argmax = try wo.fusedArgmaxEnabled(),
                    .split = try wo.split.enabled(),
                });
            }
            pub fn loadWithOptions(device: mtl.Device, text: []const u8, controls: bool, opts: Options) !Kernels {
                const lib = try mtl.Library.fromSource(device, text, mtl.CompileOptions.mlx());
                defer lib.deinit();
                var out: Kernels = .{ .device = device, .fast_enabled = opts.fast };
                errdefer out.deinit();
                for (names[0..if (controls) names.len else 1]) |name| {
                    const pipe = try mtl.Pipeline.init(device, lib, name, false);
                    out.pipes[out.count] = pipe;
                    out.count += 1;
                    if (pipe.maxThreads() < 128 or pipe.simdWidth() != 32) return error.WeightOnlyThreads;
                }
                if (opts.fast) {
                    const fast_total = if (controls) fast_names.len else fast_bases.len;
                    for (fast_names[0..fast_total]) |name| {
                        const pipe = try mtl.Pipeline.init(device, lib, name, false);
                        out.fast_pipes[out.fast_count] = pipe;
                        out.fast_count += 1;
                        if (pipe.maxThreads() < 128 or pipe.simdWidth() != 32) return error.WeightOnlyThreads;
                    }
                }
                if (opts.fused_argmax) {
                    for (argmax_names) |name| {
                        const pipe = try mtl.Pipeline.init(device, lib, name, false);
                        out.argmax_pipes[out.argmax_count] = pipe;
                        out.argmax_count += 1;
                        if (pipe.maxThreads() < 128 or pipe.simdWidth() != 32) return error.WeightOnlyThreads;
                    }
                }
                if (opts.split) {
                    out.split = try splitPipes(device, lib, "");
                    if (controls) out.split_bad_groups = try splitPipes(device, lib, "_bad_groups");
                    out.scratch = try device.buffer(wo.split.parts_bytes, mtl.ResourceOptions.private);
                }
                return out;
            }
            /// The owner must drain its command buffers before releasing these pipelines.
            pub fn deinit(k: *Kernels) void {
                if (k.scratch) |buffer| buffer.deinit();
                for ([_]?SplitPipes{ k.split_bad_groups, k.split }) |set| if (set) |pipes| pipes.deinit();
                for (k.argmax_pipes[0..k.argmax_count]) |pipe| pipe.deinit();
                for (k.fast_pipes[0..k.fast_count]) |pipe| pipe.deinit();
                for (k.pipes[0..k.count]) |pipe| pipe.deinit();
                k.* = undefined;
            }
            pub fn supportsFusedArgmax(k: *const Kernels, p: wo.Params) bool {
                return k.argmax_count == argmax_names.len and p.format == .bf16;
            }
            pub fn encode(k: *const Kernels, enc: mtl.ComputeEncoder, p: wo.Params, x: View, w: View, s: View, b: View, out: View) !void {
                if (k.split) |pipes| if (try k.encodeSplit(pipes, enc, p, x, w, s, b, out, 0)) return;
                if (k.fast_enabled and p.format != .f16) return k.testEncodeFast(enc, p, x, w, s, b, out, .production, 0);
                return k.testEncode(enc, p, x, w, s, b, out, .production, 0);
            }
            /// `out` as columns of a wider row (`stride` values a row) through the split kernels; false when off.
            pub fn encodeColumns(k: *const Kernels, enc: mtl.ComputeEncoder, p: wo.Params, x: View, w: View, s: View, b: View, out: View, stride: usize) !bool {
                const pipes = k.split orelse return false;
                if (stride < @as(usize, @intCast(p.n))) return error.WeightOnlyShape;
                return k.encodeSplit(pipes, enc, p, x, w, s, b, out, stride);
            }
            /// The split, tile or parts launch when a plan takes `p` (`stride` 0: rows of n); else false.
            pub fn encodeSplit(k: *const Kernels, pipes: SplitPipes, enc: mtl.ComputeEncoder, p: wo.Params, x: View, w: View, s: View, b: View, out: View, stride: usize) !bool {
                if (enc.deviceId() != k.device.id) return error.WeightOnlyContext;
                const views = [_]View{ x, w, s, b, out };
                const ranges = [_]wo.Range{ try x.range(k.device), try w.range(k.device), try s.range(k.device), try b.range(k.device), try out.range(k.device) };
                try wo.buffers(p, ranges[0], ranges[1], ranges[2], ranges[3], ranges[4]);
                const rows: usize = @intCast(p.rows);
                const ostride: usize = if (stride == 0) @intCast(p.n) else stride;
                if (ranges[4].len < ((rows - 1) * ostride + @as(usize, @intCast(p.n))) * 2) return error.WeightOnlyShape;
                var meta: wo.split.Meta = undefined;
                var grid: mtl.Size = undefined;
                var threads: usize = 256;
                if (wo.split.parts(p, ranges[0], ranges[1])) |plan| {
                    meta = plan.meta;
                    meta.ostride = @intCast(ostride);
                    enc.setPipeline(pipes.tile_parts);
                    for (views[0..4], 0..) |v, i| enc.setBuffer(v.buffer, v.offset, i);
                    enc.setBuffer(k.scratch.?, 0, 4);
                    enc.setBytes(std.mem.asBytes(&p), 5);
                    enc.setBytes(std.mem.asBytes(&meta), 6);
                    enc.dispatchGroups(mtl.Size.of(plan.cols, plan.rows, plan.chunks), mtl.Size.of(256, 1, 1));
                    enc.barrier();
                    enc.setPipeline(pipes.parts_sum);
                    enc.setBuffer(k.scratch.?, 0, 0);
                    enc.setBuffer(out.buffer, out.offset, 1);
                    enc.setBytes(std.mem.asBytes(&p), 2);
                    enc.setBytes(std.mem.asBytes(&meta), 3);
                    enc.dispatchGroups(mtl.Size.of((@as(usize, @intCast(p.n)) + 255) / 256, rows, 1), mtl.Size.of(256, 1, 1));
                    enc.barrier();
                    return true;
                }
                if (wo.split.tile(p, ranges[0], ranges[1])) |plan| {
                    enc.setPipeline(pipes.tile);
                    meta = plan.meta;
                    grid = mtl.Size.of(plan.cols, plan.rows, 1);
                } else if (wo.split.plan(p, ranges[0], ranges[1])) |plan| {
                    enc.setPipeline(pipes.split);
                    meta = plan.meta;
                    grid = mtl.Size.of(plan.grid, plan.slices, 1);
                    threads = plan.threads;
                } else return false;
                meta.ostride = @intCast(ostride);
                for (views, 0..) |v, i| enc.setBuffer(v.buffer, v.offset, i);
                enc.setBytes(std.mem.asBytes(&p), 5);
                enc.setBytes(std.mem.asBytes(&meta), 6);
                enc.dispatchGroups(grid, mtl.Size.of(threads, 1, 1));
                enc.barrier();
                return true;
            }
            pub fn testEncode(k: *const Kernels, enc: mtl.ComputeEncoder, p: wo.Params, x: View, w: View, s: View, b: View, out: View, control: Control, repetition: c_int) !void {
                if (@backingInt(control) >= k.count) return error.WeightOnlyControl;
                if (enc.deviceId() != k.device.id) return error.WeightOnlyContext;
                const views = [_]View{ x, w, s, b, out };
                const ranges = [_]wo.Range{ try x.range(k.device), try w.range(k.device), try s.range(k.device), try b.range(k.device), try out.range(k.device) };
                try wo.buffers(p, ranges[0], ranges[1], ranges[2], ranges[3], ranges[4]);
                enc.setPipeline(k.pipes[@backingInt(control)]);
                for (views, 0..) |v, i| enc.setBuffer(v.buffer, v.offset, i);
                enc.setBytes(std.mem.asBytes(&p), 5);
                enc.setBytes(std.mem.asBytes(&repetition), 6);
                // Production grid: 8 cols decode, 16 cols x 4 rows prefill; controls keep (ceil(n/4), rows).
                const gx = if (control != .production)
                    (@as(usize, @intCast(p.n)) + 3) / 4
                else if (p.rows == 1)
                    (@as(usize, @intCast(p.n)) + 7) / 8
                else
                    (@as(usize, @intCast(p.n)) + 15) / 16;
                const rows = @as(usize, @intCast(p.rows));
                const gy = if (control == .production and rows > 1) (rows + 3) / 4 else rows;
                enc.dispatchGroups(mtl.Size.of(gx, gy, 1), mtl.Size.of(128, 1, 1));
                enc.barrier();
            }
            pub fn encodeFast(k: *const Kernels, enc: mtl.ComputeEncoder, p: wo.Params, x: View, w: View, s: View, b: View, out: View) !void {
                return k.testEncodeFast(enc, p, x, w, s, b, out, .production, 0);
            }
            pub fn testEncodeFast(k: *const Kernels, enc: mtl.ComputeEncoder, p: wo.Params, x: View, w: View, s: View, b: View, out: View, control: Control, repetition: c_int) !void {
                if (enc.deviceId() != k.device.id) return error.WeightOnlyContext;
                const views = [_]View{ x, w, s, b, out };
                const ranges = [_]wo.Range{ try x.range(k.device), try w.range(k.device), try s.range(k.device), try b.range(k.device), try out.range(k.device) };
                try wo.buffers(p, ranges[0], ranges[1], ranges[2], ranges[3], ranges[4]);
                const plan = wo.fastPlan(p, ranges[0], ranges[1]) orelse return error.WeightOnlyShape;
                const idx = @as(usize, @backingInt(control)) * fast_bases.len + @as(usize, @backingInt(plan.kind));
                if (idx >= k.fast_count) return error.WeightOnlyControl;
                enc.setPipeline(k.fast_pipes[idx]);
                for (views, 0..) |v, i| enc.setBuffer(v.buffer, v.offset, i);
                enc.setBytes(std.mem.asBytes(&p), 5);
                enc.setBytes(std.mem.asBytes(&repetition), 6);
                enc.dispatchGroups(mtl.Size.of(plan.grid_x, plan.grid_y, 1), mtl.Size.of(plan.threads, 1, 1));
                enc.barrier();
            }
            pub fn encodeArgmax(k: *const Kernels, enc: mtl.ComputeEncoder, p: wo.Params, x: View, w: View, parts: View, out: View) !void {
                if (k.argmax_count != argmax_names.len) return error.WeightOnlyArgmaxUnavailable;
                if (enc.deviceId() != k.device.id) return error.WeightOnlyContext;
                const rx = try x.range(k.device);
                const rw = try w.range(k.device);
                const rp = try parts.range(k.device);
                const ro = try out.range(k.device);
                const plan = try wo.argmaxPlan(p, rx, rw);
                try wo.argmaxBuffers(p, rx, rw, rp, ro, plan.parts_u32_metal * 4, 4);
                enc.setPipeline(k.argmax_pipes[@backingInt(plan.kind)]);
                enc.setBuffer(x.buffer, x.offset, 0);
                enc.setBuffer(w.buffer, w.offset, 1);
                enc.setBuffer(parts.buffer, parts.offset, 2);
                enc.setBytes(std.mem.asBytes(&p), 3);
                enc.setBytes(std.mem.asBytes(&plan.meta), 4);
                enc.dispatchGroups(mtl.Size.of(plan.grid_x, plan.grid_y, 1), mtl.Size.of(128, 1, 1));
                enc.barrier();
                enc.setPipeline(k.argmax_pipes[5]);
                enc.setBuffer(parts.buffer, parts.offset, 0);
                enc.setBuffer(out.buffer, out.offset, 1);
                const rows_i32: c_int = p.rows;
                enc.setBytes(std.mem.asBytes(&rows_i32), 2);
                enc.setBytes(std.mem.asBytes(&plan.meta.num_parts), 3);
                enc.dispatchGroups(mtl.Size.of(@intCast(p.rows), 1, 1), mtl.Size.of(128, 1, 1));
                enc.barrier();
            }
        };
    };
}
