//! Shared launch adapter instantiated in its owning core or native family module.
const std = @import("std");
const sys = @import("sys");
pub fn Adapter(comptime wo: type, comptime mtl: type) type {
    return struct {
        /// A TF_WO_* fast kernel: a library built without its source has none, which is not logged as an error.
        fn optional(device: anytype, lib: anytype, name: []const u8) !mtl.Pipeline {
            if (comptime !@hasDecl(mtl.Pipeline, "initWithLog")) return mtl.Pipeline.init(device, lib, name, false);
            var buf: [96]u8 = undefined;
            var len: usize = 0;
            return mtl.Pipeline.initWithLog(device, lib, name, false, &buf, &len);
        }
        pub const Control = enum(u3) { production, nan, repeat, tail, sums };
        pub const Options = struct { fast: bool = false, fused_argmax: bool = false };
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
            bf16_wide: ?mtl.Pipeline = null,
            bf16_deepk: ?mtl.Pipeline = null,
            bf16_wide_4r: ?mtl.Pipeline = null,
            bf16_deepk_4r: ?mtl.Pipeline = null,
            bf16_gemm_sg: ?mtl.Pipeline = null,
            bf16_gemm_sg32: ?mtl.Pipeline = null,
            mlx8_wide: ?mtl.Pipeline = null,
            mlx8_deepk: ?mtl.Pipeline = null,
            mlx8_wide_4r: ?mtl.Pipeline = null,
            mlx8_gemm_sg: ?mtl.Pipeline = null,
            mlx8_gemm_sg32: ?mtl.Pipeline = null,
            mlx8_gemm_sg64: ?mtl.Pipeline = null,
            mlx4_wide: ?mtl.Pipeline = null,
            mlx4_deepk: ?mtl.Pipeline = null,
            mlx4_wide_4r: ?mtl.Pipeline = null,
            mlx4_gemm_sg: ?mtl.Pipeline = null,
            mlx4_gemm_sg32: ?mtl.Pipeline = null,
            mlx4_gemm_sg64: ?mtl.Pipeline = null,
            pub fn load(device: mtl.Device, text: []const u8, controls: bool) !Kernels {
                return loadWithOptions(device, text, controls, .{
                    .fast = try wo.fastProjEnabled(),
                    .fused_argmax = try wo.fusedArgmaxEnabled(),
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
                if (optional(device, lib, "tf_wo_bf16_gemv_wide")) |p| {
                    if (p.maxThreads() >= 128 and p.simdWidth() == 32) out.bf16_wide = p else p.deinit();
                } else |_| {}
                if (optional(device, lib, "tf_wo_bf16_gemv_deepk")) |p| {
                    if (p.maxThreads() >= 256 and p.simdWidth() == 32) out.bf16_deepk = p else p.deinit();
                } else |_| {}
                if (optional(device, lib, "tf_wo_bf16_gemm_wide_4r")) |p| {
                    if (p.maxThreads() >= 128 and p.simdWidth() == 32) out.bf16_wide_4r = p else p.deinit();
                } else |_| {}
                if (optional(device, lib, "tf_wo_bf16_gemm_deepk_4r")) |p| {
                    if (p.maxThreads() >= 256 and p.simdWidth() == 32) out.bf16_deepk_4r = p else p.deinit();
                } else |_| {}
                if (optional(device, lib, "tf_wo_bf16_gemm_sg")) |p| {
                    if (p.maxThreads() >= 128 and p.simdWidth() == 32) out.bf16_gemm_sg = p else p.deinit();
                } else |_| {}
                if (optional(device, lib, "tf_wo_bf16_gemm_sg32")) |p| {
                    if (p.maxThreads() >= 128 and p.simdWidth() == 32) out.bf16_gemm_sg32 = p else p.deinit();
                } else |_| {}
                if (optional(device, lib, "tf_wo_mlx8_gemv_wide")) |p| {
                    if (p.maxThreads() >= 128 and p.simdWidth() == 32) out.mlx8_wide = p else p.deinit();
                } else |_| {}
                if (optional(device, lib, "tf_wo_mlx8_gemv_deepk")) |p| {
                    if (p.maxThreads() >= 256 and p.simdWidth() == 32) out.mlx8_deepk = p else p.deinit();
                } else |_| {}
                if (optional(device, lib, "tf_wo_mlx8_gemm_wide_4r")) |p| {
                    if (p.maxThreads() >= 128 and p.simdWidth() == 32) out.mlx8_wide_4r = p else p.deinit();
                } else |_| {}
                if (optional(device, lib, "tf_wo_mlx8_gemm_sg")) |p| {
                    if (p.maxThreads() >= 128 and p.simdWidth() == 32) out.mlx8_gemm_sg = p else p.deinit();
                } else |_| {}
                if (optional(device, lib, "tf_wo_mlx8_gemm_sg32")) |p| {
                    if (p.maxThreads() >= 128 and p.simdWidth() == 32) out.mlx8_gemm_sg32 = p else p.deinit();
                } else |_| {}
                if (optional(device, lib, "tf_wo_mlx8_gemm_sg64")) |p| {
                    if (p.maxThreads() >= 256 and p.simdWidth() == 32) out.mlx8_gemm_sg64 = p else p.deinit();
                } else |_| {}
                if (optional(device, lib, "tf_wo_mlx4_gemv_wide")) |p| {
                    if (p.maxThreads() >= 128 and p.simdWidth() == 32) out.mlx4_wide = p else p.deinit();
                } else |_| {}
                if (optional(device, lib, "tf_wo_mlx4_gemv_deepk")) |p| {
                    if (p.maxThreads() >= 256 and p.simdWidth() == 32) out.mlx4_deepk = p else p.deinit();
                } else |_| {}
                if (optional(device, lib, "tf_wo_mlx4_gemm_wide_4r")) |p| {
                    if (p.maxThreads() >= 128 and p.simdWidth() == 32) out.mlx4_wide_4r = p else p.deinit();
                } else |_| {}
                if (optional(device, lib, "tf_wo_mlx4_gemm_sg")) |p| {
                    if (p.maxThreads() >= 128 and p.simdWidth() == 32) out.mlx4_gemm_sg = p else p.deinit();
                } else |_| {}
                if (optional(device, lib, "tf_wo_mlx4_gemm_sg32")) |p| {
                    if (p.maxThreads() >= 128 and p.simdWidth() == 32) out.mlx4_gemm_sg32 = p else p.deinit();
                } else |_| {}
                if (optional(device, lib, "tf_wo_mlx4_gemm_sg64")) |p| {
                    if (p.maxThreads() >= 256 and p.simdWidth() == 32) out.mlx4_gemm_sg64 = p else p.deinit();
                } else |_| {}
                return out;
            }
            /// The owner must drain its command buffers before releasing these pipelines.
            pub fn deinit(k: *Kernels) void {
                for (k.argmax_pipes[0..k.argmax_count]) |pipe| pipe.deinit();
                for (k.fast_pipes[0..k.fast_count]) |pipe| pipe.deinit();
                if (k.mlx4_gemm_sg64) |p| p.deinit();
                if (k.mlx4_gemm_sg32) |p| p.deinit();
                if (k.mlx4_gemm_sg) |p| p.deinit();
                if (k.mlx4_wide_4r) |p| p.deinit();
                if (k.mlx4_deepk) |p| p.deinit();
                if (k.mlx4_wide) |p| p.deinit();
                if (k.mlx8_gemm_sg64) |p| p.deinit();
                if (k.mlx8_gemm_sg32) |p| p.deinit();
                if (k.mlx8_gemm_sg) |p| p.deinit();
                if (k.mlx8_wide_4r) |p| p.deinit();
                if (k.mlx8_deepk) |p| p.deinit();
                if (k.mlx8_wide) |p| p.deinit();
                if (k.bf16_gemm_sg32) |p| p.deinit();
                if (k.bf16_gemm_sg) |p| p.deinit();
                if (k.bf16_deepk_4r) |p| p.deinit();
                if (k.bf16_wide_4r) |p| p.deinit();
                if (k.bf16_deepk) |p| p.deinit();
                if (k.bf16_wide) |p| p.deinit();
                for (k.pipes[0..k.count]) |pipe| pipe.deinit();
                k.* = undefined;
            }
            pub fn supportsFusedArgmax(k: *const Kernels, p: wo.Params) bool {
                return k.argmax_count == argmax_names.len and p.format == .bf16;
            }
            pub fn encode(k: *const Kernels, enc: mtl.ComputeEncoder, p: wo.Params, x: View, w: View, s: View, b: View, out: View) !void {
                if (k.fast_enabled and p.format != .f16) return k.testEncodeFast(enc, p, x, w, s, b, out, .production, 0);
                return k.testEncode(enc, p, x, w, s, b, out, .production, 0);
            }
            pub fn testEncode(k: *const Kernels, enc: mtl.ComputeEncoder, p: wo.Params, x: View, w: View, s: View, b: View, out: View, control: Control, repetition: c_int) !void {
                if (@backingInt(control) >= k.count) return error.WeightOnlyControl;
                if (enc.deviceId() != k.device.id) return error.WeightOnlyContext;
                const views = [_]View{ x, w, s, b, out };
                const ranges = [_]wo.Range{ try x.range(k.device), try w.range(k.device), try s.range(k.device), try b.range(k.device), try out.range(k.device) };
                try wo.buffers(p, ranges[0], ranges[1], ranges[2], ranges[3], ranges[4]);
                const fast_ok = control == .production and p.format == .bf16 and p.group == 64 and
                    @rem(p.k, 64) == 0 and ranges[1].address % 2 == 0 and blk: {
                    break :blk (sys.environment.read(bool, "TF_WO_BF16_FAST", false) catch false);
                };
                if (fast_ok) {
                    const n_u: usize = @intCast(p.n);
                    const k_u: usize = @intCast(p.k);
                    const rows_u: usize = @intCast(p.rows);
                    const use_sg = rows_u >= 16 and blk: {
                        // Opt-in (not bit-exact with the scalar path): unset keeps the reference replies.
                        break :blk (sys.environment.read(bool, "TF_WO_BF16_SG", false) catch false);
                    };
                    if (use_sg) {
                        if (rows_u >= 32) if (k.bf16_gemm_sg32) |pipe| {
                            enc.setPipeline(pipe);
                            for (views, 0..) |v, i| enc.setBuffer(v.buffer, v.offset, i);
                            enc.setBytes(std.mem.asBytes(&p), 5);
                            enc.setBytes(std.mem.asBytes(&repetition), 6);
                            enc.dispatchGroups(mtl.Size.of((n_u + 63) / 64, (rows_u + 31) / 32, 1), mtl.Size.of(128, 1, 1));
                            enc.barrier();
                            return;
                        };
                        if (k.bf16_gemm_sg) |pipe| {
                            enc.setPipeline(pipe);
                            for (views, 0..) |v, i| enc.setBuffer(v.buffer, v.offset, i);
                            enc.setBytes(std.mem.asBytes(&p), 5);
                            enc.setBytes(std.mem.asBytes(&repetition), 6);
                            enc.dispatchGroups(mtl.Size.of((n_u + 63) / 64, (rows_u + 15) / 16, 1), mtl.Size.of(128, 1, 1));
                            enc.barrier();
                            return;
                        }
                    }
                    const use_tiled = rows_u > 1 and blk: {
                        break :blk (sys.environment.read(bool, "TF_WO_BF16_TILED", true) catch true);
                    };
                    if (k_u >= 1024 and k_u <= 16384 and n_u <= 512) {
                        if (use_tiled and n_u >= 64) {
                            if (k.bf16_deepk_4r) |pipe| {
                                enc.setPipeline(pipe);
                                for (views, 0..) |v, i| enc.setBuffer(v.buffer, v.offset, i);
                                enc.setBytes(std.mem.asBytes(&p), 5);
                                enc.setBytes(std.mem.asBytes(&repetition), 6);
                                enc.dispatchGroups(mtl.Size.of(n_u, (rows_u + 3) / 4, 1), mtl.Size.of(256, 1, 1));
                                enc.barrier();
                                return;
                            }
                        }
                        if (k.bf16_deepk) |pipe| {
                            enc.setPipeline(pipe);
                            for (views, 0..) |v, i| enc.setBuffer(v.buffer, v.offset, i);
                            enc.setBytes(std.mem.asBytes(&p), 5);
                            enc.setBytes(std.mem.asBytes(&repetition), 6);
                            enc.dispatchGroups(mtl.Size.of(n_u, rows_u, 1), mtl.Size.of(256, 1, 1));
                            enc.barrier();
                            return;
                        }
                    }
                    if (use_tiled) {
                        if (k.bf16_wide_4r) |pipe| {
                            enc.setPipeline(pipe);
                            for (views, 0..) |v, i| enc.setBuffer(v.buffer, v.offset, i);
                            enc.setBytes(std.mem.asBytes(&p), 5);
                            enc.setBytes(std.mem.asBytes(&repetition), 6);
                            enc.dispatchGroups(mtl.Size.of((n_u + 15) / 16, (rows_u + 3) / 4, 1), mtl.Size.of(128, 1, 1));
                            enc.barrier();
                            return;
                        }
                    }
                    if (k.bf16_wide) |pipe| {
                        enc.setPipeline(pipe);
                        for (views, 0..) |v, i| enc.setBuffer(v.buffer, v.offset, i);
                        enc.setBytes(std.mem.asBytes(&p), 5);
                        enc.setBytes(std.mem.asBytes(&repetition), 6);
                        enc.dispatchGroups(mtl.Size.of((n_u + 15) / 16, rows_u, 1), mtl.Size.of(128, 1, 1));
                        enc.barrier();
                        return;
                    }
                }
                // mlx8 (8-bit affine, BF16 scale/bias per 64).
                if (control == .production and (p.format == .mlx8 or p.format == .mlx4) and p.group == 64 and p.scale_kind == .bf16 and
                    @rem(p.k, 64) == 0 and ranges[2].address % 2 == 0 and ranges[3].address % 2 == 0)
                {
                    const fast = (sys.environment.read(bool, "TF_WO_MLX8_FAST", false) catch false);
                    if (fast) {
                        const four = p.format == .mlx4;
                        const n_u: usize = @intCast(p.n);
                        const k_u: usize = @intCast(p.k);
                        const rows_u: usize = @intCast(p.rows);
                        const use_tiled = rows_u > 1 and blk: {
                            break :blk (sys.environment.read(bool, "TF_WO_MLX8_TILED", true) catch true);
                        };
                        if (rows_u == 1 and k_u >= 1024 and k_u <= 16384 and n_u <= 512) {
                            if (if (four) k.mlx4_deepk else k.mlx8_deepk) |pipe| {
                                enc.setPipeline(pipe);
                                for (views, 0..) |v, i| enc.setBuffer(v.buffer, v.offset, i);
                                enc.setBytes(std.mem.asBytes(&p), 5);
                                enc.setBytes(std.mem.asBytes(&repetition), 6);
                                enc.dispatchGroups(mtl.Size.of(n_u, rows_u, 1), mtl.Size.of(256, 1, 1));
                                enc.barrier();
                                return;
                            }
                        }
                        const use_sg = rows_u >= 16 and blk: {
                            // Opt-in (not bit-exact with the scalar path): unset keeps the reference replies.
                            break :blk (sys.environment.read(bool, "TF_WO_MLX8_SG", false) catch false);
                        };
                        if (use_sg) {
                            const use_sg64 = rows_u >= 64 and blk64: {
                                break :blk64 (sys.environment.read(bool, "TF_WO_MLX8_SG64", false) catch false);
                            };
                            if (use_sg64) if (if (four) k.mlx4_gemm_sg64 else k.mlx8_gemm_sg64) |pipe| {
                                enc.setPipeline(pipe);
                                for (views, 0..) |v, i| enc.setBuffer(v.buffer, v.offset, i);
                                enc.setBytes(std.mem.asBytes(&p), 5);
                                enc.setBytes(std.mem.asBytes(&repetition), 6);
                                enc.dispatchGroups(mtl.Size.of((n_u + 63) / 64, (rows_u + 63) / 64, 1), mtl.Size.of(256, 1, 1));
                                enc.barrier();
                                return;
                            };
                            if (rows_u >= 32) if (if (four) k.mlx4_gemm_sg32 else k.mlx8_gemm_sg32) |pipe| {
                                enc.setPipeline(pipe);
                                for (views, 0..) |v, i| enc.setBuffer(v.buffer, v.offset, i);
                                enc.setBytes(std.mem.asBytes(&p), 5);
                                enc.setBytes(std.mem.asBytes(&repetition), 6);
                                enc.dispatchGroups(mtl.Size.of((n_u + 63) / 64, (rows_u + 31) / 32, 1), mtl.Size.of(128, 1, 1));
                                enc.barrier();
                                return;
                            };
                            if (if (four) k.mlx4_gemm_sg else k.mlx8_gemm_sg) |pipe| {
                                enc.setPipeline(pipe);
                                for (views, 0..) |v, i| enc.setBuffer(v.buffer, v.offset, i);
                                enc.setBytes(std.mem.asBytes(&p), 5);
                                enc.setBytes(std.mem.asBytes(&repetition), 6);
                                enc.dispatchGroups(mtl.Size.of((n_u + 63) / 64, (rows_u + 15) / 16, 1), mtl.Size.of(128, 1, 1));
                                enc.barrier();
                                return;
                            }
                        }
                        if (use_tiled) {
                            if (if (four) k.mlx4_wide_4r else k.mlx8_wide_4r) |pipe| {
                                enc.setPipeline(pipe);
                                for (views, 0..) |v, i| enc.setBuffer(v.buffer, v.offset, i);
                                enc.setBytes(std.mem.asBytes(&p), 5);
                                enc.setBytes(std.mem.asBytes(&repetition), 6);
                                enc.dispatchGroups(mtl.Size.of((n_u + 15) / 16, (rows_u + 3) / 4, 1), mtl.Size.of(128, 1, 1));
                                enc.barrier();
                                return;
                            }
                        }
                        if (if (four) k.mlx4_wide else k.mlx8_wide) |pipe| {
                            enc.setPipeline(pipe);
                            for (views, 0..) |v, i| enc.setBuffer(v.buffer, v.offset, i);
                            enc.setBytes(std.mem.asBytes(&p), 5);
                            enc.setBytes(std.mem.asBytes(&repetition), 6);
                            enc.dispatchGroups(mtl.Size.of((n_u + 15) / 16, rows_u, 1), mtl.Size.of(128, 1, 1));
                            enc.barrier();
                            return;
                        }
                    }
                }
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
