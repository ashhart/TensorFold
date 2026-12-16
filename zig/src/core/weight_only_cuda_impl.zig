//! Shared launch adapter instantiated in its owning core or native family module.
const std = @import("std");
pub fn Adapter(comptime wo: type, comptime cuda: type) type {
    return struct {
        pub const Control = enum(u3) { production, nan, repeat, tail, sums };
        pub const Options = struct { fast: ?bool = false, fused_argmax: bool = false };
        pub const names = [_][:0]const u8{
            "tf_qwen4_projection",          "tf_qwen4_projection_bad_nan",  "tf_qwen4_projection_bad_repeat",
            "tf_qwen4_projection_bad_tail", "tf_qwen4_projection_bad_sums",
        };
        pub const fast_bases = [_][:0]const u8{
            "tf_qwen4_fast_bf16_k512_m1_n2", "tf_qwen4_fast_bf16_k512_m1",  "tf_qwen4_fast_bf16_k512_m2",
            "tf_qwen4_fast_bf16_k512_m4",    "tf_qwen4_fast_bf16_k512_m8",  "tf_qwen4_fast_bf16_k512_m16",
            "tf_qwen4_fast_bf16_k256_m1",    "tf_qwen4_fast_bf16_k256_m2",  "tf_qwen4_fast_bf16_k256_m4",
            "tf_qwen4_fast_bf16_k256_m8",    "tf_qwen4_fast_bf16_k256_m16", "tf_qwen4_fast_bf16_gen_m1",
            "tf_qwen4_fast_bf16_gen_m4",     "tf_qwen4_fast_fp8_m1",        "tf_qwen4_fast_fp8_m4",
            "tf_qwen4_fast_nvfp4_m1",        "tf_qwen4_fast_nvfp4_m4",      "tf_qwen4_fast_mlx4_m1",
            "tf_qwen4_fast_mlx4_m4",         "tf_qwen4_fast_mlx8_m1",       "tf_qwen4_fast_mlx8_m4",
        };
        const control_suffixes = [_][:0]const u8{ "", "_bad_nan", "_bad_repeat", "_bad_tail", "_bad_sums" };
        pub const fast_names = blk: {
            var out: [control_suffixes.len * fast_bases.len][:0]const u8 = undefined;
            for (control_suffixes, 0..) |suffix, c| {
                for (fast_bases, 0..) |base, i| out[c * fast_bases.len + i] = base ++ suffix;
            }
            break :blk out;
        };
        pub const argmax_names = [_][:0]const u8{
            "tf_qwen4_bf16_argmax_part_m1", "tf_qwen4_bf16_argmax_part_m2",  "tf_qwen4_bf16_argmax_part_m4",
            "tf_qwen4_bf16_argmax_part_m8", "tf_qwen4_bf16_argmax_part_m16", "tf_qwen4_bf16_argmax_join",
        };
        pub const View = struct {
            buffer: *const cuda.DeviceBuffer,
            offset: usize = 0,
            len: usize,
            fn range(v: View, d: *const cuda.Driver) !wo.Range {
                if (v.buffer.d != d) return error.WeightOnlyContext;
                if (v.offset > v.buffer.len or v.len > v.buffer.len - v.offset) return error.WeightOnlyBuffer;
                return .{ .address = try std.math.add(usize, @intCast(v.buffer.ptr), v.offset), .len = v.len };
            }
        };
        pub const Kernels = struct {
            module: cuda.Module,
            fns: [names.len]cuda.Function = undefined,
            controls: bool,
            fast_fns: [fast_names.len]cuda.Function = undefined,
            fast_count: usize = 0,
            fast_enabled: bool = false,
            // Only the Qwen4 loader may promote an unset override after checking device and weights.
            auto_bf16: enum { off, pending, ready } = .off,
            argmax_fns: [argmax_names.len]cuda.Function = undefined,
            argmax_count: usize = 0,
            /// Only absence opts into device selection. Preserve the old scalar default for blanks.
            pub fn fastOverride(raw: ?[]const u8) !?bool {
                if (raw == null) return null;
                return try @import("sys").environment.value(bool, "TF_QWEN4_FAST_PROJ", raw, false);
            }
            pub fn load(d: *const cuda.Driver, image: []const u8, controls: bool) !Kernels {
                return loadWithOptions(d, image, controls, .{
                    .fast = try fastOverride(@import("sys").getenv("TF_QWEN4_FAST_PROJ")),
                    .fused_argmax = try wo.fusedArgmaxEnabled(),
                });
            }
            pub fn loadWithOptions(d: *const cuda.Driver, image: []const u8, controls: bool, opts: Options) !Kernels {
                var out: Kernels = .{
                    .module = try cuda.Module.load(d, image),
                    .controls = controls,
                    .fast_enabled = opts.fast orelse false,
                    .auto_bf16 = if (opts.fast == null and !controls) .pending else .off,
                };
                errdefer out.module.unload();
                for (names[0..if (controls) names.len else 1], 0..) |name, i| {
                    out.fns[i] = try out.module.function(name);
                    if (try out.fns[i].attribute(.max_threads_per_block) < 128) return error.WeightOnlyThreads;
                }
                if (out.fast_enabled) {
                    const fast_total = if (controls) fast_names.len else fast_bases.len;
                    for (fast_names[0..fast_total], 0..) |name, i| {
                        out.fast_fns[i] = try out.module.function(name);
                        if (try out.fast_fns[i].attribute(.max_threads_per_block) < 128) return error.WeightOnlyThreads;
                        out.fast_count = i + 1;
                    }
                }
                if (opts.fused_argmax) {
                    for (argmax_names, 0..) |name, i| {
                        out.argmax_fns[i] = try out.module.function(name);
                        if (try out.argmax_fns[i].attribute(.max_threads_per_block) < 128) return error.WeightOnlyThreads;
                        out.argmax_count = i + 1;
                    }
                }
                return out;
            }
            // These are the first six FastKinds. Publish complete groups only.
            const decode_kinds = [_]wo.FastKind{ .bf16_k512_m1_n2, .bf16_k512_m1 };
            const verify_kinds = [_]wo.FastKind{ .bf16_k512_m2, .bf16_k512_m4, .bf16_k512_m8 };
            fn resolveGroup(k: *Kernels, comptime kinds: []const wo.FastKind) !bool {
                for (kinds, k.fast_count..) |kind, i| {
                    std.debug.assert(@backingInt(kind) == i);
                    const f = try k.module.optionalFunction(fast_bases[i]) orelse return false;
                    if (try f.attribute(.max_threads_per_block) < 128) return false;
                    k.fast_fns[i] = f;
                }
                k.fast_count += kinds.len;
                return true;
            }
            pub fn verifyFastReady(k: *const Kernels) bool {
                return k.auto_bf16 == .ready and k.fast_count >= decode_kinds.len + verify_kinds.len;
            }
            pub fn verifyM16Ready(k: *const Kernels) bool {
                return k.auto_bf16 == .ready and k.fast_count > @backingInt(wo.FastKind.bf16_k512_m16);
            }
            /// Missing verifier symbols leave the original M=1 path usable.
            pub fn prepareBf16Decode(k: *Kernels) !bool {
                if (k.auto_bf16 != .pending) return false;
                k.auto_bf16 = .off;
                if (!try k.resolveGroup(&decode_kinds)) return false;
                // An older image may supply M2/M4/M8 without M16.
                if (try k.resolveGroup(&verify_kinds)) _ = try k.resolveGroup(&.{.bf16_k512_m16});
                k.auto_bf16 = .ready;
                return true;
            }
            /// A failed drain retains the module so queued functions cannot outlive it; the caller owns retry/teardown.
            pub fn close(k: *Kernels, stream: cuda.Stream) !void {
                if (stream.d != k.module.d) return error.WeightOnlyContext;
                try stream.synchronize();
                k.module.unload();
                k.* = undefined;
            }
            pub fn supportsFusedArgmax(k: *const Kernels, p: wo.Params) bool {
                return k.argmax_count == argmax_names.len and p.format == .bf16;
            }
            pub fn encode(k: *const Kernels, stream: cuda.Stream, p: wo.Params, x: View, w: View, s: View, b: View, out: View) !void {
                const mode: Mode = if (k.fast_enabled and p.format != .f16) .fast else if (k.auto_bf16 == .ready and p.format == .bf16 and p.rows == 1) .decode else .scalar;
                return k.launchProjection(stream, p, x, w, s, b, out, .production, 0, mode);
            }
            /// Only target verification uses the K512 plans; same-shape prefills and drafter calls use encode.
            pub fn encodeVerify(k: *const Kernels, stream: cuda.Stream, p: wo.Params, x: View, w: View, s: View, b: View, out: View) !void {
                const ready = switch (p.rows) {
                    2...8 => k.verifyFastReady(),
                    9...16 => k.verifyM16Ready(),
                    else => false,
                };
                if (ready and p.format == .bf16 and p.k >= 512)
                    return k.launchProjection(stream, p, x, w, s, b, out, .production, 0, .decode);
                return k.encode(stream, p, x, w, s, b, out);
            }
            /// Contract images alone expose controls; production cannot select a planted variant.
            pub fn testEncode(k: *const Kernels, stream: cuda.Stream, p: wo.Params, x: View, w: View, s: View, b: View, out: View, control: Control, repetition: c_int) !void {
                return k.launchProjection(stream, p, x, w, s, b, out, control, repetition, .scalar);
            }
            pub fn encodeFast(k: *const Kernels, stream: cuda.Stream, p: wo.Params, x: View, w: View, s: View, b: View, out: View) !void {
                return k.testEncodeFast(stream, p, x, w, s, b, out, .production, 0);
            }
            pub fn testEncodeFast(k: *const Kernels, stream: cuda.Stream, p: wo.Params, x: View, w: View, s: View, b: View, out: View, control: Control, repetition: c_int) !void {
                return k.launchProjection(stream, p, x, w, s, b, out, control, repetition, .fast);
            }
            const Mode = enum { scalar, fast, decode };
            fn launchProjection(k: *const Kernels, stream: cuda.Stream, p: wo.Params, x: View, w: View, s: View, b: View, out: View, control: Control, repetition: c_int, mode: Mode) !void {
                if (control != .production and !k.controls) return error.WeightOnlyControl;
                if (stream.d != k.module.d) return error.WeightOnlyContext;
                const d = stream.d;
                const ranges = [_]wo.Range{ try x.range(d), try w.range(d), try s.range(d), try b.range(d), try out.range(d) };
                try wo.buffers(p, ranges[0], ranges[1], ranges[2], ranges[3], ranges[4]);
                var args: cuda.Args = .{};
                for (ranges) |v| args.add(@as(u64, @intCast(v.address)));
                args.add(p);
                args.add(repetition);
                if (mode != .scalar) {
                    const plan = wo.fastPlan(p, ranges[0], ranges[1]) orelse return error.WeightOnlyShape;
                    const idx = @as(usize, @backingInt(control)) * fast_bases.len + @as(usize, @backingInt(plan.kind));
                    if (idx < k.fast_count) return cuda.launch.launch(k.fast_fns[idx], .{
                        .grid = .{ .x = @intCast(plan.grid_x), .y = @intCast(plan.grid_y) },
                        .block = .{ .x = @intCast(plan.threads) },
                    }, stream, &args);
                    if (mode == .fast) return error.WeightOnlyControl;
                }
                try cuda.launch.launch(k.fns[@backingInt(control)], .{
                    .grid = .{ .x = @intCast((@as(usize, @intCast(p.n)) + 3) / 4), .y = @intCast(p.rows) },
                    .block = .{ .x = 128 },
                }, stream, &args);
            }
            pub fn encodeArgmax(k: *const Kernels, stream: cuda.Stream, p: wo.Params, x: View, w: View, parts: View, out: View) !void {
                if (k.argmax_count != argmax_names.len) return error.WeightOnlyArgmaxUnavailable;
                if (stream.d != k.module.d) return error.WeightOnlyContext;
                const d = stream.d;
                const rx = try x.range(d);
                const rw = try w.range(d);
                const rp = try parts.range(d);
                const ro = try out.range(d);
                const plan = try wo.argmaxPlan(p, rx, rw);
                try wo.argmaxBuffers(p, rx, rw, rp, ro, plan.parts_u32_cuda * 4, 16);
                var args1: cuda.Args = .{};
                args1.add(@as(u64, @intCast(rx.address)));
                args1.add(@as(u64, @intCast(rw.address)));
                args1.add(@as(u64, @intCast(rp.address)));
                args1.add(p);
                args1.add(plan.meta);
                try cuda.launch.launch(k.argmax_fns[@backingInt(plan.kind)], .{
                    .grid = .{ .x = @intCast(plan.grid_x), .y = @intCast(plan.grid_y) },
                    .block = .{ .x = 128 },
                }, stream, &args1);
                var args2: cuda.Args = .{};
                args2.add(@as(u64, @intCast(rp.address)));
                args2.add(@as(u64, @intCast(ro.address)));
                args2.add(p.rows);
                args2.add(plan.meta.num_parts);
                try cuda.launch.launch(k.argmax_fns[5], .{
                    .grid = .{ .x = @intCast(p.rows) },
                    .block = .{ .x = 128 },
                }, stream, &args2);
            }
        };
    };
}
