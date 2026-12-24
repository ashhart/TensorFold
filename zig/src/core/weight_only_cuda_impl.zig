//! Shared launch adapter instantiated in its owning core or native family module.
const std = @import("std");
pub fn Adapter(comptime wo: type, comptime cuda: type) type {
    return struct {
        pub const Control = enum(u3) { production, nan, repeat, tail, sums };
        pub const Options = struct { fast: ?bool = false, fused_argmax: bool = false, tc_prefill: bool = false };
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
        /// F16-weight row tiles in wo.F16Plan's index order; production only.
        pub const f16_names = @import("weight_only_projection_names.zig").f16_tiles;
        /// Input permutation followed by one BF16 and one F16 kernel per wide tile.
        pub const wide_names = @import("weight_only_projection_names.zig").wide;
        /// BF16 and F16 wide tiles for regrouped weights.
        pub const wide4_names = @import("weight_only_projection_names.zig").wide4;
        /// Split BF16 and F16 kernels followed by the ordered sum.
        pub const split_names = @import("weight_only_projection_names.zig").split;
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
            f16_fns: [f16_names.len]cuda.Function = undefined,
            f16_count: usize = 0,
            wide_fns: [wide_names.len]cuda.Function = undefined,
            wide_count: usize = 0,
            wide_device: wo.WideDevice = .{},
            wide4_fns: [wide4_names.len]cuda.Function = undefined,
            wide4_count: usize = 0,
            split_fns: [split_names.len]cuda.Function = undefined,
            split_count: usize = 0,
            // Only the Qwen4 loader may promote an unset override after checking device and weights.
            auto_bf16: enum { off, pending, ready } = .off,
            argmax_fns: [argmax_names.len]cuda.Function = undefined,
            argmax_count: usize = 0,
            tc_fn: ?cuda.Function = null,
            /// Older projection images may lack individual tile kernels.
            pub fn optionalFunction(self: *const Kernels, name: [:0]const u8) !?cuda.Function {
                return self.module.optionalFunction(name);
            }
            /// Only absence opts into device selection; explicit values use the strict registry parser.
            pub fn fastOverride(raw: ?[]const u8) !?bool {
                if (raw == null) return null;
                return try @import("sys").environment.value(bool, "TF_QWEN4_FAST_PROJ", raw, false);
            }
            pub fn load(d: *const cuda.Driver, image: []const u8, controls: bool) !Kernels {
                return loadWithOptions(d, image, controls, .{
                    .fast = try fastOverride(@import("sys").environment.rawText("TF_QWEN4_FAST_PROJ")),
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
                if (out.fast_enabled) {
                    // An image without the F16 tiles keeps the reference kernel for F16 weights.
                    for (f16_names, 0..) |name, i| {
                        out.f16_fns[i] = try out.optionalFunction(name) orelse break;
                        if (try out.f16_fns[i].attribute(.max_threads_per_block) < 128) return error.WeightOnlyThreads;
                        out.f16_count = i + 1;
                    }
                }
                if (out.fast_enabled) {
                    // An image without the wide tiles keeps the row tiles for every pass.
                    for (wide_names, 0..) |name, i| {
                        out.wide_fns[i] = try out.optionalFunction(name) orelse break;
                        const threads: c_int = if (i == 0) wo.wide_permute_threads else 128;
                        if (try out.wide_fns[i].attribute(.max_threads_per_block) < threads) return error.WeightOnlyThreads;
                        out.wide_count = i + 1;
                    }
                    if (out.wide_count == wide_names.len) out.wide_device = try wideDevice(d, out.wide_fns[1..]);
                    // An image without the regrouped-weight tiles keeps the wide tiles above.
                    if (out.wide_count == wide_names.len) for (wide4_names, 0..) |name, i| {
                        out.wide4_fns[i] = try out.optionalFunction(name) orelse break;
                        if (try out.wide4_fns[i].attribute(.max_threads_per_block) < 128) return error.WeightOnlyThreads;
                        out.wide4_count = i + 1;
                    };
                    // An image without the split tiles keeps the row tiles for matrices of few outputs.
                    for (split_names, 0..) |name, i| {
                        out.split_fns[i] = try out.optionalFunction(name) orelse break;
                        const threads = try out.split_fns[i].attribute(.max_threads_per_block);
                        if (threads < 128 or (i == 2 and threads < wo.split_finish_threads)) return error.WeightOnlyThreads;
                        out.split_count = i + 1;
                    }
                }
                if (opts.tc_prefill) {
                    if (try out.optionalFunction("tf_qwen4_tc_bf16_gemm")) |f| {
                        if (try f.attribute(.max_threads_per_block) >= 256) out.tc_fn = f;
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
                if (k.fast_enabled and p.format == .f16 and k.f16_count == f16_names.len) {
                    if (try k.encodeF16(stream, p, x, w, s, b, out)) return;
                }
                const mode: Mode = if (k.fast_enabled and p.format != .f16) .fast else if (k.auto_bf16 == .ready and p.format == .bf16 and p.rows == 1) .decode else .scalar;
                return k.launchProjection(stream, p, x, w, s, b, out, .production, 0, mode);
            }
            /// Use the lowest occupancy across the available tile kernels.
            fn wideDevice(d: *const cuda.Driver, tiles: []const cuda.Function) !wo.WideDevice {
                if (!@hasDecl(cuda, "abi")) return .{};
                var device: cuda.abi.Device = 0;
                try d.check(d.api.cuCtxGetDevice(&device), "cuCtxGetDevice");
                var sms: c_int = 0;
                try d.check(d.api.cuDeviceGetAttribute(&sms, .multiprocessor_count, device), "cuDeviceGetAttribute");
                var resident: usize = std.math.maxInt(usize);
                for (tiles) |f| resident = @min(resident, try f.occupancy(128, 0));
                return .{ .sms = @intCast(@max(sms, 0)), .resident = resident };
            }
            pub fn hasTcPrefill(k: *const Kernels) bool {
                return k.tc_fn != null;
            }
            /// Opt-in native BF16 Tensor Core GEMM (m16n8k16) for prompt rows >= 16 and K % 32 == 0.
            pub fn encodeTcPrefill(k: *const Kernels, stream: cuda.Stream, p: wo.Params, x: View, w: View, s: View, b: View, out: View) !bool {
                const f = k.tc_fn orelse return false;
                if (p.format != .bf16 or p.rows < wo.tc_min_rows or p.rows > wo.tc_max_rows or @mod(p.k, 32) != 0) return false;
                if (stream.d != k.module.d) return error.WeightOnlyContext;
                const d = stream.d;
                const ranges = [_]wo.Range{ try x.range(d), try w.range(d), try s.range(d), try b.range(d), try out.range(d) };
                if (((ranges[0].address | ranges[1].address) & 15) != 0) return false;
                try wo.buffersRows(p, wo.tc_max_rows, ranges[0], ranges[1], ranges[2], ranges[3], ranges[4]);
                const m: usize = @intCast(p.rows);
                const n: usize = @intCast(p.n);
                const tiles = ((m + 63) / 64) * ((n + 127) / 128);
                var args: cuda.Args = .{};
                args.add(@as(u64, @intCast(ranges[0].address)));
                args.add(@as(u64, @intCast(ranges[1].address)));
                args.add(@as(u64, @intCast(ranges[4].address)));
                args.add(p.rows);
                args.add(p.n);
                args.add(p.k);
                try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(tiles) }, .block = .{ .x = 256 } }, stream, &args);
                return true;
            }
            pub fn hasWide(k: *const Kernels) bool {
                return k.fast_enabled and k.wide_count == wide_names.len;
            }
            pub fn hasWide4(k: *const Kernels) bool {
                return k.hasWide() and k.wide4_count == wide4_names.len;
            }
            /// Whether encodeWide takes this pass on a wide tile (wo.widePlan), so regrouping `w` pays.
            pub fn takesWide(k: *const Kernels, p: wo.Params, w: View) bool {
                if (!k.hasWide4()) return false;
                const range = w.range(k.module.d) catch return false;
                return wo.widePlan(p, range, k.wide_device) != null;
            }
            /// Regroup matrix w into the caller's buffer for wide tiles.
            pub fn encodeRegroup(k: *const Kernels, stream: cuda.Stream, p: wo.Params, w: View, to: View) !bool {
                if (!k.hasWide4()) return false;
                if (stream.d != k.module.d) return error.WeightOnlyContext;
                const bytes = wo.regroupedBytes(p) orelse return false;
                const from = try w.range(stream.d);
                const copy = try to.range(stream.d);
                if (from.len < bytes or (from.address & 1) != 0) return false;
                if (copy.len < bytes or (copy.address & 15) != 0) return error.WeightOnlyBuffer;
                var args: cuda.Args = .{};
                args.add(@as(u64, @intCast(from.address)));
                args.add(@as(u64, @intCast(copy.address)));
                args.add(p.n);
                args.add(p.k);
                try cuda.launch.launch(k.wide_fns[0], .{
                    .grid = .{ .x = @intCast((bytes / 2 + wo.wide_permute_threads - 1) / wo.wide_permute_threads) },
                    .block = .{ .x = wo.wide_permute_threads },
                }, stream, &args);
                return true;
            }
            pub fn hasSplit(k: *const Kernels) bool {
                return k.hasWide() and k.split_count == split_names.len;
            }
            /// Project narrow outputs by independent groups, then reduce in order.
            pub fn encodeSplit(k: *const Kernels, stream: cuda.Stream, p: wo.Params, x: View, w: View, s: View, b: View, out: View, permuted: View, sums: View) !bool {
                if (!k.hasSplit()) return false;
                if (stream.d != k.module.d) return error.WeightOnlyContext;
                const d = stream.d;
                const ranges = [_]wo.Range{ try x.range(d), try w.range(d), try s.range(d), try b.range(d), try out.range(d) };
                try wo.buffersRows(p, wo.prompt_rows, ranges[0], ranges[1], ranges[2], ranges[3], ranges[4]);
                if (wo.splitPlan(p, ranges[1]) == null) return false;
                const xp = try permuted.range(d);
                const gs = try sums.range(d);
                // A grid holding a block per multiprocessor is the wide tile's: encodeWide follows this call.
                if (k.hasWide() and wo.wideFills(p, k.wide_device)) {
                    if (wo.widePlan(p, ranges[1], k.wide_device)) |wide| {
                        if (xp.len >= wide.permuted_bytes and (xp.address & 15) == 0) return false;
                    }
                }
                // Reuse the same scratch for consecutive slices on this stream.
                const per = wo.splitSliceRows(p);
                const widest = wo.splitSlice(p, per);
                if (xp.len < widest.permuted_bytes or (xp.address & 15) != 0 or gs.len < widest.sums_bytes or (gs.address & 3) != 0) return false;
                const rows: usize = @intCast(p.rows);
                const width: usize = @intCast(p.k);
                const outputs: usize = @intCast(p.n);
                var from: usize = 0;
                while (from < rows) : (from += per) {
                    const plan = wo.splitSlice(p, @min(per, rows - from));
                    const m: @TypeOf(p.rows) = @intCast(@min(per, rows - from));
                    var regroup: cuda.Args = .{};
                    regroup.add(@as(u64, @intCast(ranges[0].address + from * width * 2)));
                    regroup.add(@as(u64, @intCast(xp.address)));
                    regroup.add(m);
                    regroup.add(p.k);
                    try cuda.launch.launch(k.wide_fns[0], .{
                        .grid = .{ .x = @intCast(plan.permute_blocks) },
                        .block = .{ .x = wo.wide_permute_threads },
                    }, stream, &regroup);
                    var args: cuda.Args = .{};
                    args.add(@as(u64, @intCast(xp.address)));
                    args.add(@as(u64, @intCast(ranges[1].address)));
                    args.add(@as(u64, @intCast(gs.address)));
                    args.add(m);
                    args.add(p.n);
                    args.add(p.k);
                    try cuda.launch.launch(k.split_fns[if (plan.f16) 1 else 0], .{
                        .grid = .{ .x = @intCast(plan.grid_x), .y = @intCast(plan.grid_y), .z = @intCast(plan.grid_z) },
                        .block = .{ .x = @intCast(plan.threads) },
                    }, stream, &args);
                    var finish: cuda.Args = .{};
                    finish.add(@as(u64, @intCast(gs.address)));
                    finish.add(@as(u64, @intCast(ranges[4].address + from * outputs * 2)));
                    finish.add(@as(c_int, @intCast(plan.cells)));
                    finish.add(@as(c_int, @intCast(plan.grid_z)));
                    try cuda.launch.launch(k.split_fns[2], .{
                        .grid = .{ .x = @intCast(plan.finish_blocks) },
                        .block = .{ .x = wo.split_finish_threads },
                    }, stream, &finish);
                }
                return true;
            }
            /// Queue a wide projection or return false for the standard path.
            pub fn encodeWide(k: *const Kernels, stream: cuda.Stream, p: wo.Params, x: View, w: View, s: View, b: View, out: View, permuted: View, regrouped: ?View) !bool {
                if (!k.hasWide()) return false;
                if (stream.d != k.module.d) return error.WeightOnlyContext;
                const d = stream.d;
                const ranges = [_]wo.Range{ try x.range(d), try w.range(d), try s.range(d), try b.range(d), try out.range(d) };
                try wo.buffersRows(p, wo.prompt_rows, ranges[0], ranges[1], ranges[2], ranges[3], ranges[4]);
                var plan = wo.widePlan(p, ranges[1], k.wide_device) orelse return false;
                const xp = try permuted.range(d);
                if (xp.len < plan.permuted_bytes or (xp.address & 15) != 0) return false;
                var copy: ?wo.Range = null;
                if (regrouped) |view| if (k.hasWide4()) {
                    const wp = try view.range(d);
                    if (wo.wide4Plan(p, ranges[1], wp, k.wide_device)) |wide4| {
                        plan = wide4;
                        copy = wp;
                    }
                };
                var regroup: cuda.Args = .{};
                regroup.add(@as(u64, @intCast(ranges[0].address)));
                regroup.add(@as(u64, @intCast(xp.address)));
                regroup.add(p.rows);
                regroup.add(p.k);
                try cuda.launch.launch(k.wide_fns[0], .{
                    .grid = .{ .x = @intCast(plan.permute_blocks) },
                    .block = .{ .x = wo.wide_permute_threads },
                }, stream, &regroup);
                var args: cuda.Args = .{};
                args.add(@as(u64, @intCast(xp.address)));
                args.add(@as(u64, @intCast(if (copy) |wp| wp.address else ranges[1].address)));
                args.add(@as(u64, @intCast(ranges[4].address)));
                args.add(p.rows);
                args.add(p.n);
                args.add(p.k);
                const tile = std.mem.indexOfScalar(usize, if (copy != null) &wo.wide4_tile_rows else &wo.wide_tile_rows, plan.tile_rows).?;
                const f = if (copy != null) k.wide4_fns[2 * tile + @intFromBool(plan.f16)] else k.wide_fns[1 + 2 * tile + @intFromBool(plan.f16)];
                try cuda.launch.launch(f, .{
                    .grid = .{ .x = @intCast(plan.grid_x), .y = @intCast(plan.grid_y) },
                    .block = .{ .x = @intCast(plan.threads) },
                }, stream, &args);
                return true;
            }
            /// F16 weights on the row tiles; false when the shape has no tile and the reference kernel must run.
            fn encodeF16(k: *const Kernels, stream: cuda.Stream, p: wo.Params, x: View, w: View, s: View, b: View, out: View) !bool {
                if (stream.d != k.module.d) return error.WeightOnlyContext;
                const d = stream.d;
                const ranges = [_]wo.Range{ try x.range(d), try w.range(d), try s.range(d), try b.range(d), try out.range(d) };
                try wo.buffers(p, ranges[0], ranges[1], ranges[2], ranges[3], ranges[4]);
                const plan = wo.f16Plan(p, ranges[0], ranges[1]) orelse return false;
                var args: cuda.Args = .{};
                for (ranges) |v| args.add(@as(u64, @intCast(v.address)));
                args.add(p);
                args.add(@as(c_int, 0));
                try cuda.launch.launch(k.f16_fns[plan.index], .{
                    .grid = .{ .x = @intCast(plan.grid_x), .y = @intCast(plan.grid_y) },
                    .block = .{ .x = @intCast(plan.threads) },
                }, stream, &args);
                return true;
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
