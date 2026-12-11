//! TF_QWEN4_GPU_BW_STATE=1 (= "abdae": a again after d) or a string of the letters "abcde", run in that order.
const std = @import("std");
const sys = @import("sys");
const probe = @import("gpu_bw_probe.zig");
const moe = @import("metal_moe.zig");

/// TfWeightOnly as tf_wo_mlx8_gemv_wide reads it (rows, n and k).
const Wide = extern struct { rows: c_int = 1, n: c_int, k: c_int, format: c_int = 2, group: c_int = 64, scale_kind: c_int = 0, r0: c_int = 0, r1: c_int = 0, global_scale: f32 = 1 };
const mb = 512;
/// Where section e's FP8 scales lie in the code buffer.
const scales_at = 256 << 20;
const small = 8192;
const cap = 4096;

fn nap(ns: u64) void {
    if (ns == 0) return;
    const t: std.c.timespec = .{ .sec = @intCast(ns / std.time.ns_per_s), .nsec = @intCast(ns % std.time.ns_per_s) };
    _ = std.c.nanosleep(&t, null);
}

fn seconds(from: u64, to: u64) f64 {
    return @as(f64, @floatFromInt(to -| from)) * 1e-9;
}

/// Sorted samples: the value at fraction `f` of the way through.
fn at(sorted: []const f64, f: f64) f64 {
    if (sorted.len == 0) return 0;
    return sorted[@min(sorted.len - 1, @as(usize, @intFromFloat(f * @as(f64, @floatFromInt(sorted.len)))))];
}

/// A projection's kernel: the probe's, the engine's tf_wo_mlx8_gemv_wide, the engine's qwen4_mlx8_gemv_tg32.
const Kernel = enum { mlx8, wide, tg32 };

/// Runs the sections the switch asks for.
pub fn run(comptime M: type, device: M.Device, wide: ?M.Pipeline, narrow: ?M.Pipeline, experts: ?*const moe.Kernels(M)) void {
    const text = (sys.environment.path("TF_QWEN4_GPU_BW_STATE", sys.environment.rawText("TF_QWEN4_GPU_BW_STATE")) catch null) orelse return;
    if (std.mem.eql(u8, text, "0")) return;
    const what = if (std.mem.eql(u8, text, "1")) "abdae" else text;
    const S = State(M);
    var s = S.init(device, wide, narrow) catch |err| return std.debug.print("QWEN4_GPU_BW_STATE off: {s}\n", .{@errorName(err)});
    defer s.deinit();
    const t0 = probe.nowNs();
    std.debug.print("QWEN4_GPU_BW_STATE on: sections={s} mb={d} engine_kernel={d} thermal={d}\n", .{ what, mb, @intFromBool(wide != null), S.thermal() });
    for (what) |c| {
        switch (c) {
            'a' => s.shapes(),
            'b' => s.idles(),
            'c' => s.bursts(),
            'd' => s.sustained(),
            'e' => if (experts) |k| s.routed(k) else continue,
            else => continue,
        }
        std.debug.print("QWEN4_GPU_BW_STATE {c} done elapsed_s={d:.1} thermal={d}\n", .{ c, seconds(t0, probe.nowNs()), S.thermal() });
    }
}

fn State(comptime M: type) type {
    return struct {
        const Self = @This();
        /// `times` dispatches of one projection of `cols` columns of `k` codes by `kernel`.
        const Call = struct { kernel: Kernel = .mlx8, k: u32 = 2048, cols: u32, times: u32 = 1 };
        device: M.Device,
        queue: M.Queue,
        side: M.Queue,
        pipe: M.Pipeline,
        warm: M.Pipeline,
        wide: ?M.Pipeline,
        narrow: ?M.Pipeline,
        /// Codes, x, scales, biases, outputs, the filler's scratch, expert ids 0, 1, ...
        bufs: [7]M.Buffer,
        keep: []u32,
        samples: []f64,

        fn init(device: M.Device, wide: ?M.Pipeline, narrow: ?M.Pipeline) !Self {
            const bytes: usize = mb << 20;
            var s: Self = .{ .device = device, .queue = undefined, .side = undefined, .pipe = undefined, .warm = undefined, .wide = wide, .narrow = narrow, .bufs = undefined, .keep = &.{}, .samples = &.{} };
            const lib = try M.Library.fromSource(device, "#define FP4 0\n" ++ probe.source, M.CompileOptions.mlx());
            defer lib.deinit();
            s.pipe = try M.Pipeline.init(device, lib, "tf_qwen4_bw", false);
            errdefer s.pipe.deinit();
            if (s.pipe.simdWidth() != 32) return error.Qwen4ProbeSimdWidth;
            const warm_lib = try M.Library.fromSource(device, @import("gpu_warm.zig").kernel, M.CompileOptions.mlx());
            defer warm_lib.deinit();
            s.warm = try M.Pipeline.init(device, warm_lib, "tf_qwen4_warm", false);
            errdefer s.warm.deinit();
            s.queue = try device.queue();
            errdefer s.queue.deinit();
            s.side = try device.queue();
            errdefer s.side.deinit();
            var made: usize = 0;
            errdefer for (s.bufs[0..made]) |b| b.deinit();
            for ([_]usize{ bytes, 8192 * 2, bytes / 32, bytes / 32, bytes / 64, 4 << 20, 4096 }) |size| {
                s.bufs[made] = try device.buffer(size, M.ResourceOptions.shared);
                made += 1;
            }
            s.keep = try std.heap.page_allocator.alloc(u32, bytes / 256);
            errdefer std.heap.page_allocator.free(s.keep);
            s.samples = try std.heap.page_allocator.alloc(f64, cap);
            const scales: [*]u16 = @ptrCast(@alignCast(s.bufs[2].contents()));
            const biases: [*]u16 = @ptrCast(@alignCast(s.bufs[3].contents()));
            const x: [*]u16 = @ptrCast(@alignCast(s.bufs[1].contents()));
            probe.fill(s.bufs[0].contents()[0..bytes], scales[0 .. bytes / 64], biases[0 .. bytes / 64], x[0..8192]);
            // e: the experts' FP8 scales (0.5 to 3.75) in a stretch of the code buffer, and ids that name the slots.
            for (s.bufs[0].contents()[scales_at..][0 .. 72 << 16], 0..) |*v, i| v.* = 0x30 + @as(u8, @intCast(i % 24));
            const ids: [*]u32 = @ptrCast(@alignCast(s.bufs[6].contents()));
            for (0..1024) |i| ids[i] = @intCast(i);
            return s;
        }

        fn deinit(s: *Self) void {
            std.heap.page_allocator.free(s.samples);
            std.heap.page_allocator.free(s.keep);
            for (s.bufs) |b| b.deinit();
            s.side.deinit();
            s.queue.deinit();
            s.warm.deinit();
            s.pipe.deinit();
        }

        fn thermal() isize {
            const info = M.objc.msg(M.objc.Id, M.objc.class("NSProcessInfo"), "processInfo", .{});
            return M.objc.msg(isize, info, "thermalState", .{});
        }

        /// Encodes and commits one command buffer; the caller's autorelease pool keeps it.
        fn commit(s: *Self, c: Call) M.CommandBuffer {
            const cb = s.queue.commandBuffer();
            const e = cb.compute(.serial);
            if (c.kernel != .mlx8) {
                const p: Wide = .{ .n = @intCast(c.cols), .k = @intCast(c.k) };
                const repetition: c_int = 0;
                const per: u32 = if (c.kernel == .wide) 16 else 4;
                e.setPipeline(if (c.kernel == .wide) s.wide.? else s.narrow.?);
                for ([_]usize{ 1, 0, 2, 3, 4 }, 0..) |b, i| e.setBuffer(s.bufs[b], 0, i);
                e.setBytes(std.mem.asBytes(&p), 5);
                if (c.kernel == .wide) e.setBytes(std.mem.asBytes(&repetition), 6);
                for (0..c.times) |_| e.dispatchGroups(M.Size.of((c.cols + per - 1) / per, 1, 1), M.Size.of(per * 8, 1, 1));
            } else {
                const p: probe.Args = .{ .k = c.k, .cols = c.cols, .mode = 2, .tail = 0 };
                e.setPipeline(s.pipe);
                for (s.bufs[0..5], 0..) |b, i| e.setBuffer(b, 0, i);
                e.setBytes(std.mem.asBytes(&p), 5);
                for (0..c.times) |_| e.dispatchGroups(M.Size.of((c.cols + 3) / 4, 1, 1), M.Size.of(32, 1, 1));
            }
            e.end();
            M.objc.msg(void, cb.id, "commit", .{});
            return cb;
        }

        fn gpuSeconds(cb: M.CommandBuffer) f64 {
            return M.objc.msg(f64, cb.id, "GPUEndTime", .{}) - M.objc.msg(f64, cb.id, "GPUStartTime", .{});
        }

        /// One command buffer, waited for: its GPU seconds and the wall seconds from commit to completion.
        fn once(s: *Self, c: Call) [2]f64 {
            const pool = M.objc.Pool.push();
            defer pool.pop();
            const t0 = probe.nowNs();
            const cb = s.commit(c);
            M.objc.msg(void, cb.id, "waitUntilCompleted", .{});
            return .{ gpuSeconds(cb), seconds(t0, probe.nowNs()) };
        }

        /// One of TF_QWEN4_GPU_WARM's fillers of `threads` GPU threads on the second queue, waited for; GPU seconds.
        fn filler(s: *Self, threads: usize) f64 {
            const pool = M.objc.Pool.push();
            defer pool.pop();
            const cb = s.side.commandBuffer();
            const e = cb.compute(.serial);
            e.setPipeline(s.warm);
            e.setBuffer(s.bufs[5], 0, 0);
            e.dispatchGroups(M.Size.of(threads / 32, 1, 1), M.Size.of(32, 1, 1));
            e.end();
            M.objc.msg(void, cb.id, "commit", .{});
            M.objc.msg(void, cb.id, "waitUntilCompleted", .{});
            return gpuSeconds(cb);
        }

        fn has(s: *const Self, kernel: Kernel) bool {
            return switch (kernel) {
                .mlx8 => true,
                .wide => s.wide != null,
                .tg32 => s.narrow != null,
            };
        }

        /// The kernel sections b and c time: the engine's (TF_QWEN4_TG32's when that is on), else the probe's.
        fn engine(s: *const Self) Kernel {
            if (@import("metal_tg32.zig").bits() & 1 != 0 and s.narrow != null) return .tg32;
            return if (s.wide != null) .wide else .mlx8;
        }

        fn rate(c: Call, gpu_seconds: f64) f64 {
            return if (gpu_seconds > 0) @as(f64, @floatFromInt(@as(u64, c.cols) * c.k)) * 1e-9 / gpu_seconds else 0;
        }

        /// a: the engine's kernels beside the probe's at three of the model's shapes.
        fn shapes(s: *Self) void {
            const rounds = 9;
            const kernels = [_]Kernel{ .mlx8, .wide, .tg32 };
            const Shape = struct { name: []const u8, cols: u32, k: u32 };
            const out16: [*]const u16 = @ptrCast(@alignCast(s.bufs[4].contents()));
            const out32: [*]const u32 = @ptrCast(@alignCast(s.bufs[4].contents()));
            const list = [_]Shape{
                .{ .name = "head", .cols = 248320, .k = 2048 },  .{ .name = "gdn_qkv", .cols = 8192, .k = 2048 },
                .{ .name = "gdn_out", .cols = 2048, .k = 4096 }, .{ .name = "mixer_down", .cols = 256, .k = 8192 },
                .{ .name = "mixer_up", .cols = 8192, .k = 256 },
            };
            for (list) |shape| {
                var gpu: [kernels.len][rounds]f64 = undefined;
                var wall: [kernels.len][rounds]f64 = undefined;
                var same: [kernels.len]i32 = @splat(1);
                for (0..rounds + 1) |round| for (kernels, 0..) |kernel, ki| {
                    if (!s.has(kernel)) continue;
                    const t = s.once(.{ .kernel = kernel, .k = shape.k, .cols = shape.cols });
                    if (round > 0) {
                        gpu[ki][round - 1] = t[0];
                        wall[ki][round - 1] = t[1];
                    }
                    if (ki == 0) {
                        @memcpy(s.keep[0..shape.cols], out32[0..shape.cols]);
                        continue;
                    }
                    for (s.keep[0..shape.cols], out16[0..shape.cols]) |a, b| {
                        if (a != b) same[ki] = 0;
                    }
                };
                for (kernels, 0..) |kernel, ki| {
                    if (!s.has(kernel)) continue;
                    const c: Call = .{ .kernel = kernel, .k = shape.k, .cols = shape.cols };
                    std.mem.sort(f64, &gpu[ki], {}, std.sort.asc(f64));
                    std.mem.sort(f64, &wall[ki], {}, std.sort.asc(f64));
                    std.debug.print("QWEN4_GPU_BW_STATE a shape={s} k={d} cols={d} kernel={s} tg_threads={d} gpu_ms={d:.3} gpu_ms_range={d:.3}-{d:.3} wall_ms={d:.3} gw_s={d:.1} gw_s_best={d:.1}", .{ shape.name, shape.k, shape.cols, @tagName(kernel), @as(u32, if (kernel == .wide) 128 else 32), gpu[ki][rounds / 2] * 1e3, gpu[ki][0] * 1e3, gpu[ki][rounds - 1] * 1e3, wall[ki][rounds / 2] * 1e3, rate(c, gpu[ki][rounds / 2]), rate(c, gpu[ki][0]) });
                    if (ki != 0) std.debug.print(" same={d}", .{same[ki]});
                    std.debug.print("\n", .{});
                }
            }
        }

        /// e: the experts' kernels, fast against serial, at the decode's slot count and at eight times it.
        fn routed(s: *Self, k: *const moe.Kernels(M)) void {
            const rounds = 9;
            const Shape = struct { name: []const u8, n: i32, k: i32 };
            const forms = [_]moe.Form{ .fast, .fast32, .{ .serial = 1 }, .serial32, .{ .serial = 2 }, .{ .serial = 4 } };
            const B = moe.Kernels(M).Buf;
            const out16: [*]const u16 = @ptrCast(@alignCast(s.bufs[4].contents()));
            const keep: [*]u16 = @ptrCast(@alignCast(s.keep.ptr));
            for ([_]Shape{ .{ .name = "down", .n = 2048, .k = 512 }, .{ .name = "gate_up", .n = 512, .k = 2048 } }) |shape| for ([_]i32{ 9, 72 }) |slots| {
                const args: moe.ExpertsArgs = .{ .slots = slots, .n = shape.n, .k = shape.k, .group = 64, .repeat = slots, .use_map = 0, .use_gs_buf = 0, .w_stride_bytes = @intCast(@divExact(shape.n * shape.k, 2)), .s_stride_bytes = @intCast(@divExact(shape.n * shape.k, 16)), .global_scale = 1.0 / 64.0 };
                const outs: usize = @intCast(slots * shape.n);
                const weights: f64 = @floatFromInt(slots * shape.n * shape.k);
                var gpu: [forms.len][rounds]f64 = undefined;
                var same: [forms.len]i32 = @splat(1);
                s.before(true);
                for (0..rounds + 1) |round| for (forms, 0..) |form, fi| {
                    const pool = M.objc.Pool.push();
                    defer pool.pop();
                    const cb = s.queue.commandBuffer();
                    const e = cb.compute(.serial);
                    k.encodeForm(e, form, B{ .buffer = s.bufs[1] }, B{ .buffer = s.bufs[0] }, B{ .buffer = s.bufs[0], .offset = scales_at }, B{ .buffer = s.bufs[6] }, B{ .buffer = s.bufs[6] }, B{ .buffer = s.bufs[6] }, B{ .buffer = s.bufs[4] }, args);
                    e.end();
                    M.objc.msg(void, cb.id, "commit", .{});
                    M.objc.msg(void, cb.id, "waitUntilCompleted", .{});
                    if (round > 0) gpu[fi][round - 1] = gpuSeconds(cb);
                    if (fi == 0) @memcpy(keep[0..outs], out16[0..outs]) else if (!std.mem.eql(u16, keep[0..outs], out16[0..outs])) {
                        same[fi] = 0;
                    }
                };
                for (forms, 0..) |form, fi| {
                    std.mem.sort(f64, &gpu[fi], {}, std.sort.asc(f64));
                    const parts: i32 = switch (form) {
                        .serial => |n| n,
                        .serial32 => 1,
                        else => 0,
                    };
                    const tg: i32 = switch (form) {
                        .serial => |n| 32 * n,
                        .fast32, .serial32 => 32,
                        else => 128,
                    };
                    std.debug.print("QWEN4_GPU_BW_STATE e shape={s} n={d} k={d} slots={d} kernel={s} parts={d} tg_threads={d} threads={d} gpu_ms={d:.3} gpu_ms_range={d:.3}-{d:.3} gw_s={d:.1} gw_s_best={d:.1}", .{ shape.name, shape.n, shape.k, slots, @tagName(form), parts, tg, slots * shape.n * (if (parts == 0) 8 else parts), gpu[fi][rounds / 2] * 1e3, gpu[fi][0] * 1e3, gpu[fi][rounds - 1] * 1e3, weights * 1e-9 / gpu[fi][rounds / 2], weights * 1e-9 / gpu[fi][0] });
                    if (fi != 0) std.debug.print(" same={d}", .{same[fi]});
                    std.debug.print("\n", .{});
                }
            };
        }

        /// A defined state before a row: `hot` after 100 ms of the large projection back to back, else 100 ms idle.
        fn before(s: *Self, hot: bool) void {
            if (!hot) return nap(100 * std.time.ns_per_ms);
            const t0 = probe.nowNs();
            while (probe.nowNs() - t0 < 100 * std.time.ns_per_ms) _ = s.once(.{ .cols = mb << 9 });
        }

        /// The median of a few samples in their order of arrival (not sorted in place).
        fn mid(v: []const f64) f64 {
            var tmp: [16]f64 = undefined;
            const n = @min(v.len, tmp.len);
            if (n == 0) return 0;
            @memcpy(tmp[0..n], v[0..n]);
            std.mem.sort(f64, tmp[0..n], {}, std.sort.asc(f64));
            return tmp[n / 2];
        }

        /// b: the GPU's speed against the idle before a dispatch, entered hot and entered cold.
        fn idles(s: *Self) void {
            const idle_us = [_]?u64{ null, 0, 200, 1000, 5000, 20000 };
            for ([_]u32{ small, mb << 9 }) |cols| for (idle_us) |idle| for ([_]bool{ true, false }) |hot| {
                const c: Call = .{ .kernel = s.engine(), .cols = cols };
                const n: usize = if (cols == small) 32 else 10;
                var gpu: [32]f64 = undefined;
                var wall: [32]f64 = @splat(0);
                var gap: [32]f64 = @splat(0);
                s.before(hot);
                if (idle) |us| {
                    var done = probe.nowNs();
                    for (0..n) |i| {
                        nap(us * std.time.ns_per_us);
                        gap[i] = seconds(done, probe.nowNs());
                        const t = s.once(c);
                        gpu[i] = t[0];
                        wall[i] = t[1];
                        done = probe.nowNs();
                    }
                } else {
                    // q: every command buffer committed before the first has run.
                    const pool = M.objc.Pool.push();
                    defer pool.pop();
                    var cbs: [32]M.CommandBuffer = undefined;
                    for (cbs[0..n]) |*cb| cb.* = s.commit(c);
                    M.objc.msg(void, cbs[n - 1].id, "waitUntilCompleted", .{});
                    for (cbs[0..n], gpu[0..n]) |cb, *g| g.* = gpuSeconds(cb);
                }
                const first = mid(gpu[0..3]);
                const last = mid(gpu[n - 3 .. n]);
                for ([_][]f64{ gpu[0..n], wall[0..n], gap[0..n] }) |v| std.mem.sort(f64, v, {}, std.sort.asc(f64));
                std.debug.print("QWEN4_GPU_BW_STATE b mb={d} kernel={s} from={s} ", .{ cols >> 9, @tagName(c.kernel), if (hot) "hot" else "cold" });
                if (idle) |us| std.debug.print("idle_ms={d:.1} idle_got_ms={d:.3}", .{ @as(f64, @floatFromInt(us)) * 1e-3, gap[n / 2] * 1e3 }) else std.debug.print("idle_ms=q", .{});
                std.debug.print(" n={d} gpu_ms={d:.3} gpu_ms_range={d:.3}-{d:.3} wall_ms={d:.3} gw_s={d:.1} gw_s_best={d:.1} gw_s_first3={d:.1} gw_s_last3={d:.1}\n", .{ n, gpu[n / 2] * 1e3, gpu[0] * 1e3, gpu[n - 1] * 1e3, wall[n / 2] * 1e3, rate(c, gpu[n / 2]), rate(c, gpu[0]), rate(c, first), rate(c, last) });
            };
        }

        /// c: bursts of ten small projections with a gap between them, the gap idle or filled, 0.8 s each.
        fn bursts(s: *Self) void {
            const Variant = struct { idle_us: u64, fill: usize };
            const c: Call = .{ .kernel = s.engine(), .cols = small, .times = 10 };
            const one: Call = .{ .kernel = c.kernel, .cols = small };
            for ([_]Variant{ .{ .idle_us = 0, .fill = 0 }, .{ .idle_us = 1500, .fill = 0 }, .{ .idle_us = 1500, .fill = 1024 }, .{ .idle_us = 1500, .fill = 1 << 20 } }) |v| for ([_]bool{ true, false }) |hot| {
                s.before(hot);
                const t0 = probe.nowNs();
                var n: usize = 0;
                var fills: u64 = 0;
                var fill_gpu: f64 = 0;
                var idle: f64 = 0;
                var now = t0;
                while (n < cap and now - t0 < 800 * std.time.ns_per_ms) : (now = probe.nowNs()) {
                    s.samples[n] = s.once(c)[0] / @as(f64, @floatFromInt(c.times));
                    n += 1;
                    const from = probe.nowNs();
                    if (v.fill == 0) nap(v.idle_us * std.time.ns_per_us);
                    while (v.fill != 0 and probe.nowNs() - from < v.idle_us * std.time.ns_per_us) {
                        fill_gpu += s.filler(v.fill);
                        fills += 1;
                    }
                    idle += seconds(from, probe.nowNs());
                }
                const all = s.samples[0..n];
                const first = mid(all[0..@min(n, 5)]);
                const last = mid(all[n -| 15..n]);
                std.mem.sort(f64, all, {}, std.sort.asc(f64));
                const count: f64 = @floatFromInt(@max(n, 1));
                std.debug.print("QWEN4_GPU_BW_STATE c mb=16 kernel={s} burst={d} from={s} idle_ms={d:.1} filler_threads={d} bursts={d} idle_got_ms={d:.3} fills_per_idle={d:.1} fill_gpu_us={d:.0} gpu_ms={d:.3} gpu_ms_p10_p90={d:.3}-{d:.3} gw_s={d:.1} gw_s_best={d:.1} gw_s_first5={d:.1} gw_s_last15={d:.1} thermal={d}\n", .{ @tagName(c.kernel), c.times, if (hot) "hot" else "cold", @as(f64, @floatFromInt(v.idle_us)) * 1e-3, v.fill, n, idle / count * 1e3, @as(f64, @floatFromInt(fills)) / count, if (fills > 0) fill_gpu / @as(f64, @floatFromInt(fills)) * 1e6 else 0, at(all, 0.5) * 1e3, at(all, 0.1) * 1e3, at(all, 0.9) * 1e3, rate(one, at(all, 0.5)), rate(one, at(all, 0)), rate(one, first), rate(one, last), thermal() });
            };
        }

        /// d: the large projection back to back from cold: its first twelve dispatches, then a line a second.
        fn sustained(s: *Self) void {
            const c: Call = .{ .cols = mb << 9 };
            s.before(false);
            const t0 = probe.nowNs();
            std.debug.print("QWEN4_GPU_BW_STATE d mb={d} kernel=mlx8 from=cold first_gpu_ms=", .{mb});
            for (0..12) |_| std.debug.print(" {d:.2}", .{s.once(c)[0] * 1e3});
            std.debug.print("\n", .{});
            for (1..21) |second| {
                var n: usize = 0;
                while (n < cap and probe.nowNs() - t0 < second * std.time.ns_per_s) : (n += 1) s.samples[n] = s.once(c)[0];
                const all = s.samples[0..n];
                std.mem.sort(f64, all, {}, std.sort.asc(f64));
                std.debug.print("QWEN4_GPU_BW_STATE d mb={d} kernel=mlx8 s={d} n={d} gpu_ms={d:.3} gpu_ms_range={d:.3}-{d:.3} gw_s={d:.1} gw_s_best={d:.1} thermal={d}\n", .{ mb, second, n, at(all, 0.5) * 1e3, at(all, 0) * 1e3, at(all, 1) * 1e3, rate(c, at(all, 0.5)), rate(c, at(all, 0)), thermal() });
            }
        }
    };
}
