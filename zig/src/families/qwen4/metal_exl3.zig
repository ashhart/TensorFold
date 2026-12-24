//! The shared Metal EXL3 projections drive both dense matrices and GPU-selected expert rows.
const std = @import("std");
const cfg = @import("config.zig");
const Reader = @import("reader.zig").Reader;
const shape = @import("exl3_checkpoint.zig");
const routing = @import("metal_experts.zig");

pub fn Weights(comptime M: type, comptime Ex: type) type {
    return struct {
        const Self = @This();
        const NaxMoe = if (@hasDecl(M, "Pipeline")) @import("metal_exl3_nax.zig").Experts(M) else void;
        const group_count = shape.expert_projections.len;
        a: std.mem.Allocator,
        projections: Ex.Pipelines,
        layers: []M.Buffer,
        work: M.Buffer,
        plane: usize,
        scratch_offset: usize,
        route: ?M.Pipeline = null,
        mix: ?M.Pipeline = null,
        nax_moe: ?NaxMoe = null,

        fn layout(c: *const cfg.Config, rows: usize) !struct { plane: usize, bytes: usize, scratch_offset: usize } {
            const pairs = try std.math.mul(usize, rows, c.top_k);
            const plane = try std.math.mul(usize, pairs, c.intermediate * 2);
            const lowrank_aligned = std.mem.alignForward(usize, c.lowrank, 128);
            const dense_bytes = @max(try Ex.scratchBytes(c.hidden, c.vocab, rows), @max(try Ex.scratchBytes(c.wide(), lowrank_aligned, rows), try Ex.scratchBytes(lowrank_aligned, c.wide(), rows)));
            const projection_bytes = @max(dense_bytes, @max(try Ex.scratchBytes(c.hidden, c.intermediate, pairs), try Ex.scratchBytes(c.intermediate, c.hidden, pairs)));
            // Gate/up are consumed before the expert down projection. Their buffers can share one region.
            const down_row = try std.math.mul(usize, c.hidden, @sizeOf(f32));
            const scratch_offset = @max(try std.math.mul(usize, plane, 2), try std.math.mul(usize, pairs, down_row));
            return .{ .plane = plane, .scratch_offset = scratch_offset, .bytes = try std.math.add(usize, scratch_offset, projection_bytes) };
        }

        pub fn workBytes(c: *const cfg.Config, rows: usize) !usize {
            return (try layout(c, rows)).bytes;
        }

        pub fn bytes(r: *Reader, c: *const cfg.Config, rows: usize) !usize {
            return bytesBudgeted(r, c, rows, 0);
        }

        pub fn bytesBudgeted(r: *Reader, c: *const cfg.Config, rows: usize, cache_bytes: u64) !usize {
            var prob: cfg.Problem = .{};
            const work_bytes = (try layout(c, rows)).bytes;
            if (cache_bytes > 0) {
                const nax_bytes = try @import("metal_exl3_nax.zig").bytesBudgeted(r, c, rows, cache_bytes, &prob);
                return try std.math.add(usize, work_bytes, nax_bytes);
            }
            var total = work_bytes;
            const prefix = r.namespace.prefix();
            for (r.header.keys(), r.header.values()) |key, t| {
                if (!std.mem.startsWith(u8, key, prefix) or std.mem.indexOf(u8, key, ".mlp.experts.") == null) continue;
                total = try std.math.add(usize, total, try @import("metal_exl3_lru.zig").alignUpChecked(t.end - t.begin, 4));
            }
            const desc_count = try std.math.mul(usize, try std.math.mul(usize, c.layers, c.experts), group_count);
            const base = try std.math.add(usize, total, try std.math.mul(usize, desc_count, @sizeOf(Ex.ExpertDescriptor)));
            const nax = if (@import("metal_exl3_nax.zig").bytes(r, c, rows, &prob)) |nb| try std.math.add(usize, work_bytes, nb) else |_| 0;
            return @max(base, nax);
        }

        fn loadLayer(a: std.mem.Allocator, r: *Reader, c: *const cfg.Config, device: M.Device, i: usize, p: *cfg.Problem) !M.Buffer {
            const Entry = struct { data: @import("core").exl3_load.Parts, halves: u16, codebook: shape.Codebook };
            const entries = try a.alloc(Entry, c.experts * group_count);
            defer a.free(entries);
            const desc_size = entries.len * @sizeOf(Ex.ExpertDescriptor);
            var size = desc_size;
            inline for (shape.expert_projections, 0..) |part, j| {
                for (0..c.experts) |id| {
                    var name: [320]u8 = undefined;
                    const stem = try std.fmt.bufPrint(&name, "{s}layers.{d}.mlp.experts.{d}.{s}", .{ r.namespace.prefix(), i, id, part });
                    const group = try r.exl3Parts(stem, if (j == 2) c.hidden else c.intermediate, if (j == 2) c.intermediate else c.hidden, c.quant.exl3_codebook, p);
                    entries[j * c.experts + id] = .{ .data = group.parts, .halves = group.halves, .codebook = group.codebook };
                    for ([_][]const u8{ group.parts.trellis.bytes, group.parts.suh.bytes, group.parts.svh.bytes }) |data| {
                        size = try std.math.add(usize, size, std.mem.alignForward(usize, data.len, 4));
                    }
                }
            }
            const buffer = try device.buffer(size, M.ResourceOptions.shared);
            errdefer buffer.deinit();
            const descriptors = buffer.slice(Ex.ExpertDescriptor, entries.len);
            var at = desc_size;
            for (entries, descriptors, 0..) |entry, *desc, j| {
                const down = j / c.experts == 2;
                desc.* = try Ex.descriptor(.{
                    .trellis = store(buffer, &at, entry.data.trellis.bytes),
                    .suh = store(buffer, &at, entry.data.suh.bytes),
                    .svh = store(buffer, &at, entry.data.svh.bytes),
                    .k = if (down) c.intermediate else c.hidden,
                    .n = if (down) c.hidden else c.intermediate,
                    .width = .{ .halves = entry.halves },
                    .codebook = metalCodebook(entry.codebook),
                });
            }
            return buffer;
        }

        fn metalCodebook(cb: shape.Codebook) @import("core").exl3_format.Codebook {
            return switch (cb) {
                .inst3 => .inst3,
                .mcg => .mcg,
                .mul1 => .mul1,
            };
        }

        fn store(buffer: M.Buffer, at: *usize, data: []const u8) Ex.View {
            const offset = at.*;
            @memcpy(buffer.contents()[offset..][0..data.len], data);
            at.* += std.mem.alignForward(usize, data.len, 4);
            return .{ .buffer = buffer, .offset = offset };
        }

        pub fn load(a: std.mem.Allocator, r: *Reader, g: anytype, rows: usize, p: *cfg.Problem) !Self {
            return loadBudgeted(a, r, g, rows, 0, p);
        }

        pub fn loadBudgeted(a: std.mem.Allocator, r: *Reader, g: anytype, rows: usize, cache_bytes: u64, p: *cfg.Problem) !Self {
            const c = g.c;
            const device = g.backend.device;
            var projections = try Ex.Pipelines.load(device);
            errdefer projections.deinit();
            const memory = try layout(c, rows);
            const work = try g.backend.allocate(memory.bytes);
            errdefer work.deinit();
            const int8_moe = if (comptime @hasField(@TypeOf(g.*), "int8_prefill")) g.int8_prefill.wantsMoe() else false;
            const has_tu = if (comptime @hasDecl(M, "Device") and @hasDecl(M.Device, "tensorUnits")) device.tensorUnits() else false;
            const auto_m4_exl3 = @import("native_admission.zig").requiresMetal4Exl3(c) and has_tu;
            const use_nax = (comptime NaxMoe != void and @hasDecl(M.Queue, "isMetal4")) and (g.backend.metal4_kernels or int8_moe or auto_m4_exl3) and c.experts > 0;
            if (use_nax) {
                const nax_moe = try NaxMoe.loadBudgeted(a, r, g, rows, cache_bytes, p);
                return .{ .a = a, .projections = projections, .layers = &.{}, .work = work, .plane = memory.plane, .scratch_offset = memory.scratch_offset, .nax_moe = nax_moe };
            }
            if (cache_bytes > 0) return error.Qwen4RoutedLayer;
            try @import("native_admission.zig").checkMetal4Exl3(c, false, p);
            const source = @import("limits_sources.zig").exl3_moe_source;
            const lib = try M.Library.fromSource(device, source, M.CompileOptions.mlx());
            defer lib.deinit();
            const route = try M.Pipeline.init(device, lib, "q4_route", false);
            errdefer route.deinit();
            const mix = try M.Pipeline.init(device, lib, "q4_mix_exl3", false);
            errdefer mix.deinit();
            if (route.maxThreads() < routing.dispatch.routeThreads().width or mix.maxThreads() < routing.dispatch.mixThreads().width) return error.Qwen4RouteThreadLimit;
            const layers = try a.alloc(M.Buffer, c.layers);
            errdefer a.free(layers);
            var ready: usize = 0;
            errdefer for (layers[0..ready]) |layer| layer.deinit();
            for (layers, 0..) |*layer, i| {
                layer.* = try loadLayer(a, r, c, device, i, p);
                ready += 1;
            }
            return .{ .a = a, .projections = projections, .layers = layers, .work = work, .plane = memory.plane, .scratch_offset = memory.scratch_offset, .route = route, .mix = mix };
        }

        pub fn isStreaming(s: *const Self) bool {
            return if (comptime NaxMoe != void) (if (s.nax_moe) |*nax| nax.isStreaming() else false) else false;
        }
        pub fn suspendCache(s: *Self, b: anytype) !void {
            if (comptime NaxMoe != void) if (s.nax_moe) |*nax| try nax.suspendCache(b);
        }
        pub fn resumeCache(s: *Self, device: M.Device, b: anytype) !void {
            if (comptime NaxMoe != void) if (s.nax_moe) |*nax| try nax.resumeCache(device, b);
        }
        pub fn stats(s: *const Self) @import("metal_exl3_lru.zig").LruStats {
            return if (comptime NaxMoe != void) (if (s.nax_moe) |*nax| nax.stats() else .{}) else .{};
        }
        pub fn reclaimDeferred(b: anytype) !void {
            if (comptime NaxMoe != void) try NaxMoe.reclaimDeferred(b);
        }

        pub fn deinit(s: *Self, b: anytype) void {
            if (comptime NaxMoe != void) if (s.nax_moe) |*nax| nax.deinit(b);
            for (s.layers) |layer| layer.deinit();
            if (s.layers.len > 0) s.a.free(s.layers);
            if (s.mix) |m| m.deinit();
            if (s.route) |r| r.deinit();
            s.work.deinit();
            s.projections.deinit();
        }

        fn view(t: anytype) Ex.View {
            return .{ .buffer = t.buffer, .offset = t.offset };
        }

        fn scratch(s: *const Self) Ex.View {
            return .{ .buffer = s.work, .offset = s.scratch_offset };
        }

        pub fn project(s: *Self, enc: M.ComputeEncoder, w: anytype, x: anytype, y: anytype) !void {
            try Ex.encode(&s.projections, enc, .{
                .trellis = .{ .buffer = w.weight },
                .suh = .{ .buffer = w.scales },
                .svh = .{ .buffer = w.biases },
                .k = @intCast(w.params.k),
                .n = @intCast(w.params.n),
                .width = .{ .halves = w.exl3_halves },
                .codebook = metalCodebook(w.exl3_codebook),
            }, view(x), view(y), s.scratch(), .{ .count = x.rows, .x_stride = x.width, .y_stride = y.width });
        }

        pub fn forward(s: *Self, g: anytype, layer: usize, x: anytype, logits: anytype, shared_gate: anytype, shared: anytype, picks: anytype, weights: anytype, acts: anytype, y: anytype) !void {
            if (comptime NaxMoe != void) if (s.nax_moe) |*nax|
                return nax.forward(g, layer, x, logits, shared_gate, shared, picks, weights, acts, acts, y);
            const c = g.c;
            const rows = x.rows;
            const pairs = rows * c.top_k;
            const route: routing.Route = .{
                .width = @intCast(c.experts),
                .top = @intCast(c.top_k),
                .rows = @intCast(rows),
                .logits = try routing.checked(logits, rows, c.experts, .bf16),
                .picks = try routing.checked(picks, rows, c.top_k, .i32),
                .weights = try routing.checked(weights, rows, c.top_k, .bf16),
            };
            const down: @TypeOf(x) = .{
                .buffer = s.work,
                .offset = 0,
                .rows = rows,
                .width = c.top_k * c.hidden,
                .kind = .f32,
                .allocation_bytes = try std.math.mul(usize, pairs, c.hidden * @sizeOf(f32)),
            };
            const mix: routing.Mix = .{
                .width = @intCast(c.hidden),
                .rows = route.rows,
                .weights = route.weights,
                .experts = try routing.checked(down, rows, c.top_k * c.hidden, .f32),
                .shared = try routing.checked(shared, rows, c.hidden, .bf16),
                .gate = try routing.checked(shared_gate, rows, 1, .bf16),
                .out = try routing.checked(y, rows, c.hidden, .bf16),
            };
            const enc = try g.backend.commands.?.encoder();
            const weights_buffer = s.layers[layer];
            enc.useResource(weights_buffer, M.ResourceUsage.read);
            enc.setPipeline(s.route.?);
            inline for (.{ logits, picks, weights }, 0..) |t, i| enc.setBuffer(t.buffer, t.offset, i);
            enc.setBytes(std.mem.asBytes(&route), 3);
            const route_grid = routing.dispatch.routeGrid(rows);
            const route_threads = routing.dispatch.routeThreads();
            enc.dispatchThreads(.{ .width = route_grid.width, .height = route_grid.height, .depth = route_grid.depth }, .{ .width = route_threads.width, .height = route_threads.height, .depth = route_threads.depth });
            enc.barrier();
            var act = acts;
            act.rows = pairs;
            act.width = c.intermediate;
            const plane_bytes = pairs * c.intermediate * 2;
            const gate: @TypeOf(x) = .{ .buffer = s.work, .offset = 0, .rows = pairs, .width = c.intermediate, .kind = .bf16, .allocation_bytes = plane_bytes };
            var up = gate;
            up.offset = s.plane;
            const desc_stride = c.experts * @sizeOf(Ex.ExpertDescriptor);
            for ([_]@TypeOf(x){ gate, up }, 0..) |out, j| {
                try Ex.encodeIndexed(&s.projections, enc, .{
                    .descriptors = .{ .buffer = weights_buffer, .offset = j * desc_stride },
                    .count = c.experts,
                    .k = c.hidden,
                    .n = c.intermediate,
                }, view(x), view(out), s.scratch(), .{
                    .count = pairs,
                    .x_stride = c.hidden,
                    .y_stride = c.intermediate,
                    .routes = .{ .ids = view(picks), .repeat = c.top_k },
                });
                enc.barrier();
            }
            var at: usize = 0;
            while (at < pairs) {
                const count = @min(pairs - at, 128);
                try g.swiglu(try gate.subRows(at, count), try up.subRows(at, count), try act.subRows(at, count));
                at += count;
            }
            enc.barrier();
            try Ex.encodeIndexed(&s.projections, enc, .{
                .descriptors = .{ .buffer = weights_buffer, .offset = 2 * desc_stride },
                .count = c.experts,
                .k = c.intermediate,
                .n = c.hidden,
            }, view(act), view(down), s.scratch(), .{
                .output = .f32,
                .count = pairs,
                .x_stride = c.intermediate,
                .y_stride = c.hidden,
                .routes = .{ .ids = view(picks) },
            });
            enc.barrier();
            enc.setPipeline(s.mix.?);
            inline for (.{ down, weights, shared, shared_gate, y }, 0..) |t, i| enc.setBuffer(t.buffer, t.offset, i);
            enc.setBytes(std.mem.asBytes(&mix), 5);
            enc.dispatchThreads(.{ .width = c.hidden, .height = rows }, .{ .width = 128 });
            enc.barrier();
        }

        pub fn forwardRoutedOnly(s: *Self, g: anytype, layer: usize, x: anytype, picks: anytype, weights: anytype, acts: anytype, y: anytype) !void {
            if (comptime NaxMoe != void) if (s.nax_moe) |*nax| {
                if (layer >= nax.layers.items.len or x.rows == 0 or x.rows > nax.max_rows) return error.Qwen4RouterShape;
                _ = try routing.checked(x, x.rows, g.c.hidden, .bf16);
                _ = try routing.checked(picks, x.rows, g.c.top_k, .i32);
                _ = try routing.checked(weights, x.rows, g.c.top_k, .bf16);
                _ = try routing.checked(y, x.rows, g.c.hidden, .bf16);
                if (nax.isStreaming()) {
                    const cmd = g.backend.commands orelse return error.Qwen4RoutedLayer;
                    const picks_cb = (cmd.active orelse return error.Qwen4RoutedLayer).retain();
                    defer picks_cb.release();
                    try g.flush();
                    try cmd.waitOnly(picks_cb);
                    try nax.ensureActive(layer, picks.buffer, picks.offset, x.rows * g.c.top_k, g.c.experts);
                }
                const enc = try g.backend.commands.?.encoder();
                nax.useWeightResources(enc, layer);
                nax.encodePreMatmul(enc, g, layer, x, picks, true);
                if (nax.canFusedR1(g, layer, x.rows)) {
                    nax.encodeGuSwigluR1(enc, g, layer, picks, true);
                    nax.encodeDownCombR1(enc, g, layer, y, y, picks, weights, y, false);
                    return;
                }
                nax.encodeGu(enc, g, layer, x, picks, true);
                nax.encodeSwigluRot(enc, g, layer, x.rows, picks, true);
                nax.encodeDown(enc, g, layer, x.rows, picks, true);
                nax.encodeCombineMode(enc, g, layer, x.rows, y, y, picks, weights, y, false);
                return;
            };
            const c = g.c;
            const rows = x.rows;
            const pairs = rows * c.top_k;
            if (layer >= s.layers.len or rows == 0 or pairs * c.intermediate * 2 > s.plane) return error.Qwen4RouterShape;
            _ = try routing.checked(x, rows, c.hidden, .bf16);
            _ = try routing.checked(picks, rows, c.top_k, .i32);
            _ = try routing.checked(weights, rows, c.top_k, .bf16);
            _ = try routing.checked(y, rows, c.hidden, .bf16);
            const down: @TypeOf(x) = .{ .buffer = s.work, .offset = 0, .rows = rows, .width = c.top_k * c.hidden, .kind = .f32, .allocation_bytes = try std.math.mul(usize, pairs, c.hidden * @sizeOf(f32)) };
            const enc = try g.backend.commands.?.encoder();
            const weights_buffer = s.layers[layer];
            enc.useResource(weights_buffer, M.ResourceUsage.read);
            var act = acts;
            act.rows = pairs;
            act.width = c.intermediate;
            const plane_bytes = pairs * c.intermediate * 2;
            const gate: @TypeOf(x) = .{ .buffer = s.work, .offset = 0, .rows = pairs, .width = c.intermediate, .kind = .bf16, .allocation_bytes = plane_bytes };
            var up = gate;
            up.offset = s.plane;
            const desc_stride = c.experts * @sizeOf(Ex.ExpertDescriptor);
            for ([_]@TypeOf(x){ gate, up }, 0..) |out, j| {
                try Ex.encodeIndexed(&s.projections, enc, .{ .descriptors = .{ .buffer = weights_buffer, .offset = j * desc_stride }, .count = c.experts, .k = c.hidden, .n = c.intermediate }, view(x), view(out), s.scratch(), .{ .count = pairs, .x_stride = c.hidden, .y_stride = c.intermediate, .routes = .{ .ids = view(picks), .repeat = c.top_k } });
                enc.barrier();
            }
            var at: usize = 0;
            while (at < pairs) {
                const count = @min(pairs - at, 128);
                try g.swiglu(try gate.subRows(at, count), try up.subRows(at, count), try act.subRows(at, count));
                at += count;
            }
            enc.barrier();
            try Ex.encodeIndexed(&s.projections, enc, .{ .descriptors = .{ .buffer = weights_buffer, .offset = 2 * desc_stride }, .count = c.experts, .k = c.intermediate, .n = c.hidden }, view(act), view(down), s.scratch(), .{ .output = .f32, .count = pairs, .x_stride = c.intermediate, .y_stride = c.hidden, .routes = .{ .ids = view(picks) } });
            enc.barrier();
            try @import("metal_gpu_hc_cascade.zig").encodeRoutedMix(g, rows, c.hidden, c.top_k, down, weights, y, true);
        }
    };
}

test "Qwen4 EXL3: workBytes aligns non-128-multiple hc_lowrank for 512-expert Flash-Next geometry" {
    const FakeM = struct {
        pub const Buffer = struct {};
        pub const Pipeline = struct {};
    };
    const StrictEx = struct {
        pub const Pipelines = struct {};
        pub const ExpertDescriptor = extern struct { pad: [8]u64 = @splat(0) };
        pub const View = struct { buffer: FakeM.Buffer, offset: usize };
        pub fn scratchBytes(k: usize, n: usize, rows: usize) !usize {
            if (k == 0 or n == 0 or k % 128 != 0 or n % 128 != 0) return error.UnsupportedExl3Shape;
            return try std.math.add(usize, try std.math.mul(usize, try std.math.mul(usize, k, rows), 2), try std.math.mul(usize, try std.math.mul(usize, n, rows), 4));
        }
    };
    var p: cfg.Problem = .{};
    var c = try cfg.parse(std.testing.allocator, @embedFile("fixtures/native-dense.json"), &p);
    defer c.deinit();
    c.hidden = 2560;
    c.lowrank = 320;
    c.vocab = 248320;
    c.experts = 512;
    c.top_k = 10;
    c.intermediate = 640;
    const W = Weights(FakeM, StrictEx);
    const bytes = try W.workBytes(&c, 16);
    try std.testing.expect(bytes > 0);
}
