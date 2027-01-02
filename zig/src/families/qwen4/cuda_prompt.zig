//! Own the three extra CUDA modules for a qualified prompt. Decode retains its original function table.
const std = @import("std");
const images = @import("q4wide_kernels");
const core = @import("core");
const wo = core.weight_only;
const single_kinds = [_]wo.FastKind{ .bf16_k512_m1_n2, .bf16_k512_m1, .bf16_k256_m1, .bf16_gen_m1, .fp8_m1 };

pub fn Kernels(comptime C: type) type {
    const Gdn = @import("cuda_gdn.zig").Kernels(C);
    return struct {
        const Self = @This();
        dense: C.Module,
        project: C.Function,
        tiles: ?struct { wide: C.Function, narrow: C.Function, tiny: C.Function },
        single: [single_kinds.len]C.Function,
        scalar: C.Function,
        experts: C.Module,
        fp8: if (@hasDecl(C, "experts")) C.experts.Fp8Experts else void = undefined,
        gdn: Gdn,
        hc_norm: ?C.Function = null,
        wide_gdn: ?@import("cuda_prompt_gdn_wide.zig").Kernels(C) = null,

        pub fn load(g: anytype) !Self {
            if (g.c.quant.mode != .fp8_block or g.safetensors_moe == null) return error.Qwen4PromptFormat;
            const moe = &g.safetensors_moe.?;
            if (moe.kernels != .fp8g) return error.Qwen4PromptFormat;
            const driver = g.backend.driver;
            const ctx = g.backend.context orelse return error.Qwen4ContextMissing;
            const sms: usize = @intCast(try ctx.attribute(.multiprocessor_count));
            // Borrow production symbols from the projection module. Leave the decode opt-in untouched.
            const projection = if (g.projection) |*k| k else return error.Qwen4PromptFormat;
            const names = core.weight_only_cuda_adapter(wo, C).fast_bases;
            var single: [single_kinds.len]C.Function = undefined;
            for (single_kinds, 0..) |kind, i| {
                const f = try projection.module.function(names[@backingInt(kind)]);
                if (try f.attribute(.max_threads_per_block) < 128) return error.Qwen4PromptResources;
                single[i] = f;
            }
            var dense = try C.Module.load(driver, images.q4wide_dense);
            errdefer dense.unload();
            const project = try dense.function("tf_q4wide_dense");
            if (try project.occupancy(256, 0) == 0) return error.Qwen4PromptResources;
            const gb10 = try ctx.attribute(.compute_capability_major) == 12 and
                try ctx.attribute(.compute_capability_minor) == 1;
            const hc_norm = if (gb10) try dense.function("tf_q4wide_hc_norm") else null;
            if (hc_norm) |f| if (try f.occupancy(256, 0) == 0) return error.Qwen4PromptResources;
            const tiles: @FieldType(Self, "tiles") = if (gb10) .{
                .wide = try dense.function("tf_q4wide_bf16_64"),
                .narrow = try dense.function("tf_q4wide_bf16_32"),
                .tiny = try dense.function("tf_q4wide_bf16_tiny"),
            } else null;
            if (tiles) |f| {
                if (try f.wide.occupancy(256, 0) == 0 or try f.narrow.occupancy(128, 0) == 0 or
                    try f.tiny.occupancy(128, 0) == 0) return error.Qwen4PromptResources;
            }
            var gdn = try Gdn.loadPrompt(driver, images.qwen4_prompt_state);
            errdefer gdn.module.unload();
            const wide_gdn = try @import("cuda_prompt_gdn_wide.zig").Kernels(C).load(ctx, &gdn.module);
            var experts = try C.Module.load(driver, images.q4wide_fp8);
            errdefer experts.unload();
            var fp = moe.kernels.fp8g;
            inline for (.{ C.experts.Epi.up, C.experts.Epi.down_bf16 }) |epi| {
                const f = try experts.function(if (epi == .up) "tf_q4wide_up" else "tf_q4wide_down");
                const active = try f.occupancy(128, 0);
                if (active == 0 or sms == 0) return error.Qwen4PromptResources;
                fp.fns[1][@backingInt(epi)] = f;
                fp.resident[1][@backingInt(epi)] = active * sms;
            }
            return .{ .dense = dense, .project = project, .tiles = tiles, .single = single, .scalar = projection.fns[0], .experts = experts, .fp8 = fp, .gdn = gdn, .wide_gdn = wide_gdn, .hc_norm = hc_norm };
        }

        pub fn unload(k: *Self) void {
            k.experts.unload();
            k.gdn.module.unload();
            k.dense.unload();
        }

        fn range(driver: *const C.Driver, b: C.DeviceBuffer, offset: usize, len: usize) !wo.Range {
            if (len == 0) return .{ .address = 0, .len = 0 };
            if (b.d != driver or offset > b.len or len > b.len - offset) return error.WeightOnlyBuffer;
            return .{ .address = try std.math.add(usize, @intCast(b.ptr), offset), .len = len };
        }

        pub fn encode(k: *const Self, backend: anytype, w: anytype, x: anytype, y: @TypeOf(x), col: usize) !void {
            return k.projectRows(backend, w, x, y, col, false);
        }

        /// The linear-attention caller supplies the QKV weight separately from Z, B and A.
        pub fn packGdn(k: *const Self, ops: anytype, w: anytype, x: anytype) !?@TypeOf(x) {
            const p = w.qkv.params;
            if (k.tiles == null or x.rows <= 128 or x.rows > @import("cuda_prefill.zig").window or x.rows % 128 == 0 or
                p.format != .bf16 or p.group != 64 or p.k != 2048 or p.n != 8192 or
                w.z.params.n != 4096 or w.b.params.n != 32 or w.a.params.n != 32) return null;
            const y = try ops.take(x.rows, 8192 + 4096 + 32 + 32);
            const backend = ops.gpu.backend;
            try k.projectRows(backend, w.qkv, x, y, 0, true);
            try k.encode(backend, w.z, x, y, 8192);
            try k.encode(backend, w.b, x, y, 8192 + 4096);
            try k.encode(backend, w.a, x, y, 8192 + 4096 + 32);
            return y;
        }

        const Views = struct { input: wo.Range, weight: wo.Range, scales: wo.Range, biases: wo.Range, out: wo.Range };

        fn projectRows(k: *const Self, backend: anytype, w: anytype, x: anytype, y: @TypeOf(x), col: usize, comptime qkv: bool) !void {
            var p = w.params;
            if (x.rows == 0 or x.rows > 8192 or x.rows != y.rows or x.kind != .bf16 or y.kind != .bf16 or
                x.width != p.k or col > y.width or y.width - col < p.n or y.width > std.math.maxInt(c_int) or
                w.exl3_halves != 0) return error.Qwen4ProjectionShape;
            if ((x.allocation_bytes != 0 and try x.bytes() > x.allocation_bytes) or
                (y.allocation_bytes != 0 and try y.bytes() > y.allocation_bytes)) return error.WeightOnlyBuffer;
            const d = backend.driver;
            const input = try range(d, x.buffer, x.offset, try x.bytes());
            const weight = try range(d, w.weight, 0, w.weight.len);
            const scales = try range(d, w.scales, 0, w.scales.len);
            const biases = try range(d, w.biases, 0, w.biases.len);
            const out = try range(d, y.buffer, y.offset, try y.bytes());
            // Validate matrix geometry at one row, checking aliases over both complete tensor spans.
            p.rows = 1;
            try wo.buffers(p, input, weight, scales, biases, out);
            const views: Views = .{ .input = input, .weight = weight, .scales = scales, .biases = biases, .out = out };
            if (qkv and (input.address | weight.address) & 15 == 0) {
                const prefix = x.rows - x.rows % 128;
                // Check both spans above, then use local row counts for the 512-row permutation.
                try k.launchRows(backend, views, p, try x.subRows(0, prefix), y, col, 0);
                return k.launchRows(backend, views, p, try x.subRows(prefix, x.rows - prefix), y, col, prefix);
            }
            return k.launchRows(backend, views, p, x, y, col, 0);
        }

        fn launchRows(k: *const Self, backend: anytype, v: Views, params: wo.Params, x: anytype, y: @TypeOf(x), col: usize, from: usize) !void {
            var p = params;
            const input = v.input;
            const weight = v.weight;
            p.rows = @intCast(x.rows);
            var args: C.Args = .{};
            for ([_]usize{ input.address + 2 * from * x.width, weight.address, v.scales.address, v.biases.address, v.out.address + 2 * (from * y.width + col) }) |ptr|
                args.add(@as(u64, @intCast(ptr)));
            args.add(p);
            const n: usize = @intCast(p.n);
            // A one-row remainder belongs to the strided pack, unlike a standalone final head.
            if (x.rows == 1 and from == 0) {
                args.add(@as(c_int, 0)); // production repetition, not a row stride
                if (p.format == .bf16 or p.format == .fp8) {
                    const plan = wo.fastPlan(p, input, weight) orelse return error.WeightOnlyShape;
                    const i = std.mem.indexOfScalar(wo.FastKind, &single_kinds, plan.kind) orelse return error.WeightOnlyShape;
                    return C.launch.launch(k.single[i], .{
                        .grid = .{ .x = @intCast(plan.grid_x), .y = 1 },
                        .block = .{ .x = @intCast(plan.threads) },
                    }, backend.stream, &args);
                }
                return C.launch.launch(k.scalar, .{
                    .grid = .{ .x = @intCast((n + 3) / 4), .y = 1 },
                    .block = .{ .x = 128 },
                }, backend.stream, &args);
            }
            args.add(@as(c_int, @intCast(y.width)));
            // Only complete BF16 tiles can use the unmasked vector reads.
            if (k.tiles) |f| {
                if (p.format == .bf16 and p.group == 64 and @rem(p.k, 64) == 0) {
                    if (n == 1 or n == 4) return C.launch.launch(f.tiny, .{
                        .grid = .{ .x = 1, .y = @intCast((x.rows + 3) / 4) },
                        .block = .{ .x = 128 },
                    }, backend.stream, &args);
                    const height: usize = if (n == 32) 64 else 128;
                    if (x.rows % height == 0 and (n == 32 or n % 64 == 0) and
                        (input.address | weight.address) & 15 == 0)
                    {
                        return C.launch.launch(if (n == 32) f.narrow else f.wide, .{
                            .grid = .{ .x = @intCast(@max(1, n / 64)), .y = @intCast(x.rows / height) },
                            .block = .{ .x = if (n == 32) 128 else 256 },
                        }, backend.stream, &args);
                    }
                }
            }
            try C.launch.launch(k.project, .{
                .grid = .{ .x = @intCast((n + 31) / 32), .y = @intCast((x.rows + 127) / 128) },
                .block = .{ .x = 256 },
            }, backend.stream, &args);
        }
    };
}
