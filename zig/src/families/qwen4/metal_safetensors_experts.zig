//! Zero-copy mmap-backed Metal unified-memory routed experts for Qwen4 NVFP4 and Block-FP8 checkpoints.
const std = @import("std");
const core = @import("core");
const checkpoint = core.checkpoint;
const sf = @import("safetensors_moe.zig");
const plan_mod = @import("metal_safetensors_moe_plan.zig");
const oracle = plan_mod.oracle;
const kernels_mod = @import("metal_safetensors_moe_kernels.zig");
const shards_mod = @import("metal_safetensors_shards.zig");

pub const page_size: u64 = shards_mod.page_size;
pub const MappedShard = shards_mod.MappedShard;
pub const FirstTouchStats = shards_mod.FirstTouchStats;
pub const touchSpanResident = shards_mod.touchSpanResident;
pub const ExpertDesc = kernels_mod.ExpertDesc;
pub const ScratchLayout = kernels_mod.ScratchLayout;

pub const Geometry = struct {
    layers: usize,
    experts: usize,
    top_k: usize,
    hidden: usize,
    intermediate: usize,
    max_rows: usize,
    ns_prefix: []const u8 = "model.",
};

pub const LoadOptions = struct {
    budget: plan_mod.ResidencyBudget,
    first_touch: bool = true,
    max_buffer_len: u64 = 0,
};

pub const ByteBudget = struct {
    expert_bytes: oracle.ModelExpertBytes,
    descriptor_bytes: u64,
    plan_scratch_bytes: u64,
    total_device_bytes: u64,
};

pub const Accounting = struct {
    format: oracle.QuantFormat,
    raw_expert_bytes: u64,
    unique_resident_bytes: u64,
    raw_window_bytes: u64,
    merged_spans: usize,
    descriptor_bytes: u64,
    plan_scratch_bytes: u64,
    zero_copy_bytes_copied: u64 = 0,
    residency: plan_mod.ResidencyReport,
    first_touch: FirstTouchStats,
};

/// Exact byte totals for Qwen4 zero-copy routed experts, GPU descriptor tables, and routing scratch.
pub fn byteBudget(
    format: oracle.QuantFormat,
    fp8_scale_dtype: oracle.Fp8ScaleDType,
    g: Geometry,
) !ByteBudget {
    const exp = try oracle.estimateModelExpertBytes(format, fp8_scale_dtype, g.layers, g.experts, g.hidden, g.intermediate);
    const layer_descs = try std.math.mul(u64, @intCast(g.experts), @sizeOf(ExpertDesc));
    const desc_bytes = try std.math.mul(u64, @intCast(g.layers), layer_descs);
    const scratch = try ScratchLayout.init(g.max_rows, g.top_k, g.experts);
    const plan_bytes: u64 = @intCast(scratch.total_bytes);
    const total = try std.math.add(u64, try std.math.add(u64, exp.total_model_bytes, desc_bytes), plan_bytes);
    return .{
        .expert_bytes = exp,
        .descriptor_bytes = desc_bytes,
        .plan_scratch_bytes = plan_bytes,
        .total_device_bytes = total,
    };
}

fn detectShardFormat(shards: []const MappedShard, g: Geometry) !oracle.QuantFormat {
    var buf: [320]u8 = undefined;
    const first = try std.fmt.bufPrint(&buf, "{s}layers.0.mlp.experts.0.gate_proj.weight", .{g.ns_prefix});
    const loc = try shards_mod.lookupTensor(shards, first);
    return switch (loc.entry.dtype) {
        .u8 => .nvfp4_g16,
        .f8_e4m3 => .fp8_block128,
        else => error.Qwen4RoutedLayer,
    };
}

const PendingProjection = struct {
    w: shards_mod.TensorLoc,
    s: shards_mod.TensorLoc,
    s2: f32,
    bf16_scale: bool,
};

const PendingExpert = struct {
    gate: PendingProjection,
    up: PendingProjection,
    down: PendingProjection,
};

/// Zero-copy mmap-backed unified-memory Metal runtime for Qwen4 NVFP4 and Block-FP8 routed experts.
pub fn ZeroCopyRuntime(comptime M: type) type {
    const K = kernels_mod.Kernels(M);
    return struct {
        const Self = @This();
        pub const LayerInputs = K.LayerInputs;
        pub const View = K.View;
        pub const SpanBuffer = struct {
            shard_idx: u32,
            window_offset: u64,
            window_len: u64,
            buffer: M.Buffer,
        };

        a: std.mem.Allocator,
        geometry: Geometry,
        format: oracle.QuantFormat,
        accounting: Accounting,
        scratch_layout: ScratchLayout,
        shards: []MappedShard,
        spans: []SpanBuffer,
        resident_buffers: []M.Buffer,
        layer_desc_bufs: []M.Buffer,
        plan_buf: M.Buffer,
        kernels: K,

        /// Load zero-copy routed experts from a checkpoint directory via standard safetensors shard discovery.
        pub fn loadFromDir(
            a: std.mem.Allocator,
            io: std.Io,
            device: M.Device,
            dir: []const u8,
            g: Geometry,
            opts: LoadOptions,
        ) !Self {
            const paths = try checkpoint.shardFiles(a, io, dir);
            defer checkpoint.freeShardFiles(a, paths);
            const slice_paths = try a.alloc([]const u8, paths.len);
            defer a.free(slice_paths);
            for (paths, 0..) |p, i| slice_paths[i] = p;
            return loadFromShards(a, io, device, slice_paths, g, opts);
        }

        /// Load zero-copy routed experts directly from explicit safetensors shard paths.
        pub fn loadFromShards(
            a: std.mem.Allocator,
            io: std.Io,
            device: M.Device,
            shard_paths: []const []const u8,
            g: Geometry,
            opts: LoadOptions,
        ) !Self {
            if (g.layers == 0 or g.experts == 0 or g.top_k == 0 or g.hidden == 0 or g.intermediate == 0 or g.max_rows == 0) {
                return error.Qwen4RouterShape;
            }
            if (g.experts > std.math.maxInt(u32) or g.hidden > std.math.maxInt(u32) or
                g.intermediate > std.math.maxInt(u32) or g.max_rows > std.math.maxInt(u32))
            {
                return error.Qwen4RouterShape;
            }
            if ((std.math.mul(usize, g.max_rows, g.top_k) catch return error.Qwen4RouterShape) > std.math.maxInt(u32)) {
                return error.Qwen4RouterShape;
            }
            if (g.top_k > g.experts or g.top_k > kernels_mod.max_top_k) return error.TopKExceedsExperts;
            if (shard_paths.len == 0) return error.NoSafetensors;
            const scratch_layout = try ScratchLayout.init(g.max_rows, g.top_k, g.experts);
            if (scratch_layout.plan.max_tiles > std.math.maxInt(u32)) return error.Qwen4RouterShape;

            var shards = try a.alloc(MappedShard, shard_paths.len);
            var opened_shards: usize = 0;
            errdefer {
                for (shards[0..opened_shards]) |*s| s.deinit();
                a.free(shards);
            }
            for (shard_paths) |path| {
                shards[opened_shards] = try MappedShard.open(a, io, path);
                opened_shards += 1;
            }

            const format = try detectShardFormat(shards, g);
            switch (format) {
                .nvfp4_g16 => if (g.hidden % 32 != 0 or g.intermediate % 32 != 0) return error.Qwen4RouterGeometry,
                .fp8_block128 => if (g.hidden % 128 != 0 or g.intermediate % 128 != 0) return error.Qwen4RouterGeometry,
            }

            const total_experts = try std.math.mul(usize, g.layers, g.experts);
            const pending = try a.alloc(PendingExpert, total_experts);
            defer a.free(pending);
            const refs = try a.alloc(plan_mod.ShardWindowRef, try std.math.mul(usize, total_experts, 6));
            defer a.free(refs);

            var raw_expert_bytes: u64 = 0;
            var ref_i: usize = 0;
            var name_buf: [320]u8 = undefined;
            for (0..g.layers) |layer| {
                for (0..g.experts) |ei| {
                    var projs: [3]PendingProjection = undefined;
                    inline for (sf.projections, 0..) |proj_name, j| {
                        const n = if (j == 2) g.hidden else g.intermediate;
                        const k = if (j == 2) g.intermediate else g.hidden;
                        const w_name = try std.fmt.bufPrint(&name_buf, "{s}layers.{d}.mlp.experts.{d}.{s}.weight", .{ g.ns_prefix, layer, ei, proj_name });
                        const w_loc = try shards_mod.lookupTensor(shards, w_name);
                        switch (format) {
                            .nvfp4_g16 => {
                                if (!shards_mod.checkEntry(w_loc.entry, .u8, &.{ n, k / 2 })) return error.WeightBufferSizeMismatch;
                                const s_name = try std.fmt.bufPrint(&name_buf, "{s}layers.{d}.mlp.experts.{d}.{s}.weight_scale", .{ g.ns_prefix, layer, ei, proj_name });
                                const s_loc = try shards_mod.lookupTensor(shards, s_name);
                                if (!shards_mod.checkEntry(s_loc.entry, .f8_e4m3, &.{ n, k / 16 })) return error.ScaleBufferSizeMismatch;
                                const g_name = try std.fmt.bufPrint(&name_buf, "{s}layers.{d}.mlp.experts.{d}.{s}.weight_scale_2", .{ g.ns_prefix, layer, ei, proj_name });
                                const s2 = try shards_mod.readPositiveScalarF32(shards, g_name);
                                projs[j] = .{ .w = w_loc, .s = s_loc, .s2 = s2, .bf16_scale = false };
                                raw_expert_bytes = try std.math.add(u64, raw_expert_bytes, w_loc.byte_len + s_loc.byte_len + 4);
                            },
                            .fp8_block128 => {
                                if (!shards_mod.checkEntry(w_loc.entry, .f8_e4m3, &.{ n, k })) return error.WeightBufferSizeMismatch;
                                const s_name = try std.fmt.bufPrint(&name_buf, "{s}layers.{d}.mlp.experts.{d}.{s}.weight_scale_inv", .{ g.ns_prefix, layer, ei, proj_name });
                                const s_loc = try shards_mod.lookupTensor(shards, s_name);
                                const is_f32 = shards_mod.checkEntry(s_loc.entry, .f32, &.{ n / 128, k / 128 });
                                const is_bf16 = shards_mod.checkEntry(s_loc.entry, .bf16, &.{ n / 128, k / 128 });
                                if (!is_f32 and !is_bf16) return error.ScaleBufferSizeMismatch;
                                projs[j] = .{ .w = w_loc, .s = s_loc, .s2 = 1.0, .bf16_scale = is_bf16 };
                                raw_expert_bytes = try std.math.add(u64, raw_expert_bytes, w_loc.byte_len + s_loc.byte_len);
                            },
                        }
                        refs[ref_i] = .{ .shard_id = projs[j].w.shard_idx, .window_offset = projs[j].w.window.window_offset, .window_len = projs[j].w.window.window_len };
                        ref_i += 1;
                        refs[ref_i] = .{ .shard_id = projs[j].s.shard_idx, .window_offset = projs[j].s.window.window_offset, .window_len = projs[j].s.window.window_len };
                        ref_i += 1;
                    }
                    pending[layer * g.experts + ei] = .{ .gate = projs[0], .up = projs[1], .down = projs[2] };
                }
            }

            const layer_desc_bytes = try std.math.mul(usize, g.experts, @sizeOf(ExpertDesc));
            const all_desc_bytes = try std.math.mul(u64, @intCast(g.layers), @intCast(layer_desc_bytes));
            var budget = opts.budget;
            budget.active_scratch_bytes = try std.math.add(u64, budget.active_scratch_bytes, try std.math.add(u64, all_desc_bytes, @intCast(scratch_layout.total_bytes)));
            const residency = try plan_mod.planShardResidency(a, refs, budget);

            const dev_max_buf: u64 = if (opts.max_buffer_len > 0)
                opts.max_buffer_len
            else if (comptime @hasDecl(M.Device, "maxBufferLength"))
                device.maxBufferLength()
            else
                0;
            const span_plans = try shards_mod.coalesceSpans(a, refs, dev_max_buf);
            defer a.free(span_plans);

            var spans = try a.alloc(SpanBuffer, span_plans.len);
            var created_spans: usize = 0;
            errdefer {
                for (spans[0..created_spans]) |s| s.buffer.deinit();
                a.free(spans);
            }
            var resident_buffers = try a.alloc(M.Buffer, span_plans.len);
            errdefer a.free(resident_buffers);

            var touch_total: FirstTouchStats = .{};
            for (span_plans, 0..) |sp, i| {
                const shard = &shards[sp.shard_idx];
                const off: usize = @intCast(sp.window_offset);
                const len: usize = @intCast(sp.window_len);
                const slice = shard.bytes[off..][0..len];
                if (opts.first_touch) {
                    const rep = touchSpanResident(slice);
                    touch_total.pages_touched += rep.pages_touched;
                    touch_total.bytes_touched += rep.bytes_touched;
                    touch_total.fenced = touch_total.fenced or rep.fenced;
                    touch_total.checksum ^= rep.checksum;
                }
                const buf = try device.bufferNoCopy(@ptrCast(slice.ptr), len, M.ResourceOptions.shared);
                spans[i] = .{ .shard_idx = sp.shard_idx, .window_offset = sp.window_offset, .window_len = sp.window_len, .buffer = buf };
                resident_buffers[i] = buf;
                created_spans += 1;
            }

            var layer_desc_bufs = try a.alloc(M.Buffer, g.layers);
            var created_descs: usize = 0;
            errdefer {
                for (layer_desc_bufs[0..created_descs]) |b| b.deinit();
                a.free(layer_desc_bufs);
            }
            const host_descs = try a.alloc(ExpertDesc, g.experts);
            defer a.free(host_descs);
            for (0..g.layers) |layer| {
                for (0..g.experts) |ei| {
                    const pe = pending[layer * g.experts + ei];
                    var flags: u32 = 0;
                    if (pe.gate.bf16_scale) flags |= kernels_mod.scale_flag_gate_bf16;
                    if (pe.up.bf16_scale) flags |= kernels_mod.scale_flag_up_bf16;
                    if (pe.down.bf16_scale) flags |= kernels_mod.scale_flag_down_bf16;
                    host_descs[ei] = .{
                        .gate_w = try gpuAddrFor(spans, span_plans, pe.gate.w),
                        .gate_s = try gpuAddrFor(spans, span_plans, pe.gate.s),
                        .up_w = try gpuAddrFor(spans, span_plans, pe.up.w),
                        .up_s = try gpuAddrFor(spans, span_plans, pe.up.s),
                        .down_w = try gpuAddrFor(spans, span_plans, pe.down.w),
                        .down_s = try gpuAddrFor(spans, span_plans, pe.down.s),
                        .gate_s2 = pe.gate.s2,
                        .up_s2 = pe.up.s2,
                        .down_s2 = pe.down.s2,
                        .scale_flags = flags,
                    };
                }
                const dbuf = try device.buffer(layer_desc_bytes, M.ResourceOptions.shared);
                errdefer dbuf.deinit();
                const bytes = std.mem.sliceAsBytes(host_descs);
                @memcpy(dbuf.contents()[0..bytes.len], bytes);
                layer_desc_bufs[layer] = dbuf;
                created_descs += 1;
            }

            const plan_buf = try device.buffer(scratch_layout.total_bytes, M.ResourceOptions.shared);
            errdefer plan_buf.deinit();
            var kernels = try K.load(device);
            errdefer kernels.deinit();

            return .{
                .a = a,
                .geometry = g,
                .format = format,
                .accounting = .{
                    .format = format,
                    .raw_expert_bytes = raw_expert_bytes,
                    .unique_resident_bytes = residency.unique_resident_bytes,
                    .raw_window_bytes = residency.raw_window_bytes,
                    .merged_spans = span_plans.len,
                    .descriptor_bytes = all_desc_bytes,
                    .plan_scratch_bytes = @intCast(scratch_layout.total_bytes),
                    .zero_copy_bytes_copied = 0,
                    .residency = residency.report,
                    .first_touch = touch_total,
                },
                .scratch_layout = scratch_layout,
                .shards = shards,
                .spans = spans,
                .resident_buffers = resident_buffers,
                .layer_desc_bufs = layer_desc_bufs,
                .plan_buf = plan_buf,
                .kernels = kernels,
            };
        }

        fn gpuAddrFor(spans: []const SpanBuffer, plans: []const shards_mod.SpanPlan, loc: shards_mod.TensorLoc) !u64 {
            const idx = try shards_mod.findSpanIndex(plans, loc.shard_idx, loc.file_offset, loc.byte_len);
            const delta = loc.file_offset - spans[idx].window_offset;
            return try std.math.add(u64, spans[idx].buffer.gpuAddress(), delta);
        }

        /// Strictly releases all GPU buffers and pipelines BEFORE unmapping mmap shards.
        pub fn deinit(self: *Self) void {
            self.kernels.deinit();
            self.plan_buf.deinit();
            for (self.layer_desc_bufs) |b| b.deinit();
            self.a.free(self.layer_desc_bufs);
            for (self.spans) |s| s.buffer.deinit();
            self.a.free(self.spans);
            self.a.free(self.resident_buffers);
            for (self.shards) |*s| s.deinit();
            self.a.free(self.shards);
            self.* = undefined;
        }

        fn checkView(v: View, required: usize) !void {
            if (v.len < required) return error.Qwen4RouterShape;
            const end = std.math.add(usize, v.offset, v.len) catch return error.Qwen4RouterShape;
            if (comptime @hasDecl(M.Buffer, "length")) {
                if (end > v.buffer.length()) return error.Qwen4RouterShape;
            }
        }

        pub fn encodeLayer(
            self: *const Self,
            enc: M.ComputeEncoder,
            layer: usize,
            num_tokens: usize,
            in: LayerInputs,
        ) !ScratchLayout {
            if (layer >= self.layer_desc_bufs.len) return error.Qwen4RouterShape;
            if (num_tokens == 0 or num_tokens > self.geometry.max_rows) return error.Qwen4RouterShape;
            const layout = try ScratchLayout.init(num_tokens, self.geometry.top_k, self.geometry.experts);
            if (layout.total_bytes > self.scratch_layout.total_bytes) return error.Qwen4RouterShape;
            if (comptime @hasDecl(M.Buffer, "length")) {
                if (layout.total_bytes > self.plan_buf.length()) return error.Qwen4RouterShape;
            }
            const pairs = std.math.mul(usize, num_tokens, self.geometry.top_k) catch return error.Qwen4RouterShape;
            const tok_hidden = std.math.mul(usize, num_tokens, self.geometry.hidden) catch return error.Qwen4RouterShape;
            const x_bytes = std.math.mul(usize, tok_hidden, @sizeOf(u16)) catch return error.Qwen4RouterShape;
            const picks_bytes = std.math.mul(usize, pairs, @sizeOf(u32)) catch return error.Qwen4RouterShape;
            const weights_bytes = std.math.mul(usize, pairs, @sizeOf(f32)) catch return error.Qwen4RouterShape;
            const act_elems = std.math.mul(usize, pairs, self.geometry.intermediate) catch return error.Qwen4RouterShape;
            const act_bytes = std.math.mul(usize, act_elems, @sizeOf(u16)) catch return error.Qwen4RouterShape;
            const pair_elems = std.math.mul(usize, pairs, self.geometry.hidden) catch return error.Qwen4RouterShape;
            const pair_out_bytes = std.math.mul(usize, pair_elems, @sizeOf(f32)) catch return error.Qwen4RouterShape;
            try checkView(in.x, x_bytes);
            try checkView(in.picks, picks_bytes);
            try checkView(in.weights, weights_bytes);
            try checkView(in.act, act_bytes);
            try checkView(in.pair_out, pair_out_bytes);
            try checkView(in.out, x_bytes);
            if (in.has_shared) {
                const shared_scales_bytes = std.math.mul(usize, num_tokens, @sizeOf(f32)) catch return error.Qwen4RouterShape;
                try checkView(in.shared_out, x_bytes);
                try checkView(in.shared_scales, shared_scales_bytes);
            }
            self.kernels.encodeLayer(
                enc,
                self.format,
                layout,
                self.plan_buf,
                self.layer_desc_bufs[layer],
                self.resident_buffers,
                in,
                @intCast(num_tokens),
                @intCast(self.geometry.top_k),
                @intCast(self.geometry.experts),
                @intCast(self.geometry.hidden),
                @intCast(self.geometry.intermediate),
            );
            return layout;
        }
    };
}
