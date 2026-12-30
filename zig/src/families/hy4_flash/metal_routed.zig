//! A Metal routed Hy4-flash feed-forward block, including the shared branch and residual merge.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");
const affine = @import("../../core/row_projection.zig");
const route = @import("../../core/moe_route.zig");
const experts = @import("affine_experts_metal.zig");
const dense = @import("metal_dense.zig");
const weights = @import("model_weights.zig");
const config = @import("config.zig");
const gpu_experts = @import("metal_tensor_experts.zig");
const exl3 = @import("metal_exl3_experts.zig");
const bf16_ops = @import("metal_bf16.zig");
const fitq2 = @import("metal_fitq2_experts.zig");
const Format = @import("weights.zig").ExpertFormat;
const lane = @import("../../core/lane_projection.zig");

const Ref = dense.Ref;
const RouteRef = @import("draft_ops").Ref;
const RouteOutputs = route.Outputs(RouteRef);
const window = @import("route_window.zig");
pub const max_rows = window.max_rows;
pub const prompt_rows = window.prompt_rows;
comptime {
    if (@import("metal_tensor_qkv.zig").prompt_rows != prompt_rows) @compileError("the tensor QKV's prompt chunk is the routed one");
}

/// The kernels a model's routed experts run on.
pub const Path = enum { portable, tensor, exl3, bf16, fitq2 };

const ExpertWeights = union(Path) {
    portable: struct { up: experts.Weights, down: experts.Weights, precision: experts.Precision },
    tensor: gpu_experts.Weights,
    exl3: exl3.Weights,
    bf16: bf16_ops.ExpertWeights,
    fitq2: fitq2.Weights,
};

pub const Layer = struct {
    own: dense.Buffers,
    merge: dense.Merge,
    input_norm: mtl.Buffer,
    output_norm: mtl.Buffer,
    router: RouteRef,
    correction: RouteRef,
    down: dense.Linear,
    up: dense.Linear,
    expert_weights: ExpertWeights,
    shared_gate: dense.Linear,
    shared_up: dense.Linear,
    shared_down: dense.Linear,
    size: experts.Shape,
    scale: f32,

    pub fn upload(a: std.mem.Allocator, device: mtl.Device, w: *const weights.TargetLayer, t: config.Text) !Layer {
        return uploadForModel(a, device, w, t, false, null, 0);
    }

    pub fn uploadForModel(
        a: std.mem.Allocator,
        device: mtl.Device,
        w: *const weights.TargetLayer,
        t: config.Text,
        use_tensors: bool,
        fitq2_store: ?*fitq2.Store,
        layer_idx: u32,
    ) !Layer {
        if (w.feed != .routed) return error.Hy4RoutedFeedRequired;
        const f = w.feed.routed;
        var b: dense.Buffers = .{ .a = a, .d = device };
        errdefer b.clear();
        const packed_router = try b.alloc(f.router.bytes.len);
        const router = try a.alloc(u16, f.router.bytes.len / @sizeOf(u16));
        defer a.free(router);
        @memcpy(std.mem.sliceAsBytes(router), f.router.bytes);
        route.pack(router, packed_router.slice(u16, router.len), t.n_routed_experts, t.hidden_size);
        var out: Layer = .{
            .own = undefined,
            .merge = try dense.Merge.upload(&b, w.mlp_hc),
            .input_norm = try b.upload(w.mlp_norm.bytes),
            .output_norm = try b.upload(f.norm.bytes),
            .router = .{ .buf = packed_router },
            .correction = .{ .buf = try b.upload(f.correction.bytes) },
            .down = try b.linear(f.down, use_tensors),
            .up = try b.linear(f.up, use_tensors),
            .expert_weights = try uploadExperts(&b, a, device, f.experts, t, use_tensors, fitq2_store, layer_idx),
            .shared_gate = try b.linear(f.shared.gate, use_tensors),
            .shared_up = try b.linear(f.shared.up, use_tensors),
            .shared_down = try b.linear(f.shared.down, use_tensors),
            .size = .{
                .width = t.routed_expert_hidden_size,
                .inner = t.moe_intermediate_size,
                .first = 0,
                .experts = t.n_routed_experts,
                .rows = 1,
                .pairs = t.num_experts_per_tok,
                .swiglu_limit = t.swiglu_limit,
            },
            .scale = t.routed_scaling_factor,
        };
        try out.size.check();
        out.own = b;
        return out;
    }

    pub fn deinit(self: *Layer) void {
        self.own.clear();
        self.* = undefined;
    }
};

fn uploadExperts(
    b: *dense.Buffers,
    a: std.mem.Allocator,
    device: mtl.Device,
    stored: weights.Experts,
    t: config.Text,
    use_tensors: bool,
    fitq2_store: ?*fitq2.Store,
    layer_idx: u32,
) !ExpertWeights {
    const w = switch (stored) {
        .exl3 => |list| return .{ .exl3 = try exl3.Weights.upload(b, list) },
        .bf16 => |m| return .{ .bf16 = .{
            .gate_up = try b.upload(m.gate_up.bytes),
            .down = try b.upload(m.down.bytes),
            .experts = t.n_routed_experts,
            .width = t.routed_expert_hidden_size,
            .inner = t.moe_intermediate_size,
        } },
        .fitq2 => {
            const store = fitq2_store orelse return error.MissingFitqStore;
            return .{ .fitq2 = try store.loadLayer(b, a, device, layer_idx, t.n_routed_experts, t.routed_expert_hidden_size, t.moe_intermediate_size) };
        },
        .affine => |w| w,
    };
    if (w.ids.first != 0 or w.ids.count != t.n_routed_experts) return error.Hy4MetalNeedsWholeExpertSet;
    const precision: experts.Precision = switch (w.gate_up.bits) {
        4 => .q4,
        8 => .q8,
        else => return error.BadHy4ExpertBits,
    };
    if (use_tensors) return .{ .tensor = try gpu_experts.Weights.upload(b, w.gate_up, w.down) };
    return .{ .portable = .{ .up = try uploadAffine(b, w.gate_up), .down = try uploadAffine(b, w.down), .precision = precision } };
}

fn uploadAffine(b: *dense.Buffers, w: @import("core").quant.mlx.Host) !experts.Weights {
    return .{
        .words = .{ .buffer = try b.upload(w.words.bytes) },
        .scales = .{ .buffer = try b.upload(w.scales.bytes) },
        .biases = .{ .buffer = try b.upload(w.biases.bytes) },
    };
}

fn raw(b: *dense.Buffers, elements: usize) !RouteRef {
    return .{ .buf = try b.alloc(elements * @sizeOf(u32)) };
}

pub const Scratch = struct {
    own: dense.Buffers,
    rows: u32,
    picks: u32,
    logits: RouteRef,
    select: RouteOutputs,
    expert_rows: ?mtl.Buffer,
    tensors: ?gpu_experts.Scratch,
    exl3: ?exl3.Scratch,
    bf16: ?bf16_ops.ExpertScratch,
    fitq2: ?fitq2.Scratch,
    latent: Ref,
    weighted: Ref,
    pair_activations: Ref,
    pair_outputs: mtl.Buffer,
    routed: Ref,
    shared: Ref,
    /// A prompt chunk's expert ids, the identity (job e = expert e).
    group_ids: RouteRef,

    pub fn init(a: std.mem.Allocator, d: mtl.Device, t: config.Text, rows: u32) !Scratch {
        return initForModel(a, d, t, rows, .portable);
    }

    pub fn initForModel(a: std.mem.Allocator, d: mtl.Device, t: config.Text, rows: u32, path: Path) !Scratch {
        if (!window.fits(rows)) return error.BadHy4RouteRows;
        var b: dense.Buffers = .{ .a = a, .d = d };
        errdefer b.clear();
        const slots = t.num_experts_per_tok;
        const total = rows * slots;
        const e = t.n_routed_experts;
        const width = t.routed_expert_hidden_size;
        const si = if (path != .portable) null else (try raw(&b, total)).buf;
        if (si) |ids| for (ids.slice(i32, total), 0..) |*dst, i| {
            dst.* = @intCast(i / slots);
        };
        var out: Scratch = .{
            .own = undefined,
            .rows = rows,
            .picks = slots,
            .logits = try raw(&b, rows * e),
            .select = .{
                .pick = try raw(&b, total),
                .wts = try raw(&b, total),
                .ids = try raw(&b, e),
                .members = try raw(&b, e * max_rows),
                .count = try raw(&b, 1),
                .mine = try raw(&b, total),
                .theirs = try raw(&b, total),
                .counts = try raw(&b, 2),
                .word = try raw(&b, 1),
            },
            .expert_rows = si,
            .tensors = if (path == .tensor) try gpu_experts.Scratch.init(&b, rows, slots, width, t.moe_intermediate_size) else null,
            .exl3 = if (path == .exl3) try exl3.Scratch.init(&b, rows, slots, width, t.moe_intermediate_size) else null,
            .bf16 = if (path == .bf16) try bf16_ops.ExpertScratch.init(d, rows, slots) else null,
            .fitq2 = if (path == .fitq2) try fitq2.Scratch.init(&b, rows, slots, width, t.moe_intermediate_size) else null,
            .latent = try b.rows(rows, width),
            .weighted = try b.rows(rows, width),
            .pair_activations = try b.rows(total, t.moe_intermediate_size),
            .pair_outputs = (try raw(&b, @as(usize, total) * width)).buf,
            .routed = try b.rows(rows, t.hidden_size),
            .shared = try b.rows(rows, t.hidden_size),
            .group_ids = try raw(&b, e),
        };
        out.own = b;
        return out;
    }

    pub fn deinit(self: *Scratch) void {
        if (self.bf16) |*x| x.deinit();
        self.own.clear();
        self.* = undefined;
    }
};

pub const Kernels = struct {
    kind: Path,
    shape: route.Shape,
    logits: mtl.Pipeline,
    select: mtl.Pipeline,
    /// A prompt chunk's picks and weights, a threadgroup a row (the core select's per-row arithmetic).
    select_rows: mtl.Pipeline,
    /// The same picks and weights by ranks, a thread an expert (TF_HY4_SELECT_LOOP keeps the arg-max rounds).
    select_rank: mtl.Pipeline,
    experts: ?experts.Kernels,
    tensors: ?gpu_experts.Kernels,
    exl3: ?exl3.Kernels,
    fitq2: ?fitq2.Kernels,
    sum: mtl.Pipeline,
    add: mtl.Pipeline,

    pub fn load(a: std.mem.Allocator, device: mtl.Device, t: config.Text) !Kernels {
        return loadImpl(a, device, t, .portable, 0);
    }

    pub fn loadForModel(a: std.mem.Allocator, device: mtl.Device, t: config.Text, bits: u8, format: Format) !Kernels {
        const kind: Path = switch (format) {
            .bf16 => .bf16,
            .exl3 => .exl3,
            .fitq2 => .fitq2,
            .affine => if (device.tensorUnits()) .tensor else .portable,
        };
        return loadImpl(a, device, t, kind, bits);
    }

    pub fn path(self: *const Kernels) Path {
        return self.kind;
    }

    fn loadImpl(a: std.mem.Allocator, device: mtl.Device, t: config.Text, kind: Path, bits: u8) !Kernels {
        const shape: route.Shape = .{ .hidden = t.hidden_size, .experts = t.n_routed_experts, .topk = t.num_experts_per_tok, .max_rows = max_rows };
        const core_src = try route.source(a, shape);
        defer a.free(core_src);
        const src = try std.mem.concat(a, u8, &.{ core_src, sources.hy4_flash_route_rows });
        defer a.free(src);
        const routes = try mtl.Library.fromSource(device, src, mtl.CompileOptions.mlx());
        defer routes.deinit();
        const sums = try mtl.Library.fromSource(device, sources.hy4_flash_affine_experts, mtl.CompileOptions.mlx());
        defer sums.deinit();
        const adds = try mtl.Library.fromSource(device, sources.elementwise, mtl.CompileOptions.mlx());
        defer adds.deinit();
        var logits = try mtl.Pipeline.init(device, routes, route.names[0], false);
        errdefer logits.deinit();
        var select = try mtl.Pipeline.init(device, routes, route.names[1], false);
        errdefer select.deinit();
        var select_rows = try mtl.Pipeline.init(device, routes, "tf_hy4_route_select_rows", false);
        errdefer select_rows.deinit();
        var select_rank = try mtl.Pipeline.init(device, routes, "tf_hy4_route_select_rank", false);
        errdefer select_rank.deinit();
        var expert = if (kind == .portable) try experts.Kernels.load(device) else null;
        errdefer if (expert) |*op| op.deinit();
        const tensors = if (kind == .tensor) try gpu_experts.Kernels.load(a, device, bits) else null;
        errdefer if (tensors) |op| op.deinit();
        var trellis = if (kind == .exl3) try exl3.Kernels.load(device) else null;
        errdefer if (trellis) |*op| op.deinit();
        var fq2 = if (kind == .fitq2) try fitq2.Kernels.load(device) else null;
        errdefer if (fq2) |*op| op.deinit();
        var sum = try mtl.Pipeline.init(device, sums, "tf_hy4_routed_sum", false);
        errdefer sum.deinit();
        return .{
            .kind = kind,
            .shape = shape,
            .logits = logits,
            .select = select,
            .select_rows = select_rows,
            .select_rank = select_rank,
            .experts = expert,
            .tensors = tensors,
            .exl3 = trellis,
            .fitq2 = fq2,
            .sum = sum,
            .add = try mtl.Pipeline.init(device, adds, "tf_add_bf16", false),
        };
    }

    pub fn deinit(self: *Kernels) void {
        self.logits.deinit();
        self.select.deinit();
        self.select_rows.deinit();
        self.select_rank.deinit();
        if (self.experts) |*op| op.deinit();
        if (self.tensors) |op| op.deinit();
        if (self.exl3) |*op| op.deinit();
        if (self.fitq2) |*op| op.deinit();
        self.sum.deinit();
        self.add.deinit();
    }

    pub fn forward(self: *const Kernels, shared: *const dense.Kernels, e: mtl.ComputeEncoder, w: *const Layer, d: *const dense.Scratch, s: *const Scratch, x: Ref, out: Ref) !void {
        return self.forwardSeam(shared, e, w, d, s, x, out, .{});
    }

    pub fn forwardSeam(self: *const Kernels, shared: *const dense.Kernels, e: mtl.ComputeEncoder, w: *const Layer, d: *const dense.Scratch, s: *const Scratch, x: Ref, out: Ref, seam: dense.Kernels.Seam) !void {
        const rows = d.shape.rows;
        const inner: u32 = w.shared_gate.outputs();
        if (rows > s.rows or s.picks != self.shape.topk or inner > d.inner_capacity) return error.ShortHy4Scratch;
        const merge = try shared.collapseSeamFrom(e, x, w.merge, w.input_norm, d, seam);
        try shared.linearsFrom(e, d.normalized, &.{
            .{ .w = w.down, .y = s.latent },
            .{ .w = w.shared_gate, .y = d.gate },
            .{ .w = w.shared_up, .y = d.up },
        }, rows);
        route.logits(e, self.logits, self.shape, dense.Kernels.dref(d.normalized), w.router, s.logits, rows);
        e.barrier();
        if (rows <= max_rows) {
            route.select(e, self.select, s.logits, w.correction, w.scale, rows, .{ 0, w.size.experts }, s.select);
        } else {
            // every row's picks and weights at once; the expert grouping comes from the picks
            const rank = w.size.experts <= 512;
            e.setPipeline(if (rank) self.select_rank else self.select_rows);
            e.setBuffer(s.logits.buf, s.logits.off, 0);
            e.setBuffer(w.correction.buf, w.correction.off, 1);
            e.setValue(route.Args{ .rows = @intCast(rows), .lo = 0, .hi = @intCast(w.size.experts), .scale = w.scale }, 2);
            e.setBuffer(s.select.pick.buf, s.select.pick.off, 3);
            e.setBuffer(s.select.wts.buf, s.select.wts.off, 4);
            e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(if (rank) 512 else 32, 1, 1));
        }
        try shared.dense.swiglu(e, dense.Kernels.dref(d.gate), dense.Kernels.dref(d.up), dense.Kernels.dref(d.inner), .{
            .rows = rows,
            .width = inner,
            .gate_stride = inner,
            .up_stride = inner,
            .y_stride = inner,
        });
        e.barrier();
        var shape = w.size;
        shape.rows = rows;
        shape.pairs = rows * s.picks;
        switch (w.expert_weights) {
            .portable => |mat| {
                const ops = self.experts orelse return error.Hy4ExpertKernelsMissing;
                const ids: experts.Ref = .{ .buffer = s.select.pick.buf };
                try ops.run(e, mat.precision, .up, .{
                    .input = .{ .buffer = s.latent.buffer },
                    .ids = ids,
                    .src_rows = .{ .buffer = s.expert_rows orelse return error.ShortHy4Scratch },
                    .weights = mat.up,
                    .output = .{ .buffer = s.pair_activations.buffer },
                }, shape);
                try shared.linear(e, w.shared_down, d.inner, s.shared, rows);
                e.barrier();
                try ops.run(e, mat.precision, .down, .{
                    .input = .{ .buffer = s.pair_activations.buffer },
                    .ids = ids,
                    .weights = mat.down,
                    .output = .{ .buffer = s.pair_outputs },
                }, shape);
            },
            .exl3 => |mat| {
                const ops = if (self.exl3) |*k| k else return error.Hy4ExpertKernelsMissing;
                try shared.linear(e, w.shared_down, d.inner, s.shared, rows);
                try ops.run(e, mat, s.exl3 orelse return error.ShortHy4Scratch, .{ .buffer = s.latent.buffer, .offset = s.latent.offset }, .{ .buffer = s.select.pick.buf, .offset = s.select.pick.off }, .{ .buffer = s.pair_activations.buffer, .offset = s.pair_activations.offset }, .{ .buffer = s.pair_outputs }, .{
                    .rows = rows,
                    .picks = s.picks,
                    .width = shape.width,
                    .inner = shape.inner,
                    .limit = shape.swiglu_limit,
                });
            },
            .fitq2 => |mat| {
                const ops = if (self.fitq2) |*k| k else return error.Hy4ExpertKernelsMissing;
                try shared.linear(e, w.shared_down, d.inner, s.shared, rows);
                try ops.run(
                    e,
                    mat,
                    s.fitq2 orelse return error.ShortHy4Scratch,
                    .{ .buffer = s.latent.buffer, .offset = s.latent.offset },
                    .{ .buffer = s.select.pick.buf, .offset = s.select.pick.off },
                    .{ .buffer = s.pair_outputs },
                    .{
                        .rows = rows,
                        .picks = s.picks,
                        .width = shape.width,
                        .inner = shape.inner,
                        .limit = shape.swiglu_limit,
                        .prompt = rows > max_rows,
                    },
                );
            },
            .bf16 => |mat| {
                const ops = &(shared.bf16 orelse return error.Hy4Bf16KernelsMissing);
                const scratch = &(s.bf16 orelse return error.ShortHy4Scratch);
                const prompt = rows > max_rows;
                const jobs = if (prompt)
                    try ops.group(e, scratch, bf16Ref(s.select.pick), bf16Ref(s.group_ids), rows, shape.pairs, shape.experts)
                else
                    try ops.prepare(e, scratch, .{
                        .pick = bf16Ref(s.select.pick),
                        .ids = bf16Ref(s.select.ids),
                        .members = bf16Ref(s.select.members),
                        .count = bf16Ref(s.select.count),
                    }, rows, shape.pairs, max_rows);
                try shared.linear(e, w.shared_down, d.inner, s.shared, rows);
                e.barrier();
                try ops.expertsForward(
                    e,
                    mat,
                    jobs,
                    .{ .buffer = s.latent.buffer, .offset = s.latent.offset },
                    .{ .buffer = s.pair_activations.buffer, .offset = s.pair_activations.offset },
                    .{ .buffer = s.pair_outputs },
                    rows,
                    shape.pairs,
                    if (prompt) shape.experts else shape.pairs,
                    s.picks,
                    shape.swiglu_limit,
                    prompt,
                );
            },
            .tensor => |mat| {
                const ops = self.tensors orelse return error.Hy4ExpertKernelsMissing;
                const tensor_scratch = s.tensors orelse return error.ShortHy4Scratch;
                const latent: lane.Ref = .{ .buf = s.latent.buffer, .off = s.latent.offset };
                const prompt = rows > max_rows;
                const jobs = if (prompt)
                    ops.group(e, tensor_scratch, tensorRef(s.select.pick), tensorRef(s.group_ids), latent, rows, shape.pairs, shape.experts, shape.width)
                else
                    ops.prepare(e, tensor_scratch, .{
                        .pick = tensorRef(s.select.pick),
                        .ids = tensorRef(s.select.ids),
                        .members = tensorRef(s.select.members),
                        .count = tensorRef(s.select.count),
                    }, latent, rows, shape.pairs, max_rows, shape.width);
                try shared.linear(e, w.shared_down, d.inner, s.shared, rows);
                e.barrier();
                ops.applyJobs(e, mat, tensor_scratch, jobs, latent, .{ .buf = s.pair_activations.buffer, .off = s.pair_activations.offset }, .{ .buf = s.pair_outputs }, shape.pairs, if (prompt) shape.experts else shape.pairs, s.picks, shape.swiglu_limit);
            },
        }
        e.barrier();
        e.setPipeline(self.sum);
        e.setBuffer(s.pair_outputs, 0, 0);
        e.setBuffer(s.select.wts.buf, 0, 1);
        e.setBuffer(s.weighted.buffer, 0, 2);
        e.setValue([2]u32{ shape.width, s.picks }, 3);
        e.dispatchThreads(mtl.Size.of(shape.width, rows, 1), mtl.Size.of(128, 1, 1));
        e.barrier();
        try shared.linear(e, w.up, s.weighted, s.routed, rows);
        e.barrier();
        try shared.tailTo(e, s.routed, s.shared, w.output_norm, merge.eps, x, out, d, merge, seam);
    }
};

fn tensorRef(ref: RouteRef) lane.Ref {
    return .{ .buf = ref.buf, .off = ref.off };
}

fn bf16Ref(ref: RouteRef) bf16_ops.Ref {
    return .{ .buffer = ref.buf, .offset = ref.off };
}
