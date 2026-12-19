//! Qwen4 Metal 3.2 FITQ 1.0 storage layout, unified-memory residency, dispatch descriptors and packer.
const std = @import("std");
const core = @import("core");
const fitq_plan = @import("fitq_plan");
const fq = core.checkpoint.fitq_model.format;
const contract = @import("metal_fitq_contract.zig");
const cfg = @import("config.zig");
const schema = @import("weights.zig");

pub const Args = fitq_plan.Args;
pub const Span = fitq_plan.Span;
pub const Layout = fitq_plan.Layout;
pub const Dispatch = fitq_plan.Dispatch;
pub const Dequant = fitq_plan.Dequant;
pub const Budget = fitq_plan.Budget;
pub const oracle = fitq_plan.oracle;

pub const AbsoluteSpans = struct {
    payload: Span,
    scales: Span,
    sign_in: Span,
    sign_out: Span,
    bytes: u64,

    pub fn at(base: u64, layout: Layout) !AbsoluteSpans {
        if (base % fitq_plan.alignment != 0) return error.BadShape;
        _ = try contract.add(base, layout.bytes);
        return .{
            .payload = .{ .offset = try contract.add(base, layout.payload.offset), .bytes = layout.payload.bytes },
            .scales = .{ .offset = try contract.add(base, layout.scales.offset), .bytes = layout.scales.bytes },
            .sign_in = .{ .offset = try contract.add(base, layout.sign_in.offset), .bytes = layout.sign_in.bytes },
            .sign_out = .{ .offset = try contract.add(base, layout.sign_out.offset), .bytes = layout.sign_out.bytes },
            .bytes = layout.bytes,
        };
    }
};

pub const DenseDescriptor = struct {
    name: []const u8,
    layer: ?usize,
    entry_index: usize,
    plan: fitq_plan.Plan,
    buffer_offset: u64,

    pub fn spans(d: DenseDescriptor) !AbsoluteSpans {
        return AbsoluteSpans.at(d.buffer_offset, d.plan.layout);
    }

    pub fn dispatch(d: DenseDescriptor, tokens: u32) !Dispatch {
        return fitq_plan.dispatch(d.plan, tokens, 1, null);
    }

    pub fn dequant(d: DenseDescriptor) !Dequant {
        return fitq_plan.dequantize(d.plan.args);
    }
};

pub const MoeLayerDescriptor = struct {
    layer: usize,
    gu_plan: fitq_plan.Plan,
    gu_offset: u64,
    down_plan: fitq_plan.Plan,
    down_offset: u64,

    pub fn guSpans(m: MoeLayerDescriptor) !AbsoluteSpans {
        return AbsoluteSpans.at(m.gu_offset, m.gu_plan.layout);
    }

    pub fn downSpans(m: MoeLayerDescriptor) !AbsoluteSpans {
        return AbsoluteSpans.at(m.down_offset, m.down_plan.layout);
    }

    pub fn dispatchGu(m: MoeLayerDescriptor, tokens: u32, topk: u32, routes: []const u32) !Dispatch {
        return fitq_plan.dispatch(m.gu_plan, tokens, topk, routes);
    }

    pub fn dispatchDown(m: MoeLayerDescriptor, tokens: u32, topk: u32, routes: []const u32) !Dispatch {
        return fitq_plan.dispatch(m.down_plan, tokens, topk, routes);
    }

    pub fn dequantGu(m: MoeLayerDescriptor) !Dequant {
        return fitq_plan.dequantize(m.gu_plan.args);
    }

    pub fn dequantDown(m: MoeLayerDescriptor) !Dequant {
        return fitq_plan.dequantize(m.down_plan.args);
    }
};

pub const LayerDescriptor = struct {
    layer: usize,
    dense: []const DenseDescriptor,
    moe: ?MoeLayerDescriptor = null,
};

pub const ModelPlan = struct {
    model_dense: []const DenseDescriptor,
    layers: []const LayerDescriptor,
    coded_weight_bytes: u64,
    exact_weight_bytes: u64,
    row_table_bytes: u64,
    total_weight_bytes: u64,

    /// Builds 256-byte-aligned unified-memory spans and per-layer Metal dispatch descriptors.
    pub fn build(a: std.mem.Allocator, inv: contract.Inventory, c: *const cfg.Config) !ModelPlan {
        if (inv.layers.len != 0 and inv.layers.len != c.layers) return error.BadShape;
        var model_count: usize = 0;
        const per_layer_counts = try a.alloc(usize, c.layers);
        defer a.free(per_layer_counts);
        @memset(per_layer_counts, 0);
        for (inv.dense) |entry| {
            if (entry.layer) |idx| {
                if (idx >= c.layers) return error.BadShape;
                per_layer_counts[idx] += 1;
            } else model_count += 1;
        }
        const model_dense = try a.alloc(DenseDescriptor, model_count);
        errdefer a.free(model_dense);
        const layers = try a.alloc(LayerDescriptor, c.layers);
        var built_layers: usize = 0;
        errdefer {
            for (layers[0..built_layers]) |l| a.free(l.dense);
            a.free(layers);
        }
        const layer_bufs = try a.alloc([]DenseDescriptor, c.layers);
        defer a.free(layer_bufs);
        for (0..c.layers) |i| {
            const buf = try a.alloc(DenseDescriptor, per_layer_counts[i]);
            layer_bufs[i] = buf;
            layers[i] = .{ .layer = i, .dense = buf, .moe = null };
            built_layers += 1;
        }
        const layer_pos = try a.alloc(usize, c.layers);
        defer a.free(layer_pos);
        @memset(layer_pos, 0);
        var model_pos: usize = 0;
        var cursor: u64 = 0;
        for (inv.dense, 0..) |entry, idx| {
            const at = try contract.alignUp(cursor);
            cursor = try contract.add(at, entry.projection.plan.layout.bytes);
            const desc: DenseDescriptor = .{
                .name = entry.name,
                .layer = entry.layer,
                .entry_index = idx,
                .plan = entry.projection.plan,
                .buffer_offset = at,
            };
            if (entry.layer) |layer_idx| {
                layer_bufs[layer_idx][layer_pos[layer_idx]] = desc;
                layer_pos[layer_idx] += 1;
            } else {
                model_dense[model_pos] = desc;
                model_pos += 1;
            }
        }
        for (inv.layers) |le| {
            if (le.layer >= c.layers) return error.BadShape;
            const gu_at = try contract.alignUp(cursor);
            cursor = try contract.add(gu_at, le.gu_plan.layout.bytes);
            const dn_at = try contract.alignUp(cursor);
            cursor = try contract.add(dn_at, le.down_plan.layout.bytes);
            layers[le.layer].moe = .{
                .layer = le.layer,
                .gu_plan = le.gu_plan,
                .gu_offset = gu_at,
                .down_plan = le.down_plan,
                .down_offset = dn_at,
            };
        }
        const coded_bytes = try contract.alignUp(cursor);
        var row_bytes: u64 = 0;
        for (inv.row_tables) |rt| row_bytes = try contract.add(row_bytes, rt.decoded_bytes);
        const total = try contract.add(try contract.add(coded_bytes, inv.exact_bytes), row_bytes);
        return .{
            .model_dense = model_dense,
            .layers = layers,
            .coded_weight_bytes = coded_bytes,
            .exact_weight_bytes = inv.exact_bytes,
            .row_table_bytes = row_bytes,
            .total_weight_bytes = total,
        };
    }

    pub fn deinit(self: ModelPlan, a: std.mem.Allocator) void {
        a.free(self.model_dense);
        for (self.layers) |l| a.free(l.dense);
        a.free(self.layers);
    }

    pub fn findDense(self: ModelPlan, name: []const u8) ?DenseDescriptor {
        for (self.model_dense) |d| if (std.mem.eql(u8, d.name, name)) return d;
        for (self.layers) |l| for (l.dense) |d| if (std.mem.eql(u8, d.name, name)) return d;
        return null;
    }

    /// Unified-memory residency budget counting compressed weights, exact tensors and tables once.
    pub fn budget(self: ModelPlan, kv: u64, activations: u64, runtime: u64, reserve: u64) Budget {
        return .{
            .weights = self.total_weight_bytes,
            .kv = kv,
            .activations = activations,
            .runtime = runtime,
            .reserve = reserve,
        };
    }
};

fn copyPair(dst: []u8, a_slice: []const u8, b_slice: ?[]const u8) !void {
    const b_len: usize = if (b_slice) |b| b.len else 0;
    const total = std.math.add(usize, a_slice.len, b_len) catch return error.Overflow;
    if (dst.len != total) return error.BadPartSize;
    @memcpy(dst[0..a_slice.len], a_slice);
    if (b_slice) |b| @memcpy(dst[a_slice.len..][0..b.len], b);
}

fn spanSlice(buf: []u8, sp: Span) ![]u8 {
    const end = try contract.add(sp.offset, sp.bytes);
    if (end > buf.len) return error.ShortOutput;
    return buf[@intCast(sp.offset)..][0..@intCast(sp.bytes)];
}

fn constSpanSlice(buf: []const u8, sp: Span) ![]const u8 {
    const end = try contract.add(sp.offset, sp.bytes);
    if (end > buf.len) return error.ShortOutput;
    return buf[@intCast(sp.offset)..][0..@intCast(sp.bytes)];
}

/// Copies a validated dense or fused projection directly into its 256-byte-aligned Metal buffer span.
pub fn packProjection(proj: contract.Projection, dst: []u8) !void {
    const lay = proj.plan.layout;
    if (dst.len < lay.bytes) return error.ShortOutput;
    try copyPair(try spanSlice(dst, lay.payload), contract.rawBytes(proj.first), if (proj.second) |r| contract.rawBytes(r) else null);
    try copyPair(try spanSlice(dst, lay.scales), proj.first.parts.s_row, if (proj.second) |r| r.parts.s_row else null);
    if (lay.sign_in.bytes > 0) try copyPair(try spanSlice(dst, lay.sign_in), proj.sign_in, null);
    if (lay.sign_out.bytes > 0)
        try copyPair(try spanSlice(dst, lay.sign_out), proj.first.parts.out_signs, if (proj.second) |r| r.parts.out_signs else null);
}

/// Packs all experts of one MoE bank contiguously into Metal 3.2 `fitq_plan.Layout` buffer spans.
pub fn packExperts(list: []const contract.Expert, plan: fitq_plan.Plan, comptime is_gu: bool, dst: []u8) !void {
    if (list.len == 0 or list.len != plan.args.experts) return error.BadShape;
    if (dst.len < plan.layout.bytes) return error.ShortOutput;
    var single_args = plan.args;
    single_args.experts = 1;
    const one = try fitq_plan.storage(single_args);
    const payload = try spanSlice(dst, plan.layout.payload);
    const scales = try spanSlice(dst, plan.layout.scales);
    const sign_in = try spanSlice(dst, plan.layout.sign_in);
    const sign_out = try spanSlice(dst, plan.layout.sign_out);
    for (list, 0..) |e, idx| {
        const p = if (is_gu) e.gu else e.down;
        if (!fitq_plan.sameExpert(p.plan, plan)) return error.MixedExperts;
        const p_off: usize = @intCast(try contract.mul(idx, one.payload.bytes));
        const s_off: usize = @intCast(try contract.mul(idx, one.scales.bytes));
        try copyPair(payload[p_off..][0..@intCast(one.payload.bytes)], contract.rawBytes(p.first), if (p.second) |r| contract.rawBytes(r) else null);
        try copyPair(scales[s_off..][0..@intCast(one.scales.bytes)], p.first.parts.s_row, if (p.second) |r| r.parts.s_row else null);
        if (one.sign_in.bytes > 0) {
            const si_off: usize = @intCast(try contract.mul(idx, one.sign_in.bytes));
            try copyPair(sign_in[si_off..][0..@intCast(one.sign_in.bytes)], p.sign_in, null);
        }
        if (one.sign_out.bytes > 0) {
            const so_off: usize = @intCast(try contract.mul(idx, one.sign_out.bytes));
            try copyPair(sign_out[so_off..][0..@intCast(one.sign_out.bytes)], p.first.parts.out_signs, if (p.second) |r| r.parts.out_signs else null);
        }
    }
}

/// Packs every coded dense projection and contiguous MoE bank into one 256-byte-aligned Metal buffer.
pub fn packModel(inv: contract.Inventory, plan: ModelPlan, dst: []u8) !void {
    if (dst.len < plan.coded_weight_bytes) return error.ShortOutput;
    @memset(dst[0..@intCast(plan.coded_weight_bytes)], 0);
    for (plan.model_dense) |d| {
        const slice = dst[@intCast(d.buffer_offset)..][0..@intCast(d.plan.layout.bytes)];
        try packProjection(inv.dense[d.entry_index].projection, slice);
    }
    for (plan.layers) |l| {
        for (l.dense) |d| {
            const slice = dst[@intCast(d.buffer_offset)..][0..@intCast(d.plan.layout.bytes)];
            try packProjection(inv.dense[d.entry_index].projection, slice);
        }
        if (l.moe) |m| {
            const le = inv.layers[l.layer];
            try packExperts(le.experts, m.gu_plan, true, dst[@intCast(m.gu_offset)..][0..@intCast(m.gu_plan.layout.bytes)]);
            try packExperts(le.experts, m.down_plan, false, dst[@intCast(m.down_offset)..][0..@intCast(m.down_plan.layout.bytes)]);
        }
    }
}

pub const PackedView = struct { rec: fq.Record, sign_in: []const u8 };

/// Binds one expert's `fitq.Record` view directly over a packed Metal buffer span for oracle checks.
pub fn recordFromPacked(args: Args, layout: Layout, packed_bytes: []const u8, expert_idx: usize) !PackedView {
    if (expert_idx >= args.experts) return error.BadRoutes;
    if (args.code > 7) return error.BadCode;
    if (packed_bytes.len < layout.bytes) return error.ShortOutput;
    var single_args = args;
    single_args.experts = 1;
    const one = try fitq_plan.storage(single_args);
    const payload = try constSpanSlice(packed_bytes, layout.payload);
    const scales = try constSpanSlice(packed_bytes, layout.scales);
    const sign_in_all = try constSpanSlice(packed_bytes, layout.sign_in);
    const sign_out_all = try constSpanSlice(packed_bytes, layout.sign_out);
    const p_off: usize = @intCast(try contract.mul(expert_idx, one.payload.bytes));
    const s_off: usize = @intCast(try contract.mul(expert_idx, one.scales.bytes));
    const si_off: usize = @intCast(try contract.mul(expert_idx, one.sign_in.bytes));
    const so_off: usize = @intCast(try contract.mul(expert_idx, one.sign_out.bytes));
    const p_slice = payload[p_off..][0..@intCast(one.payload.bytes)];
    const s_slice = scales[s_off..][0..@intCast(one.scales.bytes)];
    const si_slice = if (one.sign_in.bytes > 0) sign_in_all[si_off..][0..@intCast(one.sign_in.bytes)] else &.{};
    const so_slice = if (one.sign_out.bytes > 0) sign_out_all[so_off..][0..@intCast(one.sign_out.bytes)] else &.{};
    const plain = args.code == 7;
    return .{
        .rec = .{
            .name = "packed",
            .kind = if (plain) .plain8 else .@"packed",
            .layer = 0,
            .role = "",
            .rank = 2,
            .shape = .{ args.n, args.k, 1, 1, 1 },
            .code = if (plain) null else @fromBackingInt(@intCast(args.code)),
            .unit = if (plain) 0 else args.unit,
            .rot_in = args.rot_in,
            .rot_out = args.rot_out,
            .sign_in = if (args.rot_in > 1) "packed.signs" else null,
            .parts = .{
                .streams = if (plain) &.{} else p_slice,
                .u8 = if (plain) p_slice else &.{},
                .s_row = s_slice,
                .out_signs = so_slice,
            },
        },
        .sign_in = si_slice,
    };
}

/// Evaluates a packed dense descriptor for `tokens` rows from `model_buf` using the FP32/BF16 oracle.
pub fn evalDensePacked(desc: DenseDescriptor, model_buf: []const u8, tokens: u32, x: []const u16, y: []u16, scratch: []f32) !void {
    const disp = try desc.dispatch(tokens);
    if (@as(u64, x.len) * 2 < disp.input_bytes or @as(u64, y.len) * 2 < disp.output_bytes) return error.ShortOutput;
    const k: usize = desc.plan.args.k;
    const n: usize = desc.plan.args.n;
    if (scratch.len < k + n) return error.ShortOutput;
    const end = try contract.add(desc.buffer_offset, desc.plan.layout.bytes);
    if (end > model_buf.len) return error.ShortOutput;
    const view = try recordFromPacked(desc.plan.args, desc.plan.layout, model_buf[@intCast(desc.buffer_offset)..][0..@intCast(desc.plan.layout.bytes)], 0);
    for (0..tokens) |tok| {
        oracle.gemv(&view.rec, view.sign_in, x[tok * k ..][0..k], y[tok * n ..][0..n], scratch);
    }
}

/// Evaluates a packed MoE bank directly from `model_buf` using the exact FP32/BF16 MoE oracle.
pub fn evalMoePacked(a: std.mem.Allocator, plan: fitq_plan.Plan, offset: u64, model_buf: []const u8, x: []const u16, routes: []const u32, tokens: u32, topk: u32, y: []u16, scratch: []f32) !void {
    const disp = try fitq_plan.dispatch(plan, tokens, topk, routes);
    if (@as(u64, x.len) * 2 < disp.input_bytes or @as(u64, y.len) * 2 < disp.output_bytes) return error.ShortOutput;
    if (scratch.len < @as(usize, plan.args.k) + @as(usize, plan.args.n)) return error.ShortOutput;
    const end = try contract.add(offset, plan.layout.bytes);
    if (end > model_buf.len) return error.ShortOutput;
    const bank = model_buf[@intCast(offset)..][0..@intCast(plan.layout.bytes)];
    const recs = try a.alloc(fq.Record, plan.args.experts);
    defer a.free(recs);
    const sis = try a.alloc([]const u8, plan.args.experts);
    defer a.free(sis);
    for (0..plan.args.experts) |e| {
        const view = try recordFromPacked(plan.args, plan.layout, bank, e);
        recs[e] = view.rec;
        sis[e] = view.sign_in;
    }
    oracle.moe(recs, sis, x, routes, topk, y, scratch);
}

/// Checked unified-memory activation and routing scratch bytes for up to `max_tokens` tokens.
pub fn scratchBytes(c: *const cfg.Config, max_tokens: u32) !u64 {
    if (max_tokens == 0) return error.BadDispatch;
    const q_width = try contract.mul(try contract.mul(2, c.heads), c.head_dim);
    const max_w: u64 = @max(
        @max(@as(u64, c.wide()), @as(u64, c.convWidth())),
        @max(@max(q_width, @as(u64, c.intermediate)), @as(u64, c.ple_dim)),
    );
    const dense_io = try contract.alignUp(try contract.mul(try contract.mul(max_tokens, max_w), 4));
    if (c.experts == 0) return dense_io;
    if (c.top_k == 0 or c.top_k > c.experts) return error.Qwen4RouterGeometry;
    const slots = try contract.mul(max_tokens, c.top_k);
    const routes = try contract.alignUp(try contract.mul(slots, 4));
    const gu_out = try contract.alignUp(try contract.mul(try contract.mul(slots, try contract.mul(2, c.intermediate)), 2));
    const act = try contract.alignUp(try contract.mul(try contract.mul(slots, c.intermediate), 2));
    const dn_out = try contract.alignUp(try contract.mul(try contract.mul(slots, c.hidden), 2));
    return contract.add(try contract.add(try contract.add(try contract.add(dense_io, routes), gu_out), act), dn_out);
}

pub const ProfileRates = struct {
    dense_code: u32 = 7,
    moe_gu_code: u32 = 3,
    moe_down_code: u32 = 3,
    head_code: u32 = 7,
    rot_in: u32 = 128,
    rot_out: u32 = 1,
    moe_gu_rot_in: u32 = 512,
    moe_gu_rot_out: u32 = 1,
    moe_down_rot_in: u32 = 512,
    moe_down_rot_out: u32 = 1,
    embed_plain8: bool = true,
};

pub const ProfileEstimate = struct {
    coded_weights: u64 = 0,
    exact_weights: u64 = 0,
    ple_table_bytes: u64 = 0,
    total_weights: u64 = 0,
    dense_count: usize = 0,
    moe_layers: usize = 0,

    pub fn withPleTables(e: ProfileEstimate) !u64 {
        return contract.add(e.total_weights, e.ple_table_bytes);
    }

    pub fn budget(e: ProfileEstimate, kv: u64, activations: u64, runtime: u64, reserve: u64) Budget {
        return .{ .weights = e.total_weights, .kv = kv, .activations = activations, .runtime = runtime, .reserve = reserve };
    }
};

/// Estimates Qwen4 compressed unified-memory residency from config geometry without mapping files.
pub fn estimateProfile(c: *const cfg.Config, rates: ProfileRates) !ProfileEstimate {
    if (rates.dense_code > 7 or rates.moe_gu_code > 7 or rates.moe_down_code > 7 or rates.head_code > 7)
        return error.BadCode;
    var sink: EstimateSink = .{ .c = c, .rates = rates };
    var p: cfg.Problem = .{};
    try schema.walkPacked(c, .causal, .bf16, &sink, &p);
    var est = sink.est;
    if (c.experts > 0) {
        if (c.top_k == 0 or c.top_k > c.experts) return error.Qwen4RouterGeometry;
        const gu_n = std.math.cast(u32, try contract.mul(2, c.intermediate)) orelse return error.BadShape;
        const h = std.math.cast(u32, c.hidden) orelse return error.BadShape;
        const inter = std.math.cast(u32, c.intermediate) orelse return error.BadShape;
        const ex = std.math.cast(u32, c.experts) orelse return error.BadShape;
        const gu = try fitq_plan.storage(.{ .n = gu_n, .k = h, .code = rates.moe_gu_code, .rot_in = rates.moe_gu_rot_in, .rot_out = rates.moe_gu_rot_out, .experts = ex, .tokens = 1, .topk = 1, .unit = 1 });
        const dn = try fitq_plan.storage(.{ .n = h, .k = inter, .code = rates.moe_down_code, .rot_in = rates.moe_down_rot_in, .rot_out = rates.moe_down_rot_out, .experts = ex, .tokens = 1, .topk = 1, .unit = 1 });
        const per_layer = try contract.add(gu.bytes, dn.bytes);
        est.coded_weights = try contract.add(est.coded_weights, try contract.mul(per_layer, c.layers));
        est.moe_layers = c.layers;
    }
    est.total_weights = try contract.add(est.coded_weights, est.exact_weights);
    return est;
}

const EstimateSink = struct {
    c: *const cfg.Config,
    rates: ProfileRates,
    est: ProfileEstimate = .{},

    pub fn take(s: *EstimateSink, name: []const u8, want: schema.Want) !void {
        if (want.role == .matrix) {
            const n = want.shape.dims[0];
            const k = want.shape.dims[1];
            if (n % 16 == 0 and k % 16 == 0) {
                const n32 = std.math.cast(u32, n) orelse return error.BadShape;
                const k32 = std.math.cast(u32, k) orelse return error.BadShape;
                const is_head = std.mem.endsWith(u8, name, "lm_head");
                const code = if (is_head) s.rates.head_code else s.rates.dense_code;
                const lay = try fitq_plan.storage(.{
                    .n = n32,
                    .k = k32,
                    .code = code,
                    .rot_in = s.rates.rot_in,
                    .rot_out = s.rates.rot_out,
                    .experts = 1,
                    .tokens = 1,
                    .topk = 1,
                    .unit = 1,
                });
                s.est.coded_weights = try contract.add(s.est.coded_weights, lay.bytes);
                s.est.dense_count += 1;
                return;
            }
            const bytes = try contract.alignUp(try contract.mul(try contract.mul(n, k), 2));
            s.est.exact_weights = try contract.add(s.est.exact_weights, bytes);
            return;
        }
        if (want.role == .embedding and std.mem.endsWith(u8, name, "embed_tokens")) {
            const n = want.shape.dims[0];
            const k = want.shape.dims[1];
            const elem_bytes: u64 = if (s.rates.embed_plain8 and !s.c.tie_embeddings) 1 else 2;
            const raw = try contract.mul(try contract.mul(n, k), elem_bytes);
            const scales: u64 = if (elem_bytes == 1) try contract.mul(n, 2) else 0;
            const total = try contract.alignUp(try contract.add(raw, scales));
            s.est.exact_weights = try contract.add(s.est.exact_weights, total);
            return;
        }
        var elems: u64 = 1;
        for (want.shape.dims[0..want.shape.rank]) |d| elems = try contract.mul(elems, d);
        const elem_size: u64 = switch (want.role) {
            .integer_vector => 8,
            .fp8_table => 1,
            else => 2,
        };
        const bytes = try contract.alignUp(try contract.mul(elems, elem_size));
        if (want.role == .bf16_table or want.role == .fp8_table or want.role == .embedding) {
            s.est.ple_table_bytes = try contract.add(s.est.ple_table_bytes, bytes);
        } else {
            s.est.exact_weights = try contract.add(s.est.exact_weights, bytes);
        }
    }
};
