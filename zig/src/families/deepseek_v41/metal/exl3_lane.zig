//! DeepSeek-V4.1 EXL3 Metal lane: exact TwoSum kernels and pure Metal 3.2 fast indirect MoE + epilogues.
const std = @import("std");
const mtl = @import("metal");
const Config = @import("dsv41").config.Config;
const x3 = @import("exl3_proj").exl3_projection;
pub const x3_fast = @import("exl3_proj").exl3_fast;
const xe = @import("experts_exl3.zig");
const glue = @import("glue.zig");

const Ref = glue.Ref;
pub const Matrix = x3.Matrix;

/// Rows a launch of the exact routed experts takes: 1-16 rows bit-equal per row, the most `experts.check` admits.
pub const max_rows = 16;
/// Rows a dense or gate/up launch takes: 1-256 rows bit-equal per row (32 and up use tf_exl3_matmul_prefill).
pub const dense_max_rows = 256;
/// The vocab head keeps its 16-row scratch.
pub const head_max_rows = 16;
pub const xe_max_rows = 16;
/// Ungrouped row threshold on the fast EXL3 MoE lane (18 rows = 108 slots at topk=6).
pub const fast_max_rows: u32 = x3_fast.dispatch.ungrouped_fast_max_rows;

pub const LoadOptions = struct {
    /// Enable the pure Metal 3.2 fast MoE path (indirect bucketing + fused epilogues).
    fast_moe: bool = false,
    /// Optional `TF_EXL3_FAST_MOE128={0,1}` override; `null` uses chip-aware auto-dispatch.
    moe128: ?bool = null,
    /// TF_EXL3_ROW_SPLIT_K: K slices for the opt-in Split-K Compensated TwoSum; 0 keeps the default.
    split_k: u32 = 0,
};

pub const Pipes = struct {
    proj: x3.Pipelines,
    gate_up: x3.gate_up.Pipelines,
    experts: xe.Pipelines,
    fast: ?x3_fast.Pipelines = null,

    pub fn load(device: mtl.Device) !Pipes {
        return loadWith(device, .{});
    }

    pub fn loadWith(device: mtl.Device, opts: LoadOptions) !Pipes {
        var rows = try x3.Pipelines.load(device);
        errdefer rows.deinit();
        const want = if (rows.row_split != null and rows.row_reduce != null) opts.split_k else 0;
        if (want > x3.max_split_k) return error.InvalidExl3SplitK;
        rows.split_k = want;
        // One partials buffer for the widest served shape: 32768 columns x at most max_split_k slices x 2 floats.
        if (rows.split_k > 1) {
            const widest: u32 = 32768;
            const bytes = std.math.mul(usize, rows.split_k, @as(usize, widest) * @sizeOf(f32) * 2) catch return error.InvalidExl3SplitK;
            rows.split_partials = try device.buffer(bytes, mtl.ResourceOptions.shared);
            rows.split_n = widest;
        }
        var pair = try x3.gate_up.Pipelines.load(device);
        errdefer pair.deinit();
        var ex_p = try xe.Pipelines.load(device);
        errdefer ex_p.deinit();
        const fp: ?x3_fast.Pipelines = if (opts.fast_moe)
            try x3_fast.Pipelines.loadWith(device, .{ .moe128 = opts.moe128 })
        else
            null;
        return .{ .proj = rows, .gate_up = pair, .experts = ex_p, .fast = fp };
    }

    pub fn deinit(p: *Pipes) void {
        if (p.fast) |*fp| fp.deinit();
        p.proj.deinit();
        p.gate_up.deinit();
        p.experts.deinit();
    }
};

/// Maximum rows per fast ungrouped MoE chunk given `topk` (respects `moe_plan_max_rows` = 224 gate+up slots).
pub fn fastMaxRows(topk: u32) u32 {
    const k = @max(topk, 1);
    const by_plan: u32 = @intCast(x3_fast.moe_plan_max_rows / (2 * k));
    return @min(fast_max_rows, @max(by_plan, 1));
}

/// True when `t` and `(hidden, expert_width, topk, rows)` satisfy the fused fast MoE preconditions.
pub fn canFastExperts(t: xe.Tables, hidden: u32, expert_width: u32, topk: u32, rows: u32) bool {
    if (rows == 0 or topk == 0 or topk > 8 or rows > fastMaxRows(topk)) return false;
    if (t.count == 0 or hidden % 128 != 0 or expert_width % 128 != 0) return false;
    if (t.gate.buf.id != t.up.buf.id) return false;
    const expected_up_off = t.gate.off + @as(usize, t.count) * @sizeOf(x3.ExpertDescriptor);
    if (t.up.off != expected_up_off) return false;
    const slots = @as(usize, rows) * topk;
    const gu_sums_off = x3_fast.sumsOffset(hidden, 2 * slots) catch return false;
    return slots * expert_width * 2 <= gu_sums_off;
}

/// Each linear's K x N of an EXL3 pack: the kernels decode whole 128-value Hadamard blocks on both sides.
fn shapes(c: *const Config, out: *[11][2]usize) []const [2]usize {
    const kg = @as(usize, c.heads) / c.o_groups * c.head_dim;
    out[0..10].* = .{
        .{ c.hidden, c.q_lora },                          .{ c.hidden, c.head_dim },
        .{ c.q_lora, @as(usize, c.heads) * c.head_dim },  .{ kg, c.o_lora },
        .{ @as(usize, c.o_groups) * c.o_lora, c.hidden }, .{ c.q_lora, @as(usize, c.index_heads) * c.index_dim },
        .{ c.head_dim, c.index_dim },                     .{ c.hidden, c.expert_width },
        .{ c.expert_width, c.hidden },                    .{ c.hidden, c.vocab },
    };
    if (c.engram_layers.len == 0) return out[0..10];
    out[10] = .{ @as(usize, c.hashCols()) * c.engram_head_dim, (@as(usize, c.hc_mult) + 1) * c.hidden };
    return out[0..11];
}

/// A config whose linears an EXL3 pack cannot hold on this lane is refused before any kernel is built.
pub fn check(c: *const Config) !void {
    if (c.format != .exl3) return;
    if (c.o_groups > max_groups) return error.UnsupportedShape;
    var buf: [11][2]usize = undefined;
    for (shapes(c, &buf), 0..) |s, i| {
        const cap: usize = if (i == 9) head_max_rows else dense_max_rows;
        _ = try x3.scratchBytes(s[0], s[1], cap);
    }
    _ = try x3.gate_up.scratchBytes(c.hidden, c.expert_width, dense_max_rows);
}

/// wo_a's groups an EXL3 pack may hold (the release has 8).
pub const max_groups = 8;

/// Scratch of one launch at the widest linear; the vocab head and exact experts stay at 16 rows.
pub fn scratchBytes(c: *const Config) !usize {
    if (c.format != .exl3) return 0;
    var most: usize = 0;
    var buf: [11][2]usize = undefined;
    for (shapes(c, &buf), 0..) |s, i| {
        const cap: usize = if (i == 9) head_max_rows else dense_max_rows; // shapes() tenth entry is the vocab head
        most = @max(most, try x3.scratchBytes(s[0], s[1], cap));
    }
    const gu = try x3.gate_up.scratchBytes(c.hidden, c.expert_width, dense_max_rows);
    const call: xe.Call = .{
        .rows = xe_max_rows,
        .k = c.hidden,
        .n = c.expert_width,
        .experts = c.experts,
        .topk = c.topk,
    };
    const fast_slots: usize = @as(usize, fastMaxRows(c.topk)) * c.topk;
    const fast_moe = try x3_fast.moeScratchBytes(c.hidden, c.expert_width, fast_slots);
    return @max(@max(most, gu), @max(xe.scratchBytes(call), fast_moe));
}

pub fn view(r: Ref) x3.View {
    return .{ .buffer = r.buf, .offset = r.off };
}

fn at(r: Ref, bytes: usize) Ref {
    return .{ .buf = r.buf, .off = r.off + bytes };
}

/// Rows per launch that fit the scratch: the request, capped at 256 normally and 16 for the wide vocab head.
fn chunkRows(k: usize, n: usize, rows: u32, scratch_bytes: usize) !u32 {
    const cap = @min(rows, dense_max_rows);
    const head_cap = @min(rows, head_max_rows);
    if (try x3.scratchBytes(k, n, cap) <= scratch_bytes) return cap;
    if (try x3.scratchBytes(k, n, head_cap) <= scratch_bytes) return head_cap;
    return error.ScratchTooSmall;
}

/// x [rows][k] bf16 through `m` into y [rows][n] (bf16 or fp32); `scratch` holds one launch.
pub fn proj(p: *const Pipes, e: mtl.ComputeEncoder, m: Matrix, in: Ref, out: Ref, rows: u32, f32_out: bool, scratch: Ref) !void {
    if (rows == 0) return;
    const ob: usize = if (f32_out) 4 else 2;
    const step = try chunkRows(m.k, m.n, rows, scratch.buf.length() -| scratch.off);
    var r: u32 = 0;
    while (r < rows) : (r += step) {
        const n = @min(step, rows - r);
        const rs: x3.Rows = .{ .count = n, .x_stride = m.k, .y_stride = m.n, .output = if (f32_out) .f32 else .bf16 };
        try x3.encode(&p.proj, e, m, view(at(in, r * m.k * 2)), view(at(out, r * m.n * ob)), view(scratch), rs);
    }
}

/// The shared expert's w1 and w3 on x [rows][k], its clamped SwiGLU into y and that SwiGLU's act_quant into yq.
pub fn gateUp(p: *const Pipes, e: mtl.ComputeEncoder, w1: Matrix, w3: Matrix, in: Ref, y: Ref, yq: Ref, rows: u32, limit: f32, scratch: Ref) !void {
    var r: u32 = 0;
    while (r < rows) : (r += dense_max_rows) {
        const n = @min(dense_max_rows, rows - r);
        const rs: x3.Rows = .{ .count = n, .x_stride = w1.k, .y_stride = w1.n };
        const yo = r * w1.n * 2;
        try x3.gate_up.encode(&p.proj, &p.gate_up, e, w1, w3, view(at(in, r * w1.k * 2)), view(at(y, yo)), view(at(yq, yo)), view(scratch), rs, limit);
    }
}

/// The exact TwoSum routed experts of up to 16 rows: gate and up with the route weight inside, then down into `out`.
pub fn experts(p: *const Pipes, e: mtl.ComputeEncoder, in: Ref, t: xe.Tables, r: xe.Route, act: Ref, out: Ref, scratch: Ref, c: xe.Call, limit: f32) !void {
    try xe.check(c, t);
    xe.up(&p.experts, e, cast(in), t, r, cast(act), cast(scratch), c, limit);
    xe.down(&p.experts, e, cast(act), t, r, cast(out), cast(scratch), c);
}

/// Fast Metal 3.2 routed MoE (chip-aware W=8/moe128) with fused rot_swiglu_prerotate and rot_combine.
pub fn expertsFast(
    fp: *const x3_fast.Pipelines,
    e: mtl.ComputeEncoder,
    in: Ref,
    t: xe.Tables,
    picks: Ref,
    wts: Ref,
    shared_down: Ref,
    out: Ref,
    scratch: Ref,
    rows: u32,
    hidden: u32,
    expert_width: u32,
    topk: u32,
    limit: f32,
    has_shared: bool,
) !void {
    const slots: usize = @as(usize, rows) * topk;
    const gu_slots: usize = slots * 2;
    const gu_part = try x3_fast.partialsOffset(hidden, expert_width, gu_slots);
    const dn_part = try x3_fast.partialsOffset(expert_width, hidden, slots);
    const tail_off = @max(gu_part + x3_fast.moe_plan_bytes, dn_part + x3_fast.moe_plan_bytes);
    const routes_bytes = x3_fast.align16(gu_slots * 4);
    const fused_ids = at(scratch, tail_off);
    const fused_sources = at(scratch, tail_off + routes_bytes);

    x3_fast.encode.encodeGateUpRoutes(fp, e, view(picks), view(fused_ids), view(fused_sources), .{
        .rows = rows,
        .picks = topk,
        .experts = t.count,
    });
    const gate_desc = x3.View{ .buffer = t.gate.buf, .offset = t.gate.off };
    const down_desc = x3.View{ .buffer = t.down.buf, .offset = t.down.off };
    try x3_fast.encode.encodeIndexed(fp, e, .{
        .descriptors = gate_desc,
        .count = @as(usize, t.count) * 2,
        .k = hidden,
        .n = expert_width,
    }, view(in), view(scratch), view(scratch), .{
        .count = gu_slots,
        .x_stride = hidden,
        .y_stride = expert_width,
        .input_ids = view(fused_sources),
        .input_rows = rows,
        .output_rows = gu_slots,
        .routes = .{ .ids = view(fused_ids), .repeat = 1 },
    }, .{ .no_epilogue = true });

    const gu_sums_off = try x3_fast.sumsOffset(hidden, gu_slots);
    const gu_sums_gate = at(scratch, gu_sums_off);
    const gu_sums_up = at(gu_sums_gate, slots * expert_width * 4);
    x3_fast.encode.encodeRotSwiGLUPreRotate(
        fp,
        e,
        view(gu_sums_gate),
        view(gu_sums_up),
        view(wts),
        view(picks),
        view(fused_ids),
        gate_desc,
        down_desc,
        view(scratch),
        .{
            .rows = @intCast(slots),
            .k = expert_width,
            .weighted = 1,
            .experts = t.count,
            .gateup_experts = t.count * 2,
            .up_row_off = @intCast(slots),
            .act_quant = 1,
            .limit = limit,
        },
    );

    try x3_fast.encode.encodeIndexed(fp, e, .{
        .descriptors = down_desc,
        .count = t.count,
        .k = expert_width,
        .n = hidden,
    }, view(scratch), view(scratch), view(scratch), .{
        .count = slots,
        .x_stride = expert_width,
        .y_stride = hidden,
        .input_rows = slots,
        .output_rows = slots,
        .routes = .{ .ids = view(picks), .repeat = 1 },
    }, .{ .prerotated = true, .no_epilogue = true });

    const dn_sums_off = try x3_fast.sumsOffset(expert_width, slots);
    x3_fast.encode.encodeRotCombine(
        fp,
        e,
        view(at(scratch, dn_sums_off)),
        view(shared_down),
        view(picks),
        down_desc,
        view(out),
        .{
            .rows = rows,
            .n = hidden,
            .picks = topk,
            .experts = t.count,
            .shared_stride = hidden,
            .y_stride = hidden,
            .has_shared = @intFromBool(has_shared),
        },
    );
}

fn cast(r: Ref) xe.Ref {
    return .{ .buf = r.buf, .off = r.off };
}

test "an EXL3 config's scratch holds its widest launch and the release's takes none" {
    var c: Config = .{};
    try std.testing.expectEqual(@as(usize, 0), try scratchBytes(&.{ .format = .release_fp8 }));
    try check(&c);
    try std.testing.expectEqual(@as(u32, 18), fastMaxRows(6));
    try std.testing.expectEqual(@as(u32, 14), fastMaxRows(8));
    try std.testing.expect((try scratchBytes(&c)) >= 16 * 5120 * 2 + 16 * @as(usize, c.vocab) * 4);
    try std.testing.expect((try scratchBytes(&c)) >= try x3_fast.moeScratchBytes(c.hidden, c.expert_width, 18 * 6));
    c.q_lora = 1200;
    try std.testing.expectError(error.UnsupportedExl3Shape, check(&c));
    try std.testing.expectError(error.UnsupportedExl3Shape, scratchBytes(&c));
}

test "EXL3 scratch caps the vocab head and exact experts at 16 rows" {
    const c: Config = .{};
    const bytes = try scratchBytes(&c);
    try std.testing.expectEqual(@as(usize, 34_209_792), bytes);
    try std.testing.expectEqual(@as(u32, xe_max_rows), max_rows);
    try std.testing.expectEqual(@as(u32, 256), dense_max_rows);
    try std.testing.expect(bytes < 40 * 1024 * 1024);
    try std.testing.expect(bytes < try x3.scratchBytes(c.hidden, c.vocab, dense_max_rows));
    try std.testing.expectEqual(dense_max_rows, try chunkRows(c.hidden, c.expert_width, dense_max_rows, bytes));
    try std.testing.expectEqual(head_max_rows, try chunkRows(c.hidden, c.vocab, dense_max_rows, bytes));
    const one_row = try x3.scratchBytes(c.hidden, c.vocab, 1);
    try std.testing.expectEqual(@as(u32, 1), try chunkRows(c.hidden, c.vocab, 1, one_row));
    try std.testing.expectEqual(head_max_rows, try chunkRows(c.hidden, c.vocab, 32, try x3.scratchBytes(c.hidden, c.vocab, 16)));
    try std.testing.expectError(error.ScratchTooSmall, chunkRows(c.hidden, c.vocab, dense_max_rows, 0));
}
