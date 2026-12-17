//! DeepSeek-V4.1 EXL3 Metal lane: exact TwoSum kernels, fast indirect MoE, opt-in TensorOps prefill, fast decode.
const std = @import("std");
const mtl = @import("metal");
const Config = @import("dsv41").config.Config;
const x3 = @import("exl3_proj").exl3_projection;
pub const x3_fast = @import("exl3_proj").exl3_fast;
pub const x3_to = @import("exl3_proj").exl3_tensorops;
pub const x3_to_moe = @import("exl3_proj").exl3_tensorops_moe;
pub const x3_nax = @import("exl3_proj").exl3_nax;
pub const x3_nax_moe = @import("exl3_proj").exl3_nax_moe;
const x3_fd = @import("exl3_proj").exl3_fast_decode;
const nax_lane = @import("exl3_nax_lane.zig");
const nax_prefill = @import("exl3_nax_prefill.zig");
const xe = @import("experts_exl3.zig");
const reglean = @import("exl3_reglean.zig");
const glue = @import("glue.zig");
const x3_dec = @import("exl3_decode_lane.zig");

const Ref = glue.Ref;

/// #7911's tensor-unit MoE reads the same expert tables the exact kernels do.
pub const ExpertTables = xe.Tables;
pub const Matrix = x3.Matrix;
pub const NaxEntry = nax_lane.NaxEntry;
pub const WaveItem = nax_lane.WaveItem;
pub const nax_moe_max_rows = nax_lane.nax_moe_max_rows;
pub const naxMoeScratchBytes = nax_lane.naxMoeScratchBytes;
pub const canNaxExperts = nax_lane.canNaxExperts;
pub const expertsNax = nax_lane.expertsNax;
pub const naxMoeChunkedScratchBytes = nax_prefill.naxMoeChunkedScratchBytes;
pub const canNaxExpertsChunked = nax_prefill.canNaxExpertsChunked;
pub const expertsNaxChunked = nax_prefill.expertsNaxChunked;
pub const expertsNaxChunkedWith = nax_prefill.expertsNaxChunkedWith;
pub const HcPost = nax_prefill.HcPost;
pub const deq_prefill_min_rows = nax_prefill.deq_prefill_min_rows;
pub const canOutputDeqNax = nax_prefill.canOutputDeqNax;
pub const tryOutputDeqNax = nax_prefill.tryOutputDeqNax;
pub const tryProjPairDeqNax = nax_prefill.tryProjPairDeqNax;
pub const OverlappedMoe = nax_lane.OverlappedMoe;
pub const PostNorm = nax_lane.PostNorm;
pub const NormqPlan = nax_lane.NormqPlan;
pub const RopeOut = nax_lane.RopeOut;
pub const tryOverlappedMoeNax = nax_lane.tryOverlappedMoeNax;
pub const tryNormqRotInNoBarrier = nax_lane.tryNormqRotInNoBarrier;
pub const finishNormqWqbNax = nax_lane.finishNormqWqbNax;
pub const tryProjRopeNax = nax_lane.tryProjRopeNax;
pub const tryFusedOutputNax = nax_lane.tryFusedOutputNax;
const trellisKey = nax_lane.trellisKey;

/// Rows a launch takes on the exact lane: 1-256 rows bit-equal per row (32 and up use tf_exl3_matmul_prefill).
pub const max_rows = 256;
/// The vocab head and exact experts keep their 16-row scratch, which already covers every served call.
pub const head_max_rows = 16;
pub const xe_max_rows = 32;
/// Ungrouped row threshold on the fast EXL3 MoE lane (18 rows = 108 slots at topk=6).
pub const fast_max_rows: u32 = x3_fast.dispatch.ungrouped_fast_max_rows;

pub const LoadOptions = struct {
    /// Enable the pure Metal 3.2 fast MoE path (indirect bucketing + fused epilogues).
    fast_moe: bool = false,
    /// Optional `TF_EXL3_FAST_MOE128={0,1}` override; `null` uses chip-aware auto-dispatch.
    moe128: ?bool = null,
    /// TF_EXL3_ROW_SPLIT_K: K slices for the opt-in Split-K Compensated TwoSum; 0 keeps the default.
    split_k: u32 = 0,
    /// TF_EXL3_PREFILL_TENSOROPS: eligible dense and routed-MoE launches take the tensor-unit path (default off).
    prefill_tensorops: bool = false,
    /// TF_DSV41_EXL3_REGLEAN: the register-lean exact slot kernels on Apple10+ GPUs (default off).
    reglean: bool = false,
    /// TF_EXL3_FAST_DECODE: 1-8-row compensated TwoSum mul1 SWAR dense and shared decode; 0 keeps the exact path.
    fast_decode: bool = false,
};

pub const Pipes = struct {
    proj: x3.Pipelines,
    gate_up: x3.gate_up.Pipelines,
    experts: xe.Pipelines,
    fast: ?x3_fast.Pipelines = null,
    tensorops: ?x3_to.Pipelines = null,
    tensorops_moe: ?x3_to_moe.Pipelines = null,
    nax: ?x3_nax.Pipelines = null,
    nax_moe: ?x3_nax_moe.Pipelines = null,
    nax_alloc: ?std.mem.Allocator = null,
    nax_map: std.AutoHashMapUnmanaged(u64, NaxEntry) = .empty,
    nax_bufs: std.ArrayList(mtl.Buffer) = .empty,
    nax_resident: ?mtl.resident.Resident = null,
    fast_decode: ?x3_fd.Pipelines = null,

    pub fn load(device: mtl.Device) !Pipes {
        return loadWith(device, .{});
    }

    pub fn loadWith(device: mtl.Device, opts: LoadOptions) !Pipes {
        return loadWithChecked(device, opts, false);
    }

    /// The same load with a switch that fails after the fast MoE and tensor paths are acquired.
    pub fn loadWithChecked(device: mtl.Device, opts: LoadOptions, fail_after_fast: bool) !Pipes {
        var rows = try x3.Pipelines.loadWith(device, .{ .split_k = opts.split_k });
        errdefer rows.deinit();
        if (rows.split_k > x3.max_split_k) return error.InvalidExl3SplitK;
        // One partials buffer for the widest served shape: 32768 columns x at most max_split_k slices x 2 floats.
        if (rows.split_k > 1) {
            const widest: u32 = 32768;
            const bytes = std.math.mul(usize, rows.split_k, @as(usize, widest) * @sizeOf(f32) * 2) catch return error.InvalidExl3SplitK;
            rows.split_partials = try device.buffer(bytes, mtl.ResourceOptions.shared);
            rows.split_n = widest;
        }
        var pair = try x3.gate_up.Pipelines.load(device);
        errdefer pair.deinit();
        var ex_p = try xe.Pipelines.loadWith(device, .{ .lean = reglean.chosen(opts.reglean, device) });
        errdefer ex_p.deinit();
        var fp: ?x3_fast.Pipelines = if (opts.fast_moe)
            try x3_fast.Pipelines.loadWith(device, .{ .moe128 = opts.moe128 })
        else
            null;
        errdefer if (fp) |*q| q.deinit();
        var to: ?x3_to.Pipelines = if (opts.prefill_tensorops and device.tensorUnits())
            try x3_to.Pipelines.load(device)
        else
            null;
        errdefer if (to) |*tp| tp.deinit();
        var tom: ?x3_to_moe.Pipelines = if (opts.prefill_tensorops and device.tensorUnits())
            try x3_to_moe.Pipelines.load(device)
        else
            null;
        errdefer if (tom) |*tp| tp.deinit();
        if (fail_after_fast) return error.InjectedLoadFailure;
        var fd: ?x3_fd.Pipelines = if (opts.fast_decode) try x3_fd.Pipelines.load(device) else null;
        errdefer if (fd) |*q| q.deinit();
        var np: ?x3_nax.Pipelines = if (opts.fast_moe and device.hasMetal4())
            x3_nax.Pipelines.load(device) catch null
        else
            null;
        errdefer if (np) |*n| n.deinit();
        const nm: ?x3_nax_moe.Pipelines = if (opts.fast_moe and device.hasMetal4())
            x3_nax_moe.Pipelines.load(device) catch null
        else
            null;
        return .{ .proj = rows, .gate_up = pair, .experts = ex_p, .fast = fp, .tensorops = to, .tensorops_moe = tom, .nax = np, .nax_moe = nm, .fast_decode = fd };
    }

    /// One-shot GPU K-repack of dense EXL3 matrices for Metal 4 NAX tensor-op projection kernels.
    pub fn prepareNaxMatrices(p: *Pipes, a: std.mem.Allocator, io: std.Io, device: mtl.Device, queue: mtl.Queue, matrices: []const Matrix) !void {
        const np = if (p.nax) |*n| n else return;
        const max_chunk: usize = 1 << 30; // 1 GiB per repacked buffer chunk
        const Item = struct { m: Matrix, kind: x3_nax.FastKind, buf_idx: usize, off: usize };
        var items: std.ArrayList(Item) = .empty;
        defer items.deinit(a);
        var chunk_sizes: std.ArrayList(usize) = .empty;
        defer chunk_sizes.deinit(a);
        var cur_off: usize = 0;

        for (matrices) |m| {
            if (m.k % 128 != 0 or m.n % 32 != 0) continue;
            const kind = x3_nax.FastKind.from(m.codebook, m.width.halves) orelse continue;
            const bytes = std.mem.alignForward(usize, try m.storageBytes(), 256);
            if (cur_off > 0 and cur_off + bytes > max_chunk) {
                try chunk_sizes.append(a, cur_off);
                cur_off = 0;
            }
            try items.append(a, .{ .m = m, .kind = kind, .buf_idx = chunk_sizes.items.len, .off = cur_off });
            cur_off += bytes;
        }
        if (items.items.len == 0) return;
        try chunk_sizes.append(a, cur_off);

        p.nax_alloc = a;
        try p.nax_bufs.ensureTotalCapacity(a, chunk_sizes.items.len);
        var total_bytes: u64 = 0;
        for (chunk_sizes.items) |sz| {
            const b = try device.buffer(sz, mtl.ResourceOptions.shared);
            p.nax_bufs.appendAssumeCapacity(b);
            total_bytes += sz;
        }
        try p.nax_map.ensureTotalCapacity(a, @intCast(items.items.len));
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const enc = cb.compute(.serial);
        for (items.items) |it| {
            const dst = p.nax_bufs.items[it.buf_idx];
            try np.encodeRepack(enc, it.m, dst, it.off);
            p.nax_map.putAssumeCapacity(trellisKey(it.m), .{ .kind = it.kind, .buf = dst, .off = it.off });
        }
        enc.end();
        cb.commit();
        cb.wait();
        var res_bufs: std.ArrayList(mtl.Buffer) = .empty;
        defer res_bufs.deinit(a);
        try res_bufs.appendSlice(a, p.nax_bufs.items);
        if (p.fast) |fp| try res_bufs.append(a, fp.codebook_table);
        p.nax_resident = try mtl.resident.Resident.holdUnder(a, io, device, queue, res_bufs.items, "dsv41 exl3 nax", null);
        std.log.info("dsv41 metal: EXL3 Metal 4 NAX repacked {d} dense matrices ({d} MiB)", .{ items.items.len, total_bytes >> 20 });
    }

    pub fn deinit(p: *Pipes) void {
        if (p.nax_resident) |*r| r.deinit();
        for (p.nax_bufs.items) |b| b.deinit();
        if (p.nax_alloc) |a| {
            p.nax_bufs.deinit(a);
            p.nax_map.deinit(a);
        }
        if (p.nax_moe) |*nm| nm.deinit();
        if (p.nax) |*np| np.deinit();
        if (p.fast) |*fp| fp.deinit();
        if (p.tensorops_moe) |*tp| tp.deinit();
        if (p.tensorops) |*tp| tp.deinit();
        if (p.fast_decode) |*fd| fd.deinit();
        p.proj.deinit();
        p.gate_up.deinit();
        p.experts.deinit();
    }
};

/// Maximum rows per fast ungrouped MoE chunk given `topk` (keeps main's 224-slot gate/up grouping budget).
pub fn fastMaxRows(topk: u32) u32 {
    const k = @max(topk, 1);
    const by_plan: u32 = @intCast(@min(x3_fast.moe_plan_max_rows, 224) / (2 * k));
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
        const cap: usize = if (i == 9) head_max_rows else max_rows;
        _ = try x3.scratchBytes(s[0], s[1], cap);
    }
    _ = try x3.gate_up.scratchBytes(c.hidden, c.expert_width, max_rows);
}

/// wo_a's groups an EXL3 pack may hold (the release has 8).
pub const max_groups = 8;

/// Scratch of one launch at the widest linear; the vocab head and exact experts stay at 16 rows.
pub fn scratchBytes(c: *const Config) !usize {
    if (c.format != .exl3) return 0;
    var most: usize = 0;
    var buf: [11][2]usize = undefined;
    for (shapes(c, &buf), 0..) |s, i| {
        const cap: usize = if (i == 9) head_max_rows else max_rows; // shapes() tenth entry is the vocab head
        most = @max(most, try x3.scratchBytes(s[0], s[1], cap));
    }
    const gu = try x3.gate_up.scratchBytes(c.hidden, c.expert_width, max_rows);
    const call: xe.Call = .{
        .rows = xe_max_rows,
        .k = c.hidden,
        .n = c.expert_width,
        .experts = c.experts,
        .topk = c.topk,
    };
    const fast_slots: usize = @as(usize, fastMaxRows(c.topk)) * c.topk;
    const fast_moe = try x3_fast.moeScratchBytes(c.hidden, c.expert_width, fast_slots);
    const nax_slots: usize = @as(usize, 64) * c.topk;
    const nax_moe = std.mem.alignForward(usize, try naxMoeScratchBytes(c.hidden, c.expert_width, nax_slots), 256) +
        @max(std.mem.alignForward(usize, try x3.scratchBytes(c.hidden, c.expert_width, 64), 256) * 2, std.mem.alignForward(usize, try x3.scratchBytes(c.expert_width, c.hidden, 64), 256));
    return @max(@max(most, gu), @max(@max(xe.scratchBytes(call), fast_moe), nax_moe));
}

pub fn view(r: Ref) x3.View {
    return .{ .buffer = r.buf, .offset = r.off };
}

fn at(r: Ref, bytes: usize) Ref {
    return .{ .buf = r.buf, .off = r.off + bytes };
}

/// Rows per launch that fit the scratch: the request, capped at 256 normally and 16 for the wide vocab head.
fn chunkRows(k: usize, n: usize, rows: u32, scratch_bytes: usize) !u32 {
    const cap = @min(rows, max_rows);
    const head_cap = @min(rows, head_max_rows);
    if (try x3.scratchBytes(k, n, cap) <= scratch_bytes) return cap;
    if (try x3.scratchBytes(k, n, head_cap) <= scratch_bytes) return head_cap;
    return error.ScratchTooSmall;
}

fn lookupNax(p: *const Pipes, m: Matrix) ?NaxEntry {
    if (p.nax == null) return null;
    return p.nax_map.get(trellisKey(m));
}

/// x [rows][k] bf16 through `m` into y [rows][n] (bf16 or fp32); `scratch` holds one launch.
pub fn proj(p: *const Pipes, e: mtl.ComputeEncoder, m: Matrix, in: Ref, out: Ref, rows: u32, f32_out: bool, scratch: Ref) !void {
    if (rows == 0) return;
    if (p.fast != null) if (p.nax) |*np| if (try nax_prefill.tryProjDeqNax(np, e, m, in, out, rows, f32_out, scratch)) return;
    if (p.tensorops) |*to| {
        if (try x3_to.encodeDense(to, e, m, view(in), view(out), .{ .count = rows, .x_stride = m.k, .y_stride = m.n, .output = if (f32_out) .f32 else .bf16 })) return;
    }
    if (p.fast_decode) |fd| {
        if (x3_fd.eligible(m, rows) and m.n % 128 == 0) {
            try x3_fd.encodeHybrid(&fd, &p.proj, e, m, view(in), view(out), view(scratch), rows, f32_out, true);
            return;
        }
    }
    try projExact(p, e, m, in, out, rows, f32_out, scratch);
}

/// The exact lane: rotate_in, the row kernels and rotate_out through `scratch`, its trailing barrier kept.
fn projExact(p: *const Pipes, e: mtl.ComputeEncoder, m: Matrix, in: Ref, out: Ref, rows: u32, f32_out: bool, scratch: Ref) !void {
    const ob: usize = if (f32_out) 4 else 2;
    const avail = scratch.buf.length() -| scratch.off;
    const use_nax_wide = p.fast != null and lookupNax(p, m) != null;
    const step = (if (use_nax_wide) nax_lane.naxProjChunkRows(m.k, m.n, rows, avail) else null) orelse try chunkRows(m.k, m.n, rows, avail);
    var r: u32 = 0;
    while (r < rows) : (r += step) {
        const n = @min(step, rows - r);
        const rs: x3.Rows = .{ .count = n, .x_stride = m.k, .y_stride = m.n, .output = if (f32_out) .f32 else .bf16 };
        const xv = view(at(in, r * m.k * 2));
        const yv = view(at(out, r * m.n * ob));
        const sv = view(scratch);
        if (p.fast) |*fp| {
            if (lookupNax(p, m)) |ne| {
                const sums = view(at(scratch, try x3_fast.sumsOffset(m.k, n)));
                try x3_fast.encode.encodeDenseRotateIn(fp, e, m, xv, sv, rs);
                p.nax.?.encodeMatmul(e, m, ne.kind, ne.buf, ne.off, sv, sums, n);
                try x3_fast.encode.encodeDenseRotateOut(fp, e, m, sums, yv, rs);
            } else {
                try x3_fast.encode.encodeDense(fp, e, m, xv, yv, sv, rs, .{});
            }
        } else {
            try x3.encode(&p.proj, e, m, xv, yv, sv, rs);
        }
    }
}

/// Runs multiple independent dense EXL3 projections concurrently via NAX wave batching when eligible.
pub fn projWave(p: *const Pipes, e: mtl.ComputeEncoder, items: []const WaveItem, rows: u32, scratch: Ref) !void {
    if (rows == 0 or items.len == 0) return;
    if (p.fast) |*fp| {
        if (p.nax) |*np| {
            if (try nax_lane.tryProjWave(fp, np, &p.nax_map, e, items, rows, scratch)) return;
        }
    }
    for (items) |it| try proj(p, e, it.m, it.in, it.out, rows, it.f32_out, scratch);
}

/// `proj` for a wave the caller closes: the fused launch writes `out` with no scratch and no trailing barrier.
pub fn projWaveSingle(p: *const Pipes, e: mtl.ComputeEncoder, m: Matrix, in: Ref, out: Ref, rows: u32, f32_out: bool, scratch: Ref) !void {
    if (rows == 0) return;
    if (p.tensorops) |*to| {
        const rs: x3.Rows = .{
            .count = rows,
            .x_stride = m.k,
            .y_stride = m.n,
            .output = if (f32_out) .f32 else .bf16,
        };
        if (try x3_to.encodeDense(to, e, m, view(in), view(out), rs)) return;
    }
    if (p.fast_decode) |fd| {
        if (x3_fd.eligible(m, rows) and m.n % 128 == 0) {
            try x3_fd.encodeHybrid(&fd, &p.proj, e, m, view(in), view(out), view(scratch), rows, f32_out, false);
            return;
        }
    }
    try projExact(p, e, m, in, out, rows, f32_out, scratch);
}

/// One projection of a wave the caller closes: its matrix, its input and the output it lands in.
pub const Wave = struct { m: Matrix, in: Ref, out: Ref, f32_out: bool = false };

/// A wave of one to eight projections: every sums launch back to back, one barrier, every rotate_out.
pub fn projWaveBatch(p: *const Pipes, e: mtl.ComputeEncoder, items: []const Wave, rows: u32, scratch: Ref, trail_barrier: bool) !void {
    if (rows == 0 or items.len == 0) return;
    if (p.fast_decode) |fd| {
        var fast = items.len <= 8;
        for (items) |it| {
            if (!x3_fd.eligible(it.m, rows) or it.m.n % 128 != 0) {
                fast = false;
                break;
            }
        }
        if (fast) {
            var v: [8]x3_fd.WaveItem = undefined;
            for (items, 0..) |it, i| v[i] = .{ .m = it.m, .in = view(it.in), .out = view(it.out), .f32_out = it.f32_out };
            try x3_fd.encodeWave(&fd, &p.proj, e, v[0..items.len], rows, view(scratch), trail_barrier);
            return;
        }
    }
    for (items) |it| try projWaveSingle(p, e, it.m, it.in, it.out, rows, it.f32_out, scratch);
}

/// The shared expert's w1 and w3 on x [rows][k], its clamped SwiGLU into y and that SwiGLU's act_quant into yq.
pub fn gateUp(p: *const Pipes, e: mtl.ComputeEncoder, w1: Matrix, w3: Matrix, in: Ref, y: Ref, yq: Ref, rows: u32, limit: f32, scratch: Ref) !void {
    if (p.fast != null) if (p.nax) |*np| if (try nax_prefill.tryGateUpDeqNax(np, e, w1, w3, in, y, yq, rows, limit, scratch)) return;
    if (p.tensorops) |*to| {
        if (p.tensorops_moe) |*moe| {
            const rs: x3.Rows = .{ .count = rows, .x_stride = w1.k, .y_stride = w1.n };
            if (rows >= 16 and x3_to.supports(w1, rows, rs) and x3_to.supports(w3, rows, rs)) {
                _ = try x3_to.encodeDense(to, e, w1, view(in), view(y), rs);
                _ = try x3_to.encodeDense(to, e, w3, view(in), view(yq), rs);
                x3_to_moe.encodeSwigluActq(moe, e, view(y), view(yq), view(y), view(yq), rows, @intCast(w1.n), limit);
                return;
            }
        }
    }
    if (p.fast_decode) |fd| {
        if (x3_fd.eligible(w1, rows) and x3_fd.eligible(w3, rows) and w1.n % 128 == 0 and w1.n == w3.n) {
            try x3_fd.encodeGateUp(&fd, &p.gate_up, e, w1, w3, view(in), view(y), view(yq), rows, limit, view(scratch));
            return;
        }
    }
    const avail = scratch.buf.length() -| scratch.off;
    const use_nax_wide = p.fast != null and lookupNax(p, w1) != null and lookupNax(p, w3) != null;
    const step = (if (use_nax_wide) nax_lane.naxChunkRows(w1.k, w1.n, rows, max_rows, avail / 2) else null) orelse max_rows;
    var r: u32 = 0;
    while (r < rows) : (r += step) {
        const n = @min(step, rows - r);
        const rs: x3.Rows = .{ .count = n, .x_stride = w1.k, .y_stride = w1.n };
        const xo = r * w1.k * 2;
        const yo = r * w1.n * 2;
        if (p.fast) |*fp| {
            const half = try x3.scratchBytes(w1.k, w1.n, n);
            const sg = view(scratch);
            const su = view(at(scratch, half));
            const xv = view(at(in, xo));
            const yv = view(at(y, yo));
            const yqv = view(at(yq, yo));
            const ag = try x3.matrixArgs(w1, xv, yv, sg, rs);
            const au = try x3.matrixArgs(w3, xv, yqv, su, rs);
            const ne1 = lookupNax(p, w1);
            const ne3 = lookupNax(p, w3);
            if (ne1 != null and ne3 != null) {
                // Both w1 and w3 use disjoint scratch halves: batch rotate_in and NAX matmul concurrently.
                try x3_fast.encode.encodeDenseRotateInNoBarrier(fp, e, w1, xv, sg, rs);
                try x3_fast.encode.encodeDenseRotateInNoBarrier(fp, e, w3, xv, su, rs);
                e.barrier();
                p.nax.?.encodeMatmulNoBarrier(e, w1, ne1.?.kind, ne1.?.buf, ne1.?.off, sg, x3.sumsView(sg, ag), n);
                p.nax.?.encodeMatmulNoBarrier(e, w3, ne3.?.kind, ne3.?.buf, ne3.?.off, su, x3.sumsView(su, au), n);
                e.barrier();
            } else {
                try x3_fast.encode.encodeDense(fp, e, w1, xv, yv, sg, rs, .{ .no_epilogue = true });
                try x3_fast.encode.encodeDense(fp, e, w3, xv, yqv, su, rs, .{ .no_epilogue = true });
            }
            e.setPipeline(p.gate_up.swiglu);
            const views = [_]x3.View{ x3.sumsView(sg, ag), x3.sumsView(su, au), w1.svh, w3.svh, w1.bias orelse w1.svh, w3.bias orelse w3.svh, yv, yqv };
            for (views, 0..) |v, i| e.setBuffer(v.buffer, v.offset, i);
            e.setValue(ag, 8);
            e.setValue(au, 9);
            e.setValue(limit, 10);
            e.dispatchGroups(.{ .width = w1.n / 128, .height = n }, .{ .width = 32 });
            e.barrier();
        } else {
            try x3.gate_up.encode(&p.proj, &p.gate_up, e, w1, w3, view(at(in, xo)), view(at(y, yo)), view(at(yq, yo)), view(scratch), rs, limit);
        }
    }
}

/// The exact TwoSum routed experts of up to 16 rows: gate and up with the route weight inside, then down into `out`.
pub fn experts(p: *const Pipes, e: mtl.ComputeEncoder, in: Ref, t: xe.Tables, r: xe.Route, act: Ref, out: Ref, scratch: Ref, c: xe.Call, limit: f32) !void {
    try xe.check(c, t);
    xe.up(&p.experts, e, cast(in), t, r, cast(act), cast(scratch), c, limit);
    xe.down(&p.experts, e, cast(act), t, r, cast(out), cast(scratch), c);
}

/// True when the loaded MoE tensor path can take this call; its descriptors must hold the five served widths.
pub fn canTensorOpsMoE(p: *const Pipes, t: xe.Tables, hidden: u32, expert_width: u32, topk: u32, rows: u32) bool {
    if (p.tensorops_moe == null or t.count == 0 or t.count > x3_to_moe.max_experts) return false;
    if (!x3_to_moe.descriptorsSupported(.{ .buffer = t.gate.buf, .offset = t.gate.off }, t.count)) return false;
    if (!x3_to_moe.descriptorsSupported(.{ .buffer = t.up.buf, .offset = t.up.off }, t.count)) return false;
    if (!x3_to_moe.descriptorsSupported(.{ .buffer = t.down.buf, .offset = t.down.off }, t.count)) return false;
    return x3_to_moe.supports(.{ .rows = rows, .experts = t.count, .picks = topk, .hidden = hidden, .width = expert_width, .limit = 10.0 });
}

/// Count a loaded MoE lane's call that stayed on the exact kernels.
pub fn noteMoeFallback() void {
    x3_to_moe.noteFallback();
}

/// Routed MoE through the plan and five TensorOps buckets, then the fused act_quant and combine.
pub fn expertsTensorOps(
    p: *const Pipes,
    e: mtl.ComputeEncoder,
    in: Ref,
    t: xe.Tables,
    picks: Ref,
    wts: Ref,
    shared_down: Ref,
    out: Ref,
    act: Ref,
    eout: Ref,
    rows: u32,
    hidden: u32,
    expert_width: u32,
    topk: u32,
    limit: f32,
    has_shared: bool,
) !bool {
    const moe = if (p.tensorops_moe) |*m| m else {
        x3_to_moe.noteFallback();
        return false;
    };
    const gate_desc = x3.View{ .buffer = t.gate.buf, .offset = t.gate.off };
    const up_desc = x3.View{ .buffer = t.up.buf, .offset = t.up.off };
    const down_desc = x3.View{ .buffer = t.down.buf, .offset = t.down.off };
    return x3_to_moe.encodeMoE(moe, e, gate_desc, up_desc, down_desc, view(picks), view(wts), view(shared_down), view(in), view(act), view(eout), view(out), .{
        .rows = rows,
        .experts = t.count,
        .picks = topk,
        .hidden = hidden,
        .width = expert_width,
        .limit = limit,
        .has_shared = has_shared,
    });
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

/// The shared expert and the routed experts in six overlapped stages (exl3_decode_lane.zig holds the schedule).
pub fn moeFastDecode(p: *const Pipes, e: mtl.ComputeEncoder, w1: Matrix, w3: Matrix, w2: Matrix, t: xe.Tables, in: Ref, picks: Ref, wts: Ref, sact: Ref, sactq: Ref, sout: Ref, out: Ref, scratch: Ref, rows: u32, hidden: u32, expert_width: u32, topk: u32, limit: f32) !void {
    const fd = if (p.fast_decode) |*q| q else return error.UnsupportedExl3FastDecode;
    const fp = if (p.fast) |*q| q else return error.UnsupportedExl3FastDecode;
    return x3_dec.moeFastDecode(fd, fp, &p.proj, &p.gate_up, e, w1, w3, w2, t, in, picks, wts, sact, sactq, sout, out, scratch, rows, hidden, expert_width, topk, limit);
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
    try std.testing.expectEqual(false, (LoadOptions{}).prefill_tensorops);
    try std.testing.expectEqual(false, (LoadOptions{}).fast_decode);
    const bytes = try scratchBytes(&c);
    try std.testing.expectEqual(@as(usize, 34_209_792), bytes);
    try std.testing.expect(bytes < 40 * 1024 * 1024);
    try std.testing.expect(bytes < try x3.scratchBytes(c.hidden, c.vocab, max_rows));
    try std.testing.expectEqual(max_rows, try chunkRows(c.hidden, c.expert_width, max_rows, bytes));
    try std.testing.expectEqual(head_max_rows, try chunkRows(c.hidden, c.vocab, max_rows, bytes));
    const one_row = try x3.scratchBytes(c.hidden, c.vocab, 1);
    try std.testing.expectEqual(@as(u32, 1), try chunkRows(c.hidden, c.vocab, 1, one_row));
    try std.testing.expectEqual(head_max_rows, try chunkRows(c.hidden, c.vocab, 32, try x3.scratchBytes(c.hidden, c.vocab, 16)));
    try std.testing.expectEqual(@as(?u32, 64), nax_lane.naxProjChunkRows(c.hidden, c.vocab, 64, bytes));
    try std.testing.expectEqual(@as(?u32, 64), nax_lane.naxProjChunkRows(c.hidden, c.vocab, 128, bytes));
    try std.testing.expectError(error.ScratchTooSmall, chunkRows(c.hidden, c.vocab, max_rows, 0));
}
