//! Per-layer logs outlive verification; a single layer scratch slab is reused by caller-ordered encoders.
const std = @import("std");
const metal = @import("metal");
const abi = @import("gdn_contract.zig");
const gdn = @import("gdn.zig");
const Plan = @import("gdn_plan.zig").Plan;
const Budget = @import("gdn_pool.zig").Budget;
const Ref = @import("projection.zig").Ref;
const Tensor = @import("gpu_weights.zig").Tensor;
const profile = @import("core").gpu_profile;
const Kernels = @import("gdn_library.zig").Kernels;

const ChunkNaxArgs = extern struct {
    nk: u32,
    nv: u32,
    rows: u32,
    nc: u32,
    is_sigmoid: u32,
    norm_round: u32,
    conv_round: u32,
    eps: f32,
    off_q: u64,
    off_k: u64,
    off_v: u64,
    off_w: u64,
    off_u: u64,
    off_kdt: u64,
    off_m: u64,
    off_lg: u64,
    off_beta: u64,
    off_gend: u64,
};

const ChunkNax = struct {
    pack: metal.Pipeline,
    wy: metal.Pipeline,
    recur: metal.Pipeline,
    recur_marks: ?metal.Pipeline = null,
    scratch: metal.Buffer,
    max_r: usize,

    fn load(device: metal.Device, shape: abi.Shape, capacity: usize) ?ChunkNax {
        if (comptime !@hasDecl(metal.Library, "fromSourceNoLog")) return null;
        if (!device.tensorUnits()) return null;
        if (shape.c.dk != 128 or shape.c.dv != 128 or shape.c.k_heads == 0 or shape.c.v_heads % shape.c.k_heads != 0) return null;
        if (!(@import("sys").environment.read(bool, "TF_Q27_GDN_CHUNK", true) catch true)) return null;
        const runtime_sources = @import("qwen_runtime_sources");
        const pool = metal.objc.Pool.push();
        defer pool.pop();
        const src = runtime_sources.gdn_chunk_nax ++ "\n" ++ runtime_sources.gdn_chunk_nax_recur ++ "\n" ++ runtime_sources.gdn_chunk_nax_q27;
        const lib = metal.Library.fromSourceNoLog(device, src, metal.CompileOptions.mlx()) catch return null;
        defer lib.deinit();
        const pack = metal.Pipeline.initOptional(device, lib, "q27_gdn_chunk_pack", false) catch return null;
        errdefer pack.deinit();
        const wy = metal.Pipeline.initOptional(device, lib, "qwen4_gdn_chunk_wy", false) catch return null;
        errdefer wy.deinit();
        const recur = metal.Pipeline.initOptional(device, lib, "qwen4_gdn_chunk_recur_nax", false) catch return null;
        errdefer recur.deinit();
        if (pack.maxThreads() < 128 or wy.maxThreads() < 128 or recur.maxThreads() < 128) return null;
        const recur_marks_raw = metal.Pipeline.initOptional(device, lib, "q27_gdn_chunk_recur_marks_nax", false) catch null;
        const recur_marks: ?metal.Pipeline = if (recur_marks_raw) |rm| blk: {
            if (rm.maxThreads() < 128) {
                rm.deinit();
                break :blk null;
            }
            break :blk rm;
        } else null;
        errdefer if (recur_marks) |rm| rm.deinit();
        const max_r = @max(@as(usize, 64), std.mem.alignForward(usize, capacity, 64));
        const max_nc = max_r / 64;
        const nv = shape.c.v_heads;
        const mat_b = nv * max_r * 128 * 2;
        const m_b = nv * max_nc * 64 * 64 * 2;
        const vec_b = nv * max_r * 4;
        const gend_b = nv * max_nc * 4;
        const total = mat_b * 6 + m_b + vec_b * 2 + gend_b + 256;
        const scratch = device.buffer(total, metal.ResourceOptions.private) catch return null;
        return .{ .pack = pack, .wy = wy, .recur = recur, .recur_marks = recur_marks, .scratch = scratch, .max_r = max_r };
    }

    fn deinit(cn: *ChunkNax) void {
        cn.scratch.deinit();
        if (cn.recur_marks) |rm| rm.deinit();
        cn.recur.deinit();
        cn.wy.deinit();
        cn.pack.deinit();
    }
};
/// The rollback bank is a lease from the recurrent scratch owner CUDA's windows use (core/recurrent_workspace.zig).
const Scratch = @import("core").recurrent_workspace.Workspace(metal.Buffer);
const queue = 0; // one pool, one queue: the model's

pub const PromptMarks = @import("gdn_marks_gpu.zig").Bank;

const Field = enum { state, history, next_history, qkv, query, key, value, decay, mixing, snapshots, recurrent };

pub const Metadata = struct {
    parents: Ref,
    windows: Ref,
    row_slots: Ref,
    segments: Ref,
    keeps: Ref,
    kept_rows: Ref,
    slot_steps: Ref,
    flows: ?Ref = null,

    pub fn upload(m: Metadata, plan: Plan) !void {
        if (m.flows) |r| {
            const bytes = std.mem.sliceAsBytes(plan.flows);
            if (r.offset > r.buffer.length() or bytes.len > r.buffer.length() - r.offset) return error.ShortGdnMetadata;
            @memcpy(r.buffer.contents()[r.offset..][0..bytes.len], bytes);
        }
        inline for (.{ "parents", "windows", "row_slots", "segments", "keeps", "kept_rows", "slot_steps" }) |name| {
            const r = @field(m, name);
            const bytes = std.mem.sliceAsBytes(@field(plan, name));
            if (r.offset > r.buffer.length() or bytes.len > r.buffer.length() - r.offset) return error.ShortGdnMetadata;
        }
        inline for (.{ "parents", "windows", "row_slots", "segments", "keeps", "kept_rows", "slot_steps" }) |name| {
            const r = @field(m, name);
            const bytes = std.mem.sliceAsBytes(@field(plan, name));
            @memcpy(r.buffer.contents()[r.offset..][0..bytes.len], bytes);
        }
    }
};

pub const Scalars = struct {
    conv: gdn.Span,
    a_log: gdn.Span,
    dt: gdn.Span,
    norm: gdn.Span,
    kinds: abi.WeightKinds,

    pub fn from(g: @import("gpu_weights.zig").Gdn) !Scalars {
        return .{ .conv = tensorSpan(g.conv), .a_log = tensorSpan(g.a_log), .dt = tensorSpan(g.dt), .norm = tensorSpan(g.norm), .kinds = .{ .conv = try abi.storage(g.conv.dtype), .a_log = try abi.storage(g.a_log.dtype), .dt = try abi.storage(g.dt.dtype), .norm = try abi.storage(g.norm.dtype) } };
    }
};

pub const DevicePlan = struct { host: Plan, metadata: Metadata, skip_upload: bool = false };
/// z, a and b in their own rows, or (zba_stride > 0) views into one fused zba row.
pub const Refs = struct { z: Ref, a: Ref, b: Ref, output: Ref, scalars: Scalars, zba_stride: u32 = 0, out_sums: ?@import("quant_gpu.zig").Sums = null };

pub const Pool = struct {
    budget: Budget,
    buffers: [std.enums.values(Field).len]metal.Buffer,
    kernels: Kernels,
    chunk_nax: ?ChunkNax = null,
    before: ?metal.Buffer = null, // the leased bank's buffer, while `lease` holds it
    scratch: Scratch,
    lease: ?Scratch.Lease = null,
    marks: ?*PromptMarks = null, // borrowed through one synchronous plain prompt and its cache callbacks
    before_slots: usize = 0,
    profiler: ?*profile.Trace = null,
    tree_mode: gdn.TreeMode = .auto,
    residency: ?metal.ResidencySet.Follow = null,
    myelin_open: ?@import("myelin_open.zig").Hook = null,

    pub fn setResident(pool: *Pool, hook: ?metal.ResidencySet.Follow) void {
        if (pool.residency) |f| metal.resident.fields.apply(pool, f, false);
        if (pool.residency) |f| if (pool.chunk_nax) |cn| metal.resident.fields.one(cn.scratch, f, false);
        pool.residency = hook;
        if (hook) |f| metal.resident.fields.apply(pool, f, true);
        if (hook) |f| if (pool.chunk_nax) |cn| metal.resident.fields.one(cn.scratch, f, true);
    }

    /// One state a slot: every round's keeps stay in their slots and update them in place.
    pub fn init(gpa: std.mem.Allocator, device: metal.Device, shape: abi.Shape, layers: usize, slots: usize, capacity: usize) !Pool {
        const budget = try Budget.init(shape, layers, slots, capacity);
        if (capacity % 16 != 0) return error.BadGdnProjectionCapacity;
        const buffers = try allocateBuffers(device, budget);
        errdefer for (buffers) |buffer| buffer.deinit();
        const kernels = try Kernels.init(device);
        const chunk_nax = ChunkNax.load(device, shape, capacity);
        return .{ .budget = budget, .buffers = buffers, .kernels = kernels, .chunk_nax = chunk_nax, .scratch = emptyScratch(gpa) };
    }

    pub fn allocateBuffers(device: metal.Device, budget: Budget) !@FieldType(Pool, "buffers") {
        const widths = budget.allocationSizes();
        var buffers: [widths.len]metal.Buffer = undefined;
        var count: usize = 0;
        errdefer for (buffers[0..count]) |buffer| buffer.deinit();
        for (widths, &buffers) |bytes, *buffer| {
            buffer.* = try device.buffer(@max(bytes, 16), metal.ResourceOptions.shared | metal.ResourceOptions.untracked);
            count += 1;
        }
        for ([_]Field{ .state, .history }) |field| @memset(buffers[@backingInt(field)].contents()[0..widths[@backingInt(field)]], 0);
        return buffers;
    }

    pub fn deinit(pool: *Pool) void {
        pool.setResident(null);
        pool.deinitScratch();
        if (pool.chunk_nax) |*cn| cn.deinit();
        pool.kernels.deinit();
        for (pool.buffers) |buffer| buffer.deinit();
    }

    /// Called between completed rounds, with no pending keep, before the first encoder can use the bank.
    pub fn prepare(pool: *Pool, device: metal.Device, plan: Plan, accepted: bool) !void {
        try @import("gdn_pool.zig").validatePlan(pool.budget.shape, pool.budget.slots, pool.budget.rows, plan);
        if (!inPlace(plan)) return error.GdnSlotMoves;
        const slots = @import("gdn_pool.zig").beforeSlots(plan, !accepted and pool.advances(plan));
        if (slots == pool.before_slots) return;
        const bytes = try abi.countBytes(f32, pool.budget.shape.state, pool.budget.layers * slots);
        // The old bank has no readers now; drop it first so growth never holds two rollback banks.
        pool.releaseBefore();
        if (slots == 0) return;
        const lease = try pool.scratch.acquire(queue, bytes, pool.provider(device)); // cap 0: idle banks go first
        pool.scratch.markUsed(queue, lease) catch unreachable;
        pool.lease = lease;
        pool.before = pool.scratch.view(queue, lease) catch unreachable;
        pool.before_slots = slots;
    }

    /// The rollback bank's lease owner, empty: what a pool built field by field (tests) takes.
    pub fn emptyScratch(gpa: std.mem.Allocator) Scratch {
        return .init(gpa, queue);
    }

    /// The bank and the lease owner's own list go: the pool's last use of its scratch.
    pub fn deinitScratch(pool: *Pool) void {
        pool.releaseBefore();
        pool.scratch.deinit(queue, pool.provider(null)) catch unreachable; // released and completed just above
    }

    /// No submitted work or pending keep may reference the bank when its owner calls this.
    pub fn releaseBefore(pool: *Pool) void {
        pool.scratch.complete(queue) catch unreachable;
        if (pool.lease) |lease| pool.scratch.release(queue, lease) catch unreachable;
        pool.scratch.collect(queue, pool.provider(null)) catch unreachable;
        pool.lease = null;
        pool.before = null;
        pool.before_slots = 0;
    }

    /// Allocates a bank into the residency set the pool follows, and takes it out before freeing it.
    const Provider = struct {
        device: ?metal.Device, // null: a release or collect, which never allocates
        residency: ?metal.ResidencySet.Follow,
        pub fn allocate(p: Provider, bytes: usize) !metal.Buffer {
            const device = p.device orelse return error.NoGdnBeforeDevice;
            const buffer = try device.buffer(bytes, metal.ResourceOptions.shared | metal.ResourceOptions.untracked);
            if (p.residency) |f| f.join(f.ctx, buffer);
            return buffer;
        }
        pub fn dispose(p: Provider, buffer: *metal.Buffer) void {
            if (p.residency) |f| f.leave(f.ctx, buffer.*);
            buffer.deinit();
        }
    };

    fn provider(pool: *const Pool, device: ?metal.Device) Provider {
        return .{ .device = device, .residency = pool.residency };
    }

    /// Reserve the still-unallocated peak bank beside prompt caches and future stream buffers.
    pub fn missingBeforeBytes(pool: *const Pool) usize {
        if (pool.budget.slots < 2 or pool.budget.shape.c.dk != 128 or pool.tree_mode == .snapshot) return 0;
        return pool.budget.state -| (if (pool.before) |buffer| buffer.length() else 0);
    }

    /// Borrow committed bytes only after all encoded work has completed.
    pub fn committed(pool: *const Pool, layer: usize, slot: usize, recurrent: bool) ![]const u8 {
        const span = try pool.committedSpan(layer, slot, recurrent);
        return span.buffer.contents()[span.offset..][0..span.bytes];
    }

    /// Where a slot's committed state (recurrent) or conv history lives, for copies on the GPU.
    pub fn committedSpan(pool: *const Pool, layer: usize, slot: usize, recurrent: bool) !struct { buffer: metal.Buffer, offset: usize, bytes: usize } {
        const off = if (recurrent) try pool.budget.stateOffset(layer, slot) else try pool.budget.historyOffset(layer, slot);
        const bytes = if (recurrent) pool.budget.shape.state * 4 else pool.budget.shape.conv * 2;
        return .{ .buffer = pool.buffers[@backingInt(if (recurrent) Field.state else Field.history)], .offset = off, .bytes = bytes };
    }

    pub fn projected(pool: *const Pool, layer: usize) !Ref {
        const span = try pool.layerSpan(.qkv, layer);
        return .{ .buffer = span.buffer, .offset = span.offset };
    }

    pub fn forward(pool: *Pool, layer: usize, plan: DevicePlan, refs: Refs, e: metal.ComputeEncoder) !void {
        try @import("gdn_pool.zig").validatePlan(pool.budget.shape, pool.budget.slots, pool.budget.rows, plan.host);
        const prepared = try pool.round(layer, plan, refs, false);
        try plan.metadata.upload(plan.host);
        var pre = profile.begin(pool.profiler, e, .gdn_prepare);
        prepared.prepare(pre.encoder);
        try pre.end();
        var scan = profile.begin(pool.profiler, e, .gdn_scan);
        prepared.forward(scan.encoder);
        try scan.end();
    }

    /// Publish a fully kept chain after its per-position update; prompt chains take the wide scan.
    pub fn forwardChain(pool: *Pool, layer: usize, plan: DevicePlan, refs: Refs, input_encoder: metal.ComputeEncoder, prompt: bool) !void {
        try @import("gdn_pool.zig").validatePlan(pool.budget.shape, pool.budget.slots, pool.budget.rows, plan.host);
        for (plan.host.segments, plan.host.keeps) |segment, keep| {
            if (keep.rows != segment.rows) return error.NotAcceptedChain;
            for (0..segment.rows) |row| if (plan.host.parents[segment.first + row] != (if (row == 0) @as(i32, -1) else @as(i32, @intCast(row - 1)))) return error.NotAcceptedChain;
        }
        // Each scan thread reads and writes only its own state words, so a chain that keeps its slots scans in place.
        var prepared = try pool.round(layer, plan, refs, true);
        const in_place = inPlace(plan.host);
        if (in_place) prepared.b.next_state = prepared.b.state;
        // one row a slot kept in place: its prepare writes the next conv window, so no commit or publication follows
        const step = step_rounds and in_place and !prompt and oneRowSegments(plan.host);
        if (!plan.skip_upload) try plan.metadata.upload(plan.host);
        var pre = profile.begin(pool.profiler, input_encoder, .gdn_prepare);
        errdefer pre.cancel();
        if (step) prepared.prepareStep(pre.encoder, pool.kernels.pre_step) else prepared.prepare(pre.encoder);
        try pre.end();
        var scan = profile.begin(pool.profiler, input_encoder, .gdn_scan);
        errdefer scan.cancel();
        const wide = prompt and pool.budget.shape.c.dk == 128 and pool.budget.shape.c.dv % 4 == 0;
        const marks_aligned = if (pool.marks) |m| blk: {
            if (!wide) return error.BadPromptMarks;
            if (pool.chunk_nax == null or pool.chunk_nax.?.recur_marks == null or plan.host.segments.len != 1) break :blk false;
            const seg = plan.host.segments[0];
            if (seg.rows < 64 or seg.rows > pool.chunk_nax.?.max_r or layer != m.written or layer >= m.layers) break :blk false;
            for (m.position.rows) |mr| if (mr != 0 and (mr % 64 != 0 or mr > seg.rows)) break :blk false;
            break :blk true;
        } else false;
        if (pool.marks != null and !marks_aligned) {
            if (!wide) return error.BadPromptMarks;
            try pool.marks.?.scan(layer, prepared, scan.encoder, pool.kernels.chain_wide_marks);
        } else if (wide and plan.host.segments.len == 1 and pool.chunk_nax != null and plan.host.segments[0].rows >= 64 and plan.host.segments[0].rows <= pool.chunk_nax.?.max_r) {
            const cn = pool.chunk_nax.?;
            const seg = plan.host.segments[0];
            const c = pool.budget.shape.c;
            const rows: usize = seg.rows;
            const nc: usize = (rows + 63) / 64;
            const r_pad: usize = nc * 64;
            const mat_b: u64 = @intCast(c.v_heads * r_pad * 128 * 2);
            const m_b: u64 = @intCast(c.v_heads * nc * 64 * 64 * 2);
            const vec_b: u64 = @intCast(c.v_heads * r_pad * 4);
            const cargs: ChunkNaxArgs = .{
                .nk = @intCast(c.k_heads),
                .nv = @intCast(c.v_heads),
                .rows = @intCast(rows),
                .nc = @intCast(nc),
                .is_sigmoid = 1,
                .norm_round = 1,
                .conv_round = 0,
                .eps = prepared.p.eps,
                .off_q = 0,
                .off_k = mat_b,
                .off_v = mat_b * 2,
                .off_w = mat_b * 3,
                .off_u = mat_b * 4,
                .off_kdt = mat_b * 5,
                .off_m = mat_b * 6,
                .off_lg = mat_b * 6 + m_b,
                .off_beta = mat_b * 6 + m_b + vec_b,
                .off_gend = mat_b * 6 + m_b + vec_b * 2,
            };
            const se = scan.encoder;
            const first: usize = seg.first;
            const state_bytes: usize = pool.budget.shape.state * 4;
            se.setPipeline(cn.pack);
            se.setBuffer(prepared.b.query.buffer, prepared.b.query.offset + first * c.k_heads * 128 * 2, 0);
            se.setBuffer(prepared.b.key.buffer, prepared.b.key.offset + first * c.k_heads * 128 * 2, 1);
            se.setBuffer(prepared.b.value.buffer, prepared.b.value.offset + first * c.v_heads * 128 * 2, 2);
            se.setBuffer(prepared.b.decay.buffer, prepared.b.decay.offset + first * c.v_heads * 4, 3);
            se.setBuffer(prepared.b.mixing.buffer, prepared.b.mixing.offset + first * c.v_heads * 2, 4);
            se.setBuffer(cn.scratch, 0, 5);
            se.setValue(cargs, 6);
            se.dispatchGroups(.{ .width = c.v_heads, .height = r_pad / 8, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            se.barrier();

            se.setPipeline(cn.wy);
            se.setBuffer(cn.scratch, 0, 0);
            se.setValue(cargs, 1);
            se.dispatchGroups(.{ .width = c.v_heads, .height = nc, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            se.barrier();

            if (marks_aligned) {
                const m = pool.marks.?;
                se.setPipeline(cn.recur_marks.?);
                se.setBuffer(prepared.b.state.buffer, prepared.b.state.offset + @as(usize, seg.state_slot) * state_bytes, 0);
                se.setBuffer(cn.scratch, 0, 1);
                se.setBuffer(prepared.b.recurrent.buffer, prepared.b.recurrent.offset + first * c.v_heads * 128 * 2, 2);
                se.setBuffer(prepared.b.next_state.buffer, prepared.b.next_state.offset + @as(usize, seg.next_slot) * state_bytes, 3);
                se.setValue(cargs, 4);
                se.setBuffer(m.list, 0, 5);
                se.setBuffer(m.state, layer * @import("prompt_marks.zig").limit * m.state_bytes, 6);
                se.dispatchGroups(.{ .width = 4, .height = c.v_heads, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                se.barrier();
            } else {
                se.setPipeline(cn.recur);
                se.setBuffer(prepared.b.state.buffer, prepared.b.state.offset + @as(usize, seg.state_slot) * state_bytes, 0);
                se.setBuffer(cn.scratch, 0, 1);
                se.setBuffer(prepared.b.recurrent.buffer, prepared.b.recurrent.offset + first * c.v_heads * 128 * 2, 2);
                se.setBuffer(prepared.b.next_state.buffer, prepared.b.next_state.offset + @as(usize, seg.next_slot) * state_bytes, 3);
                se.setValue(cargs, 4);
                se.dispatchGroups(.{ .width = 4, .height = c.v_heads, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                se.barrier();
            }
        } else prepared.scanChain(scan.encoder, if (wide) pool.kernels.chain_wide else pool.kernels.chain, wide);
        try scan.end();
        var gate = profile.begin(pool.profiler, input_encoder, .gdn_gate);
        errdefer gate.cancel();
        prepared.gate(gate.encoder);
        try gate.end();
        if (step) return;
        var publication = profile.begin(pool.profiler, input_encoder, .state_publish);
        errdefer publication.cancel();
        const e = publication.encoder;
        if (pool.marks) |m| try m.convolution(layer, prepared, e, pool.kernels.mark_conv);
        prepared.commitConv(e);
        e.setPipeline(pool.kernels.publish_conv);
        gdn.bind(e, .{prepared.b.next_history}, 0);
        e.setBuffer(plan.metadata.keeps.buffer, plan.metadata.keeps.offset, 1);
        e.setValue(prepared.p, 2);
        gdn.bind(e, .{prepared.b.history}, 3);
        e.dispatchThreads(.{ .width = pool.budget.shape.conv, .height = plan.host.keeps.len }, .{ .width = 32 });
        e.barrier();
        try publication.end();
    }

    pub fn commit(pool: *Pool, layer: usize, plan: DevicePlan, e: metal.ComputeEncoder) !void {
        try @import("gdn_pool.zig").validatePlan(pool.budget.shape, pool.budget.slots, pool.budget.rows, plan.host);
        try plan.metadata.upload(plan.host);
        return pool.commitDevice(layer, plan, e);
    }

    /// Caller-generated keep descriptors remain on the GPU while the admitted host plan fixes dispatch bounds.
    pub fn commitDevice(pool: *Pool, layer: usize, plan: DevicePlan, e: metal.ComputeEncoder) !void {
        try pool.commitScan(layer, plan, e);
        e.barrier();
        try pool.commitPublish(layer, plan, e);
        e.barrier();
    }

    /// A commit's replay, in place, and its conv window, unfenced.
    pub fn commitScan(pool: *Pool, layer: usize, plan: DevicePlan, e: metal.ComputeEncoder) !void {
        try @import("gdn_pool.zig").validatePlan(pool.budget.shape, pool.budget.slots, pool.budget.rows, plan.host);
        if (!inPlace(plan.host)) return error.GdnSlotMoves;
        const kinds = abi.WeightKinds{ .conv = .bf16, .a_log = .bf16, .dt = .bf16, .norm = .bf16 };
        var p = try pool.budget.shape.params(plan.host.parents.len, pool.budget.slots, kinds);
        p.advance = @intFromBool(pool.advances(plan.host));
        const state = try pool.layerSpan(.state, layer);
        const history = try pool.layerSpan(.history, layer);
        const next_history = try pool.layerSpan(.next_history, layer);
        const m = plan.metadata;
        // windows the verify stepped in place replay nothing: skip the launch when that is all of them
        const replays = p.advance == 0 or for (plan.host.segments, plan.host.keeps) |segment, keep| {
            if (segment.rows > 1 or keep.rows == 0) break true;
        } else false;
        if (replays) {
            e.setPipeline(pool.kernels.pipelines.replay);
            e.setBuffer(m.segments.buffer, m.segments.offset, 9);
            ((try pool.beforeSpan(layer, plan.host, pool.advances(plan.host))) orelse state).bind(e, 10);
            gdn.bind(e, .{ try pool.layerSpan(.key, layer), try pool.layerSpan(.value, layer), try pool.layerSpan(.decay, layer), try pool.layerSpan(.mixing, layer), state }, 0);
            e.setBuffer(m.kept_rows.buffer, m.kept_rows.offset, 5);
            e.setBuffer(m.keeps.buffer, m.keeps.offset, 6);
            e.setValue(p, 7);
            e.setBuffer(state.buffer, state.offset, 8);
            e.dispatchThreads(.{ .width = 32, .height = p.dv, .depth = p.nv * plan.host.keeps.len }, .{ .width = 32, .height = 4 });
        }
        e.setPipeline(pool.kernels.pipelines.conv_commit);
        gdn.bind(e, .{ history, try pool.layerSpan(.qkv, layer) }, 0);
        e.setBuffer(m.kept_rows.buffer, m.kept_rows.offset, 2);
        e.setBuffer(m.keeps.buffer, m.keeps.offset, 3);
        e.setBuffer(m.windows.buffer, m.windows.offset, 4);
        e.setValue(p, 5);
        e.setBuffer(next_history.buffer, next_history.offset, 6);
        e.dispatchThreads(.{ .width = pool.budget.shape.conv, .height = plan.host.keeps.len }, .{ .width = 32 });
    }

    /// After commitScan's fence: the new conv window into place, unfenced.
    pub fn commitPublish(pool: *Pool, layer: usize, plan: DevicePlan, e: metal.ComputeEncoder) !void {
        if (!inPlace(plan.host)) return error.GdnSlotMoves;
        const kinds = abi.WeightKinds{ .conv = .bf16, .a_log = .bf16, .dt = .bf16, .norm = .bf16 };
        const p = try pool.budget.shape.params(plan.host.parents.len, pool.budget.slots, kinds);
        const history = try pool.layerSpan(.history, layer);
        e.setPipeline(pool.kernels.publish_conv);
        gdn.bind(e, .{try pool.layerSpan(.next_history, layer)}, 0);
        e.setBuffer(plan.metadata.keeps.buffer, plan.metadata.keeps.offset, 1);
        e.setValue(p, 2);
        e.setBuffer(history.buffer, history.offset, 3);
        e.dispatchThreads(.{ .width = pool.budget.shape.conv, .height = plan.host.keeps.len }, .{ .width = 32 });
    }

    pub fn clearSlot(pool: *Pool, slot: u32, e: metal.ComputeEncoder) !void {
        if (slot >= pool.budget.slots) return error.BadGdnPoolIndex;
        const k = abi.WeightKinds{ .conv = .bf16, .a_log = .bf16, .dt = .bf16, .norm = .bf16 };
        const p = try pool.budget.shape.params(1, pool.budget.slots, k);
        e.setPipeline(pool.kernels.clear);
        e.setBuffer(pool.get(.state), 0, 0);
        e.setBuffer(pool.get(.history), 0, 1);
        e.setValue(p, 2);
        e.setValue(slot, 3);
        e.dispatchThreads(.{ .width = pool.budget.shape.state, .height = pool.budget.layers }, .{ .width = 32 });
        e.barrier();
    }

    fn round(pool: *Pool, layer: usize, device_plan: DevicePlan, refs: Refs, accepted: bool) !gdn.Round {
        const plan = device_plan.host;
        if (plan.parents.len > pool.budget.rows) return error.BadGdnPoolIndex;
        var p = try pool.budget.shape.params(plan.parents.len, pool.budget.slots, refs.scalars.kinds);
        p.zba_stride = refs.zba_stride;
        const bytes = try abi.Bytes.init(pool.budget.shape, p, refs.scalars.kinds);
        const m = device_plan.metadata;
        const zs: usize = refs.zba_stride;
        const heads = pool.budget.shape.c.v_heads;
        const b = gdn.Buffers{
            .qkv = try pool.layerSpan(.qkv, layer),
            .a = try refSpan(refs.a, if (zs == 0) bytes.heads else ((p.rows - 1) * zs + heads) * 2),
            .b = try refSpan(refs.b, if (zs == 0) bytes.heads else ((p.rows - 1) * zs + heads) * 2),
            .z = try refSpan(refs.z, if (zs == 0) bytes.value else ((p.rows - 1) * zs + pool.budget.shape.value) * 2),
            .conv_weight = refs.scalars.conv,
            .a_log = refs.scalars.a_log,
            .dt = refs.scalars.dt,
            .norm = refs.scalars.norm,
            .history = try pool.layerSpan(.history, layer),
            .state = try pool.layerSpan(.state, layer),
            .before = try pool.beforeSpan(layer, plan, !accepted and pool.advances(plan)),
            .query = try pool.layerSpan(.query, layer),
            .key = try pool.layerSpan(.key, layer),
            .value = try pool.layerSpan(.value, layer),
            .decay = try pool.layerSpan(.decay, layer),
            .mixing = try pool.layerSpan(.mixing, layer),
            .snapshots = try refSpan(.{ .buffer = pool.get(.snapshots) }, bytes.snapshots),
            .recurrent = try refSpan(.{ .buffer = pool.get(.recurrent) }, bytes.value),
            .output = try refSpan(refs.output, bytes.value),
            .next_state = if (inPlace(plan)) try pool.layerSpan(.state, layer) else return error.GdnSlotMoves,
            .next_history = try pool.layerSpan(.next_history, layer),
            .parents = try refSpan(m.parents, plan.parents.len * 4),
            .windows = try refSpan(m.windows, plan.windows.len * 4),
            .row_slots = try refSpan(m.row_slots, plan.row_slots.len * 4),
            .segments = try refSpan(m.segments, plan.segments.len * @sizeOf(abi.Segment)),
            .keeps = try refSpan(m.keeps, plan.keeps.len * @sizeOf(abi.Keep)),
            .kept_rows = try refSpan(m.kept_rows, plan.kept_rows.len * 4),
            .slot_steps = try refSpan(m.slot_steps, plan.slot_steps.len * @sizeOf(@import("core").tree_slots.Step)),
            .flows = if (m.flows) |r| try refSpan(r, plan.flows.len * 4) else null,
        };
        var result = try gdn.Round.init(pool.budget.shape, refs.scalars.kinds, p, plan, b, pool.kernels.pipelines);
        if (refs.out_sums) |x| {
            if (p.dv != 128 or pool.kernels.pipelines.post_sums == null or x.stride < p.rows or x.ref.offset % 4 != 0) return error.BadGdnSums;
            const out = try refSpan(x.ref, ((@as(usize, p.nv) * 2 - 1) * x.stride + p.rows) * 4);
            inline for (@typeInfo(gdn.Buffers).@"struct".field_names) |name| {
                const operand = if (comptime std.mem.eql(u8, name, "before") or std.mem.eql(u8, name, "flows")) @field(b, name) else @as(?gdn.Span, @field(b, name));
                if (operand) |span| if (out.overlaps(span)) return error.AliasedGdnState;
            }
        }
        result.out_sums = refs.out_sums;
        result.tree_mode = pool.tree_mode;
        result.myelin_open = pool.myelin_open;
        result.p.advance = @intFromBool(pool.advances(plan));
        return result;
    }

    /// Whether a round's one-row windows step their state in its slot scan (shared rounds), so the replay skips them.
    fn advances(pool: *const Pool, plan: Plan) bool {
        return plan.segments.len > 1 and plan.compact and pool.budget.shape.c.dk == 128 and pool.tree_mode != .snapshot;
    }

    fn beforeSpan(pool: *const Pool, layer: usize, plan: Plan, advance: bool) !?gdn.Span {
        const slots = @import("gdn_pool.zig").beforeSlots(plan, advance);
        if (slots == 0) return null;
        if (layer >= pool.budget.layers or slots > pool.before_slots) return error.MissingGdnBefore;
        const buffer = pool.before orelse return error.MissingGdnBefore;
        const bytes = try abi.countBytes(f32, pool.budget.shape.state, pool.before_slots);
        return .{ .buffer = buffer, .offset = layer * bytes, .bytes = bytes };
    }

    fn get(pool: *const Pool, field: Field) metal.Buffer {
        return pool.buffers[@backingInt(field)];
    }

    fn layerSpan(pool: *const Pool, field: Field, layer: usize) !gdn.Span {
        if (layer >= pool.budget.layers) return error.BadGdnPoolIndex;
        const buffer = pool.get(field);
        const bytes = buffer.length() / pool.budget.layers;
        return .{ .buffer = buffer, .offset = layer * bytes, .bytes = bytes };
    }
};

fn tensorSpan(t: Tensor) gdn.Span {
    return .{ .buffer = t.buffer, .offset = t.offset, .bytes = t.bytes };
}

/// One-row rounds take tf_delta_gdn_pre_step; off, they run the general prepare, commit and publication (checks).
pub var step_rounds = true;

fn oneRowSegments(plan: Plan) bool {
    for (plan.segments) |segment| if (segment.rows != 1) return false;
    return true;
}

fn inPlace(plan: Plan) bool {
    for (plan.keeps) |keep| if (keep.state_slot != keep.next_slot) return false;
    return true;
}

fn refSpan(r: Ref, bytes: usize) !gdn.Span {
    if (r.offset > r.buffer.length() or bytes > r.buffer.length() - r.offset) return error.BadGdnBuffer;
    return .{ .buffer = r.buffer, .offset = r.offset, .bytes = bytes };
}
