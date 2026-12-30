//! External lossless BF16 DSpark drafter (LingV3ForCausalLMDSparkMLA) for Ling-3.3-flash on Metal.
const std = @import("std");
const mtl = @import("metal");
const lanes = @import("lanes");
const sources = @import("ling_sources");
const dc = @import("native_dspark_config.zig");
const io_mod = @import("native_dspark_io.zig");
const exec = @import("native_dspark_exec.zig");
const kernels = @import("native_kernels.zig");
const backend = @import("native_backend.zig");
const snapshot = @import("native_snapshot.zig");
const draw = @import("native_dspark_draw.zig");

const Metal = backend.Metal;
const Ref = kernels.Ref;
const dr = lanes.drafter;
const A = std.mem.Allocator;

pub const Drafter = struct {
    a: A,
    m: *Metal,
    c: dc.Config,
    pipes: [io_mod.ds_names.len]mtl.Pipeline = undefined,
    pipes_made: usize = 0,
    sampler: ?draw.Sampler = null,
    allocs: std.ArrayList(mtl.Buffer) = .empty,
    target_proj: mtl.Buffer = undefined,
    target_norm: mtl.Buffer = undefined,
    final_norm: mtl.Buffer = undefined,
    markov_w1: mtl.Buffer = undefined,
    markov_w2: mtl.Buffer = undefined,
    layers: [dc.max_layers]io_mod.LayerW = undefined,
    conf_w: []f32 = &.{},
    conf_b: f32 = 0.0,
    has_conf: bool = false,
    s: [io_mod.scratch_fields.len]mtl.Buffer = undefined,
    s_made: usize = 0,
    lanes: []io_mod.Lane = &.{},
    lanes_made: usize = 0,
    resident: ?mtl.ResidencySet = null,
    inv_freqs: [64]f64 = @splat(0.0),
    absorb_chunk: u32 = 16,
    snap_rows: u32 = 0,
    confidence_floor: ?f64 = null,
    step_ms: f64 = 1.0,
    window_costs: [dc.max_block + 1]lanes.config.Cost = undefined,
    window_costs_len: usize = 0,

    pub fn load(gpa: A, io: std.Io, m: *Metal, dir: []const u8, confidence_floor: ?f64, problem: *[]const u8) !*Drafter {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();

        const cfg_path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
        defer gpa.free(cfg_path);
        const cfg_bytes = std.Io.Dir.cwd().readFileAlloc(io, cfg_path, gpa, .limited(8 << 20)) catch |err| {
            problem.* = "Ling DSpark: could not read drafter config.json";
            return err;
        };
        defer gpa.free(cfg_bytes);

        const c = dc.parse(gpa, cfg_bytes, &m.graph.c) catch |err| {
            problem.* = switch (err) {
                error.DraftForAnotherTarget => "Ling DSpark: drafter targets a different model geometry",
                else => "Ling DSpark: unsupported drafter config.json",
            };
            return err;
        };

        var reader = io_mod.ShardReader.open(gpa, dir) catch |err| {
            problem.* = "Ling DSpark: failed to open drafter draft_model.safetensors";
            return err;
        };
        defer reader.deinit();

        const d = try gpa.create(Drafter);
        d.* = .{
            .a = gpa,
            .m = m,
            .c = c,
            .absorb_chunk = if (m.k.bf16_nax != null) 256 else 16,
            .snap_rows = @min(io_mod.default_snap_rows, c.window),
            .confidence_floor = confidence_floor,
        };
        errdefer d.deinit();

        // Precompute Ling RoPE inverse frequencies (f64).
        const half_rope: usize = c.qk_rope / 2;
        for (0..half_rope) |i| {
            d.inv_freqs[i] = 1.0 / std.math.pow(f64, c.theta, @as(f64, @floatFromInt(2 * i)) / @as(f64, @floatFromInt(c.qk_rope)));
        }

        // Compile Metal kernels.
        {
            const opts = mtl.CompileOptions{ .math_functions = .precise };
            const lib = try mtl.Library.fromSource(m.device, sources.dspark, opts);
            defer lib.deinit();
            for (io_mod.ds_names, 0..) |name, i| {
                d.pipes[i] = try mtl.Pipeline.init(m.device, lib, name, false);
                d.pipes_made += 1;
            }
            d.sampler = try draw.Sampler.load(m.device);
        }

        // Upload all BF16 / F32 drafter weights.
        const pfx: []const u8 = if (c.namespaced) "dspark." else "";
        var nb: [256]u8 = undefined;
        d.target_proj = try io_mod.uploadBf16(gpa, m.device, &d.allocs, &reader, try std.fmt.bufPrint(&nb, "{s}target_proj.weight", .{pfx}), &.{ c.hidden, c.tapWidth() });
        d.target_norm = try io_mod.uploadBf16(gpa, m.device, &d.allocs, &reader, try std.fmt.bufPrint(&nb, "{s}target_norm.weight", .{pfx}), &.{c.hidden});
        d.final_norm = try io_mod.uploadBf16(gpa, m.device, &d.allocs, &reader, try std.fmt.bufPrint(&nb, "{s}final_layernorm.weight", .{pfx}), &.{c.hidden});
        d.markov_w1 = try io_mod.uploadBf16(gpa, m.device, &d.allocs, &reader, try std.fmt.bufPrint(&nb, "{s}markov_head.markov_w1.weight", .{pfx}), &.{ c.vocab, c.markov_rank });
        d.markov_w2 = try io_mod.uploadBf16(gpa, m.device, &d.allocs, &reader, try std.fmt.bufPrint(&nb, "{s}markov_head.markov_w2.weight", .{pfx}), &.{ c.vocab, c.markov_rank });

        const conf_dim: usize = @as(usize, c.hidden) + (if (c.conf_with_markov) @as(usize, c.markov_rank) else 0);
        if (try reader.getOptRaw(try std.fmt.bufPrint(&nb, "{s}confidence_head.proj.weight", .{pfx}), .bf16, &.{ 1, conf_dim })) |cw_bytes| {
            const cw_u16 = std.mem.bytesAsSlice(u16, cw_bytes);
            d.conf_w = try gpa.alloc(f32, conf_dim);
            for (cw_u16, d.conf_w) |b, *dst| dst.* = io_mod.bf16ToF32(b);
            if (try reader.getOptRaw(try std.fmt.bufPrint(&nb, "{s}confidence_head.proj.bias", .{pfx}), .bf16, &.{1})) |cb_bytes| {
                const cb_u16 = std.mem.bytesAsSlice(u16, cb_bytes);
                d.conf_b = io_mod.bf16ToF32(cb_u16[0]);
            }
            d.has_conf = true;
        }

        for (0..c.layers) |li| {
            d.layers[li] = try io_mod.loadLayerWeights(gpa, m.device, &d.allocs, &reader, &c, pfx, li);
        }

        // Allocate scratch buffers.
        const buf_opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
        const sizes = io_mod.scratchSizes(&c, d.absorb_chunk);
        for (sizes, 0..) |sz, i| {
            d.s[i] = try m.device.buffer(@max(sz, 256), buf_opts);
            d.s_made += 1;
        }

        // Allocate per-stream MLA KV rings.
        const n_lanes = m.slots.len;
        d.lanes = try gpa.alloc(io_mod.Lane, n_lanes);
        @memset(d.lanes, .{});
        const ring_bytes: usize = @as(usize, c.ring()) * c.kvWidth() * 2;
        for (d.lanes) |*l| {
            var made_l: usize = 0;
            errdefer for (0..made_l) |i| l.ring[i].deinit();
            for (0..c.layers) |i| {
                l.ring[i] = try m.device.buffer(ring_bytes, mtl.ResourceOptions.private);
                made_l += 1;
            }
            d.lanes_made += 1;
        }

        // Pin all drafter weights, scratch, and rings in one dedicated residency set.
        const total_bufs = d.allocs.items.len + d.s_made + d.lanes_made * c.layers;
        const res = try m.device.residencySet(total_bufs);
        for (d.allocs.items) |b| res.add(b);
        for (d.s[0..d.s_made]) |b| res.add(b);
        for (d.lanes[0..d.lanes_made]) |*l| {
            for (0..c.layers) |i| res.add(l.ring[i]);
        }
        res.commit();
        res.requestResidency();
        m.queue.addResidencySet(res);
        d.resident = res;

        // Enable target hidden-state tap capture for target_layer_ids (e.g. [55, 63, 71]).
        try m.enableTapsWithReach(c.tapIds(), d.pipe(.tap), c.window + c.block, d.snap_rows);
        if (d.snap_rows > 0) {
            m.draft_snap = .{
                .ptr = d,
                .bound = snapBoundFn,
                .save = snapSaveFn,
                .restore = snapRestoreFn,
            };
        }

        try exec.warm(d);
        m.addKeepaliveSet(res);
        std.log.info("ling-dspark: loaded {d}L MLA+MoE({d}E top-{d}) block={d} window={d} snap_rows={d} taps={any} conf={} block_ms={d:.2} step_ms={d:.3}", .{
            d.c.layers, d.c.experts, d.c.topk, d.c.block, d.c.window, d.snap_rows, d.c.tapIds(), d.has_conf, d.step_ms * @as(f64, @floatFromInt(d.c.depth())), d.step_ms,
        });
        return d;
    }

    pub fn deinit(d: *Drafter) void {
        if (d.m.draft_snap) |ds| if (ds.ptr == @as(*anyopaque, d)) {
            d.m.draft_snap = null;
        };
        if (d.resident) |res| {
            d.m.queue.removeResidencySet(res);
            res.deinit();
            d.resident = null;
        }
        for (d.lanes[0..d.lanes_made]) |*l| {
            for (0..d.c.layers) |i| l.ring[i].deinit();
        }
        if (d.lanes.len > 0) d.a.free(d.lanes);
        for (d.s[0..d.s_made]) |b| b.deinit();
        for (d.allocs.items) |b| b.deinit();
        d.allocs.deinit(d.a);
        for (d.pipes[0..d.pipes_made]) |p| p.deinit();
        if (d.sampler) |x| x.deinit();
        if (d.conf_w.len > 0) d.a.free(d.conf_w);
        d.a.destroy(d);
    }

    pub fn buf(d: *const Drafter, comptime name: []const u8) mtl.Buffer {
        inline for (io_mod.scratch_fields, 0..) |f, i| if (comptime std.mem.eql(u8, f, name)) return d.s[i];
        @compileError("no ling dspark scratch buffer " ++ name);
    }

    pub fn ref(d: *const Drafter, comptime name: []const u8) Ref {
        return .{ .buf = d.buf(name) };
    }

    pub fn pipe(d: *const Drafter, k: io_mod.DsKernel) mtl.Pipeline {
        return d.pipes[@backingInt(k)];
    }

    pub fn drafter(d: *Drafter) dr.Drafter {
        return .{ .kind = "DSpark", .ptr = d, .vtable = &vtable };
    }

    const vtable: dr.Drafter.VTable = .{
        .taps = tapsFn,
        .facts = factsFn,
        .open = openFn,
        .absorb = absorbFn,
        .hold = holdFn,
        .draft_round = draftRoundFn,
        .held = heldFn,
        .chances = chancesFn,
        .release = releaseFn,
    };

    fn cast(ptr: *anyopaque) *Drafter {
        return @ptrCast(@alignCast(ptr));
    }

    fn tapsFn(ptr: *anyopaque) []const u32 {
        return cast(ptr).c.tapIds();
    }

    fn factsFn(ptr: *anyopaque) dr.Facts {
        const d = cast(ptr);
        return .{
            .depth = d.c.depth(),
            .step_ms = d.step_ms,
            .prior = io_mod.default_prior[0..d.c.depth()],
            .fixed_block = true,
            .batched = false,
            .plain_guard = false,
            .chances = d.has_conf,
            .confidence_floor = d.confidence_floor,
            .slack = d.c.depth(),
            .copy_first = true,
            .prompt_reach = d.c.window + d.c.block,
            .prefill_warm_last_row = true,
            .window_costs = d.window_costs[0..d.window_costs_len],
            .stream_bytes = io_mod.laneBytes(&d.c),
        };
    }

    pub fn laneOf(d: *Drafter, s: *lanes.Stream) !struct { lane: *io_mod.Lane, slot: u32 } {
        const slot = try d.m.find(s);
        return .{ .lane = &d.lanes[slot], .slot = slot };
    }

    fn openFn(ptr: *anyopaque, s: *lanes.Stream) !void {
        const x = try cast(ptr).laneOf(s);
        if (x.lane.restored_for == s and x.lane.owner == s) {
            x.lane.restored_for = null;
            x.lane.held_len = 0;
            return;
        }
        x.lane.from = 0;
        x.lane.end = 0;
        x.lane.held_len = 0;
        x.lane.owner = s;
        x.lane.restored_for = null;
    }

    fn releaseFn(ptr: *anyopaque, s: *lanes.Stream) void {
        const d = cast(ptr);
        for (d.lanes[0..d.lanes_made]) |*l| {
            if (l.owner == s) l.owner = null;
            if (l.restored_for == s) l.restored_for = null;
        }
    }

    fn heldFn(ptr: *anyopaque, streams: []const *lanes.Stream, out: []const []u32) !void {
        const d = cast(ptr);
        for (streams, out) |s, o| {
            const x = try d.laneOf(s);
            if (o.len > x.lane.held_len) return error.LingFewerDrafts;
            @memcpy(o, x.lane.held[0..o.len]);
        }
    }

    fn chancesFn(ptr: *anyopaque, s: *lanes.Stream, out: []f64) !bool {
        const d = cast(ptr);
        if (!d.has_conf) return false;
        const x = try d.laneOf(s);
        if (x.lane.held_len == 0 or out.len > x.lane.held_len) return false;
        var reach: f64 = 1.0;
        for (out, x.lane.probs[0..out.len]) |*o, p| {
            reach *= @as(f64, p);
            o.* = reach;
        }
        return true;
    }

    fn absorbOne(d: *Drafter, it: dr.Absorb) !void {
        const c = &d.c;
        const x = try d.laneOf(it.stream);
        const f = it.features;
        if (f.space != .device or f.dtype != .bf16 or f.row_bytes != c.tapWidth() * 2) return error.DraftFeaturesUnsupported;
        const end: u64 = it.start + f.rows;
        if (it.start > x.lane.end or x.lane.end == 0) x.lane.from = it.start;
        const keep_from: u64 = if (it.prompt)
            @max(it.start, @as(u64, it.stream.prompt_len) -| (c.window + c.block))
        else
            it.start;
        if (keep_from > it.start) x.lane.from = @max(x.lane.from, keep_from);
        if (keep_from < end) try exec.runAbsorbRange(d, x.slot, x.lane, keep_from, end);
        x.lane.end = end;
        x.lane.held_len = 0;
    }

    fn absorbFn(ptr: *anyopaque, items: []const dr.Absorb) !void {
        const d = cast(ptr);
        if (items.len == 0) return;
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        for (items) |it| try d.absorbOne(it);
    }

    fn holdFn(ptr: *anyopaque, items: []const dr.Hold) !void {
        const d = cast(ptr);
        if (items.len == 0) return;
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        try exec.runHoldBatch(d, items);
    }

    fn draftRoundFn(ptr: *anyopaque, absorbs: []const dr.Absorb, holds: []const dr.Hold) !void {
        const d = cast(ptr);
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        for (absorbs) |ab| try d.absorbOne(ab);
        if (holds.len > 0) try exec.runHoldBatch(d, holds);
    }

    pub const RingPlan = struct {
        keep: usize,
        row_bytes: usize,
        r0: usize,
        first: usize,
        data_len: usize,
    };

    pub fn ringPlan(c: *const dc.Config, from: u64, end: u64, layers: u32, kvw: u32, expected_len: ?usize) !RingPlan {
        if (layers != c.layers or kvw != c.kvWidth() or end <= from) return error.LingSnapshotShape;
        const keep: usize = @intCast(end - from);
        const ring: usize = c.ring();
        if (keep > ring) return error.LingSnapshotShape;
        const row_bytes: usize = @as(usize, kvw) * 2;
        const data_len: usize = @as(usize, layers) * keep * row_bytes;
        if (expected_len) |want| if (want != data_len) return error.LingSnapshotShape;
        const r0: usize = @intCast(from % ring);
        return .{ .keep = keep, .row_bytes = row_bytes, .r0 = r0, .first = @min(keep, ring - r0), .data_len = data_len };
    }

    pub fn encodeRingCopy(plan: RingPlan, layers: u32, rings: anytype, snap_buf: anytype, bl: anytype, comptime to_snap: bool) void {
        var snap_off: usize = 0;
        const first_bytes = plan.first * plan.row_bytes;
        const tail_bytes = (plan.keep - plan.first) * plan.row_bytes;
        const ring_off = plan.r0 * plan.row_bytes;
        for (0..layers) |li| {
            if (to_snap) {
                bl.copy(rings[li], ring_off, snap_buf, snap_off, first_bytes);
                if (tail_bytes > 0) bl.copy(rings[li], 0, snap_buf, snap_off + first_bytes, tail_bytes);
            } else {
                bl.copy(snap_buf, snap_off, rings[li], ring_off, first_bytes);
                if (tail_bytes > 0) bl.copy(snap_buf, snap_off + first_bytes, rings[li], 0, tail_bytes);
            }
            snap_off += plan.keep * plan.row_bytes;
        }
    }

    fn snapBoundFn(ptr: *anyopaque, at: u32) u64 {
        const d = cast(ptr);
        const keep: u64 = @min(at, d.snap_rows);
        return @as(u64, d.c.layers) * keep * d.c.kvWidth() * 2;
    }

    fn snapSaveFn(ptr: *anyopaque, slot: u32, at: u32) !?snapshot.DraftKvSnap {
        const d = cast(ptr);
        if (at == 0 or d.snap_rows == 0 or slot >= d.lanes_made) return null;
        const c = &d.c;
        const lane = &d.lanes[slot];
        const cur_stream = d.m.slots[slot].stream orelse return null;
        if (lane.owner != cur_stream) {
            lane.from = 0;
            lane.end = 0;
            lane.held_len = 0;
            lane.owner = cur_stream;
            lane.restored_for = cur_stream;
        }
        const at_u64: u64 = at;
        const want_from: u64 = at_u64 -| d.snap_rows;
        var abs_from: u64 = want_from;
        if (lane.end > lane.from and lane.end <= at_u64 and lane.end > want_from) abs_from = lane.end;
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        if (abs_from < at_u64) {
            const sl = &d.m.slots[slot];
            if (sl.taps_end < at_u64 or sl.taps_start >= at_u64) return null;
            const avail_from = @max(abs_from, sl.taps_start);
            if (avail_from > lane.end or lane.end == lane.from) lane.from = avail_from;
            try exec.runAbsorbRange(d, slot, lane, avail_from, at_u64);
            lane.end = at_u64;
        }
        const save_from = @max(want_from, lane.from);
        if (lane.end != at_u64 or lane.end <= save_from) return null;
        const plan = try ringPlan(c, save_from, at_u64, c.layers, c.kvWidth(), null);
        const out_buf = try d.m.device.buffer(@max(plan.data_len, 16), mtl.ResourceOptions.private);
        errdefer out_buf.deinit();
        const cb = d.m.queue.commandBuffer();
        const bl = cb.blit();
        encodeRingCopy(plan, c.layers, &lane.ring, out_buf, bl, true);
        bl.end();
        try exec.commitAndWait(d, cb);
        return .{ .buf = out_buf, .data_len = plan.data_len, .from = save_from, .end = at_u64, .layers = c.layers, .kvw = c.kvWidth() };
    }

    fn snapRestoreFn(ptr: *anyopaque, slot: u32, stream: *lanes.Stream, dk: snapshot.DraftKvSnap) !void {
        const d = cast(ptr);
        const c = &d.c;
        if (slot >= d.lanes_made) return error.LingSnapshotShape;
        const plan = try ringPlan(c, dk.from, dk.end, dk.layers, dk.kvw, dk.data_len);
        const lane = &d.lanes[slot];
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = d.m.queue.commandBuffer();
        const bl = cb.blit();
        encodeRingCopy(plan, c.layers, &lane.ring, dk.buf, bl, false);
        bl.end();
        try exec.commitAndWait(d, cb);
        lane.from = dk.from;
        lane.end = dk.end;
        lane.held_len = 0;
        lane.owner = stream;
        lane.restored_for = stream;
    }

    /// Absorb [from_pos, end_pos) taps on slot 0 and propose a draft block with confidences and logits.
    pub fn debugPropose(d: *Drafter, from_pos: u64, end_pos: u64, pending: u32) !struct {
        tokens: []const u32,
        probs: []const f32,
        base_logits_bf16: []const u16,
    } {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const lane = &d.lanes[0];
        if (from_pos == 0) {
            lane.from = 0;
            lane.end = 0;
        }
        try exec.runAbsorbRange(d, 0, lane, from_pos, end_pos);
        lane.end = end_pos;
        const job: io_mod.Job = .{
            .lane = lane,
            .slot = 0,
            .pending = pending,
            .anchor = end_pos,
            .depth = d.c.depth(),
        };
        try exec.prepareJob(d, 0, job);
        const cb = d.m.queue.commandBuffer();
        const enc = cb.compute(.concurrent);
        exec.encodeBlock(d, enc, 0, job);
        enc.end();
        try exec.commitAndWait(d, cb);
        try exec.finishJob(d, 0, job);
        return .{
            .tokens = lane.held[0..job.depth],
            .probs = lane.probs[0..job.depth],
            .base_logits_bf16 = d.buf("logits").slice(u16, @as(usize, d.c.block) * d.c.vocab),
        };
    }
};

test "DSpark Drafter.facts keeps confidence_floor null when unset and preserves explicit values" {
    const t = std.testing;
    var d: Drafter = .{
        .a = t.allocator,
        .m = undefined,
        .c = .{},
        .has_conf = true,
    };
    try t.expectEqual(@as(?f64, null), d.drafter().facts().confidence_floor);
    try t.expect(d.drafter().facts().chances);
    d.confidence_floor = 0.5;
    try t.expectEqual(@as(?f64, 0.5), d.drafter().facts().confidence_floor);
    d.confidence_floor = 0.0;
    try t.expectEqual(@as(?f64, 0.0), d.drafter().facts().confidence_floor);
}

test "DSpark ring snapshot save and restore preserve contiguous and wrap-around spans and refuse bad shapes" {
    const t = std.testing;
    const c: dc.Config = .{ .layers = 3, .kv_lora = 4, .qk_rope = 4, .window = 12, .block = 4 };
    const ring: usize = c.ring();
    const row_bytes: usize = c.kvWidth() * 2;
    const FakeBlit = struct {
        pub fn copy(_: @This(), src: []u8, src_off: usize, dst: []u8, dst_off: usize, len: usize) void {
            @memcpy(dst[dst_off..][0..len], src[src_off..][0..len]);
        }
    };
    var rings: [3][]u8 = undefined;
    var restored: [3][]u8 = undefined;
    for (0..3) |li| {
        rings[li] = try t.allocator.alloc(u8, ring * row_bytes);
        restored[li] = try t.allocator.alloc(u8, ring * row_bytes);
        for (rings[li], 0..) |*b, idx| b.* = @truncate((li + 1) * 53 + idx * 7);
    }
    defer for (0..3) |li| {
        t.allocator.free(rings[li]);
        t.allocator.free(restored[li]);
    };

    // Contiguous [10, 42) and wrap-around [ring - 5, ring + 11) round-trip bit-identically.
    for ([_][2]u64{ .{ 10, 42 }, .{ ring - 5, ring + 11 } }) |span| {
        const plan = try Drafter.ringPlan(&c, span[0], span[1], c.layers, c.kvWidth(), null);
        const snap = try t.allocator.alloc(u8, plan.data_len);
        defer t.allocator.free(snap);
        Drafter.encodeRingCopy(plan, c.layers, &rings, snap, FakeBlit{}, true);
        for (0..3) |li| @memset(restored[li], 0xA5);
        const rplan = try Drafter.ringPlan(&c, span[0], span[1], c.layers, c.kvWidth(), snap.len);
        Drafter.encodeRingCopy(rplan, c.layers, &restored, snap, FakeBlit{}, false);
        for (0..3) |li| {
            for (0..plan.keep) |k| {
                const slot = @as(usize, @intCast((span[0] + k) % ring));
                try t.expectEqualSlices(u8, rings[li][slot * row_bytes ..][0..row_bytes], restored[li][slot * row_bytes ..][0..row_bytes]);
            }
        }
    }

    // Reject wrong layer count, wrong kv width, empty/reversed range, mismatched byte length, and oversized span.
    const valid = try Drafter.ringPlan(&c, 0, 8, c.layers, c.kvWidth(), null);
    try t.expectError(error.LingSnapshotShape, Drafter.ringPlan(&c, 0, 8, c.layers + 1, c.kvWidth(), valid.data_len));
    try t.expectError(error.LingSnapshotShape, Drafter.ringPlan(&c, 0, 8, c.layers, c.kvWidth() + 2, valid.data_len));
    try t.expectError(error.LingSnapshotShape, Drafter.ringPlan(&c, 8, 8, c.layers, c.kvWidth(), 0));
    try t.expectError(error.LingSnapshotShape, Drafter.ringPlan(&c, 9, 8, c.layers, c.kvWidth(), valid.data_len));
    try t.expectError(error.LingSnapshotShape, Drafter.ringPlan(&c, 0, 8, c.layers, c.kvWidth(), valid.data_len - 1));
    try t.expectError(error.LingSnapshotShape, Drafter.ringPlan(&c, 0, ring + 1, c.layers, c.kvWidth(), null));

    var d: Drafter = .{ .a = t.allocator, .m = undefined, .c = c, .snap_rows = 10 };
    try t.expectEqual(@as(u64, 3 * 6 * row_bytes), Drafter.snapBoundFn(&d, 6));
    try t.expectEqual(@as(u64, 3 * 10 * row_bytes), Drafter.snapBoundFn(&d, 99));
}
