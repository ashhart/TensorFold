// The hold's zero-clock contract (A8): HOLD_PROFILE off zeroes hold_clock_reads; a structural scan gates holdMs.

// The F4 extension: the counter control drives the REAL hold path (lr.hold) — disabled, hold writes

// none of the ten accumulators and reads no clock; latched on, both move. Fail-before (F4): the

// ungated ten-reset block wrote every accumulator through this same pass.

const std = @import("std");
const cuda = @import("cuda");
const lc = @import("cuda_lilicorr.zig");
const lr = @import("cuda_lilicorr_round.zig");
const headz = @import("cuda_lilicorr_head.zig");
const lanes = @import("lanes");
const Stream = lanes.Stream;
const wts = @import("cuda_lilicorr_weights.zig");

// The same zero-GPU rig the absorb-guard harness uses: a driver recording fake on the one

// seam runP's family `run` helper drives (cuLaunchKernel), plus a bare engine whose stream

// and device-ctx face are the family fake shapes. No GPU, no allocations.
const Fake = struct {
    fn launch(_: cuda.abi.Function, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: cuda.abi.Stream, _: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) cuda.abi.Result {
        return cuda.abi.success;
    }
};

const Rig = struct {
    drv: cuda.Driver = undefined,
    ctx_dev: cuda.Context = undefined,
    e: lc.E = undefined,

    fn arm(self: *Rig) *lc.E {
        self.drv.api.cuLaunchKernel = Fake.launch;
        self.ctx_dev = .{ .d = &self.drv, .device = 0, .handle = null };
        self.e = undefined;
        self.e.ctx = &self.ctx_dev;
        self.e.stream = .{ .d = &self.drv, .handle = null };
        return &self.e;
    }
};

test "a latched-off hold profile performs zero clock reads on the hold path (owner A8)" {
    const t = std.testing;
    var rig: Rig = .{};
    const e = rig.arm();
    const f: cuda.Function = .{ .d = &rig.drv, .handle = @ptrFromInt(0x9300) };

    lr.hold_prof_env = false; // the TF_HOLD_PROFILE gate, latched OFF (the lazy read skips getenv)
    lr.hold_clock_reads = 0;
    const n0 = lr.hp_n;
    const sum0 = lr.hp_sum;
    const name0 = lr.hp_max_name;
    defer lr.hold_prof_env = null; // restore the env-latch semantics for the other cells

    try lr.runP(e, f, .{ 1, 1, 1 }, .{ 64, 1, 1 }, .{@as(u64, 0x240000)}, "hold-zero-probe");
    try t.expectEqual(@as(u64, 0), lr.hold_clock_reads);
    try t.expectEqual(n0, lr.hp_n); // zero accumulation
    try t.expectEqual(sum0, lr.hp_sum);
    try t.expectEqualStrings(name0, lr.hp_max_name);
}

test "a latched-on hold profile reads its clocks and accumulates (owner A8's positive arm)" {
    const t = std.testing;
    var rig: Rig = .{};
    const e = rig.arm();
    const f: cuda.Function = .{ .d = &rig.drv, .handle = @ptrFromInt(0x9300) };

    lr.hold_prof_env = true; // latched ON
    lr.hold_clock_reads = 0;
    const n0 = lr.hp_n;
    const sum0 = lr.hp_sum;
    defer lr.hold_prof_env = null;

    try lr.runP(e, f, .{ 1, 1, 1 }, .{ 64, 1, 1 }, .{@as(u64, 0x240000)}, "hold-on-probe");
    try t.expect(lr.hold_clock_reads >= 2); // the section's start read and its gated end read
    try t.expectEqual(n0 + 1, lr.hp_n);
    try t.expect(lr.hp_sum >= sum0);
}

test "every hold-path clock read sits under the TF_HOLD_PROFILE gate (owner A8)" {
    const t = std.testing;
    const src = @embedFile("cuda_lilicorr_round.zig");
    // one clock seam: holdMs owns every read, so the counter inside it counts them all
    try t.expectEqual(@as(usize, 1), std.mem.count(u8, src, "clock_gettime("));
    try t.expect(std.mem.indexOf(u8, src, "hold_clock_reads += 1") != null);
    try t.expect(std.mem.indexOf(u8, src, "holdStamp()") != null);

    // A "holdMs()" call is legal only on a line that carries holdProfOn(), inside the

    // holdMs declaration itself, or inside a brace block opened by a holdProfOn() head.

    var depth: usize = 0;
    var gate_at: [64]usize = undefined;
    var gate_n: usize = 0;
    var violations: usize = 0;
    var it = std.mem.splitScalar(u8, src, '\n');
    while (it.next()) |raw| {
        const line = std.mem.trim(u8, raw, " \t");
        const gated_here = std.mem.indexOf(u8, line, "holdProfOn()") != null;
        const in_gate = gate_n > 0 and depth > gate_at[gate_n - 1];
        const is_comment = std.mem.startsWith(u8, line, "//");
        if (!is_comment and std.mem.indexOf(u8, line, "holdMs()") != null and !gated_here and !in_gate) {
            if (!std.mem.startsWith(u8, line, "pub fn holdMs")) violations += 1;
        }
        const opens = std.mem.count(u8, line, "{");
        if (opens > 0 and gated_here) {
            if (gate_n < gate_at.len) {
                gate_at[gate_n] = depth; // the head's own nesting: the body sits deeper
                gate_n += 1;
            }
        }
        depth += opens;
        depth -= std.mem.count(u8, line, "}");
        while (gate_n > 0 and depth <= gate_at[gate_n - 1]) gate_n -= 1;
    }
    try t.expectEqual(@as(usize, 0), violations);
}

// -- the real-hold rig: the absorb-guard/state-span fake faces, armed for a whole lr.hold pass --

const HoldFake = struct {
    fn launch(_: cuda.abi.Function, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: cuda.abi.Stream, _: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) cuda.abi.Result {
        return cuda.abi.success;
    }
    fn launchEx(_: *const cuda.abi.LaunchConfig, _: cuda.abi.Function, _: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) cuda.abi.Result {
        return cuda.abi.success;
    }
    fn memcpyDtoH(_: ?*anyopaque, _: cuda.abi.DevicePtr, _: usize, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        return cuda.abi.success;
    }
    fn memcpyHtoD(_: cuda.abi.DevicePtr, _: ?*const anyopaque, _: usize, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        return cuda.abi.success;
    }
    fn memsetAsync(_: cuda.abi.DevicePtr, _: u8, _: usize, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        return cuda.abi.success;
    }
    fn sync(_: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        return cuda.abi.success;
    }
    fn hostAlloc(out: *?*anyopaque, len: usize, _: c_uint) callconv(.c) cuda.abi.Result {
        const buf = std.heap.page_allocator.alignedAlloc(u8, .@"16", len + 16) catch return 2;
        std.mem.writeInt(usize, buf[0..@sizeOf(usize)], len, .little);
        out.* = @ptrCast(buf.ptr + 16);
        return cuda.abi.success;
    }
    fn hostFree(ptr: ?*anyopaque) callconv(.c) cuda.abi.Result {
        const p: [*]align(16) u8 = @ptrFromInt(@intFromPtr(ptr.?) - 16);
        const len = std.mem.readInt(usize, p[0..@sizeOf(usize)], .little);
        std.heap.page_allocator.free(p[0 .. len + 16]);
        return cuda.abi.success;
    }
    fn eventCreate(out: *cuda.abi.Event, _: c_uint) callconv(.c) cuda.abi.Result {
        out.* = @ptrFromInt(0x71);
        return cuda.abi.success;
    }
    fn eventRecord(_: cuda.abi.Event, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        return cuda.abi.success;
    }
    fn eventDone(_: cuda.abi.Event) callconv(.c) cuda.abi.Result {
        return cuda.abi.success;
    }
};

const staged_bytes = lc.scores_at + lc.scores_bytes + 4096;

// A zero-GPU Draft the lr.hold entry drives end to end (the state_span arm plus the engine's

// embed/draw/attention faces); `staged` rides the caller's allocator, the head weights an arena.
const HoldRig = struct {
    driver: cuda.Driver = undefined,
    ctx_dev: cuda.Context = undefined,
    e: lc.E = undefined,
    d: lc.Draft = undefined,
    ctx: lc.Ctx = undefined,
    ring_buf: cuda.DeviceBuffer = undefined,
    lz: [1]wts.Layer = undefined,
    staged_b: [staged_bytes]u8 align(16) = @splat(0),

    fn fake(self: *HoldRig, at: usize) cuda.Function {
        return .{ .d = &self.driver, .handle = @ptrFromInt(at) };
    }

    fn arm(self: *HoldRig, gpa: std.mem.Allocator, staged: []align(16) u8) !*lc.Draft {
        const drv = &self.driver;
        drv.api.cuLaunchKernel = HoldFake.launch;
        drv.api.cuLaunchKernelEx = HoldFake.launchEx;
        drv.api.cuMemcpyDtoHAsync_v2 = HoldFake.memcpyDtoH;
        drv.api.cuMemcpyHtoDAsync_v2 = HoldFake.memcpyHtoD;
        drv.api.cuMemsetD8Async = HoldFake.memsetAsync;
        drv.api.cuStreamSynchronize = HoldFake.sync;
        drv.api.cuMemHostAlloc = HoldFake.hostAlloc;
        drv.api.cuMemFreeHost = HoldFake.hostFree;
        drv.api.cuEventCreate = HoldFake.eventCreate;
        drv.api.cuEventRecord = HoldFake.eventRecord;
        drv.api.cuEventQuery = HoldFake.eventDone;
        drv.api.cuEventSynchronize = HoldFake.eventDone;
        drv.api.cuEventDestroy_v2 = HoldFake.eventDone;
        self.ctx_dev = .{ .d = drv, .device = 0, .handle = null };
        const e = &self.e;
        const d = &self.d;
        e.ctx = &self.ctx_dev;
        e.stream = .{ .d = drv, .handle = null };
        e.b = undefined;
        e.k = undefined;
        e.k.wide = true;
        e.k.modelopt = null;
        e.k.ck = null;
        e.k.ggml = null;
        const fade = self.fake(0x9100);
        e.k.affine = .{
            .group_fn = fade,
            .mlp128_fn = fade,
            .gemv_fn = fade,
            .verify_fn = fade,
            .verify64_fn = fade,
            .verify128_fn = fade,
            .split_fn = fade,
            .seg_fn = fade,
            .many_fn = fade,
            .prefill_fn = fade,
            .prefill22_fn = fade,
            .prefill_many_fn = fade,
            .words_fn = fade,
            .scales_fn = fade,
            .gemv_blocks = 1,
            .split = null,
            .pdl = true,
            .wide_verify = false,
        };
        e.k.norms = undefined;
        e.k.norms.tail_fns = .{ self.fake(0x9200), self.fake(0x9208) };
        e.k.emb = .{
            .mod = .{ .d = drv, .handle = @ptrFromInt(0x9300) },
            .affine4_fn = self.fake(0x9308),
            .bf16_fn = self.fake(0x9310),
            .bf16_copies_fn = self.fake(0x9318),
            .affine_fn = self.fake(0x9320),
            .tiles4_fn = self.fake(0x9328),
        };
        e.k.draws = .{
            .draw_fn = fade,
            .draw_ids_fn = fade,
            .logprob_rows_fn = fade,
            .topk_slices_fn = fade,
            .topk_merge_fn = fade,
        };
        e.w = .{ .gpa = gpa, .config = undefined };
        e.w.embed = .{ .w = 0x260000, .n = 16, .k = 128, .bf16 = true };
        e.w.head = .{ .affine4 = .{ .w = 0x270000, .s = 0x271000, .b = 0x272000, .n = 64, .k = 128, .npad = 128 } };
        d.e = e;
        d.c = .{
            .hidden = 128,
            .intermediate = 128,
            .layers = 1,
            .vocab = 16,
            .heads = 2,
            .kv_heads = 1,
            .head_dim = 32,
            .block = 4,
            .mask = 0,
            .window = 4096,
            .group = 8,
            .rank = 4,
            .topk = 2,
            .eps = 1e-5,
            .theta = 10000,
            .taps = .{ 1, 2, 3, 4, 5, 6, 7, 8 },
            .n_taps = 4,
            .parallel = 0,
            .parallel_declared = false,
        };
        d.gpa = gpa;
        d.pool = .empty;
        d.streams = .empty;
        d.tap_rows = 512;
        d.taps_in = 0x280000;
        d.th = 0x290000;
        d.thn = 0x2a0000;
        d.kabs = 0x2b0000;
        d.vabs = 0x2c0000;
        d.kn = 0x2d0000;
        d.xs = 0x2e0000;
        d.h = 0x2f0000;
        d.h2 = 0x300000;
        d.x = 0x310000;
        d.xin = 0x320000;
        d.dyn = 0x330000;
        d.qraw = 0x340000;
        d.q = 0x350000;
        d.kraw = 0x360000;
        d.kb = 0x370000;
        d.vb = 0x380000;
        d.att = 0x390000;
        d.pm = 0x3a0000;
        d.pl = 0x3b0000;
        d.po = 0x3c0000;
        d.o = 0x3d0000;
        d.gate = 0x3e0000;
        d.up = 0x3f0000;
        d.act = 0x400000;
        d.logits = 0x410000;
        d.words = 0x420000;
        d.segments = 0x430000;
        d.ids = 0x440000;
        d.cand_ids = 0x450000;
        d.cand_emb = 0x460000;
        d.anchor = 0x470000;
        d.token_states = 0x480000;
        d.draft_picks = 0x490000;
        d.staged = .{ .d = drv, .bytes = staged };
        d.w = undefined;
        d.w.fc = .{ .w = 0x30000, .s = 0x31000, .b = 0x32000, .n = 64, .k = 1024, .npad = 128 };
        d.w.hidden_norm = 0x500000;
        d.w.final_norm = 0x500040;
        const wq: cuda.qlinear.Weight = .{ .affine4 = .{ .w = 0x33000, .s = 0x34000, .b = 0x35000, .n = 64, .k = 1024, .npad = 128 } };
        self.lz = .{.{ .input_norm = 0x40000, .post_norm = 0x40040, .q = wq, .k = wq, .v = wq, .o = wq, .q_norm = 0x40080, .k_norm = 0x400c0, .sink = 0x40100, .gate = wq, .up = wq, .down = wq, .attn_conv = wq, .attn_base = 0x40140, .mlp_conv = wq, .mlp_base = 0x40180 }};
        d.w.layers = self.lz[0..];
        d.fns = .{
            .gather_taps = self.fake(0x9400),
            .gather_rows = self.fake(0x9408),
            .norm_rope = self.fake(0x9410),
            .ring_put = self.fake(0x9418),
            .sums = self.fake(0x9420),
            .norm_rope_batch = self.fake(0x9428),
            .attn_partial = self.fake(0x9430),
            .attn_merge = self.fake(0x9438),
            .mlp_act = self.fake(0x9440),
            .mask_rows = self.fake(0x9448),
            .dyn_conv_batch = self.fake(0x9450),
            .token_proj = self.fake(0x9458),
            .lat_attn = self.fake(0x9460),
            .factor = self.fake(0x9468),
            .edge_linear = self.fake(0x9470),
            .l2norm = self.fake(0x9478),
            .dots = self.fake(0x9480),
            .rms = self.fake(0x9488),
            .lin_f32 = self.fake(0x9490),
            .silu_bf16 = self.fake(0x9498),
            .add_bf16 = self.fake(0x94a0),
            .lattice = self.fake(0x94a8),
            .rms_f32 = self.fake(0x94b0),
            .widen = self.fake(0x94b8),
            .narrow = self.fake(0x94c0),
        };
        d.affine = e.k.affine;
        self.ring_buf = .{ .d = drv, .ptr = 0x5a000000, .len = 1 << 24 };
        return d;
    }
};

fn fullHostHead(arena: *std.heap.ArenaAllocator) !headz.Weights {
    const s = struct {
        fn fill(g: std.mem.Allocator, n: usize) ![]f32 {
            const v = try g.alloc(f32, n);
            @memset(v, 0.125);
            return v;
        }
    }.fill;
    const a = arena.allocator();
    const lin: headz.Linear = .{ .w = try s(a, headz.hd * headz.model_hidden), .b = try s(a, headz.hd) };
    const ls = try a.alloc(headz.Layer, headz.n_layers);
    for (ls) |*l| l.* = .{
        .in_proj = try s(a, 3 * headz.hd * headz.hd),
        .in_bias = try s(a, 3 * headz.hd),
        .out_proj = try s(a, headz.hd * headz.hd),
        .out_bias = try s(a, headz.hd),
        .attn_norm = try s(a, headz.hd),
        .up = try s(a, 2 * headz.hd * headz.hd),
        .up_bias = try s(a, 2 * headz.hd),
        .down = try s(a, headz.hd * 2 * headz.hd),
        .down_bias = try s(a, headz.hd),
        .mlp_norm = try s(a, headz.hd),
    };
    return .{
        .token_proj = lin,
        .pass_proj = lin,
        .ctx_proj = lin,
        .feature_norm_w = try s(a, 5),
        .feature_norm_b = try s(a, 5),
        .feature_up = .{ .w = try s(a, headz.hd * 5), .b = try s(a, headz.hd) },
        .feature_down = .{ .w = try s(a, headz.hd * headz.hd), .b = try s(a, headz.hd) },
        .slot_emb = try s(a, headz.slots * headz.hd),
        .rank_emb = try s(a, headz.topk * headz.hd),
        .out_norm = try s(a, headz.hd),
        .anchor_norm = try s(a, headz.hd),
        .factor = .{ .w = try s(a, headz.hd * 3 * headz.hd), .b = try s(a, headz.hd) },
        .rel_bias = try s(a, headz.heads * (2 * headz.slots + 1)),
        .same_bias = try s(a, headz.heads),
        .out_head = .{ .w = try s(a, headz.factor * headz.hd), .b = try s(a, headz.factor) },
        .in_head = .{ .w = try s(a, headz.factor * headz.hd), .b = try s(a, headz.factor) },
        .anchor_out_head = .{ .w = try s(a, headz.factor * headz.hd), .b = try s(a, headz.factor) },
        .layers = ls,
    };
}

/// The real hold's rig: one stream, one context one past its frame's pending token.
fn armHold(gpa: std.mem.Allocator, arena: *std.heap.ArenaAllocator) !struct { rig: *HoldRig, items: [1]lanes.drafter.Hold } {
    const rig = try gpa.create(HoldRig);
    rig.* = .{};
    errdefer gpa.destroy(rig);
    const d = try rig.arm(gpa, rig.staged_b[0..]);
    const s = try gpa.create(Stream);
    s.* = undefined;
    errdefer gpa.destroy(s);
    rig.ctx = .{ .ring = rig.ring_buf };
    rig.ctx.end = 3; // the frame's condition: ctx.end == it.position - 1
    try d.streams.put(gpa, s, &rig.ctx); // the ctx rides the rig (outlives armHold's frame)
    const hw = try fullHostHead(arena);
    d.hw = hw;
    const items = [1]lanes.drafter.Hold{.{ .stream = s, .pending = 5, .position = 4, .depth = 1 }};
    return .{ .rig = rig, .items = items };
}

test "a latched-off hold writes its ten accumulators nothing and reads no clock (owner F4, real hold)" {
    const t = std.testing;
    const a = t.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const h = try armHold(a, &arena);
    defer a.destroy(h.rig);
    defer {
        h.rig.e.stream.synchronize() catch {};
        cuda.copy_source.dropSpares(&h.rig.driver, cuda.copy_source.current());
    }
    defer a.destroy(h.items[0].stream);
    defer h.rig.d.streams.deinit(a);

    lr.hold_prof_env = false; // latched OFF
    defer lr.hold_prof_env = null;
    // sentinels: the ungated reset block zeroes every accumulator it touches — visible clobber
    lr.hp_fwd = 13.5;
    lr.hp_body = 1.5;
    lr.hp_sync = 1.5;
    lr.hp_emb = 1.5;
    lr.hp_score = 1.5;
    lr.hp_walk = 1.5;
    lr.hp_launch = 1.5;
    lr.hp_sync2 = 1.5;
    lr.hp_d1 = 1.5;
    lr.hp_d2 = 1.5;
    lr.hp_n = 7;
    lr.hp_sum = 9.5;
    lr.hp_max = 11.5;
    lr.hold_clock_reads = 0;

    var hold_err: ?anyerror = null;
    lr.hold(&h.rig.d, h.items[0..]) catch |err| {
        hold_err = err;
    };
    try t.expect(hold_err == null); // the rig runs the whole hold pass (its RED logged the shape)
    try t.expectEqual(@as(u64, 0), lr.hold_clock_reads); // the A8 counter extends through hold
    // the ten unconditional resets are gone: every accumulator keeps its sentinel through hold
    try t.expectEqual(@as(f64, 13.5), lr.hp_fwd);
    try t.expectEqual(@as(f64, 1.5), lr.hp_body);
    try t.expectEqual(@as(f64, 1.5), lr.hp_sync);
    try t.expectEqual(@as(f64, 1.5), lr.hp_emb);
    try t.expectEqual(@as(f64, 1.5), lr.hp_score);
    try t.expectEqual(@as(f64, 1.5), lr.hp_walk);
    try t.expectEqual(@as(f64, 1.5), lr.hp_launch);
    try t.expectEqual(@as(f64, 1.5), lr.hp_sync2);
    try t.expectEqual(@as(f64, 1.5), lr.hp_d1);
    try t.expectEqual(@as(f64, 1.5), lr.hp_d2);
    try t.expectEqual(@as(u32, 7), lr.hp_n);
    try t.expectEqual(@as(f64, 9.5), lr.hp_sum);
    try t.expectEqual(@as(f64, 11.5), lr.hp_max);
}

test "a latched-on hold reads its clocks and accumulates through the real hold path (owner F4 positive)" {
    const t = std.testing;
    const a = t.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const h = try armHold(a, &arena);
    defer a.destroy(h.rig);
    defer {
        h.rig.e.stream.synchronize() catch {};
        cuda.copy_source.dropSpares(&h.rig.driver, cuda.copy_source.current());
    }
    defer a.destroy(h.items[0].stream);
    defer h.rig.d.streams.deinit(a);

    lr.hold_prof_env = true; // latched ON
    defer lr.hold_prof_env = null;
    lr.hold_clock_reads = 0;

    var hold_err: ?anyerror = null;
    lr.hold(&h.rig.d, h.items[0..]) catch |err| {
        hold_err = err;
    };
    try t.expect(hold_err == null);
    try t.expect(lr.hold_clock_reads > 0); // the section stamps fired through the real hold
    try t.expect(lr.hp_score > 0); // the score section's gated accumulation (forward's run face is `run`)
}
