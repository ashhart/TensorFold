//! The actual Qwen forward recorded without a GPU; fake arithmetic never stands in for device evidence.
const std = @import("std");
const mtl = @import("metal");
const family = @import("qwen35_family");
const fwd = family.fwd;
const st = family.st;
const wts = family.wts;
const Model = family.Model;
const c = family.c;
const a = std.testing.allocator;

const Fixture = struct {
    allocations: mtl.Allocations = .{},
    recorder: mtl.Recorder = .{},
    buffers: std.ArrayList(mtl.Buffer) = .empty,
    model: Model = undefined,

    fn init(f: *Fixture) !void {
        const device: mtl.Device = .{ .allocations = &f.allocations };
        f.model = .{ .gpa = a, .device = device, .queue = .{ .recorder = &f.recorder }, .ane = null, .fence = .{}, .config = undefined, .checkpoint = undefined, .kernels = undefined, .weights = undefined };
        f.model.kernels = try family.kernels.load(device);
        f.model.weights.embedding = try f.linear(c.vocab, c.hidden);
        f.model.weights.separate_head = null;
        f.model.weights.norm = try f.tensor();
        for (&f.model.weights.blocks, 0..) |*block, i| {
            block.input_norm = try f.tensor();
            block.post_norm = try f.tensor();
            block.gate = try f.linear(c.intermediate, c.hidden);
            block.up = try f.linear(c.intermediate, c.hidden);
            block.down = try f.linear(c.hidden, c.intermediate);
            if (c.linear(i)) {
                block.mixer = .{ .delta = .{
                    .qkv = try f.linear(c.conv_dim, c.hidden),
                    .z = try f.linear(c.hidden, c.hidden),
                    .a = try f.linear(c.linear_heads, c.hidden),
                    .b = try f.linear(c.linear_heads, c.hidden),
                    .out = try f.linear(c.hidden, c.hidden),
                    .conv = try f.tensor(),
                    .norm = try f.tensor(),
                    .a_log = try f.tensor(),
                    .dt_bias = try f.tensor(),
                } };
            } else block.mixer = .{ .attention = .{
                .q = try f.linear(2 * c.hidden, c.hidden),
                .k = try f.linear(c.kv_heads * c.head_dim, c.hidden),
                .v = try f.linear(c.kv_heads * c.head_dim, c.hidden),
                .out = try f.linear(c.hidden, c.hidden),
                .q_norm = try f.tensor(),
                .k_norm = try f.tensor(),
            } };
        }
    }
    fn deinit(f: *Fixture) void {
        f.model.kernels.deinit();
        for (f.buffers.items) |b| b.deinit();
        f.buffers.deinit(a);
    }
    fn tensor(f: *Fixture) !wts.Tensor {
        const b = try f.model.device.buffer(16, 0);
        try f.buffers.append(a, b);
        return .{ .buffer = b, .offset = 0, .bytes = 16, .dtype = .bf16 };
    }
    fn linear(f: *Fixture, outputs: usize, inputs: usize) !wts.Linear {
        return .{ .weight = try f.tensor(), .scales = try f.tensor(), .biases = try f.tensor(), .outputs = outputs, .inputs = inputs };
    }
    fn scratch(f: *Fixture, rows: usize) !st.Scratch {
        var out: st.Scratch = undefined;
        out.memory = .{ .gpa = a, .device = f.model.device };
        errdefer out.memory.deinit();
        out.rows = rows;
        out.snapshots = @splat(null);
        const mem = &out.memory;
        out.ids = try mem.alloc(rows * 4);
        out.windows = try mem.alloc(rows * c.conv_taps * 4);
        out.dims = try mem.alloc(32);
        inline for (.{ "h", "x", "r", "z", "q", "k", "v", "y", "mix", "queries" }) |name| @field(out, name) = try mem.alloc(rows * c.hidden * 2);
        inline for (.{ "qkv", "gate", "up", "act" }) |name| @field(out, name) = try mem.alloc(rows * c.intermediate * 2);
        out.qraw = try mem.alloc(rows * 2 * c.hidden * 2);
        out.knorm = try mem.alloc(rows * c.kv_heads * c.head_dim * 2);
        inline for (.{ "a", "b", "beta" }) |name| @field(out, name) = try mem.alloc(rows * c.linear_heads * 2);
        out.g = try mem.alloc(rows * c.linear_heads * 4);
        out.pm = try mem.alloc(rows * c.query_heads * 4);
        out.pl = try mem.alloc(rows * c.query_heads * 4);
        out.po = try mem.alloc(rows * c.query_heads * c.head_dim * 4);
        out.logits = try mem.alloc(rows * c.vocab * 2);
        out.picks = try mem.alloc(rows * 4);
        for (&out.snapshots, 0..) |*snapshot, i| if (c.linear(i)) {
            snapshot.* = .{ .recurrence = try mem.alloc(rows * st.delta_bytes), .conv = try mem.alloc(rows * st.conv_bytes) };
        };
        return out;
    }
};

fn reset(f: *Fixture, caches: *[2]st.Cache, drop: ?usize) void {
    f.recorder.n = 0;
    f.recorder.accesses = 0;
    f.recorder.unsafe = 0;
    f.recorder.bad_event = null;
    f.recorder.drop_barrier = drop;
    for (caches) |*cache| {
        cache.len = 0;
        cache.last = null;
    }
}

fn count(f: *Fixture, name: []const u8) usize {
    var n: usize = 0;
    for (f.recorder.events[0..f.recorder.n]) |event| n += @intFromBool(!event.barrier and std.mem.eql(u8, event.name, name));
    return n;
}

test "Qwen Metal schedule: fused concurrent launches, serial opt-out, piecewise commits and a planted missing barrier" {
    var f: Fixture = .{};
    try f.init();
    try std.testing.expect(f.model.kernels.byKey("missing_qwen_kernel") == null);
    defer f.deinit();
    var s = try f.scratch(5);
    defer s.deinit();
    var caches: [2]st.Cache = undefined;
    for (&caches) |*cache| cache.* = try st.Cache.init(a, f.model.device, 8);
    defer for (&caches) |*cache| cache.deinit();
    const segments = [_]fwd.Segment{ .{ .cache = &caches[0], .rows = 2 }, .{ .cache = &caches[1], .rows = 3 } };
    const ids = [_]u32{ 3, 1, 4, 1, 5 };
    const picks = [_]bool{ true, false };

    reset(&f, &caches, null);
    // the second stream's last row: its state is what that stream's cache must hold after the pass
    @memset(s.snapshots[0].?.recurrence.contents()[4 * st.delta_bytes ..][0..st.delta_bytes], 7);
    try fwd.run(&f.model, &s, &segments, &ids, true, .all, true, &picks);
    if (f.recorder.bad_event) |bad| std.debug.print("first hazard: {s} -> {s}\n", .{ f.recorder.events[f.recorder.bad_previous].name, f.recorder.events[bad].name });
    try std.testing.expectEqual(@as(usize, 0), f.recorder.unsafe);
    // each delta layer's recurrence and conv window, for both streams, copied on the GPU after the fenced kernels
    try std.testing.expectEqual(2 * 2 * (c.layers - st.attention_layers), count(&f, "blit_copy"));
    try std.testing.expect(std.mem.allEqual(u8, caches[1].blocks[0].delta.recurrence.contents()[0..st.delta_bytes], 7));
    try std.testing.expect(f.recorder.concurrent);
    try std.testing.expectEqual(@as(usize, 2), caches[0].len);
    try std.testing.expectEqual(@as(usize, 3), caches[1].len);
    try std.testing.expectEqual(@as(usize, 2), caches[0].last.?.rows);
    try std.testing.expectEqual(@as(usize, 2), caches[1].last.?.base);
    for ([_][]const u8{ "qwen35_delta_qkv_zab", "qwen35_attention_qkv", "qwen35_head_norms", "qwen35_gate_up_act" }) |name|
        try std.testing.expect(count(&f, name) > 0);
    try std.testing.expectEqual(@as(usize, 2), count(&f, "qwen35_argmax"));
    try std.testing.expectEqual(@as(usize, 0), count(&f, "qwen35_ane_pack"));
    try std.testing.expectEqual(@as(usize, 0), count(&f, "qwen35_ane_merge"));

    var fast_dispatches: usize = 0;
    for (f.recorder.events[0..f.recorder.n]) |event| fast_dispatches += @intFromBool(!event.barrier);
    var missing: ?usize = null;
    for (0..f.recorder.n - 2) |i| if (std.mem.indexOf(u8, f.recorder.events[i].name, "gdn_pre") != null and
        f.recorder.events[i + 1].barrier and std.mem.indexOf(u8, f.recorder.events[i + 2].name, "gdn_chain") != null)
    {
        missing = i + 1;
        break;
    };
    try std.testing.expect(missing != null);

    reset(&f, &caches, null);
    try fwd.run(&f.model, &s, &segments, &ids, true, .all, false, &.{});
    try std.testing.expect(!f.recorder.concurrent);
    try std.testing.expectEqual(@as(usize, 0), count(&f, "barrier"));
    try std.testing.expectEqual(@as(usize, 0), count(&f, "qwen35_argmax"));
    const serial_dispatches = f.recorder.n;
    try std.testing.expectEqual(@as(usize, 0), count(&f, "qwen35_ane_pack"));
    try std.testing.expectEqual(@as(usize, 0), count(&f, "qwen35_ane_merge"));
    try std.testing.expectEqual(fast_dispatches + 5 * c.layers - 2, serial_dispatches);

    reset(&f, &caches, missing);
    try fwd.run(&f.model, &s, &segments, &ids, true, .all, true, &picks);
    try std.testing.expect(f.recorder.unsafe > 0);

    reset(&f, &caches, null);
    f.recorder.drop_fence = true; // planted: the state copies no longer wait for the kernels
    defer f.recorder.drop_fence = false;
    try fwd.run(&f.model, &s, &segments, &ids, true, .all, true, &picks);
    try std.testing.expectEqual(2 * 2 * (c.layers - st.attention_layers), f.recorder.unsafe);
}

fn scalars(f: *Fixture) usize {
    var n: usize = 0;
    for (f.recorder.events[0..f.recorder.n]) |event| n += @intFromBool(!event.barrier and std.mem.startsWith(u8, event.name, "tf_sq_scalar_"));
    return n;
}

test "Qwen Metal twin: one-row passes take core's scalar twin for the shapes it holds, four rows keep the tiles" {
    var f: Fixture = .{};
    try f.init();
    defer f.deinit();
    var s = try f.scratch(4);
    defer s.deinit();
    var caches: [2]st.Cache = undefined;
    for (&caches) |*cache| cache.* = try st.Cache.init(a, f.model.device, 8);
    defer for (&caches) |*cache| cache.deinit();
    const one = [_]fwd.Segment{.{ .cache = &caches[0], .rows = 1 }};
    const four = [_]fwd.Segment{ .{ .cache = &caches[0], .rows = 2 }, .{ .cache = &caches[1], .rows = 2 } };
    const ids = [_]u32{ 3, 1, 4, 1 };

    // control: with no shapes held (a chip whose bits differ) every projection keeps the tiles
    reset(&f, &caches, null);
    try fwd.run(&f.model, &s, &one, ids[0..1], true, .all, true, &.{true});
    try std.testing.expectEqual(@as(usize, 0), scalars(&f));

    f.model.twins = try family.twin.Twins.init(f.model.device);
    defer f.model.twins.?.deinit();
    for ([_][2]usize{ .{ c.hidden, c.intermediate }, .{ c.hidden, c.hidden }, .{ c.vocab, c.hidden } }) |shape|
        try f.model.twins.?.add(shape[0], shape[1]);
    reset(&f, &caches, null);
    try fwd.run(&f.model, &s, &one, ids[0..1], true, .all, true, &.{true});
    try std.testing.expectEqual(@as(usize, 0), f.recorder.unsafe);
    // each layer's MLP down and mixer out, then the head
    try std.testing.expectEqual(@as(usize, 2 * c.layers + 1), scalars(&f));

    reset(&f, &caches, null);
    try fwd.run(&f.model, &s, &four, &ids, true, .all, true, &.{ true, true });
    try std.testing.expectEqual(@as(usize, 0), f.recorder.unsafe);
    try std.testing.expectEqual(@as(usize, 0), scalars(&f));
}

test "Qwen greedy: the switch, sampling, logprobs and grammar keep host selection" {
    const Case = struct { fast: bool, sampled: bool, logged: bool, masked: bool };
    try std.testing.expect(fwd.gpuPick(true, false, false, false));
    inline for (.{ Case{ .fast = false, .sampled = false, .logged = false, .masked = false }, Case{ .fast = true, .sampled = true, .logged = false, .masked = false }, Case{ .fast = true, .sampled = false, .logged = true, .masked = false }, Case{ .fast = true, .sampled = false, .logged = false, .masked = true } }) |case|
        try std.testing.expect(!fwd.gpuPick(case.fast, case.sampled, case.logged, case.masked));
}

test "Qwen Metal twin: inventory visits the real 24-layer projection pattern" {
    var f: Fixture = .{};
    try f.init();
    defer f.deinit();
    const inventory = family.twin.inventory(&f.model.weights);
    try std.testing.expectEqual(@as(usize, 24), f.model.weights.blocks.len);
    try std.testing.expectEqual(@as(usize, 187), inventory.len);
    try std.testing.expectEqual(f.model.weights.head().weight.buffer.id, inventory.items[0].weight.buffer.id);
    var at: usize = 1;
    for (f.model.weights.blocks, 0..) |block, i| {
        try std.testing.expectEqual(block.gate.weight.buffer.id, inventory.items[at].weight.buffer.id);
        try std.testing.expectEqual(block.up.weight.buffer.id, inventory.items[at + 1].weight.buffer.id);
        try std.testing.expectEqual(block.down.weight.buffer.id, inventory.items[at + 2].weight.buffer.id);
        at += 3;
        if (c.linear(i)) {
            try std.testing.expect(block.mixer == .delta);
            for ([_]wts.Linear{ block.mixer.delta.qkv, block.mixer.delta.z, block.mixer.delta.a, block.mixer.delta.b, block.mixer.delta.out }) |linear| {
                try std.testing.expectEqual(linear.weight.buffer.id, inventory.items[at].weight.buffer.id);
                at += 1;
            }
        } else {
            try std.testing.expect(block.mixer == .attention);
            for ([_]wts.Linear{ block.mixer.attention.q, block.mixer.attention.k, block.mixer.attention.v, block.mixer.attention.out }) |linear| {
                try std.testing.expectEqual(linear.weight.buffer.id, inventory.items[at].weight.buffer.id);
                at += 1;
            }
        }
    }
    try std.testing.expectEqual(inventory.len, at);
}

test "Qwen Metal twin: every output allocation failure releases earlier buffers" {
    for (1..4) |fail_at| {
        var allocations: mtl.Allocations = .{ .fail_at = fail_at };
        const device: mtl.Device = .{ .allocations = &allocations };
        try std.testing.expectError(error.OutOfMemory, family.twin.outputBuffers(device, 32));
        try std.testing.expectEqual(fail_at, allocations.attempts);
        try std.testing.expectEqual(@as(usize, 0), allocations.live);
        try std.testing.expectEqual(@as(usize, 0), allocations.bytes);
    }
    var allocations: mtl.Allocations = .{};
    const outs = try family.twin.outputBuffers(.{ .allocations = &allocations }, 32);
    try std.testing.expectEqual(@as(usize, 3), allocations.live);
    try std.testing.expectEqual(@as(usize, 96), allocations.bytes);
    for (outs) |out| out.deinit();
    try std.testing.expectEqual(@as(usize, 0), allocations.live);
    try std.testing.expectEqual(@as(usize, 0), allocations.bytes);
}

test "Qwen Metal head pair: only a long contiguous prompt pass dispatches it; decode, verify, extraction and short keep attn_partial" {
    var f: Fixture = .{};
    try f.init();
    defer f.deinit();
    var s = try f.scratch(16);
    defer s.deinit();
    var caches: [2]st.Cache = undefined;
    for (&caches) |*cache| cache.* = try st.Cache.init(a, f.model.device, fwd.pair_context + 16);
    defer for (&caches) |*cache| cache.deinit();
    const tap = try f.model.device.buffer(16 * c.hidden * 2, 0);
    defer tap.deinit();
    const ids: [16]u32 = @splat(3);
    const layers = c.layers / 4; // full-attention layers
    const Pass = enum { prompt, verify, decode, partial };
    const Case = struct { on: bool, pass: Pass, len: usize, rows: usize, paired: bool };
    for ([_]Case{
        .{ .on = true, .pass = .prompt, .len = fwd.pair_context - 8, .rows = 8, .paired = true },
        .{ .on = false, .pass = .prompt, .len = fwd.pair_context - 8, .rows = 8, .paired = false }, // unset or 0
        .{ .on = true, .pass = .prompt, .len = fwd.pair_context - 9, .rows = 8, .paired = false }, // short context
        .{ .on = true, .pass = .prompt, .len = fwd.pair_context, .rows = 7, .paired = false }, // short segment
        .{ .on = true, .pass = .verify, .len = fwd.pair_context, .rows = 16, .paired = false },
        .{ .on = true, .pass = .decode, .len = fwd.pair_context, .rows = 1, .paired = false },
        .{ .on = true, .pass = .partial, .len = fwd.pair_context, .rows = 16, .paired = false },
    }) |case| {
        f.model.head_pair = if (case.on) try mtl.Pipeline.init(f.model.device, try mtl.Library.fromSource(f.model.device, "", family.kernels.options()), "qwen35_head_pair", false) else null;
        reset(&f, &caches, null);
        caches[0].len = case.len;
        const seg = [_]fwd.Segment{.{ .cache = &caches[0], .rows = case.rows }};
        switch (case.pass) {
            .prompt => try fwd.run(&f.model, &s, &seg, ids[0..case.rows], false, .last, true, &.{}),
            .verify => try fwd.run(&f.model, &s, &seg, ids[0..case.rows], true, .all, true, &.{}),
            .decode => try fwd.run(&f.model, &s, &seg, ids[0..case.rows], false, .all, true, &.{}),
            .partial => try fwd.runPartial(&f.model, &s, &caches[0], ids[0..case.rows], 2, 7, tap, true),
        }
        try std.testing.expectEqual(@as(usize, 0), f.recorder.unsafe);
        try std.testing.expectEqual(@as(usize, if (case.paired) layers else 0), count(&f, "qwen35_head_pair"));
        try std.testing.expectEqual(@as(usize, if (case.paired) 0 else if (case.pass == .partial) 2 else layers), count(&f, "custom_kernel_qwen35_attn_partial_bfloat16_t_bfloat16_t_bfloat16_t_floatc_int32_t_float_float_float"));
    }
    try std.testing.expect(!fwd.pairs(true, true, fwd.pair_context, 16)); // a paged cache keeps the paged kernel
    try std.testing.expect(fwd.pairs(true, false, fwd.pair_context, 16));
}
