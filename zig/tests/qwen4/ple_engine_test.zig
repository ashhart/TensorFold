//! Production CUDA engine entry points and lane selection run under a recording driver and legacy PLE byte oracle.
const std = @import("std");
const t = std.testing;
const a = t.allocator;
const C = @import("cuda");
const F = @import("qwen4").family;
const L = @import("core").lanes;
const G = F.cuda_gpu.Gpu(C);
const E = F.engine.Engine(G);
const Trace = @import("ple_engine_driver.zig").Trace;
const Projection = @import("core").weight_only_cuda_adapter(@import("core").weight_only, C);
const Loader = struct {
    pub fn load(_: Loader, allocator: std.mem.Allocator, b: *G.Storage, c: *const F.Config, p: *F.Problem) !G {
        const image: [8]u8 align(8) = @splat(1);
        var gpu = try G.load(allocator, b, c, p, .{ .projection = &image, .hc_scalar = &image, .hc = &image, .gdn = &image, .attention = &image, .batch = &image, .ple = &image }, .native);
        errdefer gpu.close() catch unreachable;
        const projection = try Projection.Kernels.loadWithOptions(b.driver, &image, false, .{ .fused_argmax = true });
        gpu.projection.?.module.unload();
        gpu.projection = projection;
        gpu.ple_readahead = false;
        return gpu;
    }
};
const Fixture = struct {
    arena: std.heap.ArenaAllocator,
    tmp: std.testing.TmpDir,
    e: *E,
    saved_context: C.abi.Context,
    pub fn open() !Fixture {
        var arena = std.heap.ArenaAllocator.init(a);
        errdefer arena.deinit();
        const mem = arena.allocator();
        var tmp = t.tmpDir(.{});
        errdefer tmp.cleanup();
        const text = try std.mem.replaceOwned(u8, mem, F.device_fixture.config, "\"max_position_embeddings\": 64", "\"max_position_embeddings\": 16384");
        var p: F.Problem = .{};
        var c = try F.config.parse(a, text, &p);
        defer c.deinit();
        try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = text });
        try F.reader_fixture.writeNonzero(tmp, mem, &c);
        const path = try std.fmt.allocPrint(mem, ".zig-cache/tmp/{s}", .{tmp.sub_path});
        const d = try mem.create(C.Driver);
        d.* = Trace.driver();
        const ctx = try mem.create(C.Context);
        ctx.* = .{ .d = d, .device = 0, .handle = @ptrFromInt(0x6558) };
        const b = try mem.create(G.Storage);
        b.* = .{ .driver = d, .stream = C.Stream.borrowed(d, Trace.stream), .context = ctx };
        const previous = C.launch.currentContext();
        try C.launch.retainSharedOptin(ctx.handle, 48 * 1024);
        errdefer {
            _ = C.launch.releaseSharedOptin(ctx.handle);
            C.launch.setCurrentContext(previous);
        }
        Trace.round(&.{});
        const e = try engine(path, text, b, &p);
        // The dense fixture borrows only the resident-MoE capability; no expert operation reads this marker.
        e.gpu.safetensors_moe = @as(std.meta.Child(@TypeOf(e.gpu.safetensors_moe)), undefined);
        return .{ .arena = arena, .tmp = tmp, .e = e, .saved_context = previous };
    }
    fn engine(path: []const u8, text: []const u8, b: *G.Storage, p: *F.Problem) !*E {
        const e = try a.create(E);
        e.* = .{ .a = a, .backend = b, .o = .{ .capacity = 16384, .window = 16, .prefill_window = 8192, .streams = 2, .budget = std.math.maxInt(u64) } };
        errdefer e.close() catch unreachable;
        e.config_text = try a.dupe(u8, text);
        e.stage = .text;
        e.c = try F.config.parse(a, e.config_text, p);
        e.stage = .config;
        e.reader = try F.reader.Reader.open(a, t.io, path, &e.c, p);
        e.stage = .reader;
        const Placed = F.device_weights.Placed(G.Storage);
        const weight_bytes = try Placed.measure(a, &e.reader, &e.c, p);
        e.plan = try F.native_admission.Plan.make(&e.c, .cuda, weight_bytes, e.o, p);
        e.weights = try Placed.open(a, b, &e.reader, &e.c, weight_bytes, p);
        e.stage = .weights;
        e.model = try F.model.Model(G.Storage).init(a, &e.weights, p);
        e.stage = .model;
        e.gpu = try (Loader{}).load(a, b, &e.c, p);
        e.stage = .gpu;
        e.scratch = try F.arena.Arena(G.Storage).open(b, e.plan.scratch, std.mem.alignForward(u64, e.plan.scratch, 16));
        e.stage = .scratch;
        e.slots = try a.alloc(E.Slot, e.o.streams);
        e.stage = .slots;
        const slot_layout = try F.state_layout.Layout.ofBackend(&e.c, G.kind, e.o.capacity);
        for (e.slots) |*slot| {
            var state = try E.State.openWithLayout(a, b, &e.c, slot_layout, e.o.window, e.plan.state);
            const last = b.allocate(e.plan.last_logits) catch |err| {
                state.deinitDrained();
                return err;
            };
            slot.* = .{ .state = state, .last = last };
            e.created += 1;
        }
        return e;
    }
    fn deinit(f: *Fixture) void {
        const context = f.e.backend.context.?.handle;
        f.e.gpu.safetensors_moe = null;
        f.e.close() catch unreachable;
        std.debug.assert(C.launch.releaseSharedOptin(context));
        C.launch.setCurrentContext(f.saved_context);
        f.tmp.cleanup();
        f.arena.deinit();
        Trace.empty() catch unreachable;
    }
    fn oracle(f: *Fixture, items: []const E.Segment) ![]const []const u8 {
        const mem = f.arena.allocator();
        const expected = try mem.alloc([]const u8, items.len);
        const w = for (f.e.model.layers) |layer| {
            if (layer.ple) |w| break w;
        } else return error.MissingFixturePle;
        const width = f.e.c.ple_dim / w.policy.sizes.len;
        for (items, expected) |item, *out| {
            const values = try mem.alloc(u16, item.tokens.len * f.e.c.ple_dim);
            const sink: F.ple_rows.Staged = .{ .segment = values, .dim = f.e.c.ple_dim, .width = width };
            var p: F.Problem = .{};
            try F.ple_rows.stage(a, &f.e.weights, w.table, w.policy, @intCast(f.e.c.ple_eos), item.state.history(), item.tokens, width, &p, sink, null);
            out.* = std.mem.sliceAsBytes(values);
        }
        return expected;
    }
    fn expectRound(f: *Fixture, items: []const E.Segment) !void {
        Trace.round(try f.oracle(items));
    }
    fn checked(f: *Fixture, counts: []const usize, last_only: bool, fused: bool) !void {
        try t.expect(!Trace.mismatch);
        try t.expectEqual(counts.len, Trace.checked);
        try t.expectEqualSlices(usize, counts, Trace.gdn_rows[0..Trace.gdn_count]);
        try t.expectEqualSlices(usize, counts, Trace.ple_rows[0..Trace.ple_count]);
        for (Trace.gdn_stride[0..Trace.gdn_count]) |stride| try t.expectEqual(if (last_only) @as(u64, 0) else f.e.slots[0].state.layout.state_bytes / 4, stride);
        try t.expectEqual(@as(usize, @intFromBool(fused)), Trace.argmax);
        try t.expectEqual(@as(usize, 0), f.e.gpu.ple_history.count);
        try t.expect(f.e.gpu.ple_history.spill == null);
        try t.expect(!f.e.gpu.last_state_only);
        try t.expect(f.e.healthy());
    }
    fn prefill(f: *Fixture, slot: *E.Slot, tokens: []const u32, head: F.arena.HeadRows) !void {
        const items = [_]E.Segment{.{ .state = &slot.state, .tokens = tokens }};
        try f.expectRound(&items);
        var p: F.Problem = .{};
        try f.e.forwardRowsPrefill(&items, head, true, false, E.NoDraw{}, &p);
        try f.checked(&.{tokens.len}, tokens.len > 1, false);
        try t.expect(slot.state.last_only_run);
        try f.e.keep(slot, tokens.len);
    }
};

fn prompt(out: []u32) void {
    for (out, 0..) |*v, i| v.* = @intCast(1 + (i * 7 + i / 13) % 31);
}

test "Qwen4 PLE prefill engine: CUDA wide and last-only paths at 129, 256, 2048 and 8192 resume real prefixes" {
    const saved = C.copy_source.current();
    defer C.copy_source.setCurrent(saved);
    var f = try Fixture.open();
    defer f.deinit();
    const slot = try f.e.lease();
    var tokens: [8192]u32 = undefined;
    prompt(&tokens);
    try f.prefill(slot, tokens[0..13], .none);
    var snap = try F.snapshot.Snapshot(G.Storage).open(a, &slot.state, @splat(7), std.math.maxInt(u64));
    defer snap.close() catch unreachable;
    try snap.capture(&slot.state, @splat(7));
    for ([_]usize{ 129, 256, 2048, 8192 }, 0..) |count, i| {
        try slot.state.reset();
        try snap.restore(&slot.state, @splat(7));
        try t.expectEqualSlices(u32, tokens[0..13], slot.state.history());
        try f.prefill(slot, tokens[0..count], if (i % 2 == 0) .none else .last);
        try t.expectEqual(13 + count, slot.state.pos);
        try t.expectEqualSlices(u32, tokens[0..count], slot.state.history()[13..]);
    }
}

const Drawer = struct {
    rows: usize = 128,
    output: G.Storage.Buffer,
    pub fn draw(_: *Drawer, _: E.Tensor, _: usize, _: []const u64, _: ?L.Sampling, _: []const u32) !void {
        return error.UnexpectedMaterializedDraw;
    }
    pub fn read(d: *Drawer, offset: usize, out: []u32) !void {
        try d.output.download(offset, std.mem.sliceAsBytes(out));
    }
};
const Adapter = F.lanes_adapter.Adapter(E, Drawer, L);

test "Qwen4 PLE prefill engine: lane request and cache cuts retain wide dispatch and independent greedy segments" {
    const saved = C.copy_source.current();
    defer C.copy_source.setCurrent(saved);
    var f = try Fixture.open();
    defer f.deinit();
    const e = f.e;
    const output = try e.backend.allocate(128 * 4);
    defer e.backend.release(output);
    var drawer: Drawer = .{ .output = output };
    var adapter = try Adapter.init(a, e, &drawer);
    defer adapter.deinitDrained();
    var tokens: [2446]u32 = undefined;
    prompt(&tokens);
    var stream = try L.Stream.init(a, .{ .id = "cut", .prompt = &tokens, .max_new = 8, .drafts = false, .chunks = &.{ 13, 398 } });
    defer stream.deinit(a);
    stream.reuse.marks = &.{142};
    const be = adapter.backend();
    const lane = try adapter.acquire(&stream);
    for ([_]usize{ 13, 129, 256, 2048 }, 0..) |count, i| {
        const at = lane.filled;
        const items = [_]E.Segment{.{ .state = &lane.slot.?.state, .tokens = tokens[at..][0..count] }};
        try f.expectRound(&items);
        const done = try be.vtable.prefill_step.?(be.ptr, &stream, 0);
        try t.expectEqual(i == 3, done);
        try f.checked(&.{count}, true, false);
        try t.expectEqual(at + count, lane.filled);
    }
    var other = try L.Stream.init(a, .{ .id = "other", .prompt = &.{ 31, 2, 17, 5, 11 }, .max_new = 8, .drafts = false });
    defer other.deinit(a);
    const right = try adapter.acquire(&other);
    const other_items = [_]E.Segment{.{ .state = &right.slot.?.state, .tokens = other.prompt() }};
    try f.expectRound(&other_items);
    try be.prefill(&other);
    try f.checked(&.{5}, true, false);
    var p: F.Problem = .{};
    const items = [_]E.Segment{ .{ .state = &lane.slot.?.state, .tokens = &.{ 3, 5 } }, .{ .state = &right.slot.?.state, .tokens = &.{ 7, 2, 11 } } };
    try f.expectRound(&items);
    try e.forwardGreedy(&items, output, 0, &p);
    try f.checked(&.{ 2, 3 }, false, true);
    try e.keep(lane.slot.?, 1);
    try e.keep(right.slot.?, 0);
    const windows = [_]L.backend.Window{
        .{ .stream = &stream, .pending = 3, .held = 0, .tokens = &.{5}, .parents = null, .positions = &.{ 2448, 2449 } },
        .{ .stream = &other, .pending = 7, .held = 0, .tokens = &.{ 2, 11 }, .parents = null, .positions = &.{ 6, 7, 8 } },
    };
    try f.expectRound(&items);
    var picks: [5]u32 = @splat(0);
    var drafts: [3]u32 = @splat(0);
    var verified = [_]L.backend.Verified{ .{ .sampled = picks[0..2], .drafts = drafts[0..1] }, .{ .sampled = picks[2..], .drafts = drafts[1..] } };
    try be.verify(&windows, &verified);
    try f.checked(&.{ 2, 3 }, false, true);
    try t.expectEqualSlices(u32, &.{ 3, 3, 3, 3, 3 }, &picks);
    try e.keep(lane.slot.?, 2);
    try e.keep(right.slot.?, 3);
    be.release(&stream);
    be.release(&other);
}
