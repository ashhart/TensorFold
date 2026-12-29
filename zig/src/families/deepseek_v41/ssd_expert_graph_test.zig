//! Host contract tests for piecewise CUDA graph capture and replay across SSD routed-expert evictions.
const std = @import("std");
const t = std.testing;
const core = @import("core");
const exl3 = core.exl3_layout;
const cuda = @import("cuda");
const calls = @import("block_calls.zig");
const pk = @import("pack.zig");
const plan = @import("plan.zig");
const names = @import("names.zig");
const graphs = @import("graphs.zig");
const ssd_pack = @import("ssd_expert_pack.zig");
const ssd_rt = @import("ssd_expert_runtime.zig");
const ssd_graph = @import("ssd_expert_graph.zig");

fn fillPattern(buf: []u8, seed: usize) void {
    for (buf, 0..) |*b, i| b.* = @truncate(seed * 41 +% i * 17 +% (i / 19));
}

fn writeSyntheticExl3(a: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, words: []const [3]u32) !void {
    const proj_names = [_][]const u8{ "w1", "w2", "w3" };
    var specs: std.ArrayList(pk.Spec) = .empty;
    defer {
        for (specs.items) |s| {
            a.free(s.name);
            a.free(s.shape);
        }
        specs.deinit(a);
    }
    var sizes: std.ArrayList(usize) = .empty;
    defer sizes.deinit(a);
    for ([_]u32{ 0, 1 }) |layer| {
        for (words, 0..) |w3, e| {
            for (proj_names, 0..) |pn, pi| {
                const w = w3[pi];
                const tr_nm = try std.fmt.allocPrint(a, "model.layers.{d}.ffn.experts.{d}.{s}.trellis", .{ layer, e, pn });
                errdefer a.free(tr_nm);
                try specs.append(a, .{ .name = tr_nm, .dtype = "I16", .shape = try a.dupe(usize, &.{ 16, 16, w }) });
                try sizes.append(a, 16 * 16 * w * 2);
                const suh_nm = try std.fmt.allocPrint(a, "model.layers.{d}.ffn.experts.{d}.{s}.suh", .{ layer, e, pn });
                errdefer a.free(suh_nm);
                try specs.append(a, .{ .name = suh_nm, .dtype = "F16", .shape = try a.dupe(usize, &.{256}) });
                try sizes.append(a, 512);
                const svh_nm = try std.fmt.allocPrint(a, "model.layers.{d}.ffn.experts.{d}.{s}.svh", .{ layer, e, pn });
                errdefer a.free(svh_nm);
                try specs.append(a, .{ .name = svh_nm, .dtype = "F16", .shape = try a.dupe(usize, &.{256}) });
                try sizes.append(a, 512);
            }
        }
    }
    const img = try pk.image(a, specs.items);
    defer a.free(img);
    var total: usize = 0;
    for (sizes.items) |sz| total += sz;
    var at = img.len - total;
    for (sizes.items, 0..) |sz, idx| {
        fillPattern(img[at .. at + sz], idx + 1);
        at += sz;
    }
    try dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = img });
}

fn buildExl3Plan(a: std.mem.Allocator, words: []const [3]u32) !plan.Plan {
    var arena = std.heap.ArenaAllocator.init(a);
    errdefer arena.deinit();
    const al = arena.allocator();
    const projs = [_]names.ExpertProj{ .w1, .w2, .w3 };
    const layers = try al.alloc(plan.LayerPlan, 2);
    for ([_]u32{ 0, 1 }, layers) |layer_idx, *lp| {
        const block_nm = try std.fmt.allocPrint(al, "model.layers.{d}", .{layer_idx});
        var ex_plans: [3]plan.ExpertsPlan = undefined;
        for (projs, 0..) |proj, pi| {
            const parts = try al.alloc(exl3.Part, words.len);
            const prefixes = try al.alloc([]const u8, words.len);
            for (words, 0..) |w3, e| {
                const g: exl3.Group = .{ .k_tiles = 16, .n_tiles = 16, .words = w3[pi] };
                parts[e] = try g.part(proj.split(), 0, 1);
                var nb: [128]u8 = undefined;
                prefixes[e] = try al.dupe(u8, try names.expertName(block_nm, @intCast(e), proj, &nb));
            }
            ex_plans[pi] = .{ .proj = proj, .form = .{ .exl3 = .{ .parts = parts, .prefixes = prefixes, .layout = try exl3.Layout.of(al, parts) } } };
        }
        lp.* = .{ .index = layer_idx, .prefix = block_nm, .mode = .swa, .groups = &.{}, .natives = &.{}, .experts = ex_plans, .gate_up_mismatch = 0 };
    }
    return .{ .arena = arena, .rank = 0, .world = 1, .layers = layers, .top = &.{}, .head = null, .dspark = null, .leftovers = &.{} };
}

fn writeSyntheticMxfp4(a: std.mem.Allocator, io: std.Io, dir: std.Io.Dir) !void {
    const D: usize = 64;
    const I: usize = 64;
    const proj_names = [_][]const u8{ "w1", "w2", "w3" };
    var specs: std.ArrayList(pk.Spec) = .empty;
    defer {
        for (specs.items) |s| {
            a.free(s.name);
            a.free(s.shape);
        }
        specs.deinit(a);
    }
    var sizes: std.ArrayList(usize) = .empty;
    defer sizes.deinit(a);
    for ([_]u32{ 0, 1 }) |layer| {
        for (0..6) |e| {
            for (proj_names) |pn| {
                const w_nm = try std.fmt.allocPrint(a, "model.layers.{d}.ffn.experts.{d}.{s}.weight", .{ layer, e, pn });
                errdefer a.free(w_nm);
                try specs.append(a, .{ .name = w_nm, .dtype = "U8", .shape = try a.dupe(usize, &.{ I, D / 2 }) });
                try sizes.append(a, I * (D / 2));
                const s_nm = try std.fmt.allocPrint(a, "model.layers.{d}.ffn.experts.{d}.{s}.scale", .{ layer, e, pn });
                errdefer a.free(s_nm);
                try specs.append(a, .{ .name = s_nm, .dtype = "U8", .shape = try a.dupe(usize, &.{ I, D / 32 }) });
                try sizes.append(a, I * (D / 32));
            }
        }
    }
    const img = try pk.image(a, specs.items);
    defer a.free(img);
    var total: usize = 0;
    for (sizes.items) |sz| total += sz;
    var at = img.len - total;
    for (sizes.items, 0..) |sz, idx| {
        fillPattern(img[at .. at + sz], idx + 201);
        at += sz;
    }
    try dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = img });
}

fn buildMxfp4Plan(a: std.mem.Allocator) !plan.Plan {
    var arena = std.heap.ArenaAllocator.init(a);
    errdefer arena.deinit();
    const al = arena.allocator();
    const projs = [_]names.ExpertProj{ .w1, .w2, .w3 };
    const layers = try al.alloc(plan.LayerPlan, 2);
    for ([_]u32{ 0, 1 }, layers) |layer_idx, *lp| {
        const block_nm = try std.fmt.allocPrint(al, "model.layers.{d}", .{layer_idx});
        var ex_plans: [3]plan.ExpertsPlan = undefined;
        for (projs, 0..) |proj, pi| {
            ex_plans[pi] = .{ .proj = proj, .form = .{ .mxfp4 = .{ .count = 6, .ids = .{ .lo = 0, .len = 6 }, .n = 64, .k = 64, .rows = .{ .lo = 0, .len = 64 }, .cols = .{ .lo = 0, .len = 64 } } } };
        }
        lp.* = .{ .index = layer_idx, .prefix = block_nm, .mode = .swa, .groups = &.{}, .natives = &.{}, .experts = ex_plans, .gate_up_mismatch = 0 };
    }
    return .{ .arena = arena, .rank = 0, .world = 1, .layers = layers, .top = &.{}, .head = null, .dspark = null, .leftovers = &.{} };
}

const SinkTable = struct {
    tables: [2][3][6]u64 = std.mem.zeroes([2][3][6]u64),
    uploads: u64 = 0,

    pub fn uploadLayer(self: *SinkTable, ckpt_layer: u32, tables: [3][]const u64) !void {
        const li: usize = @intCast(ckpt_layer);
        for (0..3) |p| {
            if (tables[p].len == 0) continue;
            @memcpy(self.tables[li][p][0..tables[p].len], tables[p]);
        }
        self.uploads += 1;
    }
};

const MockBackend = struct {
    pub const Exec = usize;

    rt: *ssd_rt.Runtime,
    sink: *SinkTable,
    routed_by_layer: [2][]const i32 = .{ &.{}, &.{} },
    next_id: usize = 1,
    live_execs: usize = 0,
    capturing: bool = false,
    fail_on_capture_seg: ?usize = null,
    capture_seg_counter: usize = 0,
    glue_calls_during_capture: usize = 0,
    trace_ops: std.ArrayList(i32) = .empty,
    gpa: std.mem.Allocator,

    pub fn deinit(self: *MockBackend) void {
        self.trace_ops.deinit(self.gpa);
    }

    pub fn beginCapture(self: *MockBackend, _: cuda.Stream) !void {
        try t.expect(!self.capturing);
        self.capturing = true;
    }

    pub fn abortCapture(self: *MockBackend, _: cuda.Stream) void {
        self.capturing = false;
    }

    pub fn runSegment(self: *MockBackend, _: usize, _: bool, seg_calls: []const calls.Call, _: bool) !void {
        try t.expect(self.capturing);
        for (seg_calls) |*c| {
            if (ssd_graph.isSsdBoundary(c)) self.glue_calls_during_capture += 1;
        }
        const idx = self.capture_seg_counter;
        self.capture_seg_counter += 1;
        if (self.fail_on_capture_seg) |bad| {
            if (idx == bad) return error.SimulatedCaptureFailure;
        }
    }

    pub fn endAndInstantiate(self: *MockBackend, _: cuda.Stream) !Exec {
        try t.expect(self.capturing);
        self.capturing = false;
        const id = self.next_id;
        self.next_id += 1;
        self.live_execs += 1;
        return id;
    }

    pub fn launchExec(self: *MockBackend, ex: Exec, _: cuda.Stream) !void {
        try t.expect(!self.capturing);
        try self.trace_ops.append(self.gpa, @intCast(ex));
    }

    pub fn runGlue(self: *MockBackend, c: *const calls.Call) !void {
        try t.expect(!self.capturing);
        const L: u32 = @intCast(c.args[0].arg.i);
        try self.trace_ops.append(self.gpa, -@as(i32, @intCast(L + 1)));
        _ = try self.rt.ensureLayer(L, self.routed_by_layer[@intCast(L)], self.sink);
    }

    pub fn freeExec(self: *MockBackend, _: Exec) void {
        self.live_execs -= 1;
    }

    pub fn waitStream(_: *MockBackend, _: cuda.Stream) !void {}
};

fn dummyStream() cuda.Stream {
    return .{ .d = undefined, .handle = null };
}

fn eagerNoop(_: *anyopaque, _: cuda.Stream) anyerror!void {}

fn makeProgram(a: std.mem.Allocator, glue_name: []const u8) ![]calls.Call {
    const arg0 = try a.dupe(calls.Named, &.{.{ .arg = .{ .i = 0 } }});
    const arg1 = try a.dupe(calls.Named, &.{.{ .arg = .{ .i = 1 } }});
    return a.dupe(calls.Call, &.{
        .{ .triton = false, .name = "attn_L0", .args = &.{} },
        .{ .triton = false, .name = "route_L0", .args = &.{} },
        .{ .triton = false, .name = glue_name, .glue = true, .args = arg0 },
        .{ .triton = false, .name = "moe_L0", .args = &.{} },
        .{ .triton = false, .name = "attn_L1", .args = &.{} },
        .{ .triton = false, .name = "route_L1", .args = &.{} },
        .{ .triton = false, .name = glue_name, .glue = true, .args = arg1 },
        .{ .triton = false, .name = "moe_L1", .args = &.{} },
        .{ .triton = false, .name = "lm_head", .args = &.{} },
    });
}

test "dsv41 ssd graph: planSegments splits SSD boundaries and refuses boundary inside open branch" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const prog = try makeProgram(a, "glue.ssd_ensure");
    var p = try ssd_graph.planSegments(t.allocator, prog);
    defer p.deinit();
    try t.expectEqual(@as(usize, 3), p.segments.len);
    try t.expectEqual(@as(usize, 2), p.glues.len);
    try t.expectEqual(ssd_graph.Segment{ .start = 0, .end = 2 }, p.segments[0]);
    try t.expectEqual(@as(usize, 2), p.glues[0]);
    try t.expectEqual(ssd_graph.Segment{ .start = 3, .end = 6 }, p.segments[1]);
    try t.expectEqual(@as(usize, 6), p.glues[1]);
    try t.expectEqual(ssd_graph.Segment{ .start = 7, .end = 9 }, p.segments[2]);

    const bad = [_]calls.Call{
        .{ .triton = false, .name = "branch_open", .fork = true, .args = &.{} },
        .{ .triton = false, .name = "glue.ssd_ensure", .glue = true, .args = &.{} },
        .{ .triton = false, .name = "branch_join", .join = true, .args = &.{} },
    };
    try t.expectError(error.SsdBoundaryInsideBranch, ssd_graph.planSegments(t.allocator, &bad));

    // Combined join + fork closes the prior branch and opens a new one before the SSD boundary.
    const join_then_fork = [_]calls.Call{
        .{ .triton = false, .name = "branch_open", .fork = true, .args = &.{} },
        .{ .triton = false, .name = "branch_handoff", .join = true, .fork = true, .args = &.{} },
        .{ .triton = false, .name = "glue.ssd_ensure", .glue = true, .args = &.{} },
        .{ .triton = false, .name = "branch_close", .join = true, .args = &.{} },
    };
    try t.expectError(error.SsdBoundaryInsideBranch, ssd_graph.planSegments(t.allocator, &join_then_fork));
}

test "dsv41 ssd graph: EXL3 piecewise graph replays across continuous LRU evictions without recapture" {
    const a = t.allocator;
    const io = t.io;
    var tmp_ckpt = t.tmpDir(.{ .iterate = true });
    defer tmp_ckpt.cleanup();
    var tmp_ssd = t.tmpDir(.{ .iterate = true });
    defer tmp_ssd.cleanup();

    const words = [_][3]u32{
        .{ 32, 32, 32 }, .{ 48, 32, 48 }, .{ 32, 48, 32 },
        .{ 48, 48, 32 }, .{ 32, 32, 48 }, .{ 48, 32, 32 },
    };
    try writeSyntheticExl3(a, io, tmp_ckpt.dir, &words);
    const ckpt_dir = try tmp_ckpt.dir.realPathFileAlloc(io, ".", a);
    defer a.free(ckpt_dir);
    var pack = try pk.Pack.open(a, io, ckpt_dir);
    defer pack.deinit();
    var pl = try buildExl3Plan(a, &words);
    defer pl.deinit();
    const built = try ssd_pack.packFromPlan(a, io, &pack, &pl, tmp_ssd.dir);

    var rt = try ssd_rt.Runtime.open(a, io, tmp_ssd.dir, 0, 1, built.stride_bytes * 4, 2, .{});
    defer rt.deinit();
    try rt.validateAgainstPlan(&pl);

    var sink: SinkTable = .{};
    var eng = ssd_graph.EngineFor(MockBackend).init(a, .{ .rt = &rt, .sink = &sink, .gpa = a });
    defer eng.backend.deinit();

    var cache = graphs.Cache.init(a, eng.engine(), .{ .on = true, .max = 4 });
    defer cache.deinit();

    var prog_arena = std.heap.ArenaAllocator.init(a);
    defer prog_arena.deinit();
    const prog = try makeProgram(prog_arena.allocator(), "glue.ssd_ensure");
    eng.current = prog;
    eng.span = .{ 0, prog.len };

    const key: graphs.Key = .{ .rows = 1, .ctx = 0 };
    const steps = [_][2][2]i32{
        .{ .{ 0, 1 }, .{ 2, 3 } },
        .{ .{ 4, 5 }, .{ 0, 1 } },
        .{ .{ 2, 3 }, .{ 4, 5 } },
        .{ .{ 0, 4 }, .{ 1, 5 } },
        .{ .{ 1, 3 }, .{ 0, 2 } },
    };
    var dummy_ctx: u8 = 0;
    for (steps, 0..) |st, step_idx| {
        if (step_idx == 1) {
            // Simulate eviction after capture. Poison the old layer argument to expose stale borrowing.
            @constCast(prog[2].args)[0].arg.i = 1;
            eng.current = try makeProgram(prog_arena.allocator(), "glue.ssd_ensure");
        }
        eng.backend.routed_by_layer = .{ &st[0], &st[1] };
        eng.backend.trace_ops.clearRetainingCapacity();
        const out = try cache.run(key, dummyStream(), 0x1234, .{ .ctx = &dummy_ctx, .run = eagerNoop });
        try t.expectEqual(if (step_idx == 0) cuda.graph_cache.Outcome.captured else cuda.graph_cache.Outcome.replayed, out);
        try t.expectEqualSlices(i32, &.{ 1, -1, 2, -2, 3 }, eng.backend.trace_ops.items);
        for (st[1]) |e| {
            for (0..3) |p| try t.expect(sink.tables[1][p][@intCast(e)] != 0);
        }
        for (0..2) |L| {
            for (0..6) |e| {
                const res = (try rt.cache.gpuSlotOf(.{ .layer = @intCast(L), .expert = @intCast(e) })) != null;
                for (0..3) |p| {
                    if (res) try t.expect(sink.tables[L][p][e] != 0) else try t.expectEqual(@as(u64, 0), sink.tables[L][p][e]);
                }
            }
        }
    }

    try t.expectEqual(@as(u64, 1), cache.stats.captured);
    try t.expectEqual(@as(u64, steps.len - 1), cache.stats.replayed);
    try t.expectEqual(@as(u64, 0), cache.stats.dropped);
    try t.expectEqual(@as(usize, 0), eng.backend.glue_calls_during_capture);
    try t.expect(rt.stats.evictions > 0);
    try rt.releasePinned();
    cache.dropAll();
    try t.expectEqual(@as(usize, 0), eng.backend.live_execs);
}

test "dsv41 ssd graph: MXFP4 piecewise graph replays across evictions and mid-capture fault frees cleanly" {
    const a = t.allocator;
    const io = t.io;
    var tmp_ckpt = t.tmpDir(.{ .iterate = true });
    defer tmp_ckpt.cleanup();
    var tmp_ssd = t.tmpDir(.{ .iterate = true });
    defer tmp_ssd.cleanup();

    try writeSyntheticMxfp4(a, io, tmp_ckpt.dir);
    const ckpt_dir = try tmp_ckpt.dir.realPathFileAlloc(io, ".", a);
    defer a.free(ckpt_dir);
    var pack = try pk.Pack.open(a, io, ckpt_dir);
    defer pack.deinit();
    var pl = try buildMxfp4Plan(a);
    defer pl.deinit();
    const built = try ssd_pack.packFromPlan(a, io, &pack, &pl, tmp_ssd.dir);

    var rt = try ssd_rt.Runtime.open(a, io, tmp_ssd.dir, 0, 1, built.stride_bytes * 4, 2, .{});
    defer rt.deinit();
    try rt.validateAgainstPlan(&pl);

    var sink: SinkTable = .{};
    var eng = ssd_graph.EngineFor(MockBackend).init(a, .{ .rt = &rt, .sink = &sink, .gpa = a });
    defer eng.backend.deinit();

    var cache = graphs.Cache.init(a, eng.engine(), .{ .on = true, .max = 4 });
    defer cache.deinit();

    var prog_arena = std.heap.ArenaAllocator.init(a);
    defer prog_arena.deinit();
    const prog = try makeProgram(prog_arena.allocator(), "glue.ssd_ensure_release");
    eng.current = prog;
    eng.span = .{ 0, prog.len };

    eng.backend.fail_on_capture_seg = 1;
    var dummy_ctx: u8 = 0;
    const key: graphs.Key = .{ .rows = 2, .ctx = 0 };
    const out_fail = try cache.run(key, dummyStream(), 0x5678, .{ .ctx = &dummy_ctx, .run = eagerNoop });
    try t.expectEqual(cuda.graph_cache.Outcome.eager, out_fail);
    try t.expectEqual(@as(usize, 0), eng.backend.live_execs);
    try t.expect(!eng.backend.capturing);

    var cache2 = graphs.Cache.init(a, eng.engine(), .{ .on = true, .max = 4 });
    defer cache2.deinit();
    eng.backend.fail_on_capture_seg = null;
    eng.backend.capture_seg_counter = 0;

    const steps = [_][2][2]i32{
        .{ .{ 0, 2 }, .{ 3, 5 } },
        .{ .{ 1, 4 }, .{ 0, 2 } },
        .{ .{ 3, 5 }, .{ 1, 4 } },
    };
    for (steps, 0..) |st, idx| {
        eng.backend.routed_by_layer = .{ &st[0], &st[1] };
        const out = try cache2.run(key, dummyStream(), 0x5678, .{ .ctx = &dummy_ctx, .run = eagerNoop });
        try t.expectEqual(if (idx == 0) cuda.graph_cache.Outcome.captured else cuda.graph_cache.Outcome.replayed, out);
        for (st[1]) |e| try t.expect(sink.tables[1][0][@intCast(e)] != 0);
    }
    try t.expectEqual(@as(u64, 1), cache2.stats.captured);
    try t.expectEqual(@as(u64, 2), cache2.stats.replayed);
    try t.expect(rt.stats.evictions > 0);
    try rt.releasePinned();
    cache2.dropAll();
    try t.expectEqual(@as(usize, 0), eng.backend.live_execs);
}
