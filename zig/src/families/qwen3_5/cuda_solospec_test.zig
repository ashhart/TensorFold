//! Host mock CUDA launch, Round.build mask patching, drafter selector, and exhaustive OOM tests for SoloSpec.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const E = @import("cuda_engine.zig");
const Round = @import("cuda_round.zig");
const Solospec = @import("cuda_solospec.zig");
const DrafterOpen = @import("cuda_drafter_open.zig");
const ss = core.solospec;
const t = std.testing;

const MockLaunch = struct {
    func: cuda.abi.Function,
    grid_x: c_uint,
    grid_y: c_uint,
    p0: u64,
    p1: u64,
    p2: u64,
};

var mock_image: [64]u8 align(16) = @splat(0x55);
var mock_allocs: usize = 0;
var mock_frees: usize = 0;
var mock_fail_alloc_at: ?usize = null;
var mock_next_ptr: u64 = 0x1000_0000;
var mock_launches: [32]MockLaunch = undefined;
var mock_launch_count: usize = 0;
var mock_dtod_copies: usize = 0;
const mock_fn_down: cuda.abi.Function = @ptrFromInt(0x1111_0000);
const mock_fn_up: cuda.abi.Function = @ptrFromInt(0x2222_0000);

fn resetMock() void {
    mock_allocs = 0;
    mock_frees = 0;
    mock_fail_alloc_at = null;
    mock_next_ptr = 0x1000_0000;
    mock_launch_count = 0;
    mock_dtod_copies = 0;
}

fn mockModuleLoad(out: *cuda.abi.Module, _: ?*const anyopaque) callconv(.c) cuda.abi.Result {
    out.* = @ptrFromInt(0x3333_0000);
    return cuda.abi.success;
}
fn mockModuleUnload(_: cuda.abi.Module) callconv(.c) cuda.abi.Result {
    return cuda.abi.success;
}
fn mockModuleGetFn(out: *cuda.abi.Function, _: cuda.abi.Module, name: [*:0]const u8) callconv(.c) cuda.abi.Result {
    const s = std.mem.span(name);
    if (std.mem.eql(u8, s, "qwen35_loop_lora_down")) {
        out.* = mock_fn_down;
        return cuda.abi.success;
    }
    if (std.mem.eql(u8, s, "qwen35_loop_lora_up")) {
        out.* = mock_fn_up;
        return cuda.abi.success;
    }
    return cuda.abi.error_not_ready;
}
fn mockMemAlloc(out: *u64, bytes: usize) callconv(.c) cuda.abi.Result {
    if (mock_fail_alloc_at) |n| if (mock_allocs == n) return cuda.abi.error_not_ready;
    mock_allocs += 1;
    out.* = mock_next_ptr;
    mock_next_ptr += ((bytes + 255) & ~@as(usize, 255)) + 256;
    return cuda.abi.success;
}
fn mockMemFree(_: u64) callconv(.c) cuda.abi.Result {
    mock_frees += 1;
    return cuda.abi.success;
}
fn mockMemcpyHtoD(_: u64, _: ?*const anyopaque, _: usize) callconv(.c) cuda.abi.Result {
    return cuda.abi.success;
}
fn mockMemcpyDtoDAsync(_: u64, _: u64, _: usize, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
    mock_dtod_copies += 1;
    return cuda.abi.success;
}
fn mockStreamSync(_: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
    return cuda.abi.success;
}
fn mockErrName(_: cuda.abi.Result, out: *?[*:0]const u8) callconv(.c) cuda.abi.Result {
    out.* = "MOCK_ERR";
    return cuda.abi.success;
}
fn mockErrStr(_: cuda.abi.Result, out: *?[*:0]const u8) callconv(.c) cuda.abi.Result {
    out.* = "mock failure";
    return cuda.abi.success;
}
fn mockLaunchKernel(
    f: cuda.abi.Function,
    gx: c_uint,
    gy: c_uint,
    _: c_uint,
    _: c_uint,
    _: c_uint,
    _: c_uint,
    _: c_uint,
    _: cuda.abi.Stream,
    params: ?[*]?*anyopaque,
    _: ?[*]?*anyopaque,
) callconv(.c) cuda.abi.Result {
    if (mock_launch_count < mock_launches.len) {
        const p = params.?;
        const p0: *const u64 = @ptrCast(@alignCast(p[0].?));
        const p1: *const u64 = @ptrCast(@alignCast(p[1].?));
        const p2: *const u64 = @ptrCast(@alignCast(p[2].?));
        mock_launches[mock_launch_count] = .{
            .func = f,
            .grid_x = gx,
            .grid_y = gy,
            .p0 = p0.*,
            .p1 = p1.*,
            .p2 = p2.*,
        };
        mock_launch_count += 1;
    }
    return cuda.abi.success;
}

pub fn makeMockDriver() cuda.Driver {
    var api: cuda.abi.Api = undefined;
    api.cuModuleLoadData = mockModuleLoad;
    api.cuModuleUnload = mockModuleUnload;
    api.cuModuleGetFunction = mockModuleGetFn;
    api.cuMemAlloc_v2 = mockMemAlloc;
    api.cuMemFree_v2 = mockMemFree;
    api.cuMemcpyHtoD_v2 = mockMemcpyHtoD;
    api.cuMemcpyDtoDAsync_v2 = mockMemcpyDtoDAsync;
    api.cuStreamSynchronize = mockStreamSync;
    api.cuLaunchKernel = mockLaunchKernel;
    api.cuGetErrorName = mockErrName;
    api.cuGetErrorString = mockErrStr;
    return .{ .lib = undefined, .api = api };
}

pub fn makeTinyGeometry() E.Geometry {
    var g = std.mem.zeroInit(E.Geometry, .{});
    g.hidden = 4;
    g.intermediate = 8;
    g.layers = 2;
    g.vocab = 8;
    g.k_heads = 1;
    g.v_heads = 1;
    g.q_heads = 1;
    g.kv_heads = 1;
    g.eps = 1e-6;
    g.context = 64;
    g.linear[0] = true;
    g.linear[1] = false;
    return g;
}

fn writeSafetensors(dir: std.Io.Dir, io: std.Io, sub: []const u8, header: []const u8, payload: []const u8) !void {
    const f = try dir.createFile(io, sub, .{});
    defer f.close(io);
    var pfx: [8]u8 = undefined;
    std.mem.writeInt(u64, &pfx, header.len, .little);
    try f.writePositionalAll(io, &pfx, 0);
    try f.writePositionalAll(io, header, 8);
    if (payload.len > 0) try f.writePositionalAll(io, payload, 8 + header.len);
}

pub fn writeTinyAdapter(a: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, g: E.Geometry, val_a: f32, val_b: f32) !void {
    const cfg_json =
        \\{"peft_type":"LORA","r":2,"lora_alpha":4,"bias":"none","target_modules":["o_proj","out_proj"]}
    ;
    try dir.writeFile(io, .{ .sub_path = "adapter_config.json", .data = cfg_json });
    const lin_in = g.valueWidth();
    const att_in = g.attnWidth();
    const h = g.hidden;
    const e0a = 2 * lin_in * 4;
    const e0b = e0a + h * 2 * 4;
    const e1a = e0b + 2 * att_in * 4;
    const e1b = e1a + h * 2 * 4;
    const hdr = try std.fmt.allocPrint(
        a,
        "{{\"base_model.model.model.layers.0.linear_attn.out_proj.lora_A.weight\":{{\"dtype\":\"F32\",\"shape\":[2,{d}],\"data_offsets\":[0,{d}]}}," ++
            "\"base_model.model.model.layers.0.linear_attn.out_proj.lora_B.weight\":{{\"dtype\":\"F32\",\"shape\":[{d},2],\"data_offsets\":[{d},{d}]}}," ++
            "\"base_model.model.model.layers.1.self_attn.o_proj.lora_A.weight\":{{\"dtype\":\"F32\",\"shape\":[2,{d}],\"data_offsets\":[{d},{d}]}}," ++
            "\"base_model.model.model.layers.1.self_attn.o_proj.lora_B.weight\":{{\"dtype\":\"F32\",\"shape\":[{d},2],\"data_offsets\":[{d},{d}]}}}}",
        .{ lin_in, e0a, h, e0a, e0b, att_in, e0b, e1a, h, e1a, e1b },
    );
    defer a.free(hdr);
    const payload = try a.alloc(u8, e1b);
    defer a.free(payload);
    var i: usize = 0;
    while (i < e1b) : (i += 4) {
        const is_b = (i >= e0a and i < e0b) or (i >= e1a);
        const bits: u32 = @bitCast(if (is_b) val_b else val_a);
        std.mem.writeInt(u32, payload[i..][0..4], bits, .little);
    }
    try writeSafetensors(dir, io, "adapter_model.safetensors", hdr, payload);
}

const FakeLauncher = struct {
    d: *const cuda.Driver,
    stream: cuda.Stream = .{ .d = undefined, .handle = null },

    pub fn run(self: *const FakeLauncher, f: cuda.Function, grid: [3]usize, block: [3]usize, args: anytype) !void {
        var a: cuda.Args = .{};
        inline for (args) |v| a.add(v);
        const cfg: cuda.Config = .{
            .grid = .{ .x = @intCast(grid[0]), .y = @intCast(grid[1]), .z = @intCast(grid[2]) },
            .block = .{ .x = @intCast(block[0]), .y = @intCast(block[1]), .z = @intCast(block[2]) },
        };
        try cuda.launch.launch(f, cfg, self.stream, &a);
    }
};

test "SoloSpec CUDA: Round.build + patchRoundTables, verify isolation, authorizeKeep, and exhaustive OOM" {
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const g = makeTinyGeometry();
    try writeTinyAdapter(t.allocator, io, tmp.dir, g, 0.25, 0.5);
    const root = try tmp.dir.realPathFileAlloc(io, ".", t.allocator);
    defer t.allocator.free(root);
    const drv = makeMockDriver();
    var eng: E.Engine = undefined;
    eng.d = &drv;
    eng.g = g;
    eng.stream = .{ .d = &drv, .handle = null };
    eng.rollback_capable = false;
    resetMock();
    {
        const st = try Solospec.State.initWithImage(t.allocator, io, &eng, root, &mock_image);
        defer st.deinit();
        var cache: E.Cache = undefined;
        cache.len = 12;
        cache.cap = 64;
        cache.last = .{ .start = 12, .rows = 1, .undo = false };
        cache.state = .{ .d = &drv, .ptr = 0x5000_0000, .len = g.stateBytes(), .borrowed = true };
        cache.before = null;
        // Inactive state dispatches zero LoRA launches.
        const launcher: FakeLauncher = .{ .d = &drv };
        try st.applyLayer(&launcher, 0, .linear_out, 0xA000_0000, g.valueWidth(), 0xB000_0000, g.hidden, 6);
        try t.expectEqual(@as(usize, 0), mock_launch_count);
        // Arm One-Pass, run Round.build, then patchRoundTables installs HybridMask.
        const v_parents = [_]i32{ -1, 0, 0 };
        const mask = try st.armOnePass(&cache, &v_parents, 2, 3);
        const st_buf = try t.allocator.alignedAlloc(u8, .fromByteUnits(@alignOf(Round.Ancestor)), Round.bytes);
        defer t.allocator.free(st_buf);
        @memset(st_buf, 0);
        const parts = [_]E.Part{.{ .cache = &cache, .rows = 6, .parents = null, .undo = true }};
        _ = try Round.build(st_buf, &parts, true);
        _ = try st.patchRoundTables(st_buf, &parts, true);
        const actual_peak = try st.patchRoundTables(st_buf, &parts, true);
        try t.expect(actual_peak > 1);
        const rowpar = std.mem.bytesAsSlice(i32, st_buf[Round.rowpar_at..][0 .. 6 * 4]);
        for (0..6) |r| try t.expectEqual(mask.rows[r].parent, rowpar[r]);
        var registers: [16]f32 = @splat(0);
        var states: [6]f32 = @splat(0);
        for (Round.steps(st_buf)[0..6]) |step| {
            const prior = if (step.read_slot < 0) @as(f32, 0) else registers[@intCast(step.read_slot)];
            const value = prior * 7 + @as(f32, @floatFromInt(step.row + 1));
            registers[@intCast(step.write_slot)] = value;
            states[step.row] = value;
        }
        try t.expectEqual(@as(f32, 10), states[2]);
        const anc = Round.ancestors(st_buf);
        for (0..6) |r| {
            try t.expectEqual(mask.rows[r].bits, anc[r].bits);
            try t.expectEqual(mask.rows[r].depth, anc[r].depth);
            try t.expectEqual(@as(u8, 0), anc[r].chain);
        }
        var seg: @import("cuda_cache.zig").Seg = std.mem.zeroes(@import("cuda_cache.zig").Seg);
        seg.len = 40;
        seg.delta = -3;
        try t.expect(st.stagePositions(st_buf, seg));
        const mpos: []i32 = @alignCast(std.mem.bytesAsSlice(i32, st_buf[Round.mpos_at..][0 .. 3 * Round.max_rows * 4]));
        for (0..6) |r| {
            const want: i32 = 37 + @as(i32, @intCast(mask.rows[r].depth));
            for (0..Round.mrope_axes) |ax| try t.expectEqual(want, mpos[Round.mropeOffset(r, ax)]);
        }
        try t.expect(@popCount(anc[3].bits) - 1 != anc[3].depth);
        // Verify applyLayer shifts pointers strictly past verify rows [0..3).
        const x_base: u64 = 0xA000_0000;
        const o_base: u64 = 0xB000_0000;
        try st.applyLayer(&launcher, 0, .linear_out, x_base, g.valueWidth(), o_base, g.hidden, 6);
        try t.expectEqual(@as(usize, 2), mock_launch_count);
        try t.expectEqual(mock_fn_down, mock_launches[0].func);
        try t.expectEqual(@as(c_uint, 3), mock_launches[0].grid_x);
        try t.expectEqual(x_base + 3 * g.valueWidth() * 2, mock_launches[0].p0);
        try t.expectEqual(mock_fn_up, mock_launches[1].func);
        try t.expectEqual(o_base + 3 * g.hidden * 2, mock_launches[1].p0);
        // RecurrentGuard blocks draft-row commit BEFORE cache.keep runs.
        try t.expectError(error.DraftRowCommitForbidden, st.authorizeKeep(&cache, &.{ 0, 1, 3 }));
        try t.expect(st.guard.active);
        try st.authorizeKeep(&cache, &.{ 0, 1 });
        try t.expect(!st.guard.active);
        try t.expectEqual(@as(usize, 0), st.active_draft_rows);
        const before_last = cache.last;
        eng.rollback_capable = false;
        mock_fail_alloc_at = mock_allocs;
        try t.expectError(error.NotReady, st.prepareTwoPass(&eng, &cache, 1));
        try t.expect(!st.guard.active and st.pending_mask == null and st.active_draft_rows == 0);
        try t.expectEqual(before_last, cache.last);
        try t.expectEqual(@as(usize, 12), cache.len);
        mock_fail_alloc_at = null;
        // 1-row draft backup and rollback restores state via cuMemcpyDtoDAsync when rollback_capable is false.
        _ = try st.armTwoPassDraft(&cache, 1);
        try st.saveSingleRowBackup(&eng, &cache);
        const before_copies = mock_dtod_copies;
        const kept = try st.rollbackCache(&eng, &cache);
        try t.expectEqual(@as(u64, 12), kept);
        try t.expectEqual(@as(usize, 12), cache.len);
        try t.expectEqual(before_copies + 1, mock_dtod_copies);
    }
    try t.expectEqual(mock_allocs, mock_frees);
    // Device allocation failure unwind leaves zero leaked CUDA allocations.
    for (0..2) |fail_idx| {
        resetMock();
        mock_fail_alloc_at = fail_idx;
        try t.expectError(error.NotReady, Solospec.State.initWithImage(t.allocator, io, &eng, root, &mock_image));
        try t.expectEqual(mock_allocs, mock_frees);
    }
    // Exhaustive host OOM loop runs to full completion without leaks.
    var completed = false;
    for (0..512) |fail_at| {
        resetMock();
        var failing = std.testing.FailingAllocator.init(t.allocator, .{ .fail_index = fail_at, .resize_fail_index = 0 });
        if (Solospec.State.initWithImage(failing.allocator(), io, &eng, root, &mock_image)) |st| {
            st.deinit();
            try t.expectEqual(mock_allocs, mock_frees);
            completed = true;
            break;
        } else |err| {
            try t.expectEqual(error.OutOfMemory, err);
            try t.expectEqual(mock_allocs, mock_frees);
        }
    }
    try t.expect(completed);
    // BF16 overflow weight in adapter unwinds all CUDA allocations atomically.
    var tmp_bad = t.tmpDir(.{});
    defer tmp_bad.cleanup();
    const pos_inf_round: f32 = @bitCast(@as(u32, 0x7f7f_ffff));
    try writeTinyAdapter(t.allocator, io, tmp_bad.dir, g, pos_inf_round, 0.5);
    const bad_root = try tmp_bad.dir.realPathFileAlloc(io, ".", t.allocator);
    defer t.allocator.free(bad_root);
    resetMock();
    try t.expectError(error.NonFiniteAdapter, Solospec.State.initWithImage(t.allocator, io, &eng, bad_root, &mock_image));
    try t.expectEqual(mock_allocs, mock_frees);
}

test "SoloSpec CUDA selector: real mixed-marker directories reject ambiguity and propagate OOM" {
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", t.allocator);
    defer t.allocator.free(root);
    for ([_][]const u8{ "solo", "mixed_dflash", "mixed_mtp", "backend_mtp", "indexed_mtp", "broken_index" }) |sub| try tmp.dir.createDir(io, sub, .default_dir);
    const g = makeTinyGeometry();
    for ([_][]const u8{ "solo", "mixed_dflash", "mixed_mtp", "backend_mtp", "indexed_mtp", "broken_index" }) |sub| {
        var sub_dir = try tmp.dir.openDir(io, sub, .{});
        defer sub_dir.close(io);
        try writeTinyAdapter(t.allocator, io, sub_dir, g, 0.1, 0.1);
    }
    try tmp.dir.writeFile(io, .{ .sub_path = "mixed_dflash/config.json", .data = "{\"dflash_config\":{\"num_hidden_layers\":1}}" });
    try writeSafetensors(tmp.dir, io, "mixed_mtp/mtp.safetensors", "{}", "");
    try writeSafetensors(tmp.dir, io, "backend_mtp/mtp-4bit.safetensors", "{}", "");
    try writeSafetensors(tmp.dir, io, "indexed_mtp/model.safetensors", "{\"mtp.fc.weight\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}", &.{ 0, 0, 0, 0 });
    for ([_][]const u8{ "backend_mtp", "indexed_mtp" }) |sub| {
        const p = try std.fs.path.join(t.allocator, &.{ root, sub });
        defer t.allocator.free(p);
        try t.expectError(error.AmbiguousDrafterFormat, DrafterOpen.selectDrafterDirectory(t.allocator, io, p, null));
    }
    try tmp.dir.writeFile(io, .{ .sub_path = "broken_index/model.safetensors.index.json", .data = "{\"weight_map\":{\"mtp.fc.weight\":\"model-missing.safetensors\"}}" });
    const broken = try std.fs.path.join(t.allocator, &.{ root, "broken_index" });
    defer t.allocator.free(broken);
    try t.expectError(error.FileNotFound, DrafterOpen.selectDrafterDirectory(t.allocator, io, broken, null));
    const solo_p = try std.fs.path.join(t.allocator, &.{ root, "solo" });
    defer t.allocator.free(solo_p);
    const df_p = try std.fs.path.join(t.allocator, &.{ root, "mixed_dflash" });
    defer t.allocator.free(df_p);
    const mtp_p = try std.fs.path.join(t.allocator, &.{ root, "mixed_mtp" });
    defer t.allocator.free(mtp_p);
    try t.expectEqual(DrafterOpen.DrafterKind.solospec, try DrafterOpen.selectDrafterDirectory(t.allocator, io, solo_p, null));
    try t.expectError(error.AmbiguousDrafterFormat, DrafterOpen.selectDrafterDirectory(t.allocator, io, df_p, null));
    try t.expectError(error.AmbiguousDrafterFormat, DrafterOpen.selectDrafterDirectory(t.allocator, io, mtp_p, null));
    var sel_completed = false;
    for (0..128) |fail_at| {
        var failing = std.testing.FailingAllocator.init(t.allocator, .{ .fail_index = fail_at, .resize_fail_index = 0 });
        if (DrafterOpen.selectDrafterDirectory(failing.allocator(), io, solo_p, null)) |kind| {
            try t.expectEqual(DrafterOpen.DrafterKind.solospec, kind);
            try t.expect(!failing.has_induced_failure);
            sel_completed = true;
            break;
        } else |err| {
            try t.expectEqual(error.OutOfMemory, err);
        }
    }
    try t.expect(sel_completed);
}

test "SoloSpec CUDA selector: absent adapter preserves legacy MTP fallback on config I/O errors" {
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", t.allocator);
    defer t.allocator.free(root);
    try tmp.dir.createDir(io, "legacy_mtp", .default_dir);
    try tmp.dir.createDir(io, "legacy_mtp/config.json", .default_dir);
    try writeSafetensors(tmp.dir, io, "legacy_mtp/mtp-4bit.safetensors", "{}", "");
    const legacy_mtp = try std.fs.path.join(t.allocator, &.{ root, "legacy_mtp" });
    defer t.allocator.free(legacy_mtp);
    try t.expectEqual(DrafterOpen.DrafterKind.mtp, try DrafterOpen.selectDrafterDirectory(t.allocator, io, legacy_mtp, null));
    try tmp.dir.createDir(io, "legacy_broken_index", .default_dir);
    try tmp.dir.writeFile(io, .{ .sub_path = "legacy_broken_index/model.safetensors.index.json", .data = "{\"weight_map\":{\"mtp.fc.weight\":\"missing.safetensors\"}}" });
    const legacy_broken = try std.fs.path.join(t.allocator, &.{ root, "legacy_broken_index" });
    defer t.allocator.free(legacy_broken);
    try t.expectError(error.UnsupportedDrafterFormat, DrafterOpen.selectDrafterDirectory(t.allocator, io, legacy_broken, null));
}

test {
    _ = @import("cuda_solospec_serving_test.zig");
}

const GraphEngine = struct {
    const Pockets = struct {
        pub fn any(_: @This()) bool {
            return false;
        }
    };
    const Active = struct { active_draft_rows: usize = 0 };
    gpa: std.mem.Allocator,
    stream: cuda.Stream,
    graphs: std.AutoHashMapUnmanaged(u64, cuda.graph.Exec) = .empty,
    solospec: ?*Active,
    learning: ?u8 = null,
    pockets: Pockets = .{},
    lp: ?struct { serial: ?u8 } = null,
    bodies: usize = 0,
    pub fn body(e: *@This(), _: @import("cuda_shapes.zig").Shape) !void {
        e.bodies += 1;
    }
};
var graph_starts: usize = 0;
var graph_replays: usize = 0;
fn graphBegin(_: cuda.abi.Stream, _: cuda.abi.CaptureMode) callconv(.c) cuda.abi.Result {
    graph_starts += 1;
    return cuda.abi.success;
}
fn graphEnd(_: cuda.abi.Stream, out: *cuda.abi.Graph) callconv(.c) cuda.abi.Result {
    out.* = @ptrFromInt(1);
    return cuda.abi.success;
}
fn graphInstantiate(out: *cuda.abi.GraphExec, _: cuda.abi.Graph, _: u64) callconv(.c) cuda.abi.Result {
    out.* = @ptrFromInt(2);
    return cuda.abi.success;
}
fn graphDestroy(_: cuda.abi.Graph) callconv(.c) cuda.abi.Result {
    return cuda.abi.success;
}
fn graphReplay(_: cuda.abi.GraphExec, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
    graph_replays += 1;
    return cuda.abi.success;
}

test "SoloSpec R2: production graph launcher bypasses lookup capture and replay in both transition orders" {
    var driver = makeMockDriver();
    driver.api.cuStreamBeginCapture_v2 = graphBegin;
    driver.api.cuStreamEndCapture = graphEnd;
    driver.api.cuGraphInstantiateWithFlags = graphInstantiate;
    driver.api.cuGraphDestroy = graphDestroy;
    driver.api.cuGraphLaunch = graphReplay;
    const shape = @import("cuda_shapes.zig").Shape.init(8, 1, true, false, 1);
    for ([_]bool{ false, true }) |draft_first| {
        graph_starts = 0;
        graph_replays = 0;
        var active: GraphEngine.Active = .{};
        var e: GraphEngine = .{ .gpa = t.allocator, .stream = .{ .d = &driver, .handle = null }, .solospec = &active };
        defer e.graphs.deinit(t.allocator);
        if (!draft_first) try @import("cuda_shapes.zig").launch(&e, shape);
        const previous_replays = graph_replays;
        active.active_draft_rows = 3;
        try @import("cuda_shapes.zig").launch(&e, shape);
        active.active_draft_rows = 5;
        try @import("cuda_shapes.zig").launch(&e, shape);
        try t.expectEqual(previous_replays, graph_replays);
        try t.expectEqual(@as(u32, @intFromBool(!draft_first)), e.graphs.count());
        active.active_draft_rows = 0;
        try @import("cuda_shapes.zig").launch(&e, shape);
        try t.expectEqual(@as(usize, 1), graph_starts);
        try t.expectEqual(1 + @as(usize, @intFromBool(!draft_first)), graph_replays);
    }
}
