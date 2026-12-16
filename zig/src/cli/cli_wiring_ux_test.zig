//! Integration tests for interactive picker, refusal hints, admitted fit defaults, and effective accounting.
const std = @import("std");
const auto_serve_defaults = @import("auto_serve_defaults");
const catalog = @import("catalog.zig");
const cli = @import("cli.zig");
const cli_hints = @import("cli_hints.zig");
const core = @import("core");
const fit_recommend = @import("fit_recommend.zig");
const fit_recommend_cmd = @import("fit_recommend_cmd.zig");
const interactive_picker = @import("interactive_picker.zig");
const run_cmd = @import("run_cmd.zig");
const sys = @import("sys");

fn metalMachine(chip_name: []const u8, total_gib: u64, limit_gib: u64) sys.machine.Machine {
    var m: sys.machine.Machine = .{
        .backend = .metal,
        .gpus = 1,
        .memory = total_gib * sys.machine.gib,
        .gpu_limit = limit_gib * sys.machine.gib,
        .unified = true,
        .bandwidth = 546_000_000_000,
    };
    m.setChip(chip_name);
    return m;
}

fn cudaMachine(vram_gib: u64) sys.machine.Machine {
    var m: sys.machine.Machine = .{
        .backend = .cuda,
        .gpus = 1,
        .memory = 64 * sys.machine.gib,
        .gpu_limit = vram_gib * sys.machine.gib,
        .bandwidth = 1_008_000_000_000,
    };
    m.setChip("RTX 4090");
    return m;
}

fn cpuMachine(ram_gib: u64) sys.machine.Machine {
    var m: sys.machine.Machine = .{
        .backend = .none,
        .gpus = 0,
        .memory = ram_gib * sys.machine.gib,
        .gpu_limit = 0,
    };
    m.setChip("Host CPU");
    return m;
}

test "interactive_picker: TTY guard requires both streams and pickForLiveTty takes precomputed cache with zero env" {
    try std.testing.expect(interactive_picker.shouldActivate(true, true, false));
    try std.testing.expect(!interactive_picker.shouldActivate(false, true, false));
    try std.testing.expect(!interactive_picker.shouldActivate(true, false, false));
    try std.testing.expect(!interactive_picker.shouldActivate(false, false, false));
    try std.testing.expect(!interactive_picker.shouldActivate(true, true, true));

    // Non-TTY call proves pickForLiveTty takes precomputed cached_repos with zero env map and returns null.
    const mc = metalMachine("Apple M4 Max", 64, 48);
    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();
    if (!interactive_picker.isInteractiveTty(std.testing.io)) {
        const res = try interactive_picker.pickForLiveTty(std.testing.allocator, std.testing.io, &out.writer, &mc, &.{});
        try std.testing.expect(res == null);
    }
}

test "interactive_picker: Enter default, cached badge, numeric select, intent switch, recovery, and cancel" {
    const a = std.testing.allocator;
    const mc = metalMachine("Apple M4 Max", 64, 48);
    const hw = fit_recommend_cmd.hardwareProfileFromMachine(&mc);
    const cached = [_][]const u8{"TensorFold/Qwen3.8-27B-MLX-4bit"};

    {
        var in: std.Io.Reader = .fixed("\n");
        var out: std.Io.Writer.Allocating = .init(a);
        defer out.deinit();
        const picked = try interactive_picker.runPrompt(a, hw, &cached, .coding, &in, &out.writer);
        switch (picked) {
            .selected => |rec| try std.testing.expect(rec.fits),
            .cancelled => return error.TestUnexpectedResult,
        }
        try std.testing.expect(std.mem.indexOf(u8, out.written(), "TensorFold Quick Pick") != null);
        try std.testing.expect(std.mem.indexOf(u8, out.written(), "[cached]") != null);
    }

    {
        var in: std.Io.Reader = .fixed("fast\n99\n1\n");
        var out: std.Io.Writer.Allocating = .init(a);
        defer out.deinit();
        const picked = try interactive_picker.runPrompt(a, hw, &.{}, .coding, &in, &out.writer);
        switch (picked) {
            .selected => |rec| try std.testing.expect(rec.fits),
            .cancelled => return error.TestUnexpectedResult,
        }
        try std.testing.expect(std.mem.indexOf(u8, out.written(), "intent: fast") != null);
        try std.testing.expect(std.mem.indexOf(u8, out.written(), "out of range") != null);
    }

    {
        var in_q: std.Io.Reader = .fixed("q\n");
        var out: std.Io.Writer.Allocating = .init(a);
        defer out.deinit();
        try std.testing.expect((try interactive_picker.runPrompt(a, hw, &.{}, .coding, &in_q, &out.writer)) == .cancelled);

        var in_eof: std.Io.Reader = .fixed("");
        out.clearRetainingCapacity();
        try std.testing.expect((try interactive_picker.runPrompt(a, hw, &.{}, .coding, &in_eof, &out.writer)) == .cancelled);
    }
}

test "run_cmd: interactive picker callback controls selection and clean cancellation" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;

    const PickerState = struct {
        reply: ?[]const u8,
        called: usize = 0,
        launched: usize = 0,
        last_target: []const u8 = "",

        fn pick(ctx: ?*anyopaque, _: std.mem.Allocator, _: std.Io, _: *std.Io.Writer, _: ?*const std.process.Environ.Map) !?[]const u8 {
            const self: *@This() = @ptrCast(@alignCast(ctx.?));
            self.called += 1;
            return self.reply;
        }

        fn pullOk(_: ?*anyopaque, _: std.mem.Allocator, _: std.Io, _: *std.Io.Writer, _: *std.Io.Writer, _: ?*const std.process.Environ.Map, _: ?[]const u8, _: []const u8) !u8 {
            return 0;
        }

        fn execCapture(ctx: ?*anyopaque, argv: []const []const u8) !u8 {
            const self: *@This() = @ptrCast(@alignCast(ctx.?));
            self.launched += 1;
            if (argv.len >= 3) self.last_target = argv[2];
            return 0;
        }
    };

    const entries = [_]catalog.Entry{
        .{ .title = "Demo-27B", .format = "MLX 4-bit", .repo = "Org/Demo-27B", .download = 16 * sys.machine.gib, .metal = true, .cuda = true, .recipe = "docs/recipes/demo.md" },
    };

    var st_cancel: PickerState = .{ .reply = null };
    var out: std.Io.Writer.Allocating = .init(a);
    var err_out: std.Io.Writer.Allocating = .init(a);
    const rc_cancel = try run_cmd.runWithDeps(a, io, &out.writer, &err_out.writer, null, &.{}, .{
        .entries = &entries,
        .machine = metalMachine("Apple M4 Max", 64, 48),
        .exe = "tensorfold-native",
        .is_windows = false,
        .picker_ctx = &st_cancel,
        .picker_fn = PickerState.pick,
        .exec_ctx = &st_cancel,
        .exec_fn = PickerState.execCapture,
    });
    try std.testing.expectEqual(@as(u8, 0), rc_cancel);
    try std.testing.expectEqual(@as(usize, 1), st_cancel.called);
    try std.testing.expectEqual(@as(usize, 0), st_cancel.launched);

    var st_pick: PickerState = .{ .reply = "Org/Demo-27B" };
    out.clearRetainingCapacity();
    err_out.clearRetainingCapacity();
    const rc_pick = try run_cmd.runWithDeps(a, io, &out.writer, &err_out.writer, null, &.{"--serve"}, .{
        .entries = &entries,
        .machine = metalMachine("Apple M4 Max", 64, 48),
        .exe = "tensorfold-native",
        .is_windows = false,
        .picker_ctx = &st_pick,
        .picker_fn = PickerState.pick,
        .pull_fn = PickerState.pullOk,
        .exec_ctx = &st_pick,
        .exec_fn = PickerState.execCapture,
    });
    try std.testing.expectEqual(@as(u8, 0), rc_pick);
    try std.testing.expectEqual(@as(usize, 1), st_pick.called);
    try std.testing.expectEqual(@as(usize, 1), st_pick.launched);
    try std.testing.expect(std.mem.indexOf(u8, st_pick.last_target, "Org/Demo-27B") != null);
}

test "run_cmd and cli_hints: actionable refusal hints appear on non-JSON refusals and fit receipts" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;

    var out: std.Io.Writer.Allocating = .init(a);
    var err_out: std.Io.Writer.Allocating = .init(a);
    const rc = try run_cmd.runWithDeps(a, io, &out.writer, &err_out.writer, null, &.{ "lfm2.5", "--serve", "--dry-run" }, .{
        .machine = cudaMachine(13),
        .exe = "tensorfold-native",
    });
    try std.testing.expectEqual(@as(u8, 2), rc);
    try std.testing.expect(std.mem.indexOf(u8, err_out.written(), "exceeding this machine's") != null);
    try std.testing.expect(std.mem.indexOf(u8, err_out.written(), "Next:") != null);

    err_out.clearRetainingCapacity();
    const rc_json = try run_cmd.runWithDeps(a, io, &out.writer, &err_out.writer, null, &.{ "lfm2.5", "--serve", "--dry-run", "--json" }, .{
        .machine = cudaMachine(13),
        .exe = "tensorfold-native",
    });
    try std.testing.expectEqual(@as(u8, 2), rc_json);
    try std.testing.expect(std.mem.indexOf(u8, err_out.written(), "Next:") == null);

    const mc = metalMachine("Apple M4 Max", 64, 48);
    const ctx = cli_hints.contextFromMachine(&mc, "Org/TooBig", 65536);

    err_out.clearRetainingCapacity();
    try std.testing.expect(try cli_hints.writeForError(a, &err_out.writer, error.OutOfMemory, ctx));
    try std.testing.expect(std.mem.indexOf(u8, err_out.written(), "Next:") != null);

    err_out.clearRetainingCapacity();
    try std.testing.expect(!(try cli_hints.writeForMessage(a, &err_out.writer, "benign status text", ctx)));

    const empty_id: core.fit_receipt.Identity = .{ .checkpoint = @splat(0), .format = "mlx", .family = "", .backend = "metal", .architecture = "minicpm5_moe" };
    const fit_req: core.fit_request.FitRequest = .{};

    err_out.clearRetainingCapacity();
    const ok_r: core.fit_receipt.Receipt = .{ .reason = .fits, .identity = empty_id, .request = fit_req };
    try std.testing.expect(!(try cli_hints.writeForFitReceipt(a, &err_out.writer, ok_r, ctx)));

    err_out.clearRetainingCapacity();
    const arch_r: core.fit_receipt.Receipt = .{ .reason = .unsupported_architecture, .detail = "no registered family serves model_type minicpm5_moe", .identity = empty_id, .request = fit_req };
    try std.testing.expect(try cli_hints.writeForFitReceipt(a, &err_out.writer, arch_r, ctx));
    try std.testing.expect(std.mem.indexOf(u8, err_out.written(), "minicpm5_moe") != null);

    err_out.clearRetainingCapacity();
    const oom_r: core.fit_receipt.Receipt = .{ .reason = .fixed_constraint, .detail = "shortfall", .identity = empty_id, .request = fit_req };
    try std.testing.expect(try cli_hints.writeForFitReceipt(a, &err_out.writer, oom_r, ctx));
    try std.testing.expect(std.mem.indexOf(u8, err_out.written(), "--context") != null);
}

test "fit --defaults enforces backend and topology admission and rejects unsupported explicit models" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    // CPU machine with 64 GiB RAM must refuse Metal/CUDA-only lfm2.5-24b with exit 1 and fits:false.
    const cpu_mc = cpuMachine(64);
    var out: std.Io.Writer.Allocating = .init(a);
    var err_out: std.Io.Writer.Allocating = .init(a);
    const rc_cpu = try fit_recommend_cmd.runWithMachine(a, &out.writer, &err_out.writer, &.{ "--defaults", "lfm2.5-24b", "--json" }, &cpu_mc);
    try std.testing.expectEqual(@as(u8, 1), rc_cpu);
    const cpu_doc = try std.json.parseFromSlice(std.json.Value, a, out.written(), .{});
    try std.testing.expect(!cpu_doc.value.object.get("fits").?.bool);
    try std.testing.expect(!cpu_doc.value.object.get("admitted").?.bool);
    try std.testing.expectEqualStrings("unsupported_backend", cpu_doc.value.object.get("fit_tier").?.string);

    // Single-node 256 GiB Metal must refuse 2-node glm-5.3-flash-mlx as cluster_required.
    const big_mac = metalMachine("Apple M3 Ultra", 256, 224);
    out.clearRetainingCapacity();
    err_out.clearRetainingCapacity();
    const rc_cluster = try fit_recommend_cmd.runWithMachine(a, &out.writer, &err_out.writer, &.{ "--defaults", "glm-5.3-flash-mlx", "--json" }, &big_mac);
    try std.testing.expectEqual(@as(u8, 1), rc_cluster);
    const cl_doc = try std.json.parseFromSlice(std.json.Value, a, out.written(), .{});
    try std.testing.expect(!cl_doc.value.object.get("fits").?.bool);
    try std.testing.expectEqualStrings("cluster_required", cl_doc.value.object.get("fit_tier").?.string);

    // Multi-rank CUDA policy refusal on single-rank MLX Flash Next 4-bit (device_count = 2).
    const two_gpu_cuda: fit_recommend.HardwareProfile = .{
        .name = "2x RTX PRO 6000",
        .backend = .cuda,
        .total_mem_bytes = 192 * fit_recommend.GiB,
        .avail_mem_bytes = 192 * fit_recommend.GiB,
        .bandwidth_gbps = 1792,
        .device_count = 2,
    };
    out.clearRetainingCapacity();
    err_out.clearRetainingCapacity();
    const rc_rank = try fit_recommend_cmd.runWithHardware(a, &out.writer, &err_out.writer, &.{ "--defaults", "qwen3.8-flash-next-4bit", "--json" }, two_gpu_cuda);
    try std.testing.expectEqual(@as(u8, 1), rc_rank);
    const rk_doc = try std.json.parseFromSlice(std.json.Value, a, out.written(), .{});
    try std.testing.expect(!rk_doc.value.object.get("fits").?.bool);
    try std.testing.expectEqualStrings("unsupported_hardware", rk_doc.value.object.get("fit_tier").?.string);
}

test "fit --defaults preserves Flash Next Metal 12 GiB workspace floor and HIP effective state" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    // 96 GiB total / 80 GiB limit Metal (~78 GiB usable) cannot fit Flash Next 4-bit with its 12 GiB workspace.
    const tight_mac = metalMachine("Apple M4 Max", 96, 80);
    var out: std.Io.Writer.Allocating = .init(a);
    var err_out: std.Io.Writer.Allocating = .init(a);
    const rc_tight = try fit_recommend_cmd.runWithMachine(a, &out.writer, &err_out.writer, &.{ "--defaults", "qwen3.8-flash-next-4bit", "--json" }, &tight_mac);
    try std.testing.expectEqual(@as(u8, 1), rc_tight);
    const tight_doc = try std.json.parseFromSlice(std.json.Value, a, out.written(), .{});
    try std.testing.expect(!tight_doc.value.object.get("fits").?.bool);

    // 128 GiB total / 108 GiB limit Metal fits Flash Next 4-bit and accounts for >= 12 GiB workspace.
    const big_mac = metalMachine("Apple M4 Max", 128, 108);
    out.clearRetainingCapacity();
    err_out.clearRetainingCapacity();
    const rc_big = try fit_recommend_cmd.runWithMachine(a, &out.writer, &err_out.writer, &.{ "--defaults", "qwen3.8-flash-next-4bit", "--json" }, &big_mac);
    try std.testing.expectEqual(@as(u8, 0), rc_big);
    const big_doc = try std.json.parseFromSlice(std.json.Value, a, out.written(), .{});
    try std.testing.expect(big_doc.value.object.get("fits").?.bool);
    const fp_bytes: u64 = @intCast(big_doc.value.object.get("memory").?.object.get("estimated_footprint_bytes").?.integer);
    try std.testing.expect(fp_bytes >= 78_705_274_060 + 12 * fit_recommend.GiB);

    // HIP effective stream fixed bytes floor is retained for Nemotron 3.5.
    const hip_hw: fit_recommend.HardwareProfile = .{
        .name = "MI300X",
        .backend = .hip,
        .total_mem_bytes = 64 * fit_recommend.GiB,
        .avail_mem_bytes = 64 * fit_recommend.GiB,
        .bandwidth_gbps = 1200,
    };
    const nem = blk: {
        for (fit_recommend.default_catalog) |c| if (std.mem.eql(u8, c.id, "nemotron-3.5-30b-mtp")) break :blk c;
        unreachable;
    };
    switch (fit_recommend_cmd.serveDefaultsForCandidate(hip_hw, nem, .{})) {
        .admitted => |plan| {
            try std.testing.expect(plan.fits);
            try std.testing.expect(plan.per_stream_bytes >= 288 * fit_recommend.MiB);
        },
        .refused => return error.TestUnexpectedResult,
    }
}

test "fit_recommend_cmd and cli.dispatch: live --recommend and --defaults JSON, prose, and error paths" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    const mc = metalMachine("Apple M4 Max", 64, 48);

    var out: std.Io.Writer.Allocating = .init(a);
    var err_out: std.Io.Writer.Allocating = .init(a);
    const rc_rec = try fit_recommend_cmd.runWithMachine(a, &out.writer, &err_out.writer, &.{ "--recommend", "--intent", "fast", "--json" }, &mc);
    try std.testing.expectEqual(@as(u8, 0), rc_rec);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "\"recommendations\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "\"intent\":\"fast\"") != null);

    out.clearRetainingCapacity();
    err_out.clearRetainingCapacity();
    const rc_def = try fit_recommend_cmd.runWithMachine(a, &out.writer, &err_out.writer, &.{ "--defaults", "qwen3.8-27b-dflash2", "--context", "16384", "--parallel", "2", "--json" }, &mc);
    try std.testing.expectEqual(@as(u8, 0), rc_def);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "\"context\":16384") != null);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "\"parallel\":2") != null);

    out.clearRetainingCapacity();
    err_out.clearRetainingCapacity();
    const rc_help = try fit_recommend_cmd.runWithMachine(a, &out.writer, &err_out.writer, &.{ "--defaults", "--help" }, &mc);
    try std.testing.expectEqual(@as(u8, 0), rc_help);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "tensorfold fit --defaults") != null);

    out.clearRetainingCapacity();
    err_out.clearRetainingCapacity();
    const rc_bad = try fit_recommend_cmd.runWithMachine(a, &out.writer, &err_out.writer, &.{ "--defaults", "unknown-model-xyz" }, &mc);
    try std.testing.expectEqual(@as(u8, 2), rc_bad);

    var env: std.process.Environ.Map = .init(a);
    out.clearRetainingCapacity();
    err_out.clearRetainingCapacity();
    const rc_dispatch = try cli.dispatch(a, a, io, &out.writer, &err_out.writer, &env, &.{ "fit", "--recommend", "--json" });
    try std.testing.expect(rc_dispatch == 0 or rc_dispatch == 1);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "\"recommendations\"") != null);

    out.clearRetainingCapacity();
    err_out.clearRetainingCapacity();
    const rc_dispatch_def = try cli.dispatch(a, a, io, &out.writer, &err_out.writer, &env, &.{ "fit", "--defaults", "--json" });
    try std.testing.expect(rc_dispatch_def == 0 or rc_dispatch_def == 1);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "\"exactness\"") != null);
}

test {
    _ = auto_serve_defaults;
    _ = fit_recommend;
    _ = @import("refusal_hints_test.zig");
    _ = @import("fit_recommend_test.zig");
}
