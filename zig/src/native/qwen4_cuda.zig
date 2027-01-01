//! Dense Qwen4 uses native embedded images and one stable CUDA context through its shared lane host.
const std = @import("std");
const C = @import("cuda");
const Api = @import("engine_api");
const L = @import("lanes");
const F = @import("qwen4").family;
const G = F.cuda_gpu.Gpu(C);
const B = G.Storage;
const P = struct {
    const Self = @This();
    pub const Engine = F.engine.Engine(G);
    pub const Vision = if (@hasDecl(@import("core"), "qwen_vl")) @import("qwen4_cuda_vision.zig").Vision else void;
    pub fn visionBytes(_: *Self, a: std.mem.Allocator, io: std.Io, dir: []const u8, hidden: usize, slots: usize, vo: Api.VisionOpen, prob: *F.Problem) !u64 {
        return Vision.planBytes(a, io, dir, hidden, slots, vo, prob);
    }
    pub fn openVision(p: *Self, a: std.mem.Allocator, io: std.Io, dir: []const u8, hidden: usize, slots: usize, vo: Api.VisionOpen, prob: *F.Problem) !*Vision {
        return Vision.open(a, io, &p.storage, dir, hidden, slots, vo, prob);
    }
    pub const Drawer = F.cuda_draw.Drawer(C, L, B);
    pub const DSpark = @import("qwen4_dspark16.zig");
    pub const DraftKernels = F.cuda_dflash2_kernels.Kernels(C);
    pub fn draftKernelBytes() usize {
        return F.cuda_dflash2_kernels.device_bytes;
    }
    a: std.mem.Allocator,
    driver: C.Driver,
    context: C.Context,
    storage: B,
    wants_vision: bool,
    device: u32 = 0,
    pub fn open(a: std.mem.Allocator, _: std.Io, o: Api.Open) !*Self {
        const p = try a.create(Self);
        errdefer a.destroy(p);
        p.a = a;
        p.wants_vision = o.vision != null;
        const device = try @import("sys").environment.device(o.device, @import("sys").environment.rawText("TF_CUDA_DEVICE"));
        p.driver = try C.Driver.open();
        errdefer p.driver.close();
        const ordinal = std.math.cast(c_int, device) orelse return error.Qwen4Device;
        p.device = std.math.cast(u32, device) orelse return error.Qwen4Device;
        try @import("cuda_schedule.zig").apply(&p.driver, ordinal); // TF_CUDA_SCHED, before the context starts
        p.context = try C.Context.init(&p.driver, ordinal);
        errdefer p.context.deinit();
        const stream = try C.Stream.init(&p.driver, true);
        p.storage = .{ .driver = &p.driver, .context = &p.context, .stream = stream };
        return p;
    }
    const JS = @import("qwen35").joint_schema;
    const schema = @import("core").joint_schema;
    fn limits(cap: usize) JS.plan.Bounds {
        return .{ .rows = @min(cap, 16384), .questions = 64, .options = 1024, .piece = F.native_admission.serving_window };
    }
    pub fn decisionBytes(a: std.mem.Allocator, io: std.Io, o: Api.Open, cap: usize, uses_tfp6: bool) !u64 {
        const path = try std.fs.path.join(a, &.{ o.dir, "joint_head_config.json" });
        defer a.free(path);
        std.Io.Dir.cwd().access(io, path, .{}) catch |err| return if (err == error.FileNotFound and o.vision == null) 0 else err;
        if (o.drafts or o.lanes != 1) return error.Clef2NeedsOneLaneWithoutDrafts;
        if (o.vision != null and uses_tfp6) return error.Clef2VisionRequiresBf16;
        var why: schema.Problem = .{};
        var hd = try schema.load.open(a, io, o.dir, &why);
        defer hd.close(io);
        var arena = std.heap.ArenaAllocator.init(a);
        defer arena.deinit();
        const cfg = hd.weights.cfg;
        if (cfg.hidden_size != 2048 or cfg.width != 1024 or cfg.heads != 16 or cfg.layers != 4 or cfg.routing_layers != 2 or cfg.feedforward != 4096) return error.UnknownDecisionShape;
        const extra: u64 = try Precision.admission(cap, uses_tfp6, C.kernels.built_sm, @import("builtin").os.tag == .linux);
        return (try schema.device.bytes(arena.allocator(), &hd.weights)) + JS.plan.bytes(cfg, limits(cap), 1) + extra;
    }

    const Precision = @import("clef_precision.zig").Precision;
    const Ranks = @import("clef_ranks.zig").Ranks;
    const Joint = struct {
        precision: ?Precision = null,
        /// `--tp 2|4`: rank 0 sends each record's ids before its forward; the others replay them (followDecisions).
        ranks: ?*Ranks = null,
        record: Engine.Tensor = undefined,
        head: *JS.Head,
        stream: C.Stream,
        fn from(ctx: *anyopaque) *Joint {
            return @ptrCast(@alignCast(ctx));
        }
        fn begin(ctx: *anyopaque, spec: *const L.readout.Spec, ids: []const u32, vision: ?Engine.State.Vision, rows_out: *?*const Engine.Tensor) anyerror!*anyopaque {
            const j = from(ctx);
            if (vision) |frame| {
                if (j.ranks != null) return error.Clef2VisionRequiresSingleRank;
                const v = if (j.precision) |*prec| prec else return error.Clef2VisionRequiresBf16;
                try v.runVision(ids, frame);
            } else if (j.precision) |*v| {
                if (j.ranks) |r| {
                    if (r.rank != 0) return error.Clef2FollowerServesNoRecords;
                    if (v.rows != 0) return error.BusyClefPrecision;
                    if (ids.len == 0 or ids.len > 8192) return error.ClefRecordRefused;
                    r.send(ids) catch |err| return r.fail("sending a record's ids", err);
                }
                v.run(ids) catch |err| {
                    // A refusal meets every rank at one exchange and keeps them up; any other failure ends them all.
                    if (j.ranks) |r| if (err != error.ClefRecordRefused) return r.fail("a decision", err);
                    return err;
                };
                // An abort releases a stuck exchange early: a record that ends while the ranks go down is no decision.
                if (j.ranks) |r| if (r.ending()) return error.Clef2RanksEnding;
            }
            errdefer if (j.precision) |*v| v.release();
            const state = try JS.state.open(j.head, .{ .question_spans = spec.question_spans, .question_types = spec.question_types, .option_spans = spec.option_spans, .option_question = spec.option_question, .prompt = ids }, j.stream);
            if (j.precision) |*v| {
                const width = j.head.cfg.hidden_size;
                const bytes = ids.len * width * @sizeOf(u16);
                j.record = .{
                    .buffer = .{ .d = j.head.d, .ptr = v.rows, .len = bytes, .borrowed = true },
                    .offset = 0,
                    .rows = ids.len,
                    .width = width,
                    .kind = .bf16,
                    .allocation_bytes = bytes,
                };
                rows_out.* = &j.record;
            }
            return @ptrCast(state);
        }
        fn consume(ctx: *anyopaque, st: *anyopaque, t: Engine.Tensor, start: usize, n: usize) anyerror!void {
            const j = from(ctx);
            if (t.rows != n or t.width != j.head.cfg.hidden_size or t.kind != .bf16) return error.InvalidDecisionRows;
            try JS.consume(j.head, @ptrCast(@alignCast(st)), t.buffer.ptr + t.offset, start, n, j.stream);
        }
        fn finish(ctx: *anyopaque, st: *anyopaque, out: []u16) anyerror!void {
            const j = from(ctx);
            try JS.finish(j.head, @ptrCast(@alignCast(st)), out, j.stream);
        }
        fn release(ctx: *anyopaque, st: *anyopaque) void {
            const j = from(ctx);
            C.completion.drain(j.head.d, j.stream, "Clef-2 readout drain");
            if (j.precision) |*v| v.release();
            JS.state.close(j.head, @ptrCast(@alignCast(st)));
        }
        fn deinit(ctx: *anyopaque) void {
            const j = from(ctx);
            if (j.ranks) |r| r.close();
            if (j.precision) |*v| v.deinit();
            const a = j.head.gpa;
            j.head.deinit();
            a.destroy(j);
        }
    };
    pub fn attachDecision(p: *Self, a: std.mem.Allocator, io: std.Io, o: Api.Open, e: *Engine, adapter: anytype, uses_tfp6: bool) !void {
        const dir = o.dir;
        var why: schema.Problem = .{};
        var hd = try schema.load.open(a, io, dir, &why);
        defer hd.close(io);
        if (e.model.head.params.format != .bf16 or e.c.hidden != hd.weights.cfg.hidden_size or e.c.vocab != 248320) return error.Clef2IncompatibleBackbone;
        var precision: ?Precision = null;
        var ranks: ?*Ranks = null;
        try Precision.validateRoute(uses_tfp6, e.gpu.tfp6 != null, e.reader.stats.routed.isBf16());
        if (o.tp > 1 and uses_tfp6) return error.Clef2RanksNeedBf16Experts;
        errdefer if (ranks) |r| r.close();
        errdefer if (precision) |*v| v.deinit();
        if (!uses_tfp6) {
            const bin = try std.process.executableDirPathAlloc(io, a);
            defer a.free(bin);
            const path = try std.fs.path.join(a, &.{ bin, "libclef_cuda.so" });
            defer a.free(path);
            precision = try Precision.init(path, e, .{ .rank = o.rank, .world = o.tp });
            // each rank has bound its whole checkpoint before the ranks meet
            if (o.tp > 1) {
                const mine = try @import("clef_ranks.zig").identity(a, io, dir, schema.load.weights_file, path, try precision.?.environment(), precision.?.fast, o.tp);
                ranks = try Ranks.open(a, &p.driver, .{ .rank = o.rank, .world = o.tp, .master = o.master, .master_port = o.master_port, .device = p.device }, mine);
            }
        }
        errdefer if (precision) |*v| v.deinit();
        if (p.wants_vision) {
            if (ranks != null) return error.Clef2VisionRequiresSingleRank;
            const v = if (precision) |*prec| prec else return error.Clef2VisionRequiresBf16;
            try v.bindVision();
        }
        if (ranks) |r| try precision.?.split(r.rank, r.world, &Ranks.gather, r);
        const j = try a.create(Joint);
        errdefer a.destroy(j);
        var w = try JS.weights.Weights.upload(a, &p.driver, &hd.file, &hd.weights);
        errdefer w.deinit();
        const b = limits(e.o.capacity);
        j.* = .{ .stream = p.storage.stream, .head = try JS.Head.init(a, &p.driver, w, b, e.model.head.weight.ptr, e.c.vocab) };
        j.head.row_major = true;
        j.precision = precision;
        j.ranks = ranks;
        if (j.precision != null) {
            if (ranks) |r| {
                if (r.rank == 0) std.log.info("Clef-2 BF16 full-record CUDA, split over {d} ranks", .{r.world}) else std.log.info("Clef-2 BF16 full-record CUDA, rank {d} of {d} replaying rank 0's records", .{ r.rank, r.world });
            } else std.log.info("Clef-2 BF16 full-record CUDA", .{});
        }
        adapter.joint = .{ .ptr = j, .info = .{ .vision = p.wants_vision, .max_rows = @intCast(b.rows), .max_questions = @intCast(b.questions), .max_options = @intCast(b.options) }, .lends_rows = j.precision != null, .open = Joint.begin, .consume = Joint.consume, .finish = Joint.finish, .close = Joint.release, .deinit = Joint.deinit };
    }
    /// The ranks past 0 of `--tp 2|4`: each record rank 0 sends runs through this rank's share until rank 0 stops.
    pub fn followDecisions(joint: *anyopaque) !void {
        const j = Joint.from(joint);
        const r = j.ranks orelse return error.Clef2NotSplit;
        const v = if (j.precision) |*x| x else return error.Clef2NotSplit;
        while (r.next() catch |err| return r.fail("reading rank 0's next record", err)) |ids| {
            // Only a refusal (every rank alike, at the same exchange) is skipped; any other failure ends every rank.
            v.run(ids) catch |err| {
                if (err != error.ClefRecordRefused) return r.fail("a decision", err);
                std.log.warn("Clef-2 rank {d}: a record of {d} tokens refused, as on every rank", .{ r.rank, ids.len });
                continue;
            };
            v.release();
        }
    }
    pub fn defaultContext(a: std.mem.Allocator, io: std.Io, dir: []const u8, c: *const F.Config) usize {
        if (c.experts > 0) {
            if (@hasDecl(G, "usesTfp6") and G.usesTfp6(a, io, dir)) return F.serve_context.tfp6_cuda_default;
            if (F.safetensors_moe.matches(a, io, dir, "qwen4_moe")) return F.serve_context.tfp6_cuda_default;
        }
        return c.context;
    }
    pub fn room(p: *Self, a: std.mem.Allocator, io: std.Io) !u64 {
        return p.roomForPle(a, io, false);
    }
    pub fn roomForPle(p: *Self, a: std.mem.Allocator, io: std.Io, has_ple: bool) !u64 {
        var arena: std.heap.ArenaAllocator = .init(a);
        defer arena.deinit();
        var why: []const u8 = "";
        const pool = try @import("cuda_family_memory.zig").pool(arena.allocator(), io, &p.context, &why) orelse return error.Qwen4MemoryBudget;
        const caps = try pleCaps(has_ple);
        return F.native_admission.roomAfterPleCaps(pool.room(C.usage(false).device), caps, has_ple, if (has_ple) try p.sharedPool() else false);
    }
    pub fn sharedPool(p: *Self) !bool {
        return try p.context.attribute(.integrated) != 0;
    }
    pub fn pinnedRoom(_: *Self, a: std.mem.Allocator, io: std.Io) !u64 {
        return hostRoom(a, io);
    }
    pub fn pinnedRoomForPle(_: *Self, a: std.mem.Allocator, io: std.Io, has_ple: bool) !u64 {
        return F.native_admission.roomAfterPleCaps(try hostRoom(a, io), try pleCaps(has_ple), has_ple, true);
    }
    fn pleCaps(has_ple: bool) !F.native_admission.PleCaps {
        if (!has_ple) return .{};
        return .{
            .mapped = @intCast((try F.ple_bound.capFromEnv()) orelse 0),
            .staging = @intCast(try F.cuda_ple_rows.stagingBytes()),
        };
    }
    pub fn pleAdmission(a: std.mem.Allocator, io: std.Io, o: Api.Open, c: *const F.Config, problem: *F.Problem) !void {
        if (c.ple_count == 0) return;
        if (try pleBoundRefusal(a, io, o, c)) |why| return problem.reject(why);
        const staging_bytes = try F.cuda_ple_rows.stagingLimit(c.ple_dim, problem);
        const staging: u64 = @intCast(staging_bytes);
        const mapped: u64 = @intCast((try F.ple_bound.capFromEnv()) orelse 0);
        const caps: F.native_admission.PleCaps = .{ .mapped = mapped, .staging = staging };
        const available = hostRoom(a, io) catch return problem.reject("Qwen4 PLE host-memory admission: available host memory cannot be measured");
        if (try pleHostRefusal(a, caps, available)) |why| {
            defer a.free(why);
            return problem.reject(why);
        }
    }
    pub fn hostRoom(a: std.mem.Allocator, io: std.Io) !u64 {
        const memory = @import("cuda_memory.zig");
        const host = memory.hostMemory(a, io) orelse return error.Qwen4PinnedBudgetUnavailable;
        const reserve = try memory.reserveBytes(@import("sys").environment.rawText("TENSORFOLD_MEMORY_RESERVE_GIB"), host.total, true);
        return host.available -| reserve;
    }
    const Loader = struct {
        pub fn load(_: @This(), a: std.mem.Allocator, b: *B, c: *const F.Config, problem: *F.Problem) !G {
            const images: G.Images = .{ .projection = C.kernels.qwen4_projection, .hc_scalar = C.kernels.qwen4_hc, .hc = C.kernels.flashnext_hc, .gdn = C.kernels.qwen4_gdn, .attention = C.kernels.flashnext_attn, .batch = C.kernels.flashnext_batch, .ple = C.kernels.qwen4_ple };
            var g = try F.ple_bound.loadBounded(G, a, try F.ple_bound.capFromEnv(), G.load, .{ a, b, c, problem, images, .hf });
            // TF_PLE_READAHEAD=0 reads PLE rows unadvised; the startup check refuses text other than 0 or 1
            g.ple_readahead = @import("sys").environment.read(bool, "TF_PLE_READAHEAD", true) catch true;
            if (F.profile.requested()) |every| g.profile = .{ .every = every };
            return g;
        }
    };
    pub fn loader(_: *Self) Loader {
        return .{};
    }
    pub fn drawer(p: *Self, _: std.mem.Allocator, vocab: usize, rows: usize, streams: usize) !Drawer {
        return Drawer.load(&p.storage, vocab, rows, streams, C.kernels.sample, C.kernels.torch_argmax);
    }
    /// --drafter's DFlash2 kernels on the engine's stream; Inkling's images lend top-16 and tiled multi-row bf16 dots.
    pub fn draftKernels(p: *Self, a: std.mem.Allocator) !*DraftKernels {
        return DraftKernels.load(a, &p.storage, .{ .draft = C.kernels.qwen4_dflash2, .topk = C.kernels.inkling2_dflash2, .rows = C.kernels.inkling2_rows });
    }
    pub fn healthy(p: *const Self) bool {
        return p.storage.healthy() and p.context.healthy();
    }
    pub fn close(p: *Self) !void {
        try p.storage.drain();
        p.storage.stream.deinit();
        p.context.deinit();
        p.driver.close();
        const a = p.a;
        a.destroy(p);
    }
};
pub const Native = F.native_host.Host(P, Api, L);
pub fn open(a: std.mem.Allocator, gpa: std.mem.Allocator, io: std.Io, o: Api.Open, problem: *[]const u8) !?Api.Opened {
    const settings = @import("sys").environment;
    if (try settings.refusal(a, settings.Process{}, .{ .cuda = true, .slide = o.slide, .device = o.device, .segments = o.segments })) |why| {
        problem.* = why;
        return null;
    }
    if (try F.ssd_sparse_state.liveRefusalProcess(a)) |why| {
        problem.* = why;
        return null;
    }
    if (try o.slideRefusal(a, "CUDA")) |why| {
        problem.* = why;
        return null;
    }
    var base = o;
    if (o.vision != null and P.Vision != void) {
        const config = try std.fs.path.join(gpa, &.{ o.dir, "joint_head_config.json" });
        defer gpa.free(config);
        std.Io.Dir.cwd().access(io, config, .{}) catch {
            problem.* = "Qwen4 CUDA: --vision requires a Clef-2 BF16 decision checkpoint";
            return null;
        };
        base.vision = null;
    }
    if (F.native_host.refusal(base)) |why| {
        problem.* = why;
        return null;
    }
    if (F.ple_populate.refusal()) |why| {
        problem.* = why;
        return null;
    }
    if (F.exl3_checkpoint.matches(gpa, io, o.dir, o.model_type) and !try settings.read(bool, "TF_QWEN4_CUDA_EXL3", false)) {
        problem.* = "Qwen4 EXL3 on CUDA is opt-in pending full reference logit parity: set TF_QWEN4_CUDA_EXL3=1";
        return null;
    }
    if (!C.kernels.available) {
        problem.* = "Qwen4 CUDA requires the embedded native kernel images";
        return null;
    }
    if (settings.rawText("TENSORFOLD_CUDA_KERNELS")) |v| if (v.len > 0 and !std.mem.eql(u8, v, "native")) {
        problem.* = "Qwen4 uses embedded native images: unset TENSORFOLD_CUDA_KERNELS or set native";
        return null;
    };
    var p: F.Problem = .{};
    return Native.open(gpa, io, o, &p) catch |err| {
        problem.* = try std.fmt.allocPrint(a, "Qwen4 CUDA refused {s}: {s}{s}", .{ if (p.name().len > 0) p.name() else "native load", @errorName(err), p.fit_hint[0..p.fit_hint_len] });
        return null;
    };
}

/// Rejects an incompatible mapped PLE cap after reading the model config but before opening weights or a device.
fn pleBoundRefusal(a: std.mem.Allocator, io: std.Io, o: Api.Open, c: *const F.Config) !?[]const u8 {
    const cap = F.ple_bound.capFromEnv() catch return "TF_QWEN4_PLE_HOST_MIB: a whole MiB count from 0 to 1048576";
    if (c.ple_count == 0) return null;
    if (cap == null) return null;
    if (@import("builtin").os.tag != .linux) return "TF_QWEN4_PLE_HOST_MIB: Qwen4 releases capped PLE pages on Linux only; unset it";
    if (try F.reader.Reader.lazyMaps()) return "TF_QWEN4_PLE_HOST_MIB: TF_QWEN4_LAZY_MAPS=1 already reads PLE rows unmapped; unset one";
    if (F.exl3_checkpoint.matches(a, io, o.dir, o.model_type)) return "TF_QWEN4_PLE_HOST_MIB: EXL3 n-gram tables are decoded from mapped codes; unset it";
    return null;
}

fn pleHostRefusal(a: std.mem.Allocator, caps: F.native_admission.PleCaps, available: u64) !?[]const u8 {
    if (F.native_admission.pleCapsFit(available, caps, true)) return null;
    return try std.fmt.allocPrint(a, "Qwen4 PLE host-memory admission: mapped cap={d} B (TF_QWEN4_PLE_HOST_MIB) plus staging cap={d} B (TF_QWEN4_PLE_STAGING_BYTES) need {d} B; host has {d} B available", .{ caps.mapped, caps.staging, caps.total(), available });
}

test "Qwen4 PLE host admission: combined cap boundary and named refusal" {
    const a = std.testing.allocator;
    const caps: F.native_admission.PleCaps = .{ .mapped = 10, .staging = 2 };
    try std.testing.expect((try pleHostRefusal(a, caps, 12)) == null);
    const why = (try pleHostRefusal(a, caps, 11)).?;
    defer a.free(why);
    try std.testing.expect(std.mem.indexOf(u8, why, "TF_QWEN4_PLE_HOST_MIB") != null);
    try std.testing.expect(std.mem.indexOf(u8, why, "TF_QWEN4_PLE_STAGING_BYTES") != null);
    try std.testing.expect(std.mem.indexOf(u8, why, "mapped cap=10 B") != null);
    try std.testing.expect(std.mem.indexOf(u8, why, "staging cap=2 B") != null);
}

test "Qwen4 PLE populate: CUDA host admission refuses in Native.open before CUDA platform open" {
    const t = std.testing;
    const sys = @import("sys");
    const io = t.io;
    const names = [_][:0]const u8{ "TF_QWEN4_PLE_HOST_MIB", "TF_QWEN4_PLE_STAGING_BYTES", "TF_QWEN4_LAZY_MAPS", "TENSORFOLD_MEMORY_RESERVE_GIB" };
    var saved: [names.len]?[:0]u8 = @splat(null);
    for (names, &saved) |name, *value| {
        if ((sys.environment.Process{}).get(name)) |raw| value.* = try t.allocator.dupeSentinel(u8, raw, 0);
        _ = sys.env.unsetenv(name);
    }
    defer for (names, saved) |name, value| {
        if (value) |raw| {
            _ = sys.env.setenv(name, raw.ptr, 1);
            t.allocator.free(raw);
        } else _ = sys.env.unsetenv(name);
    };
    _ = sys.env.setenv("TF_QWEN4_PLE_HOST_MIB", "1048576", 1);
    _ = sys.env.setenv("TF_QWEN4_PLE_STAGING_BYTES", "4096", 1);
    _ = sys.env.unsetenv("TENSORFOLD_MEMORY_RESERVE_GIB");

    var dir = t.tmpDir(.{});
    defer dir.cleanup();
    try dir.dir.writeFile(io, .{ .sub_path = "config.json", .data = @embedFile("../families/qwen4/fixtures/native-dense.json") });
    const a = t.allocator;
    const path = try dir.dir.realPathFileAlloc(io, ".", a);
    defer a.free(path);
    const request: Api.Open = .{ .dir = path, .model_type = "qwen4" };
    var problem: F.Problem = .{};

    try t.expectError(error.UnsupportedQwen4, Native.open(a, io, request, &problem));
    const expected = if (@import("builtin").os.tag == .linux) "Qwen4 PLE host-memory admission" else "Qwen4 releases capped PLE pages on Linux only";
    try t.expect(std.mem.indexOf(u8, problem.name(), expected) != null);
    if (@import("builtin").os.tag == .linux) {
        try t.expect(std.mem.indexOf(u8, problem.name(), "TF_QWEN4_PLE_HOST_MIB") != null);
    }
}

test "Qwen4 PLE populate: default admission uses portable host counters when the mapped cap is unset" {
    const os = @import("builtin").os.tag;
    if (os != .linux and os != .windows) return error.SkipZigTest;
    const t = std.testing;
    const sys = @import("sys");
    const names = [_][:0]const u8{ "TF_QWEN4_PLE_HOST_MIB", "TF_QWEN4_PLE_STAGING_BYTES", "TF_QWEN4_LAZY_MAPS", "TENSORFOLD_MEMORY_RESERVE_GIB" };
    var saved: [names.len]?[:0]u8 = @splat(null);
    for (names, &saved) |name, *value| {
        if ((sys.environment.Process{}).get(name)) |raw| value.* = try t.allocator.dupeSentinel(u8, raw, 0);
        _ = sys.env.unsetenv(name);
    }
    defer for (names, saved) |name, value| {
        if (value) |raw| {
            _ = sys.env.setenv(name, raw.ptr, 1);
            t.allocator.free(raw);
        } else _ = sys.env.unsetenv(name);
    };
    _ = sys.env.setenv("TF_QWEN4_PLE_STAGING_BYTES", "4096", 1);

    var problem: F.Problem = .{};
    var config = try F.config.parse(t.allocator, @embedFile("../families/qwen4/fixtures/native-dense.json"), &problem);
    defer config.deinit();
    try t.expect(config.ple_count > 0);
    try P.pleAdmission(t.allocator, t.io, .{ .dir = "/unused-qwen4-ple-config", .model_type = "qwen4" }, &config, &problem);
}

test "Qwen4 PLE populate reaches the CUDA engine's GPU type" {
    try std.testing.expect(F.ple_populate.applies(G));
    try std.testing.expect(@hasDecl(P, "pinnedRoom") and @hasDecl(P, "pinnedRoomForPle") and @hasDecl(P, "roomForPle") and @hasDecl(P, "sharedPool") and @hasDecl(P, "pleAdmission"));
    try std.testing.expect(@FieldType(P.Engine, "gpu") == G);
}

test "Qwen4 PLE populate: open refuses invalid values and unservable pairs by name before the checkpoint" {
    const sys = @import("sys");
    const names = [_][:0]const u8{ F.ple_populate.name, "TF_PLE_READAHEAD", "TF_QWEN4_PLE_HOST_MIB" };
    var saved: [names.len]?[:0]u8 = @splat(null);
    for (names, &saved) |n, *s| {
        if ((sys.environment.Process{}).get(n)) |v| s.* = try std.testing.allocator.dupeSentinel(u8, v, 0);
        _ = sys.env.unsetenv(n);
    }
    defer for (names, saved) |n, s| {
        if (s) |v| {
            _ = sys.env.setenv(n, v.ptr, 1);
            std.testing.allocator.free(v);
        } else _ = sys.env.unsetenv(n);
    };
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const req: Api.Open = .{ .dir = "/nonexistent-qwen4-ple-populate", .model_type = "qwen4" };
    const Case = struct { set: []const [2][:0]const u8, want: []const u8 };
    for ([_]Case{
        .{ .set = &.{.{ F.ple_populate.name, "2" }}, .want = F.ple_populate.name },
        .{ .set = &.{ .{ F.ple_populate.name, "1" }, .{ "TF_QWEN4_PLE_HOST_MIB", "2048" } }, .want = "TF_QWEN4_PLE_HOST_MIB's cap" },
        .{ .set = &.{ .{ F.ple_populate.name, "1" }, .{ "TF_PLE_READAHEAD", "0" } }, .want = "needs PLE read-ahead" },
    }) |case| {
        for (names) |n| _ = sys.env.unsetenv(n);
        for (case.set) |kv| _ = sys.env.setenv(kv[0], kv[1].ptr, 1);
        var why: []const u8 = "";
        try std.testing.expect((try open(a, a, std.testing.io, req, &why)) == null);
        try std.testing.expect(std.mem.indexOf(u8, why, F.ple_populate.name) != null);
        try std.testing.expect(std.mem.indexOf(u8, why, case.want) != null);
    }
}

test "slide admission: qwen4_cuda refuses before checkpoint or device access" {
    try @import("slide_open_test.zig").check(open, "CUDA", &.{ "qwen4", "qwen4_text" });
}

test "Qwen4 EXL3 CUDA admission: default off refuses EXL3 and leaves non-EXL3 untouched" {
    const sys = @import("sys");
    const name = "TF_QWEN4_CUDA_EXL3";
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    const before: ?[:0]u8 = if (std.c.getenv(name)) |v| try std.testing.allocator.dupeSentinel(u8, std.mem.span(v), 0) else null;
    defer {
        if (before) |v| {
            _ = sys.env.setenv(name, v.ptr, 1);
            std.testing.allocator.free(v);
        } else _ = sys.env.unsetenv(name);
    }
    var exl3_dir = std.testing.tmpDir(.{});
    defer exl3_dir.cleanup();
    try exl3_dir.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"qwen4_moe\",\"quantization_config\":{\"quant_method\":\"exl3\",\"codebook\":\"mul1\"}}" });
    const exl3_path = try exl3_dir.dir.realPathFileAlloc(io, ".", a);
    var mia_dir = std.testing.tmpDir(.{});
    defer mia_dir.cleanup();
    try mia_dir.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"qwen4_moe\",\"quantization_config\":{\"quant_method\":\"exl3\",\"codebook\":\"mcg\",\"out_scales\":\"always\",\"bits\":3,\"expert_bpw\":2.6667,\"head_bits\":6,\"mtp_quantized\":true}}" });
    const mia_path = try mia_dir.dir.realPathFileAlloc(io, ".", a);
    try std.testing.expect(F.exl3_checkpoint.matches(a, io, mia_path, "qwen4_exp"));

    var bf16_dir = std.testing.tmpDir(.{});
    defer bf16_dir.cleanup();
    try bf16_dir.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"qwen4_moe\"}" });
    const bf16_path = try bf16_dir.dir.realPathFileAlloc(io, ".", a);

    const exl3_open: Api.Open = .{ .dir = exl3_path, .model_type = "qwen4_exp" };
    for ([_]?[:0]const u8{ null, "", "0" }) |raw| {
        if (raw) |v| _ = sys.env.setenv(name, v.ptr, 1) else _ = sys.env.unsetenv(name);
        var why: []const u8 = "";
        try std.testing.expect((try open(a, a, io, exl3_open, &why)) == null);
        try std.testing.expect(std.mem.indexOf(u8, why, "TF_QWEN4_CUDA_EXL3=1") != null);
        var plain_why: []const u8 = "";
        try std.testing.expect((try open(a, a, io, .{ .dir = bf16_path, .model_type = "qwen4" }, &plain_why)) == null);
        try std.testing.expect(std.mem.indexOf(u8, plain_why, "TF_QWEN4_CUDA_EXL3=1") == null);
    }
    _ = sys.env.setenv(name, "2", 1);
    var bad_why: []const u8 = "";
    try std.testing.expect((try open(a, a, io, exl3_open, &bad_why)) == null);
    try std.testing.expect(std.mem.indexOf(u8, bad_why, "TF_QWEN4_CUDA_EXL3") != null);
    try std.testing.expect(std.mem.indexOf(u8, bad_why, "opt-in") == null);

    _ = sys.env.setenv(name, "1", 1);
    var opt_why: []const u8 = "";
    try std.testing.expect((try open(a, a, io, exl3_open, &opt_why)) == null);
    try std.testing.expect(std.mem.indexOf(u8, opt_why, "TF_QWEN4_CUDA_EXL3=1") == null);
}

test "Qwen4 SSD sparse state live boundary refuses 1 and malformed values by name before device open" {
    const sys = @import("sys");
    const name = F.ssd_sparse_state.env_name;
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const before: ?[:0]u8 = if (std.c.getenv(name)) |v| try std.testing.allocator.dupeSentinel(u8, std.mem.span(v), 0) else null;
    defer {
        if (before) |v| {
            _ = sys.env.setenv(name, v.ptr, 1);
            std.testing.allocator.free(v);
        } else _ = sys.env.unsetenv(name);
    }
    const req: Api.Open = .{ .dir = "/nonexistent-qwen4-ssd-sparse", .model_type = "qwen4" };
    for ([_][:0]const u8{ "1", "2", "", "true" }) |raw| {
        _ = sys.env.setenv(name, raw.ptr, 1);
        var why: []const u8 = "";
        try std.testing.expect((try open(a, a, std.testing.io, req, &why)) == null);
        try std.testing.expect(std.mem.indexOf(u8, why, name) != null);
    }
}
