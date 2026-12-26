//! Nemotron 3.5 Decision on CUDA: an engine that answers decision reads through `decide` and writes no text.
const std = @import("std");
const cuda = @import("cuda");
const api = @import("engine_api");
const nd = @import("nemotron_decision");
const Allocator = std.mem.Allocator;

pub const name = "nemotron_decision";
pub const model_type = "ministral3";
pub const family: api.Family = .{ .model_type = model_type, .formats = &.{ "bf16", "nvfp4", "fp8" } };

/// True if `dir` names the decision architecture, or any ministral3 folder under --slide (refused by name).
pub fn claims(a: Allocator, io: std.Io, o: api.Open) bool {
    if (!std.mem.eql(u8, o.model_type, model_type)) return false;
    if (o.slide) return true;
    const path = std.fs.path.join(a, &.{ o.dir, "config.json" }) catch return false;
    defer a.free(path);
    const text = std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(64 << 20)) catch return false;
    defer a.free(text);
    return std.mem.indexOf(u8, text, "\"" ++ nd.config.architecture ++ "\"") != null;
}

const Engine = struct {
    gpa: Allocator,
    io: std.Io,
    driver: cuda.Driver,
    ctx: cuda.Context,
    cfg: nd.config.Config,
    weights: nd.weights.Weights,
    model: nd.model.Model,
    window: u32,
    mutex: std.Io.Mutex = .init, // one pass at a time: HTTP threads call decide directly

    fn of(ctx: *anyopaque) *Engine {
        return @ptrCast(@alignCast(ctx));
    }

    fn info(ctx: *anyopaque) api.Info {
        return .{ .name = name, .context_window = of(ctx).window, .thinking_budget = false, .decides = true };
    }

    fn submit(_: *anyopaque, _: api.Id, _: *const api.Request, _: api.Sink) api.SubmitError!void {
        return error.Closed; // the server refuses text requests before they reach a decision engine
    }

    fn cancel(_: *anyopaque, _: api.Id) void {}

    fn status(_: *anyopaque, out: *api.Status, _: []u32) void {
        out.* = .{};
    }

    fn memory(_: *anyopaque, reset_peak: bool) ?api.Memory {
        const u = cuda.usage(reset_peak);
        return .{ .active = u.device, .peak = u.peak };
    }

    /// The trunk read by every branch (empty: each branch is its own read), packed into passes within the window.
    fn decide(ctx: *anyopaque, d: *api.Decision) error{ Failed, Refused }!void {
        const e = of(ctx);
        const a = d.arena orelse return error.Failed;
        if (d.pictures.len > 0) return refuse(d, "this engine reads text only");
        for (d.branches) |b| if (d.trunk.len + b.len > e.window)
            return refuse(d, std.fmt.allocPrint(a, "a decision read exceeds the {d}-token window", .{e.window}) catch return error.Failed);
        // one read is a shared trunk with its branches, or one branch: either fits window and pass limits
        if (d.trunk.len > 0) {
            var total = d.trunk.len;
            for (d.branches) |b| total += b.len;
            if (total > e.window)
                return refuse(d, std.fmt.allocPrint(a, "a shared read of {d} tokens exceeds the {d}-token window", .{ total, e.window }) catch return error.Failed);
        }
        for (d.counts) |n| if (n > nd.model.candidates_most) return refuse(d, "a question has more options than this engine reads at once");
        const out = a.alloc(f32, d.labels.len) catch return error.Failed;
        e.mutex.lockUncancelable(e.io);
        defer e.mutex.unlock(e.io);
        e.ctx.makeCurrent() catch return error.Failed;
        d.read = 0;
        var start: usize = 0;
        var at: usize = 0;
        while (start < d.branches.len) {
            // a shared trunk is one read: its branches go in one pass (the server keeps them within the limits)
            var end = start + 1;
            var used = d.trunk.len + d.branches[start].len;
            var n = d.counts[start];
            while (end < d.branches.len and end - start < nd.model.readouts_most and n + d.counts[end] <= nd.model.candidates_most and
                (d.trunk.len > 0 or used + d.branches[end].len <= e.window)) : (end += 1)
            {
                used += d.branches[end].len;
                n += d.counts[end];
            }
            if (d.trunk.len > 0 and end < d.branches.len) return refuse(d, "a shared read exceeds this engine's readout limits");
            const group: nd.model.Group = .{ .trunk = d.trunk, .branches = d.branches[start..end] };
            e.model.decide(&.{group}, d.counts[start..end], d.labels[at..][0..n], out[at..][0..n]) catch |err| {
                std.log.err("nemotron decision pass failed: {s}", .{@errorName(err)});
                return error.Failed;
            };
            d.read += used;
            start = end;
            at += n;
        }
        for (d.logits, out) |*x, v| x.* = v;
    }

    fn refuse(d: *api.Decision, problem: []const u8) error{Refused} {
        d.problem = problem;
        return error.Refused;
    }

    fn close(ctx: *anyopaque) void {
        const e = of(ctx);
        e.ctx.makeCurrent() catch {};
        e.model.deinit();
        e.weights.deinit(e.gpa);
        e.ctx.deinit();
        e.driver.close();
        e.gpa.destroy(e);
    }

    const vtable: api.Engine.VTable = .{ .info = info, .submit = submit, .cancel = cancel, .status = status, .memory = memory, .decide = decide };
};

/// BF16 refuses `--precision`; ModelOpt NVFP4/FP8 accepts omitted or `checkpoint` only.
pub fn precisionRefusal(quantized: bool, precision: @FieldType(api.Open, "precision")) ?[]const u8 {
    if (!quantized) {
        if (precision != null) return "nemotron_decision: the BF16 checkpoint has no precision modes; serve without --precision";
        return null;
    }
    if (precision) |p| if (p != .checkpoint)
        return "nemotron_decision: ModelOpt NVFP4/FP8 checkpoints run checkpoint precision only; omit --precision or use checkpoint";
    return null;
}

pub fn open(a: Allocator, gpa: Allocator, io: std.Io, o: api.Open, problem: *[]const u8) !?api.Opened {
    if (try o.slideRefusal(a, "CUDA")) |why| {
        problem.* = why;
        return null;
    }
    const cfg = try nd.config.Config.load(a, io, o.dir, problem) orelse return null;
    if (precisionRefusal(cfg.quant.quantized(cfg.layers), o.precision)) |why| {
        problem.* = why;
        return null;
    }
    const dec = try nd.config.Decision.load(a, io, o.dir, problem) orelse return null;
    const most = @min(dec.max_input_tokens, cfg.positions);
    const window: u32 = if (o.context) |c| blk: {
        if (c < 1 or c > most) {
            problem.* = try std.fmt.allocPrint(a, "--context {d}: Nemotron Decision reads 1 to {d} tokens a read", .{ c, most });
            return null;
        }
        break :blk @intCast(c);
    } else @intCast(most);
    const e = try gpa.create(Engine);
    errdefer gpa.destroy(e);
    e.* = .{ .gpa = gpa, .io = io, .window = window, .cfg = cfg, .driver = undefined, .ctx = undefined, .weights = undefined, .model = undefined };
    e.driver = cuda.Driver.open() catch |err| {
        problem.* = try std.fmt.allocPrint(a, "no CUDA driver ({s})", .{@errorName(err)});
        gpa.destroy(e);
        return null;
    };
    errdefer e.driver.close();
    try @import("cuda_schedule.zig").apply(&e.driver, 0);
    e.ctx = try cuda.Context.init(&e.driver, 0);
    errdefer e.ctx.deinit();
    try e.ctx.makeCurrent();
    e.weights = try nd.weights.Weights.load(gpa, io, &e.driver, o.dir, &e.cfg);
    errdefer e.weights.deinit(gpa);
    e.model = try nd.model.Model.init(gpa, &e.driver, &e.cfg, &e.weights, window);
    e.model.probe() catch |err| {
        e.model.deinit();
        e.weights.deinit(gpa);
        e.ctx.deinit();
        e.driver.close();
        gpa.destroy(e);
        // no try here: the errdefers above would free what this path just freed
        problem.* = std.fmt.allocPrint(a, "a first read on this GPU failed ({s}); FP8 and NVFP4 checkpoints need a GPU and cuBLASLt that run their products", .{@errorName(err)}) catch "a first read on this GPU failed";
        return null;
    };
    return .{ .engine = .{ .ctx = e, .vtable = &Engine.vtable }, .close = Engine.close, .ctx = e };
}

test "nemotron_decision: --precision is refused on BF16 and limited to checkpoint on ModelOpt" {
    const t = std.testing;
    try t.expect(precisionRefusal(false, null) == null);
    try t.expect(precisionRefusal(false, .full) != null);
    try t.expect(precisionRefusal(false, .checkpoint) != null);
    try t.expect(precisionRefusal(true, null) == null);
    try t.expect(precisionRefusal(true, .checkpoint) == null);
    try t.expect(precisionRefusal(true, .full) != null);
}
