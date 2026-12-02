//! A CUDA checkpoint's non-loading admission plan (#4816): the placement, window, weights and pool.
const std = @import("std");
const api = @import("engine_api");
const cuda = @import("cuda");
const budget = @import("cuda_memory.zig");
const family_memory = @import("cuda_family_memory.zig");
const refusals = @import("cuda_refusal.zig");
const windows = @import("cuda_window.zig");
const launch = @import("cuda_launch.zig");
const slide_adapter = @import("slide_adapter.zig");
const device_cli = @import("cuda_device.zig");
const registry = @import("cuda_families.zig").registry;
/// The plan's shape (its domains and the checkpoint's own tower) lives where every host can test it.
const plan_shape = @import("cuda_plan_shape.zig");
const Allocator = std.mem.Allocator;

pub const Resolved = plan_shape.Resolved;
pub const Weighed = plan_shape.Weighed;
pub const shape = plan_shape.shape;

/// The placement and window the cold path opens with: aliases resolved, family refusals applied, the window clamped.
pub fn resolve(comptime F: type, a: Allocator, io: std.Io, asked: api.Open, problem: *[]const u8) !?Resolved {
    const resolved = (try launch.resolve(F, a, asked, problem)) orelse return null; // resolved and placed, before admission
    const o = family_memory.familyOpen(F, resolved);
    if (refusals.family(F, o)) |why| {
        problem.* = why;
        return null;
    }
    if (o.slide and !@hasDecl(F, "slide")) { // before the window, which reads config.json
        problem.* = try std.fmt.allocPrint(a, "--slide: {s} checkpoints do not learn on CUDA yet", .{o.model_type});
        return null;
    }
    // the window: a stretched rope's own ceiling (Qwen's YaRN), else a family's trained_context, else config.json's
    const own = if (comptime @hasDecl(F, "contextCeiling")) F.contextCeiling(a, io, o.dir, o.rope_yarn) catch |e| {
        problem.* = try std.fmt.allocPrint(a, "{s} ({s}): YaRN takes rope_type yarn, factor, original_max_position_embeddings and their product as max_position_embeddings, and --rope-yarn a factor from 1 matching it", .{ if (o.rope_yarn != null) "--rope-yarn" else "the checkpoint's rope scaling", @errorName(e) });
        return null;
    } else if (comptime @hasDecl(F, "trained_context")) F.trained_context else windows.modelContext(a, io, o.dir);
    // a family with no positions to stretch (GLM-5.3-Flash) raises it with a row of its own, read at its open
    const raised = windows.familyCeiling(F, problem) catch return null;
    const native: i64 = if (raised.window) |n| @intCast(n) else own;
    const default = if (comptime @hasDecl(F, "defaultContext")) (if (o.context == null) try F.defaultContext(a, io, o.dir) else 0) else F.default_context;
    const window = windows.contextWindow(o.context, native, default) catch |e| {
        problem.* = switch (e) {
            error.Negative => try std.fmt.allocPrint(a, "--context {d}: a token count, or 0 for the model's window", .{o.context.?}),
            error.NoNative => "--context 0 asks for the model's window, and its config.json names none: give a token count",
            error.PastNative => if (raised.window != null) try windows.pastCeiling(a, o.context.?, native, raised.switch_name) else try std.fmt.allocPrint(a, "--context {d} exceeds this model's {d}-token window", .{ o.context.?, native }),
        };
        return null;
    };
    if (raised.window != null and window > own) std.log.info("{s}", .{try windows.pastTrained(a, window, own, raised.switch_name)});
    if (o.slide) {
        if (comptime @hasDecl(F, "slide")) { // a family learns once its module declares `slide` (its learner), `learnModel` and `linked`
            comptime if (!@hasDecl(F, "learnModel") or !@hasDecl(F, "linked")) @compileError(F.model_type ++ " declares slide without learnModel and linked");
            if (try slide_adapter.refusal(F, a, io, o.dir, "`cp -RL` (a copy that follows links)")) |why| {
                problem.* = why;
                return null;
            }
        }
    }
    return .{ .open = o, .window = window };
}

/// The family's weight plan and the pool it allocates into; a `cold` open's pool settles first (#7189).
pub fn weigh(comptime F: type, a: Allocator, io: std.Io, ctx: *const cuda.Context, o: api.Open, cold: bool, problem: *[]const u8) !?Weighed {
    const pool = try (if (cold) family_memory.poolSettled(a, io, ctx, problem) else family_memory.pool(a, io, ctx, problem)) orelse return null;
    const placement = try family_memory.estimate(F, a, io, o, problem) orelse return null;
    const usage = cuda.usage(false);
    const held = family_memory.effectiveHeld(usage.device, usage.host, pool.unified) orelse {
        problem.* = "existing CUDA and pinned-host allocations overflow memory admission";
        return null;
    };
    const host_room = if (placement.pinned_host > 0 and !pool.unified) family_memory.pinnedHostRoom(a, io) else null;
    const unavailable: []const u8 = if (placement.pinned_host > 0 and family_memory.requiresDiscreteHostMapping(F, o.embedding_residency == .host) and pool.unified)
        "host embedding offload requires a discrete CUDA GPU; use --embedding-residency device"
    else if (placement.pinned_host > 0 and !pool.unified and host_room == null)
        "cannot read physical host-memory availability or apply TENSORFOLD_MEMORY_RESERVE_GIB; refusing mapped embedding admission before loading"
    else
        "";
    return .{
        .weights = placement.checkpoint_cache_bytes,
        .placement = placement,
        .pool = pool,
        .held = held,
        .held_device = usage.device,
        .held_host = usage.host,
        .host = budget.hostMemory(a, io),
        .host_room = host_room,
        .unavailable = unavailable,
    };
}

/// Admit the same placement that the non-loading plan describes, before the family starts allocating.
pub fn admitPlacement(
    comptime F: type,
    a: Allocator,
    io: std.Io,
    ctx: *const cuda.Context,
    resolved: Resolved,
    weighed: Weighed,
    problem: *[]const u8,
) !?family_memory.Admission {
    const placement = weighed.placement orelse return error.PlacementNotEstimated;
    const shaped = shape(resolved, weighed);
    if (shaped.unavailable.len > 0) {
        problem.* = shaped.unavailable;
        return null;
    }
    return family_memory.admitPlacementEstimate(
        F,
        a,
        io,
        resolved.open,
        ctx,
        weighed.pool,
        placement,
        weighed.held_device,
        weighed.held_host,
        problem,
    );
}

/// The plan for `asked` on this build, read from a short-lived primary-context retain; null with `problem` set.
pub fn plan(a: Allocator, io: std.Io, asked: api.Open, problem: *[]const u8) !?api.Plan {
    // the same startup checks the cold path runs, in its own order: a switch never plans what `open` refuses
    if (try refusals.startup(a, asked, problem)) return null;
    if (@import("save_admission.zig").refused(io, asked.dir, problem)) return null;
    const moss_image = @import("moss_image_spec.zig").recognize(a, io, asked.dir);
    const targets: refusals.Targets = .{ .built_sm = cuda.kernels.built_sm, .sms = cuda.kernels.target_sms, .with_kernels = cuda.kernels.available };
    if (try refusals.productStartup(a, io, asked, moss_image, targets, device_cli.selectedCapability, problem)) return null;
    if (refusals.backend(asked)) |why| {
        problem.* = why;
        return null;
    }
    const on_volta = (try @import("cuda_sm70_refusal.zig").isVolta(a, asked, moss_image, targets, device_cli.selectedCapability, problem)) orelse return null;
    if (@import("cuda_open.zig").isFlashNextQwen4MoeOn(a, io, asked, on_volta)) return planWith(@import("flashnext").qwen4_moe_native, a, io, asked, problem);
    const at = @import("cuda_alias.zig").which(asked.model_type) orelse
        return unsupported(a, asked, moss_image, problem);
    inline for (registry, 0..) |F, k| if (at == k) return planWith(F, a, io, asked, problem);
    return unsupported(a, asked, moss_image, problem);
}

/// The families `cuda.open` serves outside the registration table: their own opens price them, so a switch cannot.
fn unsupported(a: Allocator, asked: api.Open, moss_image: bool, problem: *[]const u8) ?api.Plan {
    const reason: ?[]const u8 = if (moss_image)
        "this checkpoint serves pictures rather than tokens: its plan is established by its own open, so a switch cannot plan it before teardown"
    else if (@import("cuda_open.zig").specialType(asked.model_type) or std.mem.eql(u8, asked.model_type, "qwen3"))
        "this family opens outside the CUDA registration table: its weights are priced by its own open, so a switch cannot plan it before teardown"
    else
        null;
    if (reason) |why| {
        problem.* = why;
        return null;
    }
    problem.* = std.fmt.allocPrint(a, "the native CUDA engine has no backend for {s} checkpoints yet", .{asked.model_type}) catch "this build has no CUDA backend for that checkpoint";
    return null;
}

fn planWith(comptime F: type, a: Allocator, io: std.Io, asked: api.Open, problem: *[]const u8) !?api.Plan {
    const r = (try resolve(F, a, io, asked, problem)) orelse return null;
    // `--vision` counts only where the checkpoint declares a tower (#4816): a text-only candidate resolves to none
    var open = r.open;
    open.vision = try plan_shape.resolvedVision(a, io, open, problem);
    const device = try device_cli.setting(a, open.device, "TF_CUDA_DEVICE", 0, problem) orelse return null;
    var driver = cuda.Driver.open() catch |e| {
        problem.* = try std.fmt.allocPrint(a, "no CUDA driver ({s})", .{@errorName(e)});
        return null;
    };
    defer driver.close();
    const count = try driver.deviceCount();
    if (device >= count) {
        problem.* = try std.fmt.allocPrint(a, "device {d}: this machine has {d} CUDA devices", .{ device, count });
        return null;
    }
    var view = cuda.Context.view(&driver, @intCast(device)) catch |e| {
        problem.* = try std.fmt.allocPrint(a, "the CUDA context could not be read for a plan ({s})", .{@errorName(e)});
        return null;
    };
    defer view.deinit();
    // a family that serves one device and window refuses others here, before a switch starts an open
    if (comptime @hasDecl(F, "admitDevice")) F.admitDevice(&view.ctx, @intCast(r.window)) catch |e| {
        problem.* = F.explain(null, e) orelse @errorName(e);
        return null;
    };
    const w = (try weigh(F, a, io, &view.ctx, open, false, problem)) orelse return null;
    return shape(.{ .open = open, .window = r.window }, w);
}

/// The bytes this process's CUDA ledger says are live now, per domain: the release evidence a close is checked against.
pub fn owned() api.Owned {
    const u = cuda.usage(false);
    return .{ .device = u.device, .host = u.host };
}

test "plan: a family outside the registration table is refused by name before any driver" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    for ([_][]const u8{ "qwen3", "qwen4", "fish_omni", "zonos3", "lfm2_vl", "not_a_family" }) |model_type| {
        var problem: []const u8 = "";
        const made = try plan(a, io, .{ .dir = dir, .model_type = model_type }, &problem);
        try std.testing.expect(made == null);
        try std.testing.expect(problem.len > 0);
        // the four the table does not hold say so; an unknown name says the build has no backend
        const outside = !std.mem.eql(u8, model_type, "not_a_family");
        try std.testing.expectEqual(outside, std.mem.indexOf(u8, problem, "outside the CUDA registration table") != null);
    }
}

test "plan: full GLM's o_proj shards are priced at each held share's cut in place of the safetensors' o_proj, whole and thin" {
    const F = @import("glm_cuda").native_dsa;
    const env = @import("sys").env;
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data =
        \\{"model_type":"glm_moe_dsa","hidden_size":6144,"num_hidden_layers":3,"vocab_size":154880,"rms_norm_eps":1e-5,"first_k_dense_replace":1,
        \\"intermediate_size":12288,"n_routed_experts":256,"num_experts_per_tok":8,"moe_intermediate_size":2048,"routed_scaling_factor":2.5,
        \\"num_attention_heads":64,"qk_nope_head_dim":192,"qk_rope_head_dim":64,"v_head_dim":256,"q_lora_rank":2048,"kv_lora_rank":512,
        \\"index_n_heads":32,"index_head_dim":128,"index_topk":2048,"num_nextn_predict_layers":1,
        \\"rope_parameters":{"rope_type":"default","rope_theta":1000000},"indexer_types":["full","full","full"]}
    });
    // three body layers and the MTP one: 3,000 bytes of o_proj each, 6,000 of the rest, and a head of 12,000
    var header: std.ArrayList(u8) = .empty;
    var at: usize = 0;
    for ([_]struct { []const u8, usize }{
        .{ "model.layers.0.self_attn.o_proj.weight", 3000 }, .{ "model.layers.0.mlp.w", 6000 },
        .{ "model.layers.1.self_attn.o_proj.weight", 3000 }, .{ "model.layers.1.mlp.w", 6000 },
        .{ "model.layers.2.self_attn.o_proj.weight", 3000 }, .{ "model.layers.2.mlp.w", 6000 },
        .{ "model.layers.3.self_attn.o_proj.weight", 3000 }, .{ "model.layers.3.mlp.w", 6000 },
        .{ "lm_head.weight", 12000 },
    }) |x| {
        try header.print(a, "{s}\"{s}\":{{\"dtype\":\"U8\",\"shape\":[{d}],\"data_offsets\":[{d},{d}]}}", .{ if (at == 0) "{" else ",", x[0], x[1], at, at + x[1] });
        at += x[1];
    }
    try header.append(a, '}');
    const file = try a.alloc(u8, 8 + header.items.len + at);
    @memset(file, 0);
    std.mem.writeInt(u64, file[0..8], header.items.len, .little);
    @memcpy(file[8..][0..header.items.len], header.items);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "model.safetensors", .data = file });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "moe_L01.tffp6", .data = "" }); // TFQ v6 experts, which o_proj's shards need
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", a);
    defer _ = env.unsetenv("TF_GLM_LAYERS");
    var problem: []const u8 = "";
    const Case = struct { thin: ?[:0]const u8, tp: u32 = 3, rank: u32, heads: u64, held: u64 = 1, layers: u64 };
    const cases = [_]Case{ .{ .thin = null, .rank = 0, .heads = 22, .layers = 3 }, .{ .thin = null, .rank = 1, .heads = 21, .layers = 3 }, .{ .thin = "2", .rank = 0, .heads = 22, .layers = 2 }, .{ .thin = "2", .rank = 2, .heads = 21, .layers = 2 }, .{ .thin = null, .tp = 1, .rank = 0, .heads = 64, .held = 3, .layers = 3 }, .{ .thin = "2", .tp = 1, .rank = 0, .heads = 64, .held = 3, .layers = 2 } };
    var without: [cases.len]u64 = undefined;
    for ([_]bool{ false, true }) |shards| {
        if (shards) for (0..3) |i| try tmp.dir.writeFile(t.io, .{ .sub_path = try std.fmt.allocPrint(a, "o_proj_L{d:0>2}.tffp6", .{i}), .data = "" });
        for (cases, &without) |x, *plain| {
            _ = if (x.thin) |v| env.setenv("TF_GLM_LAYERS", v, 1) else env.unsetenv("TF_GLM_LAYERS");
            const need = (try family_memory.weights(F, a, t.io, .{ .dir = dir, .model_type = F.model_type, .tp = x.tp, .rank = x.rank }, &problem)).?;
            const read: u64 = if (x.thin == null) file.len else 12000 + 9000 * (x.layers + 1); // the MTP layer too: drafts are on
            if (!shards) {
                plain.* = need;
                try t.expect(if (x.tp == 1) need == read else need >= read / 3 and need < read / 2); // rank 2 takes a third exactly
            } else {
                const own = x.layers * (48 * (2 * x.heads) * (12288 + 2) + 2 * (256 * x.heads + x.held * 6144)); // sv whole with each held share
                const gone = plain.* - (need - own); // the o_proj left unread, at the same share as the rest
                try t.expect(if (x.tp == 1) gone == 3000 * x.layers else gone * 3 >= 3000 * x.layers and gone * 2 < 3000 * x.layers + 2);
            }
            for ([_]u64{ need, need - 1 }) |room| {
                const p = shape(.{ .open = .{ .dir = dir, .model_type = F.model_type }, .window = 4096 }, .{ .weights = need, .held = 0, .pool = .{ .free = room, .total = room, .reserve = 0, .limit = null, .unified = false } });
                try t.expectEqual(room < need, p.device_need > p.device.room().?);
            }
            if (shards) try t.expect(need > plain.*); // the room that takes the folder without them refuses it with them
        }
    }
}
