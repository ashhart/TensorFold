//! Llama on Metal served by the lane host: one-row rounds, windows of --drafter's or copied drafts, contexts budgeted.
const std = @import("std");
const mtl = @import("metal");
const api = @import("engine_api");
const tf = @import("tensorfold");
const fl = tf.llama;
const lanes = tf.lanes;
const Resident = @import("resident.zig").Resident;
const cache_room = api.cache_room;
const mem_ctrl = @import("memory_controller.zig");
const metal_admit = @import("metal_admit.zig");
const Host = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    model: *fl.Model,
    metal: *fl.backend.Metal,
    drafter: ?*fl.drafter.Drafter = null, // --drafter: a smaller Llama proposing each stream's next tokens
    warm: mtl.keepalive.Target = undefined, // the residency set's, or the bare queue's, for the lane host's idle ticker
    resident: ?Resident = null, // weights and scratch kept wired between requests, when they fit the 70% limit
    config: lanes.Config,
    clock: lanes.backend.WallClock,
    core: lanes.Engine,
    host: api.LaneHost,
    cache: ?api.prompt_cache.Store = null, // kept prompt states, in what the streams' caches leave of the budget
    cache_cap: u64 = 0, // --prompt-cache-gib's bytes (the budget when unset)
    folded_mem: ?*mem_ctrl.Holder = null, // Folded Memory Weights v6 (pure-attention KV-only!)

    fn close(ctx: *anyopaque) void {
        const h: *Host = @ptrCast(@alignCast(ctx));
        h.host.stop();
        if (h.folded_mem) |fm| fm.deinit();
        if (h.cache) |*store| store.deinit();
        h.core.deinit();
        h.config.deinit(h.gpa);
        fl.residency.drop(h);
        if (h.drafter) |d| d.deinit(); // its slots give their bytes back to the backend's ledger
        h.metal.deinit();
        h.model.deinit();
        h.gpa.destroy(h);
    }
};

pub fn open(a: std.mem.Allocator, gpa: std.mem.Allocator, io: std.Io, o: api.Open, problem: *[]const u8) !?api.Opened {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const model = fl.Model.load(gpa, io, o.dir) catch |err| {
        problem.* = try loadRefusal(a, err);
        return null;
    };
    errdefer model.deinit();
    const q = try model.config.qualification();
    if (q.role != .served) {
        problem.* = try std.fmt.allocPrint(a, "{s} is checked only as a drafter (--drafter): the native Llama engine serves {s}", .{ q.name, qualifiedNames(.served) });
        model.deinit();
        return null;
    }
    // refusals that return null free what they hold themselves: errdefer runs only for errors
    var drafter_model: ?*fl.Model = null;
    errdefer if (drafter_model) |dm| dm.deinit();
    if (drafterDir(o)) |dir| {
        if (try undrafted(a, q)) |why| { // before the drafter loads
            problem.* = why;
            model.deinit();
            return null;
        }
        // a smaller Llama on the model's tokens, its commands on the model's queue (one residency set for both)
        const dm = fl.Model.loadOn(gpa, io, dir, model.queue) catch |err| {
            problem.* = if (err == error.UnsupportedLlamaPrecision or quantized(gpa, io, dir))
                try std.fmt.allocPrint(a, "--drafter: {s} is a quantized checkpoint; a Llama drafter is served from its bf16 release as published", .{dir})
            else
                try std.fmt.allocPrint(a, "--drafter: the native Llama engine cannot load {s} ({s}); it takes a smaller Llama checkpoint on the served model's tokenizer", .{ dir, @errorName(err) });
            model.deinit();
            return null;
        };
        drafter_model = dm; // before the refusal's message is built, so a failed allocation leaves it to the errdefer
        if (try drafterRefusal(a, dir, &model.config, &dm.config)) |why| {
            problem.* = why;
            dm.deinit();
            model.deinit();
            return null;
        }
    }
    var ram: u64 = 0;
    var len: usize = @sizeOf(u64);
    if (@import("sys").sysctlByName("hw.memsize", &ram, &len, null, 0) != 0) ram = 0;
    const text: ?[]const u8 = if (std.c.getenv("LLAMA_LOAD_LIMIT_GB")) |v| std.mem.span(v) else null;
    // the decode window's and the prompt chunk's buffers
    const chunk = fl.state.promptRows(&model.config); // a row-prompt model's chunks are decode windows
    var scratch: u64 = fl.state.scratchBytes(&model.config, fl.state.batch_rows) + fl.state.scratchBytes(&model.config, chunk);
    var most: usize = @min(model.config.context, fl.state.max_capacity);
    if (drafter_model) |dm| {
        scratch += dm.checkpoint.residentBytes() + fl.drafter.Drafter.fixedBytes(&dm.config);
        most = @min(most, dm.config.context); // the drafter drafts within its own trained window
    }
    const budget = fl.budget.caches(ram, model.device.maxWorkingSet(), text, model.residentBytes() + scratch) catch {
        if (drafter_model) |dm| dm.deinit();
        model.deinit();
        problem.* = "LLAMA_LOAD_LIMIT_GB is not a load limit: give a number of GB above 0 and at most this Mac's RAM, or unset it for 75% of RAM";
        return null;
    };
    const fits = if (drafter_model) |dm| longestWindow(&model.config, &dm.config, budget, most, o) else fl.budget.longest(&model.config, budget, most);
    const window: i64 = o.context orelse @intCast(fits);
    if (o.context != null and window > model.config.context and model.config.loops > 1) {
        problem.* = try std.fmt.allocPrint(a, "--context {d}: {s} on Metal supports --context up to {d}", .{ window, q.name, model.config.context });
        model.deinit();
        return null;
    }
    if (window < 1 or window > fits) {
        problem.* = try std.fmt.allocPrint(a, "--context {d}: this Mac's Llama caches fit {d} tokens under its load limit (75% of RAM, or LLAMA_LOAD_LIMIT_GB){s}", .{ window, fits, if (drafter_model != null) ", the drafter's caches and trained window counted" else "" });
        if (drafter_model) |dm| dm.deinit();
        model.deinit(); // after the message, so a failed allocation leaves the model to the errdefer
        return null;
    }
    var per_stream: u64 = @intCast(fl.state.cacheBytes(&model.config, @intCast(window + 1)));
    if (drafter_model) |dm| per_stream += @intCast(fl.state.cacheBytes(&dm.config, @intCast(window + fl.state.window_rows)));
    const streams = try admitStreams(a, per_stream, budget, o, @intCast(window), problem) orelse {
        if (drafter_model) |dm| dm.deinit();
        model.deinit();
        return null;
    };
    std.log.info("llama: {d:.1} GiB for caches, context up to {d} tokens", .{ @as(f64, @floatFromInt(budget)) / (1 << 30), window });
    const h = try gpa.create(Host);
    errdefer gpa.destroy(h);
    h.gpa = gpa;
    h.io = io;
    h.model = model;
    h.resident = null;
    h.drafter = null;
    h.metal = try fl.backend.Metal.init(gpa, model, .{ .capacity = @intCast(window), .streams = streams, .budget = budget });
    errdefer h.metal.deinit();
    try h.metal.warm();
    if (drafter_model) |dm| {
        const capacity: usize = @as(usize, @intCast(window)) + fl.state.window_rows;
        drafter_model = null; // the drafter's now: freed with it, even when its warm-up fails
        h.drafter = try fl.drafter.Drafter.start(gpa, dm, .{ .capacity = capacity, .streams = streams, .ledger = &h.metal.ledger });
        h.metal.slots = h.drafter.?.slotsHook(); // its slots grow with their streams' admission, in the same budget
        const dc = &dm.config;
        std.log.info("llama drafter: {s}: {d} layers, bf16, {d:.2} GiB of weights, {d} caches of up to {d} tokens ({d:.2} GiB each), each grown with its stream in the same budget", .{ o.drafter.?, dc.layers, @as(f64, @floatFromInt(dm.checkpoint.residentBytes())) / (1 << 30), streams, capacity, @as(f64, @floatFromInt(fl.state.cacheBytes(dc, capacity))) / (1 << 30) });
    }
    errdefer if (h.drafter) |d| d.deinit();
    h.config = try lanes.Config.init(gpa, h.metal.facts(), fl.state.window_rows, fl.state.window_rows - 1);
    errdefer h.config.deinit(gpa);
    h.clock = .{ .io = io };
    h.core = lanes.Engine.init(gpa, &h.config, h.metal.backend(), h.clock.clock());
    errdefer h.core.deinit();
    h.host = api.LaneHost.init(gpa, io, &h.core, .{ .lanes = streams, .context_window = @intCast(window), .prefill_step = @intCast(chunk), .structures = true, .logprobs = true });
    h.cache = null;
    h.cache_cap = if (o.prompt_cache_gib) |g| @intFromFloat(g * (1 << 30)) else budget;
    if (h.cache_cap > 0) {
        const M = fl.backend.Metal;
        // prompt chunks change arithmetic with their rows; row prompts do not (one-row bits), so they keep at any row
        const rules: api.prompt_cache.Rules = if (model.config.row_prompts) rowRules(@intCast(chunk)) else .{ .lookahead = 0, .planned = true, .grid = @intCast(chunk), .min_prompt = 0 };
        h.cache = api.prompt_cache.Store.init(gpa, .{ .ptr = h.metal, .vtable = &.{ .bytes = M.snapBytes, .save = M.snapSave, .restore = M.snapRestore, .drop = M.snapDrop } }, rules, @min(h.cache_cap, budget));
        h.host.cache = &h.cache.?;
        h.host.info_.prompt_cache = true;
        h.metal.room = .{ .ctx = h, .fit = cache_room.fit(Host) };
    }
    errdefer if (h.cache) |*store| store.deinit();
    try fl.residency.hold(h);
    errdefer fl.residency.drop(h);
    if (h.drafter) |d| {
        d.options.copy_min_match = h.host.min_match; // its requests' copies match and enter as the host's would
        d.options.copy_enter_match = h.config.enter_match;
        h.host.proposers = .{ .ctx = d, .make = fl.drafter.Drafter.make, .free = fl.drafter.Drafter.free };
        // the serving line's sources: the drafter, beside its requests' own copies, which ofLanes does not name
        const c = &d.model.config;
        h.host.info_.draft_kv = .{ .bytes = c.layers * fl.state.slots(d.options.capacity) * fl.state.kvBytes(c), .dtype = .bf16, .scope = .stream_limit };
        h.host.info_.draft_sources.drafter = .{ .kind = "Llama drafter", .name = o.drafter_name orelse o.drafter.? };
    }
    h.host.keepalive_target = .{ .ctx = &h.warm, .tick = mtl.keepalive.Target.tick };
    h.folded_mem = null;
    // a saved bank is read only when --slide asks for learning: its file alone never attaches it
    if (o.slide and !mem_ctrl.useLegacyPocket()) {
        const adapter = try fl.memory_adapter.Adapter.init(gpa, h.metal);
        errdefer adapter.deinit(gpa);
        const fm = try mem_ctrl.Holder.init(gpa, io, o.dir, adapter.backend(), adapter, fl.memory_adapter.Adapter.deinitOpaque);
        h.folded_mem = fm;
        h.host.folded_memory = fm.controller();
        h.host.info_.folded_memory = true;
    }
    errdefer if (h.folded_mem) |fm| fm.deinit();
    try h.host.start();
    return .{ .engine = h.host.engine(), .close = Host.close, .ctx = h };
}

/// Row prompts' kept states: any row (one-row bits), message starts, a fork, and a history-less prompt's tail.
fn rowRules(chunk: u32) api.prompt_cache.Rules {
    return .{ .lookahead = 0, .min_prompt = 0, .chunk = chunk, .message_starts = 4, .fork = true, .tail = true };
}

/// Why the served model did not load, by name: the GPU, an unqualified geometry, or a layout the family does not run.
fn loadRefusal(a: std.mem.Allocator, err: anyerror) ![]const u8 {
    return switch (err) {
        error.LlamaNeedsTensorUnits => "the native Llama engine needs Metal 4 tensor units (an M5 or later) for its prompt GEMM and attention: this Mac's GPU (M1 to M4) has none",
        error.UnqualifiedLlamaCheckpoint => try std.fmt.allocPrint(a, "the native Llama engine serves only the checkpoints checked against Hugging Face ({s}): this llama checkpoint's geometry is not one of them", .{qualifiedNames(.served)}),
        error.UnsupportedLlamaSlidingWindow => "this Mistral checkpoint attends through a sliding window (config.json's sliding_window): the native Llama engine attends to every key, so it serves Mistral checkpoints whose sliding_window is null",
        error.UnsupportedLlamaTables => "this MLX conversion stores float16 scales and biases: the native Llama engine reads MLX affine weights with bf16 tables as stored, and float16 ones do not narrow to bf16 without loss; serve the bf16 release, or an MLX conversion made in bfloat16",
        error.LlamaHeadNotTied => "config.json ties the head to the embedding table (tie_word_embeddings), but the checkpoint also stores lm_head.weight: one of them is wrong",
        error.NanbeigeRequiresBf16 => "Nanbeige4.3-3B on Metal requires the publisher's BF16 text checkpoint",
        error.BadNanbeigeConfig, error.UnsupportedNanbeigeConfig => "expected the official Nanbeige4.3-3B two-pass config",
        else => try std.fmt.allocPrint(a, "the native Llama engine cannot load this checkpoint ({s})", .{@errorName(err)}),
    };
}

/// The names of the checkpoints qualified for `role`, comma-separated.
fn qualifiedNames(comptime role: fl.config.Role) []const u8 {
    comptime var names: []const u8 = "";
    inline for (fl.config.qualified) |q| if (q.role == role) {
        names = names ++ (if (names.len == 0) "" else ", ") ++ q.name;
    };
    return names;
}

fn admitStreams(a: std.mem.Allocator, per_stream: u64, left: u64, o: api.Open, window: u64, problem: *[]const u8) !?u32 {
    return metal_admit.streams(a, "llama", per_stream, left, o, window, problem);
}

fn longestWindow(c: *const fl.config.Config, dc: *const fl.config.Config, budget: u64, most: usize, o: api.Open) usize {
    const drafted: fl.budget.Drafted = .{ .c = dc, .streams = 1 };
    if (!o.lanes_fixed or o.context != null) return fl.budget.longestWith(c, drafted, budget, most);
    // A fixed default needs every target+drafter pair and every other lane's pool byte.
    const pairs: u64 = @max(o.lanes, 1);
    return fl.budget.longestWith(c, drafted, (budget -| (pairs - 1)) / pairs, most);
}

/// --drafter's refusal for a target its drafts were not measured to pay for (Nanbeige4.3-33B-INT4 on the M5 Ultra).
fn undrafted(a: std.mem.Allocator, q: *const fl.config.Qualified) !?[]const u8 {
    if (q.drafted) return null;
    return try std.fmt.allocPrint(a, "--drafter: {s} is served without a drafter: its drafts were measured slower than decoding without them; serve it without --drafter", .{q.name});
}

/// Whether `dir`'s config.json names quantized weights (MLX's or compressed-tensors'); an unreadable one does not.
fn quantized(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) bool {
    const c = fl.config.Config.load(gpa, io, dir) catch return false;
    return c.weights != .bf16;
}

/// --drafter's directory when drafts are on; one width (bf16 as published), so --drafter-bits is unread, as in Gemma 4.
fn drafterDir(o: api.Open) ?[]const u8 {
    return if (o.drafts) o.drafter else null;
}

/// Why a drafter cannot serve: tokens that are not the model's.
fn drafterRefusal(a: std.mem.Allocator, dir: []const u8, target: *const fl.config.Config, drafter: *const fl.config.Config) !?[]const u8 {
    var same = drafter.vocab <= target.vocab and drafter.eos_count == target.eos_count;
    if (same) for (drafter.eos[0..drafter.eos_count]) |e| {
        if (!target.isEos(e)) same = false;
    };
    if (!same) return try std.fmt.allocPrint(a, "--drafter: {s} does not share the model's tokens (vocabulary {d} against {d}, or other end tokens); a drafter is a smaller Llama on the served model's tokenizer", .{ dir, drafter.vocab, target.vocab });
    return null;
}

test "llama host: the default options serve the drafter, whatever --drafter-bits holds" {
    const plain: api.Open = .{ .dir = "m", .model_type = "llama", .drafter = "d" };
    try std.testing.expectEqual(@as(u8, 4), plain.drafter_bits); // the shared default, Qwen's DFlash width
    try std.testing.expectEqualStrings("d", drafterDir(plain).?);
    var bf16 = plain;
    bf16.drafter_bits = 0;
    try std.testing.expectEqualStrings("d", drafterDir(bf16).?);
    var off = plain;
    off.drafts = false; // --no-drafts
    try std.testing.expectEqual(@as(?[]const u8, null), drafterDir(off));
}

test "llama host: only the Nanbeige4.3-33B bf16 target accepts --drafter" {
    const a = std.testing.allocator;
    for (&fl.config.qualified) |*q| {
        if (q.role != .served) continue;
        const why = try undrafted(a, q);
        defer if (why) |w| a.free(w);
        if (std.mem.eql(u8, q.name, "Nanbeige4.3-33B")) {
            try std.testing.expectEqual(@as(?[]const u8, null), why);
        } else {
            try std.testing.expect(why != null);
            const prefix = try std.fmt.allocPrint(a, "--drafter: {s} is served without a drafter", .{q.name});
            defer a.free(prefix);
            try std.testing.expectStringStartsWith(why.?, prefix);
        }
    }
}

test "llama host: a sliding window, float16 MLX tables and a stored head beside a tied one are refused by name" {
    const a = std.testing.allocator;
    const cases = .{
        .{ error.UnsupportedLlamaSlidingWindow, "sliding_window is null" },
        .{ error.UnsupportedLlamaTables, "float16 scales and biases" },
        .{ error.LlamaHeadNotTied, "also stores lm_head.weight" },
        .{ error.LlamaNeedsTensorUnits, "Metal 4 tensor units" },
        .{ error.NanbeigeRequiresBf16, "Nanbeige4.3-3B on Metal requires the publisher's BF16" },
        .{ error.UnsupportedNanbeigeConfig, "official Nanbeige4.3-3B two-pass config" },
    };
    inline for (cases) |c| try std.testing.expect(std.mem.indexOf(u8, try loadRefusal(a, c[0]), c[1]) != null);
    const unqualified = try loadRefusal(a, error.UnqualifiedLlamaCheckpoint);
    defer a.free(unqualified);
    try std.testing.expect(std.mem.indexOf(u8, unqualified, "(Nanbeige4.3-33B, Nanbeige4.3-33B-INT4, Nanbeige4.3-3B)") != null);
    const other = try loadRefusal(a, error.UnsupportedLlamaRotary);
    defer a.free(other);
    try std.testing.expectEqualStrings("the native Llama engine cannot load this checkpoint (UnsupportedLlamaRotary)", other);
}

test "llama host: a row-prompt model keeps states at any row, the tensor-unit path only at its planned chunks" {
    const r = rowRules(16);
    try std.testing.expect(!r.planned and r.grid == 0 and r.chunk == 16 and r.min_prompt == 0 and r.fork and r.tail);
    try std.testing.expectEqual(@as(u8, 4), r.message_starts);
}

test "llama host: cache callback updates the owned store rather than a temporary value" {
    try cache_room.expectUpdatesOwnedStore(Host);
}

test "llama host: cache callback evicts from the real store and preserves the restored entry" {
    try cache_room.expectEvictsAndPreservesRestored(Host);
}

test "llama host: cache callback with no configured cache leaves no state to mutate" {
    try cache_room.expectNoConfiguredCache(Host);
}

test "llama host: automatic 64 fits cache memory before advertisement" {
    const a = std.testing.allocator;
    const per_stream: u64 = 3 << 30;
    const left: u64 = 10 << 30;
    var why: []const u8 = "";
    const auto: api.Open = .{ .dir = "", .model_type = "llama", .lanes = 64 };
    try std.testing.expectEqual(@as(?u32, 3), try admitStreams(a, per_stream, left, auto, 8192, &why));
    var three = auto;
    three.lanes = 3;
    three.lanes_fixed = true;
    try std.testing.expectEqual(@as(?u32, 3), try admitStreams(a, per_stream, left, three, 8192, &why));
    var fixed = auto;
    fixed.lanes_fixed = true;
    try std.testing.expectEqual(@as(?u32, null), try admitStreams(a, per_stream, left, fixed, 8192, &why));
    defer a.free(why);
    try std.testing.expect(std.mem.indexOf(u8, why, "--parallel 64") != null);
    try std.testing.expect(std.mem.indexOf(u8, why, "; 3 fit") != null);
}

test "llama host: drafted window prices one stream before automatic lanes are fitted" {
    const c: fl.config.Config = .{ .hidden = 256, .intermediate = 512, .layers = 2, .heads = 4, .kv_heads = 2, .vocab = 1024, .eps = 0.00001, .theta = 10000, .context = 4096 };
    const one: fl.budget.Drafted = .{ .c = &c, .streams = 1 };
    const sixty_four: fl.budget.Drafted = .{ .c = &c, .streams = 64 };
    const budget = fl.budget.needed(&c, one, 4096);
    try std.testing.expect(fl.budget.needed(&c, sixty_four, 4096) > budget);
    const auto: api.Open = .{ .dir = "", .model_type = "llama", .lanes = 64 };
    try std.testing.expectEqual(@as(usize, 4096), longestWindow(&c, &c, budget, 4096, auto));
}

test "llama host: explicit 13 omitted context admits every pair at the default window" {
    const a = std.testing.allocator;
    const c: fl.config.Config = .{ .hidden = 256, .intermediate = 512, .layers = 2, .heads = 4, .kv_heads = 2, .vocab = 1024, .eps = 0.00001, .theta = 10000, .context = 4096 };
    const fixed: api.Open = .{ .dir = "", .model_type = "llama", .lanes = 13, .lanes_fixed = true };
    // The drafter fills the fifth 64-key block. One byte less drops the target back to four blocks.
    const short: usize = 5 * 64 - fl.state.window_rows;
    const short_pair = fl.state.cacheBytes(&c, short + 1) + fl.state.cacheBytes(&c, short + fl.state.window_rows);
    const exact_budget = 13 * @as(u64, @intCast(short_pair)) + 12;
    const one: fl.budget.Drafted = .{ .c = &c, .streams = 1 };
    const one_pair_max = fl.budget.longestWith(&c, one, exact_budget, 4096);
    try std.testing.expect(one_pair_max > short);
    const window = longestWindow(&c, &c, exact_budget, 4096, fixed);
    const pair = fl.state.cacheBytes(&c, window + 1) + fl.state.cacheBytes(&c, window + fl.state.window_rows);
    var why: []const u8 = "";
    defer if (why.len > 0) a.free(why);
    const admitted = try admitStreams(a, @intCast(pair), exact_budget, fixed, @intCast(window), &why);
    try std.testing.expectEqual(@as(?u32, 13), admitted);
    try std.testing.expectEqual(short, window);
    const lower_budget = exact_budget - 1;
    const lower_window = longestWindow(&c, &c, lower_budget, 4096, fixed);
    try std.testing.expectEqual(@as(usize, 255), lower_window);
    const lower_pair = fl.state.cacheBytes(&c, lower_window + 1) + fl.state.cacheBytes(&c, lower_window + fl.state.window_rows);
    const lower_admitted = try admitStreams(a, @intCast(lower_pair), lower_budget, fixed, @intCast(lower_window), &why);
    try std.testing.expectEqual(@as(?u32, 13), lower_admitted);
    var explicit = fixed;
    explicit.context = @intCast(short);
    try std.testing.expect((try admitStreams(a, @intCast(short_pair), lower_budget, explicit, short, &why)) == null);
    try std.testing.expect(std.mem.indexOf(u8, why, "--parallel 13") != null);
}
