// Allocation and destruction for the family backend. Scheduling stays in core.lanes.Engine.
const std = @import("std");
const ln = @import("lanes.zig");
const iface = @import("iface.zig");
const costs = @import("costs.zig");
const Policy = @import("policy.zig").Policy;
const Spec = @import("spec.zig").Spec;
pub fn init(gpa: std.mem.Allocator, target: iface.Target, pass: iface.Pass, prices: costs.Costs, opts_in: ln.Options) !*ln.Lanes {
    var opts = opts_in;
    const b = opts.shape.block;
    const c = opts.shape.candidates;
    if (b == 0 or b > ln.max_block or c == 0 or c > 1024 or opts.slots == 0 or opts.slots > @import("iface.zig").max_slots or opts.siblings > @import("tree.zig").max_siblings) return error.BadOptions;
    const x = try gpa.create(ln.Lanes);
    errdefer gpa.destroy(x);
    const set = blk: {
        var s = opts.depth;
        if (!@import("calib_env.zig").plainStreamsSet() and s.plain_streams == 0) s.plain_streams = opts.plain_streams_default;
        break :blk s;
    };
    opts.depth = set;
    var policy = try Policy.init(gpa, prices, opts);
    errdefer policy.deinit();
    const drafts = try gpa.alloc(u32, opts.slots * b);
    errdefer gpa.free(drafts);
    const conf = try gpa.alloc(f32, opts.slots * b);
    errdefer gpa.free(conf);
    const cand = try gpa.alloc(i32, opts.slots * b * c);
    errdefer gpa.free(cand);
    const base = try gpa.alloc(f32, opts.slots * b * c);
    errdefer gpa.free(base);
    const by_slot = try gpa.alloc(?*ln.St, opts.slots);
    errdefer gpa.free(by_slot);
    @memset(by_slot, null);
    const draft_temp_scale = if (opts.draft_temp_scale != 1.0) opts.draft_temp_scale else try @import("dspark.zig").draftTempScale();
    const draft_temp_adapt = opts.draft_temp_adapt or try @import("dspark.zig").draftTempAdapt();
    if (draft_temp_scale != 1.0) std.log.info("dsv41 draft_temp_scale: {d:.3} (adapt={s}, 0 = greedy draft, 1 = unchanged)", .{ draft_temp_scale, if (draft_temp_adapt) "ema" else "static" });
    const autoskip_mode = try @import("autoskip.zig").readMode();
    if (autoskip_mode != 0) std.log.info("dsv41 draft autoskip: mode={d} (1=auto, 2=always-plain)", .{autoskip_mode});
    const corpus_on = try @import("sys").environment.read(bool, "TF_DSV41_CORPUS_SUFFIX", false);
    var corpus: @import("corpus_suffix.zig").CorpusSuffix = if (corpus_on) try @import("corpus_suffix.zig").CorpusSuffix.init(gpa) else .{};
    errdefer corpus.deinit(gpa);
    x.* = .{ .gpa = gpa, .target = target, .pass = pass, .opts = opts, .policy = policy, .scratch = std.heap.ArenaAllocator.init(gpa), .drafts = drafts, .conf = conf, .cand = cand, .base = base, .by_slot = by_slot, .draft_temp_scale = draft_temp_scale, .draft_temp_adapt = draft_temp_adapt, .autoskip = autoskip_mode, .corpus = corpus };
    x.policy.owner = x;
    var spec_opts = opts.spec;
    spec_opts.draft_temp_scale = draft_temp_scale;
    if (spec_opts.on) x.spec = try Spec.init(gpa, spec_opts, opts.slots, b, c);
    errdefer if (x.spec) |*sp| sp.deinit();
    errdefer x.free.deinit(gpa);
    try x.free.ensureTotalCapacity(gpa, opts.slots);
    var slot = opts.slots;
    while (slot > 0) : (slot -= 1) x.free.appendAssumeCapacity(slot - 1);
    return x;
}
pub fn deinit(x: *ln.Lanes) void {
    for (x.by_slot) |st| if (st) |owner| x.drop(owner);
    x.streams.deinit(x.gpa);
    x.free.deinit(x.gpa);
    x.corpus.deinit(x.gpa);
    x.drawn.deinit(x.gpa);
    x.policy.deinit();
    x.scratch.deinit();
    x.gpa.free(x.drafts);
    x.gpa.free(x.conf);
    x.gpa.free(x.cand);
    x.gpa.free(x.base);
    if (x.spec) |*sp| sp.deinit();
    x.gpa.free(x.by_slot);
    x.gpa.destroy(x);
}
