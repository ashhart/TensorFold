//! tf-xpu-contract-run: the XPU kernels through gates 1 to 4 on the card, each control red, then gate 5 live.
const std = @import("std");
const core = @import("core");
const rig_ = @import("contract_rig.zig");
const gate5 = @import("contract_limits.zig");
const live5 = @import("contract_live.zig");
const norm_k = @import("contract_norm.zig");
const swiglu_k = @import("contract_swiglu.zig");
const argmax_k = @import("contract_argmax.zig");
const topk_k = @import("contract_topk.zig");
const embed_k = @import("contract_embed.zig");
const tp_k = @import("contract_tp.zig");
const controls_k = @import("contract_controls.zig");
const attn_k = @import("contract_attn.zig");
const merge_k = @import("contract_merge.zig");
const pref_k = @import("contract_pref.zig");
const flashnext_partials = @import("contract_flashnext_partials.zig");
const flashnext_gdn = @import("contract_flashnext_gdn.zig");
const flashnext_fp8 = @import("contract_flashnext_fp8.zig");
const rows_k = @import("contract_inkling2_rows.zig");
const prep_k = @import("contract_inkling2_prep.zig");
const glue_k = @import("contract_inkling2_glue.zig");
const experts_k = @import("contract_inkling2_experts.zig");
const pipe_k = @import("contract_inkling2_experts_pipe.zig");
const act_k = @import("contract_inkling2_experts_act.zig");
const prompt_k = @import("contract_inkling2_experts_prompt.zig");
const loop_k = @import("contract_inkling2_loop.zig");
const dspark_k = @import("contract_inkling2_dspark.zig");
const vision_k = @import("contract_inkling2_vision.zig");

const g = core.gates;

fn ms(io: std.Io) i96 {
    return @divTrunc(std.Io.Clock.awake.now(io).toNanoseconds(), std.time.ns_per_ms);
}

pub fn main(init: std.process.Init) !u8 {
    const a = init.gpa;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    var ordinal: ?u32 = null;
    if (args.len == 3 and std.mem.eql(u8, args[1], "--device")) {
        ordinal = std.fmt.parseInt(u32, args[2], 10) catch {
            std.debug.print("usage: tf-xpu-contract-run [--device N]\n", .{});
            return 2;
        };
    } else if (args.len != 1) {
        std.debug.print("usage: tf-xpu-contract-run [--device N]\n", .{});
        return 2;
    }
    var dev: rig_.Dev = undefined;
    dev.init(ordinal) catch |e| {
        std.debug.print("FAIL xpu-contract-run: no card opened ({t})\n", .{e});
        return 1;
    };
    defer dev.deinit();
    var kernels: std.ArrayList(g.Kernel) = .empty;
    defer kernels.deinit(a);
    var norms: [std.enums.values(norm_k.Which).len]norm_k.Norm = undefined;
    for (&norms, std.enums.values(norm_k.Which)) |*x, w| x.* = try norm_k.Norm.init(a, &dev, w);
    defer for (&norms) |*x| x.deinit();
    for (&norms) |*x| try kernels.append(a, x.kernel());
    var swiglu: [std.enums.values(swiglu_k.Part).len]swiglu_k.Swiglu = undefined;
    for (&swiglu, std.enums.values(swiglu_k.Part)) |*x, p| x.* = try swiglu_k.Swiglu.init(a, &dev, p);
    defer for (&swiglu) |*x| x.deinit();
    for (&swiglu) |*x| try kernels.append(a, x.kernel());
    var argmax = try argmax_k.Argmax.init(a, &dev);
    defer argmax.deinit();
    try kernels.append(a, argmax.kernel());
    var topk: [std.enums.values(topk_k.Which).len]topk_k.Topk = undefined;
    for (&topk, std.enums.values(topk_k.Which)) |*x, w| x.* = try topk_k.Topk.init(a, &dev, w);
    defer for (&topk) |*x| x.deinit();
    for (&topk) |*x| try kernels.append(a, x.kernel());
    var embed = try embed_k.Embed.init(a, &dev);
    defer embed.deinit();
    try kernels.append(a, embed.kernel());
    var tps: [std.enums.values(tp_k.Which).len]tp_k.Tp = undefined;
    for (&tps, std.enums.values(tp_k.Which)) |*x, w| x.* = try tp_k.Tp.init(a, &dev, w);
    defer for (&tps) |*x| x.deinit();
    for (&tps) |*x| try kernels.append(a, x.kernel());
    var attn = try attn_k.Attn.init(a, &dev, .none);
    defer attn.deinit();
    try kernels.append(a, attn.kernel());
    var attn_one = try attn_k.Attn.init(a, &dev, .decode1);
    defer attn_one.deinit();
    try kernels.append(a, attn_one.kernel());
    var attn_control = try attn_k.Attn.init(a, &dev, .drop_slice);
    defer attn_control.deinit();
    try kernels.append(a, attn_control.kernel());
    var attn_grid = try attn_k.Attn.init(a, &dev, .old_grid);
    defer attn_grid.deinit();
    try kernels.append(a, attn_grid.kernel());
    var attn_exp = try attn_k.Attn.init(a, &dev, .exp_lanes);
    defer attn_exp.deinit();
    try kernels.append(a, attn_exp.kernel());
    // XPU_ATTN_PREF's composition on both caches, then each with its two planted controls
    const caches = std.enums.values(core.xpu_ref.prefix.Cache);
    const plants = std.enums.values(pref_k.Plant);
    var prefs: [caches.len * plants.len]pref_k.Pref = undefined;
    for (&prefs, 0..) |*x, i| x.* = try pref_k.Pref.init(a, &dev, caches[i % caches.len], plants[i / caches.len]);
    defer for (&prefs) |*x| x.deinit();
    for (&prefs) |*x| try kernels.append(a, x.kernel());
    var merges: [std.enums.values(merge_k.Variant).len]merge_k.Merge = undefined;
    for (&merges, std.enums.values(merge_k.Variant)) |*x, v| x.* = try merge_k.Merge.init(a, &dev, v);
    defer for (&merges) |*x| x.deinit();
    for (&merges) |*x| try kernels.append(a, x.kernel());
    var selector = try @import("contract_qsa_select.zig").Selector.init(a, &dev, false);
    defer selector.deinit();
    try kernels.append(a, selector.kernel());
    var selector_control = try @import("contract_qsa_select.zig").Selector.init(a, &dev, true);
    defer selector_control.deinit();
    try kernels.append(a, selector_control.kernel());
    var fast_sel = try @import("contract_flashnext_ctrl.zig").FastSelector.init(a, &dev, false);
    defer fast_sel.deinit();
    try kernels.append(a, fast_sel.kernel());
    var fast_sel_ctrl = try @import("contract_flashnext_ctrl.zig").FastSelector.init(a, &dev, true);
    defer fast_sel_ctrl.deinit();
    try kernels.append(a, fast_sel_ctrl.kernel());
    var moe_compact = try @import("contract_flashnext_compact.zig").Compact.init(a, &dev, false);
    defer moe_compact.deinit();
    try kernels.append(a, moe_compact.kernel());
    var moe_compact_ctrl = try @import("contract_flashnext_compact.zig").Compact.init(a, &dev, true);
    defer moe_compact_ctrl.deinit();
    try kernels.append(a, moe_compact_ctrl.kernel());
    var columns = try flashnext_partials.Columns.init(a, &dev, false);
    defer columns.deinit();
    try kernels.append(a, columns.kernel());
    var columns_control = try flashnext_partials.Columns.init(a, &dev, true);
    defer columns_control.deinit();
    try kernels.append(a, columns_control.kernel());
    var combine = try flashnext_partials.Combine.init(a, &dev, false);
    defer combine.deinit();
    try kernels.append(a, combine.kernel());
    var combine_control = try flashnext_partials.Combine.init(a, &dev, true);
    defer combine_control.deinit();
    try kernels.append(a, combine_control.kernel());
    var fp8_down: [std.enums.values(flashnext_fp8.Variant).len]flashnext_fp8.Down = undefined;
    for (&fp8_down, std.enums.values(flashnext_fp8.Variant)) |*x, v| x.* = try flashnext_fp8.Down.init(a, &dev, v);
    defer for (&fp8_down) |*x| x.deinit();
    for (&fp8_down) |*x| try kernels.append(a, x.kernel());
    var fp8_up: [std.enums.values(flashnext_fp8.Variant).len]flashnext_fp8.Up = undefined;
    for (&fp8_up, std.enums.values(flashnext_fp8.Variant)) |*x, v| x.* = try flashnext_fp8.Up.init(a, &dev, v);
    defer for (&fp8_up) |*x| x.deinit();
    for (&fp8_up) |*x| try kernels.append(a, x.kernel());
    var gdn_exact: [std.enums.values(flashnext_gdn.Variant).len]flashnext_gdn.GdnExact = undefined;
    for (&gdn_exact, std.enums.values(flashnext_gdn.Variant)) |*x, v| x.* = try flashnext_gdn.GdnExact.init(a, &dev, v);
    defer for (&gdn_exact) |*x| x.deinit();
    for (&gdn_exact) |*x| try kernels.append(a, x.kernel());
    var attns: [rows_k.registrations.len]rows_k.Attn = undefined;
    var made_attns: usize = 0;
    defer for (attns[0..made_attns]) |*x| x.deinit();
    for (rows_k.registrations) |o| {
        attns[made_attns] = try rows_k.Attn.init(a, &dev, o);
        made_attns += 1;
        try kernels.append(a, attns[made_attns - 1].kernel());
    }
    var preps: [prep_k.registrations.len]prep_k.Prep = undefined;
    var made_preps: usize = 0;
    defer for (preps[0..made_preps]) |*x| x.deinit();
    for (prep_k.registrations) |o| {
        preps[made_preps] = try prep_k.Prep.init(a, &dev, o.global, o.mode, o.plant);
        made_preps += 1;
        try kernels.append(a, preps[made_preps - 1].kernel());
    }
    var experts: [experts_k.registrations.len]experts_k.Matrix = undefined;
    var made_experts: usize = 0;
    defer for (experts[0..made_experts]) |*x| x.deinit();
    for (experts_k.registrations) |o| {
        experts[made_experts] = try experts_k.Matrix.init(a, &dev, o);
        made_experts += 1;
        try kernels.append(a, experts[made_experts - 1].kernel());
    }
    var pipes: [pipe_k.pipe_registrations.len]pipe_k.Pipe = undefined;
    var made_pipes: usize = 0;
    defer for (pipes[0..made_pipes]) |*x| x.deinit();
    for (pipe_k.pipe_registrations) |o| {
        pipes[made_pipes] = try pipe_k.Pipe.init(a, &dev, o);
        made_pipes += 1;
        try kernels.append(a, pipes[made_pipes - 1].kernel());
    }
    var prompts: [prompt_k.registrations.len]prompt_k.Prompt = undefined;
    var made_prompts: usize = 0;
    defer for (prompts[0..made_prompts]) |*x| x.deinit();
    for (prompt_k.registrations) |o| {
        prompts[made_prompts] = try prompt_k.Prompt.init(a, &dev, o);
        made_prompts += 1;
        try kernels.append(a, prompts[made_prompts - 1].kernel());
    }
    var sweep = try act_k.Sweep.init(a, &dev);
    defer sweep.deinit();
    try kernels.append(a, sweep.kernel());
    var combines: [2]act_k.Combine = undefined;
    var made_combines: usize = 0;
    defer for (combines[0..made_combines]) |*x| x.deinit();
    for ([_]bool{ false, true }) |plant| {
        combines[made_combines] = try act_k.Combine.init(a, &dev, plant);
        made_combines += 1;
        try kernels.append(a, combines[made_combines - 1].kernel());
    }
    var tables: [3]prep_k.Table = undefined;
    var made_tables: usize = 0;
    defer for (tables[0..made_tables]) |*x| x.deinit();
    for ([_][2]bool{ .{ false, false }, .{ true, false }, .{ false, true } }) |how| {
        tables[made_tables] = try prep_k.Table.init(a, &dev, how[0], how[1]);
        made_tables += 1;
        try kernels.append(a, tables[made_tables - 1].kernel());
    }
    const dense = @import("contract_ultra_dense.zig");
    var projections: [std.enums.values(dense.Op).len * 2]dense.Projection = undefined;
    var initialized: usize = 0;
    defer for (projections[0..initialized]) |*projection| projection.deinit();
    for (std.enums.values(dense.Op)) |op| {
        for ([_]bool{ false, true }) |control| {
            const p = &projections[initialized];
            p.* = try dense.Projection.init(a, &dev, op, control);
            initialized += 1;
            try kernels.append(a, p.kernel());
        }
    }
    var ultra = try @import("contract_tfqultra.zig").Combine.init(a, &dev, false);
    defer ultra.deinit();
    try kernels.append(a, ultra.kernel());
    var omitted_shared = try @import("contract_tfqultra.zig").Combine.init(a, &dev, true);
    defer omitted_shared.deinit();
    try kernels.append(a, omitted_shared.kernel());
    const flashnext_gdn_prefill = @import("contract_flashnext_gdn_prefill.zig");
    var gdn = try flashnext_gdn_prefill.Gdn.init(a, &dev, false);
    defer gdn.deinit();
    try kernels.append(a, gdn.kernel());
    var gdn_control = try flashnext_gdn_prefill.Gdn.init(a, &dev, true);
    defer gdn_control.deinit();
    try kernels.append(a, gdn_control.kernel());
    var glues: [glue_k.registrations.len]glue_k.Case = undefined;
    var made_glues: usize = 0;
    defer for (glues[0..made_glues]) |*x| x.deinit();
    for (glue_k.registrations) |o| {
        glues[made_glues] = try glue_k.Case.init(a, &dev, o);
        made_glues += 1;
        try kernels.append(a, glue_k.kernel(&glues[made_glues - 1], made_glues - 1));
    }
    var loops: [loop_k.registrations.len]loop_k.Case = undefined;
    var made_loops: usize = 0;
    defer for (loops[0..made_loops]) |*x| x.deinit();
    for (loop_k.registrations) |o| {
        loops[made_loops] = try loop_k.Case.init(a, &dev, o);
        made_loops += 1;
        try kernels.append(a, loop_k.kernel(&loops[made_loops - 1], made_loops - 1));
    }
    var dsparks: [dspark_k.registrations.len]dspark_k.Case = undefined;
    var made_dsparks: usize = 0;
    defer for (dsparks[0..made_dsparks]) |*x| x.deinit();
    for (dspark_k.registrations) |o| {
        dsparks[made_dsparks] = try dspark_k.Case.init(a, &dev, o);
        made_dsparks += 1;
        try kernels.append(a, dspark_k.kernel(&dsparks[made_dsparks - 1], made_dsparks - 1));
    }
    var visions: [vision_k.registrations.len]vision_k.Case = undefined;
    var made_visions: usize = 0;
    defer for (visions[0..made_visions]) |*x| x.deinit();
    for (vision_k.registrations) |o| {
        visions[made_visions] = try vision_k.Case.init(a, &dev, o);
        made_visions += 1;
        try kernels.append(a, vision_k.kernel(&visions[made_visions - 1], made_visions - 1));
    }
    var controls: [std.enums.values(controls_k.Which).len]controls_k.Control = undefined;
    for (&controls, std.enums.values(controls_k.Which)) |*x, w| x.* = try controls_k.Control.init(a, &dev, w);
    defer for (&controls) |*x| x.deinit();
    for (&controls) |*x| try kernels.append(a, x.kernel());
    var t: g.Tally = .{};
    const t0 = ms(init.io);
    try g.runAll(a, kernels.items, 0x6b63, &t);
    const t1 = ms(init.io);
    const lim = try gate5.table(a) + try live5.live(a, &dev);
    const t2 = ms(init.io);
    const tally = .{ t.kernels, t.passed, t.failed, t.known, t.controls, t.caught, t.missed, lim, t1 - t0, t2 - t1 };
    const card = if (core.xpu_limits.selectLiveXe(dev.ctx.gpu.props.deviceId)) |row| row.name else "unregistered";
    std.debug.print("SUMMARY {s} 0x{x} {d} kernels: {d} pass gates 1-4, {d} fail, {d} known findings; {d} controls: " ++
        "{d} red as planted, {d} missed; {d} limit problems; gates {d} ms, limits {d} ms\n", .{ card, dev.ctx.gpu.props.deviceId } ++ tally);
    return @intCast(t.problems() + lim);
}
