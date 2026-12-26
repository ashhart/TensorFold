//! tf-kernel-contract: every registered Metal kernel through gates 1-4, the planted controls, then gate 5's limits.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const contract = @import("contract");
const rows_k = @import("metal_rows.zig");
const affine_k = @import("metal_affine.zig");
const gather_k = @import("metal_affine_gather.zig");
const topk_k = @import("metal_topk.zig");
const ling_route = @import("metal_ling_route.zig");
const ling_mla = @import("metal_ling_mla.zig");
const tile_k = @import("metal_tile.zig");
const h3_topk = @import("metal_h3_topk.zig");
const drama3_k = @import("metal_drama3.zig");
const drama_nvfp4 = @import("metal_drama3_nvfp4.zig");
const drama_router = @import("metal_drama_router.zig");
const drama_combine = @import("metal_drama_combine.zig");
const drama_cfg = @import("metal_drama_cfg.zig");
const glm_eh_k = @import("metal_glm_eh.zig");
const pair_k = @import("metal_pair.zig");
const flash_pool = @import("metal_flashnext_pool.zig");
const flash = @import("metal_flashnext.zig");
const fsr = @import("metal_fsr.zig");
const flash_index = @import("metal_flashnext_index.zig");
const tfq3_dedup = @import("metal_flashnext_tfq3_dedup.zig");
const gemma = @import("metal_gemma4.zig");
const gemma_embed = @import("metal_gemma4_embed.zig");
const gemma_mixed = @import("metal_gemma4_mixed.zig");
const llama_k = @import("metal_llama_all.zig");
const g = contract.gates;
pub const tf_metal4 = true;
const opts = @import("metal_opts.zig");
const Reg = affine_k.Reg;
const common = [_]Reg{
    .{ .v = .{ .kind = .row, .bits = 4, .group = 64 }, .name = "metal row projection q4 g64" },
    .{ .v = .{ .kind = .row, .bits = 6, .group = 32 }, .name = "metal row projection q6 g32" },
    .{ .v = .{ .kind = .row, .bits = 8, .group = 64 }, .name = "metal row projection q8 g64" },
    .{ .v = .{ .kind = .row, .bits = 3, .group = 32 }, .name = "metal row projection q3 g32" },
    .{ .v = .{ .kind = .affine_mm, .bits = 4, .group = 64 }, .name = "metal affine_mm q4 g64" },
    .{ .v = .{ .kind = .affine_mm, .bits = 4, .group = 64, .f32_out = true }, .name = "metal affine_mm q4 g64 fp32 out" },
    .{ .v = .{ .kind = .affine_mm, .bits = 8, .group = 32 }, .name = "metal affine_mm q8 g32" },
    .{ .v = .{ .kind = .affine_mm, .bits = 8, .group = 64 }, .name = "metal affine_mm q8 g64" },
    .{ .v = .{ .kind = .simd, .bits = 4, .group = 64 }, .name = "metal simd_qmm q4 g64" },
    .{ .v = .{ .kind = .simd_bits, .bits = 3, .group = 64 }, .name = "metal simd_qmm_bits q3 g64" },
    .{ .v = .{ .kind = .simd_bits, .bits = 6, .group = 64 }, .name = "metal simd_qmm_bits q6 g64" },
    .{ .v = .{ .kind = .simd_bits, .bits = 8, .group = 64 }, .name = "metal simd_qmm_bits q8 g64" },
    .{ .v = .{ .kind = .lane, .bits = 6, .group = 32 }, .name = "metal lane projection q6 g32 sk1" },
    .{ .v = .{ .kind = .lane, .bits = 6, .group = 32, .sk = 4, .f32_out = true }, .name = "metal lane projection q6 g32 sk4 fp32 out" },
} ++ affine_k.half ++ affine_k.glm_m3 ++ affine_k.draft_twins;
/// The lane kernel takes every format on the M5's tensor units, and 6-bit groups of 32 alone before them.
fn wanted(o: opts.Opts, name: []const u8) bool {
    const only = o.only orelse return true;
    return std.mem.indexOf(u8, name, only) != null;
}
pub fn main(init: std.process.Init) !u8 {
    const a = std.heap.page_allocator;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    const o = opts.parse(args) catch return 2;
    if (o.rotary_long) std.debug.print("MODE rotary-long: FP64 references through position 1048639; pooling ends at the allocation limit\n", .{});
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const device = mtl.Device.init() catch |err| {
        if (err != error.NoDevice) return err;
        std.debug.print("SKIP Metal kernel contract: no Metal device\n", .{});
        return 0;
    };
    defer device.deinit();
    var receipt: ?std.json.Parsed(tf.flashnext_vision_contract.rotary_accuracy.Receipt) = null;
    defer if (receipt) |*value| value.deinit();
    var needs_receipt = false;
    for (std.enums.values(tf.flashnext_vision_contract.Which)) |w| {
        if (w != .mask and (wanted(o, tf.flashnext_vision_contract.name(w, false)) or wanted(o, tf.flashnext_vision_contract.name(w, true)))) needs_receipt = true;
    }
    if (o.gates and needs_receipt) {
        const deployment = @import("rotary_deployment.zig");
        receipt = deployment.load(a, init.io, o.rotary_accuracy, try deployment.current(a, init.io, device)) catch |err| {
            std.debug.print("rotary probes refuse this deployment: run tf-rotary-sweep and pass --rotary-accuracy FILE ({s})\n", .{@errorName(err)});
            return err;
        };
    }
    if (!o.gates and !o.repro) return @import("metal_limits_all.zig").run(a, init.io, device, o.limits, o.offline, o.only);
    const queue = try device.queue();
    defer queue.deinit();
    const tensor = device.tensorUnits();
    std.debug.print("tf-kernel-contract on {s} (applegpu_g{d}, tensor units {}), seed 0x{x}\n", .{ device.name(), device.generation(), tensor, o.seed });
    if (o.repro) {
        try @import("metal_repro.zig").affineInf(a, device, queue);
        try @import("metal_tfq5_moe_checks.zig").reproActInClamp(a, device, queue, o.seed);
        return 0;
    }
    if (o.gates) try @import("metal_fitq.zig").run(a, device, queue, o.only);
    if (o.gates) try @import("metal_delta_slots.zig").run(a, device, queue, o.only, o.seed);
    if (o.gates) try @import("metal_qwen4_dflash2.zig").run(a, device, queue, o.only);
    try gemma.requireComplete(gemma.entries);
    var gemma_list: std.ArrayList(*gemma.Probe) = .empty;
    defer {
        for (gemma_list.items) |p| {
            p.deinit();
            a.destroy(p);
        }
        gemma_list.deinit(a);
    }
    var kernels: std.ArrayList(g.Kernel) = .empty;
    var clef: @import("metal_clef.zig").Suite = .{};
    defer clef.deinit();
    try clef.collect(a, device, queue, o.only, &kernels);
    var tap_probes: [4]@import("metal_qwen4_tap_gather.zig").Probe = undefined;
    var tap_made: usize = 0;
    defer for (tap_probes[0..tap_made]) |*probe| probe.deinit();
    for ([_]bool{ false, true }) |scatter| for ([_]bool{ false, true }) |bad| {
        if (!wanted(o, @import("metal_qwen4_tap_gather.zig").Probe.name(scatter, bad))) continue;
        tap_probes[tap_made] = try @import("metal_qwen4_tap_gather.zig").Probe.init(a, device, queue, scatter, bad);
        tap_made += 1;
        try kernels.append(a, tap_probes[tap_made - 1].kernel());
    };
    try @import("metal_q27.zig").collectMixed(a, device, queue, o.only, &kernels);
    for (gemma.all_entries) |v| {
        if (!wanted(o, v.name)) continue;
        if (!@import("metal_support.zig").gemma(tensor, v.kind, v.name)) continue;
        try gemma.append(a, device, queue, v, false, &gemma_list, &kernels);
        if (v.geo.hidden == 5376 and (v.kind != 1 or std.mem.endsWith(u8, v.name, "sliding"))) {
            try gemma.append(a, device, queue, v, true, &gemma_list, &kernels);
        }
    }
    var embeddings: [24]gemma_embed.Probe = undefined;
    var embed_made: usize = 0;
    defer for (embeddings[0..embed_made]) |*p| p.deinit();
    for (gemma_embed.entries) |v| {
        if (!wanted(o, v.name)) continue;
        embeddings[embed_made] = try gemma_embed.Probe.init(a, device, queue, v);
        embed_made += 1;
    }
    for (embeddings[0..embed_made]) |*p| try kernels.append(a, p.kernel());
    var mixed = gemma_mixed.Probe.init(a, device, queue);
    defer mixed.deinit();
    if (wanted(o, mixed.kernel().spec.name) and @import("metal_support.zig").tensor(tensor, mixed.kernel().spec.name)) try kernels.append(a, mixed.kernel());
    try @import("metal_q27.zig").collectStack(a, device, queue, o.only, &kernels);
    var rows_list: std.ArrayList(*rows_k.Row) = .empty;
    var proj_list: std.ArrayList(*affine_k.Proj) = .empty;
    defer for (rows_list.items) |r| r.deinit();
    defer for (proj_list.items) |p| p.deinit();
    for (std.enums.values(rows_k.Which)) |w| {
        if (!wanted(o, rows_k.spec(w).name)) continue;
        const r = try a.create(rows_k.Row);
        r.* = try rows_k.Row.init(a, device, queue, w);
        errdefer r.deinit();
        try @import("contract").register(a, &rows_list, &kernels, r, r.kernel());
    }
    const w4a8_suite = try @import("metal_w4a8_nax.zig").Suite.create(a, device, queue, &kernels, o.only);
    defer w4a8_suite.destroy();
    var pair_suite = try pair_k.Suite.create(a, device, queue, &kernels, o.only);
    defer pair_suite.destroy();
    const bolt_suite = try @import("metal_bolt_main.zig").Suite.create(a, device, queue, &kernels, o.only);
    defer bolt_suite.destroy();
    var flash_list: [8]flash.Probe = undefined;
    var flash_made: usize = 0;
    defer for (flash_list[0..flash_made]) |*probe| probe.deinit();
    var pool_list: [6]flash_pool.Probe = undefined;
    var pool_made: usize = 0;
    defer for (pool_list[0..pool_made]) |*probe| probe.deinit();
    for (std.enums.values(tf.flashnext_vision_contract.Which)) |w| for ([_]f64{ 0, 4 }) |factor| {
        if ((w == .mask and factor != 0) or !wanted(o, tf.flashnext_vision_contract.name(w, factor > 1))) continue;
        if (tf.flashnext_vision_contract.isPool(w)) {
            pool_list[pool_made] = try flash_pool.Probe.init(a, device, queue, w);
            pool_list[pool_made].factor = factor;
            pool_list[pool_made].long_positions = o.rotary_long;
            pool_list[pool_made].accuracy = if (receipt) |*value| &value.value else null;
            pool_made += 1;
            try kernels.append(a, pool_list[pool_made - 1].kernel());
        } else {
            flash_list[flash_made] = try flash.Probe.init(a, device, queue, w);
            flash_list[flash_made].factor = factor;
            flash_list[flash_made].long_positions = o.rotary_long;
            flash_list[flash_made].accuracy = if (receipt) |*value| &value.value else null;
            flash_made += 1;
            try kernels.append(a, flash_list[flash_made - 1].kernel());
        }
    };
    var fsr_probes: [4]fsr.Probe = undefined;
    var fsr_made: usize = 0;
    defer for (fsr_probes[0..fsr_made]) |*probe| probe.deinit();
    for ([_]usize{ 4, 6 }) |bits| for ([_]bool{ false, true }) |control| {
        if (!wanted(o, fsr.Probe.name(bits, control))) continue;
        fsr_probes[fsr_made] = .{ .a = a, .device = device, .queue = queue, .bits = bits, .control = control };
        fsr_made += 1;
        try kernels.append(a, fsr_probes[fsr_made - 1].kernel());
    };
    var index_probes: [2]flash_index.Probe = undefined;
    var index_made: usize = 0;
    defer for (index_probes[0..index_made]) |*probe| probe.deinit();
    for ([_]bool{ false, true }) |control| {
        if (!wanted(o, flash_index.Probe.name(control))) continue;
        index_probes[index_made] = .{ .a = a, .device = device, .queue = queue, .control = control };
        index_made += 1;
        try kernels.append(a, index_probes[index_made - 1].kernel());
    }
    var dedup_probes: [std.enums.values(tfq3_dedup.Control).len]tfq3_dedup.Dedup = undefined;
    var dedup_made: usize = 0;
    defer for (dedup_probes[0..dedup_made]) |*probe| probe.deinit();
    for (std.enums.values(tfq3_dedup.Control)) |control| {
        if (!wanted(o, tfq3_dedup.name(control))) continue;
        dedup_probes[dedup_made] = tfq3_dedup.Dedup.init(a, device, queue, control) catch |err| {
            try kernels.append(a, .{ .spec = tfq3_dedup.spec(control), .ctx = undefined, .vt = undefined, .control = tfq3_dedup.gate(control), .init_error = err });
            continue;
        };
        dedup_made += 1;
        try kernels.append(a, dedup_probes[dedup_made - 1].kernel());
    }
    var d3norm: ?drama3_k.Norm = null;
    defer if (d3norm) |*n| n.deinit();
    if (wanted(o, drama3_k.spec().name)) {
        d3norm = try drama3_k.Norm.init(a, device, queue);
        try kernels.append(a, d3norm.?.kernel());
    }
    var d3projections: [std.enums.values(drama_nvfp4.Variant).len]drama_nvfp4.Proj = undefined;
    var d3projection_count: usize = 0;
    defer for (d3projections[0..d3projection_count]) |*p| p.deinit();
    for (std.enums.values(drama_nvfp4.Variant)) |v| {
        if (!wanted(o, drama_nvfp4.spec(v).name)) continue;
        d3projections[d3projection_count] = try drama_nvfp4.Proj.init(a, device, queue, v);
        d3projection_count += 1;
        try kernels.append(a, d3projections[d3projection_count - 1].kernel());
    }
    var d3routers: [std.enums.values(drama_router.Variant).len]drama_router.Router = undefined;
    var d3router_count: usize = 0;
    defer for (d3routers[0..d3router_count]) |*p| p.deinit();
    for (std.enums.values(drama_router.Variant)) |v| {
        if (!wanted(o, drama_router.spec(v).name)) continue;
        d3routers[d3router_count] = try drama_router.Router.init(a, device, queue, v);
        d3router_count += 1;
        try kernels.append(a, d3routers[d3router_count - 1].kernel());
    }
    var dsv41_routes = try @import("metal_dsv41_main.zig").Routes.create(a, device, queue, &kernels, o.only);
    defer dsv41_routes.destroy();
    var d3combines: [std.enums.values(drama_combine.Variant).len]drama_combine.Combine = undefined;
    var d3combine_count: usize = 0;
    defer for (d3combines[0..d3combine_count]) |*p| p.deinit();
    for (std.enums.values(drama_combine.Variant)) |v| {
        if (!wanted(o, drama_combine.spec(v).name)) continue;
        d3combines[d3combine_count] = try drama_combine.Combine.init(a, device, queue, v);
        d3combine_count += 1;
        try kernels.append(a, d3combines[d3combine_count - 1].kernel());
    }
    var d3mixes: [drama_cfg.gammas.len]drama_cfg.Mix = undefined;
    var d3mix_count: usize = 0;
    defer for (d3mixes[0..d3mix_count]) |*p| p.deinit();
    for (drama_cfg.gammas) |gamma| {
        if (!wanted(o, drama_cfg.spec(gamma).name)) continue;
        d3mixes[d3mix_count] = try drama_cfg.Mix.init(a, device, queue, gamma);
        d3mix_count += 1;
        try kernels.append(a, d3mixes[d3mix_count - 1].kernel());
    }
    var glm_eh: ?glm_eh_k.Nax = null;
    defer if (glm_eh) |*n| n.deinit();
    if (wanted(o, glm_eh_k.spec().name)) {
        glm_eh = try glm_eh_k.Nax.init(a, device, queue);
        try kernels.append(a, glm_eh.?.kernel());
    }
    var topk: ?topk_k.TopK = null;
    defer if (topk) |*t| t.deinit();
    if (wanted(o, topk_k.spec().name)) {
        topk = try topk_k.TopK.init(a, device, queue);
        try kernels.append(a, topk.?.kernel());
    }
    var ling: ?ling_route.Route = null;
    defer if (ling) |*x| x.deinit();
    if (wanted(o, ling_route.spec().name)) {
        ling = try ling_route.Route.init(a, device, queue);
        try kernels.append(a, ling.?.kernel());
    }
    var ling_mla_set = ling_mla.Suite{ .a = a, .device = device, .queue = queue };
    defer ling_mla_set.deinit();
    try ling_mla_set.collect(&kernels, o.only);
    var inkling2_suites: @import("metal_inkling2_main.zig").Suites = undefined;
    try inkling2_suites.init(a, device, queue, &kernels, o.only);
    defer inkling2_suites.deinit();
    for ([_][]const Reg{ &common, if (tensor) &@import("metal_lane_variants.zig").m5 else &.{} }) |list| for (list) |v| {
        if (!wanted(o, v.name)) continue;
        const p = try a.create(affine_k.Proj);
        p.* = try affine_k.Proj.init(a, device, queue, v.v, v.name);
        errdefer p.deinit();
        try @import("contract").register(a, &proj_list, &kernels, p, p.kernel());
    };
    var penalties = @import("metal_penalties.zig").Suite{ .a = a, .device = device, .queue = queue, .kernels = &kernels };
    defer penalties.deinit();
    try penalties.collect(o.only);
    var q8_exact = @import("metal_lane_q8.zig").Suite{ .a = a, .device = device, .queue = queue, .kernels = &kernels };
    defer q8_exact.deinit();
    if (tensor) try q8_exact.collect(o.only);
    var gathers: std.ArrayList(*gather_k.Gather) = .empty;
    defer {
        for (gathers.items) |x| {
            x.deinit();
            a.destroy(x);
        }
        gathers.deinit(a);
    }
    for (gather_k.registered) |v| {
        if (!tensor and !v.glm_m3_fast) continue;
        if (!wanted(o, gather_k.name(v))) continue;
        const p = try a.create(gather_k.Gather);
        errdefer a.destroy(p);
        p.* = try gather_k.Gather.init(a, device, queue, v);
        errdefer p.deinit();
        try @import("contract").register(a, &gathers, &kernels, p, p.kernel());
    }
    var qwen3_heads: @import("metal_qwen3_heads.zig").Suite = .{};
    defer qwen3_heads.deinit();
    try qwen3_heads.collect(a, device, queue, &kernels, o.only);
    var ane35_list: std.ArrayList(*@import("metal_qwen35_ane.zig").Probe) = .empty;
    defer {
        for (ane35_list.items) |p| {
            p.deinit();
            a.destroy(p);
        }
        ane35_list.deinit(a);
    }
    try @import("metal_qwen35_ane.zig").collect(a, device, queue, o.only, &kernels, &ane35_list);
    var llama_set = llama_k.Set{};
    defer llama_set.deinit(a);
    try llama_set.collect(a, device, queue, tensor, &kernels, o.only);
    var masked_values = @import("metal_masked_values.zig").Suite{ .a = a, .device = device, .queue = queue, .kernels = &kernels };
    defer masked_values.deinit();
    try masked_values.collect(o.only);
    var ricursive_set = @import("metal_ricursive_all.zig").Set{};
    defer ricursive_set.deinit(a);
    try ricursive_set.collect(a, device, queue, tensor, &kernels, o.only);
    var h3: @import("metal_h3.zig").Suite = .{ .a = a, .device = device, .queue = queue, .kernels = &kernels };
    defer h3.deinit();
    try h3.collect(o.only);
    var h3_top: ?h3_topk.TopK = null;
    defer if (h3_top) |*x| x.deinit();
    if (wanted(o, h3_topk.spec().name)) {
        h3_top = try h3_topk.TopK.init(a, device, queue);
        try kernels.append(a, h3_top.?.kernel());
    }
    var tile_p = try tf.tile_qmm.Pipelines.load(device);
    defer tile_p.deinit();
    var tiles: [2 * tf.tile_qmm.bit_widths.len]tile_k.Tile = undefined;
    var ntiles: usize = 0;
    defer for (tiles[0..ntiles]) |*x| x.deinit();
    for ([_]tile_k.Kind{ .tiles, .twin }) |kind| for (tf.tile_qmm.bit_widths) |bits| {
        const name = try std.fmt.allocPrint(a, "metal tile_qmm {s} q{d} g64", .{ if (kind == .tiles) "tiles" else "twin", bits });
        if (!wanted(o, name)) continue;
        tiles[ntiles] = tile_k.Tile.init(a, device, queue, &tile_p, kind, bits, name);
        ntiles += 1;
    };
    for (tiles[0..ntiles]) |*x| try kernels.append(a, x.kernel());
    var moe: @import("metal_moe.zig").Moe = .{};
    defer moe.deinit(a);
    try moe.collect(a, device, queue, o.only, &kernels);
    var row_wide: @import("metal_row_wide.zig").Suite = .{ .a = a, .device = device, .queue = queue, .kernels = &kernels };
    defer row_wide.deinit();
    try row_wide.collect(o.only);
    var glm_windows: @import("metal_glm_rows.zig").Suite = .{ .a = a, .device = device, .queue = queue, .kernels = &kernels };
    defer glm_windows.deinit();
    try glm_windows.collect(o.only);
    var glm_launches = @import("metal_glm_launch.zig").Suite.init(a, device, queue, &kernels);
    defer glm_launches.deinit();
    try glm_launches.collect(o.only);
    var glm_tap = try @import("metal_glm_tap_ring.zig").Suite.create(a, device, queue, &kernels, o.only);
    defer glm_tap.destroy();
    var core_rows = try @import("metal_core_rows.zig").Suite.create(a, device, queue, &kernels, o.only);
    defer core_rows.destroy();
    const core_ewd = try @import("metal_core_entropy.zig").Suite.create(a, device, queue, &kernels, o.only);
    defer core_ewd.destroy();
    var core_glue = try @import("metal_core_glue.zig").Suite.create(a, device, queue, &kernels, o.only);
    defer core_glue.destroy();
    var core_fp4 = try @import("metal_core_fp4.zig").Suite.create(a, device, queue, &kernels, o.only);
    defer core_fp4.destroy();
    var core_sel = try @import("metal_core_sel.zig").Suite.create(a, device, queue, &kernels, o.only);
    defer core_sel.destroy();
    const core_exl3 = try @import("metal_core_exl3_nax.zig").Suite.create(a, device, queue, &kernels, o.only);
    defer core_exl3.destroy();
    var glm_dflash_opt = try @import("metal_glm_dflash_opt.zig").Suite.create(a, device, queue, &kernels, o.only);
    defer glm_dflash_opt.destroy();
    var glm_dflash_head: @import("metal_glm_dflash_head.zig").Suite = .{ .a = a, .device = device, .queue = queue, .kernels = &kernels };
    defer glm_dflash_head.deinit();
    try glm_dflash_head.collect(o.only);
    var glm_dflash_attention: @import("metal_glm_dflash_attention.zig").Suite = .{ .a = a, .device = device, .queue = queue, .kernels = &kernels };
    defer glm_dflash_attention.deinit();
    try glm_dflash_attention.collect(o.only);
    var glm_dflash_topk: @import("metal_glm_dflash_topk.zig").Suite = .{ .a = a, .device = device, .queue = queue, .kernels = &kernels };
    defer glm_dflash_topk.deinit();
    try glm_dflash_topk.collect(o.only);
    var glm_dflash_accept: @import("metal_glm_dflash_accept.zig").Suite = .{ .a = a, .device = device, .queue = queue, .kernels = &kernels };
    defer glm_dflash_accept.deinit();
    try glm_dflash_accept.collect(o.only);
    var glm_dflash_follow: @import("metal_glm_dflash_follow.zig").Suite = .{ .a = a, .device = device, .queue = queue, .kernels = &kernels };
    defer glm_dflash_follow.deinit();
    try glm_dflash_follow.collect(o.only);
    var glm_mtp_opt = try @import("metal_glm_mtp_opt.zig").Suite.create(a, device, queue, &kernels, o.only);
    defer glm_mtp_opt.destroy();
    var glm_ep: @import("metal_glm_ep.zig").Suite = .{ .a = a, .device = device, .queue = queue };
    defer glm_ep.deinit();
    try glm_ep.collect(&kernels, o.only);
    var flint: @import("metal_flint.zig").Suite = .{ .a = a, .device = device, .queue = queue, .kernels = &kernels };
    defer flint.deinit();
    try flint.collect(o.only);
    var hy4: @import("metal_hy4.zig").Suite = .{ .a = a, .device = device, .queue = queue, .kernels = &kernels };
    defer hy4.deinit();
    try hy4.collect(o.only);
    var nemotron_experts: @import("metal_nemotron_experts.zig").Suite = .{ .a = a, .device = device, .queue = queue, .kernels = &kernels };
    defer nemotron_experts.deinit();
    try nemotron_experts.collect(o.only);
    var nemotron_pages: @import("metal_nemotron_pages.zig").Suite = .{ .a = a, .device = device, .queue = queue, .kernels = &kernels };
    defer nemotron_pages.deinit();
    try nemotron_pages.collect(o.only);
    var nemotron_attention: @import("metal_nemotron_attention.zig").Suite = .{ .a = a, .device = device, .queue = queue, .kernels = &kernels };
    defer nemotron_attention.deinit();
    try nemotron_attention.collect(o.only);
    var nemotron_decode: @import("metal_nemotron_decode.zig").Suite = .{ .a = a, .device = device, .queue = queue, .kernels = &kernels };
    defer nemotron_decode.deinit();
    try nemotron_decode.collect(o.only);
    var nemotron_prompt: @import("metal_nemotron_prompt_range.zig").Suite = .{ .a = a, .device = device, .queue = queue, .kernels = &kernels };
    defer nemotron_prompt.deinit();
    try nemotron_prompt.collect(o.only);
    var flashnext_attn: @import("metal_flashnext_attn.zig").Suite = .{ .a = a, .device = device, .queue = queue, .kernels = &kernels };
    defer flashnext_attn.deinit();
    try flashnext_attn.collect(o.only);
    var flashnext_35b = try @import("metal_flashnext_35b.zig").Suite.create(a, device, queue, &kernels, o.only);
    defer flashnext_35b.destroy();
    var flashnext_ane: @import("metal_flashnext_ane.zig").Suite = .{ .a = a, .device = device, .queue = queue, .kernels = &kernels };
    defer flashnext_ane.deinit();
    try flashnext_ane.collect(o.only);
    var spark25_attention: @import("metal_spark25_attention.zig").Suite = .{ .a = a, .device = device, .queue = queue, .kernels = &kernels };
    defer spark25_attention.deinit();
    try spark25_attention.collect(o.only);
    var gemma_attention: @import("metal_gemma4_attention.zig").Suite = .{ .a = a, .device = device, .queue = queue, .kernels = &kernels };
    defer gemma_attention.deinit();
    try gemma_attention.collect(o.only);
    var gemma_glu: @import("metal_gemma4_glu.zig").Suite = .{ .a = a, .device = device, .queue = queue, .kernels = &kernels };
    defer gemma_glu.deinit();
    try gemma_glu.collect(o.only);
    var nemotron_unroll: @import("metal_nemotron_unroll.zig").Suite = .{ .a = a, .device = device, .queue = queue, .kernels = &kernels };
    defer nemotron_unroll.deinit();
    try nemotron_unroll.collect(o.only);
    var ios: @import("metal_q27_attn_io.zig").Suite = .{ .a = a, .device = device, .queue = queue, .kernels = &kernels };
    defer ios.deinit();
    try ios.collect(o.only);
    var out_sums: @import("metal_q27_out_sums.zig").Suite = .{ .a = a, .device = device, .queue = queue, .kernels = &kernels };
    defer out_sums.deinit();
    try out_sums.collect(o.only);
    var attn_rows: @import("metal_q27_attn_rows.zig").Suite = .{ .a = a, .device = device, .queue = queue, .kernels = &kernels };
    defer attn_rows.deinit();
    try attn_rows.collect(o.only);
    var q27_bytes: @import("metal_q27_bytes.zig").Suite = .{ .a = a, .device = device, .queue = queue, .kernels = &kernels };
    defer q27_bytes.deinit();
    try q27_bytes.collect(o.only);
    var minimax: @import("metal_minimax.zig").Suite = .{ .a = a, .device = device, .queue = queue, .kernels = &kernels };
    defer minimax.deinit();
    try minimax.collect(o.only);
    var uocr: @import("metal_uocr.zig").Suite = .{ .a = a, .device = device, .queue = queue, .kernels = &kernels };
    defer uocr.deinit();
    try uocr.collect(o.only);
    var mma_operand: @import("metal_mma_operand.zig").Suite = .{ .a = a, .device = device, .queue = queue, .kernels = &kernels };
    defer mma_operand.deinit();
    try mma_operand.collect(o.only);
    var nemotron_ssd: @import("metal_nemotron_ssd_gemm.zig").Suite = .{ .a = a, .device = device, .queue = queue, .kernels = &kernels };
    defer nemotron_ssd.deinit();
    try nemotron_ssd.collect(o.only);
    var attention_pv: @import("metal_attention_pv.zig").Suite = .{};
    defer attention_pv.deinit();
    try attention_pv.collect(a, device, queue, &kernels, o.only);
    const flash_grouped = @import("metal_flashnext_grouped.zig");
    var grouped_probes: [8]flash_grouped.Probe = undefined;
    var grouped_made: usize = 0;
    defer for (grouped_probes[0..grouped_made]) |*probe| probe.deinit();
    for ([_]bool{ false, true }) |mb2| for ([_]bool{ false, true }) |indexed| for ([_]bool{ false, true }) |control| {
        if (!wanted(o, flash_grouped.Probe.name(control, indexed, mb2))) continue;
        grouped_probes[grouped_made] = .{ .a = a, .device = device, .queue = queue, .control = control, .indexed = indexed, .mb2 = mb2 };
        grouped_made += 1;
        try kernels.append(a, grouped_probes[grouped_made - 1].kernel());
    };
    const flash_prompt_index = @import("metal_flashnext_prompt_index.zig");
    var prompt_index_probes: [2]flash_prompt_index.Probe = undefined;
    var prompt_index_made: usize = 0;
    defer for (prompt_index_probes[0..prompt_index_made]) |*probe| probe.deinit();
    for ([_]bool{ false, true }) |control| {
        if (!wanted(o, flash_prompt_index.Probe.name(control))) continue;
        prompt_index_probes[prompt_index_made] = .{ .a = a, .device = device, .queue = queue, .control = control };
        prompt_index_made += 1;
        try kernels.append(a, prompt_index_probes[prompt_index_made - 1].kernel());
    }
    const weight_only = @import("metal_weight_only.zig");
    const weight_source = try weight_only.text(a);
    defer a.free(weight_source);
    var weight_kernels = try weight_only.Kernels.loadWithOptions(device, weight_source, true, .{ .fast = true, .fused_argmax = true });
    defer weight_kernels.deinit();
    var weight_cases: [weight_only.count]weight_only.Case = undefined;
    const weight_made = try weight_only.collect(a, device, queue, &weight_kernels, &weight_cases, &kernels, o.only);
    defer for (weight_cases[0..weight_made]) |*case| case.deinit();
    const fused_argmax = try @import("metal_weight_only_fast.zig").Suite.create(a, device, queue, &weight_kernels, &kernels, o.only);
    defer fused_argmax.destroy();
    const weight_wide = try @import("metal_weight_only_wide.zig").Set.create(a, device, queue, &kernels, o.only);
    defer weight_wide.destroy();
    const hc = @import("metal_hc_activation.zig");
    const hc_source = try hc.text(a);
    defer a.free(hc_source);
    var hc_kernels = try hc.Kernels.load(device, hc_source, true);
    defer hc_kernels.deinit();
    var hc_cases: [hc.count]hc.Case = undefined;
    try hc.collect(a, device, queue, &hc_kernels, &hc_cases, &kernels, o.only);
    defer for (&hc_cases) |*case| case.deinit();
    const pointwise = @import("metal_hc_pointwise.zig");
    const pointwise_source = try pointwise.text(a);
    defer a.free(pointwise_source);
    var pointwise_kernels = try pointwise.Kernels.load(device, pointwise_source, true);
    defer pointwise_kernels.deinit();
    var pointwise_cases: [pointwise.count]pointwise.Case = undefined;
    try pointwise.collect(a, device, queue, &pointwise_kernels, &pointwise_cases, &kernels, o.only);
    defer for (&pointwise_cases) |*case| case.deinit();
    var qwen4_suites = try @import("metal_qwen4_main.zig").Suites.create(a, device, queue, &kernels, o.only);
    defer qwen4_suites.destroy();
    const moss_image = try @import("metal_moss_image.zig").Suite.create(a, device, queue, &kernels, o.only);
    defer moss_image.destroy();
    const moss_image_decoder = try @import("metal_moss_image_decoder.zig").Suite.create(a, device, queue, &kernels, o.only);
    defer moss_image_decoder.destroy();
    const dspine = try @import("metal_qwen27_dspine.zig").Suite.create(a, device, queue, &kernels, o.only);
    defer dspine.destroy();
    var h3_image_suites = try @import("metal_h3_image_suites.zig").Suites.create(a, device, queue, &kernels, o.only);
    defer h3_image_suites.destroy();
    var dsv41_suites = try @import("metal_dsv41_main.zig").Suites.create(a, device, queue, &kernels, o.only);
    defer dsv41_suites.destroy();
    var nemochonk_dsa = try @import("metal_nemochonk_dsa.zig").Suite.create(a, device, queue, &kernels, o.only);
    defer nemochonk_dsa.destroy();
    var steer: @import("metal_qwen27_steer.zig").Suite = .{ .a = a, .device = device, .queue = queue, .kernels = &kernels };
    defer steer.deinit();
    try steer.collect(o.only, o.gates, o.seed);
    const sn_mhc = try @import("metal_sensenova_mhc.zig").Suite.create(a, device, queue, &kernels, o.only);
    defer sn_mhc.destroy();
    var sn_lin = @import("metal_sensenova_linear.zig").Suite{ .a = a, .device = device, .queue = queue, .kernels = &kernels };
    defer sn_lin.deinit();
    try sn_lin.collect(o.only);
    const idol = try @import("metal_idol.zig").Suite.create(a, device, queue, &kernels, o.only);
    defer idol.destroy();
    const idol_decoder = try @import("metal_idol_decoder.zig").Suite.create(a, device, queue, &kernels, o.only);
    defer idol_decoder.destroy();
    const idol_vae = try @import("metal_idol_vae.zig").Suite.create(a, device, queue, &kernels, o.only);
    defer idol_vae.destroy();
    const glm_prompt = try @import("metal_glm_prompt.zig").Suite.create(a, device, queue, &kernels, o.only);
    defer glm_prompt.destroy();
    const idol_dino = try @import("metal_idol_dino.zig").Suite.create(a, device, queue, &kernels, o.only);
    defer idol_dino.destroy();
    const idol_birefnet = try @import("metal_idol_birefnet.zig").Suite.create(a, device, queue, &kernels, o.only);
    defer idol_birefnet.destroy();
    const gemma_exlr8 = try @import("metal_gemma_exlr8.zig").Suite.create(a, device, queue, &kernels, o.only);
    defer gemma_exlr8.destroy();
    const exlr8_v4 = try @import("metal_exlr8_v4.zig").Suite.create(a, device, queue, &kernels, o.only);
    defer exlr8_v4.destroy();
    var mc_suite = try @import("metal_mistral_contrastive.zig").Suite.create(a, device, queue, tensor, &kernels, o.only);
    defer mc_suite.destroy();
    const qwen3_asr = try @import("metal_qwen3_asr.zig").Suite.create(a, device, queue, &kernels, o.only);
    defer qwen3_asr.destroy();
    const vision_heads = try @import("metal_vision_heads.zig").Suite.create(a, device, queue, &kernels, o.only);
    defer vision_heads.destroy();
    var dory_suite: @import("metal_dory.zig").Suite = .{ .a = a, .device = device, .queue = queue, .kernels = &kernels };
    defer dory_suite.deinit();
    try dory_suite.collect(o.only);
    var zonos3: @import("metal_zonos3.zig").Suite = .{ .a = a, .device = device, .queue = queue, .kernels = &kernels };
    defer zonos3.deinit();
    try zonos3.collect(o.only);
    var gguf_row: @import("metal_gguf_row.zig").Suite = .{ .a = a, .device = device, .queue = queue, .kernels = &kernels };
    defer gguf_row.deinit();
    try gguf_row.collect(o.only);
    const mlx_tf_tfq5_moe = try @import("metal_tfq5_moe.zig").Suite.create(a, device, queue, &kernels, o.only);
    defer mlx_tf_tfq5_moe.destroy();
    const mg_exl3 = try @import("metal_muse_glimmer_exl3.zig").Suite.create(a, device, queue, &kernels, o.only);
    defer mg_exl3.destroy();
    const mg_attn = try @import("metal_muse_glimmer_attn.zig").Suite.create(a, device, queue, &kernels, o.only);
    defer mg_attn.destroy();
    var nc_suites = try @import("metal_nemochonk_suites.zig").Suites.create(a, device, queue, &kernels, o.only);
    defer nc_suites.destroy();
    const utq_proj = try @import("metal_utq_proj.zig").Suite.create(a, device, queue, &kernels, o.only);
    defer utq_proj.destroy();
    try @import("metal_selection.zig").validate(o.only, kernels.items);
    var t: g.Tally = .{};
    const t0 = std.Io.Clock.awake.now(init.io);
    if (o.gates) {
        try g.runAll(a, kernels.items, o.seed, &t);
        if (try inkling2_suites.loop.multiRole(o.seed) != 0) return 1;
        for (flash_list[0..flash_made]) |*probe| try probe.rowCountInvariant();
        try dsv41_suites.gates(init.io, o.seed, &t);
        t.failed += try @import("metal_inkling2_wide.zig").run(a, device, queue, o.only);
        t.failed += try @import("metal_inkling2_decode_exact.zig").run(a, device, queue, o.only);
        t.failed += try @import("metal_inkling2_mma_decode_exact.zig").run(a, device, queue, o.only);
        t.failed += try @import("metal_weight_only_fast.zig").run(a, device, queue, o.only);
        try @import("metal_weight_only_wide_paired.zig").gates(a, device, queue, &weight_wide.kernels, o.only, o.seed, &t);
        if (try sn_mhc.invariance(o.seed) != 0) return 1;
        if (wanted(o, "sensenova")) try sn_lin.rowCountInvariant();
        try inkling2_suites.slidingZeroUlp(o.seed, o.only);
        try @import("metal_tfq5_moe_checks.zig").gates(mlx_tf_tfq5_moe, o.seed);
        try @import("metal_gemma4_fuse_rows.zig").gates(a, device, queue, o.only, o.seed, &t);
        t.failed += try nc_suites.checkPost(o.seed);
        t.failed += try @import("metal_utq_fixtures.zig").run(a, init.io, device, queue, o.only);
    }
    const t1 = std.Io.Clock.awake.now(init.io);
    const lim: usize = if (o.limits) try @import("metal_limits_all.zig").gate(a, init.io, device, o.offline, o.only) else 0;
    const t2 = std.Io.Clock.awake.now(init.io);
    std.debug.print("SUMMARY {d} kernels: {d} pass gates 1-4, {d} fail, {d} known findings; {d} controls: {d} red as planted, {d} missed; {d} limit problems; gates {d} ms, limits {d} ms\n", .{ t.kernels, t.passed, t.failed, t.known, t.controls, t.caught, t.missed, lim, @divTrunc(t0.durationTo(t1).toNanoseconds(), std.time.ns_per_ms), @divTrunc(t1.durationTo(t2).toNanoseconds(), std.time.ns_per_ms) });
    return if (t.problems() + lim == 0) 0 else 1;
}
