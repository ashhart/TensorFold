//! tf-hip-kernel-contract: HIP kernels through gates 1-4, controls and gate 5; `image`: one family; `limits DIR`.
const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const controls = @import("hip_controls");
const gate5 = @import("contract_limits.zig");
const families = @import("contract_families.zig");
const select = @import("contract_select.zig");
const rows_k = @import("contract_rows.zig");
const wide_k = @import("contract_rms_wide.zig");
const stream_k = @import("contract_stream.zig");
const mamba_k = @import("contract_mamba.zig");
const scan_k = @import("contract_scan.zig");
const moe_k = @import("contract_nemo_moe.zig");
const walk_k = @import("contract_walk.zig");
const walk_rows_k = @import("contract_walk_rows.zig");
const apply_rows_k = @import("contract_apply_rows.zig");
const prefill_k = @import("contract_prefill.zig");
const add_rms_k = @import("contract_add_rms.zig");
const tail_k = @import("contract_tail.zig");
const window_k = @import("contract_window.zig");
const relu2_k = @import("contract_relu2.zig");
const kv_k = @import("contract_kv_write.zig");
const tap_k = @import("contract_tap.zig");
const draft_k = @import("contract_draft.zig");
const draft_fused_k = @import("contract_draft_fused.zig");
const exl3_k = @import("contract_exl3.zig");
// The image entries in contract_families also run EXL3 list/screen, exl3_hc, and exl3_mul24.
const exl3_routed_k = @import("contract_exl3_routed.zig");
const topk512_k = @import("contract_dsv41_topk512.zig");
const dsv41_route_k = @import("contract_dsv41_route.zig");
const argmax_k = @import("contract_argmax.zig");
const pair_k = @import("contract_relu2_pair.zig");
const heads_rows_k = @import("contract_heads_rows.zig");
const dense_k = @import("contract_dense.zig");
const nvfp4_k = @import("contract_nvfp4.zig");
const nvfp4_routed_k = @import("contract_nvfp4_routed.zig");
const nvfp4_wmma_k = @import("contract_nvfp4_wmma.zig");
const dense12_k = @import("contract_dense_wmma12.zig");
const silu_k = @import("contract_silu_fuse.zig");
const gate_k = @import("contract_moe_gate.zig");
const router_k = @import("contract_router.zig");
const route_k = @import("contract_route.zig");
const index_k = @import("contract_flashnext_index.zig");
const kit = @import("contract_kit.zig");
const item_k = @import("contract_wmma_item.zig");
const affine12_k = @import("contract_affine_wmma12.zig");
const embed_k = @import("contract_embed.zig");
const head_k = @import("contract_head.zig");
const columns_k = @import("contract_columns.zig");
const vision_k = @import("contract_vision.zig");
const full_k = @import("contract_vision_attention.zig");
const text_k = @import("contract_dense_text.zig");
const vl_k = @import("contract_vl.zig");
const pos_k = @import("contract_vl_position.zig");
const sparse_k = @import("contract_sparse_lanes.zig");
const sparse_batch_k = @import("contract_sparse_lanes_batch.zig");
const ple_anchor_k = @import("contract_ple_anchor.zig");
const skew_k = @import("contract_wmma_skew.zig");
const idx_k = @import("contract_idx_scores.zig");
const items_k = @import("contract_stream_items.zig");
const mapped_k = @import("contract_mapped.zig");

const g = core.contract.gates;
const RunMode = enum { all, host_offload };

fn resetMappedEmbed(ctx: *anyopaque) anyerror!void {
    const fixture: *embed_k.Embed = @ptrCast(@alignCast(ctx));
    return fixture.rig.resetChecked();
}

fn resetMappedHead(ctx: *anyopaque) anyerror!void {
    const fixture: *head_k.Head = @ptrCast(@alignCast(ctx));
    return fixture.rig.resetChecked();
}

pub fn main(init: std.process.Init) !u8 {
    const a = init.gpa;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len == 1) {
        var bad: []const u8 = "";
        select.validateAll(a, &families.entries, &core.contract.hip_records.records, &bad) catch |err| {
            if (err == error.OutOfMemory) return err;
            std.debug.print("FAIL kernel-contract: {s} ({s})\n", .{ select.explain(err), bad });
            return 2;
        };
        return if (try run(a, init.io, .all) > 0) 1 else 0;
    }
    if (args.len == 2 and std.mem.eql(u8, args[1], "host-offload"))
        return if (try run(a, init.io, .host_offload) > 0) 1 else 0;
    const image_args = args.len == 3 or args.len == 4;
    if (image_args and std.mem.eql(u8, args[1], "image")) return image(a, init.io, args[2], if (args.len == 4) args[3] else "full");
    if (args.len != 3 or !std.mem.eql(u8, args[1], "limits")) {
        std.debug.print("usage: tf-hip-kernel-contract [host-offload | image GROUP [smoke|full] | limits DIR]\n", .{});
        return 2;
    }
    const n = try gate5.objects(a, init.io, args[2]);
    if (n > 0) {
        std.debug.print("FAIL kernel-contract-limits: {d} problems\n", .{n});
        return 1;
    }
    std.debug.print("PASS kernel-contract-limits: every registered launch fits gfx1030, gfx1100, gfx1151 and " ++
        "gfx1201, every record current, every control red\n", .{});
    return 0;
}

/// `image GROUP [smoke|full]`: the entry's own gates 1-4, then gate 5 on its records; returns the exit status.
fn image(a: std.mem.Allocator, io: std.Io, group_name: []const u8, profile_name: []const u8) !u8 {
    const profile = std.meta.stringToEnum(families.Profile, profile_name) orelse {
        std.debug.print("FAIL image {s}: the profile is smoke or full, not {s}\n", .{ group_name, profile_name });
        return 2;
    };
    var bad: []const u8 = "";
    const sel = select.resolve(a, &families.entries, &core.contract.hip_records.records, group_name, &bad) catch |err| {
        if (err == error.OutOfMemory) return err;
        std.debug.print("FAIL image {s}: {s} ({s})\n", .{ group_name, select.explain(err), bad });
        if (err == error.UnknownGroup) {
            std.debug.print("groups:", .{});
            for (@typeInfo(hip.kernels.Group).@"enum".field_names) |name| std.debug.print(" {s}", .{name});
            std.debug.print("\n", .{});
        }
        return 2;
    };
    defer a.free(sel.records);
    var built: usize = hip.kernels.images[@backingInt(sel.entry.group)].len;
    _ = &built; // runtime-known, so a stub build still compiles all that follows
    if (built == 0) {
        std.debug.print("FAIL image {s}: built without hipcc, so no gate is proven\n", .{group_name});
        return 1;
    }
    var r = try hip.Runtime.open();
    defer r.close();
    var ctx = try hip.Context.init(&r, 0);
    defer ctx.deinit();
    var arch_buffer: [256]u8 = undefined;
    const arch = try hip.Device.archName(&r, 0, &arch_buffer);
    if (!select.runsOn(hip.kernels.arch, arch)) {
        const say = "FAIL image {s}: this GPU is {s}, the kernels are built for {s}\n";
        std.debug.print(say, .{ group_name, arch, hip.kernels.arch });
        return 1;
    }
    if (sel.entry.wmma12_only) {
        const wmma12 = if (hip.Caps.of(arch)) |v| v.matrix == .wmma12 else false;
        if (!wmma12) {
            std.debug.print("FAIL image {s}: served on gfx12 only (this GPU is {s})\n", .{ group_name, arch });
            return 1;
        }
    }
    const t0 = ms(io);
    const t = try sel.entry.run(a, io, profile);
    const t1 = ms(io);
    const lim = try gate5.tableOf(a, sel.records) + try gate5.liveOf(a, &r, ctx, arch, sel.records);
    const t2 = ms(io);
    const tally = .{ t.kernels, t.passed, t.failed, t.known, t.controls, t.caught, t.missed, lim, t1 - t0, t2 - t1 };
    std.debug.print("SUMMARY {s} HIP {t}: {d} kernels: {d} pass gates 1-4, {d} fail, {d} known findings; {d} controls: " ++
        "{d} red as planted, {d} missed; {d} limit problems; gates {d} ms, limits {d} ms\n", .{ group_name, profile } ++ tally);
    return select.verdict(t, lim);
}

fn ms(io: std.Io) i96 {
    return @divTrunc(std.Io.Clock.awake.now(io).toNanoseconds(), std.time.ns_per_ms);
}

/// Gates 1-4 on every registered HIP kernel, each control and every family entry, then gate 5; returns the problems.
fn run(a: std.mem.Allocator, io: std.Io, run_mode: RunMode) !usize {
    var built: [2]usize = .{ hip.kernels.images[0].len, controls.bytes.len };
    _ = &built; // runtime-known, so a stub build still compiles all that follows
    if (built[0] == 0 or built[1] == 0) {
        std.debug.print("FAIL kernel-contract: built without hipcc, so no gate is proven\n", .{});
        return 1;
    }
    var r = try hip.Runtime.open();
    defer r.close();
    var ctx = try hip.Context.init(&r, 0);
    defer ctx.deinit();
    var arch_buffer: [256]u8 = undefined;
    const arch = try hip.Device.archName(&r, 0, &arch_buffer);
    if (!select.runsOn(hip.kernels.arch, arch)) {
        const say = "FAIL kernel-contract: this GPU is {s}, the kernels are built for {s}\n";
        std.debug.print(say, .{ arch, hip.kernels.arch });
        return 1;
    }
    var s = try hip.Stream.init(&r);
    defer s.deinit();
    if (run_mode == .host_offload) {
        var l = try hip.Launcher.load(&r, .{ .products = .{ .gfx12 = true } }, hip.kernels.images);
        defer l.unload();
        return mapped_k.runStrict(a, io, &r, ctx, s, &l);
    }
    var l = try hip.Launcher.load(&r, .{ .idx_wmma = true, .products = .{ .gfx12 = true } }, hip.kernels.images);
    defer l.unload();
    const mapping_supported = switch (mapped_k.probe(&r, s, &l)) {
        .ready => true,
        .unavailable => |info| blk: {
            std.debug.print("N/A  mapped HIP host memory {t} at {s}: {s}\n", .{ info.kind, info.operation, info.detail });
            break :blk false;
        },
        .failed => |info| {
            std.debug.print("FAIL mapped HIP host memory probe {s}: {s}\n", .{ info.operation, info.detail });
            return 1;
        },
    };
    var ctl = try hip.Module.load(&r, &controls.bytes);
    defer ctl.unload();
    var kernels: std.ArrayList(g.Kernel) = .empty;
    defer kernels.deinit(a);
    var mapped_kernels: std.ArrayList(mapped_k.OptionalCase) = .empty;
    defer mapped_kernels.deinit(a);
    const which = comptime std.enums.values(rows_k.Which);
    var row_list: [which.len]rows_k.Row = undefined;
    var nrows: usize = 0;
    defer for (row_list[0..nrows]) |*x| x.deinit();
    for (which) |w| {
        row_list[nrows] = try rows_k.Row.init(a, &r, s, &l, ctl, w);
        nrows += 1;
    }
    for (row_list[0..nrows]) |*x| try kernels.append(a, x.kernel());
    var mambas: [3]mamba_k.Mamba = undefined;
    for (&mambas, std.enums.values(mamba_k.Which)) |*m, w| m.* = .init(a, &r, s, &l, w);
    defer for (&mambas) |*m| m.deinit();
    for (&mambas) |*m| try kernels.append(a, m.kernel());
    var scans: [2]scan_k.Scan = undefined;
    for (&scans, std.enums.values(scan_k.Part)) |*m, p| m.* = .init(a, &r, s, &l, p);
    defer for (&scans) |*m| m.deinit();
    for (&scans) |*m| try kernels.append(a, m.kernel());
    var picks: [3]moe_k.Moe = undefined;
    for (&picks, [_]moe_k.Which{ .pass, .rank, .localize }) |*m, w| m.* = .init(a, &r, s, &l, w);
    defer for (&picks) |*m| m.deinit();
    for (&picks) |*m| try kernels.append(a, m.kernel());
    var moes: [3]moe_k.Moe = undefined;
    for (&moes, [_]moe_k.Which{ .relu2, .combine, .combine_f32 }) |*m, w| m.* = .init(a, &r, s, &l, w);
    defer for (&moes) |*m| m.deinit();
    for (&moes) |*m| try kernels.append(a, m.kernel());
    var products: [2]nvfp4_k.Product = undefined;
    for (&products, std.enums.values(nvfp4_k.Which)) |*p, w| p.* = .init(a, &r, s, &l, w);
    defer for (&products) |*p| p.deinit();
    for (&products) |*p| try kernels.append(a, p.kernel());
    var nvfp4_routed: [std.enums.values(nvfp4_routed_k.Mode).len]nvfp4_routed_k.Routed = undefined;
    for (&nvfp4_routed, std.enums.values(nvfp4_routed_k.Mode)) |*p, m| p.* = .init(a, &r, s, &l, m);
    defer for (&nvfp4_routed) |*p| p.deinit();
    for (&nvfp4_routed) |*p| try kernels.append(a, p.kernel());
    var wide = wide_k.Wide.init(a, &r, s, &l);
    defer wide.deinit();
    try kernels.append(a, wide.kernel());
    var walk = walk_k.Walk.init(a, &r, s, &l);
    defer walk.deinit();
    try kernels.append(a, walk.kernel());
    var walk_act = walk_k.Walk.init(a, &r, s, &l);
    walk_act.act = true;
    defer walk_act.deinit();
    try kernels.append(a, walk_act.kernel());
    var attends: [2]walk_k.Walk = undefined;
    for (&attends, [_]bool{ false, true }) |*w, act| {
        w.* = .init(a, &r, s, &l);
        w.act = act;
        w.attend = true;
    }
    defer for (&attends) |*w| w.deinit();
    for (&attends) |*w| try kernels.append(a, w.kernel());
    // d = 256 (the Qwen checkpoints): each head group, short and long spans, q fp32 and in the kind; two controls
    var qwen_walks: [walk_k.qwen_count]walk_k.Walk = undefined;
    for (&qwen_walks, 0..) |*w, i| w.* = .qwenAt(a, &r, s, &l, i);
    defer for (&qwen_walks) |*w| w.deinit();
    for (&qwen_walks) |*w| try kernels.append(a, w.kernel());
    // d = 256's score of a launch's slots, a slot's rows on one read of its keys: each head group, both kinds; controls
    var row_walks: [walk_rows_k.count_all]walk_rows_k.RowsScore = undefined;
    for (&row_walks, 0..) |*w, i| w.* = .init(a, &r, s, &l, i);
    defer for (&row_walks) |*w| w.deinit();
    for (&row_walks) |*w| try kernels.append(a, w.kernel());
    // d = 256's values of a launch's slots, a slot's rows on one read of them: each head group, both kinds; controls
    var row_applies: [apply_rows_k.count_all]apply_rows_k.RowsApply = undefined;
    for (&row_applies, 0..) |*w, i| w.* = .init(a, &r, s, &l, i);
    defer for (&row_applies) |*w| w.deinit();
    for (&row_applies) |*w| try kernels.append(a, w.kernel());
    var prefills: [2]prefill_k.Prefill = undefined;
    for (&prefills, [_]bool{ true, false }) |*p, paged| p.* = .init(a, &r, s, &l, paged);
    defer for (&prefills) |*p| p.deinit();
    for (&prefills) |*p| try kernels.append(a, p.kernel());
    // non-finite values only past rows' edges, flat and paged, both cache types; then each without its edge pass
    var edges: [8]prefill_k.Prefill = undefined;
    var edge_count: usize = 0;
    defer for (edges[0..edge_count]) |*p| p.deinit();
    for (0..8) |i| {
        const paged = i % 2 == 1;
        const kind: kit.Kind = if (i / 2 % 2 == 1) .bf16 else .f16;
        if (kind == .bf16 and kit.act() != .bf16) continue; // RDNA2 serves fp16 caches only
        const p = &edges[edge_count];
        p.* = .init(a, &r, s, &l, paged);
        edge_count += 1;
        p.k = kind;
        p.mode = .edge;
        if (i >= 4) p.planted = try ctl.function(([_][:0]const u8{
            "tf_ctl_fa_wide_unmasked_f16", "tf_ctl_fa_paged_unmasked_f16", "tf_ctl_fa_wide_unmasked_bf16", "tf_ctl_fa_paged_unmasked_bf16",
        })[i - 4]);
        try kernels.append(a, p.kernel());
    }
    var add_rms: [3]add_rms_k.AddRms = undefined;
    for (&add_rms, std.enums.values(add_rms_k.Mode)) |*m, w| m.* = .init(a, &r, s, &l, w);
    defer for (&add_rms) |*m| m.deinit();
    for (&add_rms) |*m| try kernels.append(a, m.kernel());
    var tails: [2]tail_k.Tail = undefined;
    for (&tails, std.enums.values(tail_k.Mode)) |*m, w| m.* = .init(a, &r, s, &l, w);
    defer for (&tails) |*m| m.deinit();
    for (&tails) |*m| try kernels.append(a, m.kernel());
    var convs: [2]window_k.ConvWindow = undefined;
    for (&convs, std.enums.values(window_k.Part)) |*m, p| m.init(a, &r, s, &l, p);
    defer for (&convs) |*m| m.deinit();
    for (&convs) |*m| try kernels.append(a, m.kernel());
    var snaps: [2]window_k.ScanWindow = undefined;
    for (&snaps, std.enums.values(scan_k.Part)) |*m, p| m.init(a, &r, s, &l, p);
    defer for (&snaps) |*m| m.deinit();
    for (&snaps) |*m| try kernels.append(a, m.kernel());
    var streams: [stream_k.cases.len]stream_k.Stream = undefined;
    for (&streams, 0..) |*x, i| x.* = .init(a, &r, s, &l, i);
    defer for (&streams) |*x| x.deinit();
    for (&streams) |*x| try kernels.append(a, x.kernel());
    // each width's relu^2 stream tile, then each wider width's planted control (its codes read as 4-bit)
    var relu2s: [2 * relu2_k.widths.len - 1]relu2_k.Relu2 = undefined;
    for (&relu2s, 0..) |*x, i| {
        const plant = i >= relu2_k.widths.len;
        x.* = .init(a, &r, s, &l, relu2_k.widths[if (plant) i + 1 - relu2_k.widths.len else i], plant);
    }
    defer for (&relu2s) |*x| x.deinit();
    for (&relu2s) |*x| try kernels.append(a, x.kernel());
    var kv_write = kv_k.KvWrite.init(a, &r, s, &l);
    defer kv_write.deinit();
    try kernels.append(a, kv_write.kernel());
    var taps: [std.enums.values(tap_k.Mode).len]tap_k.Tap = undefined;
    for (&taps, std.enums.values(tap_k.Mode)) |*m, w| m.* = .init(a, &r, s, &l, w);
    defer for (&taps) |*m| m.deinit();
    for (&taps) |*m| try kernels.append(a, m.kernel());
    const draft_modes = comptime std.enums.values(draft_k.Mode);
    var drafts: [draft_modes.len]draft_k.Draft = undefined;
    for (&drafts, draft_modes) |*m, w| m.* = .init(a, &r, s, &l, w);
    defer for (&drafts) |*m| m.deinit();
    for (&drafts) |*m| try kernels.append(a, m.kernel());
    var draft_fused: [draft_fused_k.registrations.len]draft_fused_k.Fused = undefined;
    for (&draft_fused, draft_fused_k.registrations) |*m, reg| m.* = .init(a, &r, s, &l, reg);
    defer for (&draft_fused) |*m| m.deinit();
    if (draft_fused_k.servedOn(arch)) {
        for (&draft_fused) |*m| try kernels.append(a, m.kernel());
    } else std.debug.print("N/A  hip draft_fused: not served on wave64\n", .{});
    var exl3s: [exl3_k.registrations.len]exl3_k.Case = undefined;
    for (&exl3s, exl3_k.registrations) |*m, reg| m.* = .init(a, &r, s, &l, reg);
    defer for (&exl3s) |*m| m.deinit();
    for (&exl3s) |*m| try kernels.append(a, m.kernel());
    var exl3_routed: [exl3_routed_k.registrations.len]exl3_routed_k.Case = undefined;
    for (&exl3_routed, exl3_routed_k.registrations) |*m, reg| m.* = .init(a, &r, s, &l, reg);
    defer for (&exl3_routed) |*m| m.deinit();
    for (&exl3_routed) |*m| try kernels.append(a, m.kernel());
    var topk512s: [topk512_k.registrations.len]topk512_k.TopK = undefined;
    for (&topk512s, topk512_k.registrations) |*m, reg| m.* = .init(a, &r, s, &l, reg.fault);
    defer for (&topk512s) |*m| m.deinit();
    for (&topk512s, topk512_k.registrations) |*m, reg| try kernels.append(a, m.kernel(reg.name));
    var dsv41_routes: [dsv41_route_k.registrations.len]dsv41_route_k.Case = undefined;
    for (&dsv41_routes, dsv41_route_k.registrations) |*m, reg| m.* = .init(a, &r, s, &l, reg.v, reg.fault, reg.name);
    defer for (&dsv41_routes) |*m| m.deinit();
    for (&dsv41_routes) |*m| try kernels.append(a, m.kernel());
    var argmax = argmax_k.Argmax.init(a, &r, s, &l);
    defer argmax.deinit();
    try kernels.append(a, argmax.kernel());
    var pair = pair_k.Pair.init(a, &r, s, &l);
    defer pair.deinit();
    try kernels.append(a, pair.kernel());
    var heads_rows = heads_rows_k.HeadsRows.init(a, &r, s, &l);
    defer heads_rows.deinit();
    try kernels.append(a, heads_rows.kernel());
    var dense: [std.enums.values(dense_k.Mode).len]dense_k.DenseGemm = undefined;
    for (&dense, std.enums.values(dense_k.Mode)) |*d, mode| d.* = .init(a, &r, s, &l, mode);
    defer for (&dense) |*d| d.deinit();
    // the BF16 dense GEMM runs on BF16 builds only; an FP16 build keeps its trap body and serves no shape of it
    if (l.dense.bf16) {
        dense[@backingInt(dense_k.Mode.ctl_dec1_fold64)].planted = try ctl.function("tf_ctl_dense_dec1_fold64");
        for (&dense) |*d| try kernels.append(a, d.kernel());
    } else std.debug.print("N/A  hip dense_gemm_block / dense_decode_wave: not served on this FP16 build\n", .{});
    // 0-1 small, 2-3 big (fp32 then BF16 out), 4 the BF16-sum control (small), 5-6 the big block's controls (fp32 out)
    var dense12: [7]dense12_k.DenseWmma12 = undefined;
    const geos = [_]hip.launches.dense.Shape{ .w12_small, .w12_small, .w12_big, .w12_big, .w12_small, .w12_big, .w12_big };
    for (&dense12, [_]bool{ true, false, true, false, true, true, true }, geos) |*d, fp32_out, geo| d.* = .init(a, &r, s, &l, fp32_out, geo);
    defer for (&dense12) |*d| d.deinit();
    // the WMMA dense tile serves gfx12 only; elsewhere its symbol, and its controls', keep a trap body
    if (l.dense.wmma12) {
        for ([_]usize{ 4, 5, 6 }, [_]dense12_k.Plant{ .bf16_sum, .unswizzled, .unordered }) |i, p| {
            dense12[i].plant = p;
            dense12[i].planted = try ctl.function(p.symbol());
        }
        const k32 = try ctl.function("tf_ref_wmma12_k32"); // the big block's byte baseline, from the controls object
        for ([_]usize{ 2, 3, 5, 6 }) |i| dense12[i].baseline = k32;
        for (&dense12) |*d| try kernels.append(a, d.kernel());
    } else std.debug.print("N/A  hip dense_wmma12_gemm: not served off gfx12\n", .{});
    // the fused silu product's pair and big blocks, then its control (silu on the fp32 gate sum, on the pair block)
    var silu: [3]silu_k.SiluFuse = undefined;
    for (&silu, [_]hip.launches.dense.PairShape{ .pair, .big, .pair }) |*d, geo| d.* = .init(a, &r, s, &l, geo);
    defer for (&silu) |*d| d.deinit();
    if (l.dense.wmma12) {
        silu[2].planted = try ctl.function("tf_ctl_silu_unrounded");
        for (&silu) |*d| try kernels.append(a, d.kernel());
    } else std.debug.print("N/A  hip dense_wmma12_gemm_silu: not served off gfx12\n", .{});
    var gates: [3]gate_k.Gate = undefined;
    for (&gates, std.enums.values(gate_k.Which)) |*m, w| m.* = .init(a, &r, s, &l, w);
    defer for (&gates) |*m| m.deinit();
    for (&gates) |*m| try kernels.append(a, m.kernel());
    // both activation kinds: the rows are bf16 whichever one the chip's activations are
    var routers: [2]router_k.Router = undefined;
    for (&routers, [_]kit.Kind{ .f16, .bf16 }) |*x, k| x.* = router_k.Router.init(a, &r, s, &l, k);
    defer for (&routers) |*x| x.deinit();
    for (&routers) |*x| try kernels.append(a, x.kernel());
    // the route plan in each mode the engine asks it, then a control on each rule of its cut
    var routes: [route_k.cases.len]route_k.Route = undefined;
    for (&routes, route_k.cases) |*x, case| x.* = .init(a, &r, s, &l, case);
    defer for (&routes) |*x| x.deinit();
    for (&routes) |*x| try kernels.append(a, x.kernel());
    // series 6: tf_fn_idx_select's held and global cut branches, plus its planted control
    var idx_select: [3]index_k.Select = undefined;
    for (&idx_select, [_]index_k.Which{ .held, .global, .control }) |*m, w| m.* = .init(a, &r, s, &l, w);
    defer for (&idx_select) |*m| m.deinit();
    for (&idx_select) |*m| try kernels.append(a, m.kernel());
    // the few-row matrix-core tiles run on gfx11's matrix cores only
    const matrix = if (hip.Caps.of(arch)) |v| v.matrix == .wmma11 else false;
    // the last one is the few-row passes' control, on its case's geometry
    var items: [item_k.cases.len + 1]item_k.Item = undefined;
    for (&items, 0..) |*x, i| x.* = .init(a, &r, s, &l, @min(i, item_k.control.index));
    defer for (&items) |*x| x.deinit();
    if (matrix) {
        items[item_k.cases.len].planted = try ctl.function(item_k.control.symbol);
        for (&items) |*x| try kernels.append(a, x.kernel());
    }
    // gfx12's matrix-core affine tiles: each width and block, then their controls (4-bit)
    const plants = [_]affine12_k.Plant{ .unordered, .stale_sums, .kp_unordered, .kp_stale_sums };
    var affine12: [affine12_k.cases.len + plants.len]affine12_k.Affine12 = undefined;
    for (&affine12, 0..) |*x, i| x.* = .init(a, &r, s, &l, if (i < affine12_k.cases.len) i else plants[i - affine12_k.cases.len].case());
    defer for (&affine12) |*x| x.deinit();
    const wmma12 = if (hip.Caps.of(arch)) |v| v.matrix == .wmma12 else false;
    if (wmma12) {
        for (plants, affine12[affine12_k.cases.len..]) |p, *x| {
            x.plant = p;
            x.planted = try ctl.function(p.symbol());
        }
        for (&affine12) |*x| try kernels.append(a, x.kernel());
    } else std.debug.print("N/A  hip affine_wmma12_gemm: not served off gfx12\n", .{});
    var nv4_wmma: [std.enums.values(nvfp4_wmma_k.Mode).len]nvfp4_wmma_k.Nv4 = undefined;
    for (&nv4_wmma, std.enums.values(nvfp4_wmma_k.Mode)) |*x, mode| x.* = .init(a, &r, s, &l, mode);
    defer for (&nv4_wmma) |*x| x.deinit();
    if (wmma12) {
        for (&nv4_wmma) |*x| {
            if (x.mode.control() != null) x.planted = try ctl.function(x.mode.symbol());
            try kernels.append(a, x.kernel());
        }
    } else std.debug.print("N/A  hip tf_nv4 NVFP4 W4A16 WMMA: not served off gfx12\n", .{});
    var embeds: [4]embed_k.Embed = undefined;
    var nembeds: usize = 0;
    defer for (embeds[0..nembeds]) |*x| x.deinit();
    for (std.enums.values(embed_k.Which)) |w| {
        if (w == .mapped_f32_table) continue;
        embeds[nembeds] = try .init(a, &r, s, &l, ctl, w, false);
        nembeds += 1;
    }
    for (embeds[0..nembeds]) |*x| try kernels.append(a, x.kernel());
    var nvfp4_embeds: [std.enums.values(embed_k.WhichNvfp4).len]embed_k.Nvfp4Embed = undefined;
    for (&nvfp4_embeds, std.enums.values(embed_k.WhichNvfp4)) |*x, w| x.* = .init(a, &r, s, &l, w);
    defer for (&nvfp4_embeds) |*x| x.deinit();
    for (&nvfp4_embeds) |*x| try kernels.append(a, x.kernel());
    var columns: [std.enums.values(columns_k.Which).len]columns_k.Columns = undefined;
    var columns_count: usize = 0;
    defer for (columns[0..columns_count]) |*x| x.deinit();
    for (std.enums.values(columns_k.Which)) |which_columns| {
        columns[columns_count] = try columns_k.Columns.init(a, &r, s, &l, ctl, which_columns);
        columns_count += 1;
    }
    for (&columns) |*x| try kernels.append(a, x.kernel());
    var vision: [std.enums.values(vision_k.Which).len]vision_k.Vision = undefined;
    for (&vision, std.enums.values(vision_k.Which)) |*v, w| v.* = .init(a, &r, s, &l, w);
    defer for (&vision) |*v| v.deinit();
    for (&vision) |*v| try kernels.append(a, v.kernel());
    var full = full_k.Attention.init(a, &r, s, &l);
    defer full.deinit();
    try kernels.append(a, full.kernel());
    var text: [std.enums.values(text_k.Which).len]text_k.Text = undefined;
    for (&text, std.enums.values(text_k.Which)) |*v, w| v.* = .init(a, &r, s, &l, w);
    defer for (&text) |*v| v.deinit();
    for (&text) |*v| try kernels.append(a, v.kernel());
    const vl_kernels = try hip.vision.Kernels.load(l.mods[0]);
    var vl: [std.enums.values(vl_k.Which).len]vl_k.Vision = undefined;
    for (&vl, std.enums.values(vl_k.Which)) |*v, which_vl| v.* = .init(a, &r, s, vl_kernels, which_vl);
    defer for (&vl) |*v| v.deinit();
    for (&vl) |*v| try kernels.append(a, v.kernel());
    var pos: [std.enums.values(pos_k.Which).len]pos_k.Position = undefined;
    for (&pos, std.enums.values(pos_k.Which)) |*p, which_pos| p.* = .init(a, &r, s, vl_kernels, which_pos);
    defer for (&pos) |*p| p.deinit();
    for (&pos) |*p| try kernels.append(a, p.kernel());
    var sparse: [5]sparse_k.SparseLanes = .{
        .init(a, &r, s, &l, kit.act(), .g12, .none),
        .init(a, &r, s, &l, .bf16, .g8, .none),
        .init(a, &r, s, &l, .f16, .g8, .none),
        .init(a, &r, s, &l, .bf16, .g8, .half_scale),
        .init(a, &r, s, &l, .f16, .g8, .half_scale),
    };
    defer for (&sparse) |*x| x.deinit();
    for (&sparse) |*x| try kernels.append(a, x.kernel());
    var sparse_batch: [std.enums.values(sparse_batch_k.Fault).len]sparse_batch_k.SparseLanesBatch = undefined;
    for (&sparse_batch, std.enums.values(sparse_batch_k.Fault)) |*x, fault| x.* = .init(a, &r, s, &l, fault);
    defer for (&sparse_batch) |*x| x.deinit();
    for (&sparse_batch) |*x| try kernels.append(a, x.kernel());
    var ple_anchors: [std.enums.values(ple_anchor_k.Fault).len]ple_anchor_k.PleAnchor = undefined;
    for (&ple_anchors, std.enums.values(ple_anchor_k.Fault)) |*x, fault| x.* = .init(a, &r, s, &l, fault);
    defer for (&ple_anchors) |*x| x.deinit();
    for (&ple_anchors) |*x| try kernels.append(a, x.kernel());
    var idx_scores: [std.enums.values(idx_k.Fault).len]idx_k.IdxScores = undefined;
    for (&idx_scores, std.enums.values(idx_k.Fault)) |*x, fault| x.* = .init(a, &r, s, &l, fault);
    defer for (&idx_scores) |*x| x.deinit();
    for (&idx_scores) |*x| {
        try x.bindBaseline(ctl);
        try kernels.append(a, x.kernel());
    }
    var idx_tree: [std.enums.values(idx_k.Fault).len]idx_k.IdxScores = undefined;
    for (&idx_tree, std.enums.values(idx_k.Fault)) |*x, fault| x.* = .initMode(a, &r, s, &l, .fp32_tree, fault);
    defer for (&idx_tree) |*x| x.deinit();
    for (&idx_tree) |*x| {
        try x.bindBaseline(ctl);
        try kernels.append(a, x.kernel());
    }
    var idx_scores_wmma: [4]idx_k.IdxScores = undefined;
    idx_scores_wmma[0] = .initMode(a, &r, s, &l, .wmma_bf16, .none);
    idx_scores_wmma[1] = .initMode(a, &r, s, &l, .wmma_bf16, .one_head_short);
    idx_scores_wmma[2] = .initMode(a, &r, s, &l, .wmma_bf16_tree, .none);
    idx_scores_wmma[3] = .initMode(a, &r, s, &l, .wmma_bf16_tree, .one_head_short);
    defer for (&idx_scores_wmma) |*x| x.deinit();
    if (matrix or wmma12) for (&idx_scores_wmma) |*x| try kernels.append(a, x.kernel());
    var skews: [skew_k.cases.len]skew_k.Skew = undefined;
    for (&skews, 0..) |*x, i| x.* = .init(a, &r, s, &l, i);
    defer for (&skews) |*x| x.deinit();
    if (matrix) for (&skews) |*x| try kernels.append(a, x.kernel());
    // the routed item-rows gate where picked (RDNA3.5), then each case's control: every item one row short
    var items_rows: [2 * items_k.cases.len]items_k.StreamItems = undefined;
    for (&items_rows, 0..) |*x, i| x.* = .init(a, &r, s, &l, i % items_k.cases.len);
    defer for (&items_rows) |*x| x.deinit();
    if (l.affine.variants.enabled) {
        for (&items_rows, 0..) |*x, i| {
            if (i >= items_k.cases.len) {
                x.planted = .{ try ctl.function(items_k.control_symbols[0]), try ctl.function(items_k.control_symbols[1]) };
            }
            try kernels.append(a, x.kernel());
        }
    } else std.debug.print("N/A  hip affine_dot2_stream (item_rows): not picked off RDNA3.5\n", .{});
    const gdn_k = @import("contract_gdn.zig");
    // y and the state, then a control on each: one row short (the state), one key head (y)
    var gdn_prompts: [4]gdn_k.Prompt = undefined;
    const gdn_parts = [_]gdn_k.Part{ .y, .state, .state, .y };
    const gdn_faults = [_]gdn_k.Fault{ .none, .none, .short, .one_key };
    for (&gdn_prompts, gdn_parts, gdn_faults) |*m, p, fault| m.* = .init(a, &r, s, &l, p, fault);
    defer for (&gdn_prompts) |*m| m.deinit();
    for (&gdn_prompts) |*m| try kernels.append(a, m.kernel());
    const prep_k = @import("contract_gdn_prep.zig");
    var gdn_preps: [std.enums.values(prep_k.Fault).len]prep_k.Prep = undefined;
    for (&gdn_preps, std.enums.values(prep_k.Fault)) |*m, fault| m.* = .init(a, &r, s, &l, fault);
    defer for (&gdn_preps) |*m| m.deinit();
    for (&gdn_preps) |*m| try kernels.append(a, m.kernel());
    var t: g.Tally = .{};
    const t0 = ms(io);
    try g.runAll(a, kernels.items, 0x6b63, &t);
    const own = t.problems();
    var active_entries: [families.entries.len]families.Entry = undefined;
    var active_count: usize = 0;
    for (families.entries) |e| {
        if (e.wmma12_only and !wmma12) {
            std.debug.print("N/A  ENTRY {t}: not served off gfx12\n", .{e.group});
            continue;
        }
        active_entries[active_count] = e;
        active_count += 1;
    }
    var mapped_embed: ?embed_k.Embed = null;
    defer if (mapped_embed) |*x| x.deinit();
    var mapped_head: ?head_k.Head = null;
    defer if (mapped_head) |*head| head.deinit();
    if (mapping_supported) {
        mapped_embed = try .init(a, &r, s, &l, ctl, .mapped_f32_table, false);
        if (mapped_embed) |*x| try mapped_kernels.append(a, .{ .kernel = x.kernel(), .checked_cleanup = resetMappedEmbed });
        mapped_head = head_k.Head.init(a, &r, s, &l, false);
        if (mapped_head) |*head| try mapped_kernels.append(a, .{ .kernel = head.kernel(), .checked_cleanup = resetMappedHead });
    }
    const mapped = try mapped_k.runOptional(a, mapped_kernels.items, 0x6b63);
    if (mapped_kernels.items.len > 0) {
        std.debug.print("SUMMARY mapped HIP {s}: {d} cases passed, {d} unavailable by typed host-mapping/resource errors, {d} failed\n", .{
            hip.kernels.arch, mapped.passed, mapped.unavailable, mapped.failed,
        });
    }
    const fam = try select.runEntries(a, io, active_entries[0..active_count], .full); // each family's own gates 1-4
    t = select.merge(t, fam.tally);
    const t1 = ms(io);
    const lim = try gate5.table(a) + try gate5.live(a, &r, ctx, arch);
    const t2 = ms(io);
    const tally = .{ t.kernels, t.passed, t.failed, t.known, t.controls, t.caught, t.missed, lim, t1 - t0, t2 - t1 };
    std.debug.print("SUMMARY {s} {d} kernels: {d} pass gates 1-4, {d} fail, {d} known findings; {d} controls: " ++
        "{d} red as planted, {d} missed; {d} limit problems; gates {d} ms, limits {d} ms\n", .{arch} ++ tally);
    return own + fam.problems + lim + mapped.failed;
}
