//! Inkling 2's glue (inkling2/ops.cu, rows.cu) under the contract, with controls.
const std = @import("std");
const cuda = @import("cuda");
const check = @import("check.zig");
const g = @import("core").contract.gates;
const ref = @import("contract_inkling2_ops_ref.zig");
const mix = @import("contract_inkling2_ops_mix.zig");
const roles = @import("contract_inkling2_loop_roles.zig");
const rows = @import("contract_inkling2_ops_rows.zig");
const route = @import("contract_inkling2_ops_route.zig");
const conv = @import("contract_inkling2_ops_conv.zig");
const bytes = @import("contract_inkling2_conv_bytes.zig");
const pick = @import("contract_inkling2_ops_pick.zig");

const G = ref.Gated;
const K = ref.Checked;
const groups = .{ "embeds", "mixes", "mix_roles", "dots", "staged_dots", "topks", "gateups", "convs", "rewinds", "caps", "tails", "top1s", "races", "tobfs", "words" };

pub const Set = struct {
    k: ref.Kernels = undefined,
    ex: cuda.exl3_experts.Experts = undefined,
    loaded: bool = false,
    mixes: [13]G(mix.Mix) = undefined,
    mix_roles: [4]G(roles.Roles(.mix)) = undefined,
    embeds: [2]G(rows.Embed) = undefined,
    dots: [21]G(rows.Rowdot) = undefined,
    staged_dots: [12]G(rows.Rowdot) = undefined,
    caps: [2]G(rows.Softcap) = undefined,
    topks: [2]K(route.Topk) = undefined,
    gateups: [2]G(route.Gateup) = undefined,
    tails: [3]G(route.Tail) = undefined,
    convs: [12]G(conv.Conv) = undefined,
    conv_bytes: [bytes.entries.len]bytes.Case = undefined,
    rewinds: [2]K(conv.Rewind) = undefined,
    top1s: [2]K(pick.Top1) = undefined,
    races: [2]K(pick.Race) = undefined,
    tobfs: [2]K(pick.Tobf) = undefined,
    words: [2]K(pick.Words) = undefined,

    /// Every registration, each control after the kernel it breaks, appended to `list`.
    pub fn init(set: *Set, gpu: check.Gpu, s: cuda.Stream, a: std.mem.Allocator, list: *std.ArrayList(g.Kernel), controls: cuda.Module) !void {
        const old_conv = try controls.function("tf_ctl_ink2_conv_old");
        set.k = try ref.Kernels.load(gpu.d);
        errdefer set.k.unload();
        set.ex = try cuda.exl3_experts.Experts.load(gpu.d);
        errdefer set.ex.unload();
        set.loaded = true;
        errdefer set.loaded = false;
        const k = &set.k;
        const rig: @import("contract_rig.zig").Rig = .{ .gpu = gpu, .s = s };
        const forms = [_]mix.Form{ .attn, .mlp, .first, .attn, .mlp, .first, .mlp, .attn, .mlp, .first, .mlp, .attn, .attn };
        for (&set.mixes, forms, 0..) |*x, f, i| x.* = .{ .rig = rig, .k = .{ .kern = k, .form = f, .narrow = i >= 3 and i < 6, .reg = i >= 7, .probe = i == 11, .witness = i == 12, .fault = if (i == 6 or i == 10) .short else .none } };
        for (&set.mix_roles, 0..) |*x, i| x.* = .{ .rig = rig, .k = .initReg(k, if (i % 2 == 1) .shared else .none, i >= 2) };
        for (&set.embeds, 0..) |*x, i| x.* = .{ .rig = rig, .k = .{ .kern = k, .shifted = i == 1 } };
        const dots = [_]rows.Dot{ .router, .sink, .taps, .router, .taps, .router, .proj, .proj, .proj, .sink, .proj, .proj, .taps, .proj, .taps, .proj, .router, .sink, .taps, .router, .sink };
        for (&set.dots, dots, 0..) |*x, d, i| x.* = .{ .rig = rig, .k = .{ .kern = k, .dot = d, .tiles = i == 3 or i == 4 or i >= 7, .short = i == 5 or i == 8 or i == 15 or i == 19, .offset = i == 10, .stream = i == 11 or i == 12, .decode16 = i >= 13 and i < 16, .small = i >= 16, .reversed = i == 20 } };
        for (&set.staged_dots, 0..) |*x, i| x.* = .{ .rig = rig, .k = .{
            .kern = k,
            .dot = if (i == 6) .sink else .proj,
            .staged = true,
            .stage_probe = i == 8,
            .prompt_64x16 = i >= 9,
            .tiles = true,
            .pattern = if (i == 11) .overflow else @fromBackingInt(@intCast(@min(i, 3))),
            .short = i == 4 or i == 10,
            .offset = i == 5,
        } };
        for (&set.caps, 0..) |*x, i| x.* = .{ .rig = rig, .k = .{ .kern = k, .wrong = i == 1 } };
        for (&set.topks, 0..) |*x, i| x.* = .{ .rig = rig, .k = .{ .kern = k, .unbiased = i == 1 } };
        for (&set.gateups, 0..) |*x, i| x.* = .{ .rig = rig, .k = .{ .kern = k, .capped = set.ex.capped, .swapped = i == 1 } };
        for (&set.tails, 0..) |*x, i| x.* = .{ .rig = rig, .k = .{ .kern = k, .f32_out = i == 1, .shifted = i == 2 } };
        const cf = [_]conv.Form{ .kv_static, .kv_dynamic, .attn, .attn_boundary, .mlp, .kv_static, .attn, .kv_static, .kv_static, .kv_static, .kv_static, .kv_static };
        for (&set.convs, cf, 0..) |*x, f, i| x.* = .{ .rig = rig, .k = .{
            .kern = k,
            .form = f,
            .view = if (i == 5 or i == 6 or i >= 8) .state else .out,
            .fault = if (i == 7) .one_slot else if (i == 9) .one_hist else .none,
            .own_hist = i >= 8,
            .rewind_at = if (i == 10) 0 else if (i == 11) 4096 else null,
        } };
        for (&set.rewinds, 0..) |*x, i| x.* = .{ .rig = rig, .k = .{ .kern = k, .long = i == 1 } };
        for (&set.top1s, 0..) |*x, i| x.* = .{ .rig = rig, .k = .{ .kern = k, .short = i == 1 } };
        for (&set.races, 0..) |*x, i| x.* = .{ .rig = rig, .k = .{ .kern = k, .late = i == 1 } };
        for (&set.tobfs, 0..) |*x, i| x.* = .{ .rig = rig, .k = .{ .kern = k, .unpadded = i == 1 } };
        for (&set.words, 0..) |*x, i| x.* = .{ .rig = rig, .k = .{ .kern = k, .short = i == 1 } };
        for (&set.conv_bytes, 0..) |*x, i| x.* = .{
            .rig = rig,
            .arena = .init(gpu.gpa),
            .kern = k,
            .old = old_conv,
            .entry = i,
        };
        for (&set.conv_bytes) |*x| try list.append(a, x.kernel());
        inline for (groups) |f| for (&@field(set, f)) |*x| try list.append(a, x.kernel());
    }

    pub fn deinit(set: *Set) void {
        if (!set.loaded) return;
        inline for (groups) |f| for (&@field(set, f)) |*x| x.deinit();
        for (&set.conv_bytes) |*x| x.deinit();
        set.ex.unload();
        set.k.unload();
        set.loaded = false;
    }
};
