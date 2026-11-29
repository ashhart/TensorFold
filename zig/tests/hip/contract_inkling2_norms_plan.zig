//! The norm group's registrations: the engine's calls, their shapes at each geometry and where each control runs.
const std = @import("std");
const core = @import("core");
const K = @import("inkling2_norms_hip");
const Profile = @import("contract_entry.zig").Profile;
const ref = @import("contract_inkling2_norms_ref.zig");

const c = core.contract.spec;

/// A call the engine makes (loop_round.zig), as a registration runs it.
pub const Kind = enum {
    /// The embedding and embed_norm.
    embed,
    /// A sliding layer's raw residual on a message visit: one query, a bf16 partial.
    ar_local,
    /// A global layer's raw residual: three queries.
    ar_global,
    /// The MLP's raw residual: one query, the f32 partial t.
    ar_mlp,
    /// A sliding layer's attention mix: one query, normed.
    mix_local,
    /// A global layer's attention mix: three queries, each normed by its own weight.
    mix_global,
    /// The MLP mix: one query, the f32 partial t.
    mix_mlp,
    /// Query 0 on a bf16 partial: layer 0's attention norm.
    norm_bf16,
    /// Query 0 on an f32 row: a gated row's norm.
    norm_f32,

    pub fn kernel(kind: Kind) K.Kernel {
        return switch (kind) {
            .embed => .embed,
            .ar_local, .ar_global, .ar_mlp => .ar,
            else => .mix,
        };
    }

    pub fn queries(kind: Kind) usize {
        return if (kind == .ar_global or kind == .mix_global) 3 else 1;
    }

    pub fn f32Partial(kind: Kind) bool {
        return kind == .ar_mlp or kind == .mix_mlp or kind == .norm_f32;
    }

    /// One source and no query: the embedding and query 0's norms.
    pub fn single(kind: Kind) bool {
        return kind == .embed or kind == .norm_bf16 or kind == .norm_f32;
    }

    fn what(kind: Kind) []const u8 {
        return switch (kind) {
            .embed => "embedding: a token's table row through embed_norm",
            .ar_local => "sliding layer's raw residual: blocks and a bf16 partial against one query",
            .ar_global => "global layer's raw residual: blocks and a bf16 partial against three queries",
            .ar_mlp => "MLP raw residual: blocks and the f32 partial t against one query",
            .mix_local => "sliding layer's attention mix: one query, then its norm",
            .mix_global => "global layer's attention mix: three queries, each then its norm",
            .mix_mlp => "MLP mix: the f32 partial t against one query, then its norm",
            .norm_bf16 => "query 0: a bf16 partial alone through its norm",
            .norm_f32 => "query 0: an f32 row alone through its norm",
        };
    }
};

/// The contract's geometries: the two checkpoints', then a config's own eps at hidden 256.
pub const geos = [3]K.Geometry{ ref.geometries[0], ref.geometries[1], ref.eps_geometry };
const geo_names = [3][]const u8{ "Mini", "tiny-inkling2-mini", "hidden 256 at rms_norm_eps 0.25" };

/// Rows and sources a call: decode rows, a verify window and prompt chunks up to 2,048; one source to nine.
const single_full = [_][2]usize{ .{ 1, 1 }, .{ 4, 1 }, .{ 8, 1 }, .{ 16, 1 }, .{ 64, 1 }, .{ 2048, 1 } };
const single_smoke = [_][2]usize{ .{ 1, 1 }, .{ 4, 1 }, .{ 16, 1 } };
const multi_full = [_][2]usize{ .{ 1, 2 }, .{ 1, 1 }, .{ 1, 5 }, .{ 1, 9 }, .{ 4, 3 }, .{ 8, 9 }, .{ 16, 4 }, .{ 64, 5 }, .{ 2048, 3 } };
const multi_smoke = [_][2]usize{ .{ 1, 2 }, .{ 1, 9 }, .{ 4, 3 }, .{ 16, 5 } };

fn listOf(comptime pairs: []const [2]usize, comptime H: usize) [pairs.len]c.Shape {
    var out: [pairs.len]c.Shape = undefined;
    for (&out, pairs) |*s, p| s.* = .{ .rows = p[0], .n = p[1], .k = H };
    return out;
}

const widths = [2]usize{ 2304, 256 };
const shapes_full_single = [2][single_full.len]c.Shape{ listOf(&single_full, widths[0]), listOf(&single_full, widths[1]) };
const shapes_full_multi = [2][multi_full.len]c.Shape{ listOf(&multi_full, widths[0]), listOf(&multi_full, widths[1]) };
const shapes_smoke_single = [2][single_smoke.len]c.Shape{ listOf(&single_smoke, widths[0]), listOf(&single_smoke, widths[1]) };
const shapes_smoke_multi = [2][multi_smoke.len]c.Shape{ listOf(&multi_smoke, widths[0]), listOf(&multi_smoke, widths[1]) };

pub fn shapesOf(profile: Profile, geo: usize, single: bool) []const c.Shape {
    const w: usize = if (geos[geo].hidden == widths[0]) 0 else 1;
    if (profile == .full) return if (single) &shapes_full_single[w] else &shapes_full_multi[w];
    return if (single) &shapes_smoke_single[w] else &shapes_smoke_multi[w];
}

fn plantWhat(p: K.Plant) []const u8 {
    return switch (p) {
        .served => "",
        .rsqrt => "with rsqrt for the baselines' 1 / sqrt",
        .serial_rho => "with rho's squares in one serial unfused chain",
        .serial_dot => "with the logits' dots in one serial unfused chain",
        .butterfly_desc => "with the W32 butterfly at 16, 8, 4, 2, 1",
        .unfused_sq => "with each square rounded before its add",
        .fused_shares => "with each share fused into an fma",
        .sources_desc => "with the softmax sum and shares in descending source order",
        .expf => "with the device's expf for Zig's exp",
        .norm_bf16 => "with x * inv rounded to bf16 before the weight",
        .h_bf16 => "normalizing the residual rounded to bf16",
        .skip_source => "leaving the partial out of the shares",
        .no_norm => "writing query 0's partial without its norm",
        .eps_fixed => "with rho's eps fixed at 1e-6 instead of the config's",
    };
}

/// One registration: a kernel at a geometry and kind, served or a control.
pub const Entry = struct { geo: usize, kind: Kind, which: K.Plant = .served };

/// Where each control runs: the kind whose cells it would get past.
fn controlKind(kernel: K.Kernel, p: K.Plant) Kind {
    return switch (kernel) {
        .embed => .embed,
        .ar => switch (p) {
            .serial_dot, .butterfly_desc, .expf, .eps_fixed => .ar_global,
            .unfused_sq => .ar_mlp,
            else => .ar_local,
        },
        .mix => switch (p) {
            .serial_rho, .no_norm => .norm_bf16,
            .butterfly_desc, .eps_fixed => .mix_global,
            .h_bf16 => .mix_mlp,
            else => .mix_local,
        },
    };
}

/// Every registration: each kind at both checkpoints and three at the eps geometry, then every control.
pub const plan = blk: {
    var list: []const Entry = &.{};
    for (0..2) |geo| for (std.enums.values(Kind)) |kind| {
        list = list ++ [_]Entry{.{ .geo = geo, .kind = kind }};
    };
    for ([_]Kind{ .embed, .ar_global, .mix_global }) |kind| list = list ++ [_]Entry{.{ .geo = 2, .kind = kind }};
    for (0..2) |geo| for (std.enums.values(K.Kernel)) |kernel| for (K.plants(kernel)) |p| {
        if (p == .served or p == .eps_fixed) continue;
        list = list ++ [_]Entry{.{ .geo = geo, .kind = controlKind(kernel, p), .which = p }};
    };
    for (std.enums.values(K.Kernel)) |kernel| list = list ++ [_]Entry{.{ .geo = 2, .kind = controlKind(kernel, .eps_fixed), .which = .eps_fixed }};
    break :blk list;
};

pub fn label(comptime e: Entry) []const u8 {
    const kernel = @tagName(e.kind.kernel());
    if (e.which == .served) return std.fmt.comptimePrint("inkling2_norms hip tf_ink2_{s} ({s}'s {s})", .{ kernel, geo_names[e.geo], e.kind.what() });
    return std.fmt.comptimePrint("control: inkling2_norms hip {s} at {s}'s {s} {s}", .{ kernel, geo_names[e.geo], @tagName(e.kind), plantWhat(e.which) });
}
