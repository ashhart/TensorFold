//! Every model type the CUDA opener lists or registers either learns with --slide or refuses it by name first.
const std = @import("std");
const api = @import("engine_api");
const cuda = @import("cuda.zig");

/// Wordings of their own, for model types refused before the shared "--slide: ... do not learn" line.
const own: []const [2][]const u8 = &.{.{ "sensenova_loop", "SenseNova Loop does not support learning or training" }};

test "slide admission: every CUDA model type learns, or refuses --slide by name before checkpoint or device access" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const found = try audit(arena.allocator());
    // a family that declares `slide` is listed here on purpose: teaching one more changes this line
    try std.testing.expectEqualDeep(@as([]const []const u8, &.{ "nemotron_h", "nemotron_h_omni", "qwen3_5", "qwen4_exp" }), found.learners);
    try std.testing.expect(found.refused + found.learners.len >= cuda.families.len);
}

/// What `audit` saw: the model types whose family learns, in the order checked, and how many were refused.
const Audit = struct { learners: []const []const u8, refused: usize };

/// Each model type in `families`, the registry and its aliases: a learner (not opened), or refused on a missing folder.
fn audit(a: std.mem.Allocator) !Audit {
    var types: std.ArrayList([]const u8) = .empty;
    for (cuda.families) |f| try types.append(a, f.model_type);
    inline for (cuda.registry) |F| {
        try types.append(a, F.model_type);
        if (@hasDecl(F, "cuda_also_model_types")) try types.appendSlice(a, F.cuda_also_model_types);
    }
    var learners: std.ArrayList([]const u8) = .empty;
    var refused: usize = 0;
    var missed: usize = 0;
    for (types.items, 0..) |t, i| {
        if (named(types.items[0..i], t)) continue;
        if (learns(t)) {
            try learners.append(a, t);
            continue;
        }
        const want = for (own) |w| {
            if (std.mem.eql(u8, w[0], t)) break w[1];
        } else try std.fmt.allocPrint(a, "--slide: {s} checkpoints do not learn on CUDA yet", .{t});
        var why: []const u8 = "";
        const o: api.Open = .{ .dir = "missing-slide-checkpoint", .model_type = t, .slide = true };
        const opened = cuda.open(a, std.testing.allocator, std.testing.io, o, &why) catch |e| {
            std.debug.print("--slide on CUDA: {s} failed with {s}, not \"{s}\"\n", .{ t, @errorName(e), want });
            missed += 1;
            continue;
        };
        if (opened) |x| x.close(x.ctx);
        if (opened == null and std.mem.eql(u8, want, why)) {
            refused += 1;
            continue;
        }
        std.debug.print("--slide on CUDA: {s} answered \"{s}\", not \"{s}\"\n", .{ t, why, want });
        missed += 1;
    }
    if (missed > 0) return error.SlideNotRefusedByName;
    return .{ .learners = learners.items, .refused = refused };
}

fn named(seen: []const []const u8, t: []const u8) bool {
    for (seen) |s| if (std.mem.eql(u8, s, t)) return true;
    return false;
}

/// Whether the registry family that opens `t` at one rank (its own model_type first, then an alias) declares `slide`.
fn learns(t: []const u8) bool {
    inline for (cuda.registry) |F| if (comptime !@hasDecl(F, "ranks") or F.ranks == 1) if (std.mem.eql(u8, F.model_type, t)) return @hasDecl(F, "slide");
    inline for (cuda.registry) |F| if (comptime !@hasDecl(F, "ranks") or F.ranks == 1) if (@hasDecl(F, "cuda_also_model_types")) {
        if (named(F.cuda_also_model_types, t)) return @hasDecl(F, "slide");
    };
    return false;
}
