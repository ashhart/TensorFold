//! Host unit and contract tests for DeepSeek-V4.1 4 KiB-aligned SSD expert packs (EXL3 uniform/ragged and MXFP4).
const std = @import("std");
const t = std.testing;
const core = @import("core");
const espa = core.espa_expert_stream;
const exl3 = core.exl3_layout;
const pk = @import("pack.zig");
const plan = @import("plan.zig");
const names = @import("names.zig");
const partition = @import("partition.zig");
const ssd = @import("ssd_expert_pack.zig");

fn fillPattern(buf: []u8, seed: usize) void {
    for (buf, 0..) |*b, i| b.* = @truncate(seed * 41 +% i * 13 +% (i / 17));
}

fn writeSyntheticExl3Checkpoint(
    a: std.mem.Allocator,
    io: std.Io,
    dir: std.Io.Dir,
    words_per_expert: []const [3]u32,
) !void {
    const k_tiles: usize = 16; // hidden = 256 (multiple of 128 for TP=2)
    const n_tiles: usize = 16; // expert_width = 256 (multiple of 128 for TP=2)
    const proj_names = [_][]const u8{ "w1", "w2", "w3" };
    var specs: std.ArrayList(pk.Spec) = .empty;
    defer {
        for (specs.items) |s| {
            a.free(s.name);
            a.free(s.shape);
        }
        specs.deinit(a);
    }
    var sizes: std.ArrayList(usize) = .empty;
    defer sizes.deinit(a);

    for ([_]u32{ 0, 1 }) |layer| {
        for (words_per_expert, 0..) |w3, e| {
            for (proj_names, 0..) |pn, pi| {
                const w = w3[pi];
                const nm = try std.fmt.allocPrint(a, "model.layers.{d}.ffn.experts.{d}.{s}.trellis", .{ layer, e, pn });
                errdefer a.free(nm);
                const sh = try a.dupe(usize, &.{ k_tiles, n_tiles, w });
                try specs.append(a, .{ .name = nm, .dtype = "I16", .shape = sh });
                try sizes.append(a, k_tiles * n_tiles * w * 2);
            }
        }
    }
    const img = try pk.image(a, specs.items);
    defer a.free(img);
    var total: usize = 0;
    for (sizes.items) |sz| total += sz;
    var at = img.len - total;
    for (sizes.items, 0..) |sz, idx| {
        fillPattern(img[at .. at + sz], idx + 1);
        at += sz;
    }
    try dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = img });
}

fn buildExl3Plan(
    a: std.mem.Allocator,
    rank: u32,
    world: u32,
    words_per_expert: []const [3]u32,
) !plan.Plan {
    var arena = std.heap.ArenaAllocator.init(a);
    errdefer arena.deinit();
    const al = arena.allocator();
    const projs = [_]names.ExpertProj{ .w1, .w2, .w3 };
    const layers = try al.alloc(plan.LayerPlan, 2);
    for ([_]u32{ 0, 1 }, layers) |layer_idx, *lp| {
        const block = try std.fmt.allocPrint(al, "model.layers.{d}", .{layer_idx});
        var ex_plans: [3]plan.ExpertsPlan = undefined;
        for (projs, 0..) |proj, pi| {
            const parts = try al.alloc(exl3.Part, words_per_expert.len);
            const prefixes = try al.alloc([]const u8, words_per_expert.len);
            for (words_per_expert, 0..) |w3, e| {
                const g: exl3.Group = .{ .k_tiles = 16, .n_tiles = 16, .words = w3[pi] };
                parts[e] = try g.part(proj.split(), rank, world);
                var nb: [128]u8 = undefined;
                prefixes[e] = try al.dupe(u8, try names.expertName(block, @intCast(e), proj, &nb));
            }
            ex_plans[pi] = .{
                .proj = proj,
                .form = .{ .exl3 = .{
                    .parts = parts,
                    .prefixes = prefixes,
                    .layout = try exl3.Layout.of(al, parts),
                } },
            };
        }
        lp.* = .{
            .index = layer_idx,
            .prefix = block,
            .mode = .swa,
            .groups = &.{},
            .natives = &.{},
            .experts = ex_plans,
            .gate_up_mismatch = 0,
        };
    }
    return .{
        .arena = arena,
        .rank = rank,
        .world = world,
        .layers = layers,
        .top = &.{},
        .head = null,
        .dspark = null,
        .leftovers = &.{},
    };
}

fn writeSyntheticMxfp4Checkpoint(a: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, experts: usize) !void {
    const dim: usize = 64; // hidden = expert_width = 64 (multiple of 32 for TP=2)
    const proj_names = [_][]const u8{ "w1", "w2", "w3" };
    var specs: std.ArrayList(pk.Spec) = .empty;
    defer {
        for (specs.items) |s| a.free(s.name);
        specs.deinit(a);
    }
    var sizes: std.ArrayList(usize) = .empty;
    defer sizes.deinit(a);

    for ([_]u32{ 0, 1 }) |layer| {
        for (0..experts) |e| {
            for (proj_names) |pn| {
                const wn = try std.fmt.allocPrint(a, "model.layers.{d}.ffn.experts.{d}.{s}.weight", .{ layer, e, pn });
                try specs.append(a, .{ .name = wn, .dtype = "I8", .shape = &.{ dim, dim / 2 } });
                try sizes.append(a, dim * (dim / 2));
                const sn = try std.fmt.allocPrint(a, "model.layers.{d}.ffn.experts.{d}.{s}.scale", .{ layer, e, pn });
                try specs.append(a, .{ .name = sn, .dtype = "F8_E8M0", .shape = &.{ dim, dim / 32 } });
                try sizes.append(a, dim * (dim / 32));
            }
        }
    }
    const img = try pk.image(a, specs.items);
    defer a.free(img);
    var total: usize = 0;
    for (sizes.items) |sz| total += sz;
    var at = img.len - total;
    for (sizes.items, 0..) |sz, idx| {
        fillPattern(img[at .. at + sz], idx + 101);
        at += sz;
    }
    try dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = img });
}

fn buildMxfp4Plan(a: std.mem.Allocator, rank: u32, world: u32, experts: u32) !plan.Plan {
    var arena = std.heap.ArenaAllocator.init(a);
    errdefer arena.deinit();
    const al = arena.allocator();
    const dim: u32 = 64;
    const share: partition.Share = .{ .lo = rank * (dim / world), .len = dim / world };
    const whole: partition.Share = .{ .lo = 0, .len = dim };
    const ids: partition.Share = .{ .lo = 0, .len = experts };
    const projs = [_]names.ExpertProj{ .w1, .w2, .w3 };
    const layers = try al.alloc(plan.LayerPlan, 2);
    for ([_]u32{ 0, 1 }, layers) |layer_idx, *lp| {
        const block = try std.fmt.allocPrint(al, "model.layers.{d}", .{layer_idx});
        var ex_plans: [3]plan.ExpertsPlan = undefined;
        for (projs, 0..) |proj, pi| {
            ex_plans[pi] = .{
                .proj = proj,
                .form = .{ .mxfp4 = .{
                    .count = experts,
                    .ids = ids,
                    .n = dim,
                    .k = dim,
                    .rows = if (proj == .w2) whole else share,
                    .cols = if (proj == .w2) share else whole,
                } },
            };
        }
        lp.* = .{
            .index = layer_idx,
            .prefix = block,
            .mode = .swa,
            .groups = &.{},
            .natives = &.{},
            .experts = ex_plans,
            .gate_up_mismatch = 0,
        };
    }
    return .{
        .arena = arena,
        .rank = rank,
        .world = world,
        .layers = layers,
        .top = &.{},
        .head = null,
        .dspark = null,
        .leftovers = &.{},
    };
}

test "dsv41 ssd expert pack: EXL3 uniform and ragged mixed-bpw pack verbatim at TP=1 and TP=2" {
    const a = t.allocator;
    const io = t.io;
    const ragged = [_][3]u32{
        .{ 16, 24, 16 },
        .{ 24, 16, 32 },
        .{ 32, 32, 24 },
    };
    const uniform = [_][3]u32{
        .{ 24, 24, 24 },
        .{ 24, 24, 24 },
    };

    for ([_][]const [3]u32{ &uniform, &ragged }) |cases| {
        var src = t.tmpDir(.{});
        defer src.cleanup();
        var out = t.tmpDir(.{});
        defer out.cleanup();
        try writeSyntheticExl3Checkpoint(a, io, src.dir, cases);
        const sdir = try src.dir.realPathFileAlloc(io, ".", a);
        defer a.free(sdir);
        var pack = try pk.Pack.open(a, io, sdir);
        defer pack.deinit();

        for ([_][2]u32{ .{ 0, 1 }, .{ 0, 2 }, .{ 1, 2 } }) |rw| {
            var pl = try buildExl3Plan(a, rw[0], rw[1], cases);
            defer pl.deinit();
            const sum = try ssd.packFromPlan(a, io, &pack, &pl, out.dir);
            try t.expectEqual(espa.WeightFormat.exl3, sum.format);
            try t.expectEqual(@as(u64, 2 * cases.len), sum.rows_written);
            try t.expect(espa.isPageAligned(ssd.header_bytes, sum.stride_bytes));
            const checked = try ssd.verifyAgainstPlan(a, io, &pack, &pl, out.dir);
            try t.expectEqual(sum.rows_written, checked);
        }
    }
}

test "dsv41 ssd expert pack: native MXFP4 release experts pack verbatim at TP=1 and TP=2" {
    const a = t.allocator;
    const io = t.io;
    var src = t.tmpDir(.{});
    defer src.cleanup();
    var out = t.tmpDir(.{});
    defer out.cleanup();
    try writeSyntheticMxfp4Checkpoint(a, io, src.dir, 4);
    const sdir = try src.dir.realPathFileAlloc(io, ".", a);
    defer a.free(sdir);
    var pack = try pk.Pack.open(a, io, sdir);
    defer pack.deinit();

    for ([_][2]u32{ .{ 0, 1 }, .{ 0, 2 }, .{ 1, 2 } }) |rw| {
        var pl = try buildMxfp4Plan(a, rw[0], rw[1], 4);
        defer pl.deinit();
        const sum = try ssd.packFromPlan(a, io, &pack, &pl, out.dir);
        try t.expectEqual(espa.WeightFormat.mxfp4, sum.format);
        try t.expectEqual(@as(u64, 8), sum.rows_written);
        try t.expect(espa.isPageAligned(ssd.header_bytes, sum.stride_bytes));
        const checked = try ssd.verifyAgainstPlan(a, io, &pack, &pl, out.dir);
        try t.expectEqual(@as(u64, 8), checked);
    }
}

test "dsv41 ssd expert pack: verifier catches bit flips, dirty padding, header tampering, and truncation" {
    const a = t.allocator;
    const io = t.io;
    var src = t.tmpDir(.{});
    defer src.cleanup();
    var out = t.tmpDir(.{});
    defer out.cleanup();
    try writeSyntheticMxfp4Checkpoint(a, io, src.dir, 2);
    const sdir = try src.dir.realPathFileAlloc(io, ".", a);
    defer a.free(sdir);
    var pack = try pk.Pack.open(a, io, sdir);
    defer pack.deinit();
    var pl = try buildMxfp4Plan(a, 0, 1, 2);
    defer pl.deinit();
    const sum = try ssd.packFromPlan(a, io, &pack, &pl, out.dir);

    var name_buf: [64]u8 = undefined;
    const fname = try ssd.packFileName(&name_buf, 0, 1);

    // 1. Single-bit flip in payload byte -> RowDigestMismatch.
    {
        var f = try out.dir.openFile(io, fname, .{ .mode = .read_write });
        defer f.close(io);
        var b: [1]u8 = undefined;
        _ = try f.readPositionalAll(io, &b, ssd.header_bytes + 5);
        b[0] ^= 0x01;
        try f.writePositionalAll(io, &b, ssd.header_bytes + 5);
        try t.expectError(error.RowDigestMismatch, ssd.verifyPack(a, io, out.dir, 0, 1));
        b[0] ^= 0x01;
        try f.writePositionalAll(io, &b, ssd.header_bytes + 5);
    }

    // 2. Non-zero trailing 4 KiB row padding -> NonZeroPadding.
    {
        var f = try out.dir.openFile(io, fname, .{ .mode = .read_write });
        defer f.close(io);
        const pad_at = ssd.header_bytes + sum.stride_bytes - 1;
        try f.writePositionalAll(io, &.{0xFF}, pad_at);
        try t.expectError(error.NonZeroPadding, ssd.verifyPack(a, io, out.dir, 0, 1));
        try f.writePositionalAll(io, &.{0x00}, pad_at);
    }

    // 3. Non-zero header reserved padding -> BadHeader.
    {
        var f = try out.dir.openFile(io, fname, .{ .mode = .read_write });
        defer f.close(io);
        try f.writePositionalAll(io, &.{0x01}, ssd.header_bytes - 1);
        try t.expectError(error.BadHeader, ssd.verifyPack(a, io, out.dir, 0, 1));
        try f.writePositionalAll(io, &.{0x00}, ssd.header_bytes - 1);
    }

    // 4. Clean pack passes again; truncated copy fails with PackSizeMismatch.
    var loaded = try ssd.verifyPack(a, io, out.dir, 0, 1);
    loaded.deinit();
    const bytes = try out.dir.readFileAlloc(io, fname, a, .limited(1 << 24));
    defer a.free(bytes);
    try out.dir.writeFile(io, .{ .sub_path = fname, .data = bytes[0 .. bytes.len - 64] });
    try t.expectError(error.PackSizeMismatch, ssd.verifyPack(a, io, out.dir, 0, 1));
}

test "dsv41 ssd expert config: default off, clean fallback when dir unset, and unified sm_121 cache sizing" {
    const spans = [_]espa.TensorSpec{
        .{ .byte_len = 2 * 1024 * 1024, .align_bytes = 64 },
        .{ .byte_len = 2 * 1024 * 1024, .align_bytes = 64 },
        .{ .byte_len = 2 * 1024 * 1024, .align_bytes = 64 },
    };
    const layout = try espa.RowLayout.init(.{
        .num_layers = 40,
        .experts_per_layer = 384,
        .format = .exl3,
        .base_offset = ssd.header_bytes,
        .tensors = &spans,
    });

    // Default / 0 GiB stays completely disabled.
    try t.expectEqual(ssd.SsdResolution.disabled, try (ssd.SsdConfig{}).resolve(layout, 7));

    // Positive budget with unconfigured SSD dir falls back cleanly without failing.
    const fb = try (ssd.SsdConfig{ .gib = 64.0, .dir = null }).resolve(layout, 7);
    try t.expect(fb == .fallback_unconfigured);
    try t.expectEqual(@as(f64, 64.0), fb.fallback_unconfigured);

    // Positive budget with configured dir builds collapsed unified cache (gpu_slots == host_slots).
    const act = try (ssd.SsdConfig{ .gib = 1.0, .dir = "ssd-pack" }).resolve(layout, 7);
    try t.expect(act == .active);
    try t.expect(act.active.cache.unified_memory);
    try t.expectEqual(act.active.cache.gpu_slots, act.active.cache.host_slots);
    try t.expectEqual(@as(u32, 170), act.active.cache.gpu_slots);
    var cache = try espa.InclusiveCache.init(t.allocator, act.active.cache);
    defer cache.deinit();

    // Undersized budget (< active minimum) and invalid budgets are refused.
    try t.expectError(
        error.InsufficientTierCapacity,
        (ssd.SsdConfig{ .gib = 0.01, .dir = "ssd-pack" }).resolve(layout, 7),
    );
    try t.expectError(error.InvalidSsdBudget, (ssd.SsdConfig{ .gib = -1.0, .dir = "ssd-pack" }).resolve(layout, 7));
    try t.expectError(
        error.InvalidSsdBudget,
        (ssd.SsdConfig{ .gib = std.math.nan(f64), .dir = "ssd-pack" }).resolve(layout, 7),
    );
}

test "dsv41 ssd expert pack: failed replacement keeps previous binary/manifest pair intact with zero stale temps" {
    const a = t.allocator;
    const io = t.io;
    var src1 = t.tmpDir(.{});
    defer src1.cleanup();
    var src2 = t.tmpDir(.{});
    defer src2.cleanup();
    var out = t.tmpDir(.{ .iterate = true });
    defer out.cleanup();

    try writeSyntheticMxfp4Checkpoint(a, io, src1.dir, 2);
    try writeSyntheticMxfp4Checkpoint(a, io, src2.dir, 2);
    // Flip a weight byte in src2 so replacement digests differ from src1.
    {
        var f = try src2.dir.openFile(io, "model.safetensors", .{ .mode = .read_write });
        defer f.close(io);
        const st = try f.stat(io);
        var b: [1]u8 = undefined;
        _ = try f.readPositionalAll(io, &b, st.size - 1);
        b[0] ^= 0x5A;
        try f.writePositionalAll(io, &b, st.size - 1);
    }

    const s1 = try src1.dir.realPathFileAlloc(io, ".", a);
    defer a.free(s1);
    const s2 = try src2.dir.realPathFileAlloc(io, ".", a);
    defer a.free(s2);
    var p1 = try pk.Pack.open(a, io, s1);
    defer p1.deinit();
    var p2 = try pk.Pack.open(a, io, s2);
    defer p2.deinit();
    var pl = try buildMxfp4Plan(a, 0, 1, 2);
    defer pl.deinit();

    _ = try ssd.packFromPlan(a, io, &p1, &pl, out.dir);
    var orig = try ssd.verifyPack(a, io, out.dir, 0, 1);
    defer orig.deinit();

    // Failing during manifest staging or manifest rename must preserve src1's published pair intact.
    try t.expectError(
        error.ManifestStageFailed,
        ssd.packFromPlanWithFault(a, io, &p2, &pl, out.dir, .fail_manifest_stage),
    );
    try t.expectEqual(@as(u64, 4), try ssd.verifyAgainstPlan(a, io, &p1, &pl, out.dir));

    try t.expectError(
        error.ManifestPublishFailed,
        ssd.packFromPlanWithFault(a, io, &p2, &pl, out.dir, .fail_manifest_rename),
    );
    try t.expectEqual(@as(u64, 4), try ssd.verifyAgainstPlan(a, io, &p1, &pl, out.dir));

    // Only the two published files remain in out.dir (no leftover staging or backup files).
    var count: usize = 0;
    var it = out.dir.iterate();
    while (try it.next(io)) |_| count += 1;
    try t.expectEqual(@as(usize, 2), count);
}
