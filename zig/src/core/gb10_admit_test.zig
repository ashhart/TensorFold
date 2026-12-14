//! Unified-memory admission: engine parity per family, vision and expert peaks, one-byte boundaries, overflow, faults.
const std = @import("std");
const ga = @import("gb10_admit.zig");
const fam = @import("gb10_admit_families.zig");
const t = std.testing;

const gib: u64 = 1 << 30;
const bytes: fam.Bytes = .{ .weights = 60 * gib, .load_staging = gib, .encoder = 800 << 20 };
const req: ga.Request = .{ .streams = 4, .context = 32768, .batch = 2048, .images = 2, .image_side = 1120 };
const text_req: ga.Request = .{ .streams = 4, .context = 32768, .batch = 2048 };
const roomy: ga.Device = .{ .total = 1 << 40, .headroom = 8 * gib };

fn admitted(v: ga.Verdict) !ga.Ledger {
    return switch (v) {
        .admitted => |l| l,
        .refused => |r| {
            std.debug.print("refused {s} at {s} ({s})\n", .{ r.family, @tagName(r.component), @tagName(r.cause) });
            return error.TestUnexpectedResult;
        },
    };
}

fn refused(v: ga.Verdict) !ga.Refusal {
    return switch (v) {
        .refused => |r| r,
        .admitted => error.TestUnexpectedResult,
    };
}

fn reqFor(spec: ga.Spec) ga.Request {
    return if (spec.vision == null) text_req else req;
}

fn stream(spec_of: *const fn (fam.Bytes) ga.Spec, context: u32) u64 {
    return (spec_of(bytes).stream)(context).?;
}

test "gb10 admission: Flash Next's stream equals the engine's pinned seqBytes and its per-token steps" {
    try t.expectEqual(@as(u64, 1_977_913_344), stream(fam.flashNext, 65536));
    const per_token: u64 = 12 * (2 * 2 * 256 * 2 + 128 * 2);
    try t.expectEqual(per_token, stream(fam.flashNext, 6) - stream(fam.flashNext, 5));
    try t.expectEqual(per_token + 12 * 128 * 2, stream(fam.flashNext, 5) - stream(fam.flashNext, 4));
}

test "gb10 admission: Inkling 2 Mini's caches equal the pinned layout, and its stream adds the pinned lane parts" {
    try t.expectEqual(@as(u64, 34_866_888_704), fam.inklingCaches(1_048_576).?);
    const backup: u64 = 48 * 79_872;
    const hist: u64 = 48 * (2 * 1024 + 2 * 2304) * 16 * 4;
    for ([_]u32{ 1, 64, 65, 2047, 2048, 8192, 1_048_576 }) |c| {
        const stride = std.mem.alignForward(u64, fam.inklingCaches(c).?, 256);
        try t.expectEqual(48 * 4 * 32 + backup + hist + 200_058 * 4 + 32, stream(fam.inkling2, c) - stride);
    }
    try t.expectEqual(@as(u64, 8 * 8192 * 4096 + 40 * 3072 * 4096 + 48 * 79_872), fam.inklingCaches(8192).?);
    try t.expectEqual(@as(u64, 8 * 64 * 4096 + 40 * 1024 * 4096 + 48 * 79_872), fam.inklingCaches(1).?);
}

test "gb10 admission: ERNIE's fixed part equals the pinned release layout, and its stream adds pages and logits" {
    try t.expectEqual(@as(u64, 37 * (415 * 1024 + 384 * 4096) + 6 * 4096 * 256 + 8 * 4), fam.ernieFixed(4096, 256).?);
    // production: context + 8 positions, chunks of 1024 rows, so 1151 window rows and 1152 compressor rows
    const p: u64 = 32768 + 8;
    const fixed = 37 * ((p / 128 + 1151) * 1024 + 1152 * 4096) + 6 * p * 256 + (p + 511) / 512 * 4;
    try t.expectEqual(fixed + 6 * std.mem.alignForward(u64, p, 512) * 1152 + 201_216 * 4, stream(fam.ernie55, 32768));
    try t.expectEqual(fam.ernieFixed(100, 100).?, 37 * ((100 / 128 + 100) * 1024 + 100 * 4096) + 6 * 100 * 256 + 4);
}

test "gb10 admission: a MiniMax rank's stream is its pinned capacity of 1280-byte rows and its logits share" {
    // cuda_native.zig pins capacity(32768) == 32896; cuda_shard.zig pins rank 0's vocabulary share at 100,096
    try t.expectEqual(@as(u64, 60 * 32896 * 1280 + 100_096 * 2), stream(fam.minimaxM3, 32768));
    try t.expectEqual(@as(u64, 60 * 128 * 1280 + 100_096 * 2), stream(fam.minimaxM3, 112));
    try t.expectEqual(@as(u64, 60 * 256 * 1280 + 100_096 * 2), stream(fam.minimaxM3, 113));
}

/// GLM's state fields in `stateSizes` order, each rounded to 256 bytes as the arena takes them.
fn glmArena(context: u64) u64 {
    const cap = std.mem.alignForward(u64, context + 32, 64);
    const n: u64 = 64 * 128;
    const nk: u64 = 34;
    const kw: u64 = 3 * 64 * 128 + 2 * 128 + 64;
    var sizes: [8 + 12 * 4 + 2]u64 = undefined;
    sizes[0..8].* = .{ 4, nk * 3 * 3 * n * 2, 2 * nk * 64 * 128 * 128 * 4, nk * 32 * kw * 2, nk * 32 * n * 4, nk * 32 * n * 2, nk * 32 * n * 4, nk * 32 * 64 * 4 };
    for (0..12) |j| sizes[8 + 4 * j ..][0..4].* = .{ cap * 512 * 2, @as(u64, @min(cap, 4096)) * 128 * 2, @as(u64, @min(cap, 4096)) * 128 * 2, (cap / 4 + 2) * 128 * 2 };
    sizes[56..].* = .{ 4, 4096 * 2 };
    var total: u64 = 0;
    for (sizes) |s| total += std.mem.alignForward(u64, s, 256);
    return total;
}

test "gb10 admission: GLM's stream equals its state arena field by field across the ring edge" {
    for ([_]u32{ 1, 31, 32, 33, 4000, 4064, 4065, 8192, 32768, 1_000_000 }) |c| {
        try t.expectEqual(glmArena(c), stream(fam.glm, c));
    }
    try t.expectEqual(@as(u64, 512_465_408), stream(fam.glm, 4064));
}

/// The Qwen4 35B-A3B layout as `Layout.of` reserves it, range by range at 16 bytes, then 18 frames and the logits.
fn qwen4Layout(capacity: u64) u64 {
    var kv: u64 = 0;
    var state: u64 = 0;
    for (0..40) |layer| {
        const parts: []const u64 = if (layer % 4 == 3)
            &.{ capacity * 2 * 256 * 2, capacity * 2 * 256 * 2, capacity * 128 * 2, @max(1, capacity / 4) * 128 * 2 }
        else
            &.{ 3 * (2 * 16 * 128 + 32 * 128) * 2, 32 * 128 * 128 * 4 };
        const end = if (layer % 4 == 3) &kv else &state;
        for (parts) |p| end.* = std.mem.alignForward(u64, end.*, 16) + p;
        if (layer == 2) state = std.mem.alignForward(u64, state, 16) + 3 * 3 * 2048 * 4 * 2;
    }
    return kv + 18 * state + 248_320 * 2;
}

test "gb10 admission: Qwen4's stream equals its layout's reserved ranges, frames and logits" {
    for ([_]u32{ 1, 3, 4, 5, 7, 8, 4096, 8192, 32768, 1_048_576 }) |c| try t.expectEqual(qwen4Layout(c), stream(fam.qwen4, c));
    try t.expectEqual(@as(u64, 1_356_141_568), stream(fam.qwen4, 8192));
}

test "gb10 admission: every family's stream grows with context and is defined up to its longest" {
    for (fam.all) |spec_of| {
        const spec = spec_of(bytes);
        var last: u64 = 0;
        for ([_]u32{ 1, 2, 3, 4, 5, 63, 64, 65, 127, 128, 129, 511, 512, 513, 1023, 1024, 1025, 2047, 2048, 2049, 4064, 4065, 4096, 4097, 65536 }) |c| {
            const now = (spec.stream)(c).?;
            try t.expect(now >= last);
            last = now;
        }
        try t.expect((spec.stream)(spec.max_context).? >= last);
        const l = try admitted(try ga.admit(spec, text_req, roomy));
        try t.expectEqual(4 * (spec.stream)(32768).?, l.kv_pool);
        var drafted = spec;
        drafted.draft = 12345;
        try t.expectEqual(l.kv_pool + 4 * 12345, (try admitted(try ga.admit(drafted, text_req, roomy))).kv_pool);
    }
}

test "gb10 admission: each ledger adds its components, and the peak is the larger of startup and runtime" {
    for (fam.all) |spec_of| {
        const spec = spec_of(bytes);
        const r = reqFor(spec);
        const l = try admitted(try ga.admit(spec, r, roomy));
        try t.expectEqual(bytes.weights, l.weights);
        try t.expectEqual(ga.kvPool(spec, r).?, l.kv_pool);
        try t.expectEqual(ga.visionStaging(spec.vision, r).?, l.vision_staging);
        try t.expectEqual(ga.expertWorkspace(spec.experts, r).?, l.expert_workspace);
        try t.expectEqual(bytes.weights + gib + 8 * gib, l.startup);
        try t.expectEqual(l.weights + l.kv_pool + l.vision_staging + l.expert_workspace + l.headroom, l.runtime);
        try t.expectEqual(@max(l.startup, l.runtime), l.peak);
    }
}

/// One image's f32 pixels and merged bf16 feature rows, written out from the media plan.
fn image(side: u64, patch: u64, temporal: u64, out_hidden: u64) u64 {
    const grid = side / patch;
    const patches = grid * grid;
    return patches * (3 * temporal * patch * patch) * 4 + patches / 4 * out_hidden * 2;
}

test "gb10 admission: images add their pixels, features and the plan's positions; the tower is resident without" {
    for (fam.all) |spec_of| {
        const spec = spec_of(bytes);
        const v = spec.vision orelse continue;
        const plain = try admitted(try ga.admit(spec, text_req, roomy));
        try t.expectEqual(v.encoder + 4 * @as(u64, v.stream_rows) * v.out_hidden * 2, plain.vision_staging);
        for ([_]u32{ 1, 2, 7 }) |n| {
            var with = req;
            with.images = n;
            const l = try admitted(try ga.admit(spec, with, roomy));
            const each = if (v.stream_rows == 0) image(1120, v.patch, v.temporal, v.out_hidden) else 2 * 1120 * 1120 * 3 * 4;
            const plan: u64 = if (v.stream_rows == 0) 32768 * 16 else 0;
            try t.expectEqual(plain.vision_staging + n * each + plan, l.vision_staging);
            try t.expectEqual(plain.runtime + (l.vision_staging - plain.vision_staging), l.runtime);
        }
    }
    try t.expectEqual(@as(u64, 4 * 4096 * 6144 * 2), ga.visionStaging(fam.minimaxM3(bytes).vision, text_req).? - (800 << 20));
    for ([_]*const fn (fam.Bytes) ga.Spec{ fam.inkling2, fam.ernie55 }) |spec_of| {
        try t.expect(spec_of(bytes).vision == null);
        try t.expectError(error.ImagesWithoutVision, ga.admit(spec_of(bytes), req, ga.gb10));
    }
    try t.expect(fam.qwen4(.{ .weights = gib }).vision == null);
}

test "gb10 admission: expert scratch scales with the forward batch, routes in a latent, and a dense spec has none" {
    for (fam.all) |spec_of| {
        const spec = spec_of(bytes);
        const one = ga.expertWorkspace(spec.experts, .{ .streams = 1, .context = 1, .batch = 1 }).?;
        try t.expect(one > 0);
        for ([_]u32{ 2, 512, 8192 }) |batch| try t.expectEqual(batch * one, ga.expertWorkspace(spec.experts, .{ .streams = 1, .context = 1, .batch = batch }).?);
    }
    const e = fam.ernie55(bytes).experts.?;
    const latent = (10 * (2 * 2048 + 2048) + (2 * 2048 + 4096) + 512) * 4 + 10 * 8;
    try t.expectEqual(@as(u64, latent), ga.expertWorkspace(e, .{ .streams = 1, .context = 1, .batch = 1 }).?);
    var dense = fam.minimaxM3(bytes);
    dense.experts = null;
    try t.expectEqual(@as(u64, 0), ga.expertWorkspace(dense.experts, req));
}

test "gb10 admission: GB10 keeps 8 of 128 GiB; Qwen4 at four 32K streams fits, at 32 streams of 1M it does not" {
    try t.expectEqual(@as(u64, 137438953472), ga.gb10.total);
    try t.expectEqual(@as(u64, 8589934592), ga.gb10.headroom);
    const spec = fam.qwen4(.{ .weights = 20 * gib, .load_staging = gib, .encoder = 800 << 20 });
    _ = try admitted(try ga.admit(spec, req, ga.gb10));
    const r = try refused(try ga.admit(spec, .{ .streams = 32, .context = 1 << 20, .batch = 2048 }, ga.gb10));
    try t.expectEqual(ga.Component.kv_pool, r.component);
    try t.expectEqual(ga.Cause.exceeds, r.cause);
}

/// Bytes through component `c` in the order admission adds them.
fn through(l: ga.Ledger, c: ga.Component) u64 {
    var sum: u64 = 0;
    for (std.enums.values(ga.Component)) |x| {
        sum += l.get(x);
        if (x == c) return sum;
    }
    unreachable;
}

test "gb10 admission: one byte short names each component that crosses; its exact total passes it" {
    for (fam.all) |spec_of| {
        var spec = spec_of(bytes);
        spec.load_staging = 0;
        const headroom: u64 = 1 << 20;
        const full = try admitted(try ga.admit(spec, reqFor(spec), .{ .total = 1 << 40, .headroom = headroom }));
        try t.expectEqual(full.runtime, full.peak);
        for (std.enums.values(ga.Component)) |c| {
            if (full.get(c) == 0) continue;
            const edge = through(full, c);
            if (edge - 1 <= headroom) continue;
            const r = try refused(try ga.admit(spec, reqFor(spec), .{ .total = edge - 1, .headroom = headroom }));
            errdefer std.debug.print("{s} {s}: refused at {s}\n", .{ spec.family, @tagName(c), @tagName(r.component) });
            try t.expectEqual(c, r.component);
            try t.expectEqual(ga.Cause.exceeds, r.cause);
            try t.expectEqual(edge, r.need);
            try t.expectEqual(@as(u64, 1), r.need - r.limit);
            const past = try ga.admit(spec, reqFor(spec), .{ .total = edge, .headroom = headroom });
            if (past == .refused) try t.expect(@backingInt(past.refused.component) > @backingInt(c));
        }
        _ = try admitted(try ga.admit(spec, reqFor(spec), .{ .total = full.peak, .headroom = headroom }));
        try t.expectEqual(ga.Component.headroom, (try refused(try ga.admit(spec, reqFor(spec), .{ .total = full.peak - 1, .headroom = headroom }))).component);
    }
}

test "gb10 admission: a load staging peak past runtime refuses at weights one byte short, and passes at its total" {
    var spec = fam.inkling2(bytes);
    spec.load_staging = 400 * gib;
    const l = try admitted(try ga.admit(spec, text_req, roomy));
    try t.expectEqual(l.startup, l.peak);
    try t.expect(l.startup > l.runtime);
    const r = try refused(try ga.admit(spec, text_req, .{ .total = l.startup - 1, .headroom = 8 * gib }));
    try t.expectEqual(ga.Component.weights, r.component);
    try t.expectEqual(@as(u64, 1), r.need - r.limit);
    _ = try admitted(try ga.admit(spec, text_req, .{ .total = l.startup, .headroom = 8 * gib }));
}

test "gb10 admission: an overflowing byte count refuses by its component, never wraps" {
    const max = std.math.maxInt(u64);
    const big = std.math.maxInt(u32);
    var vision = fam.qwen4(bytes);
    vision.vision.?.out_hidden = big;
    var set_aside = fam.minimaxM3(bytes);
    set_aside.vision.?.stream_rows = big;
    var experts = fam.glm(bytes);
    experts.experts.?.width = big;
    var drafted = fam.flashNext(bytes);
    drafted.draft = max - 1;
    var weights = fam.glm(bytes);
    weights.weights = max / 2;
    weights.load_staging = max / 2 + 2;
    var running = fam.minimaxM3(bytes);
    running.weights = max - 1024;
    running.load_staging = 0;
    const Case = struct { spec: ga.Spec, r: ga.Request, dev: ga.Device = ga.gb10, at: ga.Component };
    for ([_]Case{
        .{ .spec = fam.qwen4(bytes), .r = .{ .streams = big, .context = 1 << 20, .batch = 1 }, .at = .kv_pool },
        .{ .spec = drafted, .r = text_req, .at = .kv_pool },
        .{ .spec = vision, .r = .{ .streams = 1, .context = 1, .batch = 1, .images = big, .image_side = 32 * 65535 }, .at = .vision_staging },
        .{ .spec = set_aside, .r = .{ .streams = big, .context = 1, .batch = 1 }, .at = .vision_staging },
        .{ .spec = experts, .r = .{ .streams = 1, .context = 1, .batch = big }, .at = .expert_workspace },
        .{ .spec = weights, .r = .{ .streams = 1, .context = 1, .batch = 1 }, .dev = .{ .total = max, .headroom = 1 }, .at = .weights },
        .{ .spec = running, .r = .{ .streams = 1, .context = 1, .batch = 1 }, .dev = .{ .total = max, .headroom = 1 }, .at = .kv_pool },
    }) |c| {
        const r = try refused(try ga.admit(c.spec, c.r, c.dev));
        errdefer std.debug.print("{s}: {s}\n", .{ @tagName(c.at), @tagName(r.component) });
        try t.expectEqual(c.at, r.component);
        try t.expectEqual(ga.Cause.overflow, r.cause);
        const text = try r.describe(t.allocator);
        defer t.allocator.free(text);
        try t.expect(std.mem.indexOf(u8, text, @tagName(c.at)) != null);
        try t.expect(std.mem.indexOf(u8, text, "overflows") != null);
    }
    var sum: ga.Sum = .{};
    sum.add(&.{ max, 2 });
    try t.expectEqual(@as(?u64, null), sum.total);
    sum = .{ .total = max };
    sum.add(&.{1});
    try t.expectEqual(@as(?u64, null), sum.total);
    try t.expectEqual(@as(?u64, null), ga.alignUp(max, 64));
    try t.expectEqual(@as(?u64, null), ga.alignUp(1, 0));
}

fn empty(_: u32) ?u64 {
    return 0;
}

test "gb10 admission: planted malformed geometry is refused by name before any byte is counted" {
    const base = fam.qwen4(bytes);
    const one: ga.Request = .{ .streams = 1, .context = 1, .batch = 1 };
    const Fault = struct { err: ga.Geometry, spec: ga.Spec, r: ga.Request = req, dev: ga.Device = ga.gb10 };
    var f: [15]Fault = @splat(.{ .err = error.ZeroWeights, .spec = base });
    f[0].spec.weights = 0;
    f[1] = .{ .err = error.ZeroStreams, .spec = base, .r = .{ .streams = 0, .context = 1, .batch = 1 } };
    f[2] = .{ .err = error.ZeroContext, .spec = base, .r = .{ .streams = 1, .context = 0, .batch = 1 } };
    f[3] = .{ .err = error.ZeroBatch, .spec = base, .r = .{ .streams = 1, .context = 1, .batch = 0 } };
    f[4] = .{ .err = error.ContextPastFamily, .spec = fam.flashNext(bytes), .r = .{ .streams = 1, .context = 262145, .batch = 1 } };
    f[5] = .{ .err = error.EmptyStream, .spec = base };
    f[5].spec.stream = empty;
    f[6] = .{ .err = error.ZeroVisionGeometry, .spec = base };
    f[6].spec.vision.?.patch = 0;
    f[7] = .{ .err = error.ImagesWithoutVision, .spec = fam.inkling2(bytes) };
    f[8] = .{ .err = error.ImageNotPatchAligned, .spec = base, .r = .{ .streams = 1, .context = 1, .batch = 1, .images = 1, .image_side = 1136 } };
    f[9] = .{ .err = error.ImageNotPatchAligned, .spec = base, .r = .{ .streams = 1, .context = 1, .batch = 1, .images = 1 } };
    f[10] = .{ .err = error.ZeroExpertGeometry, .spec = base };
    f[10].spec.experts.?.width = 0;
    f[11] = .{ .err = error.ActivePastRouted, .spec = base };
    f[11].spec.experts.?.active = 257;
    f[12] = .{ .err = error.SharedWithoutWidth, .spec = base };
    f[12].spec.experts.?.shared_width = 0;
    f[13] = .{ .err = error.HeadroomPastTotal, .spec = base, .dev = .{ .total = gib, .headroom = gib } };
    f[14] = .{ .err = error.ZeroVisionGeometry, .spec = base };
    f[14].spec.vision.?.out_hidden = 0;
    for (f) |c| {
        errdefer std.debug.print("{s}\n", .{@errorName(c.err)});
        try t.expectError(c.err, ga.admit(c.spec, c.r, c.dev));
    }
    _ = try admitted(try ga.admit(fam.flashNext(bytes), .{ .streams = 1, .context = 262144, .batch = 1 }, roomy));
    _ = try admitted(try ga.admit(base, .{ .streams = 1, .context = 1, .batch = 1, .images = 1, .image_side = 32 }, roomy));
    _ = try admitted(try ga.admit(base, one, roomy));
    var all_active = base;
    all_active.experts.?.active = all_active.experts.?.routed;
    _ = try admitted(try ga.admit(all_active, one, roomy));
}

test "gb10 admission: a refusal names its component and every term, and the bytes over the limit" {
    const spec = fam.minimaxM3(bytes);
    const l = try admitted(try ga.admit(spec, req, .{ .total = 1 << 40, .headroom = gib }));
    const r = try refused(try ga.admit(spec, req, .{ .total = l.weights + l.kv_pool - 7, .headroom = gib }));
    const text = try r.describe(t.allocator);
    defer t.allocator.free(text);
    try t.expectStringStartsWith(text, "unified memory admission refused minimax-m3 at kv_pool: weights 64424509440 (+1073741824 load staging");
    try t.expectStringEndsWith(text, "(7 over)");
    inline for (.{ "kv_pool ", "vision_staging ", "expert_workspace ", "headroom " }) |name| try t.expect(std.mem.indexOf(u8, text, name) != null);
}
