//! Host unit and contract tests for DeepSeek-V4.1 unified-memory SSD routed-expert runtime.
const std = @import("std");
const t = std.testing;
const core = @import("core");
const espa = core.espa_expert_stream;
const exl3 = core.exl3_layout;
const Config = @import("config.zig").Config;
const pk = @import("pack.zig");
const plan = @import("plan.zig");
const names = @import("names.zig");
const named = @import("named.zig");
const reads = @import("pack_read.zig");
const ssd_pack = @import("ssd_expert_pack.zig");
const ssd_rt = @import("ssd_expert_runtime.zig");

fn fillPattern(buf: []u8, seed: usize) void {
    for (buf, 0..) |*b, i| b.* = @truncate(seed * 53 +% i * 19 +% (i / 23));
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
                const tr_nm = try std.fmt.allocPrint(a, "model.layers.{d}.ffn.experts.{d}.{s}.trellis", .{ layer, e, pn });
                errdefer a.free(tr_nm);
                try specs.append(a, .{ .name = tr_nm, .dtype = "I16", .shape = try a.dupe(usize, &.{ k_tiles, n_tiles, w }) });
                try sizes.append(a, k_tiles * n_tiles * w * 2);

                const suh_nm = try std.fmt.allocPrint(a, "model.layers.{d}.ffn.experts.{d}.{s}.suh", .{ layer, e, pn });
                errdefer a.free(suh_nm);
                try specs.append(a, .{ .name = suh_nm, .dtype = "F16", .shape = try a.dupe(usize, &.{k_tiles * 16}) });
                try sizes.append(a, k_tiles * 16 * 2);

                const svh_nm = try std.fmt.allocPrint(a, "model.layers.{d}.ffn.experts.{d}.{s}.svh", .{ layer, e, pn });
                errdefer a.free(svh_nm);
                try specs.append(a, .{ .name = svh_nm, .dtype = "F16", .shape = try a.dupe(usize, &.{n_tiles * 16}) });
                try sizes.append(a, n_tiles * 16 * 2);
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

/// In-memory device pointer-table mirror that also holds a shared-expert sentinel at index `[E]`.
const MockTableSink = struct {
    const shared_base: u64 = 0xDEAD_BEEF_0000_0000;
    tables: [2][3][7]u64 = undefined,
    uploads: u32 = 0,

    fn init() MockTableSink {
        var s: MockTableSink = .{};
        for (0..2) |L| {
            for (0..3) |p| {
                @memset(s.tables[L][p][0..6], 0);
                s.tables[L][p][6] = shared_base + @as(u64, L) * 16 + p;
            }
        }
        return s;
    }

    pub fn uploadLayer(self: *MockTableSink, checkpoint_layer: u32, ptrs: [3][]const u64) !void {
        if (checkpoint_layer >= 2) return error.LayerNotInPack;
        for (0..3) |p| {
            try t.expectEqual(@as(usize, 6), ptrs[p].len);
            @memcpy(self.tables[checkpoint_layer][p][0..6], ptrs[p]);
        }
        self.uploads += 1;
    }

    fn expectSharedIntact(self: *const MockTableSink) !void {
        for (0..2) |L| {
            for (0..3) |p| {
                try t.expectEqual(shared_base + @as(u64, L) * 16 + p, self.tables[L][p][6]);
            }
        }
    }
};

fn expectActivePointersMatchCheckpoint(
    a: std.mem.Allocator,
    io: std.Io,
    pack: *const pk.Pack,
    pl: *const plan.Plan,
    sink: *const MockTableSink,
    layer: u32,
    active_experts: []const u16,
) !void {
    const lp = &pl.layers[layer];
    var scratch: reads.Scratch = .{};
    defer scratch.deinit(a);
    var nb: [256]u8 = undefined;
    for (active_experts) |e| {
        for (ssd_rt.proj_order, 0..) |pi, slot| {
            const ex = lp.experts[pi].form.exl3;
            const part = ex.parts[e];
            const byte_len: usize = @intCast(part.trellis.bytes());
            const want = try a.alloc(u8, byte_len);
            defer a.free(want);
            const info = try pack.need(try std.fmt.bufPrint(&nb, "{s}.trellis", .{ex.prefixes[e]}));
            try pack.readScratch(io, info, part.trellis, want, &scratch, a);

            const addr = sink.tables[layer][slot][e];
            try t.expect(addr != 0);
            const got: [*]const u8 = @ptrFromInt(@as(usize, @intCast(addr)));
            try t.expectEqualSlices(u8, want, got[0..byte_len]);
        }
    }
}

test "dsv41 ssd runtime: admitDevice enforces sm_121 ATS and EXL3/MXFP4 formats" {
    try ssd_rt.admitDevice(121, true, .exl3);
    try t.expectError(error.UnsupportedDevice, ssd_rt.admitDevice(120, true, .exl3));
    try t.expectError(error.UnsupportedDevice, ssd_rt.admitDevice(89, true, .exl3));
    try t.expectError(error.UnsupportedDevice, ssd_rt.admitDevice(121, false, .exl3));
    try ssd_rt.admitDevice(121, true, .release_fp8);
}

test "dsv41 ssd runtime: ragged EXL3 TP=2 eviction, zeroing, byte-exact pointers, and shared preservation" {
    const a = t.allocator;
    const io = t.io;
    var tmp_ckpt = t.tmpDir(.{ .iterate = true });
    defer tmp_ckpt.cleanup();
    var tmp_ssd = t.tmpDir(.{ .iterate = true });
    defer tmp_ssd.cleanup();

    // 6 routed experts per layer with mixed 2-bit / 3-bit / 4-bit widths across w1/w2/w3.
    const words = [_][3]u32{
        .{ 32, 32, 32 },
        .{ 48, 32, 48 },
        .{ 64, 48, 64 },
        .{ 32, 48, 32 },
        .{ 48, 64, 48 },
        .{ 64, 32, 64 },
    };
    try writeSyntheticExl3Checkpoint(a, io, tmp_ckpt.dir, &words);
    const ckpt_dir = try tmp_ckpt.dir.realPathFileAlloc(io, ".", a);
    defer a.free(ckpt_dir);
    const ssd_dir = try tmp_ssd.dir.realPathFileAlloc(io, ".", a);
    defer a.free(ssd_dir);

    var pack = try pk.Pack.open(a, io, ckpt_dir);
    defer pack.deinit();

    // Pack and exercise BOTH ranks of TP=2 independently.
    for ([_]u32{ 0, 1 }) |rank| {
        var pl = try buildExl3Plan(a, rank, 2, &words);
        defer pl.deinit();
        const built = try ssd_pack.packFromPlan(a, io, &pack, &pl, tmp_ssd.dir);

        // Tight 4-slot slab across 12 total experts (2 layers x 6 experts) to force multi-layer evictions.
        const budget = built.stride_bytes * 4;
        var rt = try ssd_rt.Runtime.openPath(a, io, ssd_dir, rank, 2, budget, 2, .{ .verify_rows = true });
        defer rt.deinit();
        try rt.validateAgainstPlan(&pl);
        try t.expectEqual(@as(u32, 4), rt.slotCount());
        try t.expect(rt.hasLayer(0));
        try t.expect(rt.hasLayer(1));
        try t.expect(!rt.hasLayer(99));

        // Mismatched rank plan must fail closed.
        var wrong_pl = try buildExl3Plan(a, 1 - rank, 2, &words);
        defer wrong_pl.deinit();
        try t.expectError(error.PackPlanMismatch, rt.validateAgainstPlan(&wrong_pl));

        var sink = MockTableSink.init();

        // Step 1 (layer 0): includes duplicates, shared expert ID (6), and dropped sentinels (-1, 7).
        const s1 = try rt.ensureLayer(0, &.{ 0, 2, 0, 6, -1, 7 }, &sink);
        try t.expectEqual(@as(u32, 2), s1.unique_routed);
        try t.expectEqual(@as(u32, 0), s1.hits);
        try t.expectEqual(@as(u32, 2), s1.misses);
        try t.expectEqual(@as(u32, 0), s1.evictions);
        try t.expectEqual(@as(u32, 1), s1.dirty_layers);
        try rt.cache.verifyInvariants();
        try sink.expectSharedIntact();
        try expectActivePointersMatchCheckpoint(a, io, &pack, &pl, &sink, 0, &.{ 0, 2 });

        // Step 2 (layer 1): fills remaining 2 slots (4/4 full, 0 evictions).
        const s2 = try rt.ensureLayer(1, &.{ 1, 3, 6 }, &sink);
        try t.expectEqual(@as(u32, 2), s2.misses);
        try t.expectEqual(@as(u32, 0), s2.evictions);
        try rt.cache.verifyInvariants();
        try sink.expectSharedIntact();
        try expectActivePointersMatchCheckpoint(a, io, &pack, &pl, &sink, 1, &.{ 1, 3 });

        // Step 3 (layer 1 hit repeat): 100% cache hit -> 0 misses, 0 bytes read, 0 dirty uploads!
        const uploads_before = sink.uploads;
        const s3 = try rt.ensureLayer(1, &.{ 3, 1, 6 }, &sink);
        try t.expectEqual(@as(u32, 2), s3.hits);
        try t.expectEqual(@as(u32, 0), s3.misses);
        try t.expectEqual(@as(u64, 0), s3.bytes_read);
        try t.expectEqual(@as(u32, 0), s3.dirty_layers);
        try t.expectEqual(uploads_before, sink.uploads);
        try rt.cache.verifyInvariants();

        // Step 4 (layer 0 with 3 new experts): forces eviction of prior slots and zeroes evicted pointers.
        const s4 = try rt.ensureLayer(0, &.{ 4, 5, 1 }, &sink);
        try t.expectEqual(@as(u32, 3), s4.misses);
        try t.expectEqual(@as(u32, 3), s4.evictions);
        try rt.cache.verifyInvariants();
        try sink.expectSharedIntact();
        try expectActivePointersMatchCheckpoint(a, io, &pack, &pl, &sink, 0, &.{ 4, 5, 1 });

        // Every non-resident expert across both layers must have 0 in all 3 pointer tables.
        for (0..2) |L| {
            for (0..6) |e| {
                const resident = (try rt.cache.gpuSlotOf(.{ .layer = @intCast(L), .expert = @intCast(e) })) != null;
                for (0..3) |p| {
                    if (resident) {
                        try t.expect(sink.tables[L][p][e] != 0);
                    } else {
                        try t.expectEqual(@as(u64, 0), sink.tables[L][p][e]);
                    }
                }
            }
        }

        // Non-SSD layer (e.g. DSpark draft layer) is a clean no-op with zero uploads.
        const uploads_noop = sink.uploads;
        const s_noop = try rt.ensureLayer(99, &.{ 0, 1, 2 }, &sink);
        try t.expectEqual(@as(u32, 0), s_noop.unique_routed);
        try t.expectEqual(uploads_noop, sink.uploads);

        // Requesting more unique routed experts than slab capacity fails closed before mutating cache.
        try t.expectError(error.InsufficientTierCapacity, rt.ensureLayer(0, &.{ 0, 1, 2, 3, 4 }, &sink));
        try rt.cache.verifyInvariants();

        // End-of-window / drain unpin leaves zero pinned slots.
        try rt.releasePinned();
        try rt.cache.verifyInvariants();
        for (rt.cache.gpu_slots) |gs| try t.expectEqual(@as(u16, 0), gs.pinned_count);
    }
}

test "dsv41 ssd runtime: named.Builder skip_routed_trellis omits trellises and preserves suh/svh byte-for-byte" {
    const a = t.allocator;
    const io = t.io;
    var tmp_ckpt = t.tmpDir(.{ .iterate = true });
    defer tmp_ckpt.cleanup();

    const words = [_][3]u32{
        .{ 32, 32, 32 },
        .{ 48, 32, 48 },
        .{ 32, 48, 32 },
    };
    try writeSyntheticExl3Checkpoint(a, io, tmp_ckpt.dir, &words);
    const ckpt_dir = try tmp_ckpt.dir.realPathFileAlloc(io, ".", a);
    defer a.free(ckpt_dir);

    var pack = try pk.Pack.open(a, io, ckpt_dir);
    defer pack.deinit();
    var pl = try buildExl3Plan(a, 0, 1, &words);
    defer pl.deinit();

    var full_b: named.Builder = .{ .gpa = a, .io = io, .pack = &pack, .skip_routed_trellis = false };
    defer full_b.deinit();
    try full_b.layer(&pl.layers[0], 1, 0, 1);

    var ssd_b: named.Builder = .{ .gpa = a, .io = io, .pack = &pack, .skip_routed_trellis = true };
    defer ssd_b.deinit();
    try ssd_b.layer(&pl.layers[0], 1, 0, 1);

    for ([_][]const u8{ "w1", "w2", "w3" }) |w| {
        var nb1: [64]u8 = undefined;
        var nb2: [64]u8 = undefined;
        var nb: [64]u8 = undefined;
        // Full builder emits .data (ragged) or .trellis (uniform); SSD builder emits neither.
        const data_nm = try std.fmt.bufPrint(&nb1, "L0.moe.{s}.data", .{w});
        const tr_nm = try std.fmt.bufPrint(&nb2, "L0.moe.{s}.trellis", .{w});
        try t.expect(full_b.find(data_nm) != null or full_b.find(tr_nm) != null);
        try t.expect(ssd_b.find(data_nm) == null);
        try t.expect(ssd_b.find(tr_nm) == null);

        // Scales (.suh and .svh) remain 100% byte-identical.
        for ([_][]const u8{ "suh", "svh" }) |kind| {
            const sc_nm = try std.fmt.bufPrint(&nb, "L0.moe.{s}.{s}", .{ w, kind });
            const ref = full_b.find(sc_nm).?;
            const got = ssd_b.find(sc_nm).?;
            try t.expectEqual(ref.kind, got.kind);
            try t.expectEqualSlices(u8, ref.bytes, got.bytes);
        }
    }
}

test "dsv41 ssd runtime: open refuses budgets below experts_per_layer active slots" {
    const a = t.allocator;
    const io = t.io;
    var tmp_ckpt = t.tmpDir(.{ .iterate = true });
    defer tmp_ckpt.cleanup();
    var tmp_ssd = t.tmpDir(.{ .iterate = true });
    defer tmp_ssd.cleanup();

    const words = [_][3]u32{
        .{ 32, 32, 32 },
        .{ 48, 32, 48 },
        .{ 32, 48, 32 },
        .{ 48, 48, 32 },
        .{ 32, 32, 48 },
        .{ 48, 32, 32 },
    };
    try writeSyntheticExl3Checkpoint(a, io, tmp_ckpt.dir, &words);
    const ckpt_dir = try tmp_ckpt.dir.realPathFileAlloc(io, ".", a);
    defer a.free(ckpt_dir);

    var pack = try pk.Pack.open(a, io, ckpt_dir);
    defer pack.deinit();
    var pl = try buildExl3Plan(a, 0, 2, &words);
    defer pl.deinit();
    const res = try ssd_pack.packFromPlan(a, io, &pack, &pl, tmp_ssd.dir);

    const epl: u32 = @intCast(words.len);
    const min_bytes = ssd_rt.minBudgetBytes(epl, res.stride_bytes);
    try t.expectError(
        error.InsufficientTierCapacity,
        ssd_rt.Runtime.open(a, io, tmp_ssd.dir, 0, 2, min_bytes - 1, epl, .{}),
    );
    try t.expectError(
        error.InsufficientTierCapacity,
        ssd_rt.Runtime.open(a, io, tmp_ssd.dir, 0, 2, res.stride_bytes * 2, epl, .{}),
    );

    var rt = try ssd_rt.Runtime.open(a, io, tmp_ssd.dir, 0, 2, min_bytes, epl, .{});
    defer rt.deinit();
    try t.expectEqual(epl, rt.slotCount());
    try rt.validateAgainstPlan(&pl);
    try rt.verifyCheckpointAnchors(io, &pack, &pl);
}

test "dsv41 ssd runtime: verifyCheckpointAnchors rejects modified checkpoint bytes of identical geometry" {
    const a = t.allocator;
    const io = t.io;
    var tmp_ckpt = t.tmpDir(.{ .iterate = true });
    defer tmp_ckpt.cleanup();
    var tmp_ssd = t.tmpDir(.{ .iterate = true });
    defer tmp_ssd.cleanup();

    const words = [_][3]u32{
        .{ 32, 32, 32 },
        .{ 48, 32, 48 },
    };
    try writeSyntheticExl3Checkpoint(a, io, tmp_ckpt.dir, &words);
    const ckpt_dir = try tmp_ckpt.dir.realPathFileAlloc(io, ".", a);
    defer a.free(ckpt_dir);

    var pl = try buildExl3Plan(a, 0, 1, &words);
    defer pl.deinit();
    const stride = blk: {
        var pack = try pk.Pack.open(a, io, ckpt_dir);
        defer pack.deinit();
        const res = try ssd_pack.packFromPlan(a, io, &pack, &pl, tmp_ssd.dir);
        break :blk res.stride_bytes;
    };

    var rt = try ssd_rt.Runtime.open(a, io, tmp_ssd.dir, 0, 1, stride * 2, 2, .{});
    defer rt.deinit();
    try rt.validateAgainstPlan(&pl);

    // Flip one byte in the checkpoint safetensors payload without changing geometry or header metadata.
    const raw = try tmp_ckpt.dir.readFileAlloc(io, "model.safetensors", a, .limited(64 * 1024 * 1024));
    defer a.free(raw);
    const hdr_len: usize = @intCast(std.mem.readInt(u64, raw[0..8], .little));
    raw[8 + hdr_len] ^= 0x5A;
    try tmp_ckpt.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = raw });

    var mutated = try pk.Pack.open(a, io, ckpt_dir);
    defer mutated.deinit();
    try t.expectError(error.PackPlanMismatch, rt.verifyCheckpointAnchors(io, &mutated, &pl));
}

test {
    _ = @import("ssd_expert_mxfp4_test.zig");
}
