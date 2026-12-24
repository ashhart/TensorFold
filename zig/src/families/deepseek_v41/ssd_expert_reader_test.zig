//! Host and Linux io_uring / O_DIRECT tests for DeepSeek-V4.1 SSD expert reader and unified slot slab.
const std = @import("std");
const builtin = @import("builtin");
const t = std.testing;
const core = @import("core");
const espa = core.espa_expert_stream;
const exl3 = core.exl3_layout;
const pk = @import("pack.zig");
const plan = @import("plan.zig");
const names = @import("names.zig");
const partition = @import("partition.zig");
const ssd_pack = @import("ssd_expert_pack.zig");
const reader_mod = @import("ssd_expert_reader.zig");

const Reader = reader_mod.Reader;
const SlotSlab = reader_mod.SlotSlab;
const SlotRead = reader_mod.SlotRead;

fn fillPattern(buf: []u8, seed: usize) void {
    for (buf, 0..) |*b, i| b.* = @truncate(seed * 53 +% i * 19 +% (i / 23));
}

fn buildSyntheticMxfp4Pack(a: std.mem.Allocator, io: std.Io, out_dir: std.Io.Dir, experts: u32, rank: u32, world: u32) !void {
    var src = t.tmpDir(.{});
    defer src.cleanup();
    const dim: usize = 64;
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
        fillPattern(img[at .. at + sz], idx + 7);
        at += sz;
    }
    try src.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = img });
    const sdir = try src.dir.realPathFileAlloc(io, ".", a);
    defer a.free(sdir);
    var p = try pk.Pack.open(a, io, sdir);
    defer p.deinit();

    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const al = arena.allocator();
    const d32: u32 = @intCast(dim);
    const share: partition.Share = .{ .lo = rank * (d32 / world), .len = d32 / world };
    const whole: partition.Share = .{ .lo = 0, .len = d32 };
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
                    .n = d32,
                    .k = d32,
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
    const pl: plan.Plan = .{
        .arena = arena,
        .rank = rank,
        .world = world,
        .layers = layers,
        .top = &.{},
        .head = null,
        .dspark = null,
        .leftovers = &.{},
    };
    _ = try ssd_pack.packFromPlan(a, io, &p, &pl, out_dir);
}

fn buildSyntheticRaggedExl3Pack(a: std.mem.Allocator, io: std.Io, out_dir: std.Io.Dir) !void {
    var src = t.tmpDir(.{});
    defer src.cleanup();
    const words = [_][3]u32{ .{ 16, 24, 16 }, .{ 24, 16, 32 }, .{ 32, 32, 24 } };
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
        for (words, 0..) |w3, e| {
            for (proj_names, 0..) |pn, pi| {
                const nm = try std.fmt.allocPrint(a, "model.layers.{d}.ffn.experts.{d}.{s}.trellis", .{ layer, e, pn });
                errdefer a.free(nm);
                const sh = try a.dupe(usize, &.{ 16, 16, w3[pi] });
                try specs.append(a, .{ .name = nm, .dtype = "I16", .shape = sh });
                try sizes.append(a, 16 * 16 * w3[pi] * 2);
            }
        }
    }
    const img = try pk.image(a, specs.items);
    defer a.free(img);
    var total: usize = 0;
    for (sizes.items) |sz| total += sz;
    var at = img.len - total;
    for (sizes.items, 0..) |sz, idx| {
        fillPattern(img[at .. at + sz], idx + 29);
        at += sz;
    }
    try src.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = img });
    const sdir = try src.dir.realPathFileAlloc(io, ".", a);
    defer a.free(sdir);
    var p = try pk.Pack.open(a, io, sdir);
    defer p.deinit();

    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const al = arena.allocator();
    const projs = [_]names.ExpertProj{ .w1, .w2, .w3 };
    const layers = try al.alloc(plan.LayerPlan, 2);
    for ([_]u32{ 0, 1 }, layers) |layer_idx, *lp| {
        const block = try std.fmt.allocPrint(al, "model.layers.{d}", .{layer_idx});
        var ex_plans: [3]plan.ExpertsPlan = undefined;
        for (projs, 0..) |proj, pi| {
            const parts = try al.alloc(exl3.Part, words.len);
            const prefixes = try al.alloc([]const u8, words.len);
            for (words, 0..) |w3, e| {
                const g: exl3.Group = .{ .k_tiles = 16, .n_tiles = 16, .words = w3[pi] };
                parts[e] = try g.part(proj.split(), 0, 2);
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
    const pl: plan.Plan = .{
        .arena = arena,
        .rank = 0,
        .world = 2,
        .layers = layers,
        .top = &.{},
        .head = null,
        .dspark = null,
        .leftovers = &.{},
    };
    _ = try ssd_pack.packFromPlan(a, io, &p, &pl, out_dir);
}

test "dsv41 ssd reader: batched reads (>32 depth), owned and external slabs, EXL3 ragged and MXFP4" {
    const a = t.allocator;
    const io = t.io;
    var out = t.tmpDir(.{});
    defer out.cleanup();
    // 20 experts x 2 layers = 40 rows (> max_batch_depth = 32) to exercise multi-chunk ring batches.
    try buildSyntheticMxfp4Pack(a, io, out.dir, 20, 0, 1);
    try buildSyntheticRaggedExl3Pack(a, io, out.dir);

    for ([_]bool{ true, false }) |prefer_uring| {
        var r = try Reader.open(a, io, out.dir, 0, 1, .{
            .verify_rows = true,
            .prefer_direct = true,
            .prefer_uring = prefer_uring,
        });
        defer r.deinit();
        if (builtin.os.tag == .linux and !prefer_uring) {
            try t.expectEqual(reader_mod.ReadBackend.pread, r.backend);
        }

        var slab = try SlotSlab.initOwned(a, 40, r.layout().stride_bytes);
        defer slab.deinit();
        var items: [40]SlotRead = undefined;
        for (0..40) |i| {
            items[i] = .{
                .expert = .{ .layer = @intCast(i / 20), .expert = @intCast(i % 20) },
                .slot = @intCast(i),
            };
        }
        try r.readBatchIntoSlab(&slab, &items);
        try t.expectEqual(@as(u64, 40), r.stats.rows_read);
        try t.expectEqual(@as(u64, 40), r.stats.verifications);
        try t.expectEqual(@as(u64, 2), r.stats.batches);

        // External unified-style slab over ragged EXL3 pack (rank 0 of 2).
        var ex_r = try Reader.open(a, io, out.dir, 0, 2, .{
            .verify_rows = true,
            .prefer_direct = true,
            .prefer_uring = prefer_uring,
        });
        defer ex_r.deinit();
        const stride: usize = @intCast(ex_r.layout().stride_bytes);
        const ext_mem = try a.alignedAlloc(u8, .fromByteUnits(reader_mod.page_align), 6 * stride);
        defer a.free(ext_mem);
        var ext_slab = try SlotSlab.initExternal(ext_mem, 6, stride);
        defer ext_slab.deinit();
        for (0..6) |i| {
            const id: espa.ExpertId = .{ .layer = @intCast(i / 3), .expert = @intCast(i % 3) };
            try ex_r.readRowIntoSlab(&ext_slab, id, @intCast(i));
            const meta = (try ex_r.exl3Meta(id)).?;
            const row = try ext_slab.slotConstSlice(@intCast(i));
            for (0..3) |ti| {
                const slice = try ex_r.layout().tensorSliceLen(row, @intCast(ti), meta[ti].byte_len);
                try t.expectEqual(@as(usize, @intCast(meta[ti].byte_len)), slice.len);
            }
        }
    }
}

test "dsv41 ssd reader: refuses unaligned offsets, lengths, buffers, out-of-bounds, and bad slots" {
    const a = t.allocator;
    const io = t.io;
    var out = t.tmpDir(.{});
    defer out.cleanup();
    try buildSyntheticMxfp4Pack(a, io, out.dir, 2, 0, 1);

    var r = try Reader.open(a, io, out.dir, 0, 1, .{ .verify_rows = true });
    defer r.deinit();

    const raw = try a.alignedAlloc(u8, .fromByteUnits(reader_mod.page_align), 3 * reader_mod.page_align);
    defer a.free(raw);

    try t.expectError(error.UnalignedOffset, r.readRawSpan(reader_mod.page_align + 512, raw[0..reader_mod.page_align]));
    try t.expectError(error.UnalignedLength, r.readRawSpan(reader_mod.page_align, raw[0..0]));
    try t.expectError(error.UnalignedLength, r.readRawSpan(reader_mod.page_align, raw[0 .. reader_mod.page_align + 64]));
    try t.expectError(error.UnalignedBuffer, r.readRawSpan(reader_mod.page_align, raw[1 .. 1 + reader_mod.page_align]));
    try t.expectError(error.OutOfBounds, r.readRawSpan(r.file_size, raw[0..reader_mod.page_align]));
    try t.expectError(error.OutOfBounds, r.readRawSpan(std.math.maxInt(u64) - 4095, raw[0..reader_mod.page_align]));

    var slab = try SlotSlab.initOwned(a, 1, r.layout().stride_bytes);
    defer slab.deinit();
    try t.expectError(error.InvalidExpertId, r.readRowIntoSlab(&slab, .{ .layer = 9, .expert = 0 }, 0));
    try t.expectError(error.SlotOutOfRange, r.readRowIntoSlab(&slab, .{ .layer = 0, .expert = 0 }, 1));
    try t.expectError(error.InvalidSlotCount, SlotSlab.initOwned(a, 0, reader_mod.page_align));
    try t.expectError(error.SlabSizeMismatch, SlotSlab.initExternal(raw[0..reader_mod.page_align], 2, reader_mod.page_align));
}

test "dsv41 ssd reader: fail-closed on open truncation, post-open truncation short read, and corruption" {
    const a = t.allocator;
    const io = t.io;
    var out = t.tmpDir(.{});
    defer out.cleanup();
    try buildSyntheticMxfp4Pack(a, io, out.dir, 2, 0, 1);

    var name_buf: [64]u8 = undefined;
    const fname = try ssd_pack.packFileName(&name_buf, 0, 1);

    // 1. Corrupt byte caught when verify_rows = true.
    {
        var r = try Reader.open(a, io, out.dir, 0, 1, .{ .verify_rows = true });
        defer r.deinit();
        var slab = try SlotSlab.initOwned(a, 1, r.layout().stride_bytes);
        defer slab.deinit();

        var f = try out.dir.openFile(io, fname, .{ .mode = .read_write });
        defer f.close(io);
        var b: [1]u8 = undefined;
        _ = try f.readPositionalAll(io, &b, ssd_pack.header_bytes + 8);
        b[0] ^= 0x01;
        try f.writePositionalAll(io, &b, ssd_pack.header_bytes + 8);
        try t.expectError(error.RowDigestMismatch, r.readRowIntoSlab(&slab, .{ .layer = 0, .expert = 0 }, 0));
        b[0] ^= 0x01;
        try f.writePositionalAll(io, &b, ssd_pack.header_bytes + 8);
        try r.readRowIntoSlab(&slab, .{ .layer = 0, .expert = 0 }, 0);
    }

    // 2. Truncating the backing file after open triggers ShortRead on both io_uring and pread paths.
    for ([_]bool{ true, false }) |prefer_uring| {
        var r = try Reader.open(a, io, out.dir, 0, 1, .{ .verify_rows = false, .prefer_uring = prefer_uring });
        defer r.deinit();
        var slab = try SlotSlab.initOwned(a, 1, r.layout().stride_bytes);
        defer slab.deinit();

        const saved = try out.dir.readFileAlloc(io, fname, a, .limited(1 << 24));
        defer a.free(saved);
        {
            var f = try out.dir.openFile(io, fname, .{ .mode = .read_write });
            defer f.close(io);
            try f.setLength(io, ssd_pack.header_bytes);
        }
        try t.expectError(error.ShortRead, r.readRowIntoSlab(&slab, .{ .layer = 0, .expert = 0 }, 0));
        try out.dir.writeFile(io, .{ .sub_path = fname, .data = saved });
    }

    // 3. Truncated file at open time fails closed with PackSizeMismatch.
    {
        const saved = try out.dir.readFileAlloc(io, fname, a, .limited(1 << 24));
        defer a.free(saved);
        try out.dir.writeFile(io, .{ .sub_path = fname, .data = saved[0 .. saved.len - 64] });
        try t.expectError(error.PackSizeMismatch, Reader.open(a, io, out.dir, 0, 1, .{}));
    }
}

test "dsv41 ssd reader: Linux pread retries aligned short reads and refuses unaligned O_DIRECT short reads" {
    if (comptime builtin.os.tag != .linux) return error.SkipZigTest;
    const a = t.allocator;
    const io = t.io;
    var out = t.tmpDir(.{});
    defer out.cleanup();
    try buildSyntheticMxfp4Pack(a, io, out.dir, 2, 0, 1);

    var r = try Reader.open(a, io, out.dir, 0, 1, .{ .verify_rows = true, .prefer_uring = false });
    defer r.deinit();
    var slab = try SlotSlab.initOwned(a, 1, r.layout().stride_bytes);
    defer slab.deinit();

    const Hooks = struct {
        fn alignedSplit(fd: std.os.linux.fd_t, buf: [*]u8, len: usize, off: i64) usize {
            const cap = @min(len, reader_mod.page_align);
            return std.os.linux.pread(fd, buf, cap, off);
        }
        fn unalignedPartial(fd: std.os.linux.fd_t, buf: [*]u8, len: usize, off: i64) usize {
            if (len > reader_mod.page_align) return std.os.linux.pread(fd, buf, reader_mod.page_align + 512, off);
            return std.os.linux.pread(fd, buf, len, off);
        }
        fn eofZero(_: std.os.linux.fd_t, _: [*]u8, _: usize, _: i64) usize {
            return 0;
        }
    };

    defer reader_mod.test_linux_pread = null;
    if (r.layout().stride_bytes > reader_mod.page_align) {
        reader_mod.test_linux_pread = Hooks.alignedSplit;
        try r.readRowIntoSlab(&slab, .{ .layer = 0, .expert = 0 }, 0);
        try t.expect(r.stats.short_read_retries > 0);

        r.direct_io = true;
        reader_mod.test_linux_pread = Hooks.unalignedPartial;
        try t.expectError(error.ShortRead, r.readRowIntoSlab(&slab, .{ .layer = 0, .expert = 0 }, 0));
    }
    reader_mod.test_linux_pread = Hooks.eofZero;
    try t.expectError(error.ShortRead, r.readRowIntoSlab(&slab, .{ .layer = 0, .expert = 0 }, 0));
}

test "dsv41 ssd reader: unified InclusiveCache + SlotSlab + Reader end-to-end residency flow" {
    const a = t.allocator;
    const io = t.io;
    var out = t.tmpDir(.{});
    defer out.cleanup();
    try buildSyntheticMxfp4Pack(a, io, out.dir, 6, 0, 1);

    var r = try Reader.open(a, io, out.dir, 0, 1, .{ .verify_rows = true });
    defer r.deinit();
    const lay = r.layout();

    // Collapsed 2-tier unified cache (gpu_slots == host_slots == 4, smaller than 12 total experts -> forces evictions).
    const cfg: espa.CacheConfig = .{
        .num_layers = lay.num_layers,
        .experts_per_layer = lay.experts_per_layer,
        .row_stride_bytes = lay.stride_bytes,
        .gpu_slots = 4,
        .host_slots = 4,
        .unified_memory = true,
    };
    var cache = try espa.InclusiveCache.init(a, cfg);
    defer cache.deinit();
    var slab = try SlotSlab.initOwned(a, 4, lay.stride_bytes);
    defer slab.deinit();

    const picks = [_][2]u16{ .{ 0, 1 }, .{ 2, 3 }, .{ 4, 5 }, .{ 0, 5 } };
    for (0..2) |layer| {
        for (picks) |pair| {
            var tickets: [2]espa.TransferTicket = undefined;
            var batch: [2]SlotRead = undefined;
            var n_miss: usize = 0;
            for (pair) |e| {
                const id: espa.ExpertId = .{ .layer = @intCast(layer), .expert = e };
                if ((try cache.gpuSlotOf(id)) == null) {
                    const tk = try cache.beginSsdLoad(id);
                    try t.expectEqual(espa.TransferKind.ssd_to_unified, tk.kind);
                    tickets[n_miss] = tk;
                    batch[n_miss] = .{ .expert = id, .slot = tk.gpu_slot };
                    n_miss += 1;
                }
            }
            if (n_miss > 0) {
                try r.readBatchIntoSlab(&slab, batch[0..n_miss]);
                for (tickets[0..n_miss]) |tk| try cache.completeSsdLoad(tk);
            }
            for (pair) |e| {
                const id: espa.ExpertId = .{ .layer = @intCast(layer), .expert = e };
                const slot = try cache.pinGpu(id);
                const row = try slab.slotConstSlice(slot);
                try r.loaded.pack_manifest.verifyExpertRow(id, row);
            }
            for (pair) |e| try cache.unpinGpu(.{ .layer = @intCast(layer), .expert = e });
            try cache.verifyInvariants();
        }
    }
    try t.expect(r.stats.rows_read > 0);
}

test {
    _ = @import("ssd_expert_uring.zig");
}
