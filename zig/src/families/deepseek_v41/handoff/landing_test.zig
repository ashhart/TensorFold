//! Hand-off landing: exact bf16 CUDA landing in both layouts, legacy .fp4 refusal, carry check, split swa/ring.
const std = @import("std");
const g = @import("geometry.zig");
const c = @import("codec.zig");
const plan = @import("plan.zig");
const ex = @import("export.zig");
const metal = @import("metal.zig");
const im = @import("import.zig");
const blob = @import("blob.zig");
const landing = @import("landing.zig");
const s = @import("synth.zig");

const capacity: u32 = 1024;

fn target(arena: std.mem.Allocator, format: metal.Packed.Format) !metal.Packed {
    const probe: metal.Packed = .{ .live = &.{}, .storage = &.{}, .layers = 40, .capacity = capacity, .format = format };
    const pk: metal.Packed = .{
        .live = try arena.alloc(u8, probe.liveBytes()),
        .storage = try arena.alloc(u8, probe.storageBytesOf()),
        .layers = 40,
        .capacity = capacity,
        .format = format,
    };
    @memset(pk.storage, 0);
    return pk;
}

fn releaseTarget(arena: std.mem.Allocator, upto: u64, keys_stride: u32, with_drafter: bool) !metal.Release {
    const layers = try arena.alloc(metal.Release.Layer, g.release.layers);
    for (layers, 0..) |*l, i| {
        l.* = .{ .window = try arena.alloc(u8, 2 * 144 * 1024) };
        if (g.release.sourceIndex(@intCast(i))) |si| {
            const rows: usize = @intCast(g.release.rowsOf(si, upto) + 1);
            l.* = .{ .window = l.window, .pool = try arena.alloc(u8, rows * 1024), .keys = try arena.alloc(u8, rows * keys_stride), .carry = try arena.alloc(u8, 4 * 2048) };
        }
    }
    if (!with_drafter) return .{ .layers = layers, .keys_stride = keys_stride };
    const drafter = try arena.alloc([]u8, g.release.mtp_layers);
    for (drafter) |*d| d.* = try arena.alloc(u8, 128 * 1024);
    return .{ .layers = layers, .drafter = drafter, .keys_stride = keys_stride };
}

fn tokensOf(arena: std.mem.Allocator, n: usize) ![]u32 {
    const t = try arena.alloc(u32, n);
    for (t, 0..) |*v, i| v.* = @intCast(i * 5 + 3);
    return t;
}

fn storeBf16Rows(rows: []const u16, out: []u8) void {
    for (rows, 0..) |v, i| std.mem.writeInt(u16, out[2 * i ..][0..2], v, .little);
}

test "a hand-off file lands like a direct import, and its drafter rings are read and dropped" {
    for ([_]struct { upto: u64, ds_rows: u32 }{ .{ .upto = 300, .ds_rows = 128 }, .{ .upto = 131, .ds_rows = 0 }, .{ .upto = 512, .ds_rows = 40 } }) |cs| {
        var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
        defer arena_state.deinit();
        const arena = arena_state.allocator();
        const w = try s.make(arena, .{ .upto = cs.upto, .ds_rows = cs.ds_rows, .seed = cs.upto, .real_cuda = true });
        const shape: plan.Shape = .{ .upto = cs.upto, .ds_rows = cs.ds_rows };
        const parts = try ex.build(arena, shape, w.cuda);
        const tokens = try tokensOf(arena, @intCast(cs.upto));
        const file = try blob.write(arena, "dsv41-test", tokens, parts);

        const parsed = try blob.Blob.parse(arena, file);
        try std.testing.expectEqualSlices(u32, tokens, parsed.tokens);
        try std.testing.expectEqual(cs.upto, parsed.manifest.prompt_tokens);

        const via = try target(arena, .bf16);
        var l: landing.Landing = undefined;
        try l.init(arena, cs.upto, .{ .@"packed" = via });
        defer l.deinit();
        try parsed.feed(l.decoderSink());
        _ = try l.complete();
        try std.testing.expectEqual(@as(u32, if (cs.ds_rows > 0) 3 else 0), l.dropped);

        const direct = try target(arena, .bf16);
        var imp = try im.Import.init(arena, .{ .upto = cs.upto }, .{ .@"packed" = direct }, .{});
        var buf: [40]u8 = undefined;
        for (try ex.build(arena, .{ .upto = cs.upto }, w.cuda)) |p| try imp.put(0, p.spec.layer, p.spec.name(&buf), p.spec.dtype, p.spec.rows, p.spec.cols, p.bytes);
        _ = try imp.complete();
        try std.testing.expectEqualSlices(u8, direct.live, via.live);
        try std.testing.expectEqualSlices(u8, direct.storage, via.storage);
    }
}

test "a hand-off file refuses a corrupt header, a short body and tokens that do not hash to the manifest" {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const w = try s.make(arena, .{ .upto = 20, .real_cuda = true });
    const tokens = try tokensOf(arena, 20);
    const file = try blob.write(arena, "dsv41-test", tokens, try ex.build(arena, .{ .upto = 20 }, w.cuda));
    _ = try blob.Blob.parse(arena, file);
    try std.testing.expectError(error.BadBlob, blob.Blob.parse(arena, file[0 .. file.len - 1]));
    try std.testing.expectError(error.BadBlob, blob.Blob.parse(arena, file[0..10]));
    const bad = try arena.dupe(u8, file);
    bad[0] = 'X';
    try std.testing.expectError(error.BadBlob, blob.Blob.parse(arena, bad));
    const other = try arena.dupe(u8, file);
    other[20] ^= 1;
    try std.testing.expectError(error.BadBlob, blob.Blob.parse(arena, other));
}

test "real off-grid CUDA exports (including 1.25 blocks and E4M3 index keys) land bit-identically in both Release and Packed" {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const upto: u64 = 135;
    const ds_rows: u32 = 40;
    const shape: plan.Shape = .{ .upto = upto, .ds_rows = ds_rows };
    const w = try s.make(arena, .{ .upto = upto, .ds_rows = ds_rows, .seed = 19, .real_cuda = true });
    const parts = try ex.build(arena, shape, w.cuda);

    var want_comp0: [1024]u8 = undefined;
    var buf: [40]u8 = undefined;

    const rel = try releaseTarget(arena, upto, metal.Release.keys_bf16_stride, true);
    const pk = try target(arena, .bf16);
    var imp_rel = try im.Import.init(arena, shape, .{ .release = rel }, .{});
    defer imp_rel.deinit();
    var imp_pk = try im.Import.init(arena, shape, .{ .@"packed" = pk }, .{});
    defer imp_pk.deinit();
    for (parts) |p| {
        var bytes = p.bytes;
        if (p.spec.kind == .comp and p.spec.layer == g.release.sources[0].layer and p.spec.first_page == 0) {
            const mod = try arena.dupe(u8, p.bytes);
            for (0..16) |i| std.mem.writeInt(u16, mod[2 * i ..][0..2], c.f32ToBf16(1.25), .little);
            @memcpy(&want_comp0, mod[0..1024]);
            bytes = mod;
        }
        try imp_rel.put(0, p.spec.layer, p.spec.name(&buf), p.spec.dtype, p.spec.rows, p.spec.cols, bytes);
        try imp_pk.put(0, p.spec.layer, p.spec.name(&buf), p.spec.dtype, p.spec.rows, p.spec.cols, bytes);
    }
    _ = try imp_rel.complete();
    _ = try imp_pk.complete();

    try std.testing.expectEqualSlices(u8, &want_comp0, rel.layers[g.release.sources[0].layer].pool[0..1024]);
    try std.testing.expectEqualSlices(u8, &want_comp0, pk.storage[pk.mainOff(0)..][0..1024]);
    for (g.release.sources, 0..) |src, si| {
        const rows: usize = @intCast(g.release.rowsOf(@intCast(si), upto));
        const want_idx = try arena.alloc(u8, rows * 256);
        storeBf16Rows(w.truth.idx[si][0 .. rows * 128], want_idx);
        try std.testing.expectEqualSlices(u8, want_idx, rel.layers[src.layer].keys[0 .. rows * 256]);
        const ioff = pk.mainOff(si) + @as(usize, pk.capacity / src.ratio) * pk.mainStride();
        try std.testing.expectEqualSlices(u8, want_idx, pk.storage[ioff..][0 .. rows * 256]);
    }
    var want_win: [1024]u8 = undefined;
    const wrows = @min(upto, g.release.window);
    for (0..40) |li| for (0..wrows) |i| {
        const pos = upto - wrows + i;
        c.storeRow(512, w.truth.swa[li][i * 512 ..][0..512], &want_win);
        try std.testing.expectEqualSlices(u8, &want_win, pk.live[(li * 128 + pos % 128) * 1024 ..][0..1024]);
        try std.testing.expectEqualSlices(u8, &want_win, rel.layers[li].window[@intCast((pos % rel.window_slots) * 1024)..][0..1024]);
    };
}

test "legacy 68-byte Release and .fp4 Packed still refuse off-grid CUDA index and comp rows with NotExact" {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const upto: u64 = 20;
    const w = try s.make(arena, .{ .upto = upto, .seed = 5 });
    const parts = try ex.build(arena, .{ .upto = upto }, w.cuda);
    var rng = s.Rng.init(17);
    const layouts = [_]metal.Layout{
        .{ .release = try releaseTarget(arena, upto, metal.Release.keys_fp4_stride, false) },
        .{ .@"packed" = try target(arena, .fp4) },
    };
    for (layouts) |layout| {
        var imp = try im.Import.init(arena, .{ .upto = upto }, layout, .{});
        defer imp.deinit();
        var buf: [40]u8 = undefined;
        var refused: usize = 0;
        for (parts) |p| {
            if (p.spec.kind != .ixk) {
                try imp.put(0, p.spec.layer, p.spec.name(&buf), p.spec.dtype, p.spec.rows, p.spec.cols, p.bytes);
                continue;
            }
            const bytes = try arena.dupe(u8, p.bytes);
            var k: [128]u16 = undefined;
            s.genIndex(&rng, &k);
            c.storeRow(128, &k, bytes);
            try std.testing.expectError(error.NotExact, imp.put(0, p.spec.layer, p.spec.name(&buf), p.spec.dtype, p.spec.rows, p.spec.cols, bytes));
            refused += 1;
        }
        try std.testing.expect(refused > 0);
        try std.testing.expectError(error.Incomplete, imp.complete());
    }

    const pk_fp4 = try target(arena, .fp4);
    var imp_fp4 = try im.Import.init(arena, .{ .upto = upto }, .{ .@"packed" = pk_fp4 }, .{});
    defer imp_fp4.deinit();
    var buf: [40]u8 = undefined;
    var offered: usize = 0;
    for (parts) |p| if (p.spec.kind == .comp) {
        const bytes = try arena.dupe(u8, p.bytes);
        for (0..16) |i| std.mem.writeInt(u16, bytes[2 * i ..][0..2], c.f32ToBf16(1.25), .little);
        offered += 1;
        try std.testing.expectError(error.NotExact, imp_fp4.put(0, p.spec.layer, p.spec.name(&buf), p.spec.dtype, p.spec.rows, p.spec.cols, bytes));
    };
    try std.testing.expect(offered > 0);
    try std.testing.expectError(error.Incomplete, imp_fp4.complete());
}

test "poisoned carry containing NaN or +-Inf is refused NonFinite in both Release and Packed and blocks complete()" {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const upto: u64 = 20;
    const w = try s.make(arena, .{ .upto = upto, .seed = 23, .real_cuda = true });
    const parts = try ex.build(arena, .{ .upto = upto }, w.cuda);

    const bad_vals = [_]u32{ 0x7fc0_0000, 0x7f80_0000, 0xff80_0000 };
    const offsets = [_]usize{ 12, 2048 + 12 };
    for ([_]bool{ true, false }) |use_release| {
        for (bad_vals) |bits| for (offsets) |off| {
            const rel = try releaseTarget(arena, upto, metal.Release.keys_bf16_stride, false);
            const pk = try target(arena, .bf16);
            const layout: metal.Layout = if (use_release) .{ .release = rel } else .{ .@"packed" = pk };
            var imp = try im.Import.init(arena, .{ .upto = upto }, layout, .{});
            defer imp.deinit();
            var buf: [40]u8 = undefined;
            var poisoned = false;
            for (parts) |p| {
                if (!poisoned and p.spec.kind == .carry) {
                    const bad = try arena.dupe(u8, p.bytes);
                    std.mem.writeInt(u32, bad[off..][0..4], bits, .little);
                    try std.testing.expectError(error.NonFinite, imp.put(0, p.spec.layer, p.spec.name(&buf), p.spec.dtype, p.spec.rows, p.spec.cols, bad));
                    poisoned = true;
                    continue;
                }
                try imp.put(0, p.spec.layer, p.spec.name(&buf), p.spec.dtype, p.spec.rows, p.spec.cols, p.bytes);
            }
            try std.testing.expect(poisoned);
            try std.testing.expectError(error.Incomplete, imp.complete());
        };
    }
}

test "split swa and ring parts land bit-identically to unchunked parts in both Release and Packed" {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const upto: u64 = 135;
    const ds_rows: u32 = 40;
    const w = try s.make(arena, .{ .upto = upto, .ds_rows = ds_rows, .seed = 31, .real_cuda = true });
    const whole_shape: plan.Shape = .{ .upto = upto, .ds_rows = ds_rows, .chunk = plan.chunk_bytes };
    const split_shape: plan.Shape = .{ .upto = upto, .ds_rows = ds_rows, .chunk = 4 * 1024 };
    const whole_parts = try ex.build(arena, whole_shape, w.cuda);
    const split_parts = try ex.build(arena, split_shape, w.cuda);
    try std.testing.expect(split_parts.len > whole_parts.len);

    const pk_a = try target(arena, .bf16);
    const pk_b = try target(arena, .bf16);
    var imp_a = try im.Import.init(arena, whole_shape, .{ .@"packed" = pk_a }, .{});
    var imp_b = try im.Import.init(arena, split_shape, .{ .@"packed" = pk_b }, .{});
    var buf: [40]u8 = undefined;
    for (whole_parts) |p| try imp_a.put(0, p.spec.layer, p.spec.name(&buf), p.spec.dtype, p.spec.rows, p.spec.cols, p.bytes);
    for (split_parts) |p| try imp_b.put(0, p.spec.layer, p.spec.name(&buf), p.spec.dtype, p.spec.rows, p.spec.cols, p.bytes);
    _ = try imp_a.complete();
    _ = try imp_b.complete();
    try std.testing.expectEqualSlices(u8, pk_a.live, pk_b.live);
    try std.testing.expectEqualSlices(u8, pk_a.storage, pk_b.storage);

    const rel_a = try releaseTarget(arena, upto, metal.Release.keys_bf16_stride, true);
    const rel_b = try releaseTarget(arena, upto, metal.Release.keys_bf16_stride, true);
    var imp_ra = try im.Import.init(arena, whole_shape, .{ .release = rel_a }, .{});
    var imp_rb = try im.Import.init(arena, split_shape, .{ .release = rel_b }, .{});
    for (whole_parts) |p| try imp_ra.put(0, p.spec.layer, p.spec.name(&buf), p.spec.dtype, p.spec.rows, p.spec.cols, p.bytes);
    for (split_parts) |p| try imp_rb.put(0, p.spec.layer, p.spec.name(&buf), p.spec.dtype, p.spec.rows, p.spec.cols, p.bytes);
    _ = try imp_ra.complete();
    _ = try imp_rb.complete();
    for (rel_a.layers, rel_b.layers) |la, lb| {
        try std.testing.expectEqualSlices(u8, la.window, lb.window);
        try std.testing.expectEqualSlices(u8, la.pool, lb.pool);
        try std.testing.expectEqualSlices(u8, la.keys, lb.keys);
        try std.testing.expectEqualSlices(u8, la.carry, lb.carry);
    }
    for (rel_a.drafter, rel_b.drafter) |da, db| try std.testing.expectEqualSlices(u8, da, db);
}
