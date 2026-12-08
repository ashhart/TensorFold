const std = @import("std");
const mtl = @import("metal");
const fz = @import("src/families/flashnext/replay.zig");
const storage = @import("src/families/flashnext/fsr_storage.zig");
const Runtime = @import("src/families/flashnext/fsr_runtime.zig").Runtime;
const File = @import("src/core/fsr/file.zig").File;
const cat = @import("src/core/fsr/catalog.zig");

test "FSR native owner joins forecasts, loads actual multi-row demand and fails before publication on truncation" {
    if (@import("builtin").os.tag != .macos) return error.SkipZigTest;
    var mem: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer mem.deinit();
    const a = mem.allocator();
    mtl.allocator = a;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const io = std.testing.io;
    const stride = 4;
    const tensor_bytes = 512 * stride;
    const bytes = try a.alloc(u8, 49 * 9 * tensor_bytes);
    for (bytes, 0..) |*v, i| v.* = @intCast((i / stride + i % stride) % 251);
    try tmp.dir.writeFile(io, .{ .sub_path = "experts", .data = bytes });
    const path = try tmp.dir.realPathFileAlloc(io, "experts", a);
    const file = try File.open(try std.fmt.allocPrintSentinel(a, "{s}", .{path}, 0));
    defer file.close();
    var r: fz.Run = .{ .arena = a, .device = .{}, .queue = .{}, .xnew = true, .serial = true };
    var name: [256]u8 = undefined;
    for (0..49) |layer| for (cat.projections, 0..) |proj, pi| for (cat.suffixes, 0..) |suffix, ci| {
        const tensor = if (layer < 48)
            try std.fmt.bufPrint(&name, "language_model.model.layers.{d}.mlp.switch_mlp.{s}.{s}", .{ layer, proj, suffix })
        else
            try std.fmt.bufPrint(&name, "mtp.layers.0.mlp.switch_mlp.{s}.{s}", .{ proj, suffix });
        try r.index.put(a, try a.dupe(u8, tensor), .{ .fd = file.fd, .at = (layer * 9 + 3 * pi + ci) * tensor_bytes, .len = tensor_bytes });
    };
    r.window.ssd_experts = 512 * 9 * stride;
    r.fsr = try Runtime.init(&r, io, "mtp", null, 42);
    const s = r.fsr.?;
    defer r.deinit();
    r.route_pipe = .{ .name = "record-only-route" };
    r.router_pipe = .{ .name = "record-only-router" };
    r.ul = .{ .b = try r.buffer((1 + 2 * 320 + 320 * 32) * 4) };
    const pick: fz.Buf = .{ .b = try r.buffer(20 * 4) };
    const rows = try fz.i32Buf(&r, &.{2});
    const lg: fz.Buf = .{ .b = try r.buffer(2 * 513 * 4) };
    const wts: fz.Buf = .{ .b = try r.buffer(20 * 4) };
    for (pick.b.slice(u32, 20), 0..) |*id, i| id.* = @intCast(i);
    @memset(s.forecast_pick.b.slice(u32, 20), 42);
    const cb = r.queue.commandBuffer();
    r.begin(cb, .serial);
    try s.prepare(&r, 0, lg, rows, pick, wts, 2, lg, lg, false);
    for (0..20) |id| {
        const slot = (try s.pool.?.arena.clock.resident(id)).?;
        for (s.pool.?.buffers, 0..) |buffer, part| {
            const expected = bytes[part * tensor_bytes + id * stride ..][0..stride];
            try std.testing.expectEqualSlices(u8, expected, buffer.b.contents()[slot * stride ..][0..stride]);
        }
    }
    const signals_before = mtl.fsr_fence_updates;
    const waits_before = mtl.fsr_fence_waits;
    try s.after(&r);
    try std.testing.expectEqual(signals_before + 1, mtl.fsr_fence_updates);
    try std.testing.expectEqual(waits_before + 1, mtl.fsr_fence_waits);
    try std.testing.expect(s.commands.pending != null);
    @memset(pick.b.slice(u32, 20), 7);
    try s.prepare(&r, 1, lg, rows, pick, wts, 2, lg, null, false);
    try std.testing.expect(s.commands.pending == null);
    try s.pool.?.arena.join(); // demand didn't need 42: its read may have run on beside demand's own
    try std.testing.expect(s.pool.?.arena.clock.pending(512 + 42) == null);
    if (try s.pool.?.arena.clock.peek(512 + 42)) |forecast_slot| {
        for (s.pool.?.buffers, 0..) |buffer, part|
            try std.testing.expectEqualSlices(u8, bytes[(9 + part) * tensor_bytes + 42 * stride ..][0..stride], buffer.b.contents()[forecast_slot * stride ..][0..stride]);
    }
    try std.testing.expect(try s.pool.?.arena.clock.resident(512 + 7) != null);
    const actual = (try s.pool.?.arena.clock.resident(512 + 7)).?;
    try std.testing.expectEqualSlices(u8, bytes[9 * tensor_bytes + 7 * stride ..][0..stride], s.pool.?.buffers[0].b.contents()[actual * stride ..][0..stride]);
    s.predicted[0] = 512 + 7;
    s.predicted_count = 1;
    const warm_signals = mtl.fsr_fence_updates;
    try s.after(&r);
    try std.testing.expectEqual(warm_signals, mtl.fsr_fence_updates);
    try std.testing.expect(s.commands.pending == null);
    s.forecast_enabled = false;
    @memset(s.forecast_pick.b.slice(u32, 20), 512);
    try s.prepare(&r, 3, lg, rows, pick, wts, 2, lg, lg, false);
    try s.after(&r);
    try std.testing.expectEqual(warm_signals, mtl.fsr_fence_updates);
    try std.testing.expect(try s.pool.?.arena.clock.peek(3 * 512 + 7) != null);
    // Unguarded six-bit rows still read their encoded upper bound when a verdict ignores their results.
    rows.b.slice(u32, 1)[0] = 0;
    try s.prepare(&r, 48, lg, rows, pick, wts, 1, lg, null, true);
    try std.testing.expectEqual(@as(?usize, null), try s.pool.?.arena.clock.resident(48 * 512 + 7));
    try s.prepare(&r, 48, lg, rows, pick, wts, 1, lg, null, false);
    try std.testing.expect(try s.pool.?.arena.clock.resident(48 * 512 + 7) != null);
    rows.b.slice(u32, 1)[0] = 2;
    var m: fz.Model = undefined;
    m.r = &r;
    m.t.mixed, m.t.lg, m.t.pick, m.t.wts, m.t.act, m.t.ydown = .{ lg, lg, pick, wts, lg, lg };
    m.mtp.router, m.mtp.ex, m.mtp.xw = .{ lg, @splat(lg), null };
    // Router output is recorded; selected IDs are owned fixture bytes, not GPU arithmetic results.
    r.skip = 1 << 2;
    for ([_]mtl.DispatchType{ .serial, .concurrent }, 0..) |mode, pass| {
        r.abort();
        r.serial = mode == .serial;
        r.begin(r.queue.commandBuffer(), mode);
        r.rows = 2;
        for (pick.b.slice(u32, 20), 0..) |*id, i| id.* = @intCast(100 + pass * 20 + i);
        try @import("src/families/flashnext/batch_draft.zig").experts(&m, rows, 2);
        try std.testing.expectEqual(mode, s.commands.mode);
        for (pick.b.slice(u32, 20)) |id| {
            const slot = (try s.pool.?.arena.clock.resident(48 * 512 + id)) orelse return error.PackedDraftExpertMissing;
            for (s.pool.?.buffers, 0..) |buffer, part| {
                const expected = bytes[(48 * 9 + part) * tensor_bytes + id * stride ..][0..stride];
                try std.testing.expectEqualSlices(u8, expected, buffer.b.contents()[slot * stride ..][0..stride]);
            }
        }
    }
    @memset(pick.b.slice(u32, 20), 7);
    r.skip = 0;
    try tmp.dir.writeFile(io, .{ .sub_path = "experts", .data = "truncated" });
    try std.testing.expectError(error.CheckpointChanged, s.prepare(&r, 2, lg, rows, pick, wts, 2, lg, null, false));
    try std.testing.expectEqual(@as(?usize, null), try s.pool.?.arena.clock.resident(2 * 512 + 7));
    r.abort();
    try std.testing.expect(s.commands.active == null and s.commands.pending == null);
    r.deinit();
    try std.testing.expect(r.fsr == null and r.held.items.len == 0 and r.closed);
    try std.testing.expect(s.pool.?.arena.worker == null);
}

test "FSR native admission replaces only installed cold loaders and charges all pool metadata" {
    const layout = @import("src/families/flashnext/fsr_layout.zig");
    const weights = @import("flashnext_memory").weights_plan;
    const inv: weights.Inventory = .{ .raw = 1024 * 1024 * 1024, .routed = 800 * 1024 * 1024, .ple = 128 * 1024 * 1024, .expert_parts = @splat(4) };
    const plain = try layout.of(inv, fz.WindowSettings{});
    try std.testing.expectEqual(inv.raw, plain.raw);
    try std.testing.expectEqual(@as(u64, 0), plain.extra);
    const pool = try layout.of(inv, fz.WindowSettings{ .ssd_experts = 512 * 36 });
    try std.testing.expectEqual(inv.raw - inv.routed + try pool.pool.?.charged(), pool.raw);
    try std.testing.expect(pool.extra >= 1024 * 1024);
    try std.testing.expect(pool.pool.?.metadata >= 49 * 512 * @sizeOf(@import("src/core/fsr/arena.zig").Expert));
    const ple = try layout.of(inv, fz.WindowSettings{ .ple_on_ssd = true });
    try std.testing.expectEqual(inv.raw - inv.ple + ple.ple.?, ple.raw);
    try std.testing.expect(ple.pool == null and ple.extra > 0);
    try std.testing.expectError(error.ExpertPoolTooSmall, layout.of(inv, fz.WindowSettings{ .ssd_experts = 511 * 36 }));
    try std.testing.expectError(error.FsrNeedsSingleMetalDevice, (fz.WindowSettings{ .ssd_experts = 512 * 36 }).validate(true));
}

test "FSR native PLE stages duplicate and shard-edge rows without changing logical IDs" {
    if (@import("builtin").os.tag != .macos) return error.SkipZigTest;
    var mem: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer mem.deinit();
    const a = mem.allocator();
    mtl.allocator = a;
    const widths = [3]usize{ 120, 10, 10 };
    const data = try a.alloc(u8, 128 * 4 * 140);
    for (data, 0..) |*v, i| v.* = @intCast(i % 251);
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "ple", .data = data });
    const path = try tmp.dir.realPathFileAlloc(std.testing.io, "ple", a);
    const file = try File.open(try std.fmt.allocPrintSentinel(a, "{s}", .{path}, 0));
    defer file.close();
    var r: fz.Run = .{ .arena = a, .device = .{}, .queue = .{}, .serial = true };
    var name: [256]u8 = undefined;
    var offset: usize = 0;
    for (0..128) |shard| for (cat.suffixes, widths) |suffix, width| {
        const tensor = try std.fmt.bufPrint(&name, "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shard_{d}.{s}", .{ shard, suffix });
        try r.index.put(a, try a.dupe(u8, tensor), .{ .fd = file.fd, .at = offset, .len = 4 * width });
        offset += 4 * width;
    };
    r.window.ple_on_ssd = true;
    r.fsr = try Runtime.init(&r, std.testing.io, "unused", null, 42);
    const s = r.fsr.?;
    defer s.deinit();
    const ids: fz.Buf = .{ .b = try r.buffer(32 * 4) };
    const pattern = [_]u32{ 0, 3, 4, 128, 511, 128, 3, 4 };
    const logical = pattern ++ pattern ++ pattern ++ pattern;
    @memcpy(ids.b.slice(u32, 32), &logical);
    r.begin(r.queue.commandBuffer(), .serial);
    const tables = (try s.tables(&r, ids, 2)).?;
    try std.testing.expectEqualSlices(u32, &logical, ids.b.slice(u32, 32));
    for (tables[1].b.slice(u32, 8)) |start| try std.testing.expectEqual(@as(u32, 0), start);
    const gathered = tables[0].b.slice(u32, 32);
    for (logical, gathered) |global, local| {
        var part_at: usize = (global / 4) * 4 * 140;
        for (widths, 0..) |width, part| {
            const got = tables[2 + 7 * 3 + part];
            const expected = data[part_at + (global % 4) * width ..][0..width];
            try std.testing.expectEqualSlices(u8, expected, got.b.contents()[local * width ..][0..width]);
            part_at += 4 * width;
        }
    }
    try std.testing.expectEqual(@as(usize, 5), s.ple.?.table.used);
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "ple", .data = "short" });
    try std.testing.expectError(error.CheckpointChanged, s.tables(&r, ids, 2));
    try std.testing.expectEqual(@as(usize, 0), s.ple.?.table.used);
    r.abort();
}

test "FSR native corrupt checkpoint headers refuse before device allocation" {
    if (@import("builtin").os.tag != .macos) return error.SkipZigTest;
    var mem: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer mem.deinit();
    const a = mem.allocator();
    mtl.allocator = a;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const malformed: [8]u8 = @splat(0xff);
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "bad.safetensors", .data = &malformed });
    const path = try tmp.dir.realPathFileAlloc(std.testing.io, "bad.safetensors", a);
    var r: fz.Run = .{ .arena = a, .device = .{}, .queue = .{} };
    defer for (r.files.items) |fd| {
        _ = @import("sys").c.close(fd);
    };
    try std.testing.expectError(error.BadSafetensors, r.indexFile(try std.fmt.allocPrintSentinel(a, "{s}", .{path}, 0)));
    try std.testing.expectEqual(@as(usize, 0), r.held.items.len);
}

test "FSR native prompt emits every actual stored width on both fragment paths" {
    const ks = @import("kernel_sources");
    const Spec = @import("src/families/flashnext/spec.zig").Spec;
    const prompt = @import("src/families/flashnext/prompt_w.zig");
    const frags = @import("src/core/frags.zig");
    const source = @import("src/families/flashnext/fsr_prompt_source.zig");
    var memory: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer memory.deinit();
    const a = memory.allocator();
    mtl.allocator = a;
    for ([_]bool{ false, true }) |tensor_units| {
        var r: fz.Run = .{ .arena = a, .device = .{ .tensor_units = tensor_units }, .queue = .{} };
        const six = try source.patch(a, ks.flashnext_qmm6, false);
        const assembled = try frags.source(r.device, a, six);
        try std.testing.expect(std.mem.endsWith(u8, assembled, @embedFile("kernels/metal/prefill/qmm6_nax_b.metal")));
        try std.testing.expectEqual(!tensor_units, std.mem.startsWith(u8, assembled, "#define TF_SIMD_FRAGS 1\n"));
        for ([_]usize{ 2, 3, 4, 5, 6, 8 }) |bits| for ([_]usize{ 32, 64, 128 }) |group| {
            const recipe = try Spec.init(bits, group);
            // Both routed gate/up K2560 and down K640 are served with every admitted recipe.
            _ = try recipe.words(fz.D);
            _ = try recipe.words(640);
            r.window.ssd_experts = null;
            const resident = try prompt.compile(&r, @intCast(bits), @intCast(group));
            r.window.ssd_experts = 1;
            const slotted = try prompt.compile(&r, @intCast(bits), @intCast(group));
            const plain = resident.qmm.text;
            const patched = slotted.qmm.text;
            const head = try std.fmt.allocPrint(a, "#define WB {d}\n#define WG {d}\n", .{ bits, group });
            try std.testing.expect(std.mem.indexOf(u8, patched, head) != null);
            try std.testing.expect(std.mem.indexOf(u8, patched, "#include \"../nax.h\"") == null);
            try std.testing.expectEqual(!tensor_units, std.mem.startsWith(u8, patched, "#define TF_SIMD_FRAGS 1\n"));
            const marker = "// y[r] = x[r] W_e^T for rows sorted";
            const before = std.mem.indexOf(u8, plain, marker).?;
            const after = std.mem.indexOf(u8, patched, marker).?;
            try std.testing.expectEqualStrings(plain[0..before], patched[0..after]);
            try std.testing.expectEqual(@as(usize, 2), std.mem.count(u8, patched, "FSR_MAP [[buffer(27)]]"));
            for ([_][]const u8{ "k_loop", "fma(", "store_act<", "frag<float>", "expert_tile<BM>", "row + tm + SM <= M" }) |expr|
                try std.testing.expectEqual(std.mem.count(u8, plain, expr), std.mem.count(u8, patched, expr));
            for (resident.gather, slotted.gather) |old, new| try std.testing.expectEqualStrings(old.name, new.name);
            for (resident.gu, slotted.gu) |old, new| try std.testing.expectEqualStrings(old.name, new.name);
        };
    }
}

fn writePleShards(a: std.mem.Allocator, tmp: std.testing.TmpDir, file_name: []const u8, text_root: []const u8, layer: usize, spelling: []const u8, start: usize, counts: []const usize, width: usize, bits: usize, group: usize) ![]u8 {
    const rb = [3]usize{ width * bits / 8, width / group * 2, width / group * 2 };
    const cols = [3]usize{ width * bits / 32, width / group, width / group };
    const dtypes = [3][]const u8{ "U32", "BF16", "BF16" };
    var total: usize = 0;
    for (counts) |rows| for (rb) |b| {
        total += rows * b;
    };
    const payload = try a.alloc(u8, total);
    for (payload, 0..) |*v, i| v.* = @truncate((i *% 37 +% start *% 13 +% 5) % 251);
    var hdr: std.ArrayList(u8) = .empty;
    try hdr.append(a, '{');
    var pos: usize = 0;
    var first = true;
    for (counts, 0..) |rows, si| for (cat.suffixes, rb, cols, dtypes) |suffix, b, c, dt| {
        const len = rows * b;
        if (!first) try hdr.append(a, ',');
        first = false;
        const entry = try std.fmt.allocPrint(a, "\"{s}model.layers.{d}.ple.ple_embedding.ngram_embedding.{s}{d}.{s}\":{{\"dtype\":\"{s}\",\"shape\":[{d},{d}],\"data_offsets\":[{d},{d}]}}", .{ text_root, layer, spelling, start + si, suffix, dt, rows, c, pos, pos + len });
        try hdr.appendSlice(a, entry);
        pos += len;
    };
    try hdr.append(a, '}');
    const out = try a.alloc(u8, 8 + hdr.items.len + payload.len);
    std.mem.writeInt(u64, out[0..8], hdr.items.len, .little);
    @memcpy(out[8..][0..hdr.items.len], hdr.items);
    @memcpy(out[8 + hdr.items.len ..], payload);
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = file_name, .data = out });
    return payload;
}

fn plePartSlice(payloads: []const []const u8, split: usize, counts: []const usize, rb: [3]usize, global: u32, part: usize) []const u8 {
    var rem: usize = global;
    var shard: usize = 0;
    while (rem >= counts[shard]) : (shard += 1) rem -= counts[shard];
    const fi: usize = if (shard < split) 0 else 1;
    const base_shard: usize = if (fi == 0) 0 else split;
    var off: usize = 0;
    for (counts[base_shard..shard]) |rows| for (rb) |b| {
        off += rows * b;
    };
    for (0..part) |p| off += counts[shard] * rb[p];
    return payloads[fi][off + rem * rb[part] ..][0..rb[part]];
}

test "FSR native 35B bare-text 16-table Ple.init and Ple.gather round-trip" {
    if (@import("builtin").os.tag != .macos) return error.SkipZigTest;
    var mem: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer mem.deinit();
    const a = mem.allocator();
    mtl.allocator = a;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const counts = [16]usize{ 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67 };
    const p0 = try writePleShards(a, tmp, "ple-0.safetensors", "", 1, "", 0, counts[0..8], 128, 4, 64);
    const p1 = try writePleShards(a, tmp, "ple-1.safetensors", "", 1, "", 8, counts[8..16], 128, 4, 64);
    const payloads = [_][]const u8{ p0, p1 };
    var r: fz.Run = .{ .arena = a, .device = .{}, .queue = .{}, .serial = true, .shape = @import("flashnext_memory").shape.qwen4_35b, .has_mtp = false, .text_root = "", .ngram = "", .ngram_layout = .per_head };
    defer r.deinit();
    for ([_][]const u8{ "ple-0.safetensors", "ple-1.safetensors" }) |f| {
        const path = try tmp.dir.realPathFileAlloc(io, f, a);
        try r.indexFile(try std.fmt.allocPrintSentinel(a, "{s}", .{path}, 0));
    }
    var b: storage.Builder = .{ .r = &r };
    var ple = try storage.Ple.init(&r, io, &b, .{ 4, 64 });
    defer ple.deinit();
    try std.testing.expectEqual(@as(usize, 16), ple.heads);
    try std.testing.expectEqual(@as(usize, 16), ple.table.shards.len);
    const rb = [3]usize{ 64, 4, 4 };
    try std.testing.expectEqualSlices(usize, &rb, &ple.table.row_bytes);
    for (ple.table.shards, counts) |shard, c| try std.testing.expectEqual(c, shard.rows);
    const ids: fz.Buf = .{ .b = try r.buffer((fz.PMAX + 1) * 16 * 4) };
    const logical = [_]u32{ 0, 6, 7, 8, 9, 17, 18, 31, 50, 99, 150, 220, 300, 410, 471, 537, 0, 7, 8, 9, 17, 50, 150, 537, 6, 18, 31, 99, 220, 300, 410, 536 };
    @memcpy(ids.b.slice(u32, 32), &logical);
    const src: storage.Source = .{ .files = b.files.items };
    const tabs = try ple.gather(src, ids, 2);
    try std.testing.expectEqual(@as(usize, 17), ple.table.used);
    try std.testing.expect(ple.table.reads < 3 * ple.table.used);
    for (tabs[1].b.slice(u32, 8)) |start| try std.testing.expectEqual(@as(u32, 0), start);
    for (logical, tabs[0].b.slice(u32, 32)) |global, local| {
        for (0..3) |part| {
            const want = plePartSlice(&payloads, 8, &counts, rb, global, part);
            try std.testing.expectEqualSlices(u8, want, tabs[2 + 7 * 3 + part].b.contents()[local * rb[part] ..][0..rb[part]]);
        }
    }
    try std.testing.expectError(error.InvalidRowCount, ple.gather(src, ids, 0));
    try std.testing.expectError(error.InvalidRowCount, ple.gather(src, ids, fz.PMAX + 1));
}

test "FSR native 35B prefixed 128-shard Ple.init and Ple.gather round-trip" {
    if (@import("builtin").os.tag != .macos) return error.SkipZigTest;
    var mem: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer mem.deinit();
    const a = mem.allocator();
    mtl.allocator = a;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const counts: [128]usize = @splat(4);
    const p0 = try writePleShards(a, tmp, "ple-prefixed.safetensors", "language_model.", 1, "shards.", 0, &counts, 128, 8, 64);
    const payloads = [_][]const u8{p0};
    var r: fz.Run = .{ .arena = a, .device = .{}, .queue = .{}, .serial = true, .shape = @import("flashnext_memory").shape.qwen4_35b, .has_mtp = false, .text_root = "language_model.", .ngram = "shards.", .ngram_layout = .sharded };
    defer r.deinit();
    const path = try tmp.dir.realPathFileAlloc(io, "ple-prefixed.safetensors", a);
    try r.indexFile(try std.fmt.allocPrintSentinel(a, "{s}", .{path}, 0));
    var b: storage.Builder = .{ .r = &r };
    var ple = try storage.Ple.init(&r, io, &b, .{ 8, 64 });
    defer ple.deinit();
    try std.testing.expectEqual(@as(usize, 16), ple.heads);
    try std.testing.expectEqual(@as(usize, 128), ple.table.shards.len);
    const rb = [3]usize{ 128, 4, 4 };
    try std.testing.expectEqualSlices(usize, &rb, &ple.table.row_bytes);
    const ids: fz.Buf = .{ .b = try r.buffer(32 * 4) };
    const logical = [_]u32{ 0, 1, 3, 4, 5, 127, 128, 129, 255, 256, 383, 384, 508, 509, 510, 511, 0, 1, 3, 4, 128, 129, 256, 511, 5, 127, 255, 383, 384, 508, 509, 510 };
    @memcpy(ids.b.slice(u32, 32), &logical);
    const tabs = try ple.gather(.{ .files = b.files.items }, ids, 2);
    try std.testing.expectEqual(@as(usize, 16), ple.table.used);
    try std.testing.expect(ple.table.reads < 3 * ple.table.used);
    for (tabs[1].b.slice(u32, 8)) |start| try std.testing.expectEqual(@as(u32, 0), start);
    for (logical, tabs[0].b.slice(u32, 32)) |global, local| {
        for (0..3) |part| {
            const want = plePartSlice(&payloads, 128, &counts, rb, global, part);
            try std.testing.expectEqualSlices(u8, want, tabs[2 + 7 * 3 + part].b.contents()[local * rb[part] ..][0..rb[part]]);
        }
    }
}

test "FSR native 35B shard_ ple_layer 0 handles rows=1 and rows=PMAX multi-batch drain" {
    if (@import("builtin").os.tag != .macos) return error.SkipZigTest;
    var mem: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer mem.deinit();
    const a = mem.allocator();
    mtl.allocator = a;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const counts: [128]usize = @splat(12);
    const p0 = try writePleShards(a, tmp, "ple-shard0.safetensors", "language_model.", 0, "shard_", 0, &counts, 128, 4, 64);
    const payloads = [_][]const u8{p0};
    var shape0 = @import("flashnext_memory").shape.qwen4_35b;
    shape0.ple_layer = 0;
    var r: fz.Run = .{ .arena = a, .device = .{}, .queue = .{}, .serial = true, .shape = shape0, .has_mtp = false, .text_root = "language_model.", .ngram = "shard_", .ngram_layout = .sharded };
    defer r.deinit();
    const path = try tmp.dir.realPathFileAlloc(io, "ple-shard0.safetensors", a);
    try r.indexFile(try std.fmt.allocPrintSentinel(a, "{s}", .{path}, 0));
    var b: storage.Builder = .{ .r = &r };
    var ple = try storage.Ple.init(&r, io, &b, .{ 4, 64 });
    defer ple.deinit();
    const rb = [3]usize{ 64, 4, 4 };
    const src: storage.Source = .{ .files = b.files.items };
    const ids: fz.Buf = .{ .b = try r.buffer(fz.PMAX * 16 * 4) };
    const one_ids = [_]u32{ 0, 11, 12, 25, 100, 255, 400, 512, 700, 888, 1000, 1111, 1250, 1400, 1500, 1535 };
    @memcpy(ids.b.slice(u32, 16), &one_ids);
    const tabs1 = try ple.gather(src, ids, 1);
    try std.testing.expectEqual(@as(usize, 16), ple.table.used);
    for (one_ids, tabs1[0].b.slice(u32, 16)) |global, local| {
        for (0..3) |part| try std.testing.expectEqualSlices(u8, plePartSlice(&payloads, 128, &counts, rb, global, part), tabs1[2 + 7 * 3 + part].b.contents()[local * rb[part] ..][0..rb[part]]);
    }
    const all_ids = ids.b.slice(u32, fz.PMAX * 16);
    for (all_ids, 0..) |*id, k| id.* = @intCast((k * 2) % 1536);
    const tabs_max = try ple.gather(src, ids, fz.PMAX);
    try std.testing.expectEqual(@as(usize, 768), ple.table.used);
    try std.testing.expect(ple.table.reads > @import("src/core/fsr/rows.zig").Table.batch);
    for (tabs_max[1].b.slice(u32, 8)) |start| try std.testing.expectEqual(@as(u32, 0), start);
    const remapped = tabs_max[0].b.slice(u32, fz.PMAX * 16);
    for ([_]usize{ 0, 1, 15, 16, 767, 1234, 65535, 65536, 131070, 131071 }) |idx| {
        for (0..3) |part| try std.testing.expectEqualSlices(u8, plePartSlice(&payloads, 128, &counts, rb, all_ids[idx], part), tabs_max[2 + 7 * 3 + part].b.contents()[remapped[idx] * rb[part] ..][0..rb[part]]);
    }
}

test "FSR native catalog.pleFor supports bare-text, prefixed, layer parameter and negative controls" {
    const Span = @import("src/core/fsr/reader.zig").Span;
    const Mock = struct {
        prefix: []const u8,
        bad_weight_len: ?usize = null,
        bad_scale_len: ?usize = null,
        bad_bias_len: ?usize = null,
        missing_name: ?[]const u8 = null,
        pub fn span(m: @This(), name: []const u8) !Span {
            if (m.missing_name) |miss| if (std.mem.eql(u8, name, miss)) return error.MissingTensor;
            if (!std.mem.startsWith(u8, name, m.prefix)) return error.MissingTensor;
            if (std.mem.endsWith(u8, name, ".weight")) return .{ .file = 0, .offset = 0, .length = m.bad_weight_len orelse 7 * 64 };
            if (std.mem.endsWith(u8, name, ".scales")) return .{ .file = 0, .offset = 512, .length = m.bad_scale_len orelse 7 * 4 };
            if (std.mem.endsWith(u8, name, ".biases")) return .{ .file = 0, .offset = 1024, .length = m.bad_bias_len orelse 7 * 4 };
            return error.MissingTensor;
        }
    };
    const a = std.testing.allocator;
    const bare = try cat.pleFor(a, Mock{ .prefix = "model.layers.3.ple.ple_embedding.ngram_embedding." }, "", 3, "", 16, 128, 4, 64);
    defer a.free(bare);
    try std.testing.expectEqual(@as(usize, 16), bare.len);
    for (bare) |s| try std.testing.expectEqual(@as(usize, 7), s.rows);
    const pref = try cat.pleFor(a, Mock{ .prefix = "language_model.model.layers.2.ple.ple_embedding.ngram_embedding.shards." }, "language_model.", 2, "shards.", 4, 128, 4, 64);
    defer a.free(pref);
    try std.testing.expectEqual(@as(usize, 4), pref.len);
    const layer0 = try cat.pleFor(a, Mock{ .prefix = "language_model.model.layers.0.ple.ple_embedding.ngram_embedding.shard_" }, "language_model.", 0, "shard_", 4, 128, 4, 64);
    defer a.free(layer0);
    try std.testing.expectEqual(@as(usize, 4), layer0.len);
    try std.testing.expectError(error.InvalidRowTable, cat.pleFor(a, Mock{ .prefix = "model.layers.1.", .bad_weight_len = 0 }, "", 1, "", 2, 128, 4, 64));
    try std.testing.expectError(error.InvalidRowTable, cat.pleFor(a, Mock{ .prefix = "model.layers.1.", .bad_weight_len = 63 }, "", 1, "", 2, 128, 4, 64));
    try std.testing.expectError(error.InconsistentRowWidth, cat.pleFor(a, Mock{ .prefix = "model.layers.1.", .bad_scale_len = 6 * 4 }, "", 1, "", 2, 128, 4, 64));
    try std.testing.expectError(error.InconsistentRowWidth, cat.pleFor(a, Mock{ .prefix = "model.layers.1.", .bad_bias_len = 6 * 4 }, "", 1, "", 2, 128, 4, 64));
    try std.testing.expectError(error.MissingTensor, cat.pleFor(a, Mock{ .prefix = "model.layers.1.", .missing_name = "model.layers.1.ple.ple_embedding.ngram_embedding.1.weight" }, "", 1, "", 2, 128, 4, 64));
    try std.testing.expectError(error.InvalidPleRecipe, cat.pleFor(a, Mock{ .prefix = "" }, "", 1, "", 0, 128, 4, 64));
    try std.testing.expectError(error.InvalidPleRecipe, cat.pleFor(a, Mock{ .prefix = "" }, "", 1, "", 2, 128, 7, 64));
}

test {
    _ = @import("src/families/flashnext/engine_generate.zig");
}
