//! SSD cache unavailability, corrupt-restore miss attribution, confidential restore refusal, and shared-prefix safety.
const std = @import("std");
const platform = @import("sys");
const pc = @import("prompt_cache.zig");
const miss = @import("prompt_cache_miss.zig");
const rows = @import("rows_store.zig");
const RowsFake = @import("rows_fake.zig").Fake;
const rowsFresh = @import("rows_fake.zig").fresh;
const MemFake = @import("prompt_cache_fake.zig").Fake;
const memFresh = @import("prompt_cache_test.zig").fresh;
const t = std.testing;
const gpa = t.allocator;

const rules: pc.Rules = .{ .lookahead = 1, .min_prompt = 0, .min_gap = 1 };

fn options(dir: []const u8) rows.Options {
    return .{ .sync_writes = true, .root = dir, .identity = 91, .cap = 1 << 34, .floor = 0, .daily = 1 << 40, .lookahead = 1 };
}

fn makePrompt(comptime n: usize, seed: u32) [n]u32 {
    var p: [n]u32 = undefined;
    for (&p, 0..) |*tok, i| tok.* = seed + @as(u32, @intCast(i * 7 + 1));
    return p;
}

fn clearRam(s: *pc.Store) void {
    for (s.entries.items) |e| e.expired = true;
    s.collectExpired();
    s.gone = .{};
    s.ring = .{};
}

fn onlyBlock(r: *rows.Rows, idx: usize) !rows.chain.Name {
    var mine: std.ArrayList(rows.write.Want) = .empty;
    defer mine.deinit(gpa);
    var others: std.ArrayList(rows.write.Want) = .empty;
    defer others.deinit(gpa);
    for (r.states.items, 0..) |*s, j| try r.wantsOf(gpa, s, if (j == idx) &mine else &others);
    for (mine.items) |w| {
        for (others.items) |o| {
            if (std.mem.eql(u8, &o.name, &w.name)) break;
        } else return w.name;
    }
    return error.TestNoBlock;
}

fn flipBlockByte(r: *rows.Rows, name: rows.chain.Name) !void {
    var buf: [1200]u8 = undefined;
    const p = try rows.file.path(&buf, r.dir, &rows.chain.hex(name), ".blk", false);
    const fd = platform.c.open(p, .{ .ACCMODE = .RDWR }, @as(platform.c.mode_t, 0));
    try t.expect(fd >= 0);
    defer _ = platform.c.close(fd);
    var b: [1]u8 = undefined;
    try t.expectEqual(@as(isize, 1), platform.c.pread(fd, &b, 1, 100));
    b[0] ^= 0xff;
    try t.expectEqual(@as(isize, 1), platform.c.pwrite(fd, &b, 1, 100));
}

test "cache trust: unavailable or unmounted SSD directory fails fast without wiping intact catalog and recovers" {
    try t.expect(rows.file.isUnavailableErrno(.IO));
    try t.expect(rows.file.isUnavailableErrno(.NODEV));
    try t.expect(rows.file.isUnavailableErrno(.NXIO));
    try t.expect(rows.file.isUnavailableErrno(.ACCES));
    try t.expect(rows.file.isUnavailableErrno(.NOTDIR));
    try t.expect(!rows.file.isUnavailableErrno(.NOENT));

    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDir(t.io, "ssd_mount", .default_dir);
    const base = try tmp.dir.realPathFileAlloc(t.io, ".", gpa);
    defer gpa.free(base);
    const root = try std.fmt.allocPrintSentinel(gpa, "{s}/ssd_mount", .{base}, 0);
    defer gpa.free(root);

    var prompt = makePrompt(2200, 100);
    var f: RowsFake = .{ .gpa = gpa, .prompt = &prompt };
    const r = try rows.Rows.open(gpa, f.snapshots(), options(root));
    defer r.deinit();
    var s = pc.Store.init(gpa, f.snapshots(), rules, 1 << 30);
    defer s.deinit();
    s.disk = r;

    for ([_]u32{ 800, 2000 }) |at| {
        f.at = at;
        try t.expect(s.keep(&prompt, at, null, &.{}, &.{}));
        while (rows.write.step(r)) {}
    }
    try t.expectEqual(@as(usize, 2), r.states.items.len);
    const blocks_before = r.blocks.count();
    try t.expect(blocks_before > 0);
    clearRam(&s);

    // 1. Unmounted / vanished SSD root: rename cache mount root aside.
    const moved = try std.fmt.allocPrintSentinel(gpa, "{s}/ssd_mount.unmounted", .{base}, 0);
    defer gpa.free(moved);
    try t.expectEqual(@as(c_int, 0), platform.c.rename(root, moved));
    try t.expect(!rows.file.dirAvailable(r.root));

    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    {
        const plan = try s.begin(arena.allocator(), &prompt, 2100, &.{}, &.{}, null, &.{});
        try t.expectEqual(@as(u32, 0), plan.from);
        try t.expectEqual(rowsFresh(&prompt), f.pass(&s, plan));
        try t.expectEqual(pc.why.Reason.restore_failed, plan.why.reason);
        try t.expectEqual(@as(u32, 2000), plan.why.shared);
        try t.expectEqual(@as(u32, 0), plan.why.resumed);
        try t.expectEqual(@as(u32, 2000), plan.why.lost());
        try t.expectEqual(miss.Reason.restore_failed, plan.miss.?.reason);
        // Intact catalog preserved and failed fast on first attempt (no second retry).
        try t.expectEqual(@as(usize, 2), r.states.items.len);
        try t.expectEqual(blocks_before, r.blocks.count());
        try t.expectEqual(@as(u64, 1), r.counts.failed);
    }

    // 2. Replace SSD root with a regular file (ENOTDIR -> RowsUnavailable even as root).
    clearRam(&s);
    {
        const blocker = platform.c.open(root, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(platform.c.mode_t, 0o600));
        try t.expect(blocker >= 0);
        _ = platform.c.close(blocker);
        defer _ = platform.c.unlink(root);

        var pbuf: [1200]u8 = undefined;
        const probe = try rows.file.path(&pbuf, r.dir, &rows.chain.hex(r.states.items[1].name), ".st", false);
        try t.expectError(error.RowsUnavailable, rows.file.open(probe, .state, r.states.items[1].name));

        const plan = try s.begin(arena.allocator(), &prompt, 2100, &.{}, &.{}, null, &.{});
        try t.expectEqual(@as(u32, 0), plan.from);
        try t.expectEqual(rowsFresh(&prompt), f.pass(&s, plan));
        try t.expectEqual(pc.why.Reason.restore_failed, plan.why.reason);
        try t.expectEqual(@as(usize, 2), r.states.items.len);
        try t.expectEqual(blocks_before, r.blocks.count());
        try t.expectEqual(@as(u64, 2), r.counts.failed);
    }

    // 3. Mount restored: intact 2000-token SSD state restores bit-identically.
    clearRam(&s);
    try t.expectEqual(@as(c_int, 0), platform.c.rename(moved, root));
    try t.expect(rows.file.dirAvailable(r.root));
    {
        const plan = try s.begin(arena.allocator(), &prompt, 2100, &.{}, &.{}, null, &.{});
        try t.expectEqual(@as(u32, 2000), plan.from);
        try t.expectEqual(rowsFresh(&prompt), f.pass(&s, plan));
        try t.expectEqual(pc.why.Reason.none, plan.why.reason);
    }
}

test "cache trust: corrupt SSD block fails closed and attributes restore_failed instead of cold or none" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(t.io, ".", gpa);
    defer gpa.free(root);

    var prompt = makePrompt(2200, 300);
    var f: RowsFake = .{ .gpa = gpa, .prompt = &prompt };
    const r = try rows.Rows.open(gpa, f.snapshots(), options(root));
    defer r.deinit();
    var s = pc.Store.init(gpa, f.snapshots(), rules, 1 << 30);
    defer s.deinit();
    s.disk = r;

    for ([_]u32{ 800, 2000 }) |at| {
        f.at = at;
        try t.expect(s.keep(&prompt, at, null, &.{}, &.{}));
        while (rows.write.step(r)) {}
    }
    clearRam(&s);

    // Corrupt a block unique to the 2000-token state -> falls back to 800 and reports restore_failed (lost = 1200).
    const idx2000 = for (r.states.items, 0..) |st, i| {
        if (st.at == 2000) break i;
    } else unreachable;
    try flipBlockByte(r, try onlyBlock(r, idx2000));

    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    {
        const plan = try s.begin(arena.allocator(), &prompt, 2100, &.{}, &.{}, null, &.{});
        try t.expectEqual(@as(u32, 800), plan.from);
        try t.expectEqual(rowsFresh(&prompt), f.pass(&s, plan));
        try t.expectEqual(@as(usize, 1), r.states.items.len);
        try t.expectEqual(pc.why.Reason.restore_failed, plan.why.reason);
        try t.expectEqual(@as(u32, 2000), plan.why.shared);
        try t.expectEqual(@as(u32, 800), plan.why.resumed);
        try t.expectEqual(@as(u32, 1200), plan.why.lost());
    }

    // Corrupt the remaining 800-token state -> falls back to cold prefill and reports restore_failed.
    clearRam(&s);
    try flipBlockByte(r, try onlyBlock(r, 0));
    {
        const plan = try s.begin(arena.allocator(), &prompt, 2100, &.{}, &.{}, null, &.{});
        try t.expectEqual(@as(u32, 0), plan.from);
        try t.expectEqual(rowsFresh(&prompt), f.pass(&s, plan));
        try t.expectEqual(@as(usize, 0), r.states.items.len);
        try t.expectEqual(pc.why.Reason.restore_failed, plan.why.reason);
        try t.expectEqual(@as(u32, 800), plan.why.shared);
        try t.expectEqual(@as(u32, 0), plan.why.resumed);
        try t.expectEqual(@as(u32, 800), plan.why.lost());
        try t.expectEqual(miss.Reason.restore_failed, plan.miss.?.reason);
    }
}

test "cache trust: refused RAM restore reports restore_failed in why even under confidential keep" {
    var f: MemFake = .{ .gpa = gpa };
    var s = pc.Store.init(gpa, f.snapshots(), .{ .min_prompt = 0, .min_gap = 0 }, 1 << 20);
    defer s.deinit();
    s.confide();

    const prompt = makePrompt(120, 500);
    _ = f.pass(&s, prompt[0..80], .{});
    try t.expect(s.keep(&prompt, 80, null, &.{}, &.{}));

    f.fail_restore = true;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const plan = try s.begin(arena.allocator(), &prompt, 0, &.{}, &.{}, null, &.{});
    try t.expectEqual(@as(u32, 0), plan.from);
    try t.expectEqual(memFresh(&prompt), f.pass(&s, &prompt, plan));
    try t.expectEqual(pc.why.Reason.restore_failed, plan.why.reason);
    try t.expectEqual(@as(u32, 80), plan.why.shared);
    try t.expectEqual(@as(u32, 0), plan.why.resumed);
    try t.expectEqual(miss.Reason.restore_failed, plan.miss.?.reason);
}

test "cache trust: concurrent sessions sharing a long system prompt deduplicate SSD blocks and survive sibling eviction" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(t.io, ".", gpa);
    defer gpa.free(root);

    var prompt_a = makePrompt(1600, 700);
    var prompt_b = prompt_a;
    for (prompt_b[1025..], 0..) |*tok, i| tok.* = 90_000 + @as(u32, @intCast(i));

    var f: RowsFake = .{ .gpa = gpa, .prompt = &prompt_a };
    const r = try rows.Rows.open(gpa, f.snapshots(), options(root));
    defer r.deinit();
    var s = pc.Store.init(gpa, f.snapshots(), rules, 1 << 30);
    defer s.deinit();
    s.disk = r;

    f.prompt = &prompt_a;
    f.at = 1400;
    try t.expect(s.keep(&prompt_a, 1400, null, &.{}, &.{}));
    while (rows.write.step(r)) {}
    const blocks_after_a = r.blocks.count();

    f.prompt = &prompt_b;
    f.at = 1400;
    try t.expect(s.keep(&prompt_b, 1400, null, &.{}, &.{}));
    while (rows.write.step(r)) {}
    try t.expectEqual(@as(usize, 2), r.states.items.len);
    // Shared prefix blocks (0..1024 = 4 blocks) are refcounted == 2, never overwritten.
    var shared_blocks: usize = 0;
    var it = r.blocks.valueIterator();
    while (it.next()) |blk| {
        if (blk.refs == 2) shared_blocks += 1;
    }
    try t.expect(shared_blocks >= 4);
    try t.expect(r.blocks.count() < blocks_after_a * 2);

    // Evict session A from SSD: shared blocks remain intact (refs == 1) and session B restores bit-identically.
    r.remove(0);
    try t.expectEqual(@as(usize, 1), r.states.items.len);
    clearRam(&s);

    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    f.prompt = &prompt_b;
    const plan = try s.begin(arena.allocator(), &prompt_b, 1500, &.{}, &.{}, null, &.{});
    try t.expectEqual(@as(u32, 1400), plan.from);
    try t.expectEqual(rowsFresh(&prompt_b), f.pass(&s, plan));
    try t.expectEqual(pc.why.Reason.none, plan.why.reason);
}

test "cache trust: an empty mount point at the cache root keeps the catalog, and a reclaimed file on the store still goes" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDir(t.io, "ssd_mount", .default_dir);
    const base = try tmp.dir.realPathFileAlloc(t.io, ".", gpa);
    defer gpa.free(base);
    const root = try std.fmt.allocPrintSentinel(gpa, "{s}/ssd_mount", .{base}, 0);
    defer gpa.free(root);
    const moved = try std.fmt.allocPrintSentinel(gpa, "{s}/ssd_mount.away", .{base}, 0);
    defer gpa.free(moved);

    var prompt = makePrompt(2200, 500);
    var f: RowsFake = .{ .gpa = gpa, .prompt = &prompt };
    const r = try rows.Rows.open(gpa, f.snapshots(), options(root));
    defer r.deinit();
    var s = pc.Store.init(gpa, f.snapshots(), rules, 1 << 30);
    defer s.deinit();
    s.disk = r;
    for ([_]u32{ 800, 2000 }) |at| {
        f.at = at;
        try t.expect(s.keep(&prompt, at, null, &.{}, &.{}));
        while (rows.write.step(r)) {}
    }
    try t.expectEqual(@as(usize, 2), r.states.items.len);
    const blocks_before = r.blocks.count();
    try t.expect(blocks_before > 0 and r.home != 0);

    // The volume unmounts: the store moves away; an empty mount point (then an empty store folder) stays at the path.
    try t.expectEqual(@as(c_int, 0), platform.c.rename(root, moved));
    try t.expectEqual(@as(c_int, 0), platform.c.mkdir(root, 0o700));
    try t.expect(rows.file.dirAvailable(r.root));
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    for (0..2) |round| {
        if (round == 1) try t.expectEqual(@as(c_int, 0), platform.c.mkdir(r.dir, 0o700));
        clearRam(&s);
        const plan = try s.begin(arena.allocator(), &prompt, 2100, &.{}, &.{}, null, &.{});
        try t.expectEqual(@as(u32, 0), plan.from);
        try t.expectEqual(rowsFresh(&prompt), f.pass(&s, plan));
        try t.expectEqual(pc.why.Reason.restore_failed, plan.why.reason);
        try t.expectEqual(@as(usize, 2), r.states.items.len);
        try t.expectEqual(blocks_before, r.blocks.count());
        try t.expectEqual(@as(u64, round + 1), r.counts.failed);
    }

    // The volume comes back: the intact 2000-token state restores.
    try t.expectEqual(@as(c_int, 0), platform.c.rmdir(r.dir));
    try t.expectEqual(@as(c_int, 0), platform.c.rmdir(root));
    try t.expectEqual(@as(c_int, 0), platform.c.rename(moved, root));
    clearRam(&s);
    {
        const plan = try s.begin(arena.allocator(), &prompt, 2100, &.{}, &.{}, null, &.{});
        try t.expectEqual(@as(u32, 2000), plan.from);
        try t.expectEqual(rowsFresh(&prompt), f.pass(&s, plan));
        try t.expectEqual(pc.why.Reason.none, plan.why.reason);
    }

    // A block another server's reclaim took from this same store: its state goes, the shorter one resumes.
    const idx2000 = for (r.states.items, 0..) |st, i| {
        if (st.at == 2000) break i;
    } else unreachable;
    var pbuf: [1200]u8 = undefined;
    const gone = try rows.file.path(&pbuf, r.dir, &rows.chain.hex(try onlyBlock(r, idx2000)), ".blk", false);
    try t.expectEqual(@as(c_int, 0), platform.c.unlink(gone));
    clearRam(&s);
    {
        const plan = try s.begin(arena.allocator(), &prompt, 2100, &.{}, &.{}, null, &.{});
        try t.expectEqual(@as(u32, 800), plan.from);
        try t.expectEqual(rowsFresh(&prompt), f.pass(&s, plan));
        try t.expectEqual(@as(usize, 1), r.states.items.len);
        try t.expectEqual(pc.why.Reason.restore_failed, plan.why.reason);
    }
}

test "cache trust: payload reads keep EIO as RowsUnavailable, while short or cut payloads stay RowsRead" {
    if (@import("builtin").os.tag != .linux) return error.SkipZigTest;
    const file = rows.file;
    const Decoder = @import("rows_compress_io.zig").StreamDecoder;
    // /proc/self/mem read at an unmapped address fails with EIO: a real storage error from a real descriptor
    const mem = platform.c.open("/proc/self/mem", .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, @as(platform.c.mode_t, 0));
    if (mem < 0) return error.SkipZigTest;
    defer _ = platform.c.close(mem);
    var probe: [4096]u8 = undefined;
    const n = platform.c.pread(mem, &probe, probe.len, 0);
    try t.expect(n < 0 and platform.c.errno(n) == .IO);

    const big = try file.stage(gpa, 2 << 20); // aligned: the parallel O_DIRECT path, 8 workers
    defer gpa.free(big);
    var odd: [5000]u8 = undefined; // unaligned: the bounce-buffer path
    const eio: file.Opened = .{ .fd = mem, .trailer = .{ .kind = 0, .payload = 2 << 20, .payload_hash = 0, .meta = 64, .name = @splat(1) } };
    var hash: std.hash.Wyhash = .init(0);
    var off: u64 = 0;
    try t.expectError(error.RowsUnavailable, file.payloadBytes(&eio, big, &off, &hash));
    try t.expectError(error.RowsUnavailable, file.payloadBytes(&eio, odd[1..], &off, &hash));
    try t.expectError(error.RowsUnavailable, file.meta(&eio, gpa));
    var packed_eio = eio;
    packed_eio.trailer.flags = file.flag_compressed;
    packed_eio.trailer.reserved = 4 << 20;
    var dec: Decoder = .{};
    try t.expectError(error.RowsUnavailable, dec.begin(&packed_eio, null));

    // A file shorter than its trailer says: a bad file, unlinked by recovery as before.
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(t.io, .{ .sub_path = "short", .data = "only these bytes" });
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", gpa);
    defer gpa.free(dir);
    const p = try std.fmt.allocPrintSentinel(gpa, "{s}/short", .{dir}, 0);
    defer gpa.free(p);
    const fd = platform.c.open(p, .{ .ACCMODE = .RDONLY }, @as(platform.c.mode_t, 0));
    try t.expect(fd >= 0);
    defer _ = platform.c.close(fd);
    var short = eio;
    short.fd = fd;
    off = 0;
    try t.expectError(error.RowsRead, file.payloadBytes(&short, big, &off, &hash));
    off = 0;
    try t.expectError(error.RowsRead, file.payloadBytes(&short, odd[1..], &off, &hash));
    try t.expectError(error.RowsRead, file.meta(&short, gpa));
    var packed_short = short;
    packed_short.trailer.flags = file.flag_compressed;
    packed_short.trailer.reserved = 4 << 20;
    dec = .{};
    try t.expectError(error.RowsRead, dec.begin(&packed_short, null));
    try t.expect(!file.parallelPread(fd, big[0..64], 0, 8)); // the bool wrapper Inkling 2's disk tests use: 16 bytes of 64
}

test "cache trust: overlapping opens of the same identity share home token and preserve reclaim fallback" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(t.io, ".", gpa);
    defer gpa.free(root);
    var prompt = makePrompt(2200, 700);
    var f: RowsFake = .{ .gpa = gpa, .prompt = &prompt };
    const r1 = try rows.Rows.open(gpa, f.snapshots(), options(root));
    defer r1.deinit();
    var s = pc.Store.init(gpa, f.snapshots(), rules, 1 << 30);
    defer s.deinit();
    s.disk = r1;
    for ([_]u32{ 800, 2000 }) |at| {
        f.at = at;
        try t.expect(s.keep(&prompt, at, null, &.{}, &.{}));
        while (rows.write.step(r1)) {}
    }
    try t.expect(r1.home != 0);

    // A second handle opening the same root and identity must keep the existing home token.
    const r2 = try rows.Rows.open(gpa, f.snapshots(), options(root));
    defer r2.deinit();
    try t.expectEqual(r1.home, r2.home);
    try t.expect(@import("rows_home.zig").here(r1));

    // Removing a block used only by the 2,000-token state must still fall back to 800 on r1.
    const idx2000 = for (r1.states.items, 0..) |st, i| {
        if (st.at == 2000) break i;
    } else unreachable;
    var pbuf: [1200]u8 = undefined;
    const gone = try rows.file.path(&pbuf, r1.dir, &rows.chain.hex(try onlyBlock(r1, idx2000)), ".blk", false);
    try t.expectEqual(@as(c_int, 0), platform.c.unlink(gone));
    clearRam(&s);

    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const plan = try s.begin(arena.allocator(), &prompt, 2100, &.{}, &.{}, null, &.{});
    try t.expectEqual(@as(u32, 800), plan.from);
    try t.expectEqual(rowsFresh(&prompt), f.pass(&s, plan));
    try t.expectEqual(@as(usize, 1), r1.states.items.len);
    try t.expectEqual(pc.why.Reason.restore_failed, plan.why.reason);
}

test "cache trust: startup scan keeps state and blocks intact on RowsUnavailable" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(t.io, ".", gpa);
    defer gpa.free(root);
    var prompt = makePrompt(2200, 900);
    var f: RowsFake = .{ .gpa = gpa, .prompt = &prompt };

    var st2000_name: rows.chain.Name = undefined;
    var blk2000_stem: rows.chain.Stem = undefined;
    {
        const r = try rows.Rows.open(gpa, f.snapshots(), options(root));
        defer r.deinit();
        var s = pc.Store.init(gpa, f.snapshots(), rules, 1 << 30);
        defer s.deinit();
        s.disk = r;
        for ([_]u32{ 800, 2000 }) |at| {
            f.at = at;
            try t.expect(s.keep(&prompt, at, null, &.{}, &.{}));
            while (rows.write.step(r)) {}
        }
        const idx2000 = for (r.states.items, 0..) |st, i| {
            if (st.at == 2000) break i;
        } else unreachable;
        st2000_name = r.states.items[idx2000].name;
        blk2000_stem = rows.chain.stem(try onlyBlock(r, idx2000));
    }

    const Hook = struct {
        var target_hex: [32]u8 = undefined;
        fn readUnavailable(r: *rows.Rows, p: [:0]const u8) anyerror!void {
            if (std.mem.indexOf(u8, p, &target_hex) != null) return error.RowsUnavailable;
            return r.readState(p);
        }
    };
    Hook.target_hex = rows.chain.hex(st2000_name);

    {
        const r = try rows.Rows.init(gpa, f.snapshots(), options(root));
        defer r.deinit();
        var dropped: @import("rows_dropped.zig").Dropped = .{};
        const unavailable = try r.scanWith(&dropped, Hook.readUnavailable);
        try t.expect(unavailable);
        try r.settle(&dropped, unavailable);
        try t.expectEqual(@as(usize, 1), r.states.items.len);
        try t.expectEqual(@as(u32, 800), r.states.items[0].at);
        try t.expectEqual(@as(usize, 0), dropped.blocks);
        // Probe A: a runtime collect() must keep blocks held by startup unavailability.
        r.collect();
        try t.expect(r.blocks.contains(blk2000_stem));
        // Probe B: forgetting the 800-token state drops shared refs to 0, yet held startup blocks stay on disk.
        r.remove(0);
        try t.expectEqual(@as(usize, 0), r.states.items.len);
        try t.expect(r.blocks.contains(blk2000_stem));
    }

    // Storage returns: the preserved 2,000-token state and all its blocks (shared + exclusive) reload cleanly.
    const recovered = try rows.Rows.open(gpa, f.snapshots(), options(root));
    defer recovered.deinit();
    try t.expectEqual(@as(usize, 1), recovered.states.items.len);
    try t.expectEqual(@as(u32, 2000), recovered.states.items[0].at);
    try t.expect(recovered.blocks.contains(blk2000_stem));
    var s = pc.Store.init(gpa, f.snapshots(), rules, 1 << 30);
    defer s.deinit();
    s.disk = recovered;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const plan = try s.begin(arena.allocator(), &prompt, 2100, &.{}, &.{}, null, &.{});
    try t.expectEqual(@as(u32, 2000), plan.from);
    try t.expectEqual(rowsFresh(&prompt), f.pass(&s, plan));
}

test "cache trust: publishWord refuses to clobber an existing home token on link EEXIST and recovers zeroed file" {
    const home = @import("rows_home.zig");
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(t.io, ".", gpa);
    defer gpa.free(root);
    var pbuf: [1200]u8 = undefined;
    const p = try std.fmt.bufPrintSentinel(&pbuf, "{s}/home-0000000000000001", .{root}, 0);

    // First publish succeeds via link(); second publish hits link EEXIST and must keep the existing non-zero token.
    const tok_a: u64 = 0x1122334455667789;
    const tok_b: u64 = 0x9988776655443321;
    home.publishWord(p, tok_a);
    try t.expectEqual(tok_a, home.readWord(p));
    home.publishWord(p, tok_b);
    try t.expectEqual(tok_a, home.readWord(p));

    // A zeroed/truncated leftover file lets publishWord fall back to rename() and install a valid token.
    const fd = platform.c.open(p, .{ .ACCMODE = .WRONLY, .TRUNC = true }, @as(platform.c.mode_t, 0o600));
    try t.expect(fd >= 0);
    _ = platform.c.close(fd);
    try t.expectEqual(@as(u64, 0), home.readWord(p));
    home.publishWord(p, tok_b);
    try t.expectEqual(tok_b, home.readWord(p));
}
