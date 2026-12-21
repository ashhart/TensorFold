//! Witnesses for disk cap/daily bounds, 16 MiB bounded prefetch decode, header eviction, and publish charging.
const std = @import("std");
const platform = @import("sys");
const pc = @import("prompt_cache.zig");
const rows = @import("rows_store.zig");
const file = rows.file;
const compress_io = @import("rows_compress_io.zig");
const prefetch = @import("rows_prefetch.zig");
const rmTree = @import("prompt_imprint_test.zig").rmTree;
const fx = @import("rows_compress_bounds_fixture_test.zig");
const Rng = fx.Rng;
const NoiseFake = fx.NoiseFake;
const CappedAllocator = fx.CappedAllocator;
const CountingIO = fx.CountingIO;
const FailFirstCountingIO = fx.FailFirstCountingIO;
const openCounting = fx.openCounting;
const drainAsync = fx.drainAsync;
const t = std.testing;

test "rows_compress_bounds: literal fallback after 1:4 ratio never breaches cap=8000 or daily=10000" {
    const a = t.allocator;
    var prompt: [1024]u32 = undefined;
    for (&prompt, 0..) |*tok, i| tok.* = @intCast(3000 + i);
    const rules: pc.Rules = .{ .min_prompt = 0, .min_gap = 1 };
    const base = if (platform.c.getenv("TMPDIR")) |p| std.mem.span(p) else "/tmp";

    // Witness A: seeded 1:4 compression ratio + 1,000-tok incompressible write against cap=8000 (sync and async).
    for ([_]bool{ true, false }) |sync_writes| {
        var dir_buf: [160]u8 = undefined;
        const root = try std.fmt.bufPrint(&dir_buf, "{s}/tf-cap8k-{d}-{d}", .{ base, platform.c.getpid(), @intFromBool(sync_writes) });
        rmTree(root);
        defer rmTree(root);
        var f: NoiseFake = .{ .gpa = a, .prompt = &prompt, .compressible = false };
        const r = try rows.Rows.open(a, f.snapshots(), .{
            .root = root,
            .identity = 71,
            .cap = 8000,
            .floor = 0,
            .daily = 1 << 30,
            .sync_writes = sync_writes,
            .compress = true,
        });
        defer r.deinit();
        r.compress_ratio.note(40_000, 10_000);
        var s = pc.Store.init(a, f.snapshots(), rules, 1 << 24);
        defer s.deinit();
        s.disk = r;
        try t.expect(s.keep(&prompt, 1000, null, &.{}, &.{}));
        const deadline = @import("rows_test_wait.zig").deadline();
        while (rows.write.pending(r)) {
            if (rows.write.nowNs() >= deadline) return error.WriterTimedOut;
            _ = rows.write.step(r);
            try t.expect(r.held() <= r.cap);
            if (!sync_writes and !rows.write.ready(r)) rows.write.io.nap();
        }
        try t.expect(r.held() <= 8000);
        try t.expectEqual(@as(usize, 0), r.states.items.len);
        try t.expectEqual(@as(usize, 0), r.blocks.count());
    }

    // Witness B: seeded 1:4 compression ratio + 1,000-tok incompressible write against daily=10000 (sync and async).
    for ([_]bool{ true, false }) |sync_writes| {
        var dir_buf: [160]u8 = undefined;
        const root = try std.fmt.bufPrint(&dir_buf, "{s}/tf-day10k-{d}-{d}", .{ base, platform.c.getpid(), @intFromBool(sync_writes) });
        rmTree(root);
        defer rmTree(root);
        var f: NoiseFake = .{ .gpa = a, .prompt = &prompt, .compressible = false };
        const r = try rows.Rows.open(a, f.snapshots(), .{
            .root = root,
            .identity = 72,
            .cap = 1 << 30,
            .floor = 0,
            .daily = 10_000,
            .sync_writes = sync_writes,
            .compress = true,
        });
        defer r.deinit();
        r.compress_ratio.note(40_000, 10_000);
        var s = pc.Store.init(a, f.snapshots(), rules, 1 << 24);
        defer s.deinit();
        s.disk = r;
        try t.expect(s.keep(&prompt, 1000, null, &.{}, &.{}));
        const deadline = @import("rows_test_wait.zig").deadline();
        while (rows.write.pending(r)) {
            if (rows.write.nowNs() >= deadline) return error.WriterTimedOut;
            _ = rows.write.step(r);
            try t.expect(r.counts.written <= 10_000);
            if (!sync_writes and !rows.write.ready(r)) rows.write.io.nap();
        }
        try t.expect(r.counts.written <= 10_000);
        try t.expectEqual(@as(usize, 0), r.states.items.len);
    }
}

test "rows_compress_bounds: 16 MiB compressed block streams bit-exact through publishPrefetch under 8 MiB allocator" {
    const a = t.allocator;
    const raw_len: usize = 16 << 20;
    const raw = try a.alloc(u8, raw_len);
    defer a.free(raw);
    var rng: Rng = .{ .state = 0x7711_3399 };
    var i: usize = 0;
    while (i + 2 <= raw.len) : (i += 2) {
        const v: f32 = @floatCast(rng.gaussian() * 0.5);
        const w: u16 = @truncate(@as(u32, @bitCast(v)) >> 16);
        std.mem.writeInt(u16, raw[i..][0..2], w, .little);
    }

    const base = if (platform.c.getenv("TMPDIR")) |p| std.mem.span(p) else "/tmp";
    var dir_buf: [160]u8 = undefined;
    const dir = try std.fmt.bufPrintSentinel(&dir_buf, "{s}/tf-pf16m-{d}", .{ base, platform.c.getpid() }, 0);
    rmTree(dir);
    defer rmTree(dir);
    try t.expectEqual(@as(c_int, 0), platform.c.mkdir(dir, 0o700));

    const name: rows.chain.Name = @splat(0x42);
    const stem = rows.chain.hex(name);
    var wr = try file.Writer.open(dir, &stem, ".blk");
    var trailer: file.Trailer = .{ .kind = @backingInt(file.Kind.block), .payload = 0, .payload_hash = 0, .name = name, .block = 256 };
    try compress_io.writePayload(a, &wr, raw, true, &trailer);
    const on_disk = try wr.finish(trailer, &.{}, false);
    try t.expect((trailer.flags & file.flag_compressed) != 0);
    try t.expect(on_disk < raw_len);

    // Bounded 8 MiB allocator owns only the two 4 MiB ring slots; publishPrefetch must add 0 bytes above 8 MiB.
    const slot_cap: usize = 4 << 20;
    const bound: usize = 2 * slot_cap;
    var capped: CappedAllocator = .{ .child = std.heap.page_allocator, .limit = bound };
    const slot0 = try file.stage(capped.allocator(), slot_cap);
    defer capped.allocator().free(slot0);
    const slot1 = try file.stage(capped.allocator(), slot_cap);
    defer capped.allocator().free(slot1);
    try t.expectEqual(bound, capped.live);

    var pf: prefetch.Prefetch = .{
        .gpa = capped.allocator(),
        .io = t.io,
        .limits = .{ .reads = 1, .bytes = bound },
        .dir = dir,
        .block = 256,
        .held_bytes = bound,
    };
    var rd: prefetch.Read = .{
        .name = name,
        .plan = .{ .pieces = &.{}, .ranges = &.{} },
        .slots = .{ .{ .buf = slot0 }, .{ .buf = slot1 } },
        .since = 0,
        .phase = .reading,
        .detached = true,
    };
    const piece: prefetch.Piece = .{ .name = name, .kind = .block, .at = 0, .off = 0, .len = raw_len, .first = 0, .end = 0 };

    const Producer = struct {
        pf: *prefetch.Prefetch,
        rd: *prefetch.Read,
        dir: [:0]const u8,
        name: rows.chain.Name,
        piece: prefetch.Piece,
        err: ?anyerror = null,
        disk: u64 = 0,
        fn run(self: *@This()) void {
            var path_buf: [1200]u8 = undefined;
            const p = file.path(&path_buf, self.dir, &rows.chain.hex(self.name), ".blk", false) catch |e| {
                self.err = e;
                self.done();
                return;
            };
            var opened = file.open(p, .block, self.name) catch |e| {
                self.err = e;
                self.done();
                return;
            };
            defer opened.close();
            self.disk = compress_io.readPrefetchPiece(self.pf, self.rd, &opened, self.piece, 0) catch |e| {
                self.err = e;
                self.done();
                return;
            };
            self.done();
        }
        fn done(self: *@This()) void {
            self.pf.mutex.lockUncancelable(self.pf.io);
            defer self.pf.mutex.unlock(self.pf.io);
            self.rd.err = self.err;
            self.rd.phase = if (self.err != null) .failed else .ready;
            self.pf.cond.broadcast(self.pf.io);
        }
    };

    var prod: Producer = .{ .pf = &pf, .rd = &rd, .dir = dir, .name = name, .piece = piece };
    const th = try std.Thread.spawn(.{}, Producer.run, .{&prod});
    var decoded_off: usize = 0;
    while (try pf.next(&rd)) |chunk| {
        try t.expectEqual(@as(u64, decoded_off), chunk.off);
        try t.expectEqualSlices(u8, raw[decoded_off .. decoded_off + chunk.bytes.len], chunk.bytes);
        decoded_off += chunk.bytes.len;
        pf.recycle(&rd, chunk);
    }
    th.join();
    try t.expectEqual(@as(?anyerror, null), prod.err);
    try t.expectEqual(raw_len, decoded_off);
    try t.expectEqual(on_disk, prod.disk);
    try t.expect(capped.peak <= bound);
}

test "rows_compress_bounds: corrupt compressed .st with 16-byte header callback evicts via bad()" {
    const a = t.allocator;
    var prompt: [300]u32 = undefined;
    for (&prompt, 0..) |*tok, i| tok.* = @intCast(7000 + i);
    const rules: pc.Rules = .{ .min_prompt = 0, .min_gap = 1 };
    const base = if (platform.c.getenv("TMPDIR")) |p| std.mem.span(p) else "/tmp";

    for ([_]bool{ false, true }) |use_prefetch| {
        var dir_buf: [160]u8 = undefined;
        const root = try std.fmt.bufPrint(&dir_buf, "{s}/tf-hdr-bad-{d}-{d}", .{ base, platform.c.getpid(), @intFromBool(use_prefetch) });
        rmTree(root);
        defer rmTree(root);
        var f: NoiseFake = .{ .gpa = a, .prompt = &prompt, .compressible = true, .with_header = true };
        const r = try rows.Rows.open(a, f.snapshots(), .{
            .root = root,
            .identity = 73,
            .cap = 1 << 28,
            .floor = 0,
            .daily = 1 << 30,
            .sync_writes = true,
            .compress = true,
        });
        defer r.deinit();
        var s = pc.Store.init(a, f.snapshots(), rules, 1 << 24);
        defer s.deinit();
        s.disk = r;
        try t.expect(s.keep(&prompt, 240, null, &.{}, &.{}));
        while (rows.write.step(r)) {}
        try t.expectEqual(@as(usize, 1), r.states.items.len);

        // Corrupt a payload byte inside the compressed .st file (past the 28-byte TFKC header).
        const st_name = r.states.items[0].name;
        var path_buf: [1200]u8 = undefined;
        const st_path = try file.path(&path_buf, r.dir, &rows.chain.hex(st_name), ".st", false);
        const fd = platform.c.open(st_path, .{ .ACCMODE = .RDWR }, @as(platform.c.mode_t, 0));
        try t.expect(fd >= 0);
        var b: [1]u8 = undefined;
        try t.expectEqual(@as(isize, 1), platform.c.pread(fd, &b, 1, 48));
        b[0] ^= 0xff;
        try t.expectEqual(@as(isize, 1), platform.c.pwrite(fd, &b, 1, 48));
        _ = platform.c.close(fd);

        if (use_prefetch) {
            const pf = try prefetch.make(r, t.io, .{ .reads = 2 });
            const started = pf.start(r, 0) orelse return error.NotReadAhead;
            const deadline = @import("rows_test_wait.zig").deadline();
            while (pf.pending(started)) {
                if (rows.write.nowNs() >= deadline) return error.WaitTimedOut;
                rows.write.io.nap();
            }
        }
        try t.expectError(error.RowsHash, rows.read.read(r, 0));
        try t.expectEqual(@as(u64, 1), r.counts.failed);
        try t.expectEqual(@as(usize, 0), r.states.items.len);
        const check_fd = platform.c.open(st_path, .{ .ACCMODE = .RDONLY }, @as(platform.c.mode_t, 0));
        try t.expect(check_fd < 0);
    }
}

test "rows_compress_bounds: async counting-IO enforces cap=8000 and daily=30000 before .part writes" {
    const a = t.allocator;
    var prompt: [1024]u32 = undefined;
    for (&prompt, 0..) |*tok, i| tok.* = @intCast(9000 + i);
    const rules: pc.Rules = .{ .min_prompt = 0, .min_gap = 1 };
    const base = if (platform.c.getenv("TMPDIR")) |p| std.mem.span(p) else "/tmp";

    // Witness 1: 1,000-tok literal fallback with seeded 1:4 ratio under cap=8000 never exceeds 8000 physical bytes.
    {
        var dir_buf: [160]u8 = undefined;
        const root = try std.fmt.bufPrint(&dir_buf, "{s}/tf-cnt-cap8k-{d}", .{ base, platform.c.getpid() });
        rmTree(root);
        defer rmTree(root);
        var counter: CountingIO = .{};
        var f: NoiseFake = .{ .gpa = a, .prompt = &prompt, .compressible = false };
        const r = try openCounting(a, &f, root, 74, 8000, 1 << 30, &counter);
        defer r.deinit();
        r.compress_ratio.note(40_000, 10_000);
        var s = pc.Store.init(a, f.snapshots(), rules, 1 << 24);
        defer s.deinit();
        s.disk = r;
        try t.expect(s.keep(&prompt, 1000, null, &.{}, &.{}));
        try drainAsync(r);
        try t.expect(counter.total() <= 8000);
        try t.expectEqual(counter.total(), r.counts.written);
        try t.expectEqual(@as(usize, 0), r.states.items.len);
    }

    // Witness 2: two async attempts under cap=8000, daily=30000 never breach cap or daily in physical writes.
    {
        var dir_buf: [160]u8 = undefined;
        const root = try std.fmt.bufPrint(&dir_buf, "{s}/tf-cnt-day30k-{d}", .{ base, platform.c.getpid() });
        rmTree(root);
        defer rmTree(root);
        var counter: CountingIO = .{};
        var f: NoiseFake = .{ .gpa = a, .prompt = &prompt, .compressible = false };
        const r = try openCounting(a, &f, root, 75, 8000, 30_000, &counter);
        defer r.deinit();
        var s = pc.Store.init(a, f.snapshots(), rules, 1 << 24);
        defer s.deinit();
        s.disk = r;
        for (0..2) |attempt| {
            prompt[0] = @intCast(9000 + attempt);
            r.compress_ratio.note(40_000, 10_000);
            try t.expect(s.keep(&prompt, 1000, null, &.{}, &.{}));
            try drainAsync(r);
            try t.expect(counter.total() <= 8000);
            try t.expect(counter.total() <= 30_000);
            try t.expectEqual(counter.total(), r.counts.written);
        }
        try t.expectEqual(@as(usize, 0), r.states.items.len);
    }

    // Witness 3: partial .part write charges counts.written + root/written immediately, blocking attempt 2 under daily.
    {
        var dir_buf: [160]u8 = undefined;
        const root = try std.fmt.bufPrint(&dir_buf, "{s}/tf-cnt-part-{d}", .{ base, platform.c.getpid() });
        rmTree(root);
        defer rmTree(root);
        var counter: CountingIO = .{};
        var f: NoiseFake = .{ .gpa = a, .prompt = &prompt, .compressible = false };
        const r = try openCounting(a, &f, root, 76, 8000, 12_000, &counter);
        defer r.deinit();
        r.compress_ratio.note(40_000, 10_000);
        var s = pc.Store.init(a, f.snapshots(), rules, 1 << 24);
        defer s.deinit();
        s.disk = r;
        prompt[0] = 9100;
        try t.expect(s.keep(&prompt, 500, null, &.{}, &.{}));
        try drainAsync(r);
        const first = counter.total();
        try t.expect(first > 0 and first <= 8000);
        try t.expectEqual(first, r.counts.written);
        try t.expectEqual(first, r.written().bytes);
        prompt[0] = 9101;
        r.compress_ratio.note(40_000, 10_000);
        try t.expect(s.keep(&prompt, 500, null, &.{}, &.{}));
        try drainAsync(r);
        try t.expectEqual(first, counter.total());
        try t.expectEqual(first, r.counts.written);
        try t.expectEqual(@as(usize, 0), r.states.items.len);
    }
}

test "rows_compress_bounds: publish MissingBlock and directory-blocked rename charge physical bytes within daily" {
    const a = t.allocator;
    const rules: pc.Rules = .{ .min_prompt = 0, .min_gap = 1 };
    const base = if (platform.c.getenv("TMPDIR")) |p| std.mem.span(p) else "/tmp";

    // Regression 1: two queued 900-token siblings; first fails write, second seals files then hits MissingBlock.
    {
        var prompt_a: [900]u32 = undefined;
        var prompt_b: [900]u32 = undefined;
        for (&prompt_a, 0..) |*tok, i| tok.* = @intCast(11_000 + i);
        @memcpy(&prompt_b, &prompt_a);
        prompt_b[850] = 99_999;

        var dir_buf: [160]u8 = undefined;
        const root = try std.fmt.bufPrint(&dir_buf, "{s}/tf-pub-missing-{d}", .{ base, platform.c.getpid() });
        rmTree(root);
        defer rmTree(root);
        var gate: FailFirstCountingIO = .{};
        defer gate.release.store(true, .release);
        var f: NoiseFake = .{ .gpa = a, .prompt = &prompt_a, .compressible = false };
        const r = try rows.Rows.open(a, f.snapshots(), .{
            .root = root,
            .identity = 77,
            .cap = 1 << 24,
            .floor = 0,
            .daily = 1 << 24,
            .sync_writes = false,
            .compress = true,
        });
        defer r.deinit();
        r.file_io = gate.io();
        var s = pc.Store.init(a, f.snapshots(), rules, 1 << 24);
        defer s.deinit();
        s.disk = r;

        try t.expect(s.keep(&prompt_a, 900, null, &.{}, &.{}));
        try t.expect(rows.write.stepBudget(r, 0));
        const end = @import("rows_test_wait.zig").deadline();
        while (!gate.entered.load(.acquire)) {
            if (rows.write.nowNs() >= end) return error.GateTimedOut;
            rows.write.io.nap();
        }
        while (r.sliced.active != null) _ = rows.write.stepBudget(r, 0);

        f.prompt = &prompt_b;
        try t.expect(s.keep(&prompt_b, 900, null, &.{}, &.{}));
        try t.expect(rows.write.stepBudget(r, 0));
        while (r.sliced.active != null) _ = rows.write.stepBudget(r, 0);
        try t.expectEqual(@as(usize, 2), r.worker.?.pending());

        gate.release.store(true, .release);
        try drainAsync(r);
        const phys = gate.total();
        try t.expectEqual(error.NoSpaceLeft, r.failures.records[0].?.err);
        try t.expectEqual(error.MissingBlock, r.failures.records[1].?.err);
        try t.expect(phys > 0);
        try t.expectEqual(phys, r.counts.written);
        try t.expectEqual(phys, r.written().bytes);
        try t.expectEqual(@as(usize, 0), r.states.items.len);
    }

    // Regression 2: destination blocked by a directory fails first rename under daily=30000; attempt 2 stays <= 30000.
    {
        var prompt: [1024]u32 = undefined;
        for (&prompt, 0..) |*tok, i| tok.* = @intCast(13_000 + i);
        var dir_buf: [160]u8 = undefined;
        const root = try std.fmt.bufPrint(&dir_buf, "{s}/tf-pub-rename-{d}", .{ base, platform.c.getpid() });
        rmTree(root);
        defer rmTree(root);
        var counter: CountingIO = .{};
        var f: NoiseFake = .{ .gpa = a, .prompt = &prompt, .compressible = false };
        const r = try openCounting(a, &f, root, 78, 1 << 24, 30_000, &counter);
        defer r.deinit();
        var s = pc.Store.init(a, f.snapshots(), rules, 1 << 24);
        defer s.deinit();
        s.disk = r;

        try t.expect(s.keep(&prompt, 1000, null, &.{}, &.{}));
        try t.expect(rows.write.stepBudget(r, 0));
        const job = r.sliced.active.?.job;
        const blk_name = job.blocks()[0].trailer.name;
        var dest_buf: [1200]u8 = undefined;
        const dest = try std.fmt.bufPrintSentinel(&dest_buf, "{s}/{s}.blk", .{ r.dir, &rows.chain.hex(blk_name) }, 0);
        try t.expectEqual(@as(c_int, 0), platform.c.mkdir(dest, 0o700));
        defer _ = platform.c.rmdir(dest);
        while (r.sliced.active != null) _ = rows.write.stepBudget(r, 0);
        try drainAsync(r);

        const first_phys = counter.total();
        try t.expectEqual(error.RowsWrite, r.failures.records[0].?.err);
        try t.expect(first_phys > 15_000 and first_phys <= 30_000);
        try t.expectEqual(first_phys, r.counts.written);
        try t.expectEqual(first_phys, r.written().bytes);
        try t.expectEqual(@as(usize, 0), r.states.items.len);

        // Clear the disk-floor brake so attempt 2 specifically exercises daily=30000 enforcement.
        r.admission.failures = 0;
        r.admission.retry_at = 0;
        prompt[900] = 88_888;
        try t.expect(s.keep(&prompt, 1000, null, &.{}, &.{}));
        try drainAsync(r);
        try t.expectEqual(first_phys, counter.total());
        try t.expect(counter.total() <= 30_000);
        try t.expectEqual(first_phys, r.counts.written);
        try t.expectEqual(first_phys, r.written().bytes);
        try t.expectEqual(@as(usize, 0), r.states.items.len);
    }
}
