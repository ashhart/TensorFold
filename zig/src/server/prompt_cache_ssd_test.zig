//! Unit tests for the NVMe SSD prefix-cache spill tier (--prompt-cache-ssd-dir / --prompt-cache-ssd-gib)
//! covering CLI/env resolution, --confidential/witness gates, save/reload, corruption rejection, atomic rename, and LRU cap.
const std = @import("std");
const sys = @import("sys");
const api = @import("engine_api");
const cli = @import("cli.zig");
const ssd = @import("prompt_cache_ssd.zig");
const confidential = @import("confidential.zig");
const witness = @import("witness.zig");

const pc = api.prompt_cache;
const rows = pc.rows;

test "SSD spill CLI flags and env overrides map onto evicted rows store" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var u: cli.Usage = .{};
    var args: cli.Args = .{};

    // Flag parsing and validation
    try std.testing.expect(try ssd.flag(a, &args, "--prompt-cache-ssd-dir", "/nvme/tf-ssd", &u));
    try std.testing.expect(try ssd.flag(a, &args, "--prompt-cache-ssd-gib", "12.5", &u));
    try std.testing.expectEqualStrings("/nvme/tf-ssd", args.prompt_cache_ssd_dir.?);
    try std.testing.expectEqual(@as(?f64, 12.5), args.prompt_cache_ssd_gib);
    try std.testing.expectError(error.Usage, ssd.flag(a, &args, "--prompt-cache-ssd-dir", "", &u));
    try std.testing.expectError(error.Usage, ssd.flag(a, &args, "--prompt-cache-ssd-gib", "-2", &u));
    try std.testing.expectError(error.Usage, ssd.flag(a, &args, "--prompt-cache-ssd-gib", "nan", &u));
    try std.testing.expect(!try ssd.flag(a, &args, "--port", "8080", &u));

    // Confidential and execution-witness gates refuse SSD spill flags
    try std.testing.expectEqualStrings("--prompt-cache-ssd-dir", confidential.kept(.{ .prompt_cache_ssd_dir = "/tmp/x" }).?);
    try std.testing.expectEqualStrings("--prompt-cache-ssd-gib", confidential.kept(.{ .prompt_cache_ssd_gib = 4 }).?);
    try std.testing.expectEqualStrings("--prompt-cache-ssd-dir", witness.excluded(.{ .prompt_cache_ssd_dir = "/tmp/x" }).?);
    try std.testing.expectEqualStrings("--prompt-cache-ssd-gib", witness.excluded(.{ .prompt_cache_ssd_gib = 4 }).?);
    try std.testing.expectEqual(@as(?[]const u8, null), confidential.kept(.{ .prompt_cache_ssd_gib = 0 }));
    try std.testing.expectEqual(@as(?[]const u8, null), witness.excluded(.{ .prompt_cache_ssd_gib = 0 }));

    // Request mapping: dir-only defaults to 16 GiB and .evicted mode
    const dir_only = try cli.request(a, "d", "qwen4_exp", .{ .prompt_cache_ssd_dir = "/nvme/cache" });
    try std.testing.expectEqual(rows.Spill.evicted, dir_only.spill);
    try std.testing.expect(dir_only.learn_conversations);
    try std.testing.expectEqualStrings("/nvme/cache", dir_only.learn.?);
    try std.testing.expectEqual(ssd.default_gib, dir_only.learn_gib);

    // Explicit dir + gib
    const both = try cli.request(a, "d", "qwen4_exp", .{ .prompt_cache_ssd_dir = "/nvme/cache", .prompt_cache_ssd_gib = 8.0 });
    try std.testing.expectEqual(rows.Spill.evicted, both.spill);
    try std.testing.expectEqualStrings("/nvme/cache", both.learn.?);
    try std.testing.expectEqual(@as(f64, 8.0), both.learn_gib);

    // Explicit gib=0 disables even when dir is given
    const off = try cli.request(a, "d", "qwen4_exp", .{ .prompt_cache_ssd_dir = "/nvme/cache", .prompt_cache_ssd_gib = 0 });
    try std.testing.expectEqual(rows.Spill.off, off.spill);
    try std.testing.expect(off.learn == null);
    try std.testing.expect(!off.learn_conversations);

    // Env overrides when CLI flags are unset (skipped on Windows where setenv is unavailable)
    if (!sys.windows) {
        _ = sys.env.setenv(ssd.dir_env, "/tmp/env-ssd", 1);
        _ = sys.env.setenv(ssd.gib_env, "6", 1);
        defer _ = sys.env.unsetenv(ssd.dir_env);
        defer _ = sys.env.unsetenv(ssd.gib_env);
        const from_env = try cli.request(a, "d", "qwen4_exp", .{});
        try std.testing.expectEqual(rows.Spill.evicted, from_env.spill);
        try std.testing.expectEqualStrings("/tmp/env-ssd", from_env.learn.?);
        try std.testing.expectEqual(@as(f64, 6.0), from_env.learn_gib);
        // CLI overrides env
        const cli_wins = try cli.request(a, "d", "qwen4_exp", .{ .prompt_cache_ssd_dir = "/cli/ssd", .prompt_cache_ssd_gib = 3.5 });
        try std.testing.expectEqualStrings("/cli/ssd", cli_wins.learn.?);
        try std.testing.expectEqual(@as(f64, 3.5), cli_wins.learn_gib);
        // Confidential ignores env
        try std.testing.expect(!ssd.resolve(.{ .confidential = true }).active());
    }
}

/// Minimal in-memory snapshot harness exercising the real NVMe rows_store (atomic .part->rename, checksums, LRU cap).
const FakeState = struct {
    at: u32,
    data: []u8,
};

const Harness = struct {
    gpa: std.mem.Allocator,
    restored: ?[]u8 = null,

    const fixed_bytes: u64 = 16384; // 16 KiB fixed state (GDN/conv)
    const row_bytes: u32 = 256; // per-token NVFP4 KV row

    fn parts(_: *anyopaque, at: u32, out: *std.ArrayList(rows.image.Part), a: std.mem.Allocator) !void {
        try out.append(a, .{ .bytes = fixed_bytes });
        try out.append(a, .{ .bytes = @as(u64, at) * row_bytes, .row = row_bytes });
    }
    fn gather(_: *anyopaque, saved: pc.Saved, ranges: []const rows.image.Range, out: []u8) !void {
        const st: *FakeState = @ptrCast(@alignCast(saved));
        var off: usize = 0;
        for (ranges) |g| {
            @memcpy(out[off..][0..@intCast(g.len)], st.data[@intCast(g.off)..][0..@intCast(g.len)]);
            off += @intCast(g.len);
        }
    }
    fn blank(ptr: *anyopaque, at: u32) !pc.Saved {
        const h: *Harness = @ptrCast(@alignCast(ptr));
        const st = try h.gpa.create(FakeState);
        errdefer h.gpa.destroy(st);
        st.* = .{ .at = at, .data = try h.gpa.alloc(u8, @intCast(fixed_bytes + @as(u64, at) * row_bytes)) };
        @memset(st.data, 0);
        return @ptrCast(st);
    }
    fn scatter(_: *anyopaque, saved: pc.Saved, ranges: []const rows.image.Range, in: []const u8) !void {
        const st: *FakeState = @ptrCast(@alignCast(saved));
        var off: usize = 0;
        for (ranges) |g| {
            @memcpy(st.data[@intCast(g.off)..][0..@intCast(g.len)], in[off..][0..@intCast(g.len)]);
            off += @intCast(g.len);
        }
    }
    fn bytes(_: *anyopaque, at: u32) u64 {
        return fixed_bytes + @as(u64, at) * row_bytes;
    }
    fn save(ptr: *anyopaque, owner: ?*anyopaque, at: u32) !pc.Saved {
        const seed: u8 = @intCast(@intFromPtr(owner) & 0xFF);
        const st: *FakeState = @ptrCast(@alignCast(try blank(ptr, at)));
        for (st.data, 0..) |*b, i| b.* = @truncate((i * 31 +% seed *% 17) ^ 0xA5);
        return @ptrCast(st);
    }
    fn restore(ptr: *anyopaque, _: ?*anyopaque, saved: pc.Saved) !void {
        const h: *Harness = @ptrCast(@alignCast(ptr));
        const st: *FakeState = @ptrCast(@alignCast(saved));
        if (h.restored) |old| h.gpa.free(old);
        h.restored = try h.gpa.dupe(u8, st.data);
    }
    fn drop(ptr: *anyopaque, saved: pc.Saved) void {
        const h: *Harness = @ptrCast(@alignCast(ptr));
        const st: *FakeState = @ptrCast(@alignCast(saved));
        h.gpa.free(st.data);
        h.gpa.destroy(st);
    }
    const img: rows.Image = .{ .parts = parts, .gather = gather, .blank = blank, .scatter = scatter };
    const vtable: pc.Snapshots.VTable = .{ .bytes = bytes, .save = save, .restore = restore, .drop = drop, .rows = &img };
    fn snapshots(h: *Harness) pc.Snapshots {
        return .{ .ptr = h, .vtable = &vtable };
    }
};

fn rmDir(dir: []const u8) void {
    const gpa = std.testing.allocator;
    const z = gpa.dupeSentinel(u8, dir, 0) catch return;
    defer gpa.free(z);
    const d = sys.c.opendir(z) orelse {
        _ = sys.c.unlink(z);
        return;
    };
    defer _ = sys.c.closedir(d);
    while (sys.c.readdir(d)) |ent| {
        const name = std.mem.sliceTo(&ent.name, 0);
        if (std.mem.eql(u8, name, ".") or std.mem.eql(u8, name, "..")) continue;
        const child = std.fmt.allocPrint(gpa, "{s}/{s}", .{ dir, name }) catch continue;
        defer gpa.free(child);
        rmDir(child);
    }
    _ = sys.c.rmdir(z);
}

fn makeTokens(a: std.mem.Allocator, seed: u32, n: usize) ![]u32 {
    const out = try a.alloc(u32, n);
    for (out, 0..) |*t, i| t.* = seed * 10000 + @as(u32, @intCast(i));
    return out;
}

test "SSD spill tier: save, eviction spill, atomic rename, reload exact, mismatch/corruption rejection, LRU cap" {
    if (sys.windows) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const dir = try std.fmt.allocPrint(a, "/tmp/tf-ssd-tier-test-{d}", .{sys.c.getpid()});
    defer rmDir(dir);

    const p1 = try makeTokens(a, 1, 600);
    const p2 = try makeTokens(a, 2, 600);
    const p3 = try makeTokens(a, 3, 600);
    const rules: pc.Rules = .{ .lookahead = 1, .min_prompt = 0, .min_gap = 1 };
    const one_budget = Harness.fixed_bytes + 512 * Harness.row_bytes + 1024;
    var expected_p1: []u8 = &.{};

    // 1. Evict p1 from RAM -> spills to SSD; reload p1 after restart -> bit-exact match; zero leftover .part files.
    {
        var h: Harness = .{ .gpa = gpa };
        defer if (h.restored) |b| gpa.free(b);
        var s = pc.Store.init(gpa, h.snapshots(), rules, one_budget);
        const r = try rows.attach(gpa, &s, .{ .root = dir, .identity = 0x55AA, .cap = 64 << 20, .floor = 0, .daily = 1 << 34, .lookahead = 1, .spill = .evicted, .sync_writes = true });
        defer r.deinit();
        defer s.deinit();

        try std.testing.expect(s.keep(p1[0..513], 512, @ptrFromInt(0x11), &.{}, &.{}));
        const e1 = s.entries.items[0];
        expected_p1 = try a.dupe(u8, @as(*FakeState, @ptrCast(@alignCast(e1.saved))).data);
        try std.testing.expectEqual(@as(usize, 0), r.states.items.len); // still warm in RAM

        // p2 forces RAM eviction of p1 -> spills atomically to SSD
        try std.testing.expect(s.keep(p2[0..513], 512, @ptrFromInt(0x22), &.{}, &.{}));
        try std.testing.expectEqual(@as(usize, 1), r.states.items.len);
        try std.testing.expectEqual(@as(u64, 1), r.counts.writes);

        // Verify zero leftover .part files in spill dir
        const dp = sys.c.opendir(r.dir) orelse return error.TestUnexpectedResult;
        defer _ = sys.c.closedir(dp);
        while (sys.c.readdir(dp)) |ent| {
            const name = std.mem.sliceTo(&ent.name, 0);
            try std.testing.expect(!std.mem.endsWith(u8, name, ".part"));
        }
    }

    // 2. Restart fresh store with SAME identity -> reloads p1 bit-exact from SSD; WRONG identity misses!
    {
        var h_wrong: Harness = .{ .gpa = gpa };
        var s_wrong = pc.Store.init(gpa, h_wrong.snapshots(), rules, one_budget);
        const r_wrong = try rows.attach(gpa, &s_wrong, .{ .root = dir, .identity = 0x9999, .cap = 64 << 20, .floor = 0, .daily = 1 << 34, .lookahead = 1, .spill = .evicted, .sync_writes = true });
        defer r_wrong.deinit();
        defer s_wrong.deinit();
        try std.testing.expectEqual(@as(usize, 0), r_wrong.states.items.len);

        var h: Harness = .{ .gpa = gpa };
        defer if (h.restored) |b| gpa.free(b);
        var s = pc.Store.init(gpa, h.snapshots(), rules, one_budget);
        const r = try rows.attach(gpa, &s, .{ .root = dir, .identity = 0x55AA, .cap = 64 << 20, .floor = 0, .daily = 1 << 34, .lookahead = 1, .spill = .evicted, .sync_writes = true });
        defer r.deinit();
        defer s.deinit();
        const plan = try s.begin(a, p1, 513, &.{}, &.{}, &h, &.{});
        try std.testing.expectEqual(@as(u32, 512), plan.from);
        try std.testing.expectEqualSlices(u8, expected_p1, h.restored.?);
        try std.testing.expectEqual(@as(u64, 1), r.counts.reads);

        // 3. Corrupt every spilled data file on disk -> reload rejects corrupted payload cleanly!
        var corrupted: usize = 0;
        const dp = sys.c.opendir(r.dir) orelse return error.TestUnexpectedResult;
        defer _ = sys.c.closedir(dp);
        while (sys.c.readdir(dp)) |ent| {
            const name = std.mem.sliceTo(&ent.name, 0);
            if (name.len == 0 or name[0] == '.') continue;
            const full = try std.fmt.allocPrintSentinel(a, "{s}/{s}", .{ r.dir, name }, 0);
            const fd = sys.c.open(full, .{ .ACCMODE = .RDWR }, @as(sys.c.mode_t, 0));
            if (fd >= 0) {
                defer _ = sys.c.close(fd);
                var b: [1]u8 = undefined;
                if (sys.c.pread(fd, &b, 1, 64) == 1) {
                    b[0] ^= 0xFF;
                    if (sys.c.pwrite(fd, &b, 1, 64) == 1) corrupted += 1;
                }
            }
        }
        try std.testing.expect(corrupted > 0);
    }
    // Re-open after corruption: corrupted files are rejected and pruned cleanly
    {
        var h: Harness = .{ .gpa = gpa };
        defer if (h.restored) |b| gpa.free(b);
        var s = pc.Store.init(gpa, h.snapshots(), rules, one_budget);
        const r = try rows.attach(gpa, &s, .{ .root = dir, .identity = 0x55AA, .cap = 64 << 20, .floor = 0, .daily = 1 << 34, .lookahead = 1, .spill = .evicted, .sync_writes = true });
        defer r.deinit();
        defer s.deinit();
        const plan = try s.begin(a, p1, 513, &.{}, &.{}, &h, &.{});
        try std.testing.expectEqual(@as(u32, 0), plan.from); // corrupted state rejected!
    }

    // 4. Bounded LRU cap: cap sized for ~1.5 states evicts oldest spilled state when 2nd spills
    const cap_dir = try std.fmt.allocPrint(a, "/tmp/tf-ssd-lru-test-{d}", .{sys.c.getpid()});
    defer rmDir(cap_dir);
    {
        var h: Harness = .{ .gpa = gpa };
        var s = pc.Store.init(gpa, h.snapshots(), rules, one_budget);
        const tight_cap = (Harness.fixed_bytes + 512 * Harness.row_bytes) * 3 / 2 + 16384;
        const r = try rows.attach(gpa, &s, .{ .root = cap_dir, .identity = 0x7777, .cap = tight_cap, .floor = 0, .daily = 1 << 34, .lookahead = 1, .spill = .evicted, .sync_writes = true });
        defer r.deinit();
        defer s.deinit();
        try std.testing.expect(s.keep(p1[0..513], 512, @ptrFromInt(0x11), &.{}, &.{}));
        try std.testing.expect(s.keep(p2[0..513], 512, @ptrFromInt(0x22), &.{}, &.{})); // p1 spills
        try std.testing.expect(s.keep(p3[0..513], 512, @ptrFromInt(0x33), &.{}, &.{})); // p2 spills -> p1 LRU-evicted from SSD
        try std.testing.expect(r.held() <= tight_cap);
        try std.testing.expect(r.states.items.len <= 1);
    }
}

test "SSD spill tier: Thor production KV-opt CLI args parse and map to 16 lanes, 32 GiB RAM, 32 GiB NVMe spill, 20 GiB free floor, 64 GiB daily cap" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var u: cli.Usage = .{};
    const argv = [_][]const u8{
        "/hf/radixark-qwen4-35b-a3b-nvfp4",
        "--name",
        "qwen4-35b-a3b",
        "--host",
        "127.0.0.1",
        "--port",
        "8010",
        "--context",
        "262144",
        "--parallel",
        "16",
        "--prompt-cache-gib",
        "32",
        "--learn-min-free-gib",
        "20",
        "--learn-daily-gib",
        "64",
        "--no-update-check",
        "--vision",
        "--vision-max-images",
        "16",
        "--vision-image-tokens",
        "16384",
        "--vision-video-tokens",
        "16384",
    };
    var parsed = try cli.parse(a, &argv, &u);
    // Standalone test root has no backend `serves` table (live CUDA binary serves --spill-gib -> ssd flags enabled).
    try std.testing.expect(try ssd.flag(a, &parsed, "--prompt-cache-ssd-dir", "/cache/prefix-ssd", &u));
    try std.testing.expect(try ssd.flag(a, &parsed, "--prompt-cache-ssd-gib", "32", &u));
    const req = try cli.request(a, parsed.model, "qwen4_exp", parsed);
    try std.testing.expectEqual(@as(u32, 16), req.lanes);
    try std.testing.expect(req.lanes_fixed);
    try std.testing.expectEqual(@as(?f64, 32.0), req.prompt_cache_gib);
    try std.testing.expectEqual(rows.Spill.evicted, req.spill);
    try std.testing.expect(req.learn_conversations);
    try std.testing.expectEqualStrings("/cache/prefix-ssd", req.learn.?);
    try std.testing.expectEqual(@as(f64, 32.0), req.learn_gib);
    try std.testing.expectEqual(@as(f64, 20.0), req.learn_min_free_gib);
    try std.testing.expectEqual(@as(f64, 64.0), req.learn_daily_gib);
    try std.testing.expect(req.vision != null);
}
