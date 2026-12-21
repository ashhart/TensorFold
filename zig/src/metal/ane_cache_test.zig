//! Host unit and concurrency tests for persistent ANE compile caching.
const std = @import("std");
const builtin = @import("builtin");
const platform = @import("sys");
const cache = @import("ane_cache.zig");
const t = std.testing;

const FakeCompiler = struct {
    io: std.Io,
    calls: std.atomic.Value(u32) = .init(0),
    payload: []const u8 = "compiled-hwx-bytes-v1",

    fn compile(self: *FakeCompiler, dir: []const u8) !void {
        _ = self.calls.fetchAdd(1, .monotonic);
        const w = std.Io.Dir.cwd();
        try w.createDirPath(self.io, dir);
        const weights_dir = try std.fs.path.join(std.heap.page_allocator, &.{ dir, "weights" });
        defer std.heap.page_allocator.free(weights_dir);
        try w.createDirPath(self.io, weights_dir);
        const hwx = try std.fs.path.join(std.heap.page_allocator, &.{ dir, "model.hwx" });
        defer std.heap.page_allocator.free(hwx);
        try w.writeFile(self.io, .{ .sub_path = hwx, .data = self.payload });
        const meta = try std.fs.path.join(std.heap.page_allocator, &.{ weights_dir, "weight.bin" });
        defer std.heap.page_allocator.free(meta);
        try w.writeFile(self.io, .{ .sub_path = meta, .data = "w-header" });
    }
};

fn saveEnv(a: std.mem.Allocator, name: [:0]const u8) !?[:0]u8 {
    return if (platform.environment.rawText(name)) |v| try a.dupeSentinel(u8, v, 0) else null;
}

fn restoreEnv(a: std.mem.Allocator, name: [:0]const u8, saved: ?[:0]u8) void {
    if (saved) |v| {
        _ = platform.env.setenv(name, v, 1);
        a.free(v);
    } else {
        _ = platform.env.unsetenv(name);
    }
}

test "ane cache: key binds MIL, weights, hw_model, macos_build, and ane_ver deterministically" {
    const base: cache.HostIdentity = .{ .hw_model = "Mac16,10", .macos_build = "25A354", .ane_ver = "3505.4.1" };
    const k0 = cache.computeKey("mil-a", "weights-a", base);
    const k0_repeat = cache.computeKey("mil-a", "weights-a", base);
    try t.expectEqualStrings(&k0, &k0_repeat);
    try t.expect(!std.mem.eql(u8, &k0, &cache.computeKey("mil-b", "weights-a", base)));
    try t.expect(!std.mem.eql(u8, &k0, &cache.computeKey("mil-a", "weights-b", base)));
    const other_hw: cache.HostIdentity = .{ .hw_model = "Mac15,1", .macos_build = "25A354", .ane_ver = "3505.4.1" };
    const other_os: cache.HostIdentity = .{ .hw_model = "Mac16,10", .macos_build = "25B100", .ane_ver = "3505.4.1" };
    const other_ane: cache.HostIdentity = .{ .hw_model = "Mac16,10", .macos_build = "25A354", .ane_ver = "3600.0.0" };
    try t.expect(!std.mem.eql(u8, &k0, &cache.computeKey("mil-a", "weights-a", other_hw)));
    try t.expect(!std.mem.eql(u8, &k0, &cache.computeKey("mil-a", "weights-a", other_os)));
    try t.expect(!std.mem.eql(u8, &k0, &cache.computeKey("mil-a", "weights-a", other_ane)));
}

test "ane cache: resolveRootDir honors XDG_CACHE_HOME and falls back to HOME/.cache" {
    if (comptime builtin.os.tag == .windows) return error.SkipZigTest;
    const a = t.allocator;
    const old_xdg = try saveEnv(a, "XDG_CACHE_HOME");
    defer restoreEnv(a, "XDG_CACHE_HOME", old_xdg);
    const old_home = try saveEnv(a, "HOME");
    defer restoreEnv(a, "HOME", old_home);

    _ = platform.env.setenv("XDG_CACHE_HOME", "/tmp/tf-xdg-test", 1);
    _ = platform.env.setenv("HOME", "/tmp/tf-home-test", 1);
    const with_xdg = (try cache.resolveRootDir(a, .{ .enabled_override = true })).?;
    defer a.free(with_xdg);
    try t.expectEqualStrings("/tmp/tf-xdg-test/tensorfold/ane-v1", with_xdg);

    _ = platform.env.unsetenv("XDG_CACHE_HOME");
    const with_home = (try cache.resolveRootDir(a, .{ .enabled_override = true })).?;
    defer a.free(with_home);
    try t.expectEqualStrings("/tmp/tf-home-test/.cache/tensorfold/ane-v1", with_home);
}

test "ane cache: cold compile persists 0700 entry and warm hit hydrates byte-exact artifacts" {
    if (comptime builtin.os.tag == .windows) return error.SkipZigTest;
    const a = t.allocator;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const base = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(base);
    const root = try std.fs.path.join(a, &.{ base, "ane-v1" });
    defer a.free(root);
    const work1 = try std.fs.path.join(a, &.{ base, "work1" });
    defer a.free(work1);
    const work2 = try std.fs.path.join(a, &.{ base, "work2" });
    defer a.free(work2);
    const host: cache.HostIdentity = .{ .hw_model = "Mac16,10", .macos_build = "25A354", .ane_ver = "1.0" };
    const key = cache.computeKey("program(1.3)", "blob-1", host);
    const cfg: cache.Config = .{ .root_dir = root, .enabled_override = true };
    var compiler: FakeCompiler = .{ .io = io };

    const cold = try cache.runWithCache(a, io, cfg, &key, work1, 1000, &compiler, FakeCompiler.compile);
    try t.expectEqual(cache.LookupStatus.miss, cold.status);
    try t.expect(cold.compiled and cold.persisted);
    try t.expectEqual(@as(u32, 1), compiler.calls.load(.monotonic));

    const entry_z = try std.fmt.allocPrintSentinel(a, "{s}/{s}", .{ root, key[0..] }, 0);
    defer a.free(entry_z);
    const o: platform.c.O = .{ .ACCMODE = .RDONLY, .DIRECTORY = true, .CLOEXEC = true, .NOFOLLOW = true };
    const fd = platform.c.open(entry_z, o, @as(platform.c.mode_t, 0));
    try t.expect(fd >= 0);
    defer _ = platform.c.close(fd);
    const dfile: std.Io.File = .{ .handle = fd, .flags = .{ .nonblocking = false } };
    const st = try dfile.stat(io);
    try t.expectEqual(std.Io.File.Kind.directory, st.kind);
    if (@hasDecl(std.Io.File.Permissions, "toMode")) {
        try t.expectEqual(@as(u32, 0o700), @as(u32, @intCast(st.permissions.toMode() & 0o777)));
    }

    const warm = try cache.runWithCache(a, io, cfg, &key, work2, 2000, &compiler, FakeCompiler.compile);
    try t.expectEqual(cache.LookupStatus.hit, warm.status);
    try t.expect(!warm.compiled and warm.persisted);
    try t.expectEqual(@as(u32, 1), compiler.calls.load(.monotonic));

    const hwx_path = try std.fs.path.join(a, &.{ work2, "model.hwx" });
    defer a.free(hwx_path);
    const hydrated = try std.Io.Dir.cwd().readFileAlloc(io, hwx_path, a, .limited(4096));
    defer a.free(hydrated);
    try t.expectEqualStrings(compiler.payload, hydrated);
}

test "ane cache: corrupt payload, traversal manifest, and planted symlink self-heal cleanly" {
    if (comptime builtin.os.tag == .windows) return error.SkipZigTest;
    const a = t.allocator;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const base = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(base);
    const root = try std.fs.path.join(a, &.{ base, "ane-v1" });
    defer a.free(root);
    const host: cache.HostIdentity = .{ .hw_model = "Mac16,10", .macos_build = "25A354", .ane_ver = "1.0" };
    const key = cache.computeKey("mil-corrupt", "w", host);
    const cfg: cache.Config = .{ .root_dir = root, .enabled_override = true };
    var compiler: FakeCompiler = .{ .io = io };

    const w1 = try std.fs.path.join(a, &.{ base, "w1" });
    defer a.free(w1);
    const w2 = try std.fs.path.join(a, &.{ base, "w2" });
    defer a.free(w2);
    const w3 = try std.fs.path.join(a, &.{ base, "w3" });
    defer a.free(w3);
    const w4 = try std.fs.path.join(a, &.{ base, "w4" });
    defer a.free(w4);
    const w5 = try std.fs.path.join(a, &.{ base, "w5" });
    defer a.free(w5);

    _ = try cache.runWithCache(a, io, cfg, &key, w1, 100, &compiler, FakeCompiler.compile);
    const cached_hwx = try std.fs.path.join(a, &.{ root, key[0..], "model.hwx" });
    defer a.free(cached_hwx);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = cached_hwx, .data = "tampered-hwx-bytes-XX" });

    const healed = try cache.runWithCache(a, io, cfg, &key, w2, 200, &compiler, FakeCompiler.compile);
    try t.expectEqual(cache.LookupStatus.corrupt, healed.status);
    try t.expectEqual(@as(u32, 2), compiler.calls.load(.monotonic));

    const manifest_path = try std.fs.path.join(a, &.{ root, key[0..], "manifest.json" });
    defer a.free(manifest_path);
    const evil_manifest = try std.fmt.allocPrint(
        a,
        "{{\"schema\":1,\"key\":\"{s}\",\"files\":[{{\"path\":\"../escape\",\"size\":1,\"sha256\":\"{s}\"}}]}}",
        .{ key[0..], key[0..] },
    );
    defer a.free(evil_manifest);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = manifest_path, .data = evil_manifest });
    const bad_manifest = try cache.runWithCache(a, io, cfg, &key, w3, 300, &compiler, FakeCompiler.compile);
    try t.expectEqual(cache.LookupStatus.corrupt, bad_manifest.status);
    try t.expectEqual(@as(u32, 3), compiler.calls.load(.monotonic));

    const decoy = try std.fs.path.join(a, &.{ base, "decoy.hwx" });
    defer a.free(decoy);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = decoy, .data = compiler.payload });
    try std.Io.Dir.cwd().deleteFile(io, cached_hwx);
    try std.Io.Dir.cwd().symLink(io, decoy, cached_hwx, .{});
    const symlink_heal = try cache.runWithCache(a, io, cfg, &key, w4, 400, &compiler, FakeCompiler.compile);
    try t.expectEqual(cache.LookupStatus.corrupt, symlink_heal.status);
    try t.expectEqual(@as(u32, 4), compiler.calls.load(.monotonic));

    const hit_after = try cache.runWithCache(a, io, cfg, &key, w5, 500, &compiler, FakeCompiler.compile);
    try t.expectEqual(cache.LookupStatus.hit, hit_after.status);
    try t.expectEqual(@as(u32, 4), compiler.calls.load(.monotonic));
}

test "ane cache: TF_ANE_CACHE=0, confidential mode, and blocked root fail open without writing" {
    if (comptime builtin.os.tag == .windows) return error.SkipZigTest;
    const a = t.allocator;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const base = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(base);
    const root = try std.fs.path.join(a, &.{ base, "optout-root" });
    defer a.free(root);
    const work = try std.fs.path.join(a, &.{ base, "work-optout" });
    defer a.free(work);
    const host: cache.HostIdentity = .{ .hw_model = "Mac16,10", .macos_build = "25A354", .ane_ver = "1.0" };
    const key = cache.computeKey("mil-optout", "w", host);
    var compiler: FakeCompiler = .{ .io = io };

    const old_env = try saveEnv(a, "TF_ANE_CACHE");
    defer restoreEnv(a, "TF_ANE_CACHE", old_env);

    _ = platform.env.setenv("TF_ANE_CACHE", "0", 1);
    const disabled = try cache.runWithCache(
        a,
        io,
        .{ .root_dir = root },
        &key,
        work,
        100,
        &compiler,
        FakeCompiler.compile,
    );
    try t.expectEqual(cache.LookupStatus.disabled, disabled.status);
    try t.expect(disabled.compiled and !disabled.persisted);
    try t.expectError(error.FileNotFound, std.Io.Dir.cwd().access(io, root, .{}));

    _ = platform.env.setenv("TF_ANE_CACHE", "1", 1);
    const conf = try cache.runWithCache(
        a,
        io,
        .{ .root_dir = root, .confidential = true },
        &key,
        work,
        200,
        &compiler,
        FakeCompiler.compile,
    );
    try t.expectEqual(cache.LookupStatus.disabled, conf.status);
    try t.expect(conf.compiled and !conf.persisted);
    try t.expectError(error.FileNotFound, std.Io.Dir.cwd().access(io, root, .{}));

    platform.load_policy.confine();
    defer platform.load_policy.release();
    const confined = try cache.runWithCache(
        a,
        io,
        .{ .root_dir = root },
        &key,
        work,
        300,
        &compiler,
        FakeCompiler.compile,
    );
    try t.expectEqual(cache.LookupStatus.disabled, confined.status);
    try t.expectError(error.FileNotFound, std.Io.Dir.cwd().access(io, root, .{}));
    platform.load_policy.release();

    const blocker = try std.fs.path.join(a, &.{ base, "regular-file-blocker" });
    defer a.free(blocker);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = blocker, .data = "not-a-dir" });
    const blocked_root = try std.fs.path.join(a, &.{ blocker, "ane-v1" });
    defer a.free(blocked_root);
    const fail_open = try cache.runWithCache(
        a,
        io,
        .{ .root_dir = blocked_root, .enabled_override = true },
        &key,
        work,
        400,
        &compiler,
        FakeCompiler.compile,
    );
    try t.expect(fail_open.compiled and !fail_open.persisted);
}

test "ane cache: bounded LRU eviction removes oldest unused entry while keeping MRU and newest" {
    if (comptime builtin.os.tag == .windows) return error.SkipZigTest;
    const a = t.allocator;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const base = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(base);
    const root = try std.fs.path.join(a, &.{ base, "lru-root" });
    defer a.free(root);
    const host: cache.HostIdentity = .{ .hw_model = "Mac16,10", .macos_build = "25A354", .ane_ver = "1.0" };
    const k0 = cache.computeKey("mil-0", "w0", host);
    const k1 = cache.computeKey("mil-1", "w1", host);
    const k2 = cache.computeKey("mil-2", "w2", host);
    var compiler: FakeCompiler = .{ .io = io, .payload = "0123456789abcdef0123456789abcdef" };
    const cfg: cache.Config = .{ .root_dir = root, .max_bytes = 90, .enabled_override = true };

    const w0 = try std.fs.path.join(a, &.{ base, "w0" });
    defer a.free(w0);
    const w1 = try std.fs.path.join(a, &.{ base, "w1" });
    defer a.free(w1);
    const w0_hit = try std.fs.path.join(a, &.{ base, "w0_hit" });
    defer a.free(w0_hit);
    const w2 = try std.fs.path.join(a, &.{ base, "w2" });
    defer a.free(w2);

    _ = try cache.runWithCache(a, io, cfg, &k0, w0, 100, &compiler, FakeCompiler.compile);
    _ = try cache.runWithCache(a, io, cfg, &k1, w1, 200, &compiler, FakeCompiler.compile);
    const hit0 = try cache.runWithCache(a, io, cfg, &k0, w0_hit, 300, &compiler, FakeCompiler.compile);
    try t.expectEqual(cache.LookupStatus.hit, hit0.status);
    _ = try cache.runWithCache(a, io, cfg, &k2, w2, 400, &compiler, FakeCompiler.compile);

    const p0 = try std.fs.path.join(a, &.{ root, k0[0..] });
    defer a.free(p0);
    const p1 = try std.fs.path.join(a, &.{ root, k1[0..] });
    defer a.free(p1);
    const p2 = try std.fs.path.join(a, &.{ root, k2[0..] });
    defer a.free(p2);
    try std.Io.Dir.cwd().access(io, p0, .{});
    try t.expectError(error.FileNotFound, std.Io.Dir.cwd().access(io, p1, .{}));
    try std.Io.Dir.cwd().access(io, p2, .{});
}

test "ane cache: per-key flock serializes concurrent compiles into one compile plus hits" {
    if (comptime builtin.os.tag == .windows) return error.SkipZigTest;
    const a = t.allocator;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const base = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(base);
    const root = try std.fs.path.join(a, &.{ base, "flock-root" });
    defer a.free(root);
    const host: cache.HostIdentity = .{ .hw_model = "Mac16,10", .macos_build = "25A354", .ane_ver = "1.0" };
    const key = cache.computeKey("mil-race", "w-race", host);
    var compiler: FakeCompiler = .{ .io = io, .payload = "shared-hwx-payload" };

    const Worker = struct {
        io: std.Io,
        root: []const u8,
        key: *const cache.Key,
        work_dir: []const u8,
        compiler: *FakeCompiler,
        ok: bool = false,

        fn run(self: *@This()) void {
            const cfg: cache.Config = .{ .root_dir = self.root, .enabled_override = true };
            const res = cache.runWithCache(
                std.heap.page_allocator,
                self.io,
                cfg,
                self.key,
                self.work_dir,
                500,
                self.compiler,
                FakeCompiler.compile,
            ) catch return;
            self.ok = res.persisted;
        }
    };

    var workers: [4]Worker = undefined;
    var threads: [4]std.Thread = undefined;
    var dirs: [4][]u8 = undefined;
    for (0..4) |i| {
        dirs[i] = try std.fmt.allocPrint(a, "{s}/race-{d}", .{ base, i });
        workers[i] = .{ .io = io, .root = root, .key = &key, .work_dir = dirs[i], .compiler = &compiler };
    }
    defer for (dirs) |d| a.free(d);
    for (0..4) |i| threads[i] = try std.Thread.spawn(.{}, Worker.run, .{&workers[i]});
    for (threads) |th| th.join();
    for (workers) |w| try t.expect(w.ok);
    try t.expectEqual(@as(u32, 1), compiler.calls.load(.monotonic));
}

test "ane cache: intermediate symlink ancestor in destination or cache is refused without outside writes" {
    if (comptime builtin.os.tag == .windows) return error.SkipZigTest;
    const a = t.allocator;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const base = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(base);
    const root = try std.fs.path.join(a, &.{ base, "ane-v1" });
    defer a.free(root);
    const work = try std.fs.path.join(a, &.{ base, "work-nested" });
    defer a.free(work);
    const outside = try std.fs.path.join(a, &.{ base, "outside-dir" });
    defer a.free(outside);
    const dest = try std.fs.path.join(a, &.{ base, "dest-attack" });
    defer a.free(dest);

    const NestedCompiler = struct {
        io: std.Io,
        fn compile(self: *@This(), dir: []const u8) !void {
            const w = std.Io.Dir.cwd();
            const sub = try std.fs.path.join(std.heap.page_allocator, &.{ dir, "compiler", "weights" });
            defer std.heap.page_allocator.free(sub);
            try w.createDirPath(self.io, sub);
            const p = try std.fs.path.join(std.heap.page_allocator, &.{ sub, "payload.bin" });
            defer std.heap.page_allocator.free(p);
            try w.writeFile(self.io, .{ .sub_path = p, .data = "nested-ane-payload" });
        }
    };

    const host: cache.HostIdentity = .{ .hw_model = "Mac16,10", .macos_build = "25A354", .ane_ver = "1.0" };
    const key = cache.computeKey("mil-nested", "w-nested", host);
    const cfg: cache.Config = .{ .root_dir = root, .enabled_override = true };
    var compiler: NestedCompiler = .{ .io = io };

    const cold = try cache.runWithCache(a, io, cfg, &key, work, 100, &compiler, NestedCompiler.compile);
    try t.expect(cold.persisted);

    try std.Io.Dir.cwd().createDirPath(io, outside);
    const sentinel = try std.fs.path.join(a, &.{ outside, "sentinel.txt" });
    defer a.free(sentinel);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = sentinel, .data = "untouched" });

    try std.Io.Dir.cwd().createDirPath(io, dest);
    const dest_link = try std.fs.path.join(a, &.{ dest, "compiler" });
    defer a.free(dest_link);
    try std.Io.Dir.cwd().symLink(io, outside, dest_link, .{ .is_directory = true });

    try t.expectError(
        error.CacheSymlink,
        cache.verifyAndHydrate(a, io, root, &key, dest, cache.default_max_bytes, 200),
    );
    const escaped = try std.fs.path.join(a, &.{ outside, "weights", "payload.bin" });
    defer a.free(escaped);
    try t.expectError(error.FileNotFound, std.Io.Dir.cwd().access(io, escaped, .{}));
    const check_sentinel = try std.Io.Dir.cwd().readFileAlloc(io, sentinel, a, .limited(64));
    defer a.free(check_sentinel);
    try t.expectEqualStrings("untouched", check_sentinel);

    const out_weights = try std.fs.path.join(a, &.{ outside, "weights" });
    defer a.free(out_weights);
    try std.Io.Dir.cwd().createDirPath(io, out_weights);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = escaped, .data = "nested-ane-payload" });
    const cached_compiler = try std.fs.path.join(a, &.{ root, key[0..], "compiler" });
    defer a.free(cached_compiler);
    try std.Io.Dir.cwd().deleteTree(io, cached_compiler);
    try std.Io.Dir.cwd().symLink(io, outside, cached_compiler, .{ .is_directory = true });
    const dest_clean = try std.fs.path.join(a, &.{ base, "dest-clean" });
    defer a.free(dest_clean);
    const src_res = try cache.verifyAndHydrate(a, io, root, &key, dest_clean, cache.default_max_bytes, 300);
    try t.expectEqual(cache.LookupStatus.corrupt, src_res);
}

test "ane cache: single entry exceeding max_bytes is not persisted while ephemeral artifact succeeds" {
    if (comptime builtin.os.tag == .windows) return error.SkipZigTest;
    const a = t.allocator;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const base = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(base);
    const root = try std.fs.path.join(a, &.{ base, "tiny-cap-root" });
    defer a.free(root);
    const w1 = try std.fs.path.join(a, &.{ base, "w-over-1" });
    defer a.free(w1);
    const w2 = try std.fs.path.join(a, &.{ base, "w-over-2" });
    defer a.free(w2);
    const host: cache.HostIdentity = .{ .hw_model = "Mac16,10", .macos_build = "25A354", .ane_ver = "1.0" };
    const key = cache.computeKey("mil-oversized", "w-big", host);
    var compiler: FakeCompiler = .{ .io = io, .payload = "26-byte-oversized-payload!" };
    const cfg: cache.Config = .{ .root_dir = root, .max_bytes = 1, .enabled_override = true };

    const first = try cache.runWithCache(a, io, cfg, &key, w1, 100, &compiler, FakeCompiler.compile);
    try t.expectEqual(cache.LookupStatus.miss, first.status);
    try t.expect(first.compiled and !first.persisted);
    try t.expectEqual(@as(u32, 1), compiler.calls.load(.monotonic));

    const hwx1 = try std.fs.path.join(a, &.{ w1, "model.hwx" });
    defer a.free(hwx1);
    const got1 = try std.Io.Dir.cwd().readFileAlloc(io, hwx1, a, .limited(256));
    defer a.free(got1);
    try t.expectEqualStrings(compiler.payload, got1);

    const entry_dir = try std.fs.path.join(a, &.{ root, key[0..] });
    defer a.free(entry_dir);
    try t.expectError(error.FileNotFound, std.Io.Dir.cwd().access(io, entry_dir, .{}));

    const second = try cache.runWithCache(a, io, cfg, &key, w2, 200, &compiler, FakeCompiler.compile);
    try t.expectEqual(cache.LookupStatus.miss, second.status);
    try t.expect(second.compiled and !second.persisted);
    try t.expectEqual(@as(u32, 2), compiler.calls.load(.monotonic));
}

test "ane cache: existing cached hit exceeding max_bytes (0 or 1) is rejected, removed, and compiled ephemerally" {
    if (comptime builtin.os.tag == .windows) return error.SkipZigTest;
    const a = t.allocator;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const base = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(base);
    const root = try std.fs.path.join(a, &.{ base, "shrink-budget-root" });
    defer a.free(root);
    const host: cache.HostIdentity = .{ .hw_model = "Mac16,10", .macos_build = "25A354", .ane_ver = "1.0" };
    const key = cache.computeKey("mil-existing-over", "w-over", host);
    var compiler: FakeCompiler = .{ .io = io, .payload = "27-byte-existing-payload!!!" };
    const entry_dir = try std.fs.path.join(a, &.{ root, key[0..] });
    defer a.free(entry_dir);

    const w_seed1 = try std.fs.path.join(a, &.{ base, "w-seed-1" });
    defer a.free(w_seed1);
    const w_small = try std.fs.path.join(a, &.{ base, "w-small" });
    defer a.free(w_small);
    const w_seed2 = try std.fs.path.join(a, &.{ base, "w-seed-2" });
    defer a.free(w_seed2);
    const dest_zero = try std.fs.path.join(a, &.{ base, "dest-zero" });
    defer a.free(dest_zero);
    const w_seed3 = try std.fs.path.join(a, &.{ base, "w-seed-3" });
    defer a.free(w_seed3);
    const w_zero = try std.fs.path.join(a, &.{ base, "w-zero" });
    defer a.free(w_zero);

    const big_cfg: cache.Config = .{ .root_dir = root, .max_bytes = 4096, .enabled_override = true };
    const seeded1 = try cache.runWithCache(a, io, big_cfg, &key, w_seed1, 100, &compiler, FakeCompiler.compile);
    try t.expect(seeded1.compiled and seeded1.persisted);
    try std.Io.Dir.cwd().access(io, entry_dir, .{});

    const tiny_cfg: cache.Config = .{ .root_dir = root, .max_bytes = 1, .enabled_override = true };
    const tiny = try cache.runWithCache(a, io, tiny_cfg, &key, w_small, 200, &compiler, FakeCompiler.compile);
    try t.expectEqual(cache.LookupStatus.miss, tiny.status);
    try t.expect(tiny.compiled and !tiny.persisted);
    try t.expectEqual(@as(u32, 2), compiler.calls.load(.monotonic));
    try t.expectError(error.FileNotFound, std.Io.Dir.cwd().access(io, entry_dir, .{}));
    const hwx_small = try std.fs.path.join(a, &.{ w_small, "model.hwx" });
    defer a.free(hwx_small);
    const got_small = try std.Io.Dir.cwd().readFileAlloc(io, hwx_small, a, .limited(256));
    defer a.free(got_small);
    try t.expectEqualStrings(compiler.payload, got_small);

    const seeded2 = try cache.runWithCache(a, io, big_cfg, &key, w_seed2, 300, &compiler, FakeCompiler.compile);
    try t.expect(seeded2.compiled and seeded2.persisted);
    try std.Io.Dir.cwd().access(io, entry_dir, .{});

    const direct_zero = try cache.verifyAndHydrate(a, io, root, &key, dest_zero, 0, 400);
    try t.expectEqual(cache.LookupStatus.miss, direct_zero);
    try t.expectError(error.FileNotFound, std.Io.Dir.cwd().access(io, entry_dir, .{}));
    try t.expectError(error.FileNotFound, std.Io.Dir.cwd().access(io, dest_zero, .{}));

    const seeded3 = try cache.runWithCache(a, io, big_cfg, &key, w_seed3, 500, &compiler, FakeCompiler.compile);
    try t.expect(seeded3.compiled and seeded3.persisted);
    const zero_cfg: cache.Config = .{ .root_dir = root, .max_bytes = 0, .enabled_override = true };
    const zero_res = try cache.runWithCache(a, io, zero_cfg, &key, w_zero, 600, &compiler, FakeCompiler.compile);
    try t.expectEqual(cache.LookupStatus.miss, zero_res.status);
    try t.expect(zero_res.compiled and !zero_res.persisted);
    try t.expectError(error.FileNotFound, std.Io.Dir.cwd().access(io, entry_dir, .{}));
    const hwx_zero = try std.fs.path.join(a, &.{ w_zero, "model.hwx" });
    defer a.free(hwx_zero);
    const got_zero = try std.Io.Dir.cwd().readFileAlloc(io, hwx_zero, a, .limited(256));
    defer a.free(got_zero);
    try t.expectEqualStrings(compiler.payload, got_zero);
}
