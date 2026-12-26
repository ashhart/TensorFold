//! Real segments in a temporary folder: publishers beside readers, and one publisher killed in its own process.
const std = @import("std");
const builtin = @import("builtin");
const shm = @import("root.zig");
const c = @import("sys").c;
const abi = shm.abi;
const files = shm.files;
const t = std.testing;

pub const page_tokens = 4;
pub const page_bytes = 64;
pub const shape: abi.Shape = .{ .identity = @splat(7), .page_tokens = page_tokens, .lookahead = 1, .groups = 1, .page_bytes = page_bytes };
/// What one payload takes of a segment's budget here: every payload in these tests is shorter than this.
pub const unit = abi.alignment;

fn digest(kind: []const u8, tokens: []const u8) abi.Name {
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    h.update(kind);
    h.update(tokens);
    return h.finalResult();
}

/// A prompt of one-byte tokens, each page named by every token up to its end.
pub const Prompt = struct {
    tokens: []const u8,
    names: [8]abi.Name = undefined,

    pub fn of(tokens: []const u8) Prompt {
        var p: Prompt = .{ .tokens = tokens };
        for (0..tokens.len / page_tokens) |i| p.names[i] = digest("page", tokens[0 .. (i + 1) * page_tokens]);
        return p;
    }
    pub fn cut(ctx: *anyopaque, at: u32) ?abi.Name {
        const p: *const Prompt = @ptrCast(@alignCast(ctx));
        return digest("cut", p.tokens[0..at]);
    }
    pub fn path(p: *Prompt) shm.Path {
        return .{ .pages = p.names[0 .. p.tokens.len / page_tokens], .ctx = p, .cut = cut };
    }
    /// Publishes the cut at `at` as a store does: pages already shown are referred to, the others are written.
    pub fn publish(p: *Prompt, to: *shm.Publisher, at: u32) !void {
        const n = at / page_tokens;
        var d = try to.draft(@as(u64, n) * page_bytes);
        errdefer d.abort();
        for (p.names[0..n], 0..) |*name, i| if (!try d.reuse(name)) {
            try d.page(name, if (i == 0) null else &p.names[i - 1], @intCast((i + 1) * page_tokens), &content(name));
        };
        try d.blob(p.tokens[0..at]);
        const name = cut(p, at).?;
        try d.commit(&name, &p.names[n - 1], at, "state");
    }
    /// Every byte of a lease against what this prompt's pages and cut must hold.
    pub fn verify(p: *Prompt, l: *const shm.Lease) !void {
        const n = l.at / page_tokens;
        try t.expectEqualStrings("state", l.state);
        try t.expectEqual(@as(usize, n + 1), l.pages.items.len);
        for (p.names[0..n], 0..) |*name, i| try t.expectEqualSlices(u8, &content(name), try l.page(i));
        try t.expectEqualStrings(p.tokens[0..l.at], try l.page(n));
    }
};

/// Page bytes that no other page has.
pub fn content(name: *const abi.Name) [page_bytes]u8 {
    var out: [page_bytes]u8 = undefined;
    for (&out, 0..) |*b, i| b.* = name[i % 32] ^ @as(u8, @intCast(i));
    return out;
}

pub const Rig = struct {
    tmp: t.TmpDir,
    root: [:0]u8,

    pub fn open() !Rig {
        if (builtin.os.tag == .windows) return error.SkipZigTest;
        var tmp = t.tmpDir(.{});
        errdefer tmp.cleanup();
        const dir = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
        defer t.allocator.free(dir);
        return .{ .tmp = tmp, .root = try std.fmt.allocPrintSentinel(t.allocator, "{s}/shared", .{dir}, 0) };
    }
    pub fn close(r: *Rig) void {
        t.allocator.free(r.root);
        r.tmp.cleanup();
    }
    pub fn publisher(r: *const Rig, units: u64) !*shm.Publisher {
        return shm.Publisher.open(t.allocator, r.root, shape, .{ .cap = units * unit, .slots = 64 });
    }
    pub fn reader(r: *const Rig) !*shm.Reader {
        const got = try shm.Reader.open(t.allocator, r.root, shape);
        errdefer got.close();
        try got.refresh();
        return got;
    }
    fn folder(r: *const Rig) !c_int {
        const top = try files.root(r.root);
        defer files.close(top);
        return files.folder(top, &shape.identity);
    }
    /// How many segment files lie in the folder.
    fn count(r: *const Rig) !usize {
        const dir = try r.folder();
        defer files.close(dir);
        var n: usize = 0;
        try files.list(dir, &n, tally);
        return n;
    }
    fn tally(n: *usize, name: [:0]const u8) void {
        n.* += @intFromBool(files.parse(name) != null);
    }
    /// Puts `bytes` into a sealed extent and hands back what was there: a second call undoes the first.
    pub fn swap(r: *const Rig, owner: u64, serial: u64, at: u64, bytes: []u8) !void {
        if (comptime builtin.os.tag == .windows) return error.SkipZigTest;
        try r.chmod(owner, serial, 0o600);
        const dir = try r.folder();
        defer files.close(dir);
        var buf: files.Name = undefined;
        const fd = c.openat(dir, files.extentName(&buf, owner, serial), .{ .ACCMODE = .RDWR, .CLOEXEC = true }, @as(c.mode_t, 0));
        try t.expect(fd >= 0);
        defer _ = c.close(fd);
        var was: [128]u8 = undefined;
        const n: isize = @intCast(bytes.len);
        try t.expectEqual(n, c.pread(fd, &was, bytes.len, @intCast(at)));
        try t.expectEqual(n, c.pwrite(fd, bytes.ptr, bytes.len, @intCast(at)));
        @memcpy(bytes, was[0..bytes.len]);
        try r.chmod(owner, serial, 0o400);
    }
    pub fn chmod(r: *const Rig, owner: u64, serial: u64, mode: c.mode_t) !void {
        if (comptime builtin.os.tag == .windows) return error.SkipZigTest;
        const dir = try r.folder();
        defer files.close(dir);
        var buf: files.Name = undefined;
        try t.expectEqual(@as(c_int, 0), c.fchmodat(dir, files.extentName(&buf, owner, serial), mode, 0));
    }
};

pub fn expectAt(reader: *shm.Reader, prompt: *Prompt, above: u32, want: ?u32) !void {
    var l = (try reader.find(prompt.path(), above)) orelse return t.expectEqual(want, null);
    defer l.release();
    try t.expectEqual(want, @as(?u32, l.at));
    try prompt.verify(&l);
}

test "shm prefix: another segment's pages and state come back in place, byte for byte" {
    var r = try Rig.open();
    defer r.close();
    const p = try r.publisher(16);
    defer p.close();
    const reader = try r.reader();
    defer reader.close();
    var prompt = Prompt.of("abcdefghijklmnop");
    try expectAt(reader, &prompt, 0, null);
    try prompt.publish(p, 12);
    var l = (try reader.find(prompt.path(), 0)).?;
    defer l.release();
    try t.expectEqual(@as(u32, 12), l.at);
    try prompt.verify(&l);
    // Every payload is the shared file's own memory, each on a VM page of its own.
    const map = l.maps.values()[0];
    for (0..l.pages.items.len) |i| {
        const at = @intFromPtr((try l.page(i)).ptr) - @intFromPtr(map.ptr);
        try t.expect(at >= abi.alignment and at < map.len and at % abi.alignment == 0);
    }
}

test "shm prefix: a prompt gets the deepest cut any segment has of it, and none past where it diverges" {
    var r = try Rig.open();
    defer r.close();
    const a = try r.publisher(16);
    defer a.close();
    const b = try r.publisher(16);
    defer b.close();
    const reader = try r.reader();
    defer reader.close();
    try t.expectEqual(@as(usize, 2), reader.peers.items.len);
    var long = Prompt.of("abcdefghijklmnop");
    try long.publish(a, 4);
    try long.publish(b, 12);
    try expectAt(reader, &long, 0, 12);
    try expectAt(reader, &long, 11, 12);
    try expectAt(reader, &long, 12, null);
    var forked = Prompt.of("abcdefghiJklmnop");
    try expectAt(reader, &forked, 0, 4);
    try expectAt(reader, &forked, 4, null);
    try long.publish(a, 8);
    try expectAt(reader, &forked, 4, 8);
    var short = Prompt.of("abcdefg");
    try expectAt(reader, &short, 0, 4);
    var other = Prompt.of("Abcdefghijklmnop");
    try expectAt(reader, &other, 0, null);
    try t.expectEqual(@as(u64, 0), reader.counts.damaged + reader.counts.gone + reader.counts.refused);
}

test "shm prefix: an extent stays while a later cut needs it, and of the others the one idle longest leaves" {
    var r = try Rig.open();
    defer r.close();
    // Each of these cuts takes four units: the extent's header, one new page, its blob and its record.
    const p = try r.publisher(12);
    defer p.close();
    var a = Prompt.of("aaaaaaaa");
    var b = Prompt.of("bbbbbbbb");
    var d = Prompt.of("dddddddd");
    try a.publish(p, 4);
    try a.publish(p, 8);
    try b.publish(p, 4);
    try t.expectEqual(@as(u64, 12 * unit), p.held);
    try d.publish(p, 4);
    try t.expectEqual(@as(u64, 1), p.evicted);
    const reader = try r.reader();
    defer reader.close();
    try expectAt(reader, &a, 0, 4);
    try expectAt(reader, &b, 0, 4);
    try expectAt(reader, &d, 0, 4);
    // Asking for a cut counts as using it: `b` was used longest ago once `a` has been asked for.
    try t.expect(p.has(&Prompt.cut(&a, 4).?));
    try d.publish(p, 8);
    try expectAt(reader, &a, 0, 4);
    try expectAt(reader, &b, 0, null);
    try expectAt(reader, &d, 0, 8);
    try t.expectEqual(@as(usize, 4), try r.count());
    p.clear();
    try t.expectEqual(@as(u64, 0), p.held);
    try t.expectEqual(@as(usize, 1), try r.count()); // its index
    for (p.slots) |*x| try t.expectEqual(abi.free, x.kind);
    try expectAt(reader, &d, 0, null);
    try d.publish(p, 4);
    try expectAt(reader, &d, 0, 4);
}

test "shm prefix: a lease keeps its bytes when its cut is evicted and when its publisher is gone" {
    var r = try Rig.open();
    defer r.close();
    const p = try r.publisher(4);
    const reader = try r.reader();
    defer reader.close();
    var a = Prompt.of("aaaaaaaa");
    var b = Prompt.of("bbbbbbbb");
    try a.publish(p, 4);
    var l = (try reader.find(a.path(), 0)).?;
    defer l.release();
    try b.publish(p, 4);
    try expectAt(reader, &a, 0, null);
    try expectAt(reader, &b, 0, 4);
    p.close();
    try t.expectEqual(@as(usize, 0), try r.count());
    try a.verify(&l);
    try expectAt(reader, &b, 0, null);
    try reader.refresh();
    try t.expectEqual(@as(usize, 0), reader.peers.items.len);
}

test "shm prefix: a folder others may open, a link and a plain file are refused" {
    if (comptime builtin.os.tag == .windows) return error.SkipZigTest;
    var r = try Rig.open();
    defer r.close();
    try t.expectEqual(@as(c_int, 0), c.mkdir(r.root, 0o755));
    try t.expectEqual(@as(c_int, 0), c.chmod(r.root, 0o755));
    try t.expectError(error.SharedNotPrivate, r.publisher(16));
    try t.expectError(error.SharedNotPrivate, r.reader());
    try t.expectEqual(@as(c_int, 0), c.chmod(r.root, 0o700));
    const p = try r.publisher(16);
    defer p.close();
    const link = try std.fmt.allocPrintSentinel(t.allocator, "{s}-link", .{r.root}, 0);
    defer t.allocator.free(link);
    try t.expectEqual(@as(c_int, 0), c.symlink(r.root, link));
    try t.expectError(error.SharedFolder, shm.Reader.open(t.allocator, link, shape));
    try t.expectError(error.SharedFolder, shm.Reader.open(t.allocator, "/dev/null", shape));
}

/// A second process that shows one cut, says so on `ready`, and then lives until it is killed.
fn publishAndWait(root: [:0]const u8, ready: c_int) noreturn {
    const p = shm.Publisher.open(std.heap.page_allocator, root, shape, .{ .cap = 16 * unit, .slots = 64 }) catch std.c._exit(2);
    var prompt = Prompt.of("abcdefgh");
    prompt.publish(p, 8) catch std.c._exit(3);
    _ = std.c.write(ready, "p", 1);
    while (true) _ = std.c.nanosleep(&.{ .sec = 1, .nsec = 0 }, null);
}

test "shm prefix: another process's cut is read while it lives and once it is killed, until the next publisher sweeps" {
    if (comptime builtin.os.tag == .windows) return error.SkipZigTest;
    var r = try Rig.open();
    defer r.close();
    var fds: [2]c_int = undefined;
    if (std.c.pipe(&fds) != 0) return error.Pipe;
    defer _ = std.c.close(fds[0]);
    const pid = std.c.fork();
    if (pid < 0) return error.ForkFailed;
    if (pid == 0) publishAndWait(r.root, fds[1]);
    _ = std.c.close(fds[1]);
    var living = true;
    defer if (living) {
        _ = std.c.kill(pid, .KILL);
        _ = std.c.waitpid(pid, null, 0);
    };
    var byte: [1]u8 = undefined;
    if (std.c.read(fds[0], &byte, 1) != 1) return error.ChildDidNotPublish;
    const reader = try r.reader();
    defer reader.close();
    var prompt = Prompt.of("abcdefgh");
    try expectAt(reader, &prompt, 0, 8);
    const second = try r.publisher(16); // the child lives, so its index and its extent stay
    defer second.close();
    try t.expectEqual(@as(usize, 3), try r.count());
    _ = std.c.kill(pid, .KILL);
    _ = std.c.waitpid(pid, null, 0);
    living = false;
    try expectAt(reader, &prompt, 0, 8);
    const third = try r.publisher(16);
    defer third.close();
    try t.expectEqual(@as(usize, 2), try r.count());
    try expectAt(reader, &prompt, 0, null);
    try reader.refresh();
    try t.expectEqual(@as(usize, 2), reader.peers.items.len);
}

test "shm prefix: a cut that fits neither the budget nor the index leaves no file, slot or byte behind" {
    var r = try Rig.open();
    defer r.close();
    const p = try r.publisher(4);
    defer p.close();
    var prompt = Prompt.of("abcdefgh");
    try t.expectError(error.SharedBudget, p.draft(4 * unit + 1));
    try t.expectError(error.SharedBudget, prompt.publish(p, 8)); // a header, two pages, a blob and a record: five units
    try t.expectEqual(@as(u64, 0), p.held);
    try t.expectEqual(@as(usize, 1), try r.count());
    try prompt.publish(p, 4);
    const q = try r.publisher(16);
    defer q.close();
    for (q.slots) |*s| s.kind = abi.page;
    try t.expectError(error.SharedIndexFull, prompt.publish(q, 8));
    try t.expectEqual(@as(u64, 0), q.held);
    try t.expectEqual(@as(usize, 3), try r.count());
    // Room for the pages, but not for the cut after them: the pages leave again.
    for (prompt.names[0..2]) |*name| q.slots[abi.home(name, 64)].kind = abi.free;
    try t.expectError(error.SharedIndexFull, prompt.publish(q, 8));
    for (prompt.names[0..2]) |*name| try t.expect(!q.has(name));
    for (q.slots) |*s| s.kind = abi.free;
    try prompt.publish(q, 8);
    const reader = try r.reader();
    defer reader.close();
    try expectAt(reader, &prompt, 0, 8);
}

test "shm prefix: whichever single allocation fails, a publish changes nothing and a lookup leaks nothing" {
    var r = try Rig.open();
    defer r.close();
    var failing = t.FailingAllocator.init(t.allocator, .{});
    const p = try shm.Publisher.open(failing.allocator(), r.root, shape, .{ .cap = 16 * unit, .slots = 64 });
    defer p.close();
    const reader = try shm.Reader.open(failing.allocator(), r.root, shape);
    defer reader.close();
    try reader.refresh();
    var prompt = Prompt.of("abcdefghijkl");
    try prompt.publish(p, 4);
    const held = p.held;
    const never = std.math.maxInt(usize);
    var n: usize = 0;
    while (true) : (n += 1) {
        failing.fail_index = failing.alloc_index + n;
        const got = prompt.publish(p, 12);
        failing.fail_index = never;
        if (got) |_| break else |err| try t.expect(err == error.OutOfMemory);
        try t.expectEqual(held, p.held);
        try t.expectEqual(@as(usize, 2), try r.count());
        try expectAt(reader, &prompt, 0, 4);
    }
    try t.expect(n >= 5);
    n = 0;
    while (true) : (n += 1) {
        failing.fail_index = failing.alloc_index + n;
        const got = reader.find(prompt.path(), 0);
        failing.fail_index = never;
        var l = (got catch continue).?;
        defer l.release();
        try prompt.verify(&l);
        break;
    }
    try t.expect(n >= 3);
    p.clear(); // no publish that failed still refers to an extent
    try t.expectEqual(@as(u64, 0), p.held);
}

const texts = [_][]const u8{ "aaaabbbb", "aaaacccc", "ddddeeee", "ffffgggg", "ffffhhhh" };

/// Publishes five prompts over and over into a segment with room for few of them.
const Churn = struct {
    p: *shm.Publisher,
    stop: std.atomic.Value(bool) = .init(false),
    failed: ?anyerror = null,

    fn run(x: *Churn) void {
        var i: usize = 0;
        while (!x.stop.load(.monotonic)) : (i += 1) {
            var prompt = Prompt.of(texts[i % texts.len]);
            for ([_]u32{ 4, 8 }) |at| {
                if (x.p.has(&Prompt.cut(&prompt, at).?)) continue;
                prompt.publish(x.p, at) catch |err| {
                    x.failed = err;
                    return;
                };
            }
        }
    }
};

test "shm prefix: a reader racing a publisher that evicts all the time gets whole cuts or none" {
    if (builtin.single_threaded) return error.SkipZigTest;
    var r = try Rig.open();
    defer r.close();
    const p = try r.publisher(12);
    defer p.close();
    const reader = try r.reader();
    defer reader.close();
    var churn: Churn = .{ .p = p };
    const writer = try std.Thread.spawn(.{}, Churn.run, .{&churn});
    const raced = race(reader);
    churn.stop.store(true, .monotonic);
    writer.join();
    try raced;
    try t.expectEqual(@as(?anyerror, null), churn.failed);
    try t.expect(p.evicted > 0);
    try t.expectEqual(@as(u64, 0), reader.counts.damaged);
}

fn race(reader: *shm.Reader) !void {
    var i: usize = 0;
    while (reader.counts.leases < 200) : (i += 1) {
        if (i > 1_000_000) return error.NothingToRead;
        var prompt = Prompt.of(texts[i % texts.len]);
        var l = (try reader.find(prompt.path(), 0)) orelse continue;
        defer l.release();
        try prompt.verify(&l);
    }
}
