//! NCCL opens only behind the rank key proof: every call that makes a communicator or its id is listed, with why.
const std = @import("std");

/// What makes a communicator or its id: NCCL's own entry points, and the helpers that wrap them.
const Kind = enum { raw, helper };
const Pattern = struct { text: []const u8, kind: Kind };
const patterns = [_]Pattern{
    .{ .text = "ncclGetUniqueId(", .kind = .raw },
    .{ .text = "ncclCommInitRank(", .kind = .raw },
    .{ .text = "ncclCommInitRankConfig(", .kind = .raw },
    .{ .text = "ncclCommInitAll(", .kind = .raw },
    .{ .text = "tp_group.Group.open(", .kind = .helper },
    .{ .text = "startup_log.init(", .kind = .helper },
    .{ .text = "openComm(", .kind = .helper },
    .{ .text = "rccl.uniqueId(", .kind = .helper },
    .{ .text = "nccl.Nccl.init(", .kind = .helper },
    .{ .text = "Collective.init(", .kind = .helper },
    .{ .text = "Collective.initWorld(", .kind = .helper },
};

/// Why a function may make a communicator or its id.
const Why = enum {
    /// the rank key is proven first: TF_RANK_SECRET_FILE through tp_watch.start, a keyed link or the fabric bootstrap
    authenticated,
    /// a wrapper whose callers are listed here themselves; it proves nothing on its own
    helper,
    /// one process, one device (ncclCommInitAll): no network, so no rank to prove
    single_process,
    /// main's multi-rank tools and checks that open NCCL with no key proof: listed so that no new one joins them
    unauthenticated,
};

const Site = struct { path: []const u8, func: []const u8, why: Why };

/// Every function in zig/src and zig/tests that makes a communicator or its id, or calls a helper that does.
const allowed = [_]Site{
    // serving: tp_watch.start (TF_RANK_SECRET_FILE) at cuda_start.open, then rank 0's id over the proven lines
    .{ .path = "zig/src/families/glm/cuda_native.zig", .func = "openRank", .why = .authenticated },
    .{ .path = "zig/src/families/minimax_m3/cuda_native.zig", .func = "openRank", .why = .authenticated },
    // NemoChonk TP=2: inner runs tp_watch.start (TF_RANK_SECRET_FILE) + tp_watch.ready before openTransport
    .{ .path = "zig/src/families/nemochonk/cuda/serve_engine.zig", .func = "getUniqueId", .why = .authenticated },
    .{ .path = "zig/src/families/nemochonk/cuda/serve_engine.zig", .func = "commInit", .why = .authenticated },
    // serving: tp_watch.start, then tp_group.Group.open
    .{ .path = "zig/src/families/nemotron/cuda_engine.zig", .func = "init", .why = .authenticated },
    .{ .path = "zig/src/families/nemotron/cuda_worker.zig", .func = "serve", .why = .authenticated },
    // Ripple TP2: tp2_native.open and the TP2 device test run tp_watch.start before Model.load opens the group
    .{ .path = "zig/src/families/ricursive/tp2_forward.zig", .func = "load", .why = .authenticated },
    // Ling TP2: native.openRank and the Ling TP2 checks run tp_watch.start before tp.group sends or takes the id
    .{ .path = "zig/src/families/ling/tp.zig", .func = "group", .why = .authenticated },
    // Muse-Glimmer TP2: cuda_native.open runs tp_watch.start before cuda_tp_ranks.group sends or takes the id
    .{ .path = "zig/src/families/muse_glimmer/cuda_tp_ranks.zig", .func = "group", .why = .authenticated },
    // the fabric's Bootstrap proves the key on every connection; the id is broadcast over it
    .{ .path = "zig/src/fabric/tp/tp.zig", .func = "open", .why = .authenticated },
    // Flash Next's ranks (TP=2/4): TF_RANK_SECRET_FILE's key opens every wire.Peers link, the id is sent over them
    .{ .path = "zig/src/families/flashnext/cuda_rank_engine.zig", .func = "initWorld", .why = .authenticated },
    // HIP: link_mod.Link.open with TF_RANK_SECRET_FILE's key, then RCCL's id
    .{ .path = "zig/src/hip/comm/group.zig", .func = "join", .why = .authenticated },
    // GLM's check tools: cuda_rank_meet.meet runs tp_watch.start (TF_RANK_SECRET_FILE) before its opener reaches NCCL
    .{ .path = "zig/src/families/glm/cuda_rank_meet.zig", .func = "open", .why = .authenticated },
    // the CUDA runner's Flash Next rank check: a wire.Link with the public .none key, which rank_auth keeps on one host
    .{ .path = "zig/tests/cuda/flashnext_rank_tests.zig", .func = "run", .why = .authenticated },
    // the CUDA runner's ERNIE 5.5 pair: tp_watch.start (TF_RANK_SECRET_FILE), then rank 0's id over the proven line
    .{ .path = "zig/tests/cuda/ernie5_5_tp.zig", .func = "communicator", .why = .authenticated },
    // wrappers: each caller is listed above or below
    .{ .path = "zig/src/cuda/startup_log.zig", .func = "initWith", .why = .helper },
    .{ .path = "zig/src/cuda/tp_group.zig", .func = "open", .why = .helper },
    .{ .path = "zig/src/families/flashnext/cuda_collective.zig", .func = "initWorld", .why = .helper },
    .{ .path = "zig/src/fabric/tp/nccl.zig", .func = "init", .why = .helper },
    .{ .path = "zig/src/hip/comm/rccl.zig", .func = "uniqueId", .why = .helper },
    .{ .path = "zig/src/hip/comm/rccl.zig", .func = "init", .why = .helper },
    .{ .path = "zig/tests/cuda/glm_lanes_tests.zig", .func = "openComm", .why = .helper },
    .{ .path = "zig/tests/cuda/glm_mtp_shared_tests.zig", .func = "openComm", .why = .helper },
    // one device in one process (and fake-callback openComm setup unit test)
    .{ .path = "zig/tests/cuda/libs_tests.zig", .func = "nccl", .why = .single_process },
    .{ .path = "zig/tests/cuda/glm_shared_starts_tests.zig", .func = "sharedCheck", .why = .single_process },
    .{ .path = "zig/tests/cuda/glm_twin_tests.zig", .func = "one", .why = .single_process },
    .{ .path = "zig/tests/cuda/glm_loop_tests.zig", .func = "imagesRun", .why = .single_process },
    .{ .path = "zig/tests/cuda/glm_lanes_tests.zig", .func = "init", .why = .single_process },
    // main's multi-rank tools and runner checks with no key proof (an id file, a TCP id or NCCL_COMM_ID alone)
    .{ .path = "zig/src/families/minimax_m3/cuda_dump_main.zig", .func = "everyRow", .why = .unauthenticated },
    .{ .path = "zig/tests/cuda/exl3_tp2_tests.zig", .func = "run", .why = .unauthenticated },
    .{ .path = "zig/tests/cuda/libs_tests.zig", .func = "ncclPair", .why = .unauthenticated },
    .{ .path = "zig/tests/cuda/rank_scatter_tests.zig", .func = "comm", .why = .unauthenticated }, // one rank: InitAll
    .{ .path = "zig/tests/cuda/roce_gather_tests.zig", .func = "run", .why = .unauthenticated },
    .{ .path = "zig/tests/cuda/roce_gather_overlap.zig", .func = "run", .why = .unauthenticated },
    .{ .path = "zig/tests/cuda/glm_lanes_tests.zig", .func = "coverCheck", .why = .unauthenticated },
    .{ .path = "zig/tests/cuda/glm_lanes_tests.zig", .func = "concurrentCheck", .why = .unauthenticated },
    .{ .path = "zig/tests/cuda/glm_lanes_tests.zig", .func = "sharedCheck", .why = .unauthenticated },
    .{ .path = "zig/tests/cuda/glm_keep_seqs_tests.zig", .func = "keepSeqsCheck", .why = .unauthenticated },
    .{ .path = "zig/tests/cuda/glm_paged_tests.zig", .func = "pagedCheck", .why = .unauthenticated },
    .{ .path = "zig/tests/cuda/glm_solo_tests.zig", .func = "soloCheck", .why = .unauthenticated },
    .{ .path = "zig/tests/cuda/glm_tap_tests.zig", .func = "tapSplitCheck", .why = .unauthenticated },
    .{ .path = "zig/tests/cuda/glm_pair_tests.zig", .func = "pairCheck", .why = .unauthenticated },
    .{ .path = "zig/tests/cuda/glm_split_tests.zig", .func = "splitCheck", .why = .unauthenticated },
    .{ .path = "zig/tests/cuda/glm_cap_tests.zig", .func = "capCheck", .why = .unauthenticated },
    .{ .path = "zig/tests/cuda/glm_loop_tests.zig", .func = "run", .why = .unauthenticated },
    .{ .path = "zig/tests/cuda/glm_loop_tests.zig", .func = "resumeRun", .why = .unauthenticated }, // an id file
    .{ .path = "zig/tests/cuda/glm_kv_ranks_tests.zig", .func = "one", .why = .unauthenticated },
    .{ .path = "zig/tests/cuda/glm_multifill_check.zig", .func = "multifillCheck", .why = .unauthenticated },
    .{ .path = "zig/tests/cuda/glm_mtp_shared_tests.zig", .func = "run", .why = .unauthenticated },
};

const Found = struct { path: []const u8, func: []const u8, line: usize, text: []const u8 };

/// The function or test a line sits in: the nearest `fn name(` or `test "..."` above it.
fn enclosing(lines: []const []const u8, at: usize) []const u8 {
    var i = at + 1;
    while (i > 0) {
        i -= 1;
        const l = std.mem.trimStart(u8, lines[i], " ");
        for ([_][]const u8{ "pub fn ", "fn ", "pub inline fn ", "inline fn ", "export fn ", "pub export fn " }) |p| {
            if (std.mem.startsWith(u8, l, p)) {
                const rest = l[p.len..];
                return rest[0 .. std.mem.indexOfScalar(u8, rest, '(') orelse rest.len];
            }
        }
        if (std.mem.startsWith(u8, l, "test \"")) return l[0 .. std.mem.indexOfScalarPos(u8, l, 6, '"') orelse l.len];
    }
    return "(file scope)";
}

fn ident(c: u8) bool {
    return std.ascii.isAlphanumeric(c) or c == '_';
}

/// Each call in `src` (comments dropped) of a pattern, by its enclosing function; a definition is not a call.
fn scan(a: std.mem.Allocator, path: []const u8, src: []const u8, out: *std.ArrayList(Found)) !void {
    var lines: std.ArrayList([]const u8) = .empty;
    var it = std.mem.splitScalar(u8, src, '\n');
    while (it.next()) |l| try lines.append(a, l);
    for (lines.items, 0..) |raw, n| {
        const trimmed = std.mem.trimStart(u8, raw, " ");
        if (std.mem.startsWith(u8, trimmed, "//")) continue;
        const code = raw[0 .. std.mem.indexOf(u8, raw, "//") orelse raw.len];
        for (patterns) |p| {
            var at: usize = 0;
            while (std.mem.indexOfPos(u8, code, at, p.text)) |hit| : (at = hit + p.text.len) {
                if (hit > 0 and ident(code[hit - 1])) continue; // another name ending in this one
                if (hit >= 3 and std.mem.eql(u8, code[hit - 3 .. hit], "fn ")) continue; // its definition
                try out.append(a, .{ .path = path, .func = enclosing(lines.items, n), .line = n + 1, .text = p.text });
            }
        }
    }
}

fn listed(path: []const u8, func: []const u8) bool {
    for (allowed) |s| if (std.mem.eql(u8, s.path, path) and std.mem.eql(u8, s.func, func)) return true;
    return false;
}

test "NCCL auth: every communicator and id is made behind the rank key proof, or listed with why" {
    const io = std.testing.io;
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var found: std.ArrayList(Found) = .empty;
    var files: usize = 0;
    for ([_][]const u8{ "zig/src", "zig/tests" }) |root| {
        var dir = try std.Io.Dir.cwd().openDir(io, root, .{ .iterate = true });
        defer dir.close(io);
        var walker = try dir.walk(a);
        defer walker.deinit();
        while (try walker.next(io)) |e| {
            if (e.kind != .file or !std.mem.endsWith(u8, e.basename, ".zig")) continue;
            const path = try std.fmt.allocPrint(a, "{s}/{s}", .{ root, try std.mem.replaceOwned(u8, a, e.path, "\\", "/") });
            try scan(a, path, try e.dir.readFileAlloc(io, e.basename, a, .limited(16 << 20)), &found);
            files += 1;
        }
    }
    try std.testing.expect(files > 1000);
    var bad: usize = 0;
    for (found.items) |f| if (!listed(f.path, f.func)) {
        bad += 1;
        std.debug.print("{s}:{d}: {s} in {s} is not listed: open NCCL through the authenticated rank opener " ++
            "(tp_watch.start before any communicator), or list it in zig/nccl_auth_host.zig with why\n", .{ f.path, f.line, f.text, f.func });
    };
    // a listed site that no longer calls anything is stale: the list stays exactly main's
    for (allowed) |s| {
        var hit = false;
        for (found.items) |f| hit = hit or (std.mem.eql(u8, s.path, f.path) and std.mem.eql(u8, s.func, f.func));
        if (!hit) {
            bad += 1;
            std.debug.print("{s}: {s} is listed but makes no communicator now: drop it from zig/nccl_auth_host.zig\n", .{ s.path, s.func });
        }
    }
    try std.testing.expectEqual(@as(usize, 0), bad);
}

test "NCCL auth control: a planted direct call is flagged, and comments, names and definitions are not" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const planted =
        \\pub fn openComm(lib: *Lib) !Comm { // a helper's own definition is no call
        \\    // ncclCommInitRank(&comm, 2, id, 0) in a comment is no call
        \\    _ = lib.check(lib.api.myncclGetUniqueId(&id), "ncclGetUniqueId");
        \\}
        \\fn rogue(lib: *Lib) !Comm {
        \\    try lib.check(lib.api.ncclGetUniqueId(&id), "ncclGetUniqueId");
        \\    try lib.check(lib.api.ncclCommInitRank(&comm, 2, id, rank), "ncclCommInitRank");
        \\    return openComm(lib);
        \\}
    ;
    var found: std.ArrayList(Found) = .empty;
    try scan(a, "zig/src/planted.zig", planted, &found);
    try std.testing.expectEqual(@as(usize, 3), found.items.len);
    for (found.items, [_][]const u8{ "ncclGetUniqueId(", "ncclCommInitRank(", "openComm(" }, [_]usize{ 6, 7, 8 }) |f, text, line| {
        try std.testing.expectEqualStrings("rogue", f.func);
        try std.testing.expectEqualStrings(text, f.text);
        try std.testing.expectEqual(line, f.line);
        try std.testing.expect(!listed(f.path, f.func)); // unlisted: the guard above fails on it
    }
}
