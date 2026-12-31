//! The CUDA build's --device family and the GPU engine's --tp, --mtp, --checkpoint-slots and --policy flags.
const std = @import("std");
const api = @import("engine_api");
const cli = @import("cli.zig");
const sys = @import("sys");
const auth = sys.rank_auth;

const Args = cli.Args;
const Usage = cli.Usage;
const fail = cli.fail;
const int = cli.int;
const float = cli.float;
const gib = cli.gib;

pub const flags = [_]cli.Flag{ .{ .name = "--rank-secret", .path = true, .native = cli.served("--tp") }, .{ .name = "--auto-serve-tuner", .native = true }, .{ .name = "--autotune-serve", .kind = .store_true, .native = true }, .{ .name = "--encrypt-link", .kind = .store_true, .native = cli.served("--tp") } };

/// The CUDA build's --device, --segments and --precision; false for any other flag.
pub fn cudaFlag(a: Allocator, out: *Args, name: []const u8, v: []const u8, u: *Usage) error{ Usage, OutOfMemory }!bool {
    if (std.mem.eql(u8, name, "--precision")) {
        out.precision = std.meta.stringToEnum(api.Precision, v) orelse return fail(u, a, "argument --precision: checkpoint or full: '{s}'", .{v});
    } else if (std.mem.eql(u8, name, "--loop-adapter")) {
        out.loop_adapter = v;
    } else if (std.mem.eql(u8, name, "--loop-passes")) {
        out.loop_passes = std.math.cast(u32, try int(u, a, name, v)) orelse return fail(u, a, "argument --loop-passes: a count from 1: '{s}'", .{v});
        if (out.loop_passes.? < 1 or out.loop_passes.? > 8) return fail(u, a, "argument --loop-passes: a count from 1 to 8: '{s}'", .{v});
    } else if (std.mem.eql(u8, name, "--loop-cd-ref")) {
        out.loop_cd_ref_first = if (std.mem.eql(u8, v, "first")) true else if (std.mem.eql(u8, v, "prev")) false else return fail(u, a, "argument --loop-cd-ref: prev or first: '{s}'", .{v});
    } else if (std.mem.eql(u8, name, "--loop-cd-omega")) {
        const w: f32 = @floatCast(try float(u, a, name, v));
        if (!std.math.isFinite(w)) return fail(u, a, "argument --loop-cd-omega: a finite weight (0: off): '{s}'", .{v});
        out.loop_cd_omega = w;
    } else if (std.mem.eql(u8, name, "--device")) {
        out.device = std.math.cast(u32, try int(u, a, name, v)) orelse return fail(u, a, "argument --device: a GPU ordinal from 0: '{s}'", .{v});
    } else if (std.mem.eql(u8, name, "--rope-yarn")) out.rope_yarn = try float(u, a, name, v) else if (std.mem.eql(u8, name, "--loops")) out.loops = std.math.cast(u32, try int(u, a, name, v)) orelse return fail(u, a, "argument --loops: a count from 1: '{s}'", .{v}) else if (std.mem.eql(u8, name, "--segments")) {
        const n = try int(u, a, name, v);
        out.segments = if (n >= 1) @intCast(@min(n, std.math.maxInt(u32))) else return fail(u, a, "argument --segments: a count from 1: '{s}'", .{v});
    } else return false;
    return true;
}

/// A rank names one of the `tp` processes; without --tp a CUDA family's world alias may set `tp`, checked there.
pub fn ranks(u: *Usage, a: Allocator, out: Args) error{ Usage, OutOfMemory }!void {
    if (out.tp_given and out.rank >= out.tp) return fail(u, a, "argument --rank: {d} is not below --tp {d}", .{ out.rank, out.tp });
}

/// The GPU engine's tensor-parallel, MTP, kept-entry and policy flags; false for any other flag.
pub fn gpuFlag(a: Allocator, out: *Args, name: []const u8, v: []const u8, u: *Usage) error{ Usage, OutOfMemory }!bool {
    const is = struct {
        fn f(x: []const u8, y: []const u8) bool {
            return std.mem.eql(u8, x, y);
        }
    }.f;
    if (is(name, "--auto-serve-tuner")) {
        out.auto_serve_tuner = std.meta.stringToEnum(api.AutoServeMode, v) orelse
            return fail(u, a, "argument --auto-serve-tuner: expected off, shadow or canary: '{s}'", .{v});
    } else if (is(name, "--autotune-serve")) {
        out.auto_serve_tuner = .canary;
    } else if (is(name, "--tp")) {
        const n = try int(u, a, name, v);
        if (n < 1 or n > 64) return fail(u, a, "argument --tp: a world from 1 to 64: '{s}'", .{v});
        out.tp = @intCast(n);
        out.tp_given = true;
    } else if (is(name, "--pp")) {
        const n = try int(u, a, name, v);
        if (n < 1 or n > 64) return fail(u, a, "argument --pp: a stage count from 1 to 64: '{s}'", .{v});
        if (n > 1) return fail(u, a, "argument --pp: pipeline stages are not served yet (#2005); serve with --pp 1", .{});
    } else if (is(name, "--rank")) {
        out.rank = std.math.cast(u32, try int(u, a, name, v)) orelse return fail(u, a, "argument --rank: a rank from 0: '{s}'", .{v});
        out.rank_given = true;
    } else if (is(name, "--master")) out.master = v else if (is(name, "--master-port")) {
        const p = try int(u, a, name, v);
        if (p < 0 or p > 65535) return fail(u, a, "argument --master-port: invalid port: '{s}'", .{v});
        out.master_port = @intCast(p);
    } else if (is(name, "--rank-secret")) {
        // every rank link reads its key from TF_RANK_SECRET_FILE (sys.rank_auth): the flag names that file
        const path = try a.dupeSentinel(u8, v, 0);
        _ = auth.Secret.fromFile(path) catch |e| return fail(u, a, "argument --rank-secret: {s}: '{s}'", .{ auth.explain(e) orelse @errorName(e), v });
        if (sys.env.setenv(auth.env_name, path, 1) != 0) return fail(u, a, "argument --rank-secret: the environment could not be set", .{});
        out.rank_secret = true;
    } else if (is(name, "--encrypt-link")) {
        out.encrypt_link = true;
    } else if (is(name, "--embedding-residency")) {
        out.embedding_residency = std.meta.stringToEnum(api.EmbeddingResidency, v) orelse return fail(u, a, "argument --embedding-residency: auto, device, or host: '{s}'", .{v});
    } else if (is(name, "--mtp-drafts")) {
        const n = try int(u, a, name, v);
        if (n < 0 or n > 64) return fail(u, a, "argument --mtp-drafts: a count from 0 to 64: '{s}'", .{v});
        out.mtp_drafts = @intCast(n);
    } else if (is(name, "--mtp-confidence")) {
        const c = try float(u, a, name, v);
        if (!(c >= 0 and c <= 1)) return fail(u, a, "argument --mtp-confidence: a probability in [0, 1]: '{s}'", .{v});
        out.mtp_confidence = c;
    } else if (is(name, "--checkpoint-slots")) {
        const n = try int(u, a, name, v);
        if (n < 0) return fail(u, a, "argument --checkpoint-slots: a count from 0: '{s}'", .{v});
        out.checkpoint_slots = n;
    } else if (is(name, "--spill-gib")) out.spill_gib = try gib(u, a, name, v) else if (is(name, "--policy")) {
        if (std.mem.indexOfScalar(u8, v, '=') == null) return fail(u, a, "argument --policy: expected key=value: '{s}'", .{v});
        out.policy = if (out.policy.len == 0) v else try std.fmt.allocPrint(a, "{s},{s}", .{ out.policy, v });
    } else return false;
    return true;
}

const Allocator = std.mem.Allocator;

test "--tp takes 1 to 64 and marks itself given; --pp takes 1 until stages serve; --rank marks itself given" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var u: Usage = .{};
    var args: Args = .{};
    try std.testing.expect(!args.tp_given and !args.rank_given);
    try std.testing.expect(try gpuFlag(a, &args, "--tp", "3", &u));
    try std.testing.expectEqual(@as(u32, 3), args.tp);
    try std.testing.expect(args.tp_given and !args.rank_given);
    try std.testing.expect(try gpuFlag(a, &args, "--rank", "2", &u));
    try std.testing.expect(args.rank_given);
    try ranks(&u, a, args);
    // --rank without --tp waits for the family's world (TF_GLM_WORLD=3 TF_GLM_RANK=2 with --rank 2)
    try ranks(&u, a, .{ .rank = 2, .rank_given = true });
    try std.testing.expectError(error.Usage, ranks(&u, a, .{ .tp = 2, .tp_given = true, .rank = 2, .rank_given = true }));
    try std.testing.expect(try gpuFlag(a, &args, "--tp", "64", &u));
    try std.testing.expect(try gpuFlag(a, &args, "--pp", "1", &u));
    for ([_][2][]const u8{ .{ "--tp", "0" }, .{ "--tp", "65" }, .{ "--pp", "0" }, .{ "--pp", "2" }, .{ "--pp", "65" } }) |g|
        try std.testing.expectError(error.Usage, gpuFlag(a, &args, g[0], g[1], &u));
    const o = try cli.request(a, "d", "t", args);
    try std.testing.expect(o.given.tp and o.given.rank);
    try std.testing.expect(!(try cli.request(a, "d", "t", .{})).given.tp);
}

test "security: --rank-secret takes only a key file its owner alone can read, and names it for every rank link" {
    if (sys.windows) return error.SkipZigTest; // refusal by mode bits
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const c = std.c;
    const path = try std.fmt.allocPrintSentinel(a, "/tmp/tf-rank-secret-flag-{d}", .{c.getpid()}, 0);
    defer _ = c.unlink(path);
    defer _ = sys.env.unsetenv(auth.env_name);
    _ = sys.env.unsetenv(auth.env_name);
    var args: Args = .{};
    var u: Usage = .{};
    for ([_]c.mode_t{ 0o644, 0o600 }) |mode| {
        _ = c.unlink(path);
        const fd = c.open(path, .{ .ACCMODE = .WRONLY, .CREAT = true, .EXCL = true }, mode);
        try std.testing.expect(fd >= 0);
        _ = c.fchmod(fd, mode);
        _ = c.write(fd, "0123456789abcdef0123456789abcdef0123\n", 37);
        _ = c.close(fd);
        if (mode == 0o600) {
            try std.testing.expect(try gpuFlag(a, &args, "--rank-secret", path, &u));
            try std.testing.expect(args.rank_secret and !args.encrypt_link);
            try std.testing.expect(try gpuFlag(a, &args, "--encrypt-link", "", &u));
            try std.testing.expect(args.encrypt_link);
            try std.testing.expectEqualStrings(path, sys.getenv(auth.env_name).?);
            try std.testing.expect((try auth.Secret.fromEnv()).keyed);
        } else {
            try std.testing.expectError(error.Usage, gpuFlag(a, &args, "--rank-secret", path, &u));
            try std.testing.expect(std.mem.indexOf(u8, u.message, "chmod 600") != null);
            try std.testing.expect(sys.getenv(auth.env_name) == null);
        }
    }
    try std.testing.expectError(error.Usage, gpuFlag(a, &args, "--rank-secret", "/nonexistent/rank-secret", &u));
}

test "--embedding-residency accepts only auto, device, or host and reaches the native request" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var u: Usage = .{};
    var args: Args = .{};
    try std.testing.expect(try gpuFlag(a, &args, "--embedding-residency", "host", &u));
    try std.testing.expectEqual(@as(?api.EmbeddingResidency, .host), args.embedding_residency);
    try std.testing.expectError(error.Usage, gpuFlag(a, &args, "--embedding-residency", "pinned", &u));
    const request = try cli.request(a, "d", "qwen3_5", args);
    try std.testing.expectEqual(@as(?api.EmbeddingResidency, .host), request.embedding_residency);
}

test "EXLR8 variant reaches the native request without changing the default" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var u: Usage = .{};
    const before = try cli.parse(a, &.{ "m", "--no-update-check" }, &u);
    try std.testing.expect((try cli.request(a, "m", "gemma4", before)).variant == null);
    for ([_][]const u8{ "bit217", "bit245", "bit309" }) |variant| {
        const parsed = try cli.parse(a, &.{ "m", "--variant", variant, "--no-update-check" }, &u);
        const opened = try cli.request(a, "m", "gemma4", parsed);
        try std.testing.expectEqualStrings(variant, opened.variant.?);
    }
}

test "--loop-adapter reaches the native request beside --loops" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var u: Usage = .{};
    var args: Args = .{};
    try std.testing.expect(try cudaFlag(a, &args, "--loops", "3", &u));
    try std.testing.expect(try cudaFlag(a, &args, "--loop-adapter", "/m/ckpt_200.safetensors", &u));
    const request = try cli.request(a, "d", "qwen3_5", args);
    try std.testing.expectEqual(@as(?u32, 3), request.loops);
    try std.testing.expectEqualStrings("/m/ckpt_200.safetensors", request.loop_adapter.?);
}

test "--auto-serve-tuner defaults to off and accepts only off, shadow or canary" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var u: Usage = .{};
    const plain = try cli.parse(a, &.{"m"}, &u);
    try std.testing.expectEqual(api.AutoServeMode.off, plain.auto_serve_tuner);
    var args: Args = .{};
    try std.testing.expect(try gpuFlag(a, &args, "--auto-serve-tuner", "shadow", &u));
    try std.testing.expectEqual(api.AutoServeMode.shadow, args.auto_serve_tuner);
    try std.testing.expect(try gpuFlag(a, &args, "--auto-serve-tuner", "canary", &u));
    try std.testing.expectEqual(api.AutoServeMode.canary, args.auto_serve_tuner);
    try std.testing.expectError(error.Usage, gpuFlag(a, &args, "--auto-serve-tuner", "auto", &u));

    var shorthand: Args = .{};
    try std.testing.expect(try gpuFlag(a, &shorthand, "--autotune-serve", "", &u));
    try std.testing.expectEqual(api.AutoServeMode.canary, shorthand.auto_serve_tuner);
}
