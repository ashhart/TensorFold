//! Fixed-input Metal replay for TensorFold issue #7371: https://github.com/ashhart/TensorFold/issues/7371

// Usage: zig build test-qwen4-ple-replay -Dcpu=apple_m1 -- /absolute/path/to/Fixture
const std = @import("std");
const M = @import("metal");
const F = @import("qwen4").family;
const Kernels = F.metal_ple.Kernels(M);
const hidden = 2048;
const streams = 4;
const width = hidden * streams;
const guard = 32;
const payload_bytes = width * 2;
const kv_bytes = (width + hidden) * 2;
const scale_bytes = width * 4;
const buffer_bytes = guard + payload_bytes + guard;
const guard_byte: u8 = 0xa5;
const manifest_sha = "b85178253f7e53a8341676af647d6ddedfdd7cbf52bf348f2da673e0f61e1618";

const StepExpect = struct { gated: []const u8, normed: []const u8 };
const expected = [2]StepExpect{
    .{
        .gated = "d83f0e6d45a6c452baa97a51f81017f991e3d1bd691ee847099c09a9696b61b6",
        .normed = "e7d4f2cab1f82646796d8394f7f901b18ba57f127bbed9870b8fdb78336699ba",
    },
    .{
        .gated = "7dab4abcdfa69c57baa60c9b64ba5236ae24f6d3d29dacb1d3855f96c820f75b",
        .normed = "05e4e07999fbecbe4699d7895f219f297282bb9bf6400b39d5625fb928dd69bc",
    },
};

const fixed_files = [_]struct { name: []const u8, len: usize }{
    .{ .name = "projections-0.bin", .len = kv_bytes },
    .{ .name = "hidden-0.bin", .len = payload_bytes },
    .{ .name = "key_norm.bin", .len = scale_bytes },
    .{ .name = "query_norm.bin", .len = scale_bytes },
    .{ .name = "conv_norm.bin", .len = scale_bytes },
    .{ .name = "gated-0.bin", .len = payload_bytes },
    .{ .name = "normed-0.bin", .len = payload_bytes },
    .{ .name = "projections-1.bin", .len = kv_bytes },
    .{ .name = "hidden-1.bin", .len = payload_bytes },
    .{ .name = "gated-1.bin", .len = payload_bytes },
    .{ .name = "normed-1.bin", .len = payload_bytes },
};

const Fixture = struct {
    projections: [2][]u8,
    hidden_in: [2][]u8,
    key_norm: []u8,
    query_norm: []u8,
    conv_norm: []u8,
    gated: [2][]u8,
    normed: [2][]u8,
};

fn validateManifest(root: std.json.ObjectMap) !void {
    const engine = root.get("engine") orelse return error.ManifestIdentity;
    if (engine != .string or !std.mem.eql(u8, engine.string, "498b8e12b8285f139c9a72f851720b0935682284")) return error.ManifestIdentity;
    const rev = root.get("modelRevision") orelse return error.ManifestIdentity;
    if (rev != .string or !std.mem.eql(u8, rev.string, "7d83fac3c8f038eebf69d6373e332853fb5001a7")) return error.ManifestIdentity;
    const h = root.get("hidden") orelse return error.ManifestGeometry;
    if (h != .integer or h.integer != hidden) return error.ManifestGeometry;
    const s = root.get("streams") orelse return error.ManifestGeometry;
    if (s != .integer or s.integer != streams) return error.ManifestGeometry;
    const ev = root.get("epsilon") orelse return error.ManifestGeometry;
    const eps: f64 = switch (ev) {
        .float => |x| x,
        .integer => |x| @floatFromInt(x),
        else => return error.ManifestGeometry,
    };
    if (eps != 1e-6) return error.ManifestGeometry;
}

fn loadFixture(dir: std.Io.Dir, io: std.Io, a: std.mem.Allocator) !Fixture {
    const manifest = try dir.readFileAlloc(io, "manifest.json", a, .limited(1 << 20));
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(manifest, &digest, .{});
    const manifest_hex = std.fmt.bytesToHex(digest, .lower);
    if (!std.mem.eql(u8, &manifest_hex, manifest_sha)) return error.ManifestShaMismatch;
    const parsed = try std.json.parseFromSlice(std.json.Value, a, manifest, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.InvalidManifest;
    const root = parsed.value.object;
    try validateManifest(root);
    const files_val = root.get("files") orelse return error.InvalidManifest;
    if (files_val != .object) return error.InvalidManifest;
    const files = files_val.object;
    var bytes: [fixed_files.len][]u8 = undefined;
    for (fixed_files, 0..) |spec, i| {
        const entry = files.get(spec.name) orelse return error.ManifestMissingFile;
        if (entry != .string) return error.ManifestInvalidFile;
        const data = try dir.readFileAlloc(io, spec.name, a, .limited(spec.len + 1));
        if (data.len != spec.len) return error.FixtureLength;
        var sha: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(data, &sha, .{});
        const got_hex = std.fmt.bytesToHex(sha, .lower);
        if (!std.mem.eql(u8, &got_hex, entry.string)) return error.FixtureSha256;
        bytes[i] = data;
    }
    return .{
        .projections = .{ bytes[0], bytes[7] },
        .hidden_in = .{ bytes[1], bytes[8] },
        .key_norm = bytes[2],
        .query_norm = bytes[3],
        .conv_norm = bytes[4],
        .gated = .{ bytes[5], bytes[9] },
        .normed = .{ bytes[6], bytes[10] },
    };
}

const GateBuffers = struct {
    kv: M.Buffer,
    h: M.Buffer,
    ks: M.Buffer,
    qs: M.Buffer,
    cs: M.Buffer,
    gated: M.Buffer,
    normed: M.Buffer,

    fn init(device: M.Device, kv: []const u8, h: []const u8, ks: []const u8, qs: []const u8, cs: []const u8) !GateBuffers {
        const kv_buf = try upload(device, kv);
        errdefer kv_buf.deinit();
        const h_buf = try upload(device, h);
        errdefer h_buf.deinit();
        const ks_buf = try upload(device, ks);
        errdefer ks_buf.deinit();
        const qs_buf = try upload(device, qs);
        errdefer qs_buf.deinit();
        const cs_buf = try upload(device, cs);
        errdefer cs_buf.deinit();
        const gated_buf = try guarded(device);
        errdefer gated_buf.deinit();
        const normed_buf = try guarded(device);
        return .{ .kv = kv_buf, .h = h_buf, .ks = ks_buf, .qs = qs_buf, .cs = cs_buf, .gated = gated_buf, .normed = normed_buf };
    }

    fn deinit(self: *GateBuffers) void {
        self.normed.deinit();
        self.gated.deinit();
        self.cs.deinit();
        self.qs.deinit();
        self.ks.deinit();
        self.h.deinit();
        self.kv.deinit();
        self.* = undefined;
    }
};

fn upload(device: M.Device, bytes: []const u8) !M.Buffer {
    const buf = try device.buffer(bytes.len, M.ResourceOptions.shared);
    @memcpy(buf.contents()[0..bytes.len], bytes);
    return buf;
}

fn guarded(device: M.Device) !M.Buffer {
    const buf = try device.buffer(buffer_bytes, M.ResourceOptions.shared);
    @memset(buf.contents()[0..buffer_bytes], guard_byte);
    return buf;
}

fn resetOutputs(b: *const GateBuffers) void {
    @memset(b.gated.contents()[0..buffer_bytes], guard_byte);
    @memset(b.normed.contents()[0..buffer_bytes], guard_byte);
}

fn runGate(commands: *M.CommandSession, pipeline: M.Pipeline, eps: f32, b: *const GateBuffers) !void {
    try commands.begin();
    errdefer commands.discard();
    var e = try commands.encoder();
    e.setPipeline(pipeline);
    for ([_]M.Buffer{ b.kv, b.h, b.ks, b.qs, b.cs }, 0..) |buf, i| e.setBuffer(buf, 0, i);
    e.setBytes(std.mem.asBytes(&eps), 5);
    e.setBuffer(b.gated, guard, 6);
    e.setBuffer(b.normed, guard, 7);
    e.dispatchGroups(M.Size.of(streams, 1, 1), M.Size.of(256, 1, 1));
    try commands.submit();
    try commands.drain();
}

fn wordAt(bytes: []const u8, i: usize) u16 {
    return @as(u16, bytes[i * 2]) | (@as(u16, bytes[i * 2 + 1]) << 8);
}

const Comparison = struct {
    words: usize,
    mismatches: usize,
    first: ?usize,
    got_word: u16,
    want_word: u16,
    sha: [64]u8,
    digest_ok: bool,
    bytes_ok: bool,

    fn accepted(self: Comparison) bool {
        return self.bytes_ok and self.digest_ok;
    }
};

fn compare(got: []const u8, want: []const u8, want_sha: []const u8) Comparison {
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(got, &digest, .{});
    const sha = std.fmt.bytesToHex(digest, .lower);
    const digest_ok = std.mem.eql(u8, &sha, want_sha);
    const shared = @min(got.len, want.len) / 2;
    var mismatches: usize = 0;
    var first: ?usize = null;
    var got_word: u16 = 0;
    var want_word: u16 = 0;
    for (0..shared) |i| {
        const g = wordAt(got, i);
        const w = wordAt(want, i);
        if (g != w) {
            if (first == null) {
                first = i;
                got_word = g;
                want_word = w;
            }
            mismatches += 1;
        }
    }
    mismatches += if (got.len > want.len) (got.len - want.len) / 2 else (want.len - got.len) / 2;
    const bytes_ok = mismatches == 0 and got.len == want.len;
    return .{ .words = got.len / 2, .mismatches = mismatches, .first = first, .got_word = got_word, .want_word = want_word, .sha = sha, .digest_ok = digest_ok, .bytes_ok = bytes_ok };
}

fn printComparison(step: usize, rep: usize, label: []const u8, c: Comparison, want_sha: []const u8) void {
    if (c.first) |i| {
        std.debug.print("PLE_REPLAY step={d} rep={d} {s} words={d} mismatches={d} first={d} got=0x{x:0>4} want=0x{x:0>4} sha256={s} want_sha256={s} digest_ok={} bytes_ok={}\n", .{ step, rep, label, c.words, c.mismatches, i, c.got_word, c.want_word, &c.sha, want_sha, c.digest_ok, c.bytes_ok });
    } else {
        std.debug.print("PLE_REPLAY step={d} rep={d} {s} words={d} mismatches={d} first=none sha256={s} want_sha256={s} digest_ok={} bytes_ok={}\n", .{ step, rep, label, c.words, c.mismatches, &c.sha, want_sha, c.digest_ok, c.bytes_ok });
    }
}

fn guardsIntact(b: *const GateBuffers) bool {
    for ([_]M.Buffer{ b.gated, b.normed }) |buf| {
        const bytes = buf.contents()[0..buffer_bytes];
        for (bytes[0..guard]) |v| if (v != guard_byte) return false;
        for (bytes[guard + payload_bytes ..]) |v| if (v != guard_byte) return false;
    }
    return true;
}

fn inputsUnchanged(b: *const GateBuffers, kv: []const u8, h: []const u8, ks: []const u8, qs: []const u8, cs: []const u8) bool {
    return std.mem.eql(u8, b.kv.contents()[0..kv.len], kv) and
        std.mem.eql(u8, b.h.contents()[0..h.len], h) and
        std.mem.eql(u8, b.ks.contents()[0..ks.len], ks) and
        std.mem.eql(u8, b.qs.contents()[0..qs.len], qs) and
        std.mem.eql(u8, b.cs.contents()[0..cs.len], cs);
}

fn runStep(device: M.Device, commands: *M.CommandSession, pipeline: M.Pipeline, eps: f32, fixture: *const Fixture, step: usize) !bool {
    const kv = fixture.projections[step];
    const h = fixture.hidden_in[step];
    const ks = fixture.key_norm;
    const qs = fixture.query_norm;
    const cs = fixture.conv_norm;
    var bufs = try GateBuffers.init(device, kv, h, ks, qs, cs);
    defer bufs.deinit();
    var ok = true;
    for (0..5) |rep| {
        resetOutputs(&bufs);
        try runGate(commands, pipeline, eps, &bufs);
        const gated: []const u8 = bufs.gated.contents()[guard .. guard + payload_bytes];
        const normed: []const u8 = bufs.normed.contents()[guard .. guard + payload_bytes];
        const guards = guardsIntact(&bufs);
        const inputs = inputsUnchanged(&bufs, kv, h, ks, qs, cs);
        const gated_cmp = compare(gated, fixture.gated[step], expected[step].gated);
        const normed_cmp = compare(normed, fixture.normed[step], expected[step].normed);
        printComparison(step, rep, "GATED", gated_cmp, expected[step].gated);
        printComparison(step, rep, "NORMED", normed_cmp, expected[step].normed);
        if (!guards or !inputs or !gated_cmp.accepted() or !normed_cmp.accepted()) {
            std.debug.print("PLE_REPLAY step={d} rep={d} guards={} inputs_unchanged={} gated_ok={} normed_ok={}\n", .{ step, rep, guards, inputs, gated_cmp.accepted(), normed_cmp.accepted() });
            ok = false;
        }
    }
    if (ok) std.debug.print("PLE_REPLAY step={d} PASS 5 repeats: GATED/NORMED byte and digest equal, guards intact, inputs unchanged\n", .{step});
    return ok;
}

fn checkComparator(a: std.mem.Allocator, fixture: *const Fixture) !bool {
    const flipped = try a.dupe(u8, fixture.gated[0]);
    flipped[0] ^= 1;
    const c = compare(flipped, fixture.gated[0], expected[0].gated);
    printComparison(0, 0, "CONTROL", c, expected[0].gated);
    const ok = !c.accepted() and c.mismatches == 1 and c.first == 0 and !c.digest_ok;
    std.debug.print("PLE_REPLAY control planted_flip mismatches={d} first={d} digest_failed={} comparator_rejected={} ok={}\n", .{ c.mismatches, c.first orelse 0, !c.digest_ok, !c.accepted(), ok });
    return ok;
}

fn isNanWord(bits: u16) bool {
    return (bits & 0x7fff) > 0x7f80;
}

fn checkNanInjection(a: std.mem.Allocator, device: M.Device, commands: *M.CommandSession, pipeline: M.Pipeline, eps: f32, fixture: *const Fixture) !bool {
    const kv_copy = try a.dupe(u8, fixture.projections[0]);
    kv_copy[0] = 0xc0;
    kv_copy[1] = 0x7f;
    var bufs = try GateBuffers.init(device, kv_copy, fixture.hidden_in[0], fixture.key_norm, fixture.query_norm, fixture.conv_norm);
    defer bufs.deinit();
    resetOutputs(&bufs);
    try runGate(commands, pipeline, eps, &bufs);
    const gated: []const u8 = bufs.gated.contents()[guard .. guard + payload_bytes];
    const normed: []const u8 = bufs.normed.contents()[guard .. guard + payload_bytes];
    var gated_nan: usize = 0;
    var normed_nan: usize = 0;
    for (0..hidden) |d| {
        if (isNanWord(wordAt(gated, d))) gated_nan += 1;
        if (isNanWord(wordAt(normed, d))) normed_nan += 1;
    }
    const other_off = hidden * 2;
    const others_gated = std.mem.eql(u8, gated[other_off..], fixture.gated[0][other_off..]);
    const others_normed = std.mem.eql(u8, normed[other_off..], fixture.normed[0][other_off..]);
    const guards = guardsIntact(&bufs);
    const ok = gated_nan == hidden and normed_nan == hidden and others_gated and others_normed and guards;
    std.debug.print("PLE_REPLAY nan_injection stream0_gated_nan={d}/{d} stream0_normed_nan={d}/{d} other_gated_equal={} other_normed_equal={} guards={} ok={}\n", .{ gated_nan, hidden, normed_nan, hidden, others_gated, others_normed, guards, ok });
    return ok;
}

fn fillBf16(buf: []u8, bits: u16) void {
    for (0..buf.len / 2) |i| {
        buf[i * 2] = @intCast(bits & 0xff);
        buf[i * 2 + 1] = @intCast(bits >> 8);
    }
}

fn fillF32(buf: []u8, value: f32) void {
    const bits: u32 = @bitCast(value);
    for (0..buf.len / 4) |i| {
        buf[i * 4] = @intCast(bits & 0xff);
        buf[i * 4 + 1] = @intCast((bits >> 8) & 0xff);
        buf[i * 4 + 2] = @intCast((bits >> 16) & 0xff);
        buf[i * 4 + 3] = @intCast(bits >> 24);
    }
}

fn bf16Value(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

fn checkSigns(a: std.mem.Allocator, device: M.Device, commands: *M.CommandSession, pipeline: M.Pipeline, eps: f32) !bool {
    const kv = try a.alloc(u8, kv_bytes);
    fillBf16(kv, 0x3f80);
    const h = try a.alloc(u8, payload_bytes);
    const h_bits = [_]u16{ 0x3f80, 0xbf80, 0x0000, 0x8000 };
    for (0..width) |i| {
        const bits = h_bits[i / hidden];
        h[i * 2] = @intCast(bits & 0xff);
        h[i * 2 + 1] = @intCast(bits >> 8);
    }
    const ks = try a.alloc(u8, scale_bytes);
    fillF32(ks, 1.0);
    const qs = try a.alloc(u8, scale_bytes);
    fillF32(qs, 1.0);
    const cs = try a.alloc(u8, scale_bytes);
    fillF32(cs, 1.0);
    var bufs = try GateBuffers.init(device, kv, h, ks, qs, cs);
    defer bufs.deinit();
    resetOutputs(&bufs);
    try runGate(commands, pipeline, eps, &bufs);
    const gated: []const u8 = bufs.gated.contents()[guard .. guard + payload_bytes];
    var pos = true;
    var neg = true;
    var zero = true;
    for (0..hidden) |d| {
        const p = bf16Value(wordAt(gated, d));
        const n = bf16Value(wordAt(gated, hidden + d));
        const z0 = wordAt(gated, 2 * hidden + d);
        const z1 = wordAt(gated, 3 * hidden + d);
        if (!(p > 0.5)) pos = false;
        if (!(n < 0.5)) neg = false;
        if (z0 != 0x3f00 or z1 != 0x3f00) zero = false;
    }
    const guards = guardsIntact(&bufs);
    const ok = pos and neg and zero and guards;
    std.debug.print("PLE_REPLAY sign_probe pos_gt_half={} neg_lt_half={} zero_bf16_0.5={} guards={} ok={} words=0x{x:0>4},0x{x:0>4},0x{x:0>4},0x{x:0>4}\n", .{ pos, neg, zero, guards, ok, wordAt(gated, 0), wordAt(gated, hidden), wordAt(gated, 2 * hidden), wordAt(gated, 3 * hidden) });
    return ok;
}

pub fn main(init: std.process.Init) !void {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len == 1) {
        std.debug.print("PLE_REPLAY_SKIP missing fixture directory: pass an absolute Fixture path after --\n", .{});
        return;
    }
    if (args.len != 2) return error.InvalidArguments;
    const path = args[1];
    if (!std.fs.path.isAbsolute(path)) return error.FixturePathNotAbsolute;
    var arena_state = std.heap.ArenaAllocator.init(init.gpa);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const io = init.io;
    var dir = try std.Io.Dir.openDirAbsolute(io, path, .{});
    defer dir.close(io);
    const fixture = try loadFixture(dir, io, a);
    const pool = M.objc.Pool.push();
    defer pool.pop();
    const device = try M.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    var commands = M.CommandSession.init(a, queue);
    var commands_closed = false;
    defer if (!commands_closed) commands.deinit() catch {};
    var cfg = try F.ple_contract.configuration(a, .{ .rows = 1, .hidden = hidden, .streams = streams, .eps = 1e-6 });
    defer cfg.deinit();
    var kernels = try Kernels.load(a, device, &cfg);
    defer kernels.deinit();
    const msl = M.CompileOptions.mlx().language;
    std.debug.print("PLE_REPLAY fixture={s} msl={d}.{d} simd_width={d} max_threads={d}\n", .{ path, msl >> 16, msl & 0xffff, kernels.pipes[0].simdWidth(), kernels.pipes[0].maxThreads() });
    const eps: f32 = cfg.eps;
    var failed = false;
    for (0..2) |step| {
        if (!try runStep(device, &commands, kernels.pipes[0], eps, &fixture, step)) failed = true;
    }
    if (!try checkComparator(a, &fixture)) failed = true;
    if (!try checkNanInjection(a, device, &commands, kernels.pipes[0], eps, &fixture)) failed = true;
    if (!try checkSigns(a, device, &commands, kernels.pipes[0], eps)) failed = true;
    try commands.deinit();
    commands_closed = true;
    if (failed) return error.PleReplayFailed;
    std.debug.print("PLE_REPLAY PASS both steps exact, comparator control, NaN injection, sign probe\n", .{});
}
