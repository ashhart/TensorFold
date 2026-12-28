//! `pull REPO --tfq5 PROFILE [--node R/N] --dir DIR`: native multi-profile TFQ5 range puller with XXH64 checks.
const std = @import("std");
const Allocator = std.mem.Allocator;
const hub = @import("hub.zig");
const pull = @import("pull.zig");
const Auth = @import("pull_auth.zig").Auth;
const single = @import("pull_file.zig");
const runs = @import("pull_runs.zig");
pub const plan = @import("pull_tfq5_plan.zig");

pub const Options = struct {
    profile: []const u8,
    node: plan.NodeSpec = .{},
    dir: []const u8,
};

pub const PullStats = struct {
    bytes_fetched: u64 = 0,
    resumed_bytes: u64 = 0,
    range_requests: u32 = 0,
    full_requests: u32 = 0,
    shard_bytes: u64 = 0,
    avg_bpw: f64 = 0.0,
    tensor_count: usize = 0,
};

/// Parses `--tfq TIER|GIB [--node R/N] --dir DIR` (with `--tfq5` alias); returns null when absent.
pub fn parseFlags(args: []const []const u8) !?Options {
    var has_tfq = false;
    for (args) |arg| if (isTfqFlag(arg)) {
        has_tfq = true;
        break;
    };
    if (!has_tfq) return null;
    var o: Options = .{ .profile = "", .node = .{}, .dir = "" };
    var i: usize = 0;
    while (i < args.len) : (i += 2) {
        if (i + 1 >= args.len) return error.BadFlags;
        const k = args[i];
        const v = args[i + 1];
        if (isTfqFlag(k)) {
            o.profile = v;
        } else if (std.mem.eql(u8, k, "--node")) {
            o.node = plan.NodeSpec.parse(v) catch return error.BadFlags;
        } else if (std.mem.eql(u8, k, "--dir")) {
            o.dir = v;
        } else return error.BadFlags;
    }
    if (o.profile.len == 0 or o.dir.len == 0) return error.BadFlags;
    _ = plan.parseProfileSpec(o.profile) catch return error.BadFlags;
    return o;
}

fn isTfqFlag(arg: []const u8) bool {
    return std.mem.eql(u8, arg, "--tfq") or std.mem.eql(u8, arg, "--tfq5");
}

const Source = union(enum) {
    local: []const u8,
    http: struct { base_url: []const u8, auth: Auth, client: *std.http.Client, manifest_entry: ?single.Entry = null },
};

const Transport = struct {
    a: Allocator,
    io: std.Io,
    src: Source,
    stats: PullStats = .{},

    fn fetchFull(t: *Transport, rel_path: []const u8) ![]u8 {
        if (!single.snapshotPathOk(rel_path)) return error.SnapshotPath;
        switch (t.src) {
            .local => |root| {
                const p = try std.fs.path.join(t.a, &.{ root, rel_path });
                const data = try std.Io.Dir.cwd().readFileAlloc(t.io, p, t.a, .limited(256 << 20));
                t.stats.bytes_fetched += data.len;
                t.stats.full_requests += 1;
                return data;
            },
            .http => |h| {
                const url = try std.fmt.allocPrint(t.a, "{s}/{s}", .{ h.base_url, try single.encodeUrlPath(t.a, rel_path) });
                const link = try runs.resolve(t.a, h.client, h.auth, url);
                const data = try httpGetFull(t.a, h.client, h.auth, link);
                t.stats.bytes_fetched += data.len;
                t.stats.full_requests += 1;
                return data;
            },
        }
    }

    /// Streams `rel_path` directly into `part_path` in 4 MiB chunks and returns `(bytes, xxh64)`.
    fn streamToFile(t: *Transport, rel_path: []const u8, part_path: []const u8) !struct { len: u64, hash: u64 } {
        if (!single.snapshotPathOk(rel_path)) return error.SnapshotPath;
        const cwd = std.Io.Dir.cwd();
        const out_f = try cwd.createFile(t.io, part_path, .{ .truncate = true });
        errdefer {
            out_f.close(t.io);
            cwd.deleteFile(t.io, part_path) catch {};
        }
        const buf = try t.a.alloc(u8, 4 << 20);
        var hasher = std.hash.XxHash64.init(0);
        var written: u64 = 0;
        switch (t.src) {
            .local => |root| {
                const p = try std.fs.path.join(t.a, &.{ root, rel_path });
                const in_f = try cwd.openFile(t.io, p, .{});
                defer in_f.close(t.io);
                const total = try in_f.length(t.io);
                while (written < total) {
                    const take: usize = @intCast(@min(@as(u64, buf.len), total - written));
                    const got = try in_f.readPositionalAll(t.io, buf[0..take], written);
                    if (got == 0) break;
                    hasher.update(buf[0..got]);
                    try out_f.writePositionalAll(t.io, buf[0..got], written);
                    written += got;
                }
            },
            .http => |h| {
                const url = try std.fmt.allocPrint(t.a, "{s}/{s}", .{ h.base_url, try single.encodeUrlPath(t.a, rel_path) });
                const link = try runs.resolve(t.a, h.client, h.auth, url);
                var req: std.http.Client.Request = undefined;
                var resp = try h.auth.send(h.client, &req, .GET, try std.Uri.parse(link), .{ .redirect_behavior = .not_allowed, .headers = .{ .accept_encoding = .{ .override = "identity" } } }, &.{});
                defer req.deinit();
                if (resp.head.status != .ok) return error.HubStatus;
                var rbuf: [64 << 10]u8 = undefined;
                var rd = resp.reader(&rbuf);
                while (true) {
                    const got = rd.readSliceShort(buf) catch return error.ReadFailed;
                    if (got == 0) break;
                    hasher.update(buf[0..got]);
                    try out_f.writePositionalAll(t.io, buf[0..got], written);
                    written += got;
                }
            },
        }
        out_f.close(t.io);
        t.stats.bytes_fetched += written;
        t.stats.full_requests += 1;
        return .{ .len = written, .hash = hasher.final() };
    }

    fn fetchRange(t: *Transport, rel_path: []const u8, off: u64, len: u64) ![]u8 {
        if (!single.snapshotPathOk(rel_path)) return error.SnapshotPath;
        if (len == 0) return try t.a.alloc(u8, 0);
        const out = try t.a.alloc(u8, @intCast(len));
        switch (t.src) {
            .local => |root| {
                const p = try std.fs.path.join(t.a, &.{ root, rel_path });
                const f = try std.Io.Dir.cwd().openFile(t.io, p, .{});
                defer f.close(t.io);
                const got = try f.readPositionalAll(t.io, out, off);
                if (got != out.len) return error.ShortRange;
                t.stats.bytes_fetched += out.len;
                t.stats.range_requests += 1;
                return out;
            },
            .http => |h| {
                const url = try std.fmt.allocPrint(t.a, "{s}/{s}", .{ h.base_url, try single.encodeUrlPath(t.a, rel_path) });
                const link = try runs.resolve(t.a, h.client, h.auth, url);
                try httpGetRange(h.client, h.auth, link, off, out);
                t.stats.bytes_fetched += out.len;
                t.stats.range_requests += 1;
                return out;
            },
        }
    }

    fn fetchRanges(t: *Transport, rel_path: []const u8, ranges: []const plan.ByteRange, total: u64) ![]u8 {
        if (total == 0) return try t.a.alloc(u8, 0);
        const out = try t.a.alloc(u8, @intCast(total));
        var pos: usize = 0;
        for (ranges) |r| {
            const chunk = try t.fetchRange(rel_path, r.off, r.len);
            if (pos + chunk.len > out.len) return error.ShortRange;
            @memcpy(out[pos .. pos + chunk.len], chunk);
            pos += chunk.len;
        }
        if (pos != out.len) return error.ShortRange;
        return out;
    }
};

/// Pulls a TFQ5 profile & TP node slice from a local dir, `file://`, `http(s)://`, or HF repo.
pub fn run(
    a: Allocator,
    io: std.Io,
    out: *std.Io.Writer,
    err_out: *std.Io.Writer,
    env: ?*const std.process.Environ.Map,
    spec: []const u8,
    o: Options,
) !u8 {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const aa = arena.allocator();

    if (localRepoPath(io, spec)) |local_dir| {
        const stats = executePull(aa, io, out, .{ .local = local_dir }, o) catch |e| {
            try err_out.print("tensorfold pull --tfq5: {s}: failed ({t})\n", .{ spec, e });
            return 1;
        };
        try printDone(out, spec, o, stats);
        return 0;
    }

    const is_http = std.mem.startsWith(u8, spec, "http://") or std.mem.startsWith(u8, spec, "https://");
    const at = std.mem.indexOfScalar(u8, spec, '@');
    const repo = if (at) |i| spec[0..i] else spec;
    const rev = if (at) |i| spec[i + 1 ..] else "main";
    if (!is_http and !hub.isRepoIdLike(repo)) {
        try err_out.print("{s} is not a Hugging Face repo id (owner/name)\n", .{spec});
        return 2;
    }

    const auth = try Auth.init(aa, io, env, err_out) orelse return 1;
    if (!try pull.routes(aa, io, err_out, env)) return 2;
    var client = @import("pull_http.zig").client(aa, io);
    defer client.deinit();

    var manifest_entry: ?single.Entry = null;
    const base_url = if (is_http)
        std.mem.trimEnd(u8, spec, "/")
    else blk: {
        const sha = pull.resolveRevision(aa, &client, out, auth, repo, rev) catch |e| {
            if (e == error.HubDenied) return auth.refuse(err_out, repo);
            try err_out.print("{s}@{s}: revision lookup failed ({t})\n", .{ repo, rev, e });
            return 1;
        };
        const entries = pull.listTree(aa, &client, auth, repo, sha) catch |e| {
            if (e == error.HubDenied) return auth.refuse(err_out, repo);
            try err_out.print("{s}@{s}: file tree lookup failed ({t})\n", .{ repo, rev, e });
            return 1;
        };
        for (entries) |e| if (std.mem.eql(u8, e.path, "tfq_profiles.json")) {
            manifest_entry = e;
            break;
        };
        if (manifest_entry == null) {
            try err_out.print("{s}@{s}: hub tree has no tfq_profiles.json; refusing\n", .{ repo, rev });
            return 1;
        }
        break :blk try std.fmt.allocPrint(aa, "{s}/{s}/resolve/{s}", .{ auth.endpoint, repo, sha });
    };

    const stats = executePull(aa, io, out, .{ .http = .{ .base_url = base_url, .auth = auth, .client = &client, .manifest_entry = manifest_entry } }, o) catch |e| {
        if (e == error.HubDenied) return auth.refuse(err_out, spec);
        try err_out.print("tensorfold pull --tfq5: {s}: failed ({t})\n", .{ spec, e });
        return 1;
    };
    try printDone(out, spec, o, stats);
    return 0;
}

/// Core pull executor (shared by CLI `run` and host tests); returns pull statistics.
pub fn executePull(a: Allocator, io: std.Io, out: ?*std.Io.Writer, src: Source, o: Options) !PullStats {
    var tr: Transport = .{ .a = a, .io = io, .src = src };
    const cwd = std.Io.Dir.cwd();
    try hub.ensureDirPath(io, o.dir);
    const parts_dir = try std.fs.path.join(a, &.{ o.dir, ".tfq_pull_parts" });
    try hub.ensureDirPath(io, parts_dir);

    const manifest_raw = try tr.fetchFull("tfq_profiles.json");
    switch (src) {
        .http => |h| if (h.manifest_entry) |entry| try verifyManifestDigest(manifest_raw, entry),
        .local => {},
    }
    const m = try plan.Manifest.parse(a, manifest_raw);
    const alloc = try plan.resolveAllocation(a, m, o.profile, o.node);
    if (out) |w| {
        try w.print("[tensorfold] TFQ5 profile={s} node={d}/{d} tensors={d} avg_bpw={d:.2} est={d:.2} GiB\n", .{
            o.profile, o.node.rank, o.node.world, m.tensors.len, alloc.avg_bpw, gib(alloc.estimated_bytes),
        });
        try w.flush();
    }

    if (m.tables) |tb| try fetchVerifiedFile(&tr, o.dir, parts_dir, tb);
    for (m.residuals) |rs| try fetchVerifiedFile(&tr, o.dir, parts_dir, rs);

    var shard_items: std.ArrayList(plan.ShardTensorInput) = .empty;
    for (m.tensors, alloc.rates) |t, r2| {
        const re = t.findRate(r2) orelse return error.RateNotAvailable;
        const rp = try plan.planTensorRanges(a, t, re, o.node);
        const w_bytes = try fetchOrResumeWeights(&tr, parts_dir, t.name, re, rp, o.node);
        // scales, su and sv are fetched whole (2 bytes a block, column or row), so every node checks them by hash
        const sc_whole = try tr.fetchRange(re.shard, re.scales_byte_off, re.scales_bytes);
        _ = try plan.verifyHash(sc_whole, re.scales_xxh64);
        const sc_bytes = try plan.localScales(a, sc_whole, rp.slice);
        const su_bytes: []const u8 = if (rp.su) |sr| blk: {
            const whole = try tr.fetchRange(re.shard, re.su_byte_off.?, re.su_bytes);
            _ = try plan.verifyHash(whole, re.su_xxh64);
            break :blk try plan.cut(whole, sr.off - re.su_byte_off.?, sr.len);
        } else &.{};
        const sv_bytes: []const u8 = if (rp.sv) |sr| blk: {
            const whole = try tr.fetchRange(re.shard, re.sv_byte_off.?, re.sv_bytes);
            _ = try plan.verifyHash(whole, re.sv_xxh64);
            break :blk try plan.cut(whole, sr.off - re.sv_byte_off.?, sr.len);
        } else &.{};
        const local_rb: ?[]const u8 = if (re.per_rowblk_rate) re.rowblk_rates[rp.slice.br0..rp.slice.br1] else null;
        try shard_items.append(a, .{
            .name = t.name,
            .r = rp.slice.r_local,
            .c = rp.slice.c_local,
            .orig_r = rp.slice.orig_r_local,
            .orig_c = rp.slice.orig_c_local,
            .rate_x2 = re.rate_x2,
            .snr_db = @floatCast(re.snr_db),
            .scales_bytes = sc_bytes,
            .words_bytes = w_bytes,
            .su_bytes = su_bytes,
            .sv_bytes = sv_bytes,
            .rowblk_rates = local_rb,
        });
    }

    const shard_path = try std.fs.path.join(a, &.{ o.dir, "weights.tffp5" });
    const shard_bytes = try plan.writeTfp5Shard(a, io, shard_path, shard_items.items);
    cwd.deleteTree(io, parts_dir) catch {};

    const receipt_path = try std.fs.path.join(a, &.{ o.dir, "pull_receipt.json" });
    const receipt = try std.fmt.allocPrint(a, "{{\"schema\":\"{s}\",\"profile\":\"{s}\",\"node\":\"{d}/{d}\",\"avg_bpw\":{d:.4},\"tensors\":{d},\"shard_bytes\":{d},\"bytes_fetched\":{d},\"range_requests\":{d}}}\n", .{
        plan.schema_version, o.profile, o.node.rank, o.node.world, alloc.avg_bpw, shard_items.items.len, shard_bytes, tr.stats.bytes_fetched, tr.stats.range_requests,
    });
    const rf = try cwd.createFile(io, receipt_path, .{ .truncate = true });
    defer rf.close(io);
    try rf.writePositionalAll(io, receipt, 0);

    tr.stats.shard_bytes = shard_bytes;
    tr.stats.avg_bpw = alloc.avg_bpw;
    tr.stats.tensor_count = shard_items.items.len;
    return tr.stats;
}

fn hashFileOnDisk(a: Allocator, io: std.Io, path: []const u8, expected_len: u64) !?u64 {
    const f = std.Io.Dir.cwd().openFile(io, path, .{}) catch return null;
    defer f.close(io);
    if ((f.length(io) catch return null) != expected_len) return null;
    const buf = try a.alloc(u8, 4 << 20);
    var hasher = std.hash.XxHash64.init(0);
    var off: u64 = 0;
    while (off < expected_len) {
        const take: usize = @intCast(@min(@as(u64, buf.len), expected_len - off));
        const got = f.readPositionalAll(io, buf[0..take], off) catch return null;
        if (got == 0) return null;
        hasher.update(buf[0..got]);
        off += got;
    }
    return hasher.final();
}

fn fetchVerifiedFile(tr: *Transport, out_dir: []const u8, parts_dir: []const u8, fe: plan.FileEntry) !void {
    if (!single.snapshotPathOk(fe.filename)) return error.SnapshotPath;
    const cwd = std.Io.Dir.cwd();
    const dst = try std.fs.path.join(tr.a, &.{ out_dir, fe.filename });
    if (try hashFileOnDisk(tr.a, tr.io, dst, fe.bytes)) |existing_hash| {
        if (fe.xxh64 != null and existing_hash == fe.xxh64.?) {
            tr.stats.resumed_bytes += fe.bytes;
            return;
        }
    }
    const part = try std.fs.path.join(tr.a, &.{ parts_dir, try sanitizeName(tr.a, fe.filename) });
    if (std.fs.path.dirname(dst)) |par| try hub.ensureDirPath(tr.io, par);
    const res = try tr.streamToFile(fe.filename, part);
    if (res.len != fe.bytes) {
        cwd.deleteFile(tr.io, part) catch {};
        return error.SizeMismatch;
    }
    const exp = fe.xxh64 orelse {
        cwd.deleteFile(tr.io, part) catch {};
        return error.ChecksumMissing;
    };
    if (res.hash != exp) {
        cwd.deleteFile(tr.io, part) catch {};
        return error.ChecksumMismatch;
    }
    try cwd.rename(part, cwd, dst, tr.io);
}

fn fetchOrResumeWeights(tr: *Transport, parts_dir: []const u8, name: []const u8, re: plan.RateEntry, rp: plan.TensorRangePlan, node: plan.NodeSpec) ![]u8 {
    const cwd = std.Io.Dir.cwd();
    const key = try std.fmt.allocPrint(tr.a, "{s}_r{d}_n{d}of{d}.part", .{ try sanitizeName(tr.a, name), re.rate_x2, node.rank, node.world });
    const part = try std.fs.path.join(tr.a, &.{ parts_dir, key });
    if (cwd.readFileAlloc(tr.io, part, tr.a, .limited(@intCast(rp.words_total + 1)))) |cached| {
        if (plan.verifyTensorWords(cached, re, rp.slice)) |_| {
            tr.stats.resumed_bytes += cached.len;
            return cached;
        } else |_| {
            cwd.deleteFile(tr.io, part) catch {};
        }
    } else |_| {}
    const w_bytes = try tr.fetchRanges(re.shard, rp.words, rp.words_total);
    _ = try plan.verifyTensorWords(w_bytes, re, rp.slice);
    const f = try cwd.createFile(tr.io, part, .{ .truncate = true });
    errdefer {
        f.close(tr.io);
        cwd.deleteFile(tr.io, part) catch {};
    }
    try f.writePositionalAll(tr.io, w_bytes, 0);
    f.close(tr.io);
    return w_bytes;
}

fn sanitizeName(a: Allocator, name: []const u8) ![]u8 {
    const out = try a.alloc(u8, name.len);
    for (name, 0..) |ch, i| {
        out[i] = if (std.ascii.isAlphanumeric(ch) or ch == '.' or ch == '-' or ch == '_') ch else '_';
    }
    return out;
}

fn localRepoPath(io: std.Io, spec: []const u8) ?[]const u8 {
    const p = if (std.mem.startsWith(u8, spec, "file://")) spec["file://".len..] else spec;
    if (std.mem.startsWith(u8, spec, "http://") or std.mem.startsWith(u8, spec, "https://")) return null;
    var dh = std.Io.Dir.cwd().openDir(io, p, .{}) catch return null;
    dh.close(io);
    return p;
}

fn httpGetFull(a: Allocator, client: *std.http.Client, auth: Auth, link: []const u8) ![]u8 {
    var req: std.http.Client.Request = undefined;
    var resp = try auth.send(client, &req, .GET, try std.Uri.parse(link), .{ .redirect_behavior = .not_allowed, .headers = .{ .accept_encoding = .{ .override = "identity" } } }, &.{});
    defer req.deinit();
    if (resp.head.status != .ok) return error.HubStatus;
    var rbuf: [64 << 10]u8 = undefined;
    var rd = resp.reader(&rbuf);
    return try rd.allocRemaining(a, .limited(256 << 20));
}

/// Verifies `tfq_profiles.json` bytes against the Hub tree entry's advertised size and SHA-256 or Git blob SHA-1.
pub fn verifyManifestDigest(data: []const u8, expected: single.Entry) !void {
    if (data.len != expected.size) return error.SizeMismatch;
    if (expected.sha256) |want| {
        var got: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(data, &got, .{});
        if (!std.mem.eql(u8, &got, &want)) return error.ChecksumMismatch;
        return;
    }
    if (expected.git_sha1) |want| {
        var git = std.crypto.hash.Sha1.init(.{});
        var head: [32]u8 = undefined;
        git.update(try std.fmt.bufPrint(&head, "blob {d}\x00", .{data.len}));
        git.update(data);
        if (!std.mem.eql(u8, &git.finalResult(), &want)) return error.ChecksumMismatch;
        return;
    }
    return error.HubMissingDigest;
}

/// Parses the byte start offset of a `Content-Range: bytes FIRST-LAST/...` header value.
pub fn parseContentRangeStart(value: []const u8) ?u64 {
    const v = std.mem.trim(u8, value, " \t");
    if (!std.mem.startsWith(u8, v, "bytes ")) return null;
    const rest = std.mem.trimStart(u8, v[6..], " \t");
    const dash = std.mem.indexOfScalar(u8, rest, '-') orelse return null;
    const slash = std.mem.indexOfScalarPos(u8, rest, dash + 1, '/') orelse return null;
    const start_s = rest[0..dash];
    const end_s = rest[dash + 1 .. slash];
    if (start_s.len == 0 or end_s.len == 0) return null;
    for (start_s) |ch| if (!std.ascii.isDigit(ch)) return null;
    for (end_s) |ch| if (!std.ascii.isDigit(ch)) return null;
    const start = std.fmt.parseInt(u64, start_s, 10) catch return null;
    const end = std.fmt.parseInt(u64, end_s, 10) catch return null;
    if (end < start) return null;
    return start;
}

fn contentRangeStart(head: std.http.Client.Response.Head) ?u64 {
    var found: ?u64 = null;
    var it = head.iterateHeaders();
    while (it.next()) |h| {
        if (!std.ascii.eqlIgnoreCase(h.name, "content-range")) continue;
        if (found != null) return null;
        found = parseContentRangeStart(h.value) orelse return null;
    }
    return found;
}

fn httpGetRange(client: *std.http.Client, auth: Auth, link: []const u8, first: u64, buf: []u8) !void {
    const last = std.math.add(u64, first, buf.len - 1) catch return error.RangeUnsupported;
    var r_hdr: [64]u8 = undefined;
    const hdrs = [_]std.http.Header{.{ .name = "Range", .value = try std.fmt.bufPrint(&r_hdr, "bytes={d}-{d}", .{ first, last }) }};
    var req: std.http.Client.Request = undefined;
    var resp = try auth.send(client, &req, .GET, try std.Uri.parse(link), .{ .redirect_behavior = .not_allowed, .extra_headers = &hdrs, .headers = .{ .accept_encoding = .{ .override = "identity" } } }, &.{});
    defer req.deinit();
    if (resp.head.status != .partial_content) return error.RangeUnsupported;
    if (contentRangeStart(resp.head) != first) return error.RangeUnsupported;
    var rbuf: [64 << 10]u8 = undefined;
    var rd = resp.reader(&rbuf);
    var done: usize = 0;
    while (done < buf.len) {
        const n = rd.readSliceShort(buf[done..]) catch return error.ReadFailed;
        if (n == 0) return error.ShortRange;
        done += n;
    }
}

fn printDone(out: *std.Io.Writer, spec: []const u8, o: Options, s: PullStats) !void {
    try out.print("stored TFQ5 node {d}/{d} of {s} (profile {s}, {d:.2} bpw, {d} tensors, {d:.2} MiB fetched via {d} ranges)\n", .{
        o.node.rank, o.node.world, spec, o.profile, s.avg_bpw, s.tensor_count, @as(f64, @floatFromInt(s.bytes_fetched)) / (1 << 20), s.range_requests,
    });
}

fn gib(n: u64) f64 {
    return @as(f64, @floatFromInt(n)) / (1 << 30);
}
