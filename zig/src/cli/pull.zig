//! The `pull` command: a Hugging Face checkpoint into the same cache 0.6.6 uses, resumable and verified.
const std = @import("std");
const Allocator = std.mem.Allocator;
const hub = @import("hub.zig");
const Auth = @import("pull_auth.zig").Auth;
const ranged = @import("pull_parts.zig");
pub const Progress = @import("pull_progress.zig").Status;
const single = @import("pull_file.zig");
const Entry = single.Entry;
const blobName = single.blobName;
const downloadRetrying = single.downloadRetrying;
const linkIntoSnapshot = single.linkIntoSnapshot;
const revisionOk = hub.revisionOk;
const credential = @import("sys").credential;
const route = @import("pull_route.zig");
const registry = @import("core").pipeline_registry;

pub const GiB: u64 = 1 << 30;
const revision_json_bytes = 1 << 20;
const tree_json_bytes = 16 << 20;
const config_json_bytes = 1 << 20;
/// Whether an ordinary inference pull or an explicit conversion admits the model type.
pub const Admission = enum { inference, conversion };
/// Where files switch to shared pieces, how big a piece is, and which config admission applies.
pub const Sizes = struct { threshold: u64 = ranged.threshold, piece: u64 = ranged.piece, admission: Admission = .inference };

/// A large LFS file on the shared queue, named by its sha256 once its bytes check out.
const Big = struct { entry: Entry, blob: []const u8, file: ranged.File };

/// Downloads ``repo[@revision]`` into the cache and prints where it landed. Returns the exit code.
pub fn run(a: Allocator, io: std.Io, out: *std.Io.Writer, err_out: *std.Io.Writer, env: ?*const std.process.Environ.Map, override: ?[]const u8, spec: []const u8) !u8 {
    return runWith(a, io, out, err_out, env, override, spec, .{});
}

/// Make a cache folder; follows symlinked parent/target directories and names any file in its way, error, and setting.
fn cacheFolder(a: Allocator, io: std.Io, err_out: *std.Io.Writer, auth: Auth, path: []const u8, source: []const u8) !bool {
    hub.ensureDirPath(io, path) catch |e| switch (e) {
        error.NotDir, error.FileNotFound, error.AccessDenied, error.PermissionDenied, error.BadPathName => {
            const shown_path = if (auth.reflects(path)) credential.withheld else path;
            if (try hub.blockedBy(a, io, path)) |file| {
                const shown_file = if (auth.reflects(file)) credential.withheld else file;
                try err_out.print("tensorfold pull: the model cache folder {s} cannot be made: {s} is a file, not a folder ({t}; the cache comes from {s}); move that file or set HF_HUB_CACHE to a folder\n", .{ shown_path, shown_file, e, source });
            } else try err_out.print("tensorfold pull: the model cache folder {s} cannot be made ({t}; the cache comes from {s})\n", .{ shown_path, e, source });
            return false;
        },
        else => return e,
    };
    return true;
}

/// Managed start suppresses pull's paths but passes this byte-only status to the invoking terminal.
pub fn runManaged(a: Allocator, io: std.Io, out: *std.Io.Writer, err_out: *std.Io.Writer, env: ?*const std.process.Environ.Map, override: ?[]const u8, spec: []const u8, progress: *Progress) !u8 {
    return runWithProgress(a, io, out, err_out, env, override, spec, .{}, progress);
}

/// Conversion keeps the ordinary download checks while admitting unregistered model types.
pub fn runForConversion(a: Allocator, io: std.Io, out: *std.Io.Writer, err_out: *std.Io.Writer, env: ?*const std.process.Environ.Map, override: ?[]const u8, spec: []const u8) !u8 {
    return runWith(a, io, out, err_out, env, override, spec, .{ .admission = .conversion });
}

pub fn runWith(a: Allocator, io: std.Io, out: *std.Io.Writer, err_out: *std.Io.Writer, env: ?*const std.process.Environ.Map, override: ?[]const u8, spec: []const u8, sizes: Sizes) !u8 {
    var progress: Progress = .{ .writer = out };
    defer progress.finish();
    return runWithProgress(a, io, out, err_out, env, override, spec, sizes, &progress);
}

fn runWithProgress(a: Allocator, io: std.Io, out: *std.Io.Writer, err_out: *std.Io.Writer, env: ?*const std.process.Environ.Map, override: ?[]const u8, spec: []const u8, sizes: Sizes, progress: *Progress) !u8 {
    const at = std.mem.indexOfScalar(u8, spec, '@');
    const repo = if (at) |i| spec[0..i] else spec;
    const revision = if (at) |i| spec[i + 1 ..] else "main";
    if (!hub.isRepoIdLike(repo)) {
        try err_out.print("{s} is not a Hugging Face repo id (owner/name)\n", .{spec});
        return 2;
    }
    const auth = try Auth.init(a, io, env, err_out) orelse return 1;
    if (!try routes(a, io, err_out, env)) return 2;
    const root = try hub.cacheDir(a, env, override);
    const source = hub.cacheSource(env, override);
    if (!try cacheFolder(a, io, err_out, auth, root, source)) return 1;
    const mutation = @import("sys").folder_lock.hold(a, root, true) catch |e| {
        try err_out.print("tensorfold pull: cache {s} is busy or cannot be locked ({t}); retry after other pulls or removals finish\n", .{ root, e });
        return 1;
    };
    defer mutation.release();
    var client = @import("pull_http.zig").client(a, io);
    defer client.deinit();

    const sha = resolveRevision(a, &client, out, auth, repo, revision) catch |e| switch (e) {
        error.HubStatus => return 1,
        error.HubDenied => return auth.refuse(err_out, repo),
        error.BadRevision => {
            try err_out.print("{s}@{s}: not a revision Hugging Face names (a branch, tag or 40-hex commit)\n", .{ repo, revision });
            return 1;
        },
        error.HubTooLarge => {
            try err_out.print("{s}@{s}: revision metadata exceeds its decompressed byte cap\n", .{ repo, revision });
            return 1;
        },
        else => {
            try err_out.print("{s}@{s}: the hub at the configured HF_ENDPOINT is unreachable: ", .{ repo, revision });
            try route.explain(io, err_out, e);
            try err_out.writeAll("; check the network, HF_ENDPOINT or the proxy settings\n");
            return 1;
        },
    };

    const entries = listTree(a, &client, auth, repo, sha) catch |e| switch (e) {
        error.HubStatus, error.NoConfig => return 1,
        error.HubDenied => return auth.refuse(err_out, repo),
        error.HubTooLarge => {
            try err_out.print("{s}@{s}: file tree exceeds its decompressed byte cap\n", .{ repo, revision });
            return 1;
        },
        error.HubCredentialPath, error.HubUnsafePath => {
            try err_out.print("{s}@{s}: the hub returned an unsafe file path\n", .{ repo, sha });
            return 1;
        },
        else => {
            try err_out.print("{s}@{s}: the hub's file tree is unreachable: ", .{ repo, revision });
            try route.explain(io, err_out, e);
            try err_out.writeAll("\n");
            return 1;
        },
    };

    // The family check runs on model_index.json, config.json, or Mistral params.json before any weight moves.
    var config: ?Entry = null;
    var params: ?Entry = null;
    var index: ?Entry = null;
    for (entries) |e| {
        if (std.mem.eql(u8, e.path, "config.json")) config = e;
        if (std.mem.eql(u8, e.path, "params.json")) params = e;
        if (std.mem.eql(u8, e.path, "model_index.json")) index = e;
    }
    if (index != null) {
        const bytes = fetchOne(a, &client, auth, repo, sha, "model_index.json") catch |e| switch (e) {
            error.HubDenied => return auth.refuse(err_out, repo),
            else => return e,
        };
        const paths = try a.alloc([]const u8, entries.len);
        for (paths, entries) |*path, e| path.* = e.path;
        if (!try admitPipelineIndex(a, out, err_out, auth, repo, bytes, paths)) return 1;
    } else if (config != null) {
        const config_bytes = fetchOne(a, &client, auth, repo, sha, "config.json") catch |e| switch (e) {
            error.HubDenied => return auth.refuse(err_out, repo),
            else => return e,
        };
        if (!try admitConfig(a, out, err_out, auth, repo, config_bytes, sizes.admission)) return 1;
    } else if (params != null) {
        const params_bytes = fetchOne(a, &client, auth, repo, sha, "params.json") catch |e| switch (e) {
            error.HubDenied => return auth.refuse(err_out, repo),
            else => return e,
        };
        if (!try admitParams(a, out, err_out, auth, repo, params_bytes, sizes.admission)) return 1;
    } else {
        try err_out.print("{s}: the hub tree has no config.json; refusing\n", .{repo});
        return 1;
    }

    const repo_dir = try std.fs.path.join(a, &.{ root, try hub.repoDirName(a, repo) });
    const blobs_dir = try std.fs.path.join(a, &.{ repo_dir, "blobs" });
    const snapshot_dir = try std.fs.path.join(a, &.{ repo_dir, "snapshots", sha });
    const refs_dir = try std.fs.path.join(a, &.{ repo_dir, "refs" });
    // A failed same-revision repair must not create directories or leave its old completion marker behind.
    try revokeRefs(a, io, refs_dir, revision, sha);
    for ([_][]const u8{ blobs_dir, snapshot_dir, refs_dir }) |d| if (!try cacheFolder(a, io, err_out, auth, d, source)) return 1;

    var big: std.ArrayList(Big) = .empty;
    var big_seen: std.StringHashMapUnmanaged(u64) = .empty;
    defer big_seen.deinit(a);
    var big_dups: std.ArrayList(struct { path: []const u8, blob: []const u8 }) = .empty;
    defer big_dups.deinit(a);
    for (entries) |e| {
        const blob_name = blobName(a, e) catch |err| switch (err) {
            error.SnapshotPath => {
                try err_out.print("  {s}: a hub path must stay inside the snapshot and not use a name TensorFold reserves; refusing\n", .{e.path});
                return 1;
            },
            else => return err,
        };
        const blob_path = try std.fs.path.join(a, &.{ blobs_dir, blob_name });
        if (e.sha256 != null or e.git_sha1 != null) blob_exists: {
            if (!(single.cachedMatches(io, blob_path, e) catch false)) {
                std.Io.Dir.cwd().deleteFile(io, blob_path) catch {};
                break :blob_exists;
            }
            if (auth.fileContains(a, io, blob_path) catch true) {
                std.Io.Dir.cwd().deleteFile(io, blob_path) catch {};
                break :blob_exists;
            }
            try out.print("  {s}: cached\n", .{e.path});
            try linkIntoSnapshot(a, io, snapshot_dir, e.path, blob_name);
            continue;
        }
        const url = try std.fmt.allocPrint(a, "{s}/{s}/resolve/{s}/{s}", .{ auth.endpoint, repo, sha, try single.encodeUrlPath(a, e.path) });
        if (e.sha256 != null and e.size >= sizes.threshold) {
            if (big_seen.get(blob_name)) |prev_size| {
                if (prev_size != e.size) {
                    try failed(io, err_out, e.path, error.SizeMismatch);
                    return 1;
                }
                try big_dups.append(a, .{ .path = e.path, .blob = blob_name });
                continue;
            }
            try big_seen.put(a, blob_name, e.size);
            try big.append(a, .{ .entry = e, .blob = blob_name, .file = .{ .url = url, .path = try std.fmt.allocPrint(a, "{s}.ranges", .{blob_path}), .size = e.size } });
            continue;
        }
        const got = downloadRetrying(a, io, &client, auth, out, url, blobs_dir, e) catch |err| {
            if (err == error.HubDenied) return auth.refuse(err_out, repo);
            try failed(io, err_out, e.path, err);
            return 1;
        };
        try linkIntoSnapshot(a, io, snapshot_dir, e.path, got);
    }
    const fetched = fetchBig(a, io, &client, auth, out, err_out, blobs_dir, snapshot_dir, big.items, sizes.piece, progress) catch |e| switch (e) {
        error.HubDenied => return auth.refuse(err_out, repo),
        else => return e,
    };
    if (!fetched) return 1;
    for (big_dups.items) |dup| {
        try out.print("  {s}: cached\n", .{dup.path});
        try linkIntoSnapshot(a, io, snapshot_dir, dup.path, dup.blob);
    }
    try publishRefs(a, io, refs_dir, revision, sha);
    try out.print("stored {s}@{s} at {s}\n", .{ repo, sha, snapshot_dir });
    return 0;
}

/// Checks config and inference admission before any weight or snapshot mutation.
pub fn admitConfig(a: Allocator, out: *std.Io.Writer, err_out: *std.Io.Writer, auth: Auth, repo: []const u8, config_bytes: []const u8, admission: Admission) !bool {
    const kind = configKind(a, config_bytes);
    const model_type = kind.model_type;
    if (!kind.valid and admission == .conversion) {
        try err_out.print("{s}: config.json must be a JSON object; refusing\n", .{repo});
        return false;
    }
    if (kind.lilicorr) {
        try err_out.print("{s}: LiLiCorr drafter ({s}); this build has no LiLiCorr drafter backend; refusing before download\n", .{ repo, try safeModelType(a, model_type, auth) });
        return false;
    }
    if (admission == .conversion) {
        try out.print("{s}: conversion source ({s})\n", .{ repo, try safeModelType(a, model_type, auth) });
    } else if (kind.drafter) {
        try out.print("{s}: DFlash2 drafter ({s}), for serve --drafter\n", .{ repo, try safeModelType(a, model_type, auth) });
    } else if (hub.family(model_type)) |family| {
        try out.print("{s}: {s} ({s})\n", .{ repo, if (auth.reflects(family.title)) credential.withheld else family.title, try safeModelType(a, family.model_type, auth) });
    } else {
        var day0_why: []const u8 = "";
        if (try day0Admit(a, config_bytes, &day0_why)) |admitted| {
            if (admitted) {
                try out.print("[tensorfold] {s}: model_type '{s}' admitted by Myelin Day-0 auto-engine\n", .{ repo, try safeModelType(a, model_type, auth) });
                return true;
            }
            if (day0_why.len > 0) {
                try err_out.print("{s}: no registered Zig family serves model_type {s} (Myelin Day-0: {s}); the 0.6 line may: tensorfold@0.6\n", .{ repo, try safeModelType(a, model_type, auth), try safeReason(a, day0_why, auth) });
                return false;
            }
        }
        try err_out.print("{s}: no registered Zig family serves model_type {s}; the 0.6 line may: tensorfold@0.6\n", .{ repo, try safeModelType(a, model_type, auth) });
        return false;
    }

    return true;
}

/// Checks whether the pure-Zig Myelin Day-0 admission contract accepts `config_bytes`, when exported by `core`.
fn day0Admit(a: Allocator, config_bytes: []const u8, why: *[]const u8) !?bool {
    const core = @import("core");
    if (@hasDecl(core, "day0_admit")) {
        return (try core.day0_admit.config(a, config_bytes, why)) != null;
    }
    if (@hasDecl(core, "myelin") and @hasDecl(core.myelin, "day0_admit")) {
        return (try core.myelin.day0_admit.config(a, config_bytes, why)) != null;
    }
    if (@hasDecl(core, "myelin_day0_admit")) {
        return (try core.myelin_day0_admit.config(a, config_bytes, why)) != null;
    }
    return null;
}

/// Admits raw Mistral 5 / NemoChonk checkpoints that ship params.json instead of config.json.
pub fn admitParams(a: Allocator, out: *std.Io.Writer, err_out: *std.Io.Writer, auth: Auth, repo: []const u8, params_bytes: []const u8, admission: Admission) !bool {
    const cfg = (try @import("pull_params.zig").syntheticConfig(a, err_out, repo, params_bytes)) orelse return false;
    return admitConfig(a, out, err_out, auth, repo, cfg, admission);
}

/// Admits a hub tree's model_index.json and every subcomponent it names before any weight moves.
pub fn admitPipelineIndex(a: Allocator, out: *std.Io.Writer, err_out: *std.Io.Writer, auth: Auth, repo: []const u8, bytes: []const u8, paths: []const []const u8) !bool {
    var problem: []const u8 = "";
    const admitted = registry.admitRemote(a, bytes, paths, &problem) catch |e| {
        if (e == error.OutOfMemory) return e;
        const redacted = try auth.redact(a, problem);
        const shown = if (auth.reflects(redacted)) credential.withheld else redacted;
        try err_out.print("{s}: {s}\n", .{ repo, shown });
        return false;
    };
    try out.print("{s}: {s} ({s} Diffusers pipeline, {s})\n", .{ repo, try safeModelType(a, admitted.class_name, auth), @tagName(admitted.spec.kind), admitted.spec.backend_note });
    return true;
}

/// Withdraws both aliases before repairing their shared snapshot, reading them before any mutation.
pub fn revokeRefs(a: Allocator, io: std.Io, refs: []const u8, revision: []const u8, sha: []const u8) !void {
    if (!revisionOk(revision) or !hub.hexSha(sha)) return error.BadRevision;
    const names = [_][]const u8{ "main", revision };
    var paths: [2][]const u8 = undefined;
    var remove: [2]bool = @splat(false);
    for (names, 0..) |name, i| {
        if (i == 1 and std.mem.eql(u8, name, "main")) continue;
        paths[i] = try std.fs.path.join(a, &.{ refs, name });
        var buf: [128]u8 = undefined;
        const text = std.Io.Dir.cwd().readFile(io, paths[i], &buf) catch |err| switch (err) {
            error.FileNotFound => continue,
            else => return err,
        };
        remove[i] = std.mem.eql(u8, std.mem.trim(u8, text, " \r\n"), sha);
    }
    for (remove, 0..) |yes, i| if (yes) try std.Io.Dir.cwd().deleteFile(io, paths[i]);
}

/// Publishes the requested revision only after every snapshot file has passed the ordinary download checks.
pub fn publishRefs(a: Allocator, io: std.Io, refs: []const u8, revision: []const u8, sha: []const u8) !void {
    if (!revisionOk(revision) or !hub.hexSha(sha)) return error.BadRevision;
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = try std.fs.path.join(a, &.{ refs, revision }), .data = sha });
    if (!std.mem.eql(u8, revision, "main"))
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = try std.fs.path.join(a, &.{ refs, "main" }), .data = sha });
}

/// The large files as pieces on one queue; each matches its sha256 before it becomes a blob, else it comes once more.
fn fetchBig(a: Allocator, io: std.Io, client: *std.http.Client, auth: Auth, out: *std.Io.Writer, err_out: *std.Io.Writer, blobs_dir: []const u8, snapshot_dir: []const u8, big: []const Big, piece: u64, progress: *Progress) !bool {
    if (big.len == 0) return true;
    const files = try a.alloc(ranged.File, big.len);
    for (files, big) |*f, b| f.* = b.file;
    ranged.fetch(a, io, files, piece, auth, progress) catch |err| switch (err) {
        error.RangeUnsupported => {
            for (big) |b| {
                ranged.discard(a, io, b.file, piece); // the hub sent whole files: one stream each
                const got = downloadRetrying(a, io, client, auth, out, b.file.url, blobs_dir, b.entry) catch |e| {
                    if (e == error.HubDenied) return e;
                    try failed(io, err_out, b.entry.path, e);
                    return false;
                };
                try linkIntoSnapshot(a, io, snapshot_dir, b.entry.path, got);
            }
            return true;
        },
        error.HubDenied => return err,
        else => {
            try err_out.writeAll("  the download failed: ");
            try route.explain(io, err_out, err);
            try err_out.writeAll("; pull again to fetch only the missing pieces\n");
            return false;
        },
    };
    for (big) |b| {
        if (!try matches(a, io, b)) {
            ranged.discard(a, io, b.file, piece);
            ranged.fetch(a, io, &.{b.file}, piece, auth, progress) catch |err| {
                if (err == error.HubDenied) return err;
                try failed(io, err_out, b.entry.path, err);
                return false;
            };
            if (!try matches(a, io, b)) {
                ranged.discard(a, io, b.file, piece);
                try err_out.print("  {s}: the bytes do not match the hub's sha256 twice; refusing\n", .{b.entry.path});
                return false;
            }
        }
        try std.Io.Dir.cwd().rename(b.file.path, std.Io.Dir.cwd(), try std.fs.path.join(a, &.{ blobs_dir, b.blob }), io);
        try out.print("  {s}: {d:.2} MiB in {d} pieces\n", .{ b.entry.path, @as(f64, @floatFromInt(b.entry.size)) / (1 << 20), ranged.count(b.entry.size, piece) });
        try linkIntoSnapshot(a, io, snapshot_dir, b.entry.path, b.blob);
    }
    return true;
}

fn matches(a: Allocator, io: std.Io, b: Big) !bool {
    return std.mem.eql(u8, &(try ranged.digest(a, io, b.file.path, b.file.size)), &b.entry.sha256.?);
}

/// Reads the proxy and timeout settings; false (after saying why, naming only the variable) when one is unusable.
pub fn routes(a: Allocator, io: std.Io, err_out: *std.Io.Writer, env: ?*const std.process.Environ.Map) !bool {
    route.reset(io);
    route.configure(a, env) catch |e| {
        try err_out.writeAll("tensorfold pull: ");
        try route.refusal(err_out, e);
        try err_out.writeAll("\n");
        return false;
    };
    if (route.settings.skipped.len > 0) try err_out.print("tensorfold pull: {s} names a socks or https:// proxy, which pull cannot use; connecting directly\n", .{route.settings.skipped});
    return true;
}

/// One file's failure: a stall names its timeout, its resumes and the proxy in use; others what the connect met.
pub fn failed(io: std.Io, err_out: *std.Io.Writer, path: []const u8, err: anyerror) !void {
    if (err == error.Stalled) {
        try err_out.print("  {s}: no bytes arrived for {d} s ({s}), and {d} range resumes stalled too; ", .{ path, route.settings.stall_s, route.stall_name, single.max_resumes });
        try route.proxyInUse(err_out);
        try err_out.writeAll("; pull again to resume\n");
        return;
    }
    try err_out.print("  {s}: the download failed: ", .{path});
    try route.explain(io, err_out, err);
    try err_out.writeAll("\n");
}

pub fn envValue(env: ?*const std.process.Environ.Map, key: []const u8) ?[]const u8 {
    return if (env) |m| m.get(key) else null;
}

/// The commit the hub serves for ``repo@revision``.
pub fn resolveRevision(a: Allocator, client: *std.http.Client, out: *std.Io.Writer, auth: Auth, repo: []const u8, revision: []const u8) ![]const u8 {
    if (!revisionOk(revision)) return error.BadRevision;
    const url = try std.fmt.allocPrint(a, "{s}/api/models/{s}/revision/{s}", .{ auth.endpoint, repo, revision });
    const body = try getJson(a, client, auth, url, revision_json_bytes);
    try out.print("[tensorfold] downloading {s}@{s} from Hugging Face\n", .{ repo, revision });
    var parsed = std.json.parseFromSlice(std.json.Value, a, body, .{}) catch return error.BadHubJson;
    defer parsed.deinit();
    if (parsed.value != .object) return error.BadHubJson;
    const sha = parsed.value.object.get("sha") orelse return error.BadHubJson;
    if (sha != .string or sha.string.len == 0) return error.BadHubJson;
    // The sha names the snapshot dir and is written to refs/main: only a 40-hex git sha is a path.
    if (!hub.hexSha(sha.string)) return error.BadHubJson;
    return try a.dupe(u8, sha.string);
}

/// The revision's files: path, size and the sha256 the hub states for LFS objects.
pub fn listTree(a: Allocator, client: *std.http.Client, auth: Auth, repo: []const u8, sha: []const u8) ![]Entry {
    const url = try std.fmt.allocPrint(a, "{s}/api/models/{s}/tree/{s}?recursive=true", .{ auth.endpoint, repo, sha });
    const body = try getJson(a, client, auth, url, tree_json_bytes);
    var parsed = std.json.parseFromSlice(std.json.Value, a, body, .{}) catch return error.BadHubJson;
    defer parsed.deinit();
    if (parsed.value != .array) return error.BadHubJson;
    var entries: std.ArrayList(Entry) = .empty;
    var seen: std.StringHashMapUnmanaged([]const u8) = .empty;
    defer {
        var it = seen.keyIterator();
        while (it.next()) |k| a.free(k.*);
        seen.deinit(a);
    }
    for (parsed.value.array.items) |item| {
        if (item != .object) continue;
        const o = item.object;
        const kind = o.get("type") orelse continue;
        if (kind != .string or !std.mem.eql(u8, kind.string, "file")) continue;
        const path_v = o.get("path") orelse continue;
        if (path_v != .string) continue;
        if (auth.reflects(path_v.string)) return error.HubCredentialPath;
        if (!validEntryText(path_v.string)) return error.HubUnsafePath;
        const folded = single.foldedPath(a, path_v.string) catch |err| switch (err) {
            error.InvalidUtf8 => return error.HubUnsafePath,
            else => return err,
        };
        if (seen.get(folded)) |prev| {
            a.free(folded);
            if (!std.mem.eql(u8, prev, path_v.string)) return error.HubUnsafePath;
        } else {
            errdefer a.free(folded);
            try seen.put(a, folded, path_v.string);
        }
        const size_v = o.get("size");
        const size: u64 = if (size_v != null and size_v.? == .integer and size_v.?.integer >= 0) @intCast(size_v.?.integer) else 0;
        var sha256: ?[32]u8 = null;
        if (o.get("lfs")) |lfs| {
            if (lfs == .object) {
                if (lfs.object.get("oid")) |oid| {
                    if (oid == .string) sha256 = lfsDigest(oid.string);
                }
            }
        }
        var git_sha1: ?[20]u8 = null; // an LFS entry's own oid hashes its pointer file, not the bytes
        if (sha256 == null) if (o.get("oid")) |oid| if (oid == .string) {
            git_sha1 = parseHex(20, oid.string);
        };
        try entries.append(a, .{ .path = try a.dupe(u8, path_v.string), .size = size, .sha256 = sha256, .git_sha1 = git_sha1 });
    }
    if (entries.items.len == 0) return error.NoConfig;
    return entries.items;
}

/// An LFS oid's sha256: the hub's tree sends bare hex, pointer files say "sha256:" first.
fn lfsDigest(oid: []const u8) ?[32]u8 {
    return parseHex(32, if (std.mem.startsWith(u8, oid, "sha256:")) oid[7..] else oid);
}

/// Parsed config.json model_type and whether it is a DFlash2 or refused LiLiCorr drafter.
fn configKind(a: Allocator, bytes: []const u8) struct { model_type: []const u8, drafter: bool, lilicorr: bool = false, valid: bool = true } {
    var parsed = std.json.parseFromSlice(std.json.Value, a, bytes, .{}) catch return .{ .model_type = "unknown", .drafter = false, .valid = false };
    defer parsed.deinit();
    if (parsed.value != .object) return .{ .model_type = "unknown", .drafter = false, .valid = false };
    const t = parsed.value.object.get("model_type");
    const canonical = @import("checkpoint_config").canonicalModelType;
    const name: ?[]const u8 = if (t != null and t.? == .string) canonical(t.?.string) else null;
    const model_type = if (name) |s| a.dupe(u8, s) catch "unknown" else "unknown";
    const lilicorr = hasArchitecture(parsed.value, "LiLiCorrDraftModel");
    return .{ .model_type = model_type, .drafter = parsed.value.object.get("dflash_config") != null, .lilicorr = lilicorr };
}

fn hasArchitecture(config: std.json.Value, wanted: []const u8) bool {
    const architectures = config.object.get("architectures") orelse return false;
    if (architectures != .array) return false;
    for (architectures.array.items) |architecture| if (architecture == .string and std.mem.eql(u8, architecture.string, wanted)) return true;
    return false;
}

/// Server-controlled model text made safe for output, with final containment after every candidate choice.
fn safeModelType(a: Allocator, text: []const u8, auth: Auth) ![]const u8 {
    const out = try auth.redact(a, text);
    var printable = true;
    for (out) |ch| if (ch <= 0x20 or ch >= 0x7f) {
        printable = false;
        break;
    };
    const candidate = if (printable) out else "[unprintable model_type]";
    return if (auth.reflects(candidate)) credential.withheld else candidate;
}

/// Refusal detail derived from hub config.json made safe for output, redacting secrets and terminal controls.
fn safeReason(a: Allocator, text: []const u8, auth: Auth) ![]const u8 {
    const out = try auth.redact(a, text);
    var printable = true;
    for (out) |ch| if (ch < 0x20 or ch >= 0x7f) {
        printable = false;
        break;
    };
    const candidate = if (printable) out else "[unprintable reason]";
    return if (auth.reflects(candidate)) credential.withheld else candidate;
}

/// Valid UTF-8 without terminal controls, for a path before it reaches a URL, log or local filename.
fn validEntryText(path: []const u8) bool {
    if (path.len == 0) return false;
    const view = std.unicode.Utf8View.init(path) catch return false;
    var it = view.iterator();
    while (it.nextCodepoint()) |cp| if (cp < 0x20 or (cp >= 0x7f and cp <= 0x9f)) return false;
    return true;
}

fn parseHex(comptime n: usize, text: []const u8) ?[n]u8 {
    if (text.len != 2 * n) return null;
    var out: [n]u8 = undefined;
    _ = std.fmt.hexToBytes(&out, text) catch return null;
    return out;
}

/// One small file fetched whole into memory.
fn fetchOne(a: Allocator, client: *std.http.Client, auth: Auth, repo: []const u8, sha: []const u8, path: []const u8) ![]u8 {
    return getJson(a, client, auth, try std.fmt.allocPrint(a, "{s}/{s}/resolve/{s}/{s}", .{ auth.endpoint, repo, sha, try single.encodeUrlPath(a, path) }), config_json_bytes);
}

/// One bounded hub answer, with its decompressed bytes capped independently of the transfer encoding.
fn getJson(a: Allocator, client: *std.http.Client, auth: Auth, url: []const u8, limit: usize) ![]u8 {
    const uri = std.Uri.parse(url) catch return error.HubUnreachable;
    var req: std.http.Client.Request = undefined;
    var redirect_buf: [8 << 10]u8 = undefined;
    var response = auth.send(client, &req, .GET, uri, .{}, &redirect_buf) catch |e| return if (e == error.HubDenied) e else error.HubUnreachable;
    defer req.deinit();
    if (response.head.status != .ok) return error.HubStatus;
    const window: []u8 = if (response.head.content_encoding == .identity) &.{} else try a.alloc(u8, std.compress.flate.max_window_len);
    var transfer: [64]u8 = undefined;
    var decompress: std.http.Decompress = undefined;
    const reader = response.readerDecompressing(&transfer, &decompress, window);
    return readCapped(a, reader, limit);
}

fn readCapped(a: Allocator, reader: anytype, limit: usize) ![]u8 {
    var body: std.ArrayList(u8) = .empty;
    errdefer body.deinit(a);
    var chunk: [16 << 10]u8 = undefined;
    while (true) {
        const n = reader.readSliceShort(&chunk) catch return error.HubUnreachable;
        if (n == 0) return body.toOwnedSlice(a);
        if (n > limit -| body.items.len) return error.HubTooLarge;
        try body.appendSlice(a, chunk[0..n]);
    }
}

test "an LFS oid names its sha256 with or without the sha256: prefix" {
    const want: [32]u8 = @splat(0xa5);
    const hex = std.fmt.bytesToHex(want, .lower);
    try std.testing.expectEqualSlices(u8, &want, &lfsDigest(&hex).?);
    try std.testing.expectEqualSlices(u8, &want, &lfsDigest("sha256:" ++ hex).?);
    try std.testing.expect(lfsDigest("sha1:abc") == null and lfsDigest(hex[1..]) == null);
}

test "a revision is one URL path segment, and only a 40-hex sha names a snapshot" {
    for ([_][]const u8{ "main", "v1.0", "refs-pr-1", "my_branch", "0123456789abcdef0123456789abcdef01234567" }) |r| try std.testing.expect(revisionOk(r));
    for ([_][]const u8{ "", "..", "../main", "a/b", "main?x=1", "a%2Fb", "x..y" }) |r| try std.testing.expect(!revisionOk(r));
    try std.testing.expect(hub.hexSha("0123456789abcdefABCDEF0123456789abcdef01"));
    for ([_][]const u8{ "", "main", "0123456789abcdef0123456789abcdef0123456", "0123456789abcdef0123456789abcdef012345678", "../456789abcdef0123456789abcdef0123456789" }) |s| try std.testing.expect(!hub.hexSha(s));
}

test "security: identity bodies fail only above each Hub metadata cap" {
    for ([_]usize{ 1 << 20, 16 << 20 }) |limit| {
        const body = try std.testing.allocator.alloc(u8, limit + 1);
        defer std.testing.allocator.free(body);
        @memset(body, 'A');
        for ([_]usize{ limit - 1, limit }) |length| {
            var reader: std.Io.Reader = .fixed(body[0..length]);
            const got = try readCapped(std.testing.allocator, &reader, limit);
            defer std.testing.allocator.free(got);
            try std.testing.expectEqualSlices(u8, body[0..length], got);
        }
        var reader: std.Io.Reader = .fixed(body);
        try std.testing.expectError(error.HubTooLarge, readCapped(std.testing.allocator, &reader, limit));
    }
}

test "security: Day-0 pull refusal reasons redact credentials and terminal controls" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const auth: Auth = .{ .bearer = "Bearer fixture-day0-secret" };
    const clean = try safeReason(a, "Day-0 does not implement config key \"fixture-day0-secret\"", auth);
    try std.testing.expect(std.mem.indexOf(u8, clean, "fixture-day0-secret") == null);
    const ctrl = try safeReason(a, "bad\x1b[31mkey", auth);
    try std.testing.expectEqualStrings("[unprintable reason]", ctrl);
}
