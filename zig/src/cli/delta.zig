//! The `delta` command: packs what changed between two models, and builds the new one from the old and the pack.
const std = @import("std");
const hub = @import("hub.zig");
const locks = @import("sys").folder_lock;
const names = @import("checkpoint_config").index;
const tfdelta = @import("tfdelta");
const Allocator = std.mem.Allocator;
const Environ = std.process.Environ.Map;
const Io = std.Io;

pub const usage =
    \\usage: tensorfold delta diff OLD NEW -o PACK.tfdelta [--json]
    \\       tensorfold delta apply OLD PACK.tfdelta -o NEW [--expect SHA256] [--json]
    \\
    \\diff writes a pack with only what changed from OLD to NEW, and prints NEW's digest.
    \\apply builds NEW from OLD and the pack, and checks every file before the new folder gets its name.
    \\
    \\OLD and diff's NEW are model folders, or models in the Hugging Face cache: owner/name[@revision].
    \\
    \\  -o, --out PATH      the pack or folder to make; nothing already there is ever replaced
    \\  --expect SHA256     refuse a pack that makes any other model than the one with this digest
    \\  --json              print one line of JSON
    \\
;

pub const Diff = struct { old: []const u8, new: []const u8, out: []const u8, json: bool };
pub const Apply = struct { old: []const u8, pack: []const u8, out: []const u8, expect: ?tfdelta.Digest, json: bool };
pub const Command = union(enum) { help, diff: Diff, apply: Apply };

/// Why words were refused: the word at fault, if one is, and what is wrong with it.
pub const Refusal = struct { word: []const u8 = "", reason: []const u8 = "" };

/// The words after `delta`. Null, with the reason in `why`, for any other form.
pub fn parseArgs(args: []const []const u8, why: *Refusal) ?Command {
    for (args) |arg| if (is(arg, "--help") or is(arg, "-h")) return .help;
    if (args.len == 0) return refused(why, "", "diff or apply comes first");
    const making = is(args[0], "diff");
    if (!making and !is(args[0], "apply")) return refused(why, args[0], " is neither diff nor apply");
    var paths: [2][]const u8 = undefined;
    var count: usize = 0;
    var out: ?[]const u8 = null;
    var expect: ?tfdelta.Digest = null;
    var json = false;
    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (is(arg, "--json")) {
            json = true;
        } else if (valueOf(args, &i, "-o") orelse valueOf(args, &i, "--out")) |value| {
            if (out != null) return refused(why, "", "-o is given twice");
            if (value.len == 0 or value[0] == '-') return refused(why, "", "-o takes a path");
            out = value;
        } else if (valueOf(args, &i, "--expect")) |value| {
            if (making) return refused(why, "", "--expect belongs to apply");
            if (expect != null) return refused(why, "", "--expect is given twice");
            expect = digestFrom(value) orelse return refused(why, value, " is no SHA-256 digest: --expect takes 64 hex digits");
        } else if (arg.len == 0 or arg[0] == '-') {
            return refused(why, arg, if (arg.len == 0) "a path is empty" else " is not an option of tensorfold delta");
        } else if (count == paths.len) {
            return refused(why, arg, " is one path too many");
        } else {
            paths[count] = arg;
            count += 1;
        }
    }
    if (count < paths.len) return refused(why, "", if (making) "diff takes two models, OLD and NEW" else "apply takes the model OLD and a pack");
    const place = out orelse return refused(why, "", if (making) "-o says where the pack goes" else "-o says where the new model goes");
    if (making) return .{ .diff = .{ .old = paths[0], .new = paths[1], .out = place, .json = json } };
    return .{ .apply = .{ .old = paths[0], .pack = paths[1], .out = place, .expect = expect, .json = json } };
}

fn is(a: []const u8, b: []const u8) bool {
    return std.mem.eql(u8, a, b);
}

fn refused(why: *Refusal, word: []const u8, reason: []const u8) ?Command {
    why.* = .{ .word = word, .reason = reason };
    return null;
}

/// What `args[i]` sets `name` to: the text after its '=', else the next word, empty when none is left.
fn valueOf(args: []const []const u8, i: *usize, name: []const u8) ?[]const u8 {
    const arg = args[i.*];
    if (!std.mem.startsWith(u8, arg, name)) return null;
    if (arg.len > name.len) return if (arg[name.len] == '=') arg[name.len + 1 ..] else null;
    i.* += 1;
    return if (i.* < args.len) args[i.*] else "";
}

/// 64 hex digits, with or without the `sha256:` in front that other tools print.
fn digestFrom(text: []const u8) ?tfdelta.Digest {
    const prefix = "sha256:";
    const digits = if (std.mem.startsWith(u8, text, prefix)) text[prefix.len..] else text;
    var out: tfdelta.Digest = undefined;
    if (digits.len != 2 * out.len) return null;
    _ = std.fmt.hexToBytes(&out, digits) catch return null;
    return out;
}

/// Runs one delta command: 0 when it is done, 1 when it is refused or fails, 2 for words it does not take.
pub fn run(gpa: Allocator, io: Io, out: *Io.Writer, err: *Io.Writer, env: ?*const Environ, args: []const []const u8) !u8 {
    var why: Refusal = .{};
    const command = parseArgs(args, &why) orelse {
        try err.print("tensorfold delta: {s}{s}\n\n{s}", .{ why.word, why.reason, usage });
        return 2;
    };
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    var job: Job = .{ .gpa = gpa, .a = arena.allocator(), .io = io, .err = err, .env = env };
    // Printing comes after the work, so a closed pipe is never told as a pack or model that was not made.
    switch (command) {
        .help => try out.writeAll(usage),
        .diff => |c| {
            const made = job.diff(c) catch |e| return job.report(out, e, c.json);
            try printDiff(out, c, made);
        },
        .apply => |c| {
            const built = job.apply(c) catch |e| return job.report(out, e, c.json);
            try printApply(out, c, built);
        },
    }
    return 0;
}

/// A model folder, held so that no other TensorFold command changes or removes it meanwhile.
const Model = struct {
    dir: Io.Dir,
    /// The real path, to keep results out of it.
    path: []const u8,
    lease: ?locks.Lease,

    fn close(self: Model, io: Io) void {
        self.dir.close(io);
        if (self.lease) |lease| lease.release();
    }
};

/// Where a result goes: a folder that exists, the new name in it, and the hidden name it is built under.
const Place = struct { dir: Io.Dir, name: []const u8, hidden: []const u8 };

/// `missing` counts the weight files that NEW's own index names and NEW lacks.
const Made = struct { pack: tfdelta.Summary, missing: usize };
const Built = struct { files: tfdelta.Report, id: tfdelta.Digest, target: tfdelta.Digest };

const Job = struct {
    gpa: Allocator,
    a: Allocator,
    io: Io,
    err: *Io.Writer,
    env: ?*const Environ,
    /// The sentence for the error being returned, when it needs more than its own name.
    why: ?[]const u8 = null,

    fn diff(self: *Job, c: Diff) !Made {
        const old = try self.open(c.old);
        defer old.close(self.io);
        const new = try self.open(c.new);
        defer new.close(self.io);
        const place = try self.placeFor(c.out, &.{ old, new });
        defer place.dir.close(self.io);
        const old_bytes = try self.measure(c.old, old.dir);
        const new_bytes = try self.measure(c.new, new.dir);
        const missing = self.missingWeights(new.dir) catch 0;
        if (missing > 0) self.note("note: {s} lacks {d} of the weight files its index names, and so will what the pack makes\n", .{ c.new, missing });
        self.note("reading {s} ({Bi:.2}) and {s} ({Bi:.2}); a large model takes minutes\n", .{ c.old, old_bytes, c.new, new_bytes });
        const pack = tfdelta.diff(self.gpa, self.io, old.dir, new.dir, place.dir, place.name) catch |e| {
            if (e == error.CorruptPack) return self.refuse(e, "the pack did not read back as it was written, so it was removed: check the disk and the memory", .{});
            return self.failed(e, c.out, place, new_bytes);
        };
        return .{ .pack = pack, .missing = missing };
    }

    fn apply(self: *Job, c: Apply) !Built {
        const old = try self.open(c.old);
        defer old.close(self.io);
        const place = try self.placeFor(c.out, &.{old});
        defer place.dir.close(self.io);
        var pack = tfdelta.Pack.open(self.gpa, self.io, Io.Dir.cwd(), c.pack) catch |e| return self.badPack(e, c.pack);
        defer pack.close(self.io);
        const target = pack.header.target;
        const bytes = pack.contents.target.bytes();
        self.note("building {s} ({Bi:.2}); a large model takes minutes\n", .{ c.out, bytes });
        var wrong: []const u8 = "";
        const files = tfdelta.apply(self.gpa, self.io, &pack, c.expect orelse target, old.dir, place.dir, place.name, &wrong) catch |e| switch (@as(anyerror, e)) {
            error.WrongTarget => return self.refuse(e, "{s} makes the model with digest {s}, not the one --expect names", .{ c.pack, &hex(target) }),
            error.WrongBase => {
                const text = "{s} is not the model this pack starts from: its {s} is missing or differs. The pack needs the model with digest {s}";
                return self.refuse(e, text, .{ c.old, wrong, &hex(pack.header.source) });
            },
            error.CorruptPack => return self.badPack(e, c.pack),
            error.TargetMismatch => return self.refuse(e, "{s} builds files that do not match its own digests, so nothing was kept", .{c.pack}),
            else => return self.failed(e, c.out, place, bytes),
        };
        return .{ .files = files, .id = pack.id, .target = target };
    }

    /// Sets the sentence `report` prints, and returns the error whose name goes with it.
    fn refuse(self: *Job, e: anyerror, comptime text: []const u8, args: anytype) anyerror {
        self.why = std.fmt.allocPrint(self.a, text, args) catch return error.OutOfMemory;
        return e;
    }

    /// One failed command: its sentence on stderr, or as JSON on stdout.
    fn report(self: *Job, out: *Io.Writer, e: anyerror, json: bool) !u8 {
        const why = self.why orelse @errorName(e);
        if (json) {
            try std.json.Stringify.value(.{ .ok = false, .code = @errorName(e), .@"error" = why }, .{}, out);
            try out.writeByte('\n');
        } else try self.err.print("tensorfold delta: {s}\n", .{why});
        return 1;
    }

    /// A line for whoever waits, on stderr at once. The work goes on without one.
    fn note(self: *Job, comptime text: []const u8, args: anytype) void {
        self.err.print(text, args) catch return;
        self.err.flush() catch {};
    }

    fn open(self: *Job, named: []const u8) !Model {
        const path = try self.find(named);
        const lease: ?locks.Lease = locks.hold(self.a, path, false) catch |e| switch (e) {
            error.Busy => return self.refuse(e, "another TensorFold process is changing {s}; try again once it is done", .{named}),
            error.OutOfMemory => return e,
            // Some network file systems have no locks. A file that changes while it is read is still refused.
            error.Unlockable => null,
        };
        errdefer if (lease) |held| held.release();
        const dir = Io.Dir.cwd().openDir(self.io, path, .{}) catch |e| return self.refuse(e, "{s} cannot be opened ({t})", .{ path, e });
        errdefer dir.close(self.io);
        return .{ .dir = dir, .path = try dir.realPathFileAlloc(self.io, ".", self.a), .lease = lease };
    }

    /// The folder `named` is, or the cached snapshot of the model it names. A folder that is there wins.
    fn find(self: *Job, named: []const u8) ![]const u8 {
        if (hub.isDir(self.io, named)) return named;
        const stat = Io.Dir.cwd().statFile(self.io, named, .{}) catch return self.cached(named);
        if (stat.kind == .directory) return self.refuse(error.AccessDenied, "{s} cannot be opened", .{named});
        return self.refuse(error.NotDir, "{s} is a file, and a model is a folder: put a single-file model in a folder of its own", .{named});
    }

    fn cached(self: *Job, named: []const u8) ![]const u8 {
        const at = std.mem.indexOfScalar(u8, named, '@');
        const repo = named[0 .. at orelse named.len];
        const revision = if (at) |i| named[i + 1 ..] else null;
        const valid = if (revision) |r| hub.revisionOk(r) else true;
        if (!valid or !hub.isRepoIdLike(repo)) return self.refuse(error.FileNotFound, "there is no folder {s}, and that is not a model id (owner/name[@revision])", .{named});
        const root = try hub.cacheDir(self.a, self.env, null);
        if (try hub.cachedSnapshotRev(self.a, self.io, root, repo, revision)) |path| return path;
        return self.refuse(error.FileNotFound, "{s} is neither a folder nor in the cache at {s}; to download it: tensorfold pull {s}", .{ named, root, named });
    }

    fn placeFor(self: *Job, out: []const u8, models: []const Model) !Place {
        const name = std.fs.path.basename(out);
        const hidden = tfdelta.stagingName(self.a, name) catch |e| switch (e) {
            error.UnsupportedPath => return self.refuse(e, "-o {s} needs a last part that is a plain, visible name", .{out}),
            error.OutOfMemory => return e,
        };
        const folder = std.fs.path.dirname(out) orelse ".";
        const dir = Io.Dir.cwd().openDir(self.io, folder, .{}) catch |e| return self.refuse(e, "the folder {s} for the result cannot be opened ({t})", .{ folder, e });
        errdefer dir.close(self.io);
        const real = try dir.realPathFileAlloc(self.io, ".", self.a);
        for (models) |model| {
            if (within(real, model.path)) return self.refuse(error.OutputInsideModel, "{s} would land inside the model {s} and change it", .{ out, model.path });
        }
        return .{ .dir = dir, .name = name, .hidden = hidden };
    }

    /// The bytes a model's files hold. Finding a file no pack can hold here names the model and the file.
    fn measure(self: *Job, named: []const u8, dir: Io.Dir) !u64 {
        var wrong: []const u8 = "";
        const files = tfdelta.paths(self.a, self.io, dir, &wrong) catch |e| switch (@as(anyerror, e)) {
            error.EmptyCheckpoint => return self.refuse(e, "{s} holds no files", .{named}),
            error.UnsupportedEntry => return self.refuse(e, "{s} holds {s}, which is neither a file nor a plain folder", .{ named, wrong }),
            error.UnsupportedPath => {
                // Such a name can hold control characters or broken UTF-8.
                const shown = std.zig.fmtString(wrong);
                const left = std.ascii.endsWithIgnoreCase(wrong, ".tensorfold-rollback");
                if (left) return self.refuse(e, "{s} holds {f}, left by a rollback that stopped; finish it with: tensorfold slide rollback {s}", .{ named, shown, named });
                return self.refuse(e, "{s} holds a name no pack can: {f}. Names must be printable ASCII that Windows can store too", .{ named, shown });
            },
            else => return self.refuse(e, "{s} cannot be listed ({t})", .{ named, e }),
        };
        var total: u64 = 0;
        for (files) |path| total +|= (try dir.statFile(self.io, path, .{})).size;
        return total;
    }

    /// How many weight files the folder's own index names that are not there, as after a download that stopped.
    fn missingWeights(self: *Job, dir: Io.Dir) !usize {
        const text = try dir.readFileAlloc(self.io, "model.safetensors.index.json", self.a, .limited(64 << 20));
        const map = try names.weightMap(try std.json.parseFromSliceLeaky(std.json.Value, self.a, text, .{}));
        var seen: std.StringHashMapUnmanaged(void) = .empty;
        var missing: usize = 0;
        for (map.values()) |file| {
            if ((try seen.getOrPut(self.a, file.string)).found_existing) continue;
            if (dir.statFile(self.io, file.string, .{})) |_| {} else |_| missing += 1;
        }
        return missing;
    }

    fn badPack(self: *Job, e: anyerror, path: []const u8) anyerror {
        return switch (e) {
            error.FileNotFound => self.refuse(e, "there is no pack {s}", .{path}),
            error.NotDeltaPack => self.refuse(e, "{s} is not a .tfdelta pack", .{path}),
            error.UnsupportedPackVersion => self.refuse(e, "{s} has a newer format than this build reads; update TensorFold", .{path}),
            error.CorruptPack, error.IndexTooLarge => self.refuse(e, "{s} is damaged; fetch it again", .{path}),
            else => self.refuse(e, "{s} cannot be read ({t})", .{ path, e }),
        };
    }

    /// Errors either command can end with. `needed` is about the most room the result can take.
    fn failed(self: *Job, e: anyerror, out: []const u8, place: Place, needed: u64) anyerror {
        const folder = std.fs.path.dirname(out) orelse ".";
        return switch (e) {
            error.DestinationExists => self.refuse(e, "{s} is already there, and nothing is ever replaced; choose another name", .{out}),
            error.StagingExists => self.refuse(e, "{s}/{s} is there, from a run that stopped or is still going; if none is, delete it and try again", .{ folder, place.hidden }),
            error.CheckpointChanged => self.refuse(e, "a model file changed while it was read, so nothing was made; try again once nothing writes to it", .{}),
            error.NoSpaceLeft, error.DiskQuota => self.refuse(e, "{s} has no room for up to {Bi:.2}; what was written has been removed", .{ folder, needed }),
            else => self.refuse(e, "{s} was not made ({t})", .{ out, e }),
        };
    }
};

/// Whether `path` is `folder` or lies in it. Both are real paths.
fn within(path: []const u8, folder: []const u8) bool {
    if (!std.mem.startsWith(u8, path, folder)) return false;
    return path.len == folder.len or std.fs.path.isSep(path[folder.len]) or std.fs.path.isSep(folder[folder.len - 1]);
}

fn hex(digest: tfdelta.Digest) [2 * @sizeOf(tfdelta.Digest)]u8 {
    return std.fmt.bytesToHex(digest, .lower);
}

fn printDiff(out: *Io.Writer, c: Diff, made: Made) !void {
    const pack = made.pack;
    if (c.json) {
        try std.json.Stringify.value(.{
            .ok = true,
            .path = c.out,
            .id = &hex(pack.id),
            .source_sha256 = &hex(pack.source),
            .target_sha256 = &hex(pack.target),
            .pack_bytes = pack.pack_bytes,
            .target_bytes = pack.target_bytes,
            .copied = pack.copied,
            .patched = pack.patched,
            .added = pack.added,
            .dropped = pack.dropped,
            .unreadable_weight_files = pack.unreadable,
            .missing_weight_files = made.missing,
            .durable = pack.durable,
        }, .{}, out);
        return out.writeByte('\n');
    }
    try out.print("wrote {s}: {Bi:.2} for a model of {Bi:.2}\n", .{ c.out, pack.pack_bytes, pack.target_bytes });
    try out.writeAll("               parts       model        pack\n");
    const rows = [_]tfdelta.Tally{ pack.copied, pack.patched, pack.added, pack.dropped };
    for (rows, [_][]const u8{ "unchanged", "patched", "new", "dropped" }) |row, what| {
        if (row.ops > 0) try out.print("  {s:<9}{d:>9} {Bi:>11.2} {Bi:>11.2}\n", .{ what, row.ops, row.bytes, row.payload_bytes });
    }
    if (pack.unreadable > 0) {
        try out.print("weight files without a readable tensor table, as when a copy stops early: {d}\n", .{pack.unreadable});
    }
    try out.print("digest of {s}: {s}\n", .{ c.old, &hex(pack.source) });
    try out.print("digest of {s}: {s}\n", .{ c.new, &hex(pack.target) });
    try out.print("to build it: tensorfold delta apply {s} {s} -o NEW --expect {s}\n", .{ c.old, c.out, &hex(pack.target) });
    if (!pack.durable) try unconfirmed(out, c.out);
}

fn printApply(out: *Io.Writer, c: Apply, built: Built) !void {
    const files = built.files;
    if (c.json) {
        try std.json.Stringify.value(.{
            .ok = true,
            .path = c.out,
            .id = &hex(built.id),
            .target_sha256 = &hex(built.target),
            .files = files.files,
            .bytes = files.bytes,
            .expected = c.expect != null,
            .durable = files.durable,
        }, .{}, out);
        return out.writeByte('\n');
    }
    try out.print("built {s}: {Bi:.2}, every file checked ({d})\n", .{ c.out, files.bytes, files.files });
    try out.print("digest of {s}: {s}\n", .{ c.out, &hex(built.target) });
    if (c.expect == null) {
        try out.writeAll("checked against the pack's own digest, which rules out damage but not a swapped pack; --expect takes a digest you trust\n");
    }
    if (!files.durable) try unconfirmed(out, c.out);
}

/// The folder the result is in could not be flushed, though the result itself was.
fn unconfirmed(out: *Io.Writer, path: []const u8) !void {
    try out.print("{s} is complete, but its folder could not be flushed: a power cut now may lose its name\n", .{path});
}
