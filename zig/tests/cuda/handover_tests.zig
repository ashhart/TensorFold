//! #2349's gate across processes: a kept state written by the store's own disk writer into a sealed bundle, then in
//! a new process checked, read back, restored and resumed. Its full digest (every attention row, the Mamba states,
//! the head's rows, the last hidden row, the logits and the first token) must equal a fresh pass's, in this process
//! and in the one that wrote it.
const std = @import("std");
const nemotron = @import("nemotron");
const api = @import("engine_api");
const cuda_disk = @import("cuda_disk");
const check = @import("check.zig");
const resume_tests = @import("resume_tests.zig");
const pc = api.prompt_cache;
const rows = pc.rows;
const bundle = api.handover_bundle;
const reuse = nemotron.reuse;
const F = nemotron.native;

/// Both processes key the store alike; a foreign build is the HTTP gate's case, not this one's.
const identity: u64 = 0x2349_6861_6e64_6f76;
const id_hex = "23490000000000000000000000002349";
const token_sha256 = "2349234923492349234923492349234923492349234923492349234923492349";

const vtable: pc.Snapshots.VTable = .{
    .bytes = F.snap_bytes,
    .save = F.snap_save,
    .restore = F.snap_restore,
    .drop = F.snap_drop,
    .rows = &cuda_disk.image,
    .charged = if (@hasDecl(F, "snap_charged")) F.snap_charged else null,
    .spare = if (@hasDecl(F, "snap_spare")) F.snap_spare else null,
    .reuses = if (@hasDecl(F, "snap_reuses")) F.snap_reuses else null,
};

fn options(root: []const u8) rows.Options {
    return .{ .root = root, .identity = identity, .cap = std.math.maxInt(u64), .floor = 0, .daily = std.math.maxInt(u64), .lookahead = 1, .sync_writes = true };
}

const Run = struct {
    ids: []u32,
    e: *nemotron.Engine,
    h: *nemotron.Head,
    target: reuse.Target,

    fn init(gpu: check.Gpu, model: []const u8, ids_path: []const u8) !*Run {
        const gpa = gpu.gpa;
        const r = try gpa.create(Run);
        errdefer gpa.destroy(r);
        var list: std.ArrayList(u32) = .empty;
        errdefer list.deinit(gpa);
        const text = try std.Io.Dir.cwd().readFileAlloc(gpu.io, ids_path, gpa, .limited(64 << 20));
        defer gpa.free(text);
        var it = std.mem.tokenizeAny(u8, text, ", \n");
        while (it.next()) |t| try list.append(gpa, try std.fmt.parseInt(u32, t, 10));
        if (list.items.len < 3000) return error.PromptTooShort;
        const e = try nemotron.Engine.init(gpa, gpu.io, gpu.ctx, model, null, .{ .context = 16384, .mtp = true, .graphs = false, .sampling = null, .segments = 1 });
        errdefer e.deinit();
        const h = try nemotron.Head.init(e);
        r.* = .{ .ids = try list.toOwnedSlice(gpa), .e = e, .h = h, .target = .{ .e = e, .head = h, .ctx = gpu.ctx } };
        _ = try reuse.slots(&r.target, 16);
        return r;
    }

    fn deinit(r: *Run, gpa: std.mem.Allocator) void {
        r.h.deinit();
        r.e.deinit();
        gpa.free(r.ids);
        gpa.destroy(r);
    }

    fn fresh(r: *Run, gpa: std.mem.Allocator) ![32]u8 {
        return resume_tests.digest(gpa, r.e, r.h, r.ids.len, try r.e.prefillFrom(r.ids, 0, null, r.h, null, null));
    }

    fn family(r: *Run) pc.Snapshots {
        return .{ .ptr = &r.target, .vtable = &vtable };
    }
};

const Keeper = struct {
    store: *pc.Store,
    ids: []const u32,
    kept: bool = false,
    fn call(ctx: *anyopaque, at: u32) void {
        const k: *Keeper = @ptrCast(@alignCast(ctx));
        k.kept = k.store.keep(k.ids, at, null, &.{}, &.{}) or k.kept;
    }
};

/// `handover-save DIR MODEL IDS [AT]`: the prompt's state kept at row AT (default: five before its end), as a server keeps it, written
/// by the store's disk writer into `DIR/.<id>.part`, sealed into `DIR/<id>`; the fresh digest into `DIR/fresh.hex`.
pub fn save(gpu: check.Gpu, dir: []const u8, model: []const u8, ids_path: []const u8, at_text: []const u8) !void {
    const gpa = gpu.gpa;
    const io = gpu.io;
    const r = try Run.init(gpu, model, ids_path);
    defer r.deinit(gpa);
    const fresh = try r.fresh(gpa);
    const fresh_path = try std.fs.path.join(gpa, &.{ dir, "fresh.hex" });
    defer gpa.free(fresh_path);
    try std.Io.Dir.cwd().createDirPath(io, dir);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = fresh_path, .data = &std.fmt.bytesToHex(fresh, .lower) });
    const part = try bundle.partPath(gpa, dir, id_hex);
    defer gpa.free(part);
    std.Io.Dir.cwd().deleteTree(io, part) catch {};
    try bundle.prepare(io, gpa, dir, part);
    var store = pc.Store.init(gpa, r.family(), .{ .lookahead = 1, .min_prompt = 0 }, 8 << 30);
    const disk = try rows.attach(gpa, &store, options(part));
    const at: u32 = if (at_text.len > 0) try std.fmt.parseInt(u32, at_text, 10) else @intCast(r.ids.len - 5);
    if (at == 0 or at >= r.ids.len) return error.MarkOutOfRange;
    var keeper: Keeper = .{ .store = &store, .ids = r.ids };
    const marks = [_]u32{at};
    _ = try r.e.prefillFrom(r.ids, 0, null, r.h, null, .{ .at = &marks, .ctx = &keeper, .call = Keeper.call });
    try check.expect(keeper.kept, "the store kept no state at {d}", .{at});
    const deadline = rows.write.nowNs() + 120 * std.time.ns_per_s;
    while (rows.write.pending(disk) and rows.write.nowNs() < deadline) _ = rows.write.step(disk);
    _ = rows.write.drain(disk, deadline);
    try check.expect(disk.states.items.len == 1 and disk.counts.failed == 0, "{d} states written, {d} failed", .{ disk.states.items.len, disk.counts.failed });
    const written_at = disk.states.items[0].at;
    var store_name: [16]u8 = undefined;
    @memcpy(&store_name, std.fs.path.basename(disk.dir));
    store.deinit();
    disk.deinit();
    try bundle.seal(io, gpa, dir, part, .{ .id = id_hex, .token_sha256 = token_sha256, .identity = identity, .store = &store_name, .model = model, .tokens = written_at, .created_ms = 0, .expires_ms = std.math.maxInt(i64), .files = &.{} });
    std.debug.print("RESULT handover save: a state at {d} of {d} tokens sealed into {s}/{s}, fresh digest {s}\n", .{ written_at, r.ids.len, dir, id_hex, std.fmt.bytesToHex(fresh[0..8].*, .lower) });
}

/// `handover-load DIR MODEL IDS`, a new process: the bundle checked, its state read and restored over another
/// prompt's rows, the prompt resumed; the digest against this process's fresh pass and the writer's.
pub fn load(gpu: check.Gpu, dir: []const u8, model: []const u8, ids_path: []const u8) !void {
    const gpa = gpu.gpa;
    const io = gpu.io;
    const r = try Run.init(gpu, model, ids_path);
    defer r.deinit(gpa);
    const fresh = try r.fresh(gpa);
    const fresh_path = try std.fs.path.join(gpa, &.{ dir, "fresh.hex" });
    defer gpa.free(fresh_path);
    const theirs = try std.Io.Dir.cwd().readFileAlloc(io, fresh_path, gpa, .limited(128));
    defer gpa.free(theirs);
    try check.expect(std.mem.eql(u8, theirs, &std.fmt.bytesToHex(fresh, .lower)), "a fresh pass differs between the two processes", .{});
    const bundle_dir = try std.fs.path.join(gpa, &.{ dir, id_hex });
    defer gpa.free(bundle_dir);
    var detail: [128]u8 = undefined;
    const checked = try bundle.verify(io, gpa, bundle_dir, identity, token_sha256, 1, &detail);
    defer checked.deinit();
    const disk = try rows.Rows.open(gpa, r.family(), options(bundle_dir));
    defer disk.deinit();
    const i = disk.best(r.ids, &.{}, &.{}, 0) orelse return error.HandoverNoState;
    const at = disk.states.items[i].at;
    try check.expect(at == checked.value.tokens, "the bundle's state is at {d}, its manifest says {d}", .{ at, checked.value.tokens });
    const saved = try rows.read.read(disk, i);
    defer vtable.drop(&r.target, saved);
    const other = try gpa.dupe(u32, r.ids);
    defer gpa.free(other);
    std.mem.reverse(u32, other);
    _ = try r.e.prefillFrom(other, 0, null, r.h, null, null); // every row the prompt reads holds another prompt's
    try reuse.restore(&r.target, null, saved);
    const got = try resume_tests.digest(gpa, r.e, r.h, r.ids.len, try r.e.prefillFrom(r.ids, at, null, r.h, null, null));
    const same = std.mem.eql(u8, &got, &fresh);
    std.debug.print("RESULT handover load: read {d} tokens from the bundle, resumed {d} more; digest {s} the fresh pass's and the writer's\n", .{ at, r.ids.len - at, if (same) "equal to" else "DIFFERENT FROM" });
    try check.expect(same, "the resumed pass's digest differs from the fresh one", .{});
    std.debug.print("PASS handover: a state handed between processes resumes to the same full digest as a fresh pass\n", .{});
}
