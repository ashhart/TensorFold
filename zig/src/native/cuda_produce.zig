//! #1594 step 2b on the GB10: serve --mcdma-produce LINK exports handoff requests' Qwen3.8-27B states over MKVH.
const std = @import("std");
const builtin = @import("builtin");
const api = @import("engine_api");
const fabric = @import("fabric");
const lanes = @import("lanes");
const qwen35 = @import("qwen35");
const reuse = qwen35.reuse;
const hs = fabric.hybrid_state;
const hx = fabric.hybrid_export;
const producer = fabric.producer;
const pc = api.prompt_cache;
const Handoff = api.LaneHost.Export.Handoff;

/// Tokens to an attention page row: the Mac's pull (native/qwen27_remote.zig) plans the same.
const block: u32 = 16;

/// One recorded export: the family's host copy, the prompt it holds, and the export's layers and sources over it.
const Held = struct { copy: *reuse.Copy, arena: std.heap.ArenaAllocator, exp: producer.Export, name: [32]u8 };

/// The producer: a listen mailbox, its serving thread, and the exports it holds until the decoder closes them.
pub const Produce = struct {
    gpa: std.mem.Allocator,
    target: *reuse.Target,
    box: fabric.mailbox.Mailbox,
    reg: ?fabric.registration.Registration = null, // MODE poll: the listen daemon sends staged replies only to a service
    link: []const u8,
    table: producer.Table,
    serving: producer.Serving,
    thread: std.Thread = undefined,
    held: std.AutoHashMapUnmanaged([16]u8, *Held) = .empty,
    lock: std.atomic.Mutex = .unlocked, // `held`: the engine thread adds, the serving thread releases

    pub fn exporter(p: *Produce) api.LaneHost.Export.Exporter {
        return .{ .ptr = p, .snapshots = .{ .ptr = p, .vtable = &.{ .bytes = bytes, .save = save, .restore = restore, .drop = drop } }, .exported = exported, .failed = failed };
    }

    /// Stops serving and frees every export still held (after the lane host stopped: no export comes in).
    pub fn stop(p: *Produce) void {
        if (comptime builtin.os.tag != .linux) return; // `open` makes none off Linux
        p.serving.stop.store(true, .release);
        p.thread.join();
        var it = p.held.valueIterator();
        while (it.next()) |h| release(p, h.*);
        p.held.deinit(p.gpa);
        if (p.reg) |*r| r.close();
        p.serving.deinit();
        p.table.deinit();
        p.box.close();
        p.gpa.destroy(p);
    }

    fn run(p: *Produce) void {
        var done: std.ArrayList([]const u8) = .empty;
        defer done.deinit(p.gpa);
        var since: u64 = 0;
        while (!p.serving.stop.load(.acquire)) {
            p.table.expire() catch {}; // exports age out and are freed while the link is down too
            p.table.takeFinished(&done) catch {};
            for (done.items) |name| reap(p, name);
            done.clearRetainingCapacity();
            if (!p.attached(&since)) continue;
            // a new connection's offer clears the mailbox's words: Service.next counts from 1 again before it reads
            if (p.serving.service.next(std.time.ns_per_ms) catch return) |req|
                p.serving.responder.handle(req.seq, req.payload) catch |err| p.serving.responder.failed(req.seq, err) catch return;
        }
    }

    /// Registered with the listen daemon; a dropped registration (the link went down) is retried each second.
    fn attached(p: *Produce, since: *u64) bool {
        if (p.reg) |*r| {
            if (r.alive()) return true;
            r.close();
            p.reg = null;
            std.log.warn("mcdma handoff: the listen daemon dropped the service on link {s}; attaching again", .{p.link});
        }
        const now = fabric.words.nowNs();
        if (now - since.* < std.time.ns_per_s) {
            fabric.words.pause(std.time.ns_per_ms);
            return false;
        }
        since.* = now;
        p.reg = fabric.registration.Registration.attach(p.link) catch return false;
        std.log.info("mcdma handoff: attached to the listen daemon on link {s}", .{p.link});
        return true;
    }

    fn reap(p: *Produce, name: []const u8) void {
        var id: [16]u8 = undefined;
        _ = std.fmt.hexToBytes(&id, name) catch return; // a failed handoff's entry holds no copy
        while (!p.lock.tryLock()) std.atomic.spinLoopHint();
        const got = p.held.fetchRemove(id);
        p.lock.unlock();
        _ = p.serving.responder.checksums.remove(id); // CLOSE removes it; an expired export's would stay
        if (got) |kv| release(p, kv.value);
    }

    fn release(p: *Produce, h: *Held) void {
        if (h.exp.frames.len > 0) p.gpa.free(h.exp.frames); // the responder planned them with this allocator at OPEN
        reuse.dropCopy(p.target.e, h.copy);
        h.arena.deinit();
        p.gpa.destroy(h);
    }

    /// A host copy whatever the device: the export reads it in place.
    fn save(ptr: *anyopaque, owner: ?*anyopaque, at: u32) anyerror!pc.Saved {
        const p: *Produce = @ptrCast(@alignCast(ptr));
        const s: *lanes.Stream = @ptrCast(@alignCast(owner orelse return error.NoStream));
        const cache = p.target.caches.get(s) orelse return error.UnknownStream;
        return @ptrCast(try reuse.saveCache(p.target.e, cache, at, &.{}, false, null)); // its own copy, not the lanes' spares
    }

    fn bytes(ptr: *anyopaque, at: u32) u64 {
        const p: *Produce = @ptrCast(@alignCast(ptr));
        return reuse.bytes(p.target, at);
    }

    fn restore(_: *anyopaque, _: ?*anyopaque, _: pc.Saved) anyerror!void {
        return error.ExportsAreNotRestored;
    }

    fn drop(ptr: *anyopaque, saved: pc.Saved) void {
        const p: *Produce = @ptrCast(@alignCast(ptr));
        reuse.dropCopy(p.target.e, @ptrCast(@alignCast(saved)));
    }

    fn exported(ptr: *anyopaque, h: Handoff, tokens: []const u32, saved: pc.Saved) void {
        const p: *Produce = @ptrCast(@alignCast(ptr));
        const copy: *reuse.Copy = @ptrCast(@alignCast(saved));
        record(p, h, tokens, copy) catch |err| {
            reuse.dropCopy(p.target.e, copy);
            failed(p, h, @errorName(err));
        };
    }

    fn record(p: *Produce, h: Handoff, tokens: []const u32, copy: *reuse.Copy) !void {
        if (copy.format != .bf16) return error.Fp8KvCachesAreNotExported;
        const at: u32 = @intCast(tokens.len);
        const plan: hx.Plan = .{ .g = hs.qwen27, .s = hx.qwen27, .at = at, .block = block, .order = .cuda };
        try plan.check(); // the decoder's prefix is whole page rows
        if (copy.dev != null or copy.len != hs.qwen27.bytes(at)) return error.HybridGeometryDiffers;
        const held = try p.gpa.create(Held);
        errdefer p.gpa.destroy(held);
        held.* = .{ .copy = copy, .arena = .init(p.gpa), .exp = undefined, .name = undefined };
        errdefer held.arena.deinit();
        const a = held.arena.allocator();
        const built = try hx.build(a, plan, copy.host.bytes[0..@intCast(copy.len)]);
        held.exp = .{ .backend = .cuda, .handoff = h.id, .tokens = try a.dupe(u32, tokens), .first_token = 0, .tokens_per_row = block, .layers = built.layers, .sources = built.sources };
        _ = std.fmt.bufPrint(&held.name, "{x}", .{&h.id}) catch unreachable;
        {
            while (!p.lock.tryLock()) std.atomic.spinLoopHint();
            defer p.lock.unlock();
            const slot = try p.held.getOrPut(p.gpa, h.id);
            if (slot.found_existing) return error.HandoffHeld; // a reused id: the export already held stays
            slot.value_ptr.* = held;
        }
        p.table.addSized(h.id, &held.name, .{ .ready = &held.exp }, copy.len) catch |err| {
            while (!p.lock.tryLock()) std.atomic.spinLoopHint();
            _ = p.held.remove(h.id); // the caller frees the copy; the arena and Held go with the errdefers
            p.lock.unlock();
            return err;
        };
    }

    fn failed(ptr: *anyopaque, h: Handoff, reason: []const u8) void {
        const p: *Produce = @ptrCast(@alignCast(ptr));
        const why = if (std.mem.eql(u8, reason, "HeldExportsFull")) "the producer already holds TF_PRODUCE_HELD_GIB of exports; it refuses more until the decoder closes some" else reason;
        std.log.warn("mcdma handoff {x}: no export ({s})", .{ &h.id, why });
        p.table.add(h.id, "failed", .{ .failed = why }) catch {};
    }
};

/// --mcdma-produce on a CUDA Host during openWith. False: the family refused the link (openWith returns null).
pub fn attach(h: anytype, comptime F: type, gpa: std.mem.Allocator, loaded: anytype, o: api.Open, a: std.mem.Allocator, bound: ?*const @import("core").checkpoint_identity.Bound, problem: *[]const u8) !bool {
    const link = o.remote_prefill.produce orelse return true;
    h.produce = try open(F, gpa, a, loaded, link, bound.?, problem) orelse return false;
    return true;
}

/// The producer for Qwen3.8-27B on CUDA, its geometry and the loaded checkpoint's name checked first; else null.
pub fn open(comptime F: type, gpa: std.mem.Allocator, a: std.mem.Allocator, loaded: anytype, link: []const u8, bound: *const @import("core").checkpoint_identity.Bound, problem: *[]const u8) !?*Produce {
    if (comptime F != qwen35.native or builtin.os.tag != .linux) {
        problem.* = if (F != qwen35.native) "--mcdma-produce exports Qwen3.8-27B (qwen3_5) states only (#1594 step 2b)" else "--mcdma-produce runs on Linux, beside mcdma-rpcd's listen daemon";
        return null;
    }
    const t: *reuse.Target = loaded.target;
    if (reuse.formatOf(t.e) != .bf16) {
        problem.* = "--mcdma-produce exports bf16 KV caches: serve without --kv-cache fp8";
        return null;
    }
    if (!fits(t.e)) {
        problem.* = "--mcdma-produce: this checkpoint's state is not Qwen3.8-27B's hybrid geometry";
        return null;
    }
    const model = try bindCheckpoint(a, bound, problem) orelse return null;
    const p = try gpa.create(Produce);
    errdefer gpa.destroy(p);
    const cap = @import("sys").environment.read(u64, "TF_PRODUCE_HELD_GIB", 32) catch {
        problem.* = "--mcdma-produce: TF_PRODUCE_HELD_GIB is malformed; the line above names its forms";
        return error.InvalidEnvironment;
    };
    p.* = .{ .gpa = gpa, .target = t, .box = undefined, .link = link, .table = .{ .gpa = gpa, .ttl_ns = 120 * std.time.ns_per_s, .clock = fabric.words.nowNs, .cap_bytes = cap << 30 }, .serving = undefined };
    p.box = fabric.mailbox.Mailbox.openListen(link) catch |err| {
        problem.* = "--mcdma-produce: no mcdma-rpcd listen daemon serves that link (start `mcdma-rpcd listen` first)";
        return err;
    };
    errdefer p.box.close();
    p.reg = fabric.registration.Registration.attach(link) catch |err| {
        problem.* = "--mcdma-produce: the listen daemon refused the service (another holds the link, or it is not running)";
        return err;
    };
    errdefer if (p.reg) |*r| r.close();
    std.log.info("mcdma handoff: attached to the listen daemon on link {s}", .{link});
    p.serving.init(gpa, &p.box, fabric.words.native, &p.table, model);
    p.thread = try std.Thread.spawn(.{}, Produce.run, .{p});
    std.log.info("mcdma handoff: exporting Qwen3.8-27B states as MKVH protocol 2 on link {s}", .{link});
    return p;
}

/// The production startup geometry gate, also checked against the pinned published configs on the host.
pub fn fits(e: *const qwen35.Engine) bool {
    return reuse.layoutOf(e, block).total() == hs.qwen27.bytes(block);
}

/// Resolves `bound`'s hand-off name for producer publication, explaining refusal in `problem.*` and returning null.
pub fn bindCheckpoint(a: std.mem.Allocator, bound: *const @import("core").checkpoint_identity.Bound, problem: *[]const u8) !?[]const u8 {
    return bound.name(a) catch |err| {
        problem.* = try std.fmt.allocPrint(a, "--mcdma-produce: no hand-off name binds the checkpoint this server loaded ({s}): a file changed since the load began, or a shard cannot be read or checked", .{@errorName(err)});
        return null;
    };
}

fn writeTestShard(io: std.Io, dir: std.Io.Dir, byte: u8) !void {
    const head = "{\"m.w.weight\":{\"dtype\":\"U8\",\"shape\":[64],\"data_offsets\":[0,64]}}";
    var buf: [8 + head.len + 64]u8 = undefined;
    std.mem.writeInt(u64, buf[0..8], head.len, .little);
    @memcpy(buf[8..][0..head.len], head);
    @memset(buf[8 + head.len ..], byte);
    try dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = &buf });
}

test "cuda_produce: TFQ3 folder is refused at producer publication" {
    const t = std.testing;
    const core = @import("core");
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"hidden_size\": 8}" });
    try writeTestShard(io, tmp.dir, 1);
    var hdr: [16]u8 = @splat(0);
    const tfq3 = @import("tfq3_format");
    std.mem.writeInt(u32, hdr[0..4], tfq3.magic_nonmoe, .little);
    std.mem.writeInt(u32, hdr[4..8], tfq3.format_version, .little);
    std.mem.writeInt(u32, hdr[8..12], 1, .little);
    try tmp.dir.writeFile(io, .{ .sub_path = "pw_v3_tables.bin", .data = "PWV3" });
    try tmp.dir.writeFile(io, .{ .sub_path = "dense.tffpw", .data = &hdr });
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    var bound = try core.checkpoint_identity.Bound.stamp(t.allocator, io, dir);
    defer bound.deinit();
    var problem: []const u8 = "";
    try t.expectEqual(@as(?[]const u8, null), try bindCheckpoint(a, &bound, &problem));
    try t.expect(std.mem.indexOf(u8, problem, "Tfq3HandoffUnsupported") != null);
}

test "cuda_produce: pre-load and post-load in-place A->B->A rewrites never misname consumed bytes" {
    const t = std.testing;
    const core = @import("core");
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"hidden_size\": 8}" });
    try writeTestShard(io, tmp.dir, 1);
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    const want_a = try core.checkpoint_identity.fullWithCache(t.allocator, io, dir, null);
    const want_name = try std.fmt.allocPrint(a, "checkpoint-{x}", .{want_a[0..8]});

    // Post-open A->B->A: openModelBound pins A; rewrite before get() still serves A.
    {
        var bound = try core.checkpoint_identity.Bound.stamp(t.allocator, io, dir);
        defer bound.deinit();
        var ck = try core.Checkpoint.openModelBound(t.allocator, io, &bound);
        defer ck.close();
        const f = try tmp.dir.openFile(io, "model.safetensors", .{ .mode = .read_write });
        defer f.close(io);
        var orig: [512]u8 = undefined;
        const n = try f.readPositionalAll(io, &orig, 0);
        var mod: [512]u8 = undefined;
        @memcpy(mod[0..n], orig[0..n]);
        mod[n - 1] ^= 0xff;
        try f.writePositionalAll(io, mod[0..n], 0);
        try t.expectEqualSlices(u8, &@as([64]u8, @splat(1)), (try ck.get("m.w.weight")).bytes);
        try f.writePositionalAll(io, orig[0..n], 0);
        var problem: []const u8 = "";
        if (try bindCheckpoint(a, &bound, &problem)) |got| {
            try t.expectEqualStrings(want_name, got);
        } else {
            try t.expect(std.mem.indexOf(u8, problem, "CheckpointChanged") != null);
        }
    }

    // Pre-load A->B->A: openModelBound detects tamper and poisons Bound; restore A still refuses publication.
    {
        var bound = try core.checkpoint_identity.Bound.stamp(t.allocator, io, dir);
        defer bound.deinit();
        const f = try tmp.dir.openFile(io, "model.safetensors", .{ .mode = .read_write });
        defer f.close(io);
        var orig: [512]u8 = undefined;
        const n = try f.readPositionalAll(io, &orig, 0);
        var mod: [512]u8 = undefined;
        @memcpy(mod[0..n], orig[0..n]);
        mod[n - 1] ^= 0xff;
        try f.writePositionalAll(io, mod[0..n], 0);
        try t.expectError(error.CheckpointChanged, core.Checkpoint.openModelBound(t.allocator, io, &bound));
        try f.writePositionalAll(io, orig[0..n], 0);
        var problem: []const u8 = "";
        try t.expectEqual(@as(?[]const u8, null), try bindCheckpoint(a, &bound, &problem));
        try t.expect(std.mem.indexOf(u8, problem, "CheckpointChanged") != null);
    }
}
