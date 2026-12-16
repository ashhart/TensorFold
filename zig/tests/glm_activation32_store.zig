//! Prompt cache Store + Backend integration, glm_disk.image rows, cross-dtype and corrupt snapshot file gates.
const std = @import("std");
const platform = @import("sys");
const mtl = @import("metal");
const tf = @import("tensorfold");
const lanes = @import("lanes");
const api = @import("engine_api");
const glm_host = @import("glm_host");
const glm_disk = glm_host.glm_disk;
const cfg = tf.glm.config;
const eng_mod = tf.glm.engine;
const slots_mod = tf.glm.slots;
const backend_mod = tf.glm.backend;
const snapshot = tf.glm.snapshot;
const snapshot_file = tf.glm.snapshot_file;
const fix = @import("glm_activation32_fixture.zig");
const eng_h = @import("glm_activation32_engine.zig");
const check = eng_h.check;

const StoreBridge = struct {
    store: *api.prompt_cache.Store,
    fn grow(ctx: *anyopaque, saved: *anyopaque, extra: u64) bool {
        const b: *@This() = @ptrCast(@alignCast(ctx));
        return b.store.grow(saved, extra);
    }
    fn expire(ctx: *anyopaque, saved: *anyopaque) void {
        const b: *@This() = @ptrCast(@alignCast(ctx));
        b.store.expired(saved);
    }
    fn borrowed(ctx: *anyopaque, saved: *anyopaque) bool {
        const b: *@This() = @ptrCast(@alignCast(ctx));
        return b.store.borrowed(saved);
    }
};

fn makeStore(a: std.mem.Allocator, back: *backend_mod.Backend, budget: u64) api.prompt_cache.Store {
    const B = backend_mod.Backend;
    const rules: api.prompt_cache.Rules = .{ .lookahead = 1, .planned = true, .min_prompt = 0 };
    return api.prompt_cache.Store.init(a, .{
        .ptr = back,
        .vtable = &.{
            .bytes = B.snapBytes,
            .save = B.snapSave,
            .restore = B.snapRestore,
            .drop = B.snapDrop,
            .charged = B.snapCharged,
            .write = B.snapWrite,
            .read = B.snapRead,
            .forget = B.snapForget,
            .forget_checked = B.snapForgetChecked,
            .reclaim = B.snapReclaim,
            .rows = &glm_disk.image,
        },
    }, rules, budget);
}

fn prefillWithStore(a: std.mem.Allocator, back: *backend_mod.Backend, store: ?*api.prompt_cache.Store, prompt: []const u32, starts: []const u32, mark_at: u32) !struct { pick: u32, cached: u32, saved: ?*anyopaque } {
    var stream = try lanes.Stream.init(a, .{ .id = "s", .prompt = prompt, .max_new = 4, .drafts = true, .chunks = starts });
    defer stream.deinit(a);
    var lk_entry: ?*api.prompt_cache.Entry = null;
    if (store) |st_p| {
        const lk = try st_p.lookup(a, prompt, mark_at, &.{}, starts, &.{});
        defer a.free(lk.marks);
        lk_entry = lk.entry;
        if (lk.entry) |ent| {
            stream.reuse.saved = ent.saved;
            stream.reuse.at = ent.at;
        }
    }
    errdefer if (lk_entry) |ent| store.?.release(ent);
    const fs = try back.beginPrompt(&stream);
    if (lk_entry) |ent| store.?.resumed(ent, prompt, true);
    var at = fs.at;
    const P: u32 = @intCast(prompt.len);
    var kept_saved: ?*anyopaque = null;
    while (at < P) {
        const stop = if (mark_at > at and mark_at < P) mark_at else P;
        const n = back.promptRows(at, stop);
        try back.chunkPrompt(&stream, fs.slot, at, n);
        at += n;
        if (at == mark_at and store != null) {
            _ = store.?.keep(prompt, at, &stream, starts, &.{});
            if (store.?.entries.items.len > 0) kept_saved = store.?.entries.items[store.?.entries.items.len - 1].saved;
        }
    }
    try back.finishPrompt(&stream);
    const pick = eng_mod.Engine.u32s(back.sl.e.sc.picks, 1)[0];
    const cached = stream.cached;
    back.backend().release(&stream);
    return .{ .pick = pick, .cached = cached, .saved = kept_saved };
}

fn testStoreAndDiskImage(rc: *eng_h.RunCtx) !void {
    const c = fix.synthConfig(.f32);
    const seed = rc.seed + 700;
    var se = try eng_h.SynthEngine.init(rc.a, rc.device, rc.queue, rc.k_f32, c, 1024, seed, .{ .eh_bf16 = true });
    defer se.deinit();
    var sl = try slots_mod.Slots.init(rc.a, &se.e, 2);
    defer sl.deinit(rc.a);
    var back = backend_mod.Backend{ .gpa = rc.a, .sl = &sl };
    defer back.deinit();
    var store = makeStore(rc.a, &back, 64 << 20);
    defer store.deinit();
    var bridge = StoreBridge{ .store = &store };
    sl.grow = .{ .ctx = &bridge, .f = StoreBridge.grow };
    sl.expire = .{ .ctx = &bridge, .f = StoreBridge.expire };
    sl.borrowed = .{ .ctx = &bridge, .f = StoreBridge.borrowed };
    var p1: [24]u32 = undefined;
    for (&p1, 0..) |*t, i| t.* = @intCast((i * 17 + 3) % c.vocab);
    const starts = [_]u32{16};
    const r0 = try prefillWithStore(rc.a, &back, &store, &p1, &starts, 16);
    try check(r0.cached == 0 and store.counts.hits == 0 and store.counts.kept == 1, "first keep must miss and keep 1", .{});
    var p_hit = p1;
    p_hit[17] = (p_hit[17] + 11) % c.vocab;
    const r_hit = try prefillWithStore(rc.a, &back, &store, &p_hit, &starts, 16);
    try check(r_hit.cached == 16 and store.counts.hits == 1, "reuse with matching lookahead must hit (cached={d} hits={d})", .{ r_hit.cached, store.counts.hits });
    rc.stats.cache_hits += 1;
    rc.stats.tokens_reused += r_hit.cached;
    var p_miss = p1;
    p_miss[16] = (p_miss[16] + 13) % c.vocab;
    const r_miss = try prefillWithStore(rc.a, &back, &store, &p_miss, &starts, 16);
    try check(r_miss.cached == 0 and store.counts.hits == 1, "editing lookahead token[16] must miss", .{});
    const r_off = try prefillWithStore(rc.a, &back, null, &p_hit, &starts, 16);
    try check(r_off.cached == 0 and r_off.pick == r_hit.pick, "cache-off control must match resumed pick", .{});
    var ps: std.ArrayList(api.prompt_cache.rows.image.Part) = .empty;
    defer ps.deinit(rc.a);
    try glm_disk.image.parts(&back, 16, &ps, rc.a);
    const whole_bytes = api.prompt_cache.rows.image.imageBytes(ps.items);
    try check(whole_bytes == snapshot.bytes(&c, 16, false), "glm_disk.image parts total mismatch", .{});
    var ranges: std.ArrayList(api.prompt_cache.rows.image.Range) = .empty;
    defer ranges.deinit(rc.a);
    var off_r: u64 = 0;
    for (ps.items) |pt| {
        try ranges.append(rc.a, .{ .off = off_r, .len = pt.bytes });
        off_r += pt.bytes;
    }
    const img_buf = try rc.a.alloc(u8, @intCast(whole_bytes));
    defer rc.a.free(img_buf);
    const saved_entry = store.entries.items[0].saved;
    try glm_disk.image.gather(&back, saved_entry, ranges.items, img_buf);
    const blank_saved = try glm_disk.image.blank(&back, 16);
    try glm_disk.image.scatter(&back, blank_saved, ranges.items, img_buf);
    const img_whole = try rc.a.alloc(u8, @intCast(whole_bytes));
    defer rc.a.free(img_whole);
    try glm_disk.image.gather(&back, blank_saved, ranges.items, img_whole);
    try check(std.mem.eql(u8, img_buf, img_whole), "glm_disk gather->blank->scatter->gather round-trip mismatch", .{});
    var dir_buf: [160]u8 = undefined;
    const dir = try std.fmt.bufPrintSentinel(&dir_buf, "/tmp/tf-glm-l2-learn-{d}", .{platform.c.getpid()}, 0);
    _ = platform.c.mkdir(dir, 0o700);
    defer {
        var fbuf: [240]u8 = undefined;
        if (snapshot.path(&fbuf, dir, 0x1234, 0)) |fp| _ = platform.c.unlink(fp) else |_| {}
        _ = platform.c.rmdir(dir);
    }
    try backend_mod.Backend.snapWrite(&back, blank_saved, dir, 0x1234);
    var se2 = try eng_h.SynthEngine.init(rc.a, rc.device, rc.queue, rc.k_f32, c, 1024, seed, .{ .eh_bf16 = true });
    defer se2.deinit();
    var sl2 = try slots_mod.Slots.init(rc.a, &se2.e, 1);
    defer sl2.deinit(rc.a);
    var back2 = backend_mod.Backend{ .gpa = rc.a, .sl = &sl2 };
    defer back2.deinit();
    const loaded = try backend_mod.Backend.snapRead(&back2, dir, 0x1234, 16);
    defer backend_mod.Backend.snapDrop(&back2, loaded);
    var s2 = try lanes.Stream.init(rc.a, .{ .id = "reopen", .prompt = &p_hit, .max_new = 4, .drafts = true, .reuse = .{ .saved = loaded, .at = 16 } });
    defer s2.deinit(rc.a);
    const fs2 = try back2.beginPrompt(&s2);
    try check(s2.cached == 16 and fs2.at == 16, "reopened learned state must restore at 16", .{});
    try back2.chunkPrompt(&s2, fs2.slot, 16, 8);
    try back2.finishPrompt(&s2);
    const reopen_pick = eng_mod.Engine.u32s(se2.e.sc.picks, 1)[0];
    try check(reopen_pick == r_off.pick, "reopened learned state pick differs from fresh", .{});
    back2.backend().release(&s2);
    backend_mod.Backend.snapDrop(&back, blank_saved);
    const leg: u64 = 0xabcdef0123456789;
    var se_bf = try eng_h.SynthEngine.init(rc.a, rc.device, rc.queue, rc.k_bf16, fix.synthConfig(.bf16), 64, seed, .{ .mixed = false });
    defer se_bf.deinit();
    const pol_bf0 = glm_disk.withPolicy(leg, &se_bf.e);
    const pol_bf1 = glm_disk.withPolicy(leg, &se_bf.e);
    const pol_f32 = glm_disk.withPolicy(leg, &se.e);
    try check(pol_bf0 == pol_bf1 and pol_bf0 != pol_f32 and se_bf.e.k.source_hash != se.e.k.source_hash, "withPolicy / source_hash mode separation failed", .{});
    rc.stats.cases += 8;
}

fn writeRawChecked(path: [:0]const u8, head: snapshot_file.Head, body: []const u8) !void {
    const fd = platform.c.open(path, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(platform.c.mode_t, 0o600));
    if (fd < 0) return error.TestFile;
    defer _ = platform.c.close(fd);
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    const hb = std.mem.asBytes(&head);
    h.update(hb);
    h.update(body);
    const dig = h.finalResult();
    _ = platform.c.write(fd, hb.ptr, hb.len);
    _ = platform.c.write(fd, body.ptr, body.len);
    _ = platform.c.write(fd, &dig, dig.len);
}

fn testCrossDtypeAndCorruption(rc: *eng_h.RunCtx) !void {
    const c_bf = fix.synthConfig(.bf16);
    const c_f32 = fix.synthConfig(.f32);
    var se_bf = try eng_h.SynthEngine.init(rc.a, rc.device, rc.queue, rc.k_bf16, c_bf, 512, rc.seed + 720, .{ .mixed = false });
    defer se_bf.deinit();
    var se_f32 = try eng_h.SynthEngine.init(rc.a, rc.device, rc.queue, rc.k_f32, c_f32, 512, rc.seed + 721, .{});
    defer se_f32.deinit();
    var sl_bf = try slots_mod.Slots.init(rc.a, &se_bf.e, 1);
    defer sl_bf.deinit(rc.a);
    var sl_f32 = try slots_mod.Slots.init(rc.a, &se_f32.e, 1);
    defer sl_f32.deinit(rc.a);
    const p8 = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    const dummy_buf = try rc.device.buffer(64, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
    defer dummy_buf.deinit();
    var foreign_f32 = snapshot.Snap{ .id = 777, .at = 4, .buf = dummy_buf, .bytes = 64, .activation = .f32 };
    var foreign_bf = snapshot.Snap{ .id = 778, .at = 4, .buf = dummy_buf, .bytes = 64, .activation = .bf16 };
    try sl_bf.begin(0, &p8, true);
    try sl_bf.snaps.put(rc.a, foreign_f32.id, &foreign_f32);
    defer _ = sl_bf.snaps.fetchRemove(foreign_f32.id);
    try check(sl_bf.restore(0, foreign_f32.id) == error.SnapshotDtypeMismatch, "f32 snap in bf16 Slots must fail SnapshotDtypeMismatch", .{});
    try check(sl_bf.slots[0].s.pos == 0, "failed cross-dtype restore mutated bf16 slot pos", .{});
    sl_bf.release(0);
    try sl_f32.begin(0, &p8, true);
    try sl_f32.snaps.put(rc.a, foreign_bf.id, &foreign_bf);
    defer _ = sl_f32.snaps.fetchRemove(foreign_bf.id);
    try check(sl_f32.restore(0, foreign_bf.id) == error.SnapshotDtypeMismatch, "bf16 snap in f32 Slots must fail SnapshotDtypeMismatch", .{});
    try check(sl_f32.slots[0].s.pos == 0, "failed cross-dtype restore mutated f32 slot pos", .{});
    sl_f32.release(0);
    var pbuf: [160]u8 = undefined;
    var part_buf: [176]u8 = undefined;
    const fpath = try eng_h.makeTempPath(&pbuf, "snapfile", 1);
    const part_path = try std.fmt.bufPrintSentinel(&part_buf, "{s}.part", .{fpath}, 0);
    defer _ = platform.c.unlink(fpath);
    const body = "same-size-body-16";
    var out: [body.len]u8 = undefined;
    try snapshot_file.writeTyped(fpath, 16, .bf16, body);
    try check(platform.c.open(part_path, .{ .ACCMODE = .RDONLY }, @as(platform.c.mode_t, 0)) < 0, ".part file must not remain", .{});
    try snapshot_file.readTyped(fpath, 16, .bf16, &out);
    try check(std.mem.eql(u8, &out, body), "bf16 snap file round-trip mismatch", .{});
    try check(snapshot_file.readTyped(fpath, 16, .f32, &out) == error.SnapshotRead, "same-size bf16 file must fail f32 readTyped", .{});
    try snapshot_file.writeTyped(fpath, 16, .f32, body);
    try snapshot_file.readTyped(fpath, 16, .f32, &out);
    try check(snapshot_file.readTyped(fpath, 16, .bf16, &out) == error.SnapshotRead, "same-size f32 file must fail bf16 readTyped", .{});
    const bad_heads = [_]snapshot_file.Head{
        .{ .magic = 0x12345678, .version = 2, .at = 16, .reserved = 1, .bytes = body.len },
        .{ .version = 1, .at = 16, .reserved = 1, .bytes = body.len },
        .{ .version = 2, .at = 16, .reserved = 0, .bytes = body.len },
        .{ .version = 2, .at = 17, .reserved = 1, .bytes = body.len },
        .{ .version = 2, .at = 16, .reserved = 1, .bytes = body.len + 1 },
    };
    for (bad_heads) |bh| {
        try writeRawChecked(fpath, bh, body);
        try check(snapshot_file.readTyped(fpath, 16, .f32, &out) == error.SnapshotRead, "header-only corruption with valid SHA-256 must fail SnapshotRead", .{});
    }
    try snapshot_file.writeTyped(fpath, 16, .f32, body);
    {
        const fd = platform.c.open(fpath, .{ .ACCMODE = .RDWR }, @as(platform.c.mode_t, 0));
        if (fd < 0) return error.TestFile;
        defer _ = platform.c.close(fd);
        var b0: [1]u8 = .{0};
        _ = platform.c.pread(fd, &b0, 1, @sizeOf(snapshot_file.Head) + 2);
        b0[0] ^= 0x01;
        _ = platform.c.pwrite(fd, &b0, 1, @sizeOf(snapshot_file.Head) + 2);
    }
    try check(snapshot_file.readTyped(fpath, 16, .f32, &out) == error.SnapshotRead, "flipped payload byte must fail SnapshotRead", .{});
    try snapshot_file.writeTyped(fpath, 16, .f32, body);
    {
        const fd = platform.c.open(fpath, .{ .ACCMODE = .RDWR }, @as(platform.c.mode_t, 0));
        if (fd < 0) return error.TestFile;
        defer _ = platform.c.close(fd);
        var b0: [1]u8 = .{0};
        const end_off: isize = @sizeOf(snapshot_file.Head) + body.len + 31;
        _ = platform.c.pread(fd, &b0, 1, end_off);
        b0[0] ^= 0x80;
        _ = platform.c.pwrite(fd, &b0, 1, end_off);
    }
    try check(snapshot_file.readTyped(fpath, 16, .f32, &out) == error.SnapshotRead, "flipped SHA-256 trailer must fail SnapshotRead", .{});
    try snapshot_file.writeTyped(fpath, 16, .f32, body);
    {
        const fd = platform.c.open(fpath, .{ .ACCMODE = .RDWR }, @as(platform.c.mode_t, 0));
        if (fd < 0) return error.TestFile;
        defer _ = platform.c.close(fd);
        _ = platform.c.lseek(fd, 0, platform.c.SEEK.END);
        _ = platform.c.write(fd, "Z", 1);
    }
    try check(snapshot_file.readTyped(fpath, 16, .f32, &out) == error.SnapshotRead, "trailing byte must fail SnapshotRead", .{});
    {
        const fd = platform.c.open(fpath, .{ .ACCMODE = .RDWR }, @as(platform.c.mode_t, 0));
        if (fd < 0) return error.TestFile;
        defer _ = platform.c.close(fd);
        _ = platform.c.ftruncate(fd, @sizeOf(snapshot_file.Head) + 4);
    }
    try check(snapshot_file.readTyped(fpath, 16, .f32, &out) == error.SnapshotRead, "truncated body must fail SnapshotRead", .{});
    try check(sl_f32.readSnap(901, 4, fpath) == error.SnapshotRead and !sl_f32.snaps.contains(901), "failed readSnap must not enroll id", .{});
    try snapshot_file.writeTyped(fpath, 16, .f32, body);
    try snapshot_file.readTyped(fpath, 16, .f32, &out);
    try check(std.mem.eql(u8, &out, body), "valid reread after corruptions must succeed", .{});
    rc.stats.cases += 14;
}

pub fn run(rc: *eng_h.RunCtx) !void {
    try testStoreAndDiskImage(rc);
    try testCrossDtypeAndCorruption(rc);
    std.debug.print("PASS store/disk/cross-dtype/corrupt (hits={d} reused={d})\n", .{ rc.stats.cache_hits, rc.stats.tokens_reused });
}
