//! The production paged disk codec over actual GLM leases and host-owned bytes behind the CUDA ABI.
const std = @import("std");
const glm = @import("glm");
const cuda = @import("cuda");
const core = @import("core");
const codec = @import("page_bridge");
const raw = glm.page_disk;
const rec = @import("test_support/glm_snap_driver.zig").Driver;
const Fixture = @import("test_support/glm_snap_fixture.zig").Fixture;
const t = std.testing;
fn download(dst: ?*anyopaque, src: u64, n: usize) callconv(.c) cuda.abi.Result {
    @memcpy(@as([*]u8, @ptrCast(dst.?))[0..n], rec.bytes(src, n));
    return 0;
}
fn upload(dst: u64, src: ?*const anyopaque, n: usize) callconv(.c) cuda.abi.Result {
    @memcpy(rec.bytes(dst, n), @as([*]const u8, @ptrCast(src.?))[0..n]);
    return 0;
}
fn device(out: *cuda.abi.Device) callconv(.c) cuda.abi.Result {
    out.* = 0;
    return 0;
}
fn attribute(out: *c_int, _: cuda.abi.DeviceAttribute, _: cuda.abi.Device) callconv(.c) cuda.abi.Result {
    out.* = 0;
    return 0;
}
var driver_version: c_int = 13000;
fn version(out: *c_int) callconv(.c) cuda.abi.Result {
    out.* = driver_version;
    return 0;
}
fn name(out: [*]u8, len: c_int, _: cuda.abi.Device) callconv(.c) cuda.abi.Result {
    if (len < 9) return 1;
    @memcpy(out[0..9], "recorded\x00");
    return 0;
}
fn paged(f: *Fixture, d: *const cuda.Driver, ptr: u64, page: u64, ids: []const u32) !glm.forward.State {
    var w: glm.weights.Weights = undefined;
    w.config = f.e.c;
    w.share = f.e.share;
    var layers: [2]glm.weights.Layer = undefined;
    layers[0].mixer = .{ .mla = undefined };
    layers[1].mixer = .{ .kda = undefined };
    w.layers = &layers;
    var st = try glm.forward.State.initPaged(t.allocator, d, &w, 16448, .{ .kv = ptr, .pages = glm.pages.tableLen(16448), .page_bytes = page });
    st.pages = ids;
    st.capacity = ids.len * 512;
    return st;
}
test "page disk GLM: raw pages and shared-prefix recurrence leases round-trip through the production native codec" {
    var d = rec.init();
    d.api.cuCtxGetDevice = device;
    d.api.cuDeviceGetAttribute = attribute;
    d.api.cuDeviceGetName = name;
    d.api.cuDriverGetVersion = version;
    d.api.cuMemcpyDtoH_v2 = download;
    d.api.cuMemcpyHtoD_v2 = upload;
    for ([_]bool{ false, true }) |mtp| {
        var f: Fixture = undefined;
        try f.init(&d, 0, 1, mtp);
        defer f.deinit();
        const page = 2 * (512 * f.e.c.kv_lora * 2 + 128 * f.e.c.i_dim * 2);
        var arena = try cuda.DeviceBuffer.alloc(&d, 8 * page);
        defer arena.free();
        const ids = [_]u32{ 5, 2, 7, 0, 4, 1, 3, 6 };
        var st = try paged(&f, &d, arena.ptr, page, &ids);
        f.seq.st.deinit();
        f.seq.st = st;
        f.e.capacity = st.capacity;
        f.e.share_pages = true;
        var p: glm.pages.Pages = undefined;
        p.page = page;
        p.layout = .{ .fixed_bytes = 0, .token_bytes = page / 512, .page_tokens = 512, .snap_bytes = 0 };
        p.pool = try core.kv_pool.Pool.init(t.allocator, 8, page);
        defer p.pool.deinit();
        p.arena = arena;
        f.e.pages = &p;
        f.e.settings = .{};
        f.e.m = undefined;
        f.e.m.tiled = false;
        f.e.m.mm.prompt_fixed_k = false;
        f.e.m.index = null;
        f.e.m.dsel = false;
        f.e.m.dscore = null;
        f.e.m.moe_direct = false;
        f.e.m.experts.fact = 0;
        f.e.m.experts.wide_tile = false;
        f.e.m.tfq5_prefill = .fp16;
        f.e.page_kernel_digest = @splat(0);
        const baseline_profile = try raw.runtime(&f.e);
        driver_version += 1;
        try t.expect(!std.mem.eql(u8, &baseline_profile, &(try raw.runtime(&f.e))));
        driver_version -= 1;
        f.e.settings.kv_live_half = true;
        try t.expect(!std.mem.eql(u8, &baseline_profile, &(try raw.runtime(&f.e))));
        f.e.settings.kv_live_half = false;
        f.e.m.experts.fact = 1;
        try t.expect(!std.mem.eql(u8, &baseline_profile, &(try raw.runtime(&f.e))));
        f.e.m.experts.fact = 0;
        try t.expectEqual(baseline_profile, try raw.runtime(&f.e));
        try f.e.prepareSnapshots(3 * f.e.stateBytes(2048));
        try f.mark(2048, if (mtp) 2053 else 0, 0x57);
        @memset(rec.bytes(arena.ptr, arena.len), 0xA7);
        const id = try f.e.keepState();
        var source: glm.engine.Kept = .{ .id = id, .at = 2048 };
        var bridge: codec.Bridge = .{ .e = &f.e };
        const c = bridge.codec();
        const bytes = try t.allocator.alloc(u8, @intCast(try c.state_size.?(c.ctx, &source)));
        defer t.allocator.free(bytes);
        var off: usize = 0;
        while (off < bytes.len) {
            const n = @min(page, bytes.len - off);
            try c.read_state.?(c.ctx, &source, off, bytes[off..][0..n]);
            off += n;
        }
        const saved = try c.state_blank.?(c.ctx, 2048, bytes.len);
        defer glm.native.snap_drop(&f.e, saved);
        const k: *glm.engine.Kept = @ptrCast(@alignCast(saved));
        try t.expectEqual(@as(usize, 4), f.e.snaps.get(k.id).?.shared);
        off = 0;
        while (off < bytes.len) {
            const n = @min(page, bytes.len - off);
            try c.write_state.?(c.ctx, saved, off, bytes[off..][0..n]);
            off += n;
        }
        try c.state_finish.?(c.ctx, saved);
        try t.expectEqual(try raw.header(&f.e, id), try raw.header(&f.e, k.id));
        const check = try t.allocator.alloc(u8, page);
        defer t.allocator.free(check);
        off = 0;
        while (off < bytes.len) {
            const n = @min(page, bytes.len - off);
            try c.read_state.?(c.ctx, saved, off, check[0..n]);
            try t.expectEqualSlices(u8, bytes[off..][0..n], check[0..n]);
            off += n;
        }
        try c.read_page(c.ctx, 5, check);
        @memset(rec.bytes(arena.ptr + 5 * page, page), 0);
        try c.write_page(c.ctx, 5, check);
        try t.expectEqualSlices(u8, check, rec.bytes(arena.ptr + 5 * page, page));
        const bad = try c.state_blank.?(c.ctx, 2048, bytes.len);
        defer glm.native.snap_drop(&f.e, bad);
        const h: *align(1) raw.Header = @ptrCast(bytes[8..].ptr);
        h.world = 2;
        try t.expectError(error.PageDiskState, c.write_state.?(c.ctx, bad, 0, bytes[0..@min(page, bytes.len)]));
        try t.expectError(error.PageDiskRange, raw.transfer(&f.e, 0, .page_take, 8, 0, check));
        try t.expectError(error.PageDiskRank, raw.transfer(&f.e, 1, .page_take, 0, 0, check));
        try t.expectError(error.PageDiskRange, raw.transfer(&f.e, 0, .page_take, 0, std.math.maxInt(u64), check));
        f.e.dropState(id);
        _ = &st;
    }
}

test {
    _ = @import("glm_page_disk_wire_host.zig");
}

test "page disk GLM: shared memory is off by default, takes whole GiB, needs shared pages and refuses --confidential" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest;
    const api = @import("engine_api");
    const env = @import("sys").env;
    const variable = "TF_KV_PAGE_SHM";
    const before = if (std.c.getenv(variable)) |v| try t.allocator.dupeSentinel(u8, std.mem.span(v), 0) else null;
    defer {
        if (before) |v| {
            _ = env.setenv(variable, v, 1);
            t.allocator.free(v);
        } else _ = env.unsetenv(variable);
    }
    const o: api.Open = .{ .dir = "checkpoint", .model_type = "glm5_next" };
    var closed = o;
    closed.confidential = true;
    var why: []const u8 = "";
    _ = env.unsetenv(variable);
    try t.expect(!codec.wanted(glm.native, true, o) and codec.accepts(glm.native, true, o, &why));
    for ([_][:0]const u8{ "", " ", "0" }) |v| {
        try t.expectEqual(@as(c_int, 0), env.setenv(variable, v, 1));
        try t.expect(!codec.wanted(glm.native, true, o) and codec.accepts(glm.native, true, o, &why));
    }
    for ([_][:0]const u8{ "2.5", "all", "-1", "70000" }) |v| {
        try t.expectEqual(@as(c_int, 0), env.setenv(variable, v, 1));
        try t.expect(!codec.wanted(glm.native, true, o) and !codec.accepts(glm.native, true, o, &why));
        try t.expect(std.mem.indexOf(u8, why, "whole number") != null);
        try t.expect(codec.accepts(struct {}, false, o, &why)); // another family does not read it
    }
    try t.expectEqual(@as(c_int, 0), env.setenv(variable, "8", 1));
    try t.expect(codec.wanted(glm.native, true, o) and codec.accepts(glm.native, true, o, &why));
    try t.expect(codec.wanted(glm.native_dsa, true, o) and !codec.wanted(struct {}, true, o));
    try t.expect(codec.accepts(struct {}, false, o, &why) and codec.accepts(struct {}, true, closed, &why));
    try t.expect(!codec.wanted(glm.native, false, o) and !codec.accepts(glm.native, false, o, &why));
    try t.expect(!codec.wanted(glm.native, true, closed) and !codec.accepts(glm.native, true, closed, &why));
}

test "page disk GLM: registered switch defaults off and enables only the approved paged GLM disk combination" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest;
    const api = @import("engine_api");
    const env = @import("sys").env;
    const variable = "TF_KV_PAGE_DISK";
    const before = if (std.c.getenv(variable)) |v| try t.allocator.dupeSentinel(u8, std.mem.span(v), 0) else null;
    defer {
        if (before) |v| {
            _ = env.setenv(variable, v, 1);
            t.allocator.free(v);
        } else _ = env.unsetenv(variable);
    }
    const o: api.Open = .{ .dir = "checkpoint", .model_type = "glm5_next", .learn = "pages", .learn_conversations = true };
    _ = env.unsetenv(variable);
    try t.expect(api.profile.resolve(.stable, .TF_KV_PAGE_DISK, null) == null);
    try t.expect(!codec.wanted(glm.native, true, o));
    for ([_][:0]const u8{ "", "0", "true", "1 " }) |v| {
        try t.expectEqual(@as(c_int, 0), env.setenv(variable, v, 1));
        try t.expect(!codec.wanted(glm.native, true, o));
    }
    try t.expectEqual(@as(c_int, 0), env.setenv(variable, "rank", 1));
    try t.expect(api.profile.pageTier() and api.profile.localPageDisk());
    try t.expect(codec.wanted(glm.native, true, o));
    try t.expectEqual(@as(c_int, 0), env.setenv(variable, "1", 1));
    try t.expect(!api.profile.localPageDisk());
    try t.expect(codec.wanted(glm.native, true, o));
    try t.expect(codec.wanted(glm.native_dsa, true, o));
    try t.expect(!codec.wanted(struct {}, true, o));
    try t.expect(!codec.wanted(glm.native, false, o));
    var missing = o;
    missing.learn = null;
    try t.expect(!codec.wanted(glm.native, true, missing));
}

/// A same-size rewrite a second later: a coarse clock can give both writes one mtime, so the stamps would match.
fn rewrite(dir: std.Io.Dir, path: []const u8, data: []const u8) !void {
    const was = (try dir.statFile(t.io, path, .{})).mtime;
    try dir.writeFile(t.io, .{ .sub_path = path, .data = data });
    // through an open handle: Zig 0.17's Dir.setTimestamps panics on Windows, File.setTimestamps does not
    const f = try dir.openFile(t.io, path, .{ .mode = .read_write });
    defer f.close(t.io);
    try f.setTimestamps(t.io, .{ .modify_timestamp = .{ .new = was.addDuration(.fromSeconds(1)) } });
}
test "page disk GLM: TFQ record and table content changes isolate equal-shape checkpoints, orphan tables stay inactive" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(root);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "pw_v3_tables.bin", .data = "table-A" });
    const inactive = try raw.identity.files(t.allocator, t.io, root, false);
    try rewrite(tmp.dir, "pw_v3_tables.bin", "table-B");
    try t.expectEqual(inactive, try raw.identity.files(t.allocator, t.io, root, false));
    try tmp.dir.writeFile(t.io, .{ .sub_path = "layer_00.tffpw", .data = "header-and-payload-A" });
    const stamp = try raw.identity.stamps(t.allocator, t.io, root);
    const initial = try raw.identity.checked(t.allocator, t.io, root, stamp);
    try rewrite(tmp.dir, "layer_00.tffpw", "header-and-payload-B");
    try t.expectError(error.PageDiskTfqSourcesChanged, raw.identity.checked(t.allocator, t.io, root, stamp));
    const changed_record = try raw.identity.files(t.allocator, t.io, root, true);
    try t.expect(!std.mem.eql(u8, &initial, &changed_record));
    try rewrite(tmp.dir, "pw_v3_tables.bin", "table-C");
    try t.expect(!std.mem.eql(u8, &changed_record, &(try raw.identity.files(t.allocator, t.io, root, true))));
}

test "page disk GLM: private buffer budgets fit startup free memory and keep a two-GiB floor" {
    for ([_]u64{ 0, 1 << 30, 2 << 30, 3 << 30, 12 << 30, 128 << 30 }) |free| {
        const limits = codec.memoryLimits(free);
        try t.expect(limits.staging <= 1 << 30);
        try t.expect(limits.reads <= 16 << 30);
        try t.expect(limits.staging + limits.reads <= free -| (2 << 30));
    }
    try t.expectEqual(@as(u64, 9 << 30), codec.memoryLimits(12 << 30).reads);
}

test "page disk GLM: follower-local blocks survive reopen, enforce limits and reject wrong-rank data" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(root);
    const Store = raw.shards.Store;
    const cfg: raw.shards.Config = .{ .root = root, .limits = .{ .cap = 1 << 20, .daily = 1 << 20, .floor = 0 } };
    var first = try Store.init(cfg, 1);
    const bytes: [8192]u8 = @splat(0x6d);
    const key = try first.put(1, &bytes);
    var reopened = try Store.init(cfg, 1);
    var out: [bytes.len]u8 = @splat(0);
    try reopened.get(1, key, &out);
    try t.expectEqualSlices(u8, &bytes, &out);
    @memset(&out, 0);
    try t.expectError(error.Corrupt, reopened.get(2, key, &out));
    var wrong = key;
    wrong[0] ^= 1;
    try t.expectError(error.NoPage, reopened.get(1, wrong, &out));
    try t.expect(std.mem.allEqual(u8, &out, 0));
    reopened.limits.cap = 0;
    try t.expectError(error.Budget, reopened.put(1, &out));
    try t.expectEqual(key, try reopened.put(1, &bytes));
}
