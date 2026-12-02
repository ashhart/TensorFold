//! Two actual engines and the production disk dispatch over a deterministic in-process NCCL broadcast boundary.
const std = @import("std");
const glm = @import("glm");
const cuda = @import("cuda");
const core = @import("core");
const Bridge = @import("page_bridge").Bridge;
const rec = @import("test_support/glm_snap_driver.zig").Driver;
const t = std.testing;
const Wire = struct {
    var root: *glm.follow.Link = undefined;
    var peer: *glm.follow.Link = undefined;
    var engine: *glm.engine.Engine = undefined;
    var pending: glm.follow.Header = undefined;
    var processing = false;
    var frames: usize = 0;
    fn arg(comptime T: type, params: ?[*]?*anyopaque, i: usize) T {
        return @as(*const T, @ptrCast(@alignCast(params.?[i].?))).*;
    }
    fn launch(_: cuda.abi.Function, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: cuda.abi.Stream, params: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) cuda.abi.Result {
        const dst = arg(u64, params, 0);
        const n = arg(u32, params, 1);
        const words = arg(glm.follow.Words, params, 2);
        @memcpy(rec.bytes(dst, n * 4), std.mem.sliceAsBytes(words.w[0..n]));
        return 0;
    }
    fn broadcast(src: u64, _: u64, n: usize, _: cuda.nccl.DataType, rank: c_int, _: cuda.nccl.Comm, _: cuda.abi.Stream) callconv(.c) cuda.nccl.Result {
        if (processing) {
            if (rank == 1) @memcpy(rec.bytes(root.buf.ptr + 64, n), rec.bytes(peer.buf.ptr + 64, n));
            return 0;
        }
        if (src == root.buf.ptr) {
            pending = std.mem.bytesToValue(glm.follow.Header, rec.bytes(src, @sizeOf(glm.follow.Header)));
            frames += 1;
            return 0;
        }
        if (rank == 0) @memcpy(rec.bytes(peer.buf.ptr + 64, n), rec.bytes(root.buf.ptr + 64, n));
        processing = true;
        defer processing = false;
        glm.disk_ranks.step(engine, peer, pending, &.{}) catch return 1;
        return 0;
    }
    fn download(dst: ?*anyopaque, src: u64, n: usize) callconv(.c) cuda.abi.Result {
        @memcpy(@as([*]u8, @ptrCast(dst.?))[0..n], rec.bytes(src, n));
        return 0;
    }
    fn upload(dst: u64, src: ?*const anyopaque, n: usize) callconv(.c) cuda.abi.Result {
        @memcpy(rec.bytes(dst, n), @as([*]const u8, @ptrCast(src.?))[0..n]);
        return 0;
    }
    fn uploadAsync(dst: u64, src: ?*const anyopaque, n: usize, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        return upload(dst, src, n);
    }
    fn eventCreate(out: *cuda.abi.Event, _: c_uint) callconv(.c) cuda.abi.Result {
        out.* = @ptrFromInt(1);
        return 0;
    }
    fn event(_: cuda.abi.Event) callconv(.c) cuda.abi.Result {
        return 0;
    }
    fn record(_: cuda.abi.Event, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        return 0;
    }
    fn device(out: *cuda.abi.Device) callconv(.c) cuda.abi.Result {
        out.* = 0;
        return 0;
    }
    fn version(out: *c_int) callconv(.c) cuda.abi.Result {
        out.* = 13000;
        return 0;
    }
    fn name(out: [*]u8, _: c_int, _: cuda.abi.Device) callconv(.c) cuda.abi.Result {
        @memcpy(out[0..9], "recorded\x00");
        return 0;
    }
    fn attribute(out: *c_int, _: cuda.abi.DeviceAttribute, _: cuda.abi.Device) callconv(.c) cuda.abi.Result {
        out.* = 0;
        return 0;
    }
};
test "page disk GLM: native codec preserves different rank bytes through actual leader and follower disk dispatch" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest; // the page tier is refused on Windows
    var d = rec.init();
    d.api.cuCtxGetDevice = Wire.device;
    d.api.cuDeviceGetName = Wire.name;
    d.api.cuDriverGetVersion = Wire.version;
    d.api.cuDeviceGetAttribute = Wire.attribute;
    d.api.cuMemcpyDtoH_v2 = Wire.download;
    d.api.cuMemcpyHtoD_v2 = Wire.upload;
    d.api.cuMemcpyHtoDAsync_v2 = Wire.uploadAsync;
    d.api.cuEventCreate = Wire.eventCreate;
    d.api.cuEventRecord = Wire.record;
    d.api.cuEventQuery = Wire.event;
    d.api.cuEventSynchronize = Wire.event;
    d.api.cuEventDestroy_v2 = Wire.event;
    cuda.download_stage.forget();
    defer cuda.download_stage.forget();
    defer {
        cuda.copy_source.synchronizeStream(&d, null) catch {};
        cuda.copy_source.dropSpares(&d, cuda.copy_source.current());
    }
    d.api.cuLaunchKernel = Wire.launch;
    d.api.cuLaunchKernelEx = glm.pdl.forwardEx(Wire.launch);
    var lib: cuda.nccl.Library = undefined;
    lib.api.ncclBroadcast = Wire.broadcast;
    var engines: [2]glm.engine.Engine = undefined;
    var pages: [2]glm.pages.Pages = undefined;
    var links: [2]glm.follow.Link = undefined;
    var ids: [2][80]u32 = undefined;
    for (&engines, &pages, &links, &ids, 0..) |*e, *p, *l, *table, rank| {
        e.* = undefined;
        e.gpa = t.allocator;
        e.io = t.io;
        e.w.tfq3 = null;
        e.settings = .{};
        e.m.tiled = false;
        e.m.mm.prompt_fixed_k = false;
        e.m.index = null;
        e.m.dsel = false;
        e.m.dscore = null;
        e.m.moe_direct = false;
        e.m.experts.fact = 0;
        e.m.experts.wide_tile = false;
        e.m.tfq5_prefill = .fp16;
        e.checkpoint_digest = @splat(0x57);
        e.share = undefined;
        e.share.rank = rank;
        e.share.world = 2;
        e.slot = 0;
        e.d = &d;
        e.dropped = .empty;
        e.m.glue.put_words = .{ .d = &d, .handle = null };
        p.* = undefined;
        p.page = 16;
        p.pool = try core.kv_pool.Pool.init(t.allocator, 8, 16);
        p.arena = try cuda.DeviceBuffer.alloc(&d, 128);
        e.pages = p;
        @memset(rec.bytes(p.arena.?.ptr, 128), @as(u8, @intCast(0xA0 + rank)));
        l.* = .{ .d = &d, .lib = &lib, .comm = null, .stream = .{ .d = &d, .handle = null }, .buf = try cuda.DeviceBuffer.alloc(&d, 384), .ids = table, .gpa = t.allocator, .wait = false };
    }
    defer for (&pages, &links) |*p, *l| {
        p.pool.deinit();
        p.arena.?.free();
        l.buf.free();
    };
    Wire.root = &links[0];
    Wire.peer = &links[1];
    Wire.engine = &engines[1];
    Wire.frames = 0;
    glm.disk_ranks.link = &links[0];
    defer glm.disk_ranks.link = null;
    var b: Bridge = .{ .e = &engines[0] };
    const c = b.codec();
    var bytes: [32]u8 = undefined;
    try c.read_page(c.ctx, 5, &bytes);
    try t.expectEqualSlices(u8, &(@as([16]u8, @splat(0xA0))), bytes[0..16]);
    try t.expectEqualSlices(u8, &(@as([16]u8, @splat(0xA1))), bytes[16..32]);
    for (&bytes, 0..) |*v, i| v.* = @intCast(7 * i);
    try c.write_page(c.ctx, 3, &bytes);
    try t.expectEqualSlices(u8, bytes[0..16], rec.bytes(pages[0].arena.?.ptr + 48, 16));
    try t.expectEqualSlices(u8, bytes[16..32], rec.bytes(pages[1].arena.?.ptr + 48, 16));
    try t.expectEqual(@as(usize, 2), Wire.frames);
    var own: [32]u8 = undefined;
    var remote: [32]u8 = undefined;
    try glm.page_disk.transfer(&engines[0], 0, .checkpoint, 0, 0, &own);
    try glm.page_disk.transfer(&engines[0], 1, .checkpoint, 0, 0, &remote);
    try t.expectEqual(own, remote);
    engines[1].checkpoint_digest[31] ^= 1;
    try glm.page_disk.transfer(&engines[0], 1, .checkpoint, 0, 0, &remote);
    try t.expect(!std.mem.eql(u8, &own, &remote));
    try t.expectEqual(@as(usize, 4), Wire.frames);
    engines[1].checkpoint_digest[31] ^= 1;
    try kernelRestart(&engines, &pages, c);
}

fn diskIdentity(e: *glm.engine.Engine) !@import("engine_api").prompt_radix.PageDisk.Identity {
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    const checkpoint = try @import("page_bridge").rankIdentity(e, &h);
    return .{ .checkpoint = checkpoint, .profile = h.finalResult() };
}
fn kernelRestart(engines: *[2]glm.engine.Engine, pages: *[2]glm.pages.Pages, codec: @import("engine_api").prompt_radix.PageDisk.Codec) !void {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(root);
    const manifest = "{\"kernels\":[{\"fn\":\"f\",\"hash\":\"h\",\"name\":\"k\",\"num_warps\":4,\"params\":[],\"consts\":{}}]}";
    for (engines, pages, 0..) |*e, *p, rank| {
        const dir = try std.fmt.allocPrint(t.allocator, "{s}/rank{d}", .{ root, rank });
        defer t.allocator.free(dir);
        const cubins = try std.fmt.allocPrint(t.allocator, "{s}/cubins", .{dir});
        defer t.allocator.free(cubins);
        try std.Io.Dir.cwd().createDirPath(t.io, cubins);
        const meta = try std.fmt.allocPrint(t.allocator, "{s}/aot.json", .{dir});
        defer t.allocator.free(meta);
        const cubin = try std.fmt.allocPrint(t.allocator, "{s}/cubins/h.cubin", .{dir});
        defer t.allocator.free(cubin);
        try std.Io.Dir.cwd().writeFile(t.io, .{ .sub_path = meta, .data = manifest });
        try std.Io.Dir.cwd().writeFile(t.io, .{ .sub_path = cubin, .data = "kernel-A" });
        try glm.page_disk.capture(e, dir);
        @memset(rec.bytes(p.arena.?.ptr, 128), @as(u8, @intCast(0xA0 + rank)));
    }
    const before = try diskIdentity(&engines[0]);
    const rank0 = try glm.page_disk.runtime(&engines[0]);
    const reuse = @import("test_support/page_disk_reuse.zig");
    try reuse.check(root, before, codec, &pages[0].pool, true, 0);
    for (pages) |*p| @memset(rec.bytes(p.arena.?.ptr, 128), 0);
    try reuse.check(root, before, codec, &pages[0].pool, false, 16);
    const changed = try std.fmt.allocPrint(t.allocator, "{s}/rank1/cubins/h.cubin", .{root});
    defer t.allocator.free(changed);
    try std.Io.Dir.cwd().writeFile(t.io, .{ .sub_path = changed, .data = "kernel-B" });
    const rank1 = try std.fmt.allocPrint(t.allocator, "{s}/rank1", .{root});
    defer t.allocator.free(rank1);
    try glm.page_disk.capture(&engines[1], rank1);
    const after = try diskIdentity(&engines[0]);
    try t.expectEqual(rank0, try glm.page_disk.runtime(&engines[0]));
    try t.expectEqual(before.checkpoint, after.checkpoint);
    try t.expect(!std.mem.eql(u8, &before.profile, &after.profile));
    try reuse.check(root, after, codec, &pages[0].pool, false, 0);
    try t.expectEqual(@as(usize, 8), pages[0].pool.available());
    try std.Io.Dir.cwd().writeFile(t.io, .{ .sub_path = changed, .data = "kernel-A" });
    try glm.page_disk.capture(&engines[1], rank1);
    try t.expectEqualDeep(before, try diskIdentity(&engines[0]));
    try reuse.check(root, before, codec, &pages[0].pool, false, 16);
}
