//! Family portability, loaded-target identity (including looped adapter content), and eligibility tests.
const std = @import("std");
const cuda = @import("cuda");
const api = @import("engine_api");
const nemotron = @import("nemotron");
const qwen35 = @import("qwen35");
const glm_cuda = @import("glm_cuda");
const pc = api.prompt_cache;
const pair = @import("cuda_shadow_pair.zig");
const testing = std.testing;

const FakeDriver = struct {
    fn name(out: [*]u8, _: c_int, _: cuda.abi.Device) callconv(.c) cuda.abi.Result {
        @memcpy(out[0..5], "fake\x00");
        return 0;
    }
    fn attribute(out: *c_int, _: cuda.abi.DeviceAttribute, _: cuda.abi.Device) callconv(.c) cuda.abi.Result {
        out.* = 12;
        return 0;
    }
    fn version(out: *c_int) callconv(.c) cuda.abi.Result {
        out.* = 13000;
        return 0;
    }
};

const StubSnaps = struct {
    fn save(_: *anyopaque, _: ?*anyopaque, _: u32) anyerror!pc.Saved {
        return error.Unsupported;
    }
    fn drop(_: *anyopaque, _: pc.Saved) void {}
    fn bytes(_: *anyopaque, _: u32) u64 {
        return 64;
    }
    fn parts(_: *anyopaque, _: u32, _: *std.ArrayList(pc.rows.image.Part), _: std.mem.Allocator) anyerror!void {}
    fn gather(_: *anyopaque, _: pc.Saved, _: []const pc.rows.image.Range, _: []u8) anyerror!void {}
    fn blank(_: *anyopaque, _: u32) anyerror!pc.Saved {
        return error.Unsupported;
    }
    fn scatter(_: *anyopaque, _: pc.Saved, _: []const pc.rows.image.Range, _: []const u8) anyerror!void {}
    const row_img: pc.rows.Image = .{ .parts = parts, .gather = gather, .blank = blank, .scatter = scatter };
    fn restore(_: *anyopaque, _: ?*anyopaque, _: pc.Saved) anyerror!void {}
    const portable_vt: pc.Snapshots.VTable = .{ .bytes = bytes, .save = save, .restore = restore, .drop = drop, .rows = &row_img };
    const nonportable_vt: pc.Snapshots.VTable = .{ .bytes = bytes, .save = save, .restore = restore, .drop = drop };
};

pub fn run(gpa: std.mem.Allocator) !void {
    const NoPortable = struct {};
    try testing.expect(pair.supportsPortableFamily(nemotron.native));
    try testing.expect(pair.supportsPortableFamily(qwen35.native));
    try testing.expect(!pair.supportsPortableFamily(glm_cuda.native));
    try testing.expect(!pair.supportsPortableFamily(NoPortable));

    const base_open: api.Open = .{ .dir = "ckpt-a", .model_type = "qwen3_5" };
    const base_params: pair.IdentityParams = .{
        .o = base_open,
        .device_name = "GPU-A",
        .capability = 121,
        .driver_version = 12080,
        .window = 4096,
        .rows = 8,
        .prefill_step = 32,
        .exact_width = 8,
        .loaded_family_key = 0x1111,
    };
    const compat = try pair.compatDigest(gpa, testing.io, base_params);
    try testing.expect(compat != 0);

    var alt = base_params;
    alt.o.precision = .full;
    try testing.expect(compat != try pair.compatDigest(gpa, testing.io, alt));
    alt = base_params;
    alt.o.kv8 = true;
    try testing.expect(compat != try pair.compatDigest(gpa, testing.io, alt));
    alt = base_params;
    alt.o.prompt_int8 = true;
    try testing.expect(compat != try pair.compatDigest(gpa, testing.io, alt));
    alt = base_params;
    alt.o.rope_yarn = 2.0;
    try testing.expect(compat != try pair.compatDigest(gpa, testing.io, alt));
    alt = base_params;
    alt.o.loops = 4;
    try testing.expect(compat != try pair.compatDigest(gpa, testing.io, alt));
    alt = base_params;
    alt.o.loop_adapter = "loop.bin";
    try testing.expect(compat != try pair.compatDigest(gpa, testing.io, alt));
    alt = base_params;
    alt.o.variant = "tfq4";
    try testing.expect(compat != try pair.compatDigest(gpa, testing.io, alt));
    alt = base_params;
    alt.driver_version = 12090;
    try testing.expect(compat != try pair.compatDigest(gpa, testing.io, alt));
    alt = base_params;
    alt.loaded_family_key = 0x2222;
    try testing.expect(compat != try pair.compatDigest(gpa, testing.io, alt));

    // Loaded Qwen3.5 family key binds adapter SHA-256 bytes, parsed JSON config, YaRN, and KV format.
    {
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        const dir = try tmp.dir.realPathFileAlloc(testing.io, ".", gpa);
        defer gpa.free(dir);
        try tmp.dir.writeFile(testing.io, .{ .sub_path = "config.json", .data = "{}" });

        var arena: std.heap.ArenaAllocator = .init(gpa);
        defer arena.deinit();
        var driver: cuda.Driver = undefined;
        driver.api.cuDeviceGetName = FakeDriver.name;
        driver.api.cuDeviceGetAttribute = FakeDriver.attribute;
        driver.api.cuDriverGetVersion = FakeDriver.version;
        const gpu: cuda.Context = .{ .d = &driver, .device = 0, .handle = null };

        var e: qwen35.Engine = undefined;
        e.kv8 = false;
        e.n_taps = 0;
        e.int8.on = false;
        e.exlr8 = null;
        e.g.rope = .plain;
        var lp_state: @TypeOf(e.lp.?) = undefined;
        lp_state.identity = .{
            .depth = 2,
            .core_start = 4,
            .core_end = 20,
            .config = 0x1020_3040,
            .digest = @splat(0xaa),
        };
        e.lp = lp_state;
        var target: qwen35.reuse.Target = .{ .e = &e, .caches = undefined, .seen = undefined };

        const loop_open: api.Open = .{
            .dir = dir,
            .model_type = qwen35.native.model_type,
            .loops = 2,
            .loop_adapter = "external/same-path-adapter.safetensors",
        };
        const k_a1 = try pair.familyLoadedKey(qwen35.native, arena.allocator(), testing.io, &gpu, loop_open, null, .{ .target = &target });
        const k_a2 = try pair.familyLoadedKey(qwen35.native, arena.allocator(), testing.io, &gpu, loop_open, null, .{ .target = &target });
        try testing.expectEqual(k_a1, k_a2);

        // Replacing adapter file contents at the exact same path changes loaded_family_key and compatDigest.
        e.lp.?.identity.digest = @splat(0xbb);
        const k_bytes = try pair.familyLoadedKey(qwen35.native, arena.allocator(), testing.io, &gpu, loop_open, null, .{ .target = &target });
        try testing.expect(k_bytes != k_a1);

        // Changing parsed adapter JSON scaling settings at the exact same path changes loaded_family_key.
        e.lp.?.identity.digest = @splat(0xaa);
        e.lp.?.identity.config = 0x5566_7788;
        const k_cfg = try pair.familyLoadedKey(qwen35.native, arena.allocator(), testing.io, &gpu, loop_open, null, .{ .target = &target });
        try testing.expect(k_cfg != k_a1 and k_cfg != k_bytes);

        // Changing loaded YaRN table or KV format changes loaded_family_key with identical Open options.
        e.lp.?.identity.config = 0x1020_3040;
        e.g.rope = .{ .yarn = .{ .factor = 2, .trained = 65536, .table = @splat(1) } };
        const k_yarn = try pair.familyLoadedKey(qwen35.native, arena.allocator(), testing.io, &gpu, loop_open, null, .{ .target = &target });
        try testing.expect(k_yarn != k_a1);

        const p_a: pair.IdentityParams = .{ .o = loop_open, .loaded_family_key = k_a1, .bind_files = true };
        var p_b = p_a;
        p_b.loaded_family_key = k_bytes;
        var p_c = p_a;
        p_c.loaded_family_key = k_cfg;
        const d_a = try pair.compatDigest(arena.allocator(), testing.io, p_a);
        const d_b = try pair.compatDigest(arena.allocator(), testing.io, p_b);
        const d_c = try pair.compatDigest(arena.allocator(), testing.io, p_c);
        try testing.expect(d_a != d_b and d_a != d_c and d_b != d_c);
    }

    // Strict opt-in: default Open and unset/0 env stay disabled; 1 or peer_shadow_prefill enables it.
    {
        const env_c = @import("sys").env;
        if (std.c.getenv(pair.env_name) == null) {
            defer _ = env_c.unsetenv(pair.env_name);
            try testing.expect(!try pair.optInEnabled(base_open));
            try testing.expect(try pair.optInEnabled(.{ .dir = "a", .model_type = "m", .peer_shadow_prefill = true }));
            try testing.expectEqual(@as(c_int, 0), env_c.setenv(pair.env_name, "0", 1));
            try testing.expect(!try pair.optInEnabled(base_open));
            try testing.expectEqual(@as(c_int, 0), env_c.setenv(pair.env_name, "1", 1));
            try testing.expect(try pair.optInEnabled(base_open));
            try testing.expectEqual(@as(c_int, 0), env_c.setenv(pair.env_name, "on", 1));
            try testing.expectError(error.InvalidEnvironment, pair.optInEnabled(base_open));
            try testing.expectEqual(@as(c_int, 0), env_c.setenv(pair.env_name, "", 1));
            if (comptime @import("sys").windows) {
                try testing.expect(!try pair.optInEnabled(base_open));
            } else {
                try testing.expectError(error.InvalidEnvironment, pair.optInEnabled(base_open));
            }
        }
    }

    // Eligibility requires explicit opt-in and refuses tp > 1, slide, learn, confidential, drafter, hc_cascade.
    {
        var dummy: u8 = 0;
        var s_ok = pc.Store.init(gpa, .{ .ptr = &dummy, .vtable = &StubSnaps.portable_vt }, .{}, 1024);
        defer s_ok.deinit();
        const opt_open: api.Open = .{ .dir = "ckpt-a", .model_type = "qwen3_5", .peer_shadow_prefill = true };
        try testing.expect(!pair.isEligibleOpen(base_open, &s_ok));
        try testing.expect(pair.isEligibleOpen(opt_open, &s_ok));
        try testing.expect(!pair.isEligibleOpen(.{ .dir = "a", .model_type = "m", .peer_shadow_prefill = true, .tp = 2 }, &s_ok));
        try testing.expect(!pair.isEligibleOpen(.{ .dir = "a", .model_type = "m", .peer_shadow_prefill = true, .slide = true }, &s_ok));
        try testing.expect(!pair.isEligibleOpen(.{ .dir = "a", .model_type = "m", .peer_shadow_prefill = true, .learn_conversations = true }, &s_ok));
        try testing.expect(!pair.isEligibleOpen(.{ .dir = "a", .model_type = "m", .peer_shadow_prefill = true, .confidential_keep_seconds = 60 }, &s_ok));
        try testing.expect(!pair.isEligibleOpen(.{ .dir = "a", .model_type = "m", .peer_shadow_prefill = true, .drafter = "d" }, &s_ok));
        try testing.expect(!pair.isEligibleOpen(.{ .dir = "a", .model_type = "m", .peer_shadow_prefill = true, .hc_cascade = "hc.bin" }, &s_ok));
        try testing.expect(!pair.isEligibleOpen(opt_open, null));
        var s_np = pc.Store.init(gpa, .{ .ptr = &dummy, .vtable = &StubSnaps.nonportable_vt }, .{}, 1024);
        defer s_np.deinit();
        try testing.expect(!pair.isEligibleOpen(opt_open, &s_np));
    }
}
