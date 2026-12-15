//! Runtime-loaded hardware nvJPEG (libnvjpeg.so.13) for direct JPEG -> GPU RGBI decode on Thor.
//! V16.6 (`TF_THOR_V166_NVJPEG_CLEAN=1`):
//! - Eliminates `7 <-> 2` `nvjpegDecodeBatchedInitialize` thrashing by caching up to 8 initialized
//!   `nvjpegJpegState_t` handles keyed by batch size (LRU eviction + failed-batch slot reset).
//! - Opens handle with `nvjpegCreateEx` + `NVJPEG_FLAGS_ENABLE_MEMORY_POOLS | NVJPEG_FLAGS_UPSAMPLING_WITH_INTERPOLATION`
//!   (fixing 4:2:0 smooth-image chroma box-upsampling accuracy drop vs libturbojpeg, with automatic fallback
//!   and optional `TF_THOR_V166_NVJPEG_BACKEND=hw|gpu_hybrid|default` / `TF_THOR_V166_NVJPEG_INTERP=0|1` overrides).
//! - Zero heap allocations in `decodeBatch` for `n <= 64` (stack arrays).
const std = @import("std");
const builtin = @import("builtin");
const cuda = @import("cuda");

const Status = c_int;
const Handle = ?*anyopaque;
const State = ?*anyopaque;

const backend_default: c_int = 0; // NVJPEG_BACKEND_DEFAULT
const backend_gpu_hybrid: c_int = 2; // NVJPEG_BACKEND_GPU_HYBRID
const backend_hardware: c_int = 3; // NVJPEG_BACKEND_HARDWARE
const output_rgbi: c_int = 5; // NVJPEG_OUTPUT_RGBI

// CUDA 13.x nvjpeg.h flags for nvjpegCreateEx:
pub const flag_enable_memory_pools: c_uint = 1 << 1; // NVJPEG_FLAGS_ENABLE_MEMORY_POOLS
pub const flag_upsampling_interp: c_uint = 1 << 5; // NVJPEG_FLAGS_UPSAMPLING_WITH_INTERPOLATION

pub const max_batch_states: usize = 8;
const stack_batch_cap: usize = 64;

pub const Image = extern struct {
    channel: [4]u64 = @splat(0),
    pitch: [4]usize = @splat(0),
};

pub const Api = struct {
    nvjpegCreate: *const fn (c_int, ?*anyopaque, *Handle) callconv(.c) Status,
    nvjpegCreateEx: ?*const fn (c_int, ?*anyopaque, ?*anyopaque, c_uint, *Handle) callconv(.c) Status = null,
    nvjpegDestroy: *const fn (Handle) callconv(.c) Status,
    nvjpegJpegStateCreate: *const fn (Handle, *State) callconv(.c) Status,
    nvjpegJpegStateDestroy: *const fn (State) callconv(.c) Status,
    nvjpegDecode: *const fn (Handle, State, [*]const u8, usize, c_int, *Image, cuda.abi.Stream) callconv(.c) Status,
    nvjpegDecodeBatchedInitialize: *const fn (Handle, State, c_int, c_int, c_int) callconv(.c) Status,
    nvjpegDecodeBatched: *const fn (Handle, State, [*]const [*]const u8, [*]const usize, [*]Image, cuda.abi.Stream) callconv(.c) Status,
};

extern "c" fn dlopen(filename: ?[*:0]const u8, flags: c_int) ?*anyopaque;
extern "c" fn dlsym(handle: ?*anyopaque, symbol: [*:0]const u8) ?*anyopaque;
extern "c" fn dlclose(handle: ?*anyopaque) c_int;

pub const BatchSlot = struct {
    n: usize = 0,
    state: State = null,
    last_use: u64 = 0,
};

pub fn envFlagOn(name: [*:0]const u8) bool {
    const raw = std.c.getenv(name) orelse return false;
    const s = std.mem.span(raw);
    return std.mem.eql(u8, s, "1") or std.ascii.eqlIgnoreCase(s, "true") or std.ascii.eqlIgnoreCase(s, "on");
}

fn envFlagExplicitOff(name: [*:0]const u8) bool {
    const raw = std.c.getenv(name) orelse return false;
    const s = std.mem.span(raw);
    return std.mem.eql(u8, s, "0") or std.ascii.eqlIgnoreCase(s, "false") or std.ascii.eqlIgnoreCase(s, "off");
}

pub fn parseBackendOverride(raw: ?[]const u8) c_int {
    const s = raw orelse return backend_hardware;
    if (std.ascii.eqlIgnoreCase(s, "gpu_hybrid") or std.ascii.eqlIgnoreCase(s, "hybrid")) return backend_gpu_hybrid;
    if (std.ascii.eqlIgnoreCase(s, "default")) return backend_default;
    return backend_hardware;
}

fn selectedBackend() c_int {
    const raw = std.c.getenv("TF_THOR_V166_NVJPEG_BACKEND") orelse return backend_hardware;
    return parseBackendOverride(std.mem.span(raw));
}

pub const NvJpeg = struct {
    dl: ?*anyopaque,
    api: Api,
    handle: Handle,
    single_state: State,
    batch_state: State,
    batch_n: usize = 0,
    clean_mode: bool = false,
    backend_used: c_int = backend_hardware,
    flags_used: c_uint = 0,
    batch_slots: [max_batch_states]BatchSlot = @splat(.{}),
    batch_slot_count: usize = 0,
    use_clock: u64 = 0,
    batch_inits: u64 = 0,

    pub fn open() ?NvJpeg {
        if (comptime builtin.os.tag != .linux) return null;
        const rtld_now: c_int = 2;
        const names = [_][*:0]const u8{ "libnvjpeg.so.13", "libnvjpeg.so" };
        var dl: ?*anyopaque = null;
        for (names) |name| {
            dl = dlopen(name, rtld_now);
            if (dl != null) break;
        }
        const lib = dl orelse return null;
        var api: Api = undefined;
        api.nvjpegCreateEx = null;
        const info = @typeInfo(Api).@"struct";
        inline for (info.field_names, info.field_types) |fname, FType| {
            const sym = dlsym(lib, fname);
            if (@typeInfo(FType) == .optional) {
                @field(api, fname) = if (sym) |p| @ptrCast(@alignCast(p)) else null;
            } else {
                const p = sym orelse {
                    _ = dlclose(lib);
                    return null;
                };
                @field(api, fname) = @ptrCast(@alignCast(p));
            }
        }
        const clean = envFlagOn("TF_THOR_V166_NVJPEG_CLEAN");
        const want_backend = if (clean) selectedBackend() else backend_hardware;
        const want_interp = clean and !envFlagExplicitOff("TF_THOR_V166_NVJPEG_INTERP");
        return openWithApi(lib, api, clean, want_backend, want_interp) orelse {
            _ = dlclose(lib);
            return null;
        };
    }

    pub fn openWithApi(lib: ?*anyopaque, api: Api, clean: bool, want_backend: c_int, want_interp: bool) ?NvJpeg {
        var handle: Handle = null;
        var backend_used: c_int = want_backend;
        var flags_used: c_uint = 0;

        if (clean) {
            if (api.nvjpegCreateEx) |create_ex| {
                // Attempt 1: requested backend with memory pools + chroma interpolation (when requested).
                const desired_flags: c_uint = flag_enable_memory_pools | (if (want_interp) flag_upsampling_interp else 0);
                if (create_ex(want_backend, null, null, desired_flags, &handle) == 0 and handle != null) {
                    flags_used = desired_flags;
                } else {
                    handle = null;
                    // Attempt 2: requested backend with memory pools only (if backend rejects interpolation flag).
                    if (want_interp and create_ex(want_backend, null, null, flag_enable_memory_pools, &handle) == 0 and handle != null) {
                        flags_used = flag_enable_memory_pools;
                    } else {
                        handle = null;
                    }
                }
            }
        }
        if (handle == null) {
            backend_used = want_backend;
            flags_used = 0;
            if (api.nvjpegCreate(want_backend, null, &handle) != 0 or handle == null) {
                // If an override backend failed, fall back cleanly to hardware backend.
                if (want_backend != backend_hardware) {
                    handle = null;
                    backend_used = backend_hardware;
                    if (api.nvjpegCreate(backend_hardware, null, &handle) != 0 or handle == null) return null;
                } else {
                    return null;
                }
            }
        }

        var single: State = null;
        if (api.nvjpegJpegStateCreate(handle, &single) != 0 or single == null) {
            _ = api.nvjpegDestroy(handle);
            return null;
        }
        var batch: State = null;
        if (api.nvjpegJpegStateCreate(handle, &batch) != 0 or batch == null) {
            _ = api.nvjpegJpegStateDestroy(single);
            _ = api.nvjpegDestroy(handle);
            return null;
        }

        var out: NvJpeg = .{
            .dl = lib,
            .api = api,
            .handle = handle,
            .single_state = single,
            .batch_state = batch,
            .clean_mode = clean,
            .backend_used = backend_used,
            .flags_used = flags_used,
        };
        if (clean) {
            // Seed slot 0 with the initial batch state so zero extra state is wasted.
            out.batch_slots[0] = .{ .n = 0, .state = batch, .last_use = 0 };
            out.batch_slot_count = 1;
            std.log.info(
                "qwen vision: nvJPEG V16.6 clean mode active (backend={d}, flags=0x{x}, interp={}, cached_batch_slots={d})",
                .{ backend_used, flags_used, (flags_used & flag_upsampling_interp) != 0, max_batch_states },
            );
        }
        return out;
    }

    pub fn deinit(self: *NvJpeg) void {
        if (self.clean_mode) {
            for (self.batch_slots[0..self.batch_slot_count]) |slot| {
                if (slot.state != null) _ = self.api.nvjpegJpegStateDestroy(slot.state);
            }
        } else {
            if (self.batch_state != null) _ = self.api.nvjpegJpegStateDestroy(self.batch_state);
        }
        if (self.single_state != null) _ = self.api.nvjpegJpegStateDestroy(self.single_state);
        if (self.handle != null) _ = self.api.nvjpegDestroy(self.handle);
        if (self.dl) |lib| _ = dlclose(lib);
        self.* = undefined;
    }

    pub fn decodeOne(self: *NvJpeg, bytes: []const u8, dst_dev: u64, pitch: usize, s: cuda.Stream) bool {
        var img: Image = .{};
        img.channel[0] = dst_dev;
        img.pitch[0] = pitch;
        return self.api.nvjpegDecode(self.handle, self.single_state, bytes.ptr, bytes.len, output_rgbi, &img, s.handle) == 0;
    }

    fn acquireBatchSlot(self: *NvJpeg, n: usize) ?*BatchSlot {
        self.use_clock +%= 1;
        // 1. Exact batch-size hit: zero nvjpegDecodeBatchedInitialize overhead!
        for (self.batch_slots[0..self.batch_slot_count]) |*slot| {
            if (slot.n == n and slot.state != null) {
                slot.last_use = self.use_clock;
                return slot;
            }
        }
        // 2. Reuse an uninitialized slot (e.g. slot 0 on first call or a failed-batch reset slot).
        var target: ?*BatchSlot = null;
        for (self.batch_slots[0..self.batch_slot_count]) |*slot| {
            if (slot.n == 0 and slot.state != null) {
                target = slot;
                break;
            }
        }
        // 3. Allocate a new nvjpegJpegState_t up to max_batch_states (8).
        if (target == null and self.batch_slot_count < max_batch_states) {
            var st: State = null;
            if (self.api.nvjpegJpegStateCreate(self.handle, &st) == 0 and st != null) {
                self.batch_slots[self.batch_slot_count] = .{ .n = 0, .state = st, .last_use = 0 };
                target = &self.batch_slots[self.batch_slot_count];
                self.batch_slot_count += 1;
            }
        }
        // 4. Evict LRU slot when all 8 slots hold distinct batch sizes.
        if (target == null) {
            var lru_idx: usize = 0;
            for (1..self.batch_slot_count) |i| {
                if (self.batch_slots[i].last_use < self.batch_slots[lru_idx].last_use) lru_idx = i;
            }
            target = &self.batch_slots[lru_idx];
        }
        const slot = target.?;
        const cpu_threads: c_int = @intCast(@min(n, 8));
        if (self.api.nvjpegDecodeBatchedInitialize(self.handle, slot.state, @intCast(n), cpu_threads, output_rgbi) != 0) {
            slot.n = 0;
            return null;
        }
        slot.n = n;
        slot.last_use = self.use_clock;
        self.batch_inits += 1;
        return slot;
    }

    pub fn decodeBatch(
        self: *NvJpeg,
        gpa: std.mem.Allocator,
        items: []const []const u8,
        dst_devs: []const u64,
        pitches: []const usize,
        s: cuda.Stream,
    ) bool {
        const n = items.len;
        if (n == 0 or dst_devs.len != n or pitches.len != n) return false;
        if (n == 1) return self.decodeOne(items[0], dst_devs[0], pitches[0], s);

        var active_state: State = undefined;
        var clean_slot: ?*BatchSlot = null;
        if (self.clean_mode) {
            clean_slot = self.acquireBatchSlot(n) orelse return false;
            active_state = clean_slot.?.state;
        } else {
            if (self.batch_n != n) {
                if (self.api.nvjpegDecodeBatchedInitialize(self.handle, self.batch_state, @intCast(n), 4, output_rgbi) != 0) {
                    self.batch_n = 0;
                    return false;
                }
                self.batch_n = n;
                self.batch_inits += 1;
            }
            active_state = self.batch_state;
        }

        if (n <= stack_batch_cap) {
            var ptrs_buf: [stack_batch_cap][*]const u8 = undefined;
            var lens_buf: [stack_batch_cap]usize = undefined;
            var imgs_buf: [stack_batch_cap]Image = undefined;
            for (0..n) |i| {
                ptrs_buf[i] = items[i].ptr;
                lens_buf[i] = items[i].len;
                imgs_buf[i] = .{};
                imgs_buf[i].channel[0] = dst_devs[i];
                imgs_buf[i].pitch[0] = pitches[i];
            }
            const ok = self.api.nvjpegDecodeBatched(self.handle, active_state, &ptrs_buf, &lens_buf, &imgs_buf, s.handle) == 0;
            if (!ok) {
                if (clean_slot) |slot| slot.n = 0 else self.batch_n = 0;
            }
            return ok;
        }

        const ptrs = gpa.alloc([*]const u8, n) catch return false;
        defer gpa.free(ptrs);
        const lens = gpa.alloc(usize, n) catch return false;
        defer gpa.free(lens);
        const imgs = gpa.alloc(Image, n) catch return false;
        defer gpa.free(imgs);
        for (0..n) |i| {
            ptrs[i] = items[i].ptr;
            lens[i] = items[i].len;
            imgs[i] = .{};
            imgs[i].channel[0] = dst_devs[i];
            imgs[i].pitch[0] = pitches[i];
        }
        const ok = self.api.nvjpegDecodeBatched(self.handle, active_state, ptrs.ptr, lens.ptr, imgs.ptr, s.handle) == 0;
        if (!ok) {
            if (clean_slot) |slot| slot.n = 0 else self.batch_n = 0;
        }
        return ok;
    }
};

test "V16.6 nvJPEG clean mode eliminates 7<->2 batch-size reinit thrashing and handles LRU eviction + failure reset" {
    const Fake = struct {
        var next_state_id: usize = 1;
        var states_alive: usize = 0;
        var init_calls: usize = 0;
        var decode_calls: usize = 0;
        var fail_next_decode: bool = false;
        var reject_interp_flag: bool = false;
        var last_flags: c_uint = 0;
        var last_backend: c_int = -1;

        fn reset() void {
            next_state_id = 1;
            states_alive = 0;
            init_calls = 0;
            decode_calls = 0;
            fail_next_decode = false;
            reject_interp_flag = false;
            last_flags = 0;
            last_backend = -1;
        }
        fn create(b: c_int, _: ?*anyopaque, out: *Handle) callconv(.c) Status {
            last_backend = b;
            last_flags = 0;
            out.* = @ptrFromInt(0x100);
            return 0;
        }
        fn createEx(b: c_int, _: ?*anyopaque, _: ?*anyopaque, flags: c_uint, out: *Handle) callconv(.c) Status {
            if (reject_interp_flag and (flags & flag_upsampling_interp) != 0) return 1;
            last_backend = b;
            last_flags = flags;
            out.* = @ptrFromInt(0x100);
            return 0;
        }
        fn destroy(_: Handle) callconv(.c) Status {
            return 0;
        }
        fn stateCreate(_: Handle, out: *State) callconv(.c) Status {
            const id = next_state_id;
            next_state_id += 1;
            states_alive += 1;
            out.* = @ptrFromInt(0x1000 + id * 16);
            return 0;
        }
        fn stateDestroy(_: State) callconv(.c) Status {
            states_alive -= 1;
            return 0;
        }
        fn decodeOne(_: Handle, _: State, _: [*]const u8, _: usize, _: c_int, _: *Image, _: cuda.abi.Stream) callconv(.c) Status {
            decode_calls += 1;
            return 0;
        }
        fn batchInit(_: Handle, _: State, _: c_int, _: c_int, _: c_int) callconv(.c) Status {
            init_calls += 1;
            return 0;
        }
        fn decodeBatch(_: Handle, _: State, _: [*]const [*]const u8, _: [*]const usize, _: [*]Image, _: cuda.abi.Stream) callconv(.c) Status {
            decode_calls += 1;
            if (fail_next_decode) {
                fail_next_decode = false;
                return 2;
            }
            return 0;
        }
    };

    const api: Api = .{
        .nvjpegCreate = Fake.create,
        .nvjpegCreateEx = Fake.createEx,
        .nvjpegDestroy = Fake.destroy,
        .nvjpegJpegStateCreate = Fake.stateCreate,
        .nvjpegJpegStateDestroy = Fake.stateDestroy,
        .nvjpegDecode = Fake.decodeOne,
        .nvjpegDecodeBatchedInitialize = Fake.batchInit,
        .nvjpegDecodeBatched = Fake.decodeBatch,
    };

    var dummy_buf: [16]u8 = @splat(0xaa);
    var items_arr: [16][]const u8 = @splat(&dummy_buf);
    var devs_arr: [16]u64 = @splat(0x2000);
    var pitches_arr: [16]usize = @splat(1920);
    const stream: cuda.Stream = .{ .d = undefined, .handle = null };

    // 1. Clean mode: 7 -> 7 -> 2 -> 7 -> 2 -> 16 -> 7 -> 2 should only initialize 3 times total!
    Fake.reset();
    var nj = NvJpeg.openWithApi(null, api, true, backend_hardware, true).?;
    try std.testing.expectEqual(flag_enable_memory_pools | flag_upsampling_interp, nj.flags_used);
    const seq = [_]usize{ 7, 7, 2, 7, 2, 16, 7, 2 };
    for (seq) |n| {
        try std.testing.expect(nj.decodeBatch(std.testing.allocator, items_arr[0..n], devs_arr[0..n], pitches_arr[0..n], stream));
    }
    try std.testing.expectEqual(@as(usize, 3), Fake.init_calls);
    try std.testing.expectEqual(@as(u64, 3), nj.batch_inits);

    // 2. Failed batch resets that slot so next call re-initializes cleanly.
    Fake.fail_next_decode = true;
    try std.testing.expect(!nj.decodeBatch(std.testing.allocator, items_arr[0..7], devs_arr[0..7], pitches_arr[0..7], stream));
    try std.testing.expect(nj.decodeBatch(std.testing.allocator, items_arr[0..7], devs_arr[0..7], pitches_arr[0..7], stream));
    try std.testing.expectEqual(@as(usize, 4), Fake.init_calls);

    // 3. Distinct batch sizes beyond max_batch_states (8) evict LRU slot without leaking states.
    for ([_]usize{ 3, 4, 5, 6, 8, 9, 10 }) |n| {
        try std.testing.expect(nj.decodeBatch(std.testing.allocator, items_arr[0..n], devs_arr[0..n], pitches_arr[0..n], stream));
    }
    try std.testing.expectEqual(max_batch_states, nj.batch_slot_count);
    nj.deinit();
    try std.testing.expectEqual(@as(usize, 0), Fake.states_alive);

    // 4. Fallback when backend rejects NVJPEG_FLAGS_UPSAMPLING_WITH_INTERPOLATION: falls back to memory pools cleanly.
    Fake.reset();
    Fake.reject_interp_flag = true;
    var nj2 = NvJpeg.openWithApi(null, api, true, backend_hardware, true).?;
    try std.testing.expectEqual(flag_enable_memory_pools, nj2.flags_used);
    nj2.deinit();
    try std.testing.expectEqual(@as(usize, 0), Fake.states_alive);
    try std.testing.expectEqual(backend_gpu_hybrid, parseBackendOverride("gpu_hybrid"));
    try std.testing.expectEqual(backend_hardware, parseBackendOverride(null));
}
