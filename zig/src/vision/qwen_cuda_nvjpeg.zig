//! Runtime-loaded hardware nvJPEG (libnvjpeg.so.13) for direct JPEG -> GPU RGBI decode on Thor.
const std = @import("std");
const builtin = @import("builtin");
const cuda = @import("cuda");

const Status = c_int;
const Handle = ?*anyopaque;
const State = ?*anyopaque;

const backend_hardware: c_int = 3; // NVJPEG_BACKEND_HARDWARE
const output_rgbi: c_int = 5; // NVJPEG_OUTPUT_RGBI

pub const Image = extern struct {
    channel: [4]u64 = @splat(0),
    pitch: [4]usize = @splat(0),
};

const Api = struct {
    nvjpegCreate: *const fn (c_int, ?*anyopaque, *Handle) callconv(.c) Status,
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

pub const NvJpeg = struct {
    dl: *anyopaque,
    api: Api,
    handle: Handle,
    single_state: State,
    batch_state: State,
    batch_n: usize = 0,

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
        const info = @typeInfo(Api).@"struct";
        inline for (info.field_names) |fname| {
            const sym = dlsym(lib, fname) orelse {
                _ = dlclose(lib);
                return null;
            };
            @field(api, fname) = @ptrCast(@alignCast(sym));
        }
        var handle: Handle = null;
        if (api.nvjpegCreate(backend_hardware, null, &handle) != 0 or handle == null) {
            _ = dlclose(lib);
            return null;
        }
        var single: State = null;
        if (api.nvjpegJpegStateCreate(handle, &single) != 0 or single == null) {
            _ = api.nvjpegDestroy(handle);
            _ = dlclose(lib);
            return null;
        }
        var batch: State = null;
        if (api.nvjpegJpegStateCreate(handle, &batch) != 0 or batch == null) {
            _ = api.nvjpegJpegStateDestroy(single);
            _ = api.nvjpegDestroy(handle);
            _ = dlclose(lib);
            return null;
        }
        return .{ .dl = lib, .api = api, .handle = handle, .single_state = single, .batch_state = batch };
    }

    pub fn deinit(self: *NvJpeg) void {
        if (self.batch_state != null) _ = self.api.nvjpegJpegStateDestroy(self.batch_state);
        if (self.single_state != null) _ = self.api.nvjpegJpegStateDestroy(self.single_state);
        if (self.handle != null) _ = self.api.nvjpegDestroy(self.handle);
        _ = dlclose(self.dl);
        self.* = undefined;
    }

    pub fn decodeOne(self: *NvJpeg, bytes: []const u8, dst_dev: u64, pitch: usize, s: cuda.Stream) bool {
        var img: Image = .{};
        img.channel[0] = dst_dev;
        img.pitch[0] = pitch;
        return self.api.nvjpegDecode(self.handle, self.single_state, bytes.ptr, bytes.len, output_rgbi, &img, s.handle) == 0;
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
        if (self.batch_n != n) {
            if (self.api.nvjpegDecodeBatchedInitialize(self.handle, self.batch_state, @intCast(n), 4, output_rgbi) != 0) {
                self.batch_n = 0;
                return false;
            }
            self.batch_n = n;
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
        return self.api.nvjpegDecodeBatched(self.handle, self.batch_state, ptrs.ptr, lens.ptr, imgs.ptr, s.handle) == 0;
    }
};
