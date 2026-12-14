//! Host-only CUDA recording driver shared by the DFlash frame tests.
const std = @import("std");
const q = @import("qwen35");
const cuda = @import("cuda");

pub const Record = struct {
    const HeadProjection = struct { columns: c_int, rows: c_int };
    pub var counts: [16]usize = @splat(0);
    pub var max_rows: u32 = 0;
    pub var uploads: usize = 0;
    pub var downloads: usize = 0;
    pub var waits: usize = 0;
    pub var fail: bool = false;
    pub var last_norm_input: u64 = 0;
    pub var token_bias: u32 = 0;
    pub var block: usize = 8;
    pub var staged_words: usize = 0;
    pub var head_projections: [8]HeadProjection = undefined;
    pub var head_projection_count: usize = 0;
    pub fn launch(f: cuda.abi.Function, x: c_uint, _: c_uint, z: c_uint, threads: c_uint, _: c_uint, _: c_uint, _: c_uint, _: cuda.abi.Stream, args: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) cuda.abi.Result {
        const id = @intFromPtr(f);
        if (id < counts.len) counts[id] += 1;
        if (id == 13) last_norm_input = @as(*const u64, @ptrCast(@alignCast(args.?[0].?))).*;
        if (id == 1) max_rows = @max(max_rows, x);
        if (id == 14) {
            const parts = @as(*const cuda.qlinear.Parts, @ptrCast(@alignCast(args.?[2].?))).*;
            const columns = parts.p[0].n;
            if (columns > 256) {
                head_projections[head_projection_count] = .{
                    .columns = columns,
                    .rows = @as(*const c_int, @ptrCast(@alignCast(args.?[3].?))).*,
                };
                head_projection_count += 1;
            }
        }
        if (id == 5) {
            std.debug.assert(z == 9 and threads == 128);
            if (fail) return cuda.abi.error_not_ready;
        }
        return cuda.abi.success;
    }
    pub fn upload(_: u64, _: ?*const anyopaque, _: usize, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        uploads += 1;
        return cuda.abi.success;
    }
    pub fn copyDevice(_: u64, _: u64, _: usize, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        return cuda.abi.success;
    }
    pub fn copy2d(_: *const cuda.abi.Memcpy2D, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        return cuda.abi.success;
    }
    pub fn download(dst: ?*anyopaque, _: u64, bytes: usize, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        const data = @as([*]u8, @ptrCast(dst.?))[0..bytes];
        @memset(data, 0);
        const at = @intFromPtr(data.ptr);
        const word_download = if (staged_words == 0) downloads == 0 else at >= staged_words and at < staged_words + q.draft.frame.max_rows * 43 * 4;
        if (word_download) {
            const words = std.mem.bytesAsSlice(u32, data);
            const base = if (staged_words == 0) 0 else (@intFromPtr(data.ptr) - staged_words) / 4;
            for (0..words.len / 43) |local| {
                const row = base / 43 + local;
                words[local * 43 + 2] = @intCast(17 + Record.token_bias + row / (block - 1));
                words[local * 43 + 3] = @intCast(128 + Record.token_bias + row / (block - 1));
                words[local * 43 + 22] = @bitCast(@as(f32, 1) + @as(f32, @floatFromInt(Record.token_bias)));
                words[local * 43 + 23] = @bitCast(@as(f32, @floatFromInt(Record.token_bias)));
            }
        }
        downloads += 1;
        return cuda.abi.success;
    }
    pub fn wait(_: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        waits += 1;
        return cuda.abi.success;
    }
};
