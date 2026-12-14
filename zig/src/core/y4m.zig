//! YUV4MPEG2 (Y4M) out: BT.709 RGB24 to limited-range YUV420P/444 frames, or exact planar frames, incrementally.
const std = @import("std");

/// Widest side a frame may name, matching Y4M's decimal dimensions and every supported encoder's range.
pub const max_dimension: u32 = 32768;
/// Most pixels one frame may hold (2^28): a bounded budget for the caller's RGB24 buffer and our row scratch.
pub const max_pixels: u64 = 1 << 28;

pub const Chroma = enum {
    /// 4:2:0, C420jpeg siting: both sides even.
    yuv420p,
    /// 4:4:4, C444: any positive sides, written and read back plane for plane.
    yuv444p,
};

pub const Options = struct {
    width: u32,
    height: u32,
    fps_num: u32,
    fps_den: u32 = 1,
    chroma: Chroma = .yuv420p,
};

pub const Error = std.Io.Writer.Error || std.mem.Allocator.Error || error{
    InvalidWidth,
    InvalidHeight,
    InvalidFps,
    OddDimensions,
    TooLarge,
    BufferSize,
    Chroma,
    NotStarted,
    Started,
    Finished,
    Failed,
};

const State = enum { fresh, ready, done, failed };

/// One frame's BT.709 coefficients in 16.16: Y' = 0.2126 R + 0.7152 G + 0.0722 B (Kr, Kg, Kb).
const kr: i32 = 13933;
const kg: i32 = 46871;
const kb: i32 = 4732;
/// Chroma gain in 16.16: 224 / (2 (1 - Kb) * 255) for U, 224 / (2 (1 - Kr) * 255) for V.
const u_gain: i32 = 31024;
const v_gain: i32 = 36557;

const Plane = enum { u, v };

fn clamp(v: i32, lo: i32, hi: i32) u8 {
    return @intCast(std.math.clamp(v, lo, hi));
}

/// Y' in 16.16, 0..255, rounded.
fn lumaFull(r: u8, g: u8, b: u8) i32 {
    return (@as(i32, r) * kr + @as(i32, g) * kg + @as(i32, b) * kb + 32768) >> 16;
}

/// Limited-range luma: 16 + 219 Y' / 255, in [16, 235] (BT.709, AVCOL_RANGE_MPEG).
fn luma709(r: u8, g: u8, b: u8) u8 {
    return clamp(16 + @divTrunc(lumaFull(r, g, b) * 219 + 127, 255), 16, 235);
}

// Y = 16 + 219 Y'/255; U = 128 + 224 (B - Y')/(2 (1 - Kb) * 255); V = 128 + 224 (R - Y')/(2 (1 - Kr) * 255).

/// Limited-range chroma: 128 + 224 Cb/Cr / 255, in [16, 240], floored so negative values round symmetrically.
fn chroma709(comptime plane: Plane, r: u8, g: u8, b: u8) u8 {
    const diff = if (plane == .u) @as(i32, b) - lumaFull(r, g, b) else @as(i32, r) - lumaFull(r, g, b);
    const gain = if (plane == .u) u_gain else v_gain;
    return clamp(128 + @divFloor(diff * gain + 32768, 65536), 16, 240);
}

/// An incremental writer over any `std.Io.Writer`: init, writeHeader, exact planes or RGB24, then finish.
pub const Writer = struct {
    out: *std.Io.Writer,
    gpa: std.mem.Allocator,
    width: usize,
    height: usize,
    fps_num: u32,
    fps_den: u32,
    chroma: Chroma,
    /// One row of scratch: width bytes covers a luma row and either chroma row.
    row: []u8,
    rgb_len: usize,
    luma_len: usize,
    chroma_len: usize,
    frames: u64 = 0,
    state: State = .fresh,

    /// Check the frame's geometry and take one row of scratch; the header is written by `writeHeader`.
    pub fn init(gpa: std.mem.Allocator, out: *std.Io.Writer, options: Options) Error!Writer {
        const w: usize = options.width;
        const h: usize = options.height;
        if (options.width == 0) return error.InvalidWidth;
        if (options.height == 0) return error.InvalidHeight;
        if (options.width > max_dimension or options.height > max_dimension) return error.TooLarge;
        if (options.fps_num == 0 or options.fps_den == 0) return error.InvalidFps;
        if (options.chroma == .yuv420p and ((w & 1) != 0 or (h & 1) != 0)) return error.OddDimensions;
        const pixels = std.math.mul(usize, w, h) catch return error.TooLarge;
        if (pixels > max_pixels) return error.TooLarge;
        const rgb_len = std.math.mul(usize, pixels, 3) catch return error.TooLarge;
        const chroma_len = switch (options.chroma) {
            .yuv420p => std.math.mul(usize, w / 2, h / 2) catch return error.TooLarge,
            .yuv444p => pixels,
        };
        return .{
            .out = out,
            .gpa = gpa,
            .width = w,
            .height = h,
            .fps_num = options.fps_num,
            .fps_den = options.fps_den,
            .chroma = options.chroma,
            .row = try gpa.alloc(u8, w),
            .rgb_len = rgb_len,
            .luma_len = pixels,
            .chroma_len = chroma_len,
        };
    }

    pub fn deinit(self: *Writer) void {
        if (self.row.len != 0) self.gpa.free(self.row);
        self.row = &.{};
    }

    /// YUV4MPEG2 with C420jpeg/C444, its XYSCSS pairing, limited range and the BT.709 tag; exactly once.
    pub fn writeHeader(self: *Writer) Error!void {
        switch (self.state) {
            .fresh => {},
            .ready => return error.Started,
            .done => return error.Finished,
            .failed => return error.Failed,
        }
        self.state = .failed;
        const tags = switch (self.chroma) {
            .yuv420p => "C420jpeg XYSCSS=420JPEG XCOLORRANGE=LIMITED XCOLORSPACE=BT709",
            .yuv444p => "C444 XYSCSS=444 XCOLORRANGE=LIMITED XCOLORSPACE=BT709",
        };
        try self.out.print(
            "YUV4MPEG2 W{d} H{d} F{d}:{d} Ip A1:1 {s}\n",
            .{ self.width, self.height, self.fps_num, self.fps_den, tags },
        );
        self.state = .ready;
    }

    /// One packed RGB24 frame (width * height * 3 bytes): BT.709 limited-range planes, written without a second copy.
    pub fn writeRgb24Frame(self: *Writer, rgb: []const u8) Error!void {
        try self.take();
        if (rgb.len != self.rgb_len) {
            self.state = .failed;
            return error.BufferSize;
        }
        self.state = .failed;
        try self.out.writeAll("FRAME\n");
        try self.writeLuma(rgb);
        switch (self.chroma) {
            .yuv420p => {
                try self.write420(rgb, .u);
                try self.write420(rgb, .v);
            },
            .yuv444p => {
                try self.write444(rgb, .u);
                try self.write444(rgb, .v);
            },
        }
        self.frames += 1;
        self.state = .ready;
    }

    /// One frame of caller-owned planes, copied exactly: y is width * height, u and v are (width / 2) * (height / 2).
    pub fn writeYuv420pFrame(self: *Writer, y: []const u8, u: []const u8, v: []const u8) Error!void {
        try self.take();
        if (self.chroma != .yuv420p) return error.Chroma;
        if (y.len != self.luma_len or u.len != self.chroma_len or v.len != self.chroma_len) {
            self.state = .failed;
            return error.BufferSize;
        }
        self.state = .failed;
        try self.out.writeAll("FRAME\n");
        try self.out.writeAll(y);
        try self.out.writeAll(u);
        try self.out.writeAll(v);
        self.frames += 1;
        self.state = .ready;
    }

    /// One frame of caller-owned 4:4:4 planes, copied exactly: every plane is width * height bytes.
    pub fn writeYuv444pFrame(self: *Writer, y: []const u8, u: []const u8, v: []const u8) Error!void {
        try self.take();
        if (self.chroma != .yuv444p) return error.Chroma;
        if (y.len != self.luma_len or u.len != self.luma_len or v.len != self.luma_len) {
            self.state = .failed;
            return error.BufferSize;
        }
        self.state = .failed;
        try self.out.writeAll("FRAME\n");
        try self.out.writeAll(y);
        try self.out.writeAll(u);
        try self.out.writeAll(v);
        self.frames += 1;
        self.state = .ready;
    }

    /// Flushes the sink and ends the stream; a second call is a no-op, and frames after it refuse.
    pub fn finish(self: *Writer) Error!void {
        switch (self.state) {
            .fresh => return error.NotStarted,
            .done => return,
            .failed => return error.Failed,
            .ready => {},
        }
        self.state = .failed;
        try self.out.flush();
        self.state = .done;
    }

    fn take(self: *Writer) Error!void {
        switch (self.state) {
            .ready => return,
            .fresh => return error.NotStarted,
            .done => return error.Finished,
            .failed => return error.Failed,
        }
    }

    fn writeLuma(self: *Writer, rgb: []const u8) Error!void {
        var row: usize = 0;
        while (row < self.height) : (row += 1) {
            const at = row * self.width * 3;
            for (0..self.width) |x| {
                const o = at + x * 3;
                self.row[x] = luma709(rgb[o], rgb[o + 1], rgb[o + 2]);
            }
            try self.out.writeAll(self.row[0..self.width]);
        }
    }

    fn write420(self: *Writer, rgb: []const u8, comptime plane: Plane) Error!void {
        const h2 = self.height / 2;
        const w2 = self.width / 2;
        var cy: usize = 0;
        while (cy < h2) : (cy += 1) {
            for (0..w2) |cx| {
                var sum: u32 = 0;
                inline for (0..2) |dy| {
                    inline for (0..2) |dx| {
                        const o = ((2 * cy + dy) * self.width + 2 * cx + dx) * 3;
                        sum += chroma709(plane, rgb[o], rgb[o + 1], rgb[o + 2]);
                    }
                }
                self.row[cx] = @intCast(@divTrunc(sum + 2, 4));
            }
            try self.out.writeAll(self.row[0..w2]);
        }
    }

    fn write444(self: *Writer, rgb: []const u8, comptime plane: Plane) Error!void {
        var row: usize = 0;
        while (row < self.height) : (row += 1) {
            const at = row * self.width * 3;
            for (0..self.width) |x| {
                const o = at + x * 3;
                self.row[x] = chroma709(plane, rgb[o], rgb[o + 1], rgb[o + 2]);
            }
            try self.out.writeAll(self.row[0..self.width]);
        }
    }
};
