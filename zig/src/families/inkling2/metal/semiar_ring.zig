//! Semi-AR draft ring window: which ring width and sink a stream may store, what they cost and which rows a walk reads.
const std = @import("std");
const c = @import("../semiar_config.zig");

pub const Error = error{
    SemiARRingUnsupportedWidth,
    SemiARRingUnsupportedSink,
    SemiARRingSinkNeedsWindow,
    SemiARRingWindowTooWide,
};

/// Ring widths whose body is a power of two, so a position's slot is its low bits.
pub const widths = [_]u32{ 128, 256, 512, 1024, 2048 };

/// Rows the write-once sink keeps beside a narrower body.
pub const sink_rows: u32 = 64;

/// Bytes one stored row of a layer takes: eight heads of 128 FP8 codes and a scale, for the keys and for the values.
pub const row_bytes: usize = c.kv_heads * (c.head_dim + 4) * 2;

/// Whether `width` is a ring width a stream can store its context at.
pub fn supported(width: u32) bool {
    for (widths) |w| if (w == width) return true;
    return false;
}

/// One stream's stored context: the BF16 window, or an FP8 body of `width` rows with an optional sink.
pub const Layout = struct {
    width: u32 = 0,
    sink: u32 = 0,

    /// The pairs a stream may store: a known width, a sink of its own size or none, and neither one past the window.
    pub fn init(width: u32, sink: u32) Error!Layout {
        if (width != 0 and !supported(width)) return error.SemiARRingUnsupportedWidth;
        if (sink != 0 and sink != sink_rows) return error.SemiARRingUnsupportedSink;
        if (width == 0 and sink != 0) return error.SemiARRingSinkNeedsWindow;
        if (@as(usize, width) + @as(usize, sink) > c.window_size) return error.SemiARRingWindowTooWide;
        return .{ .width = width, .sink = sink };
    }

    /// Rows of the newest context the circular body holds, before any sink rows.
    pub fn window(l: Layout) u32 {
        return if (l.width == 0) c.window_size else l.width;
    }

    /// Whether the context is stored as FP8 codes rather than BF16 rows.
    pub fn quantized(l: Layout) bool {
        return l.width != 0;
    }

    /// BF16 keys and values of `rows` rows, for every layer.
    pub fn bf16Bytes(rows: usize) usize {
        return c.layers_n * 2 * rows * c.kv_width * 2;
    }

    /// Every FP8 plane and scale of the body and the sink, for every layer; the same at every frontier.
    pub fn planeBytes(l: Layout) usize {
        std.debug.assert(l.quantized());
        return c.layers_n * (@as(usize, l.width) + @as(usize, l.sink)) * row_bytes;
    }

    /// Bytes one stream's context takes: the BF16 rows it committed, or the fixed FP8 planes.
    pub fn contextBytes(l: Layout, rows: usize) usize {
        return if (l.quantized()) l.planeBytes() else bf16Bytes(rows);
    }

    /// The newest committed positions the body holds: `min(frontier, window)` of them.
    pub fn bodyRows(l: Layout, frontier: usize) usize {
        return @min(frontier, @as(usize, l.window()));
    }

    /// The oldest positions outside the body, up to the sink's size; 0 without a sink.
    pub fn sinkRows(l: Layout, frontier: usize) usize {
        if (l.sink == 0) return 0;
        return @min(@as(usize, l.sink), frontier -| l.bodyRows(frontier));
    }

    /// Rows a walk reads at a frontier: the sink's, then the body's.
    pub fn contextRows(l: Layout, frontier: usize) usize {
        return l.bodyRows(frontier) + l.sinkRows(frontier);
    }

    /// The committed position of walk row `row`: the sink counts up from zero, then the body up to the frontier.
    pub fn position(l: Layout, row: usize, frontier: usize) usize {
        const sink = l.sinkRows(frontier);
        return if (row < sink) row else frontier - l.bodyRows(frontier) + row - sink;
    }

    /// Where a body position is stored: its low bits in the power-of-two body.
    pub fn slot(l: Layout, pos: usize) usize {
        return pos & (@as(usize, l.window()) - 1);
    }

    /// Whether a commit at `pos` also writes the sink: the first rows only, each once.
    pub fn entersSink(l: Layout, pos: usize) bool {
        return l.sink != 0 and pos < @as(usize, l.sink);
    }

    /// The position a sink row's unrotated key is rotated at when a walk reads it: contiguous behind the body.
    pub fn sinkRotation(l: Layout, row: usize, frontier: usize) usize {
        return frontier - l.contextRows(frontier) + row;
    }
};
