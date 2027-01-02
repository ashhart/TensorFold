//! Where every ModelOpt NVFP4 routed expert's bytes sit in a Qwen4 checkpoint, from the headers alone.
const std = @import("std");
const core = @import("core");
const fsr = if (@hasDecl(core, "fsr")) core.fsr else @import("fsr");
const moe = @import("safetensors_moe.zig");

/// An expert's stored runs: the three projections' codes, and their e4m3 scales.
pub const components = 2;
const suffixes = [components][]const u8{ "weight", "weight_scale" };
pub const projections = moe.projections;
pub const Expert = [components]fsr.reader.Span;

/// Each projection's place inside a run, in the order of `projections`; the same for every expert.
pub const Run = struct { offset: [projections.len]usize, length: [projections.len]usize };
pub const Layout = [components]Run;

/// `length` bytes of `file` at `offset` go `slot_offset` bytes into the run.
pub const Piece = struct { file: usize, offset: u64, length: usize, slot_offset: usize };
/// A run whose projections are not stored back to back in the first expert's order, as at a shard boundary.
pub const Split = struct { pieces: [projections.len]Piece, count: usize };

/// A split's span names file `files` (one past the checkpoint's) at `index << split_shift`.
pub const split_shift = 32;

pub const Catalog = struct {
    a: std.mem.Allocator,
    /// `layer * experts + expert`.
    spans: []Expert,
    splits: []Split,
    layout: Layout,
    strides: [components]usize,

    pub fn deinit(c: *Catalog) void {
        c.a.free(c.spans);
        c.a.free(c.splits);
    }
};

fn find(files: anytype, name: []const u8) !fsr.reader.Span {
    var found: ?fsr.reader.Span = null;
    for (files, 0..) |*f, i| if (f.names.get(name)) |e| {
        if (found != null) return error.DuplicateTensor;
        if (e.end <= e.begin) return error.InvalidNvfp4ExpertLayout;
        found = .{ .file = i, .offset = try std.math.add(u64, f.data, e.begin), .length = e.end - e.begin };
    };
    return found orelse error.MissingTensor;
}

/// The first expert fixes the layout: each run as it is stored, which must be one contiguous range.
fn layoutOf(parts: [projections.len]fsr.reader.Span) !Run {
    var lo: u64 = std.math.maxInt(u64);
    var total: usize = 0;
    for (parts) |s| {
        lo = @min(lo, s.offset);
        total += s.length;
    }
    var run: Run = undefined;
    for (parts, 0..) |s, p| {
        if (s.file != parts[0].file or s.offset - lo + s.length > total) return error.Qwen4ExpertRunNotContiguous;
        for (parts[p + 1 ..]) |t| if (s.offset < t.offset + t.length and t.offset < s.offset + s.length) return error.Qwen4ExpertRunNotContiguous;
        run.offset[p] = @intCast(s.offset - lo);
        run.length[p] = s.length;
    }
    return run;
}

/// The pieces of a run in slot order, neighbours joined where they touch both in the file and in the slot.
fn split(parts: [projections.len]fsr.reader.Span, run: Run) Split {
    var order: [projections.len]usize = .{ 0, 1, 2 };
    std.mem.sort(usize, &order, run.offset, struct {
        fn before(offset: [projections.len]usize, x: usize, y: usize) bool {
            return offset[x] < offset[y];
        }
    }.before);
    var out: Split = .{ .pieces = undefined, .count = 0 };
    for (order) |p| {
        const s = parts[p];
        if (out.count > 0) {
            const last = &out.pieces[out.count - 1];
            if (last.file == s.file and last.offset + last.length == s.offset and last.slot_offset + last.length == run.offset[p]) {
                last.length += s.length;
                continue;
            }
        }
        out.pieces[out.count] = .{ .file = s.file, .offset = s.offset, .length = s.length, .slot_offset = run.offset[p] };
        out.count += 1;
    }
    return out;
}

/// `files` are the checkpoint's shards (`checkpoint.files.items`) and `prefix` the text model's, before "layers.".
pub fn open(a: std.mem.Allocator, files: anytype, prefix: []const u8, layers: usize, experts: usize) !Catalog {
    if (layers == 0 or experts == 0) return error.InvalidPoolShape;
    const spans = try a.alloc(Expert, try std.math.mul(usize, layers, experts));
    errdefer a.free(spans);
    var splits: std.ArrayList(Split) = .empty;
    errdefer splits.deinit(a);
    var layout: Layout = undefined;
    var name: [320]u8 = undefined;
    for (spans, 0..) |*out, key| {
        var parts: [components][projections.len]fsr.reader.Span = undefined;
        for (projections, 0..) |projection, p| {
            for (suffixes, 0..) |suffix, c|
                parts[c][p] = try find(files, try std.fmt.bufPrint(&name, "{s}layers.{d}.mlp.experts.{d}.{s}.{s}", .{ prefix, key / experts, key % experts, projection, suffix }));
            // two codes a byte, and one scale byte for sixteen codes
            if (parts[0][p].length != 8 * parts[1][p].length) return error.InvalidNvfp4ExpertLayout;
        }
        for (parts, 0..) |part, c| {
            if (key == 0) layout[c] = try layoutOf(part);
            const run = layout[c];
            var total: usize = 0;
            for (part, run.length) |s, length| {
                if (s.length != length) return error.Qwen4ExpertLayoutVaries;
                total += length;
            }
            const cut = split(part, run);
            if (cut.count == 1) {
                out[c] = .{ .file = cut.pieces[0].file, .offset = cut.pieces[0].offset, .length = total };
            } else {
                out[c] = .{ .file = files.len, .offset = @as(u64, splits.items.len) << split_shift, .length = total };
                try splits.append(a, cut);
            }
        }
    }
    var strides: [components]usize = undefined;
    for (spans[0], &strides) |s, *stride| stride.* = s.length;
    return .{ .a = a, .spans = spans, .splits = try splits.toOwnedSlice(a), .layout = layout, .strides = strides };
}
