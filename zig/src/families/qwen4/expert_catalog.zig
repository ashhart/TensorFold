//! The expert cache's catalog: header-only spans of every routed expert's stored runs (expert_cache.zig).
const std = @import("std");
const fsr = @import("core").fsr;
const ec = @import("expert_cache.zig");

fn span(ck: anytype, name: []const u8) !fsr.reader.Span {
    var found: ?fsr.reader.Span = null;
    for (ck.files.items, 0..) |*f, i| if (f.names.get(name)) |e| {
        if (found != null) return error.DuplicateTensor;
        found = .{ .file = i, .offset = try std.math.add(u64, f.data, e.begin), .length = e.end - e.begin };
    };
    return found orelse error.MissingTensor;
}

/// Header-only spans of every expert's two stored runs (codes, scales).
pub fn catalog(a: std.mem.Allocator, ck: anytype, prefix: []const u8, layers: usize, experts: usize, extra: ?[]const u8) !struct { spans: []ec.Expert, strides: [ec.components]usize, layout: ec.Layout, splits: []ec.Split } {
    if (layers == 0 or experts == 0) return error.InvalidPoolShape;
    const per = ec.keysPerLayer(experts);
    const all = layers + @intFromBool(extra != null);
    const spans = try a.alloc(ec.Expert, all * per);
    errdefer a.free(spans);
    var splits: std.ArrayList(ec.Split) = .empty;
    errdefer splits.deinit(a);
    var layout: ?ec.Layout = null;
    var name: [320]u8 = undefined;
    const virtual = ck.files.items.len;
    for (0..all) |layer| {
        for (0..experts) |expert| {
            const key = layer * per + expert;
            var parts: [2][3]fsr.reader.Span = undefined;
            for (ec.projections, 0..) |projection, p| for (ec.suffixes, 0..) |suffix, c| {
                const s = try span(ck, if (layer < layers)
                    try std.fmt.bufPrint(&name, "{s}layers.{d}.mlp.experts.{d}.{s}.{s}", .{ prefix, layer, expert, projection, suffix })
                else
                    try std.fmt.bufPrint(&name, "{s}{d}.{s}.{s}", .{ extra.?, expert, projection, suffix }));
                if (s.length == 0) return error.BadExpertTensor;
                parts[c][p] = s;
            };
            for (0..3) |p| if (parts[0][p].length % 8 != 0 or parts[0][p].length / 8 != parts[1][p].length) return error.InvalidNvfp4ExpertLayout;
            if (layout == null) {
                // the first expert fixes the slot layout: each run as stored, which must be one contiguous range
                var l: ec.Layout = undefined;
                for (parts, 0..) |run, c| {
                    var lo: u64 = std.math.maxInt(u64);
                    var total: usize = 0;
                    for (run) |sp| {
                        if (sp.file != run[0].file) return error.Qwen4ExpertRunNotContiguous;
                        lo = @min(lo, sp.offset);
                        total += sp.length;
                    }
                    for (run, 0..) |sp, i| for (run[i + 1 ..]) |t| {
                        if (sp.offset < t.offset + t.length and t.offset < sp.offset + sp.length) return error.Qwen4ExpertRunNotContiguous;
                    };
                    for (run, 0..) |sp, p| {
                        if (sp.offset + sp.length > lo + total) return error.Qwen4ExpertRunNotContiguous;
                        if (c == 0) {
                            l.w_off[p] = @intCast(sp.offset - lo);
                            l.w_len[p] = sp.length;
                        } else {
                            l.s_off[p] = @intCast(sp.offset - lo);
                            l.s_len[p] = sp.length;
                        }
                    }
                }
                layout = l;
            }
            const l = layout.?;
            for (parts, 0..) |run, c| {
                const off = if (c == 0) l.w_off else l.s_off;
                const len = if (c == 0) l.w_len else l.s_len;
                const total = len[0] + len[1] + len[2];
                var lo: u64 = std.math.maxInt(u64);
                for (run, 0..) |sp, p| {
                    if (sp.length != len[p]) return error.Qwen4ExpertLayoutVaries;
                    lo = @min(lo, sp.offset);
                }
                const same = for (run, 0..) |sp, p| {
                    if (sp.file != run[0].file or sp.offset != lo + off[p]) break false;
                } else true;
                if (same) {
                    spans[key][c] = .{ .file = run[0].file, .offset = lo, .length = total };
                    continue;
                }
                // pieces in slot order, neighbours merged when contiguous both in the file and in the slot
                var order: [3]usize = .{ 0, 1, 2 };
                std.mem.sort(usize, &order, off, struct {
                    fn lt(o: [3]usize, x: usize, y: usize) bool {
                        return o[x] < o[y];
                    }
                }.lt);
                var sp: ec.Split = .{ .pieces = undefined, .count = 0 };
                for (order) |p| {
                    const r = run[p];
                    if (sp.count > 0) {
                        const last = &sp.pieces[sp.count - 1];
                        if (last.file == r.file and last.offset + last.length == r.offset and last.slot_offset + last.length == off[p]) {
                            last.length += r.length;
                            continue;
                        }
                    }
                    sp.pieces[sp.count] = .{ .file = r.file, .offset = r.offset, .length = r.length, .slot_offset = off[p] };
                    sp.count += 1;
                }
                spans[key][c] = .{ .file = virtual, .offset = @as(u64, splits.items.len) << ec.split_shift, .length = total };
                try splits.append(a, sp);
            }
        }
        // The sentinel's key is never demanded or read; it carries a valid span only for the arena's admission.
        spans[layer * per + experts] = spans[layer * per];
    }
    const l = layout.?;
    return .{ .spans = spans, .strides = .{ l.w_len[0] + l.w_len[1] + l.w_len[2], l.s_len[0] + l.s_len[1] + l.s_len[2] }, .layout = l, .splits = try splits.toOwnedSlice(a) };
}
