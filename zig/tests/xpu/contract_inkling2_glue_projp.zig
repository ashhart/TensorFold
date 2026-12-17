//! Inkling 2's XPU prompt projections under the contract: ink2_proj_p against ink2_proj, and against the DPAS model.
const std = @import("std");
const k_ = @import("contract_inkling2_glue_case.zig");
const proj_k = @import("contract_inkling2_glue_proj.zig");
const Case = k_.Case;
const Ptr = k_.Ptr;
const G = k_.G;
const c = k_.c;
const Xg = @import("inkling2_xpu").glue;
const Which = proj_k.Which;

fn shp(rows: usize, n: usize, w: Which) c.Shape {
    return .{ .rows = rows, .n = n, .k = @backingInt(w) };
}

// the host model is slow: the DPAS-model rows stay short, the byte comparisons run the long prompts
const model_mini = [_]c.Shape{ shp(33, 8664, .global), shp(40, 8600, .sliding), shp(65, 2304, .wo), shp(17, 2048, .head) };
const model_tiny = [_]c.Shape{ shp(33, 1620, .global), shp(60, 1604, .sliding), shp(65, 256, .wo) };
const bytes_mini = [_]c.Shape{
    shp(33, 8664, .global),  shp(60, 8664, .global),   shp(64, 8664, .global), shp(65, 8664, .global),
    shp(300, 8664, .global), shp(129, 8600, .sliding), shp(100, 2304, .wo),    shp(60, 8208, .head),
    shp(300, 8208, .head),   shp(33, 201024, .head),   shp(65, 201024, .head),
};
const bytes_tiny = [_]c.Shape{ shp(60, 1620, .global), shp(65, 1604, .sliding), shp(100, 256, .wo) };

/// Rows of a decode launch: ink2_proj's limit, the windows the other path runs the prompt in.
const window = Xg.proj_rows;

pub const projp = struct {
    pub fn served(tiny: bool, mode: k_.Mode) []const c.Shape {
        return if (mode == .reference) (if (tiny) &model_tiny else &model_mini) else (if (tiny) &bytes_tiny else &bytes_mini);
    }

    pub fn prepare(s: *Case) !bool {
        return proj_k.proj.prepareUpTo(s, 1 << 20);
    }

    /// The prompt kernel on the case's own kernels; the baseline's decode kernel in windows when `k` is not the case's.
    pub fn launch(s: *Case, k: *const G.Kernels, dst: [6]Ptr, _: bool) !void {
        const d = proj_k.proj.dims(s);
        const R: u32 = @intCast(s.shape.rows);
        if (k == &s.kern) {
            var buf: [8]Xg.proj.Seg = undefined;
            const segs = proj_k.proj.segsOf(s, &buf);
            var rb: [8]Xg.proj.Run = undefined;
            const runs = if (d.which == .wo or d.which == .head) Xg.proj.whole(@intCast(s.extra[0]), &rb) else Xg.proj.runs(segs, &rb);
            return s.pp.?.project(s.stream(), proj_k.proj.weight(s), .{ s.in[2], s.in[3], s.in[4] }, dst[0], @intCast(d.K), R, runs);
        }
        try windows(s, k);
        try s.rig.put(dst[0], s.cat.items);
    }

    /// The decode kernel in windows of 32 rows, each window's slices moved to the prompt's layout (R * oc + row * j).
    fn windows(s: *Case, k: *const G.Kernels) !void {
        const d = proj_k.proj.dims(s);
        const R = s.shape.rows;
        var buf: [8]Xg.proj.Seg = undefined;
        const segs = proj_k.proj.segsOf(s, &buf);
        try s.cat.resize(s.rig.a, R * d.cols * 2);
        @memset(s.cat.items, 0xff);
        const one = try s.rig.scratch(window * d.cols * 2);
        var r0: usize = 0;
        while (r0 < R) : (r0 += window) {
            const n = @min(window, R - r0);
            try s.poison(one, n * d.cols * 2);
            const x: [3]Ptr = .{ Xg.at(s.in[2], r0 * d.K * 2), Xg.at(s.in[3], r0 * d.K * 2), Xg.at(s.in[4], r0 * d.K * 2) };
            try G.project(k, s.stream(), proj_k.proj.weight(s), x, one, @intCast(d.K), @intCast(n));
            const got = try s.rig.bytes(one, n * d.cols * 2);
            for (segs) |g| for (0..n) |r| {
                @memcpy(s.cat.items[(R * g.oc + (r0 + r) * g.j) * 2 ..][0 .. g.j * 2], got[(n * g.oc + r * g.j) * 2 ..][0 .. g.j * 2]);
            };
        }
    }

    pub fn apart(s: *Case) !void {
        try windows(s, &s.kern);
    }

    pub const refCheck = proj_k.proj.refCheck;
};
