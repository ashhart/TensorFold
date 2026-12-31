//! Native Metal lossless BF16 linear, embedding, Engram gather, and grouped LatentMoE expert kernels.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");
const mv = @import("../../core/bf16_matvec.zig");

pub const Ref = struct { buffer: mtl.Buffer, offset: usize = 0 };
pub const Matrix = struct { w: mtl.Buffer, n: u32, k: u32 };
pub const EmbedTable = struct { w: mtl.Buffer, vocab: u32, hidden: u32 };
pub const ExpertWeights = struct { gate_up: mtl.Buffer, down: mtl.Buffer, experts: u32, width: u32, inner: u32 };
pub const Route = struct { pick: Ref, ids: Ref, members: Ref, count: Ref };
pub const Jobs = struct { offsets: Ref, order: Ref, ids: Ref };

pub const ExpertScratch = struct {
    order: mtl.Buffer,
    offsets: mtl.Buffer,
    identity: mtl.Buffer,

    pub fn init(device: mtl.Device, rows: usize, picks: usize) !ExpertScratch {
        const slots = try std.math.mul(usize, rows, picks);
        if (slots == 0 or slots > 8192) return error.BadHy4Bf16ExpertRows;
        const opts = mtl.ResourceOptions.shared;
        const order = try device.buffer(slots * @sizeOf(i32), opts);
        errdefer order.deinit();
        const offsets = try device.buffer(@max(slots, 1024) * @sizeOf(i32), opts);
        errdefer offsets.deinit();
        const identity = try device.buffer((picks + 1) * @sizeOf(i32), opts);
        for (identity.slice(i32, picks + 1), 0..) |*v, i| v.* = @intCast(i);
        return .{ .order = order, .offsets = offsets, .identity = identity };
    }

    pub fn deinit(self: *ExpertScratch) void {
        self.order.deinit();
        self.offsets.deinit();
        self.identity.deinit();
        self.* = undefined;
    }
};

const MvArgs = extern struct { rows: u32, n: u32, k: u32, ldy: u32 };
const EmbedArgs = extern struct { rows: u32, hidden: u32, vocab: u32 };
const ExpertArgs = extern struct {
    width: u32,
    inner: u32,
    experts: u32,
    pairs: u32,
    count: u32,
    picks: u32,
    swiglu_limit: f32,
    pad: u32 = 0,
};

pub const Options = struct {
    /// Opt-in Metal 4 NAX BF16 GEMM and prompt experts. Default false keeps bit-exact matvec across all row counts.
    use_nax: bool = false,
};

pub const Kernels = struct {
    matvec_1: [4]mtl.Pipeline,
    matvec_rows: [5]mtl.Pipeline,
    outputs: mv.Count,
    embed_pipe: mtl.Pipeline,
    engram_gather_pipe: mtl.Pipeline,
    experts_up: mtl.Pipeline,
    experts_down: mtl.Pipeline,
    compact: mtl.Pipeline,
    grouping: mtl.Pipeline,
    nax: ?Nax = null,

    const Nax = struct {
        gemm: mtl.Pipeline,
        gemm_sn: mtl.Pipeline,
        experts_up: mtl.Pipeline,
        experts_down: mtl.Pipeline,

        fn load(device: mtl.Device, lib: mtl.Library) ?Nax {
            if (!device.tensorUnits()) return null;
            const gemm = mtl.Pipeline.initOptional(device, lib, "tf_hy4_bf16_nax_gemm", false) catch return null;
            errdefer gemm.deinit();
            const gemm_sn = mtl.Pipeline.initOptional(device, lib, "tf_hy4_bf16_nax_gemm_sn", false) catch return null;
            errdefer gemm_sn.deinit();
            const eup = mtl.Pipeline.initOptional(device, lib, "tf_hy4_bf16_nax_experts_up", false) catch return null;
            errdefer eup.deinit();
            const edn = mtl.Pipeline.initOptional(device, lib, "tf_hy4_bf16_nax_experts_down", false) catch return null;
            return .{ .gemm = gemm, .gemm_sn = gemm_sn, .experts_up = eup, .experts_down = edn };
        }

        fn deinit(self: Nax) void {
            self.gemm.deinit();
            self.gemm_sn.deinit();
            self.experts_up.deinit();
            self.experts_down.deinit();
        }
    };

    pub fn load(device: mtl.Device) !Kernels {
        return loadWithOptions(device, .{});
    }

    pub fn loadWithOptions(device: mtl.Device, opts: Options) !Kernels {
        const outputs = try mv.readCount();
        const lib = try mtl.Library.fromSource(device, sources.hy4_flash_bf16, mtl.CompileOptions.mlx());
        defer lib.deinit();
        const disp = try mtl.Library.fromSource(device, sources.hy4_flash_tensor_dispatch, mtl.CompileOptions.mlx());
        defer disp.deinit();

        const mv1_names = [4][]const u8{
            "tf_hy4_bf16_matvec_1",
            "tf_hy4_bf16_matvec_1_o2",
            "tf_hy4_bf16_matvec_1_o4",
            "tf_hy4_bf16_matvec_1_o8",
        };
        var mv1: [4]mtl.Pipeline = undefined;
        var n1: usize = 0;
        errdefer for (mv1[0..n1]) |p| p.deinit();
        for (&mv1, mv1_names) |*dst, name| {
            dst.* = try mtl.Pipeline.init(device, lib, name, false);
            n1 += 1;
        }

        const mvr_names = [5][]const u8{
            "tf_hy4_bf16_matvec_2",
            "tf_hy4_bf16_matvec_4",
            "tf_hy4_bf16_matvec_8",
            "tf_hy4_bf16_matvec_16",
            "tf_hy4_bf16_matvec_32",
        };
        var mvr: [5]mtl.Pipeline = undefined;
        var nr: usize = 0;
        errdefer for (mvr[0..nr]) |p| p.deinit();
        for (&mvr, mvr_names) |*dst, name| {
            dst.* = try mtl.Pipeline.init(device, lib, name, false);
            nr += 1;
        }

        var embed_pipe = try mtl.Pipeline.init(device, lib, "tf_hy4_bf16_embed", false);
        errdefer embed_pipe.deinit();
        var engram_gather_pipe = try mtl.Pipeline.init(device, lib, "tf_hy4_bf16_engram_gather", false);
        errdefer engram_gather_pipe.deinit();
        var experts_up = try mtl.Pipeline.init(device, lib, "tf_hy4_bf16_experts_up", false);
        errdefer experts_up.deinit();
        var experts_down = try mtl.Pipeline.init(device, lib, "tf_hy4_bf16_experts_down", false);
        errdefer experts_down.deinit();
        var compact = try mtl.Pipeline.init(device, disp, "tf_hy4_active_experts", false);
        errdefer compact.deinit();
        var grouping = try mtl.Pipeline.init(device, disp, "tf_hy4_group_pairs", false);
        errdefer grouping.deinit();

        return .{
            .matvec_1 = mv1,
            .matvec_rows = mvr,
            .outputs = outputs,
            .embed_pipe = embed_pipe,
            .engram_gather_pipe = engram_gather_pipe,
            .experts_up = experts_up,
            .experts_down = experts_down,
            .compact = compact,
            .grouping = grouping,
            .nax = if (opts.use_nax) Nax.load(device, lib) else null,
        };
    }

    pub fn deinit(self: *Kernels) void {
        if (self.nax) |n| n.deinit();
        self.grouping.deinit();
        self.compact.deinit();
        self.experts_down.deinit();
        self.experts_up.deinit();
        self.engram_gather_pipe.deinit();
        self.embed_pipe.deinit();
        for (self.matvec_rows) |p| p.deinit();
        for (self.matvec_1) |p| p.deinit();
        self.* = undefined;
    }

    pub fn embed(self: *const Kernels, e: mtl.ComputeEncoder, w: EmbedTable, ids: Ref, out: Ref, rows: u32) !void {
        try checkEmbed(w, ids, out, rows);
        e.setPipeline(self.embed_pipe);
        e.setBuffer(ids.buffer, ids.offset, 0);
        e.setBuffer(w.w, 0, 1);
        e.setBuffer(out.buffer, out.offset, 2);
        e.setValue(EmbedArgs{ .rows = rows, .hidden = w.hidden, .vocab = w.vocab }, 3);
        e.dispatchThreads(mtl.Size.of(w.hidden, rows, 1), mtl.Size.of(128, 1, 1));
    }

    pub fn engramGather(self: *const Kernels, e: mtl.ComputeEncoder, table: mtl.Buffer, table_rows: u32, rows_buf: mtl.Buffer, out: mtl.Buffer, cells: u32) !void {
        if (table_rows == 0 or cells == 0 or cells % 96 != 0) return error.BadHy4Bf16Shape;
        const need_table = try std.math.mul(usize, table_rows, 96 * 2);
        const need_out = try std.math.mul(usize, cells, 2);
        const need_rows = try std.math.mul(usize, cells / 96, 4);
        if (table.length() < need_table or out.length() < need_out or rows_buf.length() < need_rows)
            return error.BadHy4Bf16Buffer;
        e.setPipeline(self.engram_gather_pipe);
        e.setBuffer(table, 0, 0);
        e.setBuffer(rows_buf, 0, 1);
        e.setBuffer(out, 0, 2);
        e.setValue([2]u32{ table_rows, cells }, 3);
        e.dispatchThreads(mtl.Size.of(cells, 1, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn linear(self: *const Kernels, e: mtl.ComputeEncoder, w: Matrix, x: Ref, y: Ref, rows: u32) !void {
        try checkLinear(w, x, y, rows);
        if (w.k % 64 == 0) if (self.nax) |nax| {
            const wide = w.n >= 512;
            const bn: u32 = if (wide) 128 else 64;
            e.setPipeline(if (wide) nax.gemm else nax.gemm_sn);
            e.setBuffer(x.buffer, x.offset, 0);
            e.setBuffer(w.w, 0, 1);
            e.setBuffer(y.buffer, y.offset, 2);
            e.setValue(MvArgs{ .rows = rows, .n = w.n, .k = w.k, .ldy = w.n }, 3);
            e.dispatchGroups(mtl.Size.of((w.n + bn - 1) / bn, (rows + 63) / 64, 1), mtl.Size.of(128, 1, 1));
            return;
        };
        if (rows == 1) {
            const idx: usize = switch (self.outputs) {
                .one => 0,
                .two => 1,
                .four => 2,
                .eight => 3,
            };
            e.setPipeline(self.matvec_1[idx]);
            e.setBuffer(x.buffer, x.offset, 0);
            e.setBuffer(w.w, 0, 1);
            e.setValue(MvArgs{ .rows = 1, .n = w.n, .k = w.k, .ldy = w.n }, 2);
            e.setBuffer(y.buffer, y.offset, 3);
            e.dispatchGroups(mtl.Size.of(mv.groups(w.n, self.outputs), 1, 1), mtl.Size.of(256, 1, 1));
            return;
        }
        var base: u32 = 0;
        while (base < rows) {
            const chunk = @min(@as(u32, 32), rows - base);
            const pipe = if (chunk <= 2) self.matvec_rows[0] else if (chunk <= 4) self.matvec_rows[1] else if (chunk <= 8) self.matvec_rows[2] else if (chunk <= 16) self.matvec_rows[3] else self.matvec_rows[4];
            const x_off = x.offset + @as(usize, base) * w.k * 2;
            const y_off = y.offset + @as(usize, base) * w.n * 2;
            e.setPipeline(pipe);
            e.setBuffer(x.buffer, x_off, 0);
            e.setBuffer(w.w, 0, 1);
            e.setValue(MvArgs{ .rows = chunk, .n = w.n, .k = w.k, .ldy = w.n }, 2);
            e.setBuffer(y.buffer, y_off, 3);
            e.dispatchGroups(mtl.Size.of((w.n + 7) / 8, 1, 1), mtl.Size.of(256, 1, 1));
            base += chunk;
        }
    }

    pub fn prepare(self: *const Kernels, e: mtl.ComputeEncoder, s: *const ExpertScratch, route: Route, rows: u32, pairs: u32, max_rows: u32) !Jobs {
        if (rows == 0 or max_rows == 0 or rows > max_rows or pairs == 0 or pairs > 256) return error.BadHy4Bf16Shape;
        if (rows > 1) {
            try checkRange(route.count, @sizeOf(i32), 4);
            try checkRange(route.members, try std.math.mul(usize, max_rows, 4), 4);
            try checkRange(.{ .buffer = s.offsets }, try std.math.mul(usize, pairs, 4), 4);
            try checkRange(.{ .buffer = s.order }, try std.math.mul(usize, pairs, 4), 4);
            e.setPipeline(self.compact);
            e.setBuffer(route.members.buffer, route.members.offset, 0);
            e.setBuffer(route.count.buffer, route.count.offset, 1);
            e.setBuffer(s.offsets, 0, 2);
            e.setBuffer(s.order, 0, 3);
            e.setValue([2]u32{ pairs, max_rows }, 4);
            e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(256, 1, 1));
        }
        return if (rows == 1)
            .{ .offsets = .{ .buffer = s.identity }, .order = .{ .buffer = s.identity }, .ids = route.pick }
        else
            .{ .offsets = .{ .buffer = s.offsets }, .order = .{ .buffer = s.order }, .ids = route.ids };
    }

    pub fn group(self: *const Kernels, e: mtl.ComputeEncoder, s: *const ExpertScratch, pick: Ref, ids: Ref, rows: u32, pairs: u32, experts: u32) !Jobs {
        if (rows == 0 or rows > 512 or experts == 0 or experts > 512 or pairs == 0 or pairs > 8192 or pairs % rows != 0)
            return error.BadHy4Bf16Shape;
        try checkRange(pick, try std.math.mul(usize, pairs, 4), 4);
        try checkRange(ids, try std.math.mul(usize, experts, 4), 4);
        try checkRange(.{ .buffer = s.offsets }, try std.math.mul(usize, experts, 4), 4);
        try checkRange(.{ .buffer = s.order }, try std.math.mul(usize, pairs, 4), 4);
        e.setPipeline(self.grouping);
        e.setBuffer(pick.buffer, pick.offset, 0);
        e.setBuffer(s.offsets, 0, 1);
        e.setBuffer(s.order, 0, 2);
        e.setBuffer(ids.buffer, ids.offset, 3);
        e.setValue([4]u32{ pairs, experts, pairs / rows, 0 }, 4);
        e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(1024, 1, 1));
        return .{ .offsets = .{ .buffer = s.offsets }, .order = .{ .buffer = s.order }, .ids = ids };
    }

    pub fn expertsForward(
        self: *const Kernels,
        e: mtl.ComputeEncoder,
        w: ExpertWeights,
        jobs: Jobs,
        x: Ref,
        act: Ref,
        out: Ref,
        rows: u32,
        pairs: u32,
        count: u32,
        picks: u32,
        limit: f32,
        prompt: bool,
    ) !void {
        try checkExperts(w, jobs, x, act, out, rows, pairs, count, picks, limit);
        const args: ExpertArgs = .{
            .width = w.width,
            .inner = w.inner,
            .experts = w.experts,
            .pairs = pairs,
            .count = count,
            .picks = picks,
            .swiglu_limit = limit,
        };
        const use_nax = prompt and self.nax != null and w.width % 64 == 0 and w.inner % 64 == 0;
        if (use_nax) {
            const nax = self.nax.?;
            e.setPipeline(nax.experts_up);
            e.setBuffer(x.buffer, x.offset, 0);
            e.setBuffer(w.gate_up, 0, 1);
            e.setBuffer(jobs.offsets.buffer, jobs.offsets.offset, 2);
            e.setBuffer(jobs.order.buffer, jobs.order.offset, 3);
            e.setBuffer(jobs.ids.buffer, jobs.ids.offset, 4);
            e.setBuffer(act.buffer, act.offset, 5);
            e.setValue(args, 6);
            e.dispatchGroups(mtl.Size.of((w.inner + 63) / 64, count, 1), mtl.Size.of(128, 1, 1));
            e.barrier();
            e.setPipeline(nax.experts_down);
            e.setBuffer(act.buffer, act.offset, 0);
            e.setBuffer(w.down, 0, 1);
            e.setBuffer(jobs.offsets.buffer, jobs.offsets.offset, 2);
            e.setBuffer(jobs.order.buffer, jobs.order.offset, 3);
            e.setBuffer(jobs.ids.buffer, jobs.ids.offset, 4);
            e.setBuffer(out.buffer, out.offset, 5);
            e.setValue(args, 6);
            e.dispatchGroups(mtl.Size.of((w.width + 63) / 64, count, 1), mtl.Size.of(128, 1, 1));
            return;
        }
        e.setPipeline(self.experts_up);
        e.setBuffer(x.buffer, x.offset, 0);
        e.setBuffer(w.gate_up, 0, 1);
        e.setBuffer(jobs.offsets.buffer, jobs.offsets.offset, 2);
        e.setBuffer(jobs.order.buffer, jobs.order.offset, 3);
        e.setBuffer(jobs.ids.buffer, jobs.ids.offset, 4);
        e.setBuffer(act.buffer, act.offset, 5);
        e.setValue(args, 6);
        e.dispatchGroups(mtl.Size.of((w.inner + 3) / 4, count, 1), mtl.Size.of(128, 1, 1));
        e.barrier();
        e.setPipeline(self.experts_down);
        e.setBuffer(act.buffer, act.offset, 0);
        e.setBuffer(w.down, 0, 1);
        e.setBuffer(jobs.offsets.buffer, jobs.offsets.offset, 2);
        e.setBuffer(jobs.order.buffer, jobs.order.offset, 3);
        e.setBuffer(jobs.ids.buffer, jobs.ids.offset, 4);
        e.setBuffer(out.buffer, out.offset, 5);
        e.setValue(args, 6);
        e.dispatchGroups(mtl.Size.of((w.width + 3) / 4, count, 1), mtl.Size.of(128, 1, 1));
    }
};

fn checkRange(r: Ref, bytes: usize, align_bytes: usize) !void {
    if (r.offset % align_bytes != 0 or r.offset > r.buffer.length() or bytes > r.buffer.length() - r.offset)
        return error.BadHy4Bf16Buffer;
}

pub fn checkEmbed(w: EmbedTable, ids: Ref, out: Ref, rows: u32) !void {
    if (rows == 0 or w.vocab == 0 or w.hidden == 0) return error.BadHy4Bf16Shape;
    const wb = try std.math.mul(usize, try std.math.mul(usize, w.vocab, w.hidden), 2);
    const ib = try std.math.mul(usize, rows, 4);
    const ob = try std.math.mul(usize, try std.math.mul(usize, rows, w.hidden), 2);
    if (w.w.length() < wb) return error.BadHy4Bf16Buffer;
    try checkRange(ids, ib, 4);
    try checkRange(out, ob, 2);
}

pub fn checkLinear(w: Matrix, x: Ref, y: Ref, rows: u32) !void {
    if (rows == 0 or w.n == 0 or w.k == 0 or w.k % 8 != 0) return error.BadHy4Bf16Shape;
    const wb = try std.math.mul(usize, try std.math.mul(usize, w.n, w.k), 2);
    const xb = try std.math.mul(usize, try std.math.mul(usize, rows, w.k), 2);
    const yb = try std.math.mul(usize, try std.math.mul(usize, rows, w.n), 2);
    if (w.w.length() < wb) return error.BadHy4Bf16Buffer;
    try checkRange(x, xb, 2);
    try checkRange(y, yb, 2);
}

pub fn checkExperts(
    w: ExpertWeights,
    jobs: Jobs,
    x: Ref,
    act: Ref,
    out: Ref,
    rows: u32,
    pairs: u32,
    count: u32,
    picks: u32,
    limit: f32,
) !void {
    if (rows == 0 or picks == 0 or count == 0 or w.experts == 0 or
        w.width == 0 or w.width % 8 != 0 or w.inner == 0 or w.inner % 8 != 0 or
        !std.math.isFinite(limit) or limit < 0 or
        try std.math.mul(u32, rows, picks) != pairs)
        return error.BadHy4Bf16Shape;
    const gu_elem = try std.math.mul(usize, try std.math.mul(usize, w.experts, try std.math.mul(usize, 2, w.inner)), w.width);
    const dn_elem = try std.math.mul(usize, try std.math.mul(usize, w.experts, w.width), w.inner);
    if (w.gate_up.length() < try std.math.mul(usize, gu_elem, 2) or w.down.length() < try std.math.mul(usize, dn_elem, 2))
        return error.BadHy4Bf16Buffer;
    try checkRange(jobs.offsets, try std.math.mul(usize, count, 4), 4);
    try checkRange(jobs.order, try std.math.mul(usize, pairs, 4), 4);
    try checkRange(jobs.ids, try std.math.mul(usize, count, 4), 4);
    try checkRange(x, try std.math.mul(usize, try std.math.mul(usize, rows, w.width), 2), 2);
    try checkRange(act, try std.math.mul(usize, try std.math.mul(usize, pairs, w.inner), 2), 2);
    try checkRange(out, try std.math.mul(usize, try std.math.mul(usize, pairs, w.width), 4), 4);
}
