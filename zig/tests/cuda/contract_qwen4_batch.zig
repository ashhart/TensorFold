//! Compare production CUDA lane dispatches to their per-segment callers, including every prefix frame and KV byte.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const q = @import("qwen4").family;
const check_ = @import("check.zig");
const Rig = @import("contract_rig.zig").Rig;
const c = core.contract.spec;
const gates = core.contract.gates;
const G = q.cuda_gpu.Gpu(cuda);
const B = G.Storage;
const M = q.model.Model(B);
const Scratch = q.arena.Arena(B);
const Tensor = Scratch.Tensor;
const State = q.state.State(B);
const Buffer = cuda.DeviceBuffer;
const Segment = struct { state: *State, tokens: []const u32 };
const Op = enum { gdn, qsa, ple };
const modes = [_]usize{ 1, 3 };
const widths = [_]usize{ 8, 2, 4, 16, 32, 64 };
const served = blk: {
    var shapes: [widths.len * modes.len]c.Shape = undefined;
    for (widths, 0..) |b, i| {
        for (modes, 0..) |m, j| shapes[i * modes.len + j] = .{ .rows = b, .n = m, .k = 1 };
    }
    break :blk shapes;
};

fn depth(_: c.Shape) usize {
    return 0;
}

pub const Suite = struct {
    backend: B,
    config: q.Config,
    gpu: G,
    states: [64]State = undefined,
    cases: [6]Case = undefined,

    pub fn create(a: std.mem.Allocator, gpu: check_.Gpu, stream: cuda.Stream, out: *std.ArrayList(gates.Kernel)) !*Suite {
        const self = try a.create(Suite);
        errdefer a.destroy(self);
        self.backend = .{ .driver = gpu.d, .stream = stream, .context = gpu.ctx };
        const cfg = &self.config;
        cfg.* = undefined;
        cfg.layers = 1;
        cfg.context = 544;
        cfg.hidden = 2048;
        cfg.streams = 4;
        cfg.eps = 1e-6;
        cfg.gate = .silu;
        cfg.key_dim = 128;
        cfg.value_dim = 128;
        cfg.key_heads = 16;
        cfg.value_heads = 32;
        cfg.conv = 4;
        cfg.ple_conv = 4;
        cfg.ngram = 3;
        cfg.heads = 16;
        cfg.kv_heads = 2;
        cfg.head_dim = 256;
        cfg.index_heads = 4;
        cfg.index_dim = 128;
        cfg.index_ratio = 4;
        cfg.index_budget = 512;
        cfg.rotary = 64;
        const dev = &self.gpu;
        dev.* = .{ .backend = &self.backend, .c = cfg, .rounding = .hf };
        errdefer dev.close() catch {};
        dev.gdn = try q.cuda_gdn.Kernels(cuda).load(gpu.d, cuda.kernels.qwen4_gdn);
        dev.lexical = try q.cuda_ple.Kernels(cuda).load(gpu.d, cuda.kernels.qwen4_ple, cfg);
        dev.attention = try q.cuda_attention.Kernels(cuda).load(gpu.d, cuda.kernels.flashnext_attn, cuda.kernels.flashnext_batch);
        dev.pointwise = try core.hc_pointwise_cuda_adapter(core.hc_pointwise, cuda).Kernels.load(gpu.d, cuda.kernels.qwen4_hc, false);
        dev.gdn_save = try dev.pointwise.?.module.function("tf_qwen4_gdn_save_conv");
        const inv: [32]f32 = @splat(0.125);
        dev.rope = try self.backend.upload(std.mem.sliceAsBytes(&inv));
        try dev.batch.load(dev);
        try out.ensureUnusedCapacity(a, self.cases.len);
        for (&self.cases, 0..) |*x, i| {
            x.* = .{ .rig = .{ .gpu = gpu, .s = stream }, .owner = self, .op = std.enums.values(Op)[i / 2], .fault = i % 2 != 0 };
            out.appendAssumeCapacity(x.kernel());
        }
        return self;
    }

    pub fn destroy(self: *Suite, a: std.mem.Allocator) void {
        for (&self.cases) |*x| x.rig.deinit();
        self.gpu.close() catch return;
        a.destroy(self);
    }
};

const Case = struct {
    owner: *Suite,
    op: Op,
    fault: bool,
    rig: Rig,
    label: [128]u8 = undefined,
    segments: [64]Segment = undefined,
    n: usize = undefined,
    scratch: Scratch = undefined,
    initial: Buffer = undefined,
    result: Buffer = undefined,
    x: Tensor = undefined,
    y: Tensor = undefined,
    gated: Tensor = undefined,
    normed: Tensor = undefined,
    linear: M.Linear = undefined,
    indexed: M.Indexed = undefined,
    lexical: M.Ple = undefined,

    fn kernel(self: *Case) gates.Kernel {
        const name = std.fmt.bufPrint(&self.label, "{s}qwen4_batch {t} {s}", .{
            if (self.fault) "control: " else "", self.op, if (self.fault) "swapped state pointers" else "decode and mixed prefixes",
        }) catch unreachable;
        return .{ .ctx = self, .vt = &vt, .control = if (self.fault) .shapes else null, .spec = .{
            .name = name,
            .accum = .none,
            .depth = depth,
            .out = .raw,
            .nan = .{ .stated = "all output and state bits equal serial CUDA, including non-finite inputs" },
            .replaces = "Qwen4 serial CUDA segments",
            .served = &served,
        } };
    }

    const vt = gates.hooks(Case);

    fn buffer(self: *Case, addr: u64, len: usize) Buffer {
        return .{ .d = self.rig.gpu.d, .ptr = addr, .len = len };
    }

    fn input(self: *Case, r: std.Random, comptime T: type, n: usize, odd: bool) !Buffer {
        const a = self.rig.gpu.gpa;
        const v = try a.alloc(T, n);
        defer a.free(v);
        for (v) |*x| {
            const y = r.float(f32) - 0.5;
            x.* = if (T == f32) y else @truncate(@as(u32, @bitCast(y)) >> 16);
        }
        if (odd) {
            v[3] = 0x7fc0;
            v[n / 2] = 0x7f80;
            v[n - 1] = 0xff80;
        }
        return self.buffer(try self.rig.input(std.mem.sliceAsBytes(v)), n * @sizeOf(T));
    }

    fn norm(self: *Case, r: std.Random, n: usize) !M.Norm {
        return .{ .buffer = try self.input(r, f32, n, false), .centered = true };
    }

    pub fn prepare(self: *Case, shape: c.Shape, fill: gates.Fill, seed: u64) !bool {
        self.rig.reset();
        var rng = std.Random.DefaultPrng.init(seed);
        const r = rng.random();
        const cfg = &self.owner.config;
        self.n = shape.rows;
        const mixed = shape.n > 1;
        cfg.kinds[0] = if (self.op == .qsa) .indexed_attention else .linear_attention;
        cfg.ple[0] = self.op == .ple;
        cfg.gate = if (mixed) .sigmoid else .silu;
        const cap: usize = if (self.op == .qsa and mixed) 544 else 32;
        var layout = try q.state_layout.Layout.of(cfg, cap);
        if (self.op == .ple) {
            // Retain a nonzero offset and padding while omitting the unrelated GDN matrices.
            layout.layers[0].ple.offset = 16;
            layout.state_bytes = layout.layers[0].ple.bytes + 32;
        }
        const bytes = try layout.deviceBytes(shape.n);
        var rows: usize = 0;
        for (0..self.n) |i| rows += if (i % 2 == 0) shape.n else 1;
        const wide = cfg.wide();
        const width = if (self.op == .ple) wide else 4096;
        const pitch = switch (self.op) {
            .gdn => cfg.convWidth() + cfg.valueWidth() + 2 * cfg.value_heads,
            .ple => wide + cfg.hidden,
            .qsa => 2 * (cfg.heads + cfg.kv_heads) * 256 + (cfg.index_heads + 1) * 128,
        };
        const output_bytes = rows * width * 2;
        const len = bytes * self.n + output_bytes * @as(usize, if (self.op == .ple) 3 else 1);
        self.result = self.buffer(try self.rig.output(len), len);
        self.initial = try self.input(r, u16, len / 2, false);
        self.x = .{ .buffer = try self.input(r, u16, rows * pitch, fill == .nonfinite), .offset = 0, .rows = rows, .width = pitch, .kind = .bf16 };
        self.y = .{ .buffer = self.result, .offset = self.n * bytes, .rows = rows, .width = width, .kind = .bf16 };
        const b = &self.owner.backend;
        for (self.segments[0..self.n], 0..) |*seg, i| {
            const s = &self.owner.states[i];
            const n: usize = if (i % 2 == 0) shape.n else 1;
            const pos = if (mixed and self.op == .qsa and i % 2 == 0) 519 + i % 5 else i % 9;
            s.* = .{ .a = self.rig.gpu.gpa, .backend = b, .c = cfg, .layout = layout, .buffer = self.buffer(self.result.ptr + i * bytes, bytes), .tokens = &.{}, .window = shape.n, .bytes = bytes, .pos = pos, .phase = .ready };
            try s.beginVerify(n);
            seg.* = .{ .state = s, .tokens = (&[_]u32{ 1, 2, 3 })[0..n] };
        }
        const space = 16 * 1024 * 1024;
        self.scratch = .{ .backend = b, .buffer = self.buffer(try self.rig.scratch(space), space), .capacity = space };
        switch (self.op) {
            .gdn => {
                self.linear.conv = try self.input(r, f32, cfg.convWidth() * 4, false);
                self.linear.conv_bf16 = self.n % 3 == 2;
                self.linear.alog = try self.input(r, f32, cfg.value_heads, false);
                self.linear.dt = try self.input(r, f32, cfg.value_heads, false);
                self.linear.norm = try self.norm(r, 128);
                self.linear.norm.mid_bf16 = mixed;
            },
            .qsa => {
                self.indexed.qn = try self.norm(r, 256);
                self.indexed.kn = try self.norm(r, 256);
                self.indexed.iqn = try self.norm(r, 128);
                self.indexed.ikn = try self.norm(r, 128);
            },
            .ple => {
                self.gated = self.y;
                self.gated.offset += output_bytes;
                self.normed = self.gated;
                self.normed.offset += output_bytes;
                self.lexical.key_norm = try self.norm(r, wide);
                self.lexical.query_norm = try self.norm(r, wide);
                self.lexical.conv_norm = try self.norm(r, wide);
                self.lexical.conv = try self.input(r, f32, wide * cfg.ple_conv, false);
            },
        }
        return true;
    }

    fn restore(self: *Case) !void {
        try self.owner.backend.copy(self.result, 0, self.initial, 0, self.result.len);
        self.scratch.used = 0;
    }

    pub fn run(self: *Case) !void {
        try self.restore();
        const gpu = &self.owner.gpu;
        const segs = self.segments[0..self.n];
        if (self.fault) std.mem.swap(Buffer, &segs[0].state.buffer, &segs[1].state.buffer);
        defer if (self.fault) {
            std.mem.swap(Buffer, &segs[0].state.buffer, &segs[1].state.buffer);
        };
        const ran = switch (self.op) {
            .gdn => try G.batch_ops.deltaBatch(gpu, self.linear, segs, 0, self.x, self.y),
            .qsa => try G.batch_ops.indexedBatch(gpu, &self.scratch, self.indexed, segs, 0, self.x, self.y),
            .ple => try G.batch_ops.pleBatch(gpu, self.lexical, segs, 0, self.x, self.y, self.gated, self.normed),
        };
        if (!ran) return error.BatchRefused;
        try self.rig.s.synchronize();
    }

    pub fn replaced(self: *Case) ![]const u8 {
        try self.restore();
        const gpu = &self.owner.gpu;
        const tmp = &self.scratch;
        var off: usize = 0;
        for (self.segments[0..self.n]) |seg| {
            const n = seg.tokens.len;
            const x = try self.x.subRows(off, n);
            const y = try self.y.subRows(off, n);
            tmp.used = 0;
            switch (self.op) {
                .gdn => try gpu.delta(self.linear, seg.state, 0, x, y, try tmp.take(n, y.width / 32, .f32)),
                .qsa => try gpu.indexed(tmp, self.indexed, seg.state, 0, x, y),
                .ple => try gpu.ple(tmp, self.lexical, seg.state, 0, x, y, try self.gated.subRows(off, n), try self.normed.subRows(off, n), try tmp.take(9 + n, y.width, .bf16)),
            }
            off += n;
        }
        return self.rig.bytes(self.result.ptr, self.result.len);
    }

    pub fn check(self: *Case, _: gates.Gate) !?[]const u8 {
        const got = try self.rig.outputBytes();
        if (!std.mem.eql(u8, got, try self.replaced())) return "nonfinite state or output differs from serial";
        return null;
    }

    pub fn count(self: *Case) usize {
        return self.result.len;
    }

    pub fn reference(_: *Case, _: []f64, _: []f64) !void {
        return error.NoFloat64Reference;
    }
};
