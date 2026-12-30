//! Device contract for Muse Glimmer attention witnesses (0x3c71@k32, 0x3afd@k256) and cross-path exactness.
const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const rig_ = @import("contract_rig.zig");
const ref = @import("contract_mg_attn_ref.zig");

const c = core.contract.spec;
const g = core.contract.gates;
const mg = hip.mg_attention;

// Exact BF16 operands whose FP32 dot product is exactly -7.80078125: (-7.8125)*1 + (0.01171875)*1.
const bf16_one: u16 = 0x3f80;
const bf16_k0_low: u16 = 0xc0fa; // -7.8125
const bf16_k1_low: u16 = 0x3c40; // +0.01171875

pub const witness_shapes = [_]c.Shape{
    .{ .rows = 1, .n = 32, .k = 32 }, // exact key-32 witness -> 0x3c71 across prefill, decode, verify
    .{ .rows = 1, .n = 32, .k = 256 }, // exact key-256 witness -> 0x3afd across prefill, decode, verify
    .{ .rows = 16, .n = 32, .k = 600 }, // multi-chunk full attention (3 chunks)
    .{ .rows = 16, .n = 32, .k = 2300 }, // multi-chunk sliding-window-2048 attention (9 chunks)
};

fn zeroDepth(_: c.Shape) usize {
    return 0;
}

/// Runs prefill, decode+merge, decode+merge128, and verify+merge128 on shared BF16 pools for bit-exact parity.
pub const AttnWitness = struct {
    rig: rig_.Rig,
    l: *const hip.Launcher,
    arena: std.heap.ArenaAllocator,
    shape: c.Shape = undefined,
    pool: mg.Pool = undefined,
    chunk: mg.Chunk = undefined,
    rows: mg.Rows = undefined,
    to: mg.Merge = undefined,
    groups: u64 = 0,
    group_count: u32 = 0,
    supers: u32 = 0,
    max_group: u32 = mg.group_rows,
    out_bytes: usize = 0,
    out_dec: u64 = 0,
    out_dec128: u64 = 0,
    out_ver128: u64 = 0,
    expected_h0d0: ?u16 = null,

    pub fn init(a: std.mem.Allocator, rt: *const hip.Runtime, s: hip.Stream, l: *const hip.Launcher) AttnWitness {
        return .{ .rig = .{ .a = a, .r = rt, .s = s }, .l = l, .arena = .init(a) };
    }

    pub fn deinit(self: *AttnWitness) void {
        self.arena.deinit();
        self.rig.deinit();
    }

    pub fn kernel(self: *AttnWitness) g.Kernel {
        const s: c.Spec = .{
            .name = "hip mg_attn boundary witnesses (0x3c71@k32, 0x3afd@k256) and cross-path exactness",
            .accum = .none,
            .depth = zeroDepth,
            .out = .raw,
            .nan = .{ .stated = "prefill, decode+merge, decode+merge128 and verify+merge128 match bit-for-bit" },
            .served = &witness_shapes,
        };
        return .{ .spec = s, .ctx = self, .vt = &vt };
    }

    const vt = g.hooks(AttnWitness);

    fn input(self: *AttnWitness, data: anytype) !u64 {
        return self.rig.input(std.mem.sliceAsBytes(data));
    }

    pub fn prepare(self: *AttnWitness, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.rows > mg.group_rows or shape.n != mg.heads) return false;
        self.rig.reset();
        _ = self.arena.reset(.retain_capacity);
        const a = self.arena.allocator();
        self.shape = shape;
        const is_k32 = shape.rows == 1 and shape.k == 32;
        const is_k256 = shape.rows == 1 and shape.k == 256;
        const window: u32 = if (shape.k >= 2048) 2048 else 0;
        const meta = try ref.prefillRows(a, shape.rows, shape.k);
        var f = try ref.build(a, meta, window, true, if (is_k32 or is_k256) .random else fill, seed);
        self.expected_h0d0 = null;
        if (is_k32 or is_k256) {
            @memset(f.q, 0);
            @memset(f.gate, 0);
            @memset(f.kpool, 0);
            @memset(f.vpool, 0);
            f.q[0] = bf16_one;
            f.q[1] = bf16_one;
            const total_keys: usize = shape.k + 1;
            for (0..total_keys) |p| {
                const pg = f.pageOf(0, p);
                const base = pg * mg.page_elems;
                const low = (is_k32 and p < 32) or (is_k256 and p > 0);
                if (low) {
                    f.kpool[base + mg.kAt(p % mg.page, 0)] = bf16_k0_low;
                    f.kpool[base + mg.kAt(p % mg.page, 1)] = bf16_k1_low;
                }
                if ((is_k32 and p == 0) or (is_k256 and p == 256)) {
                    f.vpool[base + mg.vAt(p % mg.page, 0)] = bf16_one;
                }
            }
            self.expected_h0d0 = if (is_k32) 0x3c71 else 0x3afd;
        }
        self.pool = .{ .k = try self.input(f.kpool), .v = try self.input(f.vpool), .count = f.count, .wrap = f.wrap };
        const q = try self.input(f.q);
        const gate = try self.input(f.gate);
        const tables = try self.input(f.tables);
        self.out_bytes = meta.len * mg.q_width * 2;
        const out_pre = try self.rig.output(self.out_bytes);
        self.out_dec = try self.rig.scratch(self.out_bytes);
        self.out_dec128 = try self.rig.scratch(self.out_bytes);
        self.out_ver128 = try self.rig.scratch(self.out_bytes);
        self.to = .{ .gate = gate, .out = out_pre };
        self.chunk = .{ .q = q, .gate = gate, .out = out_pre, .table = tables, .rows = @intCast(meta.len), .p0 = @intCast(shape.k), .window = window };
        const chunks = mg.maxChunks(meta, window);
        self.rows = .{
            .q = q,
            .meta = try self.input(meta),
            .tables = tables,
            .table_ld = f.table_ld,
            .rows = @intCast(meta.len),
            .window = window,
            .max_chunks = chunks,
            .part_o = try self.rig.scratch(mg.partOBytes(meta.len, chunks)),
            .part_ml = try self.rig.scratch(mg.partMlBytes(meta.len, chunks)),
        };
        const groups = try a.alloc(mg.Group, meta.len);
        self.group_count = @intCast(try mg.buildGroups(meta, groups));
        self.groups = try self.input(groups[0..self.group_count]);
        self.supers = mg.verifySupersForGroups(meta, groups[0..self.group_count], window);
        self.max_group = mg.maxGroupRows(groups[0..self.group_count]);
        return true;
    }

    pub fn run(self: *AttnWitness) !void {
        const k = self.l.mg_attention;
        const st = self.rig.s.handle;
        // 1. Prefill into primary output buffer.
        try mg.prefillWith(self.l, k.prefill, self.pool, self.chunk, ref.scale, st);
        // 2. Decode + merge and decode + merge128.
        try mg.decodeWith(self.l, k.decode, self.pool, self.rows, ref.scale, st);
        var to_dec = self.to;
        to_dec.out = self.out_dec;
        try mg.mergeWith(self.l, k.merge, self.rows, to_dec, st);
        var to_dec128 = self.to;
        to_dec128.out = self.out_dec128;
        try mg.mergeFast(self.l, self.rows, to_dec128, st);
        // 3. Verify + merge128.
        try mg.verifyFor(self.l, self.pool, self.rows, self.groups, self.group_count, self.supers, self.max_group, ref.scale, st);
        var to_ver128 = self.to;
        to_ver128.out = self.out_ver128;
        try mg.mergeFast(self.l, self.rows, to_ver128, st);
        try self.rig.s.synchronize();
    }

    pub fn count(self: *AttnWitness) usize {
        return self.out_bytes;
    }

    pub fn reference(_: *AttnWitness, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }

    pub fn check(self: *AttnWitness, _: g.Gate) !?[]const u8 {
        const pre = try self.rig.outputBytes();
        const dec = try self.rig.bytes(self.out_dec, self.out_bytes);
        if (!std.mem.eql(u8, pre, dec)) return "decode+merge BF16 output differs from prefill";
        const dec128 = try self.rig.bytes(self.out_dec128, self.out_bytes);
        if (!std.mem.eql(u8, pre, dec128)) return "decode+merge128 BF16 output differs from prefill";
        const ver128 = try self.rig.bytes(self.out_ver128, self.out_bytes);
        if (!std.mem.eql(u8, pre, ver128)) return "verify+merge128 BF16 output differs from prefill";
        if (self.expected_h0d0) |want_bits| {
            const got_bits = std.mem.readInt(u16, pre[0..2], .little);
            if (got_bits != want_bits) return "boundary witness BF16 bits differ from CUDA 32-key reference";
        }
        return null;
    }
};
