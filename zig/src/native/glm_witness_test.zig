//! GLM-5.3-Flash Metal execution witness tests: geometry, no-MTP/DFlash post-load binding, build watch, tampering.
const std = @import("std");
const mtl = @import("metal");
const api = @import("engine_api");
const glm = @import("tensorfold").glm;
const witness = @import("glm_witness.zig");
const t = std.testing;

const Checkpoint = struct {
    tmp: t.TmpDir,
    dir: []const u8,

    fn init(a: std.mem.Allocator, size: usize) !Checkpoint {
        var tmp = t.tmpDir(.{});
        errdefer tmp.cleanup();
        try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"glm5_next\"}" });
        var c: Checkpoint = .{ .tmp = tmp, .dir = try tmp.dir.realPathFileAlloc(t.io, ".", a) };
        try c.shard(a, "model.safetensors", size, 0, null);
        return c;
    }

    fn shard(c: *Checkpoint, a: std.mem.Allocator, name: []const u8, size: usize, at: usize, byte: ?u8) !void {
        const header = try std.fmt.allocPrint(a, "{{\"w\":{{\"dtype\":\"U8\",\"shape\":[{d}],\"data_offsets\":[0,{d}]}}}}", .{ size, size });
        const bytes = try a.alloc(u8, 8 + header.len + size);
        std.mem.writeInt(u64, bytes[0..8], header.len, .little);
        @memcpy(bytes[8..][0..header.len], header);
        @memset(bytes[8 + header.len ..], 0x33);
        if (byte) |b| bytes[8 + header.len + at] = b;
        try rewriteBytes(c.tmp.dir, name, bytes);
    }
};

fn rewriteBytes(dir: std.Io.Dir, name: []const u8, data: []const u8) !void {
    const before = dir.statFile(t.io, name, .{}) catch null;
    try dir.writeFile(t.io, .{ .sub_path = name, .data = data });
    if (before) |s| {
        const f = try dir.openFile(t.io, name, .{ .mode = .read_write });
        defer f.close(t.io);
        try f.setTimestamps(t.io, .{ .modify_timestamp = .{ .new = s.mtime.addDuration(.fromSeconds(1)) } });
    }
}

const Mac = struct {
    path: []const u8 = witness.flash_path,
    kernels: [32]u8 = @splat(0x6c),
    device: []const u8 = "Apple M5 Ultra",
    tensor_units: bool = true,
    words: [10]u64 = .{ 32768, 4, 256, 0, 0, 1, 0, 0, 0, 1 },
};

fn opened(dir: []const u8, mac: Mac) !*witness.Witness {
    const w = try witness.Witness.open(t.allocator, t.io, dir, .{});
    witness.set(w, mac.path, mac.kernels, mac.device, mac.tensor_units, mac.words);
    return w;
}

test "execution witness: GLM-5.3-Flash Metal pathOf admits exact single-Mac BF16 4-bit/64 without MTP and refuses deviations" {
    var ok: glm.config.Config = .{};
    ok.mtp = 0;
    try t.expectEqualStrings(witness.flash_path, witness.pathOf(ok, true, false).?);

    // Format and mode refusals.
    try t.expect(witness.pathOf(ok, false, false) == null);
    try t.expect(witness.pathOf(ok, true, true) == null);
    var act_f32 = ok;
    act_f32.activation = .f32;
    try t.expect(witness.pathOf(act_f32, true, false) == null);
    var with_mtp = ok;
    with_mtp.mtp = 1;
    try t.expectEqualStrings(witness.flash_path, witness.pathOf(with_mtp, true, false).?);
    var exl3 = ok;
    exl3.exl3 = true;
    try t.expect(witness.pathOf(exl3, true, false) == null);
    var fitq = ok;
    fitq.fitq = true;
    try t.expect(witness.pathOf(fitq, true, false) == null);
    var dsa = ok;
    dsa.dsa = true;
    try t.expect(witness.pathOf(dsa, true, false) == null);
    var looped = ok;
    looped.loop.body = 10;
    try t.expect(witness.pathOf(looped, true, false) == null);

    // Subset / multi-Mac / wrong-geometry refusals.
    var sub = ok;
    sub.run = 44;
    try t.expect(witness.pathOf(sub, true, false) == null);
    var tp2 = ok;
    tp2.tp = 2;
    try t.expect(witness.pathOf(tp2, true, false) == null);
    var ep_half = ok;
    ep_half.own = .{ 0, 144 };
    try t.expect(witness.pathOf(ep_half, true, false) == null);
    var row_half = ok;
    row_half.inter = .{ 0, 1024 };
    try t.expect(witness.pathOf(row_half, true, false) == null);
    var bad_hidden = ok;
    bad_hidden.hidden = 2048;
    try t.expect(witness.pathOf(bad_hidden, true, false) == null);
}

test "execution witness: GLM Metal wanted requires opt-in single Mac undrafted text path" {
    const base: api.Open = .{ .dir = "d", .model_type = "glm5_next", .execution_witness = true };
    try t.expect(witness.wanted(base));
    var off = base;
    off.execution_witness = false;
    try t.expect(!witness.wanted(off));
    var pair = base;
    pair.speed_up = "pair.json";
    try t.expect(!witness.wanted(pair));
    var tp2 = base;
    tp2.tp = 2;
    try t.expect(!witness.wanted(tp2));
    var dr = base;
    dr.drafter = "/dflash2";
    try t.expect(!witness.wanted(dr));
    var mtp = base;
    mtp.mtp_drafts = 2;
    try t.expect(!witness.wanted(mtp));
    var vis = base;
    vis.vision = .{};
    try t.expect(!witness.wanted(vis));
    var lrn = base;
    lrn.learn = "/learn";
    try t.expect(!witness.wanted(lrn));
    var sld = base;
    sld.slide = true;
    try t.expect(!witness.wanted(sld));
}

test "execution witness: GLM Metal hashes every weight byte, kernel/device/word facts, and fails closed on file change" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var ck = try Checkpoint.init(a, 65536);
    defer ck.tmp.cleanup();
    const mac: Mac = .{};
    const w1 = try opened(ck.dir, mac);
    defer w1.close();
    const d1 = try w1.digest();

    // Mutating kernel digest, device name, tensor_units, or runtime words changes the digest.
    var mac_k = mac;
    mac_k.kernels[0] ^= 1;
    const wk = try opened(ck.dir, mac_k);
    defer wk.close();
    try t.expect(!std.mem.eql(u8, &d1, &try wk.digest()));

    var mac_d = mac;
    mac_d.device = "Apple M4 Max";
    const wd = try opened(ck.dir, mac_d);
    defer wd.close();
    try t.expect(!std.mem.eql(u8, &d1, &try wd.digest()));

    var mac_tu = mac;
    mac_tu.tensor_units = false;
    const wtu = try opened(ck.dir, mac_tu);
    defer wtu.close();
    try t.expect(!std.mem.eql(u8, &d1, &try wtu.digest()));

    var mac_w = mac;
    mac_w.words[6] = 1;
    const ww = try opened(ck.dir, mac_w);
    defer ww.close();
    try t.expect(!std.mem.eql(u8, &d1, &try ww.digest()));

    // Mutating a shard byte after open triggers FilesChanged fail-closed refusal.
    try ck.shard(a, "model.safetensors", 65536, 4096, 0x44);
    try t.expectError(error.FilesChanged, w1.digest());

    // Fresh open on mutated checkpoint yields a distinct digest.
    const w2 = try opened(ck.dir, mac);
    defer w2.close();
    try t.expect(!std.mem.eql(u8, &d1, &try w2.digest()));
}

test "execution witness: GLM Metal bind enforces post-load absence of MTP, DFlash, draft_head, pair, vision and learned" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var ck = try Checkpoint.init(a, 4096);
    defer ck.tmp.cleanup();

    const FakeDev = struct {
        pub fn name(_: @This()) [*:0]const u8 {
            return "Apple M5 Ultra";
        }
        pub fn tensorUnits(_: @This()) bool {
            return true;
        }
    };
    const FakeEng = struct {
        c: glm.config.Config,
        w: *glm.weights.Weights,
        device: FakeDev = .{},
        ep: ?*anyopaque = null,
        vision: ?*anyopaque = null,
        dflash: ?*anyopaque = null,
        s: struct { cap: u32 = 32768 } = .{},
        chunk_rows: u32 = 256,
        fused_route: bool = true,
        pub fn hasMtp(self: *const @This()) bool {
            return self.w.mtp != null;
        }
    };
    const FakeHost = struct {
        eng: *FakeEng,
        learned: ?u8 = null,
        slots: glm.slots.Slots,
        host: struct {
            info_: struct { context_window: u32 = 32768, lanes: u32 = 4 } = .{},
            srpt: struct { on: bool = true } = .{},
        } = .{},
    };

    var wts: glm.weights.Weights = .{ .gpa = t.allocator };
    var cfg: glm.config.Config = .{};
    cfg.mtp = 0;
    const nat_aff: glm.weights.Affine = .{ .w = undefined, .s = undefined, .b = undefined, .n = 4096, .k = 4096, .bits = 4, .group = 64 };
    wts.embed = nat_aff;
    wts.head = nat_aff;
    for (0..cfg.layers + 1) |i| {
        const lay = &wts.layers[i];
        lay.hc = null;
        lay.in_norm = undefined;
        lay.post_norm = undefined;
        if (cfg.kind(@intCast(i)) == .mla) {
            lay.attn = .{ .mla = .{ .x_proj = nat_aff, .qr_proj = nat_aff, .kv_b = nat_aff, .o_proj = nat_aff, .q_norm = undefined, .kv_norm = undefined, .k_norm_w = undefined, .k_norm_b = undefined, .ape = undefined, .igate = undefined } };
        } else {
            lay.attn = .{ .kda = .{ .in_proj = nat_aff, .f_b = nat_aff, .g_b = nat_aff, .o_proj = nat_aff, .conv_w = undefined, .a_log = undefined, .a = undefined, .dt_bias = undefined, .o_norm = undefined } };
        }
        if (i < cfg.dense_layers) {
            lay.mlp = .{ .dense = .{ .gate_up = nat_aff, .down = nat_aff } };
        } else {
            lay.mlp = .{ .moe = .{ .router = undefined, .bias = undefined, .gate = nat_aff, .up = nat_aff, .down = nat_aff, .sh_gate_up = nat_aff, .sh_down = nat_aff } };
        }
    }

    var eng: FakeEng = .{ .c = cfg, .w = &wts };
    var slots: glm.slots.Slots = undefined;
    slots.pool = null;
    var host: FakeHost = .{ .eng = &eng, .slots = slots };

    // Clean undrafted single-Mac host binds and records compiled Metal library builds.
    {
        const w = (try witness.begin(t.allocator, t.io, .{ .dir = ck.dir, .model_type = "glm5_next", .execution_witness = true })).?;
        defer witness.release(w);
        mtl.built.report("kernel void glm_test() {}", .{ 0, 0, 0 });
        try t.expect(witness.bind(w, &host));
        try t.expectEqualStrings(witness.flash_path, w.path.?);
        try t.expectEqual(@as(u64, 0), w.backend.words[6]);
        try t.expectEqual(@as(u64, 0), w.backend.words[7]);
        try t.expectEqual(@as(u64, 0), w.backend.words[8]);
    }

    // MTP (incl. BF16 eh_proj), draft_head or dflash: feature_excluded; ep/vision/learned/non-native/TFQ refuses.
    var dummy: u8 = 0;
    var non_nat_aff = nat_aff;
    non_nat_aff.bits = 8;
    const cases = [_]enum { mtp, mtp_bf16, mtp_bf16_non_native, draft_head, dflash, ep, vision, learned, tfq }{
        .mtp, .mtp_bf16, .mtp_bf16_non_native, .draft_head, .dflash, .ep, .vision, .learned, .tfq,
    };
    for (cases) |bad| {
        wts.embed = if (bad == .mtp_bf16_non_native) non_nat_aff else nat_aff;
        wts.mtp = switch (bad) {
            .mtp => .{ .eh_proj = nat_aff, .enorm = undefined, .hnorm = undefined, .norm = undefined },
            .mtp_bf16, .mtp_bf16_non_native => .{ .eh_proj = nat_aff, .eh_bf16 = undefined, .enorm = undefined, .hnorm = undefined, .norm = undefined },
            else => null,
        };
        wts.draft_head = if (bad == .draft_head) nat_aff else null;
        wts.has_tfq3 = (bad == .tfq);
        eng.dflash = if (bad == .dflash) &dummy else null;
        eng.ep = if (bad == .ep) &dummy else null;
        eng.vision = if (bad == .vision) &dummy else null;
        host.learned = if (bad == .learned) 1 else null;
        const w = (try witness.begin(t.allocator, t.io, .{ .dir = ck.dir, .model_type = "glm5_next", .execution_witness = true })).?;
        defer witness.release(w);
        mtl.built.report("kernel void glm_test() {}", .{ 0, 0, 0 });
        if (bad == .mtp or bad == .mtp_bf16 or bad == .draft_head or bad == .dflash) {
            try t.expect(witness.bind(w, &host));
            try t.expectEqualStrings(witness.flash_path, w.path.?);
            try t.expect(w.begun);
            const src = w.source();
            try t.expectEqual(api.execution_witness.Facts{ .unknown = .feature_excluded }, src.read(src.ctx));
        } else {
            try t.expect(!witness.bind(w, &host));
        }
    }
}

test "execution witness: openGlm wires begin before open(o.drafts) and returns serve" {
    const metal_src = @embedFile("metal.zig");
    const open_glm = std.mem.indexOf(u8, metal_src, "fn openGlm(") orelse return error.TestUnexpectedResult;
    const open_dsa = std.mem.indexOf(u8, metal_src, "fn openGlmDsa(") orelse return error.TestUnexpectedResult;
    const body = metal_src[open_glm..open_dsa];
    const beg = std.mem.indexOf(u8, body, "glm_witness.begin(") orelse return error.TestUnexpectedResult;
    const open_call = std.mem.indexOf(u8, body, "glm.open(") orelse return error.TestUnexpectedResult;
    const srv = std.mem.indexOf(u8, body, "glm_witness.serve(") orelse return error.TestUnexpectedResult;
    try t.expect(beg < open_call and open_call < srv);
    try t.expect(std.mem.indexOf(u8, body, "defer glm_witness.release(witness);") != null);
    try t.expect(std.mem.indexOf(u8, body, "o.drafter_bits, o.drafts)") != null);
}
