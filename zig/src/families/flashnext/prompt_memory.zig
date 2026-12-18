//! The prompt allocation sizes, shared by construction and preflight without a device.
const std = @import("std");
const shape_mod = @import("shape.zig");
pub const trained = 262144;
/// The 125B hidden width only; code that runs at another shape reads Run.shape (MTP drafts: `Mtp.of`).
pub const D = shape_mod.flashnext_125b.hidden;
/// The 125B row of the four hyper-connection streams only.
pub const WIDE = shape_mod.flashnext_125b.wide();
pub const PLE_TAIL = 9;
pub const PMAX = 8192;
/// The 125B DeltaNet conv state row (bytes) only.
pub const CS_ROW = shape_mod.flashnext_125b.csRowBytes();
const R: u64 = PMAX;

/// The MTP draft head's host widths (elements) and per-row strides (bytes) at one shape.
pub const Mtp = struct {
    /// Attention partial-sum slices a row (`q4_attn_parts`' grid z).
    pub const parts = 16;

    hidden: usize,
    wide: usize,
    attn: usize,
    proj: usize,
    kv: usize,
    stream_row: usize,
    attn_row: usize,
    proj_row: usize,
    q_row: usize,
    kout_row: usize,
    iq_row: usize,
    po_row: usize,
    pm_row: usize,
    inj_row: usize,
    key_row: usize,
    raw_row: usize,

    pub fn of(s: shape_mod.Shape) Mtp {
        return .{
            .hidden = s.hidden,
            .wide = s.wide(),
            .attn = s.attnWidth(),
            .proj = s.attnProjWidth(),
            .kv = s.kvWidth(),
            .stream_row = s.wide() * 2,
            .attn_row = s.attnWidth() * 2,
            .proj_row = s.attnProjWidth() * 2,
            .q_row = s.heads * s.head_dim * 2,
            .kout_row = s.kvWidth() * 2,
            .iq_row = s.index_heads * s.index_dim * 2,
            .po_row = s.heads * parts * s.head_dim * 4,
            .pm_row = s.heads * parts * 2 * 4,
            .inj_row = s.hc_count * 2,
            .key_row = s.head_dim * 2,
            .raw_row = s.index_kv_heads * s.index_dim * 2,
        };
    }
};

pub const Sizes = struct {
    ids: u64,
    pids: u64,
    h: [2]u64,
    ssp: u64,
    normed: u64,
    dn: u64,
    hact: u64,
    inj_a: u64,
    inj_m: u64,
    up: u64,
    mixed: u64,
    p: u64,
    gout: u64,
    branch: u64,
    cso: u64,
    q: u64,
    kout: u64,
    iq: u64,
    po: u64,
    pm: u64,
    aout: u64,
    pos: u64,
    pos3: u64,
    nk: u64,
    zeros: u64,
    kvmeta: u64,
    lg: u64,
    pick: u64,
    wts: u64,
    cnt: u64,
    off: u64,
    cur: u64,
    row_of: u64,
    xs: u64,
    g: u64,
    u: u64,
    a: u64,
    ds: u64,
    sg: u64,
    su: u64,
    sa: u64,
    ydown: u64,
    emb: u64,
    kvp: u64,
    gated: u64,
    hout: u64,
    cin: u64,
    rows: u64,
    part: u64,
    qn: u64,
    kn: u64,
    v: u64,
    gg: u64,
    beta: u64,
    ys: u64,
    mids: u64,
    n_add: u64,
};

pub fn sizesFor(s: shape_mod.Shape) Sizes {
    const wide: u64 = s.wide();
    const hidden: u64 = s.hidden;
    const topk: u64 = s.topk;
    const experts: u64 = s.experts;
    const router_rows: u64 = s.routerRows();
    const key: u64 = s.keyWidth();
    const value: u64 = s.valueWidth();
    const attn: u64 = s.attnWidth();
    const expert_width: u64 = s.expert_width;
    const shared_width: u64 = s.shared_width;
    return .{
        .ids = R * 4,
        .pids = R * s.ngramTotalHeads() * 4,
        .h = .{ R * wide * 2, R * wide * 2 },
        .ssp = R * s.sspTiles() * s.hc_count * 4,
        .normed = R * wide * 2,
        .dn = R * s.hcDownWidth() * 2,
        .hact = R * s.hc_lowrank * 2,
        .inj_a = R * s.hc_count * 2,
        .inj_m = R * s.hc_count * 2,
        .up = R * wide * 2,
        .mixed = R * hidden * 2,
        .p = R * s.gdnProjWidth() * 2,
        .gout = R * value * 2,
        .branch = R * hidden * 2,
        .cso = s.csRowBytes(),
        .q = R * attn * 2,
        .kout = R * s.kvWidth() * 2,
        .iq = R * s.index_heads * s.index_dim * 2,
        .po = 64,
        .pm = 64,
        .aout = R * attn * 2,
        .pos = R * 4,
        .pos3 = R * 12,
        .nk = R * 4,
        .zeros = R * 4,
        .kvmeta = 16,
        .lg = R * router_rows * 4,
        .pick = R * topk * 4,
        .wts = R * topk * 4,
        .cnt = experts * 4,
        .off = router_rows * 4,
        .cur = experts * 4,
        .row_of = R * topk * 4,
        .xs = R * topk * hidden * 2,
        .g = R * topk * expert_width * 2,
        .u = R * topk * expert_width * 2,
        .a = R * topk * expert_width * 2,
        .ds = R * topk * hidden * 2,
        .sg = R * shared_width * 2,
        .su = R * shared_width * 2,
        .sa = R * shared_width * 2,
        .ydown = R * s.expertSlots() * hidden * 2,
        .emb = R * hidden * 2,
        .kvp = R * s.pleKvpWidth() * 2,
        .gated = R * wide * 2,
        .hout = R * wide * 2,
        .cin = (PLE_TAIL + R) * wide * 2,
        .rows = 16,
        .part = 8 * R * s.hcDownWidth() * 4,
        .qn = R * key * 4,
        .kn = R * key * 4,
        .v = R * value * 4,
        .gg = R * s.value_heads * 4,
        .beta = R * s.value_heads * 4,
        .ys = R * value * 4,
        .mids = R * 4,
        .n_add = 16,
    };
}

pub const sizes = sizesFor(shape_mod.flashnext_125b);

pub fn bytesFor(s: shape_mod.Shape) u64 {
    const all = sizesFor(s);
    var total: u64 = 0;
    inline for (@typeInfo(Sizes).@"struct".field_names) |name| {
        const size = @field(all, name);
        if (comptime std.mem.eql(u8, name, "h")) {
            for (size) |n| total += @max(n, 64);
        } else total += @max(size, 64);
    }
    return total;
}

pub fn bytes() u64 {
    return bytesFor(shape_mod.flashnext_125b);
}

test "Flash Next MTP widths: the 125B draft widths and strides are the former constants exactly" {
    const w = Mtp.of(shape_mod.flashnext_125b);
    try std.testing.expectEqual(@as(usize, 2560), D);
    try std.testing.expectEqual(@as(usize, 4 * 2560), WIDE);
    try std.testing.expectEqual(@as(usize, 3 * 4 * 2560 * 2), CS_ROW);
    try std.testing.expectEqual(Mtp{
        .hidden = 2560,
        .wide = 10240,
        .attn = 6144,
        .proj = 13952,
        .kv = 512,
        .stream_row = 10240 * 2,
        .attn_row = 6144 * 2,
        .proj_row = 13952 * 2,
        .q_row = 24 * 256 * 2,
        .kout_row = 2 * 256 * 2,
        .iq_row = 4 * 128 * 2,
        .po_row = 24 * 16 * 256 * 4,
        .pm_row = 24 * 16 * 2 * 4,
        .inj_row = 4 * 2,
        .key_row = 512,
        .raw_row = 256,
    }, w);
}

test "Flash Next MTP widths: Qwen4-35B-A3B drafts take its own widths and strides" {
    try std.testing.expectEqual(Mtp{
        .hidden = 2048,
        .wide = 8192,
        .attn = 4096,
        .proj = 9856,
        .kv = 512,
        .stream_row = 8192 * 2,
        .attn_row = 4096 * 2,
        .proj_row = 9856 * 2,
        .q_row = 16 * 256 * 2,
        .kout_row = 2 * 256 * 2,
        .iq_row = 4 * 128 * 2,
        .po_row = 16 * 16 * 256 * 4,
        .pm_row = 16 * 16 * 2 * 4,
        .inj_row = 4 * 2,
        .key_row = 512,
        .raw_row = 256,
    }, Mtp.of(shape_mod.qwen4_35b));
}

test "Flash Next MTP widths: every packed stream's last row ends inside the decode temporaries at each shape" {
    const maxr = 16; // the decode window's rows (replay.MAXR), as engine_load sizes Tmp
    for (shape_mod.all) |s| {
        const w = Mtp.of(s);
        const last = maxr - 1;
        try std.testing.expect(last * w.q_row + w.q_row <= maxr * s.heads * s.head_dim * 2);
        try std.testing.expect(last * w.po_row + w.po_row <= maxr * s.heads * 16 * s.head_dim * 4);
        try std.testing.expect(last * w.pm_row + w.pm_row <= maxr * s.heads * 16 * 2 * 4);
        try std.testing.expect(last * w.proj_row + w.proj_row <= maxr * @max(s.gdnProjWidth(), s.attnProjWidth()) * 2);
        try std.testing.expect(last * w.attn_row + w.attn_row <= maxr * s.attnWidth() * 2);
        try std.testing.expect(last * w.stream_row + w.stream_row <= maxr * s.wide() * 2);
        // fz_kv_write lays a row's threads out as i >> 9: two 256-wide heads at every supported shape
        try std.testing.expectEqual(@as(usize, 512), w.kv);
    }
    const s35 = shape_mod.qwen4_35b;
    const old = Mtp.of(shape_mod.flashnext_125b);
    try std.testing.expect(15 * old.q_row + old.q_row > 16 * s35.heads * s35.head_dim * 2);
    try std.testing.expect(15 * old.po_row + old.po_row > 16 * s35.heads * 16 * s35.head_dim * 4);
}
