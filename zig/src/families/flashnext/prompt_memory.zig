//! The prompt allocation sizes, shared by construction and preflight without a device.
const std = @import("std");
const shape_mod = @import("shape.zig");
pub const trained = 262144;
pub const D = 2560;
pub const WIDE = 4 * D;
pub const PLE_TAIL = 9;
pub const PMAX = 8192;
pub const CS_ROW = 3 * WIDE * 2;
const R: u64 = PMAX;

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
