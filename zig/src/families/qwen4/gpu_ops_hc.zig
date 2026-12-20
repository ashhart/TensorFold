//! Fused 2048-hidden hyper-connection (HCN) dispatch helpers for Qwen4 GPU ops.

pub fn downAct(o: anytype, h: anytype, normed: anytype, streams: usize) !?@TypeOf(normed) {
    if (!@hasDecl(@TypeOf(o.gpu.*), "hcnDownAct") or o.trace != null or o.model.c.hidden != 2048) return null;
    if (!o.gpu.canHcnDownAct(h.down, normed, streams)) return null;
    const low = try o.scratch.take(normed.rows, 256, .bf16);
    try o.gpu.hcnDownAct(h.down, normed, low);
    return low;
}

pub fn downInject(o: anytype, h: anytype, normed: anytype, streams: usize) !?[2]@TypeOf(normed) {
    if (!@hasDecl(@TypeOf(o.gpu.*), "hcnDownInject") or o.trace != null or o.model.c.hidden != 2048) return null;
    const inj_w = h.inject orelse return null;
    if (!o.gpu.canHcnDownInject(h.down, inj_w, normed, streams)) return null;
    const low, const inj = .{ try o.scratch.take(normed.rows, 256, .bf16), try o.scratch.take(normed.rows, streams, .bf16) };
    try o.gpu.hcnDownInject(h.down, inj_w, normed, low, inj);
    return .{ low, inj };
}

pub fn upMix(o: anytype, h: anytype, low: anytype, normed: anytype, streams: usize) !?@TypeOf(normed) {
    if (!@hasDecl(@TypeOf(o.gpu.*), "hcnUpMix") or o.trace != null or o.model.c.hidden != 2048) return null;
    if (!o.gpu.canHcnUpMix(h.up, low, normed, streams)) return null;
    const mixed = try o.scratch.take(low.rows, o.model.c.hidden, .bf16);
    try o.gpu.hcnUpMix(h.up, low, normed, mixed);
    return mixed;
}
