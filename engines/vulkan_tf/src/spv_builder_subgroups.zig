//! spv implementation.
const module_owner = @import("spv.zig");
const Builder = module_owner.Builder;
const Cap = module_owner.Cap;
const GroupOp = module_owner.GroupOp;
const Op = module_owner.Op;
const Scope = module_owner.Scope;
pub fn subgroupFAdd(self: *Builder, val_f32: u32) u32 {
    self.addCap(Cap.group_non_uniform);
    self.addCap(Cap.group_non_uniform_arithmetic);
    const sc = self.constU32(Scope.subgroup);
    const id = self.allocId();
    self.emitInst(&self.body, Op.group_non_uniform_f_add, &.{ self.typeF32(), id, sc, GroupOp.reduce, val_f32 });
    return id;
}

pub fn subgroupIAdd(self: *Builder, ty: u32, val: u32) u32 {
    self.addCap(Cap.group_non_uniform);
    self.addCap(Cap.group_non_uniform_arithmetic);
    const sc = self.constU32(Scope.subgroup);
    const id = self.allocId();
    self.emitInst(&self.body, Op.group_non_uniform_i_add, &.{ ty, id, sc, GroupOp.reduce, val });
    return id;
}

pub fn subgroupExclusiveIAdd(self: *Builder, ty: u32, val: u32) u32 {
    self.addCap(Cap.group_non_uniform);
    self.addCap(Cap.group_non_uniform_arithmetic);
    const sc = self.constU32(Scope.subgroup);
    const id = self.allocId();
    self.emitInst(&self.body, Op.group_non_uniform_i_add, &.{ ty, id, sc, GroupOp.exclusive_scan, val });
    return id;
}

pub fn subgroupFMax(self: *Builder, val_f32: u32) u32 {
    self.addCap(Cap.group_non_uniform);
    self.addCap(Cap.group_non_uniform_arithmetic);
    const sc = self.constU32(Scope.subgroup);
    const id = self.allocId();
    self.emitInst(&self.body, Op.group_non_uniform_f_max, &.{ self.typeF32(), id, sc, GroupOp.reduce, val_f32 });
    return id;
}

pub fn subgroupFMin(self: *Builder, val_f32: u32) u32 {
    self.addCap(Cap.group_non_uniform);
    self.addCap(Cap.group_non_uniform_arithmetic);
    const sc = self.constU32(Scope.subgroup);
    const id = self.allocId();
    self.emitInst(&self.body, Op.group_non_uniform_f_min, &.{ self.typeF32(), id, sc, GroupOp.reduce, val_f32 });
    return id;
}

pub fn subgroupUMax(self: *Builder, val_u32: u32) u32 {
    self.addCap(Cap.group_non_uniform);
    self.addCap(Cap.group_non_uniform_arithmetic);
    const sc = self.constU32(Scope.subgroup);
    const id = self.allocId();
    self.emitInst(&self.body, Op.group_non_uniform_u_max, &.{ self.typeU32(), id, sc, GroupOp.reduce, val_u32 });
    return id;
}

pub fn subgroupUMin(self: *Builder, val_u32: u32) u32 {
    self.addCap(Cap.group_non_uniform);
    self.addCap(Cap.group_non_uniform_arithmetic);
    const sc = self.constU32(Scope.subgroup);
    const id = self.allocId();
    self.emitInst(&self.body, Op.group_non_uniform_u_min, &.{ self.typeU32(), id, sc, GroupOp.reduce, val_u32 });
    return id;
}

pub fn subgroupShuffle(self: *Builder, ty: u32, val: u32, lane_id: u32) u32 {
    self.addCap(Cap.group_non_uniform);
    self.addCap(Cap.group_non_uniform_shuffle);
    const sc = self.constU32(Scope.subgroup);
    const id = self.allocId();
    self.emitInst(&self.body, Op.group_non_uniform_shuffle, &.{ ty, id, sc, val, lane_id });
    return id;
}

pub fn subgroupShuffleXor(self: *Builder, ty: u32, val: u32, mask_id: u32) u32 {
    self.addCap(Cap.group_non_uniform);
    self.addCap(Cap.group_non_uniform_shuffle);
    const sc = self.constU32(Scope.subgroup);
    const id = self.allocId();
    self.emitInst(&self.body, Op.group_non_uniform_shuffle_xor, &.{ ty, id, sc, val, mask_id });
    return id;
}

pub fn subgroupShuffleDown(self: *Builder, ty: u32, val: u32, delta_id: u32) u32 {
    self.addCap(Cap.group_non_uniform);
    self.addCap(Cap.group_non_uniform_shuffle_relative);
    const sc = self.constU32(Scope.subgroup);
    const id = self.allocId();
    self.emitInst(&self.body, Op.group_non_uniform_shuffle_down, &.{ ty, id, sc, val, delta_id });
    return id;
}

pub fn subgroupShuffleUp(self: *Builder, ty: u32, val: u32, delta_id: u32) u32 {
    self.addCap(Cap.group_non_uniform);
    self.addCap(Cap.group_non_uniform_shuffle_relative);
    const sc = self.constU32(Scope.subgroup);
    const id = self.allocId();
    self.emitInst(&self.body, Op.group_non_uniform_shuffle_up, &.{ ty, id, sc, val, delta_id });
    return id;
}

pub fn subgroupBroadcast(self: *Builder, ty: u32, val: u32, lane_id: u32) u32 {
    self.addCap(Cap.group_non_uniform);
    self.addCap(Cap.group_non_uniform_ballot);
    const sc = self.constU32(Scope.subgroup);
    const id = self.allocId();
    self.emitInst(&self.body, Op.group_non_uniform_broadcast, &.{ ty, id, sc, val, lane_id });
    return id;
}

pub fn subgroupBroadcastFirst(self: *Builder, ty: u32, val: u32) u32 {
    self.addCap(Cap.group_non_uniform);
    self.addCap(Cap.group_non_uniform_ballot);
    const sc = self.constU32(Scope.subgroup);
    const id = self.allocId();
    self.emitInst(&self.body, Op.group_non_uniform_broadcast_first, &.{ ty, id, sc, val });
    return id;
}

pub fn subgroupBallot(self: *Builder, pred_bool: u32) u32 {
    self.addCap(Cap.group_non_uniform);
    self.addCap(Cap.group_non_uniform_ballot);
    const sc = self.constU32(Scope.subgroup);
    const id = self.allocId();
    self.emitInst(&self.body, Op.group_non_uniform_ballot, &.{ self.typeV4U32(), id, sc, pred_bool });
    return id;
}

pub fn subgroupBallotFindLSB(self: *Builder, ballot_v4u32: u32) u32 {
    self.addCap(Cap.group_non_uniform);
    self.addCap(Cap.group_non_uniform_ballot);
    const sc = self.constU32(Scope.subgroup);
    const id = self.allocId();
    self.emitInst(&self.body, Op.group_non_uniform_ballot_find_lsb, &.{ self.typeU32(), id, sc, ballot_v4u32 });
    return id;
}

pub fn subgroupElect(self: *Builder) u32 {
    self.addCap(Cap.group_non_uniform);
    const sc = self.constU32(Scope.subgroup);
    const id = self.allocId();
    self.emitInst(&self.body, Op.group_non_uniform_elect, &.{ self.typeBool(), id, sc });
    return id;
}

pub fn subgroupAll(self: *Builder, pred_bool: u32) u32 {
    self.addCap(Cap.group_non_uniform);
    self.addCap(Cap.group_non_uniform_vote);
    const sc = self.constU32(Scope.subgroup);
    const id = self.allocId();
    self.emitInst(&self.body, Op.group_non_uniform_all, &.{ self.typeBool(), id, sc, pred_bool });
    return id;
}

pub fn subgroupAny(self: *Builder, pred_bool: u32) u32 {
    self.addCap(Cap.group_non_uniform);
    self.addCap(Cap.group_non_uniform_vote);
    const sc = self.constU32(Scope.subgroup);
    const id = self.allocId();
    self.emitInst(&self.body, Op.group_non_uniform_any, &.{ self.typeBool(), id, sc, pred_bool });
    return id;
}
