//! spv implementation.
const module_owner = @import("spv.zig");
const Builder = module_owner.Builder;
const IfBlock = module_owner.IfBlock;
const LoopBlock = module_owner.LoopBlock;
const Op = module_owner.Op;
pub fn storeVar(self: *Builder, var_id: u32, val: u32) void {
    self.emitInst(&self.body, Op.store, &.{ var_id, val });
}

pub fn emitLabel(self: *Builder, lbl: u32) void {
    self.emitInst(&self.body, Op.label, &.{lbl});
    self.block_terminated = false;
}

pub fn emitBranch(self: *Builder, target: u32) void {
    if (self.block_terminated) return;
    self.emitInst(&self.body, Op.branch, &.{target});
    self.block_terminated = true;
}

pub fn ifBegin(self: *Builder, cond_bool: u32) IfBlock {
    const then_lbl = self.allocId();
    const else_lbl = self.allocId();
    const merge_lbl = self.allocId();
    self.emitInst(&self.body, Op.selection_merge, &.{ merge_lbl, 0 });
    self.emitInst(&self.body, Op.branch_conditional, &.{ cond_bool, then_lbl, else_lbl });
    self.emitLabel(then_lbl);
    return .{ .else_lbl = else_lbl, .merge_lbl = merge_lbl, .has_else = false };
}

pub fn elseBegin(self: *Builder, blk: *IfBlock) void {
    self.emitBranch(blk.merge_lbl);
    self.emitLabel(blk.else_lbl);
    blk.has_else = true;
}

pub fn ifEnd(self: *Builder, blk: IfBlock) void {
    self.emitBranch(blk.merge_lbl);
    if (!blk.has_else) {
        self.emitLabel(blk.else_lbl);
        self.emitBranch(blk.merge_lbl);
    }
    self.emitLabel(blk.merge_lbl);
}

pub fn loopBegin(self: *Builder) LoopBlock {
    const lp = LoopBlock{
        .header_lbl = self.allocId(),
        .body_lbl = self.allocId(),
        .continue_lbl = self.allocId(),
        .merge_lbl = self.allocId(),
    };
    self.emitBranch(lp.header_lbl);
    self.emitLabel(lp.header_lbl);
    return lp;
}

pub fn loopCond(self: *Builder, lp: LoopBlock, cond_bool: u32) void {
    self.emitInst(&self.body, Op.loop_merge, &.{ lp.merge_lbl, lp.continue_lbl, 0 });
    self.emitInst(&self.body, Op.branch_conditional, &.{ cond_bool, lp.body_lbl, lp.merge_lbl });
    self.emitLabel(lp.body_lbl);
}

pub fn loopBody(self: *Builder, lp: LoopBlock) void {
    self.emitInst(&self.body, Op.loop_merge, &.{ lp.merge_lbl, lp.continue_lbl, 0 });
    self.emitBranch(lp.body_lbl);
    self.emitLabel(lp.body_lbl);
}

pub fn loopContinue(self: *Builder, lp: LoopBlock) void {
    self.emitBranch(lp.continue_lbl);
    self.emitLabel(lp.continue_lbl);
}

pub fn loopEnd(self: *Builder, lp: LoopBlock) void {
    self.emitBranch(lp.header_lbl);
    self.emitLabel(lp.merge_lbl);
}

pub fn loopBreak(self: *Builder, lp: LoopBlock) void {
    self.emitBranch(lp.merge_lbl);
}

pub fn loopJumpContinue(self: *Builder, lp: LoopBlock) void {
    self.emitBranch(lp.continue_lbl);
}

pub fn ret(self: *Builder) void {
    if (self.block_terminated) return;
    self.emitInst(&self.body, Op.ret, &.{});
    self.block_terminated = true;
}

pub fn unOp(self: *Builder, op: u16, ty: u32, a: u32) u32 {
    const id = self.allocId();
    self.emitInst(&self.body, op, &.{ ty, id, a });
    return id;
}
