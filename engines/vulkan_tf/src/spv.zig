//! spv public interface.
const std = @import("std");
pub const MAGIC = @import("spv_magic.zig").MAGIC;
pub const VERSION_1_5 = @import("spv_magic.zig").VERSION_1_5;
pub const VERSION_1_6 = @import("spv_magic.zig").VERSION_1_6;
pub const Op = @import("spv_magic.zig").Op;
pub const Cap = @import("spv_magic.zig").Cap;
pub const AddressingModel = @import("spv_magic.zig").AddressingModel;
pub const MemoryModel = @import("spv_magic.zig").MemoryModel;
pub const ExecutionModel = @import("spv_magic.zig").ExecutionModel;
pub const ExecutionMode = @import("spv_magic.zig").ExecutionMode;
pub const StorageClass = @import("spv_magic.zig").StorageClass;
pub const Decoration = @import("spv_magic.zig").Decoration;
pub const BuiltIn = @import("spv_magic.zig").BuiltIn;
pub const Scope = @import("spv_magic.zig").Scope;
pub const MemorySemantics = @import("spv_magic.zig").MemorySemantics;
pub const MemoryOperands = @import("spv_magic.zig").MemoryOperands;
pub const GroupOp = @import("spv_magic.zig").GroupOp;
pub const CoopMatUse = @import("spv_magic.zig").CoopMatUse;
pub const CoopMatLayout = @import("spv_magic.zig").CoopMatLayout;
pub const CoopMatOperands = @import("spv_magic.zig").CoopMatOperands;
pub const Glsl = @import("spv_magic.zig").Glsl;
pub const IfBlock = @import("spv_magic.zig").IfBlock;
pub const LoopBlock = @import("spv_magic.zig").LoopBlock;
pub const VecKey = @import("spv_magic.zig").VecKey;
pub const ArrKey = @import("spv_magic.zig").ArrKey;
pub const PtrKey = @import("spv_magic.zig").PtrKey;
pub const ConstKey = @import("spv_magic.zig").ConstKey;
pub const PsbWrap = @import("spv_magic.zig").PsbWrap;
pub const PsbArrWrap = @import("spv_magic.zig").PsbArrWrap;
pub const PsbArrKey = @import("spv_magic.zig").PsbArrKey;
pub const CoopMatKey = @import("spv_magic.zig").CoopMatKey;
pub const Builder = @import("spv_builder.zig").Builder;
pub const validateModule = @import("spv_builder.zig").validateModule;
test {
    _ = @import("spv_tests.zig");
}
