//! One decode round for every CUDA family: its steps as data over the kernel table, and the loop that runs them.
const plan = @import("plan.zig");
const program = @import("program.zig");

pub const programs = @import("programs.zig");
pub const Block = plan.Block;
pub const Fusion = plan.Fusion;
pub const Part = program.Part;
pub const Plan = plan.Plan;
pub const Program = program.Program;
pub const Role = program.Role;
pub const Step = plan.Step;
pub const round = plan.round;
pub const through = plan.through;

comptime {
    @setEvalBranchQuota(1_000_000);
    for (programs.all) |p| if (p.fault()) |f| {
        @compileError(p.arch.title ++ ": " ++ @tagName(f.kind) ++ (if (f.op) |op| " " ++ @tagName(op) else ""));
    };
}

test {
    _ = @import("mega_dispatch_test.zig");
}
