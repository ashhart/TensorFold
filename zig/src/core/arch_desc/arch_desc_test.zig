const std = @import("std");
const arch = @import("root.zig");

const testing = std.testing;
const Form = arch.forms.Form;

fn named(family: arch.Family) arch.ArchDesc {
    return switch (family) {
        .deepseek_v41 => arch.families.deepseek_v41,
        .glm_loop => arch.families.glm_loop,
        .qwen4_moe => arch.families.qwen4_moe,
        .muse_glimmer => arch.families.muse_glimmer,
        .nemochonk => arch.families.nemochonk,
    };
}

test "every kernel in the table is a step its own family asks for, listed once" {
    for (std.enums.values(arch.Op)) |op| for (std.enums.values(arch.Backend)) |backend| {
        const kernels = arch.kernels(op, backend);
        for (kernels, 0..) |k, i| {
            const d = named(k.of);
            try testing.expect(d.runs(backend));
            const asked = for (d.needs) |need| {
                if (need.op == op) break true;
            } else false;
            try testing.expect(asked);
            try testing.expect(k.file.len > 0 and k.names.len > 0);
            for (kernels[0..i]) |other| try testing.expect(other.of != k.of);
        }
    };
}

test "a plan holds one entry per step, empty only where the architecture says why" {
    inline for (arch.families.all) |d| inline for (d.backends) |backend| {
        const plan = arch.plan(d, backend);
        try testing.expectEqual(d.needs.len, plan.len);
        for (d.needs, plan) |need, k| {
            if (k) |found| {
                try testing.expectEqual(need.like, found.of);
            } else {
                try testing.expect(d.gap(backend, need.op).?.why.len > 0);
            }
        }
    };
}

test "a step is asked for once, and a gap is a step that is asked for on a backend that is claimed" {
    for (arch.families.all) |d| {
        for (d.needs, 0..) |need, i| {
            for (d.needs[0..i]) |other| try testing.expect(other.op != need.op);
        }
        for (d.gaps) |gap| {
            try testing.expect(d.runs(gap.on));
            const asked = for (d.needs) |need| {
                if (need.op == gap.op) break true;
            } else false;
            try testing.expect(asked);
        }
    }
}

test "model_type finds the released architecture, and nothing else does" {
    try testing.expectEqualStrings("GLM-5.4", arch.find("glm_loop").?.title);
    try testing.expectEqualStrings("Qwen4-MoE", arch.find("qwen4_moe_text").?.title);
    try testing.expectEqualStrings(arch.find("nemochonk").?.title, arch.find("mistral_large5").?.title);
    try testing.expect(arch.find("glm") == null);
    try testing.expect(arch.find("") == null);
}

test "an architecture nobody has written kernels for borrows families' steps, and hears which are missing" {
    const mixed: arch.ArchDesc = .{
        .title = "mixed",
        .model_types = &.{},
        .backends = &.{ .metal, .cuda },
        .shape = arch.families.muse_glimmer.shape,
        .needs = &.{
            .{ .op = .norm, .like = .glm_loop },
            .{ .op = .delta_step, .like = .nemochonk },
            .{ .op = .route, .like = .glm_loop },
        },
        .gaps = &.{.{ .on = .cuda, .op = .route, .why = "the host routes" }},
    };
    var out: [mixed.needs.len]arch.Need = undefined;
    try testing.expectEqual(0, arch.missing(mixed, .metal, &out).len);
    const cuda = arch.missing(mixed, .cuda, &out);
    try testing.expectEqual(1, cuda.len);
    try testing.expectEqual(arch.Need{ .op = .norm, .like = .glm_loop }, cuda[0]);
}

test "the five norms are five different sums, so none may stand in for another" {
    const norms = arch.kernels(.norm, .metal);
    try testing.expectEqual(5, norms.len);
    for (norms, 0..) |a, i| {
        try testing.expect(a.form.shared(a.form));
        for (norms[0..i]) |b| try testing.expect(!a.form.shared(b.form));
    }
}

test "only kernels with one arithmetic are offered as one text" {
    const glm = arch.kernel(.index_select, .metal, .glm_loop).?.form;
    const nemo = arch.kernel(.index_select, .metal, .nemochonk).?.form;
    const deepseek = arch.kernel(.index_select, .metal, .deepseek_v41).?.form;
    try testing.expect(glm.shared(nemo));
    try testing.expect(!glm.shared(deepseek));
    const own: Form = .own;
    try testing.expect(!own.shared(own));
    try testing.expect(!arch.forms.mask_f32.shared(arch.forms.mask_bf16));
}
