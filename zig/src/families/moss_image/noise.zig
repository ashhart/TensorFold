//! The shared seed's starting latents: torch.randn on a CPU generator, kept here for the families that used it.
const noise = @import("core").diffusion.noise;

pub const Twister = noise.Twister;
pub const randn = noise.randn;
pub const draw = noise.draw;
pub const latents = noise.latents;
