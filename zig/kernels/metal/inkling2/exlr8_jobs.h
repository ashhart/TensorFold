// Inkling 2 Mini EXLR8 job selection for CUDA, Metal and the host test: integer copies only, layouts as exlr8_jobs.zig.
#define INK2_EXLR8_UNITS 9u
#define INK2_EXLR8_BLOCKS 18u
#define INK2_EXLR8_INTER 1152u
#define INK2_EXLR8_TOP 8u
struct Ink2Exlr8Job { unsigned k, blocks, base, in_scale, out_scale, out_sign, out_block, x_col, y_col, raw, members, count; };
struct Ink2Exlr8Descriptor { Ink2Exlr8Job gu[2 * INK2_EXLR8_UNITS], down[INK2_EXLR8_BLOCKS]; unsigned suh, sv; };
// Slot `slot` of `slots` (row slot / 8): its expert's jobs with one member each, its member words and scale offsets.
INK2_EXLR8_FN void ink2_exlr8_select(INK2_EXLR8_CONST Ink2Exlr8Descriptor* descriptors, INK2_EXLR8_CONST int* picks,
                                     unsigned experts, INK2_EXLR8_WRITE Ink2Exlr8Job* gu, INK2_EXLR8_WRITE Ink2Exlr8Job* down,
                                     INK2_EXLR8_WRITE unsigned* members, INK2_EXLR8_WRITE unsigned* suh,
                                     INK2_EXLR8_WRITE unsigned* sv, unsigned slot, unsigned slots) {
  if (slot >= slots) return;
  const int pick = picks[slot];
  // Every slot launches downstream; descriptor 0 is safe while the final combine skips the original invalid id.
  const unsigned expert = pick < 0 || (unsigned)pick >= experts ? 0u : (unsigned)pick;
  members[slot] = ((slot / INK2_EXLR8_TOP) << 16) | slot;
  members[slots + slot] = (slot << 16) | slot;
  suh[slot] = descriptors[expert].suh;
  sv[slot] = descriptors[expert].sv;
  for (unsigned j = 0; j < 2 * INK2_EXLR8_UNITS; ++j) {
    Ink2Exlr8Job v = descriptors[expert].gu[j];
    v.members = slot;
    v.count = 1;
    if (j >= INK2_EXLR8_UNITS) v.y_col += slots * INK2_EXLR8_INTER;
    gu[slot * 2 * INK2_EXLR8_UNITS + j] = v;
  }
  for (unsigned j = 0; j < INK2_EXLR8_BLOCKS; ++j) {
    Ink2Exlr8Job v = descriptors[expert].down[j];
    v.members = slots + slot;
    v.count = 1;
    down[slot * INK2_EXLR8_BLOCKS + j] = v;
  }
}
