// nGEN generator of Inkling 2's prompt expert GEMMs (ink2_exp_prompt.hpp): one kernel as a zebin, for a geometry.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>

#include "ink2_exp_prompt.hpp"

// gate_up|down, then 64 or 32 (private B tiles, rows a sub-group) or shared, shared8 (B tiles through local memory),
// the output file, nin, nout (the stored rows) and the planted fault (0: none); a last word mx: MXFP8 (shared only).
int main(int argc, char **argv) {
    if (argc < 7) {
        std::fprintf(stderr, "usage: %s gate_up|down 64|32|shared|shared8 OUT.zebin NIN NOUT CTL [mx]\n", argv[0]);
        return 2;
    }
    using namespace ngen;
    const bool gu = std::strcmp(argv[1], "gate_up") == 0;
    const int shared = !std::strcmp(argv[2], "shared") ? 4 : !std::strcmp(argv[2], "shared8") ? 8 : 0;
    const int mt = shared ? 64 : std::atoi(argv[2]);
    const int nin = std::atoi(argv[4]), nout = std::atoi(argv[5]), ctl = std::atoi(argv[6]);
    const bool mx = argc > 7 && !std::strcmp(argv[7], "mx");
    char name[64];
    std::snprintf(name, sizeof name, "ink2_p%c_%s%s", mx ? 'm' : 'n', gu ? "gate_up" : "down",
                  shared == 8 ? "_s8" : shared ? "_s" : mt == 32 ? "_m32" : "");
    const Product p(ProductFamily::GenericXe2, 0, PlatformType::Discrete);
    auto bin = ink::InkPrompt<HW::Xe2>(p, nin, nout, mt, gu, shared, name, mx, ctl).getBinary();
    std::ofstream(argv[3], std::ios::binary).write(reinterpret_cast<const char *>(bin.data()), bin.size());
    std::printf("%s: %zu bytes\n", argv[3], bin.size());
    return 0;
}
