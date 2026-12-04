// nGEN generator of Inkling 2 Mini's prompt projections (ink_proj_prompt.hpp): one kernel as a zebin.
#include <cstdio>
#include <cstdlib>
#include <fstream>

#include "ink_proj_prompt.hpp"

int main(int argc, char **argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s OUT.zebin\n", argv[0]);
        return 2;
    }
    using namespace ngen;
    const Product p(ProductFamily::GenericXe2, 0, PlatformType::Discrete);
    auto bin = ink::InkProjPrompt<HW::Xe2>(p, "ink2_proj_p", argc > 2 ? std::atoi(argv[2]) : 0).getBinary();
    std::ofstream(argv[1], std::ios::binary).write(reinterpret_cast<const char *>(bin.data()), bin.size());
    std::printf("%s: %zu bytes\n", argv[1], bin.size());
    return 0;
}
