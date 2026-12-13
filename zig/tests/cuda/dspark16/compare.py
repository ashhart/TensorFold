"""Create an independent single-lane forward fixture from unedited pinned engine sources."""
from pathlib import Path
import hashlib
import subprocess
import sys
import tempfile

root = Path(__file__).resolve().parent
kernels = root.parents[2] / "kernels/cuda/dspark16"
src = Path(sys.argv[1]).resolve() / "src"
nvcc = sys.argv[2]
if hashlib.sha256((src / 'q4_engine.cu').read_bytes()).hexdigest() != "1b98016e982ac5052a7ef6e74a614b2d1b4393b519ac24bc13fa8bb1d4ac3e42":
    raise SystemExit("unexpected ALDRISE q4_engine.cu")
eng = (src / 'q4_engine.cu').read_text()
arch = (src / 'q4_arch_kernels.cuh').read_text()
kv = eng.index("    void enqueue_drafter_store_ctx_kv(")
end = eng.index('\n    }',kv) + 6
step = eng.index("    void enqueue_drafter_step(")
fin = eng.index("            if (tree_kind == 2 || tree_kind == 1)",step)
attn = arch.index("q4_draft_attn_bf16_splitk_gqa8_ring_k(")
attn = arch.rindex('__global__',0,attn)
attn_end = arch.index('\n}',attn) + 2
aliases = dict(dr_x='x',dr_norm='norm',dr_conv_dyn='dyn',dr_conv_out='conv',dr_conv_h2='h',dr_conv_sc='scale',
   dr_fc_out='fc',dr_hc4_out='hc',tap_had_h2='prerot',tap_hc4_had_h2='prerot',dr_fc_had_h2='prerot',
   dr_qkv='qkv',dr_q='q',dr_k_ctx='k[0]',dr_v_ctx='v[0]',dr_k_blk='kb',dr_v_blk='vb',dr_part_o='part_o',
   dr_part_l='part_l',dr_part_m='part_m',dr_sub_out='out',dr_gu='gu',dr_act_h2='act',dr_attn_h2='attn',
   dense_sk3_part='sk3',d_dr_ctx_pos_b='pos',d_dr_pos_base='pos',d_ds_hp='hp',d_ds_q34='q34',
   d_ds_q56='q56',d_ds_base_bf16='lm',d_ds_hist_init='initial',d_ds_hist_cur='history',d_ds_ei8='vec',
   d_ds_esc='esc',d_ds_blk_ids='bids',d_ds_blk_vals='bvals',d_ds_blk_max='bmax',d_ds_blk_sum='bsum',
   dr_cand_ids='ids',d_ds_cand_lprobs='lp',d_ds_spine_pick='selected',d_draft_toks='tokens',d_q_ids='qi',
   d_q_probs='qp',d_q_lens='ql',d_dr_top1_probs='top1')
fixture = '''
#include "fixture.h"

#include "workspace.cpp"
using namespace q4_eng;
namespace oracle {
''' + eng.splitlines()[282] + '\n' + arch[attn:attn_end] + '''
struct Ref {
    DrafterModelWeights& drafter;
    Work* d;
    DynLtFp8& lt;
    cudaStream_t stream, aux_stream;
    cudaEvent_t ev_moe_fork, ev_moe_join;
    B *tap_feats,*hn_buf;
    int *d_dr_tok_ids;
    struct {B* embed_tokens;} target;
    const DrHeadMeta *d_hm=nullptr;
    const SessionTageSlot *d_tage_tbl=nullptr;
    int dspark_2pass=0, session_tage_min_l=3;
    bool enable_session_tage=false;
    float session_tage_scale=0;
    float *d_dr_conf_probs=nullptr,*d_dr_res_gain=nullptr;
    int *d_ds_cand_sub_ids=nullptr;
    B *dr_attn_out=nullptr,*dr_act=nullptr;
    float *dr_attn_sc=nullptr,*dr_act_sc=nullptr;
    __nv_fp8_e4m3 *dr_conv_fp8=nullptr,*dr_attn_fp8=nullptr,*dr_act_fp8=nullptr;
    int slot_dr_kv_elems(){return 5*R*256;}
''' + ''.join(f'    decltype(+d->{v}) {k} = d->{v};\n' for k,v in aliases.items())
fixture += eng[kv:end] + '\n' + eng[step:fin] + '\n        }\n    }\n};\n}\n'
sys.path.insert(0, str(kernels))
sys.dont_write_bytecode = True
import build

with tempfile.TemporaryDirectory(prefix="tf-ds16-") as tmp:
    out = Path(tmp)
    build.stage(src.parent, out)
    oracle = out / "oracle.cu"
    oracle.write_text(fixture + (root / "compare.cpp").read_text())
    exe = out / "compare"
    flags = ["-std=c++17", "-O3", "-arch=sm_121a", "-I" + tmp, "-I" + str(root), "-I" + str(kernels)]
    subprocess.run([nvcc, *flags, oracle, out / "q4_weight_loader.cpp", "--cudart", "shared",
                    "-lcublas", "-lcublasLt", "-o", exe], check=True)
    subprocess.run([exe], check=True)
    if len(sys.argv) == 4:
        import os
        weights = Path(sys.argv[3]).resolve()
        subprocess.run([exe, weights], check=True)
        bad = subprocess.run([exe, weights], env={**os.environ, "DS16_NEGATIVE_CONTROL": "1"},
                             stdout=subprocess.PIPE, text=True)
        if bad.returncode != 1 or "mismatch tokens=1/1" not in bad.stdout:
            raise SystemExit("negative control did not detect the changed token")
        print("PASS negative token control")
