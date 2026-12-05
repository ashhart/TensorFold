// Ultra geometry, all admitted rates and actual old/new kernels; payloads are deterministic synthetic packs.
namespace moe_test {
constexpr unsigned H=2048,I=512,E=256,S=8,words_per=H*I*12/64;
static uint32_t* words;
static uint16_t scales[S*3*64],calibration[S*3*(H+I)];
static Tfq6ExpertMeta meta[E];
static int32_t picks[S];
static Tfq6MoeTile tile;
static uint32_t slots[S];
static __nv_bfloat16 x[H],old_act[S*I+16],new_act[S*I+16],old_out[S*H+16],new_out[S*H+16];
static unsigned active=8,kind=0,expert_count=E;
static uint32_t seed=1234;
static uint32_t random(){seed^=seed<<13;seed^=seed>>17;seed^=seed<<5;return seed;}
static void old_body(){
    if(kind==0) tf_tfq6_moe_gu_swiglu_a8_batched(words,scales,calibration,meta,x,&tile,slots,
        old_act,H,I,expert_count,active,H,1,0,0,0);
    else tf_tfq6_moe_down_a8_batched(words,scales,calibration,meta,old_act,&tile,slots,
        old_out,H,I,expert_count,active,active,0);
}
static void new_body(){
    if(kind==0)q4_moe_decode_gu(words,scales,calibration,meta,x,picks,new_act,H,I,expert_count);
    else q4_moe_decode_down(words,scales,calibration,meta,new_act,picks,new_out,H,I,expert_count);
}
static bool sample(unsigned br){if(kind==0)return true;unsigned n=H/128;return br==0||br==n/2||br==n-1;}
static void old_run(){
    for(unsigned expert=0;expert<E;++expert){
        unsigned count=0;
        // Reverse bucket order also tests that slot identity survives regrouping.
        for(int j=int(active)-1;j>=0;--j)if(picks[j]==int(expert))slots[count++]=j;
        if(!count)continue;
        tile={expert,0,count,0};blockIdx.x=0;
        for(unsigned br=0;br<(kind==0?I:H)/128;++br){if(!sample(br))continue;blockIdx.y=br;block_cpu::run(old_body);}
    }
    unsigned count=0;for(unsigned j=0;j<active;++j)if(picks[j]<0||picks[j]>=int(E))slots[count++]=j;
    if(count){tile={E,0,count,0};blockIdx.x=0;
        for(unsigned br=0;br<(kind==0?I:H)/128;++br){if(!sample(br))continue;blockIdx.y=br;block_cpu::run(old_body);}}
}
static void new_run(){
    for(unsigned j=0;j<active;++j)for(unsigned br=0;br<(kind==0?I:H)/128;++br){
        if(!sample(br))continue;blockIdx={j,br,0};block_cpu::run(new_body);
    }
}
static bool equal(const void* a,const void* b,unsigned bytes,const char* name,unsigned r,unsigned pattern){
    if(!memcmp(a,b,bytes))return true;
    const uint16_t* x=(const uint16_t*)a;const uint16_t* y=(const uint16_t*)b;
    for(unsigned i=0;i<bytes/2;++i)if(x[i]!=y[i]){
        fprintf(stderr,"%s rate=%u pattern=%u index=%u old=%04x new=%04x\n",name,r,pattern,i,x[i],y[i]);break;
    }
    return false;
}
static void initialize(unsigned rate,unsigned pattern){
    for(unsigned e=0;e<S;++e){
        Tfq6ExpertMeta m{};
        m.gate_word_off=e*3*words_per;m.up_word_off=m.gate_word_off+words_per;m.down_word_off=m.up_word_off+words_per;
        m.gate_sc_off=e*192;m.up_sc_off=m.gate_sc_off+64;m.down_sc_off=m.up_sc_off+64;
        m.gate_su_off=e*3*(H+I);m.gate_sv_off=m.gate_su_off+H;
        m.up_su_off=m.gate_su_off+(pattern==2?0:H+I);m.up_sv_off=e*3*(H+I)+(H+I)+H;
        m.down_su_off=e*3*(H+I)+2*(H+I);m.down_sv_off=m.down_su_off+I;
        m.gate_rate_x2=rate;m.up_rate_x2=3+(rate+e)%10;m.down_rate_x2=3+(rate+2*e)%10;
        m.flags=pattern==0?0:63;
        meta[e]=m;
    }
    for(unsigned e=S;e<E;++e)meta[e]=meta[e%S];
    for(auto& v:scales)v=uint16_t(0x2000+(random()%1024));
    for(auto& v:calibration)v=uint16_t(0x3800+(random()%2048));
    for(auto& v:x)v=__float2bfloat16_rn(float(int(random()%2049)-1024)/256.0f);
    if(pattern==3){x[0]={0x8000};x[1]={0};}
    if(pattern==4){x[0]={0x7fc1};x[128]={0x7f80};x[256]={0xff80};}
    for(unsigned j=0;j<S;++j)picks[j]=pattern==1?255:pattern==2?int(j%3):int(j);
    active=pattern==0?1:S;expert_count=active==1?1:E;
    memset(old_act,0xa5,sizeof(old_act));memset(new_act,0xa5,sizeof(new_act));
    memset(old_out,0xa5,sizeof(old_out));memset(new_out,0xa5,sizeof(new_out));
}
static bool combine_control(){
    __nv_bfloat16 values[8]{},weights[8],shared{},gate{},out{},bad{};
    for(auto& w:weights)w=__float2bfloat16_rn(1);
    values[0]=__float2bfloat16_rn(33554432);values[1]=__float2bfloat16_rn(-33554432);
    values[2]=__float2bfloat16_rn(1);
    blockIdx={0,0,0};threadIdx.x=0;
    mix_row<0>(values,weights,&shared,&gate,&out,1,0);
    bad_combine::mix_row<0>(values,weights,&shared,&gate,&bad,1,0);
    fprintf(stderr,"combine order control old=%04x reversed=%04x\n",out.bits,bad.bits);
    return out.bits==0x3f80&&bad.bits==0;
}
static int run(){
    const uint32_t nans[]={0x7fc00001u,0xffc00001u,0x7fffffffu,0xff800001u};
    for(uint32_t bits:nans)
        if(__float2bfloat16_rn(__uint_as_float(bits)).bits!=0x7fff)return 9;
    words=(uint32_t*)malloc(S*3*words_per*4);
    if(!words)return 1;
    for(unsigned i=0;i<S*3*words_per;++i)words[i]=random();
    unsigned cases=0;bool caught_round=false;
    for(unsigned r=3;r<=12;++r)for(unsigned pattern=0;pattern<5;++pattern){
        if(pattern!=r%4 && r!=9 && !(r==3&&pattern==4))continue;
        initialize(r,pattern);kind=0;old_run();new_run();
        if(!equal(old_act,new_act,sizeof(old_act),"GU",r,pattern))return 2;
        kind=1;old_run();new_run();
        if(!equal(old_out,new_out,sizeof(old_out),"down",r,pattern))return 3;
        if(!caught_round){
            kind=0;host_bad_round=true;new_run();host_bad_round=false;
            caught_round=memcmp(old_act,new_act,active*I*2)!=0;
            if(caught_round)fprintf(stderr,"A8 rounding control detected rate=%u pattern=%u\n",r,pattern);
        }
        ++cases;
    }
    // Invalid ids retain activation poison and write positive zero, exactly like the old skip bucket.
    initialize(9,3);picks[0]=-1;picks[7]=256;
    kind=0;old_run();new_run();if(!equal(old_act,new_act,sizeof(old_act),"skip GU",9,4))return 4;
    kind=1;old_run();new_run();if(!equal(old_out,new_out,sizeof(old_out),"skip down",9,4))return 5;
    initialize(9,0);for(auto& v:x)v.bits=0;
    kind=0;old_run();new_run();if(!equal(old_act,new_act,sizeof(old_act),"zero GU",9,5))return 7;
    kind=1;old_run();new_run();if(!equal(old_out,new_out,sizeof(old_out),"zero down",9,5))return 8;
    free(words);
    fprintf(stderr,"actual A8 MMA/direct DP4A: %u Ultra cases plus invalid ids, full GU and first/middle/final down tiles plus guards equal\n",cases);
    return caught_round&&combine_control()?0:6;
}
}
extern "C" int tf_q4_moe_decode_host(){return moe_test::run();}
